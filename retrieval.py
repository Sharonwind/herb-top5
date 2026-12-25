"""Candidate retrieval and grouped training on official symptom records."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

SEED = 2026
CANDIDATES = 64



def read_csv(path, columns):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != columns:
            raise ValueError(f'{path}: 表头应为 {columns}')
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f'{path}: 文件为空或列数错误')
    return rows


def integer(value):
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f'非法编号: {value}')
    return int(value)


def id_list(value, upper):
    ids = json.loads(value)
    if (not isinstance(ids, list) or not ids or
            any(type(i) is not int or not 0 <= i < upper for i in ids)):
        raise ValueError('列表必须是非空、合法编号的 JSON 整数数组')
    if len(set(ids)) != len(ids):
        raise ValueError('列表不能包含重复编号')
    return ids


def vocabulary(path, id_column, name_column):
    values = {}
    for row in read_csv(path, [id_column, name_column]):
        idx, name = integer(row[id_column]), row[name_column]
        if idx in values or not name.strip():
            raise ValueError('词表包含重复编号或空名称')
        values[idx] = name
    if set(values) != set(range(len(values))) or len(set(values.values())) != len(values):
        raise ValueError('词表须从0连续编号，且名称不能重复')
    return [values[i] for i in range(len(values))]


def load_data(directory):
    directory = Path(directory)
    herbs = vocabulary(directory / 'items.csv', 'item_id', 'herb_name')
    symptoms = vocabulary(directory / 'symptoms.csv', 'symptom_id', 'symptom_name')
    features, labels, test = {}, {}, {}
    for filename, target in [('user_features.csv', features), ('test.csv', test)]:
        for row in read_csv(directory / filename, ['user_id', 'symptom_ids']):
            uid = integer(row['user_id'])
            if uid in target:
                raise ValueError(f'{filename}: 重复 user_id {uid}')
            target[uid] = id_list(row['symptom_ids'], len(symptoms))
    for row in read_csv(directory / 'train_interactions.csv', ['user_id', 'item_id']):
        uid, item = integer(row['user_id']), integer(row['item_id'])
        if uid not in features or uid in test or not 0 <= item < len(herbs):
            raise ValueError('训练交互包含未知用户、测试用户或非法药品')
        positive = labels.setdefault(uid, set())
        if item in positive:
            raise ValueError('train_interactions.csv包含重复交互')
        positive.add(item)
    if set(features) != set(labels) | set(test):
        raise ValueError('全局用户必须恰好由训练交互用户和测试用户组成')
    if any(uid not in features or values != features[uid] for uid, values in test.items()):
        raise ValueError('测试症状与user_features.csv不一致')
    if len(labels) < 2 or len(herbs) < 5:
        raise ValueError('需要至少2条训练记录、5种候选药品')
    return features, labels, test, herbs, symptoms


def load_name_vectors(path, names, id_key, name_key):
    """按词表ID顺序加载冻结的名称向量。"""
    with np.load(path, allow_pickle=False) as artifact:
        if artifact[id_key].tolist() != list(range(len(names))) or artifact[name_key].tolist() != names:
            raise ValueError(f'{path}: ID或名称与词表不一致')
        vectors = artifact['vectors'].astype(np.float32)
    if vectors.shape != (len(names), 512) or not np.isfinite(vectors).all():
        raise ValueError(f'{path}: 名称向量应为有效的512维向量')
    return torch.from_numpy(vectors)


def write_submission(path, predictions):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['user_id', 'item_ids'])
        for uid, items in predictions.items():
            if len(items) != 5 or len(set(items)) != 5:
                raise ValueError('每条记录必须推荐5个不同中药')
            writer.writerow([uid, json.dumps(items, separators=(',', ':'))])


def case_groups(ids, features, labels):
    groups = defaultdict(list)
    for uid in ids:
        key = (tuple(sorted(features[uid])), tuple(sorted(labels[uid])))
        groups[key].append(uid)
    return groups


def grouped_folds(ids, features, labels, seed, count):
    groups = list(case_groups(ids, features, labels).values())
    rng = np.random.default_rng(seed)
    bins = [[] for _ in range(count)]
    for index in rng.permutation(len(groups)):
        min(bins, key=len).extend(groups[index])
    return [sorted(part) for part in bins]


def data_split(features, labels, split):
    ids = sorted(labels)
    if split == 'grouped_random':
        validation, *_ = grouped_folds(ids, features, labels, seed=SEED, count=5)
    else:
        validation = ids[-round(.2 * len(ids)):]
    held_cases = set(case_groups(validation, features, labels))
    train = sorted(uid for key, members in case_groups(ids, features, labels).items()
                   if key not in held_cases for uid in members)
    if set(train) & set(validation) or set(case_groups(train, features, labels)) & held_cases:
        raise ValueError('Training and validation cases overlap')
    return train, validation


def inner_parts(train, features, labels):
    """Contiguous cross-fit queries; purge all exact labeled copies from fitting."""
    keys = {u: (tuple(sorted(features[u])), tuple(sorted(labels[u]))) for u in train}
    for part in np.array_split(train, 4):
        query = part.tolist()
        rejected = {keys[u] for u in query}
        fit_ids = [u for u in train if keys[u] not in rejected]
        assert not {keys[u] for u in fit_ids}.intersection(rejected)
        yield fit_ids, query


class SymptomStatistics:
    def __init__(self, features, labels, train_ids, num_symptoms, num_items, weighted=False):
        self.global_scores = np.zeros(num_items, dtype=np.float64)
        self.symptom_counts = np.zeros((num_symptoms, num_items), dtype=np.float64)
        self.symptom_support = np.zeros(num_symptoms, dtype=np.int64)
        self.combo_counts = {}
        self.combo_support = {}
        train_ids = list(train_ids)
        if not train_ids or len(set(train_ids)) != len(train_ids):
            raise ValueError('Training IDs must be nonempty and unique')
        for uid in train_ids:
            items = sorted(labels[uid])
            # Expected F1 contribution of selecting a herb: E[2*y/(5+|G|)].
            weight = 2.0 / (5 + len(items)) if weighted else 1.0
            target = np.zeros(num_items, dtype=np.float64)
            target[items] = weight
            self.global_scores += target
            key = tuple(sorted(features[uid]))
            for symptom in key:
                self.symptom_counts[symptom] += target
                self.symptom_support[symptom] += 1
            if key not in self.combo_counts:
                self.combo_counts[key] = np.zeros(num_items, dtype=np.float64)
                self.combo_support[key] = 0
            self.combo_counts[key] += target
            self.combo_support[key] += 1
        self.global_scores /= len(train_ids)

    def scores(self, features, ids, method, alpha=10.0, strength=5.0):
        if method == 'popular':
            return np.broadcast_to(self.global_scores, (len(ids), len(self.global_scores)))
        if alpha <= 0 or strength < 0 or method not in ('symptom', 'combo'):
            raise ValueError('Invalid statistics configuration')
        symptom_probs = (self.symptom_counts + alpha * self.global_scores) / (
            self.symptom_support[:, None] + alpha)
        cache = {}
        for uid in ids:
            key = tuple(sorted(features[uid]))
            if key in cache:
                continue
            scores = symptom_probs[list(key)].mean(axis=0)
            support = self.combo_support.get(key, 0)
            if method == 'combo' and support:
                scores = (self.combo_counts[key] + strength * scores) / (support + strength)
            cache[key] = scores
        return np.stack([cache[tuple(sorted(features[u]))] for u in ids])

    def save(self, path):
        keys = sorted(self.combo_counts)
        np.savez_compressed(
            path, global_scores=self.global_scores,
            symptom_counts=self.symptom_counts, symptom_support=self.symptom_support,
            combo_keys=np.array([json.dumps(k) for k in keys]),
            combo_counts=np.stack([self.combo_counts[k] for k in keys]),
            combo_support=np.array([self.combo_support[k] for k in keys]))


class Cases:
    def __init__(self, features, n_symptoms, embeddings):
        self.keys = sorted({tuple(sorted(value)) for value in features.values()})
        index = {key: i for i, key in enumerate(self.keys)}
        self.by_user = {uid: index[tuple(sorted(value))] for uid, value in features.items()}
        self.binary = torch.zeros((len(self.keys), n_symptoms))
        for i, key in enumerate(self.keys):
            self.binary[i, list(key)] = 1
        self.size = self.binary.sum(1, keepdim=True)
        self.semantic = normalize(self.binary @ embeddings)
        self.neural = torch.cat((self.binary, 4 * self.semantic, self.size.log()), dim=1)

    def indices(self, ids):
        return torch.tensor([self.by_user[u] for u in ids], dtype=torch.long)


def targets(labels, ids, n_items):
    result = torch.zeros((len(ids), n_items))
    for i, uid in enumerate(ids):
        result[i, sorted(labels[uid])] = 1
    return result


def top5(scores):
    if not torch.isfinite(scores).all():
        raise ValueError('Invalid scores')
    # Stable sort only the leaders and any ties at their boundary.
    values = torch.topk(scores, 5, dim=1).values
    filtered = torch.where(scores >= values[:, -1:], scores, -torch.inf)
    return torch.argsort(filtered, dim=1, descending=True, stable=True)[:, :5]


def per_record(scores, truth):
    hits = truth.gather(1, top5(scores)).sum(1)
    return 2 * hits.double() / (5 + truth.sum(1))


def grouped(cases, ids, actual):
    patterns, inverse, counts = cases.indices(ids).unique(
        sorted=True, return_inverse=True, return_counts=True)
    weights = 2 / (5 + actual.sum(1, keepdim=True))
    outcomes = torch.zeros((len(patterns), actual.shape[1]))
    outcomes.index_add_(0, inverse, actual * weights)
    return patterns, counts.float(), outcomes


def similarities(cases, left, right):
    overlap = cases.binary[left] @ cases.binary[right].T
    jaccard = overlap / (cases.size[left] + cases.size[right].T - overlap)
    semantic = (cases.semantic[left] @ cases.semantic[right].T).clamp(0, 1)
    return jaccard, semantic


def statistical_candidates(cases, features, labels, train_ids, query_ids, actual, n_symptoms):
    train_patterns, counts, outcomes = grouped(cases, train_ids, actual)
    query_patterns, inverse = cases.indices(query_ids).unique(sorted=True, return_inverse=True)
    jaccard, semantic = similarities(cases, query_patterns, train_patterns)
    support = torch.zeros(len(cases.keys))
    support[train_patterns] = counts
    feature_scores = SymptomStatistics(
        features, labels, train_ids, n_symptoms, actual.shape[1], weighted=True)
    fallback = torch.from_numpy(feature_scores.scores(features, query_ids, 'symptom', 1)).float()
    scores = {
        'stats_v1': torch.from_numpy(SymptomStatistics(
            features, labels, train_ids, n_symptoms, actual.shape[1]).scores(
                features, query_ids, 'combo', 1, 1)).float(),
        'stats_weighted': torch.from_numpy(feature_scores.scores(
            features, query_ids, 'combo', 1, 5)).float(),
    }
    for exponent in (2, 4, 8):
        for mix in (0.0, 0.25):
            affinity = jaccard.pow(exponent) + mix * semantic.pow(12)
            # Dampen the influence of dense clusters of only partially matching cases.
            scale = counts.rsqrt()
            weight = affinity * scale
            total = weight @ counts
            estimate = ((weight @ outcomes)[inverse] + fallback) / (total[inverse, None] + 1)
            scores[f'neighbor_p{exponent}_s{mix:g}'] = estimate
    return scores, (train_patterns, counts, outcomes, query_patterns, inverse, jaccard, semantic)


CONFIGS = {
    'ridge_v3': (3.0, 0.5, 0.0, 0.0, 0.1, 0.2, 1.0),
    'length': (3.0, 0.5, 0.25, 0.0, 0.1, 0.2, 1.0),
    'length_strong': (3.0, 0.5, 0.6, 0.0, 0.1, 0.2, 1.0),
    'profile': (3.0, 0.5, 0.15, 0.2, 0.1, 0.2, 1.0),
    'profile_strong': (3.0, 0.5, 0.15, 0.5, 0.1, 0.2, 1.0),
    'profile_local': (1.5, 0.5, 0.15, 0.35, 0.1, 0.2, 1.0),
    'profile_more_regularized': (6.0, 0.5, 0.15, 0.35, 0.1, 0.2, 1.0),
    'profile_low_semantic': (3.0, 0.5, 0.15, 0.35, 0.025, 0.2, 1.0),
    'profile_high_semantic': (3.0, 0.5, 0.15, 0.35, 0.3, 0.2, 1.0),
    'profile_high_exact': (3.0, 0.5, 0.15, 0.35, 0.1, 0.8, 1.0),
    'profile_unweighted': (3.0, 0.5, 0.15, 0.35, 0.1, 0.2, 0.0),
    'profile_extra_weight': (3.0, 0.5, 0.15, 0.35, 0.1, 0.2, 2.0),
    'ridge_unweighted': (3.0, 0.5, 0.0, 0.0, 0.1, 0.2, 0.0),
    'ridge_extra_weight': (3.0, 0.5, 0.0, 0.0, 0.1, 0.2, 2.0),
}


def make_model_scores(cases, features, labels, train_ids, query_ids, n_items, names, include_statistics=True):
    assert not set(train_ids).intersection(query_ids)
    labels = {u: labels[u] for u in train_ids}
    actual = targets(labels, train_ids, n_items)
    patterns, inverse, counts = cases.indices(train_ids).unique(
        return_counts=True, return_inverse=True, sorted=True)
    queries, query_inverse = cases.indices(query_ids).unique(return_inverse=True, sorted=True)
    train_x, query_x = cases.binary[patterns], cases.binary[queries]
    count_by_case = torch.zeros(len(cases.keys))
    count_by_case[patterns] = counts.float()
    query_support = count_by_case[queries][query_inverse]
    raw_sizes = actual.sum(1, keepdim=True)
    symptom_support = train_x.T @ counts.float()

    # Learn which symptoms have similar herb distributions from training labels.
    raw_group = torch.zeros((len(patterns), n_items))
    raw_group.index_add_(0, inverse, actual)
    p_global = actual.mean(0)
    profiles = ((train_x.T @ raw_group + 16 * p_global) /
                (symptom_support[:, None] + 16) - p_global)
    profiles = normalize(profiles / p_global.clamp_min(0.001).pow(0.25))
    profile_all = normalize(cases.binary @ profiles)
    cosine_all = cases.binary / cases.size.sqrt()
    length = cases.size.log()

    def kernel_bank(left, right):
        cos = cosine_all[left] @ cosine_all[right].T
        profile_cos = profile_all[left] @ profile_all[right].T
        semantic_cos = cases.semantic[left] @ cases.semantic[right].T
        length_similarity = torch.exp(-1.5 * (length[left] - length[right].T).square())
        return (
            0.6 * cos + 0.4 * cos.pow(4),
            0.5 * profile_cos + 0.5 * profile_cos.pow(2),
            semantic_cos.pow(4),
            length_similarity,
        )

    train_bank = kernel_bank(patterns, patterns)
    query_bank = kernel_bank(queries, patterns)
    exact_matches = queries[:, None] == patterns

    def combine(bank, length_mix, learned, semantic):
        binary, profiles, meanings, length_similarity = bank
        k = (1 - learned - semantic) * binary + learned * profiles + semantic * meanings
        return k * (1 - length_mix + length_mix * length_similarity) + 0.25 * length_mix * length_similarity

    alternatives = {}
    if include_statistics:
        stats = SymptomStatistics(features, labels, train_ids, cases.binary.shape[1], n_items)
        baseline = torch.from_numpy(stats.scores(features, query_ids, 'combo', 1, 1)).float()
        stats_weighted = SymptomStatistics(features, labels, train_ids, cases.binary.shape[1],
                                          n_items, weighted=True)
        weighted = torch.from_numpy(stats_weighted.scores(features, query_ids, 'combo', 1, 5)).float()
        alternatives['stats_v1'] = baseline
    for key in names:
        reg, power, length_mix, learned, semantic, exact, exponent = CONFIGS[key]
        row_weights = 2.0 / (5 + raw_sizes)
        if exponent != 1:
            row_weights = row_weights.pow(exponent)
            row_weights *= (2.0 / (5 + raw_sizes)).mean() / row_weights.mean()
        outcomes = torch.zeros_like(raw_group)
        outcomes.index_add_(0, inverse, actual * row_weights)
        prior = outcomes.sum(0) / counts.sum()
        response = outcomes / counts[:, None] - prior
        training = combine(train_bank, length_mix, learned, semantic)
        training.diagonal().add_(exact + reg / counts.float().pow(power))
        coefficient = torch.cholesky_solve(response, torch.linalg.cholesky(training))
        query_kernel = combine(query_bank, length_mix, learned, semantic) + exact * exact_matches
        ridge = (query_kernel @ coefficient + prior)[query_inverse]
        alternatives[key] = ridge
        if include_statistics and key != 'ridge_v3':
            alternatives[key + '_blend'] = 0.75 * ridge + 0.25 * weighted
            adaptive = (query_support / (query_support + 10))[:, None] * 0.85
            alternatives[key + '_adaptive'] = (1 - adaptive) * ridge + adaptive * weighted
    return alternatives, query_support


def normalize_herbs(actual):
    return actual / actual.sum(1, keepdim=True).sqrt().clamp_min(1)


def ranks(values):
    order = torch.argsort(values, dim=1, descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(values.shape[1])[None].expand_as(order))
    return ranks


def candidate_features(cases, features, labels, train, query, n_items):
    torch.set_num_threads(4)
    assert not set(train).intersection(query)
    train_labels = {u: labels[u] for u in train}
    actual = targets(train_labels, train, n_items)
    raw, support = make_model_scores(
        cases, features, train_labels, train, query, n_items,
        ['length', 'profile_more_regularized', 'profile_high_exact'])
    prior = (raw['length'] + raw['profile_more_regularized'] + raw['profile_high_exact']) / 3
    stat, _ = statistical_candidates(cases, features, train_labels, train, query,
                                     actual, cases.binary.shape[1])
    query_ids = cases.indices(query)
    train_binary = cases.binary[cases.indices(train)]
    query_binary = cases.binary[query_ids]
    cosine = normalize_herbs(actual)
    graph = (cosine.T @ cosine).clamp_min(0)
    graph.fill_diagonal_(0)
    popularity = actual.mean(0)
    graph = graph * popularity.clamp_min(0.001).sqrt()[None]
    graph = graph / graph.sum(1, keepdim=True).clamp_min(1e-6)
    first_hop = prior.clamp_min(0) @ graph
    second_hop = first_hop @ graph
    symptom_weight = 2 / (5 + actual.sum(1, keepdim=True))
    symptom_count = train_binary.sum(0)
    per_symptom = (train_binary.T @ (actual * symptom_weight) +
                   3 * (actual * symptom_weight).mean(0)) / (symptom_count[:, None] + 3)
    per_symptom_mean = query_binary @ per_symptom / cases.size[query_ids]
    per_symptom_max = torch.stack([
        per_symptom[list(cases.keys[idx])].amax(0) for idx in query_ids.tolist()])
    comparative = {
        'kernel_mean': prior, 'kernel_length': raw['length'],
        'kernel_reg': raw['profile_more_regularized'],
        'kernel_exact': raw['profile_high_exact'], 'statistics': raw['stats_v1'] / 6,
        'statistics_weighted': stat['stats_weighted'], 'local_neighbors': stat['neighbor_p4_s0'],
        'semantic_neighbors': stat['neighbor_p4_s0.25'], 'graph_one_hop': first_hop,
        'graph_two_hops': second_hop, 'symptom_mean': per_symptom_mean,
        'symptom_max': per_symptom_max,
    }
    ranked = {key: ranks(value) for key, value in comparative.items()}
    # Candidate coverage comes from several predictors and the graph, with no forced positives.
    vote = sum(1 / (10 + rank.float()) for rank in ranked.values())
    vote += 2 / (10 + ranked['kernel_mean'].float())
    shortlist = torch.argsort(vote, dim=1, descending=True, stable=True)[:, :CANDIDATES]
    columns = []
    names = []
    for key, values in comparative.items():
        columns += [values.gather(1, shortlist), ranked[key].gather(1, shortlist).float().log1p()]
        names += [key, key + '_log_rank']
    max_support = (query_binary * symptom_count[None]).amax(1)
    min_support = torch.where(query_binary > 0, symptom_count, torch.inf).amin(1)
    for key, values in [
        ('combination_support', support.log1p()), ('symptom_count', cases.size[query_ids, 0]),
        ('max_symptom_support', max_support.log1p()), ('min_symptom_support', min_support.log1p()),
    ]:
        columns.append(values[:, None].expand_as(shortlist))
        names.append(key)
    columns.extend([popularity[shortlist], vote.gather(1, shortlist)])
    names.extend(['herb_prevalence', 'shortlist_score'])
    matrix = torch.stack(columns, dim=-1).numpy()
    return matrix, shortlist, raw['length'], prior, support, names


def examples(c, x, y, n, train, query):
    # One training example per symptom set. Preserve multiplicity in the loss.
    keys, inverse, counts = c.indices(query).unique(return_inverse=True, return_counts=True)
    reps = {c.by_user[i]: i for i in query}
    users = [reps[k] for k in keys.tolist()]
    matrix, short, _, _, _, _ = candidate_features(c, x, y, train, users, n)
    short = short[:, :24]
    Y = targets(y, train, n)
    X = c.binary[c.indices(train)]
    Q = c.binary[keys]
    row, symptom = Q.nonzero(as_tuple=True)
    length = Y.sum(1, keepdim=True)
    Z = Y * 6 / (5 + length)
    p = Z.mean(0)
    # For each symptom and herb, separate evidence from singleton and joint cases.
    fields = []
    for subset in [X, X * (X.sum(1, keepdim=True) == 1), X * (X.sum(1, keepdim=True) > 1)]:
        support = subset.sum(0)[:, None]
        mass = subset.T @ Z
        posterior = (mass + 12*p) / (support + 12)
        fields += [support.log1p().expand_as(mass), mass.log1p(), posterior,
                   ((posterior+.002)/(p+.002)).log()]
    # Transfer evidence through centered, normalized herb correlations.
    centered = Y - Y.mean(0)
    norm = centered.square().sum(0).clamp_min(1).sqrt()
    corr = (centered.T @ centered) / norm / norm[:, None]
    corr.fill_diagonal_(0)
    residual = X.T @ (Z - p) / (X.sum(0)[:, None] + 12)
    fields += [(residual / norm @ corr) * norm, residual @ corr.square()]
    pair = torch.stack(fields, -1)[symptom[:, None], short[row]]
    return torch.from_numpy(matrix)[:, :24], pair, row, short, inverse, counts


def extra(c, y, n, a, b, short):
    ti = c.indices(a)
    qi = c.indices(b).unique()
    x, q = c.binary[ti], c.binary[qi]
    q = q / q.sum(1, keepdim=True)
    truth = targets(y, a, n)
    length = truth.sum(1, keepdim=True)
    z = truth * 6 / (5 + length)
    p = z.mean(0)
    fields = []
    def add(value):
        fields.append(value.gather(1, short))
    def channel(w):
        w = w.reshape(-1, 1)
        freq = x.T @ w
        return (x.T @ (z*w) + 12 * (z*w).sum(0)/w.sum().clamp_min(1)) / (freq + 12)
    keys = [tuple(sorted(y[i])) for i in a]
    counts = Counter(keys)
    unique_weight = torch.tensor([1/counts[k] for k in keys])
    for w in [unique_weight, (length <= 4).float(), ((length > 4) & (length <= 8)).float(),
              (length > 8).float()]:
        add(q @ channel(w))
    # Reconstruct each herb from all other herbs by constrained ridge regression.
    # Centered formulation removes popularity as a source of spurious co-use.
    centered = z - p
    gram = centered.T @ centered
    diag = gram.diagonal().clone()
    precision = torch.linalg.inv(gram + torch.diag(.25 * diag + 5))
    ease = -precision / precision.diagonal()
    ease.fill_diagonal_(0)
    profile = channel(torch.ones(len(x))) - p
    add(p + q @ (profile @ ease))
    # Neighbors with high overlap of drug profiles, excluding the symptom itself.
    h = normalize(profile / p.clamp_min(.002).sqrt())
    edges = (h @ h.T).clamp_min(0).pow(4)
    edges.fill_diagonal_(0)
    edges *= x.sum(0).clamp_max(100).sqrt()
    add(p + q @ (edges @ profile / (edges.sum(1, keepdim=True)+.2)))
    # Exact-pattern estimates and their dispersion across training regions.
    mass = torch.zeros(len(c.keys), n).index_add_(0, ti, z)[qi]
    count = torch.bincount(ti, minlength=len(c.keys))[qi,None]
    prior = q @ (profile+p)
    exact = (mass+8*prior)/(count+8)
    add(exact)
    add((mass + 8*prior) @ ease / (count+8) + p - p @ ease)
    region = torch.tensor(a)//300
    total = torch.zeros(int(region.max())+1,n).index_add_(0,region,z)
    local = total[region] / torch.bincount(region)[region,None]
    add(q @ (x.T @ (z*(local-p)) / (x.T @ z + 1)))
    add((((total.sum(0).square())/(total.square().sum(0)+1)).log1p()).expand(len(q),-1))
    return torch.stack(fields,-1)


def make(c,x,y,n,a,b,*,pools=None):
    batches = []
    for j,(train,held) in enumerate([*inner_parts(a,x,y),(a,b)]):
        mat,pair,row,short,inv,count = examples(c,x,y,n,train,held)
        if pools is not None:
            pools.append(short)
        extra_fields = extra(c,y,n,train,held,short)
        averaged = torch.zeros(len(mat),short.size(1),pair.size(-1)).index_add_(0,row,pair)
        averaged /= torch.bincount(row)[:,None,None]
        features = torch.cat([mat,averaged,extra_fields],-1)
        if j==4:
            return batches,features,short,inv
        truth = targets(y,held,n)
        target = truth.gather(1,short[inv]) * (6/(5+truth.sum(1,keepdim=True)))
        target = torch.zeros_like(short,dtype=torch.float).index_add_(0,inv,target)/count[:,None]
        batches.append((features,target,count))


def design_inputs(batches,query):
    x,t,w = [torch.cat(v) for v in zip(*batches)]
    mean = x.mean((0,1))
    std = x.std((0,1)).clamp_min(1e-5)
    def design(f):
        z = ((f-mean)/std).clamp(-6,6)
        # Compare candidate herbs within a case, interacting evidence with support.
        columns = [0,4,10,20,22,32,36,40,44,48,49,50,51,52,53] + list(range(54,f.size(2)))
        interactions = z[:,:,columns,None]*z[:,:,None,24:28]
        v = torch.cat([z,interactions.flatten(-2).clamp(-10,10)],2)
        return v - v.mean(1,keepdim=True)
    return x,t,w,design(x),design(query)


def fit(batches,query):
    x,t,w,z,zq = design_inputs(batches,query)
    target = t - 3*x[:,:,0]
    target -= target.mean(1,keepdim=True)
    def predict_score(weight):
        data = z.flatten(0,1).double()
        ww = (weight/weight.mean()).reshape(-1,1).double()
        gram = data.T @ (data*ww)
        rhs = data.T @ (ww[:,0]*target.flatten().double())
        gram.diagonal().add_(.003*len(data))
        coef = torch.linalg.solve(gram,rhs).float()
        return 3*query[:,:,0] + zq @ coef
    uniform = w.float()[:,None].expand_as(t)
    # Prioritize candidates near the fifth-place cutoff using only cross-fitted scores.
    prior = 3*x[:,:,0]
    margin = prior - prior.topk(5).values[:,4:5]
    return {'recipe':predict_score(uniform), 'boundary':predict_score(uniform/(1+(margin/.06).square()))}

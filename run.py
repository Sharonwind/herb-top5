"""Reproduce the bilateral half-residual ranker using only the course files."""
import argparse
import hashlib
from pathlib import Path

import torch

from ranking import (assignments, augment, branches, corroboration, distill,
                     effect_fields, predict, scores)
from retrieval import (Cases, data_split, design_inputs, inner_parts, load_data,
                       load_name_vectors, make, per_record, targets, top5, write_submission)


def recommend(c, x, y, n, train, query_ids):
    pools = []
    data = make(c, x, y, n, train, query_ids, pools=pools)
    batches, query, shortlist, inverse = data
    raw, adjusted, _, single = branches(c, x, y, n, train, query_ids, data, pools)
    joint, stable_fields = [], []
    for i, (fit_ids, held) in enumerate([*inner_parts(train, x, y), (train, query_ids)]):
        torch.set_num_threads(2)
        completion = distill(c, y, n, fit_ids, held, pools[i])
        torch.set_num_threads(4)
        attribution = assignments(c, y, n, fit_ids, held, pools[i])
        joint.append(torch.cat([completion, attribution], -1))
        effects = effect_fields(c, y, n, fit_ids, held, pools[i])
        stable_fields.append(torch.cat(list(effects.values()), -1))
        print(f'Feature batch {i+1}/5', flush=True)
    reference = torch.where(single, (raw+adjusted)/2, scores(data, joint, n))
    pool = shortlist[inverse]
    base = reference.gather(1, pool)
    priors = [3*batch[0][:, :, 0] for batch in batches] + [3*query[:, :, 0]]
    conditional = predict(c, x, y, n, train, query_ids, pools, priors, base)['conditional']

    def combine(features, i):
        compact = features.clone()
        compact[:, :, 45:48] = 0
        return torch.cat([compact, joint[i]], -1)

    records = [(combine(f, i), t, w) for i, (f, t, w) in enumerate(batches)]
    f, t, w, z, q = design_inputs(records, combine(query, 4))
    design = (z, t, w, 3*f[:, :, 0], q, 3*query[:, :, 0], None)
    stable = torch.where(single, base, augment(design, stable_fields)[inverse])
    supported = corroboration(c, train, query_ids)['four']
    final = torch.where(supported[:, None], base + .5*(conditional-base), stable)
    return torch.full_like(reference, -100).scatter_(1, pool, final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['grouped_random', 'ordered_tail', 'test'])
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, default=Path('supported_four_half.csv'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    x, y, test, herbs, symptoms = load_data(args.root / 'data')
    vectors = load_name_vectors(args.root / 'features/symptom_bge.npz', symptoms,
                                'symptom_ids', 'symptom_names')
    cases = Cases(x, len(symptoms), vectors)
    if args.mode == 'test':
        train, query = sorted(y), sorted(test)
    else:
        train, query = data_split(x, y, args.mode)
    output = recommend(cases, x, y, len(herbs), train, query)
    if args.mode == 'test':
        predictions = dict(zip(query, top5(output).tolist(), strict=True))
        write_submission(args.out, predictions)
        print(len(predictions), hashlib.sha256(args.out.read_bytes()).hexdigest())
    else:
        truth = targets(y, query, len(herbs))
        print(args.mode, len(query), per_record(output, truth).mean().item())


if __name__ == '__main__':
    main()

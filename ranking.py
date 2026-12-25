"""Reconstruction, prescription structure and conditional residual features."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.functional import normalize

from retrieval import design_inputs, fit, inner_parts, targets

RADII = (2, 8, 32, 128)


def dictionary(z, components=48, regions=None):
    # Symmetric nonnegative factorization of frequency-normalized herb overlap.
    # A herb may belong to multiple prototypes. Do not require a unique topic.
    freq=z.square().sum(0)
    scale=(freq+10).pow(-.25)
    incidence=z*scale
    gram=incidence.T@incidence
    if regions is not None:
        # Remove co-occurrence explained by block-level marginal frequencies.
        count=torch.bincount(regions)[:,None]
        total=incidence.new_zeros(len(count),incidence.shape[1]).index_add_(0,regions,incidence)
        gram=(gram-total.T@(total/count)).clamp_min(0)
    gram.diagonal().mul_(.15)
    gen=torch.Generator().manual_seed(2026)
    h=torch.rand(z.size(1),components,generator=gen)+.01
    for _ in range(45):
        h *= ((gram@h)/((h@(h.T@h)).clamp_min(1e-8))).sqrt()
    # Convert back to the original herb scale.
    basis=F.normalize((h/scale[:,None]).T)
    projection=z@basis.T
    overlap=basis@basis.T
    code=projection.clone()
    for _ in range(10):
        code *= projection/(code@overlap+.03)
    return basis,code


def encode(c,y,n,a,b,short,adjusted=False):
    ti=c.indices(a)
    qi=c.indices(b).unique()
    x=c.binary[ti]
    q=c.binary[qi]
    truth=targets(y,a,n)
    z=truth*(6/(5+truth.sum(1,keepdim=True)))
    regions=(torch.tensor(a)//300).unique(return_inverse=True)[1] if adjusted else None
    basis,code=dictionary(z,regions=regions)
    # Predict prototype activations from multiple symptoms with shared shrinkage.
    u=F.normalize(x)
    v=F.normalize(q)
    mean=code.mean(0)
    coef=torch.linalg.solve(u.T@u+12*torch.eye(x.size(1)),u.T@(code-mean))
    pred=(mean+v@coef).clamp_min(0)
    mass=code.new_zeros(len(c.keys),code.size(1)).index_add_(0,ti,code)[qi]
    count=torch.bincount(ti,minlength=len(c.keys))[qi,None]
    mix=(mass+10*pred)/(count+10)
    reconstructed=code@basis
    # Each herb's residual retains the signal not explained by shared cores.
    remainder=z-reconstructed
    per=(x.T@remainder+12*remainder.mean(0))/(x.sum(0)[:,None]+12)
    rem=F.normalize(q,p=1)@per
    p=z.mean(0)
    # Independent all-herb retrieval scores from prototype memberships.
    decoder=(code.T@z+10*p)/(code.sum(0)[:,None]+10)
    raw=mix@basis
    pooled=F.normalize(mix,p=1)@decoder
    context=mix[:,None,:]*basis.T[short]
    fields=torch.stack([s.gather(1,short) for s in [pred@basis,raw,pooled,rem]]
                       +[context.amax(2),context.square().sum(2).sqrt()],-1)
    return fields,raw+rem


def branches(c,x,y,n,a,b,data,pools):
    batches,query,leaders,inv=data
    expanded=[]
    corrected=[]
    for i,(train,held) in enumerate([*inner_parts(a,x,y),(a,b)]):
        pool=pools[i]
        fields,raw=encode(c,y,n,train,held,pool)
        robust,_=encode(c,y,n,train,held,pool,adjusted=True)
        f=torch.cat([query if i==4 else batches[i][0],fields],-1)
        f[:,:,45:48]=0
        g=torch.cat([f[:,:,:54],robust],-1)
        if i<4:
            expanded.append((f,*batches[i][1:]))
            corrected.append((g,*batches[i][1:]))
    score=fit(expanded,f)['recipe']
    reranked=torch.full((len(f),n),-1.).scatter_(1,leaders,score)[inv]
    invariant=fit(corrected,g)['recipe']
    debiased=torch.full((len(g),n),-1.).scatter_(1,leaders,invariant)[inv]
    single=c.size[c.indices(b)]==1
    return reranked,debiased,raw[inv],single


class Completion(nn.Module):
    """Predict all hidden columns simultaneously from the remaining herb set."""
    def __init__(self, truth):
        super().__init__()
        n = truth.shape[1]
        self.embed = nn.Embedding(n+1,64,padding_idx=n)
        self.hidden = nn.Sequential(nn.Linear(64,96),nn.LayerNorm(96),nn.SiLU())
        self.head = nn.Linear(96,n)
        with torch.no_grad():
            self.head.bias.copy_(truth.mean(0).clamp(.0001,.99).logit())

    def forward(self,items):
        mask = items != self.embed.padding_idx
        pooled = self.embed(items).sum(1)/mask.sum(1,keepdim=True).clamp_min(1).sqrt()
        return self.head(self.hidden(pooled))


def completion(truth):
    torch.manual_seed(2026)
    m,n = truth.shape
    row,col = truth.nonzero(as_tuple=True)
    lengths = truth.sum(1).long()
    pos = torch.arange(len(row))-(lengths.cumsum(0)-lengths)[row]
    items = torch.full((m,int(lengths.max())),n,dtype=torch.long)
    items[row,pos] = col
    net = Completion(truth)
    opt = torch.optim.AdamW(net.parameters(),lr=.005)
    rng = torch.Generator().manual_seed(2026)
    for epoch in range(14):
        for rows in torch.randperm(m,generator=rng).split(512):
            # Independently choose target columns for each row, including negatives.
            hidden = torch.rand((len(rows),n+1),generator=rng)<.4
            batch = items[rows]
            observed = batch.masked_fill(hidden.gather(1,batch),n)
            logits = net(observed)
            loss = F.binary_cross_entropy_with_logits(logits,truth[rows],reduction='none')
            loss = (loss*hidden[:,:n]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        result = torch.zeros_like(truth)
        for _ in range(2):
            groups = torch.randint(3,(n+1,),generator=rng)
            for j in range(3):
                observed = items.masked_fill(groups[items]==j,n)
                columns = (groups[:-1]==j).nonzero().flatten()
                for i,batch in enumerate(observed.split(1024)):
                    result[i*1024:i*1024+len(batch),columns] += net(batch)[:,columns].sigmoid()/2
    return result


def distill(c,y,n,a,b,short):
    # Never use a held-out prescription as input to either the teacher or student.
    truth = targets(y,a,n)
    teacher = completion(truth)
    ti = c.indices(a)
    qi = c.indices(b).unique()
    x = c.binary[ti]
    q = c.binary[qi]
    weight = 6/(5+truth.sum(1,keepdim=True))
    # Soft targets for all records, plus teacher confidence for observed positives.
    cols = []
    for z in (teacher*weight, teacher*truth*weight):
        prior = z.mean(0)
        per_symptom = (x.T @ z + 10*prior)/(x.sum(0)[:,None]+10)
        pooled = (q @ per_symptom)/q.sum(1,keepdim=True)
        mass = z.new_zeros(len(c.keys),n).index_add_(0,ti,z)[qi]
        count = torch.bincount(ti,minlength=len(c.keys))[qi,None]
        exact = (mass+8*pooled)/(count+8)
        # Correct the additive teacher model for correlated symptoms.
        design = F.normalize(x)
        beta = torch.linalg.solve(design.T@design+10*torch.eye(x.size(1)), design.T@(z-prior))
        for v in (pooled,exact,prior+F.normalize(q)@beta):
            cols.append(v.gather(1,short))
    return torch.stack(cols,-1)


def scores(data,fields,n):
    batches,q,short,inv = data
    def combine(f,feat):
        x = f.clone()
        x[:,:,45:48] = 0
        return torch.cat([x,feat],-1)
    xs = [(combine(f,fields[i]),t,w) for i,(f,t,w) in enumerate(batches)]
    s = fit(xs,combine(q,fields[-1]))['recipe']
    return torch.full((len(q),n),-1.).scatter_(1,short,s)[inv]


def assignments(c,y,n,a,b,short):
    ti,qi = c.indices(a),c.indices(b).unique()
    x,q = c.binary[ti],c.binary[qi]
    truth = targets(y,a,n)
    z = truth * (6 / (5 + truth.sum(1,keepdim=True)))
    # Weighted conditional multinomial, one latent source per observed herb.
    # The extra component captures herbs shared across many prescriptions.
    p = z.sum(0)/z.sum()
    share = x / x.sum(1,keepdim=True)
    prior = share.T @ z
    phi = F.normalize(prior + 20*p, p=1, dim=1)
    r,h = truth.nonzero(as_tuple=True)
    locations = x[r].nonzero()
    obs,s = locations.T
    weight = z[r,h]
    support = x.sum(0)
    salience = torch.ones_like(support)
    for _ in range(12):
        mixing = F.normalize(x*salience,p=1,dim=1)
        unnormalized = mixing[r[obs],s]*phi[s,h[obs]]
        denom = (.2*p[h]).index_add_(0,obs,unnormalized).clamp_min(1e-12)
        mass = weight[obs]*unnormalized/denom[obs]
        counts = torch.zeros_like(prior)
        counts.index_put_((s,h[obs]),mass,accumulate=True)
        phi = F.normalize(counts+20*p,p=1,dim=1)
        # Update symptom propensities from posterior vs predicted assignment mass.
        assigned = torch.zeros_like(weight).index_add_(0,obs,mass)
        per_case = torch.zeros(len(x)).index_add_(0,r,assigned)
        expected = mixing.T @ per_case
        salience = ((counts.sum(1)+40)/(expected+40)*salience).clamp(.25,4)
    mixture = F.normalize(q*salience,p=1,dim=1)
    pooled = F.normalize(q,p=1,dim=1)
    # Alternative latent unit: one dominant source explains the whole case.
    component = (share.T@z + 20*p)
    component = F.normalize(component,p=1,dim=1)
    for _ in range(6):
        logits = z @ component.clamp_min(1e-9).log().T / z.sum(1,keepdim=True).sqrt()
        posterior = logits.masked_fill(x==0,-torch.inf).softmax(1)
        component = F.normalize(posterior.T@z + 20*p,p=1,dim=1)
    prob = (posterior.sum(0)+5)/(share.sum(0)+5)
    primary = F.normalize(q*prob,p=1,dim=1)
    propensity = (x.T @ z + 12*z.mean(0))/(support[:,None]+12)
    r,s = q.nonzero(as_tuple=True)
    local = phi[s[:,None],short[r]]
    mx = torch.zeros_like(short,dtype=torch.float).scatter_reduce_(
        0,r[:,None].expand_as(local),local,'amax')
    evidence = [pooled@phi,mixture@phi,primary@component,primary@propensity,
                mixture@propensity,1-torch.exp(q@(-phi))]
    return torch.stack([v.gather(1,short) for v in evidence]+[mx],-1)


def ridge(z, t, w, p, q, pq):
    residual = t - p
    target = residual - residual.mean(1, keepdim=True)
    x = z.flatten(0, 1).double()
    weight = (w / w.mean()).repeat_interleave(t.shape[1]).double()
    gram = x.T @ (weight[:, None] * x)
    gram.diagonal().add_(.003 * len(x))
    coef = torch.linalg.solve(gram, x.T @ (weight * target.flatten().double()))
    return pq + q @ coef.float()


def effect_fields(c, y, n, train, held, pool):
    ti = c.indices(train)
    qi = c.indices(held).unique()
    x = c.binary[ti]
    q = c.binary[qi]
    truth = targets(y, train, n)
    z = truth * (6 / (5 + truth.sum(1, keepdim=True)))
    p = z.mean(0)
    u, v = normalize(x), normalize(q)
    design = torch.linalg.solve(u.T@u + 15*torch.eye(x.size(1)), u.T)
    fitted = p + u @ (design @ (z-p))
    residual = z-fitted
    # For each observed herb, test for a burst relative to the expected
    # rate given the actual presenting symptoms of surrounding records.
    ids = torch.tensor(train)
    rows, items = truth.nonzero(as_tuple=True)
    expected = (truth.mean(0) + u @ (design @ (truth-truth.mean(0)))).clamp(.002,.9)
    def prefix(value):
        return torch.cat([torch.zeros_like(value[:1]), value.cumsum(0)])
    obs, exp = prefix(truth), prefix(expected)
    res = prefix(residual)
    fields = {'burst': [], 'partial': [], 'family': []}
    def add(group, value):
        fields[group].append(value.gather(1, pool))
    def project(group, output):
        mean = output.mean(0)
        effect = design @ (output-mean)
        pred = mean + v@effect
        mass = torch.zeros(len(c.keys), n).index_add_(0, ti, output)[qi]
        count = torch.bincount(ti, minlength=len(c.keys))[qi,None]
        add(group, pred)
        add(group, (mass+12*pred)/(count+12))
    evidence = []
    for width in (4, 24, 120):
        lo = torch.searchsorted(ids, ids-width)
        hi = torch.searchsorted(ids, ids+width, right=True)
        length = (hi-lo-1).clamp_min(1)[:,None]
        local = (res[hi]-res[lo]-residual)/length
        project('partial', z-local)
        count = obs[hi[rows],items]-obs[lo[rows],items]-1
        mu = (exp[hi[rows],items]-exp[lo[rows],items]-expected[rows,items]).clamp_min(.001)
        llr = count * (count.clamp_min(1)/mu).log() - count + mu
        confidence = torch.where(count>mu, (llr-4).sigmoid(), 0.)
        evidence.append(confidence)
        cleaned = z.clone()
        cleaned[rows,items] *= 1-confidence
        project('burst', cleaned)
    peak = torch.stack(evidence).amax(0)
    ordinary = z.clone()
    ordinary[rows,items] *= 1-peak
    project('burst', ordinary)
    # Treat whole prescriptions dominated by the burst as a separate population.
    mass = torch.zeros(len(train)).index_add_(0, rows, peak)
    for weight in [(1+mass).reciprocal(), (mass+.1)/(mass+1)]:
        w = weight[:,None]
        center = (z*w).sum(0)/w.sum()
        coef = torch.linalg.solve(u.T@(u*w)+12*torch.eye(x.size(1)), u.T@((z-center)*w))
        add('family', center+v@coef)
        add('family', normalize(q,p=1)@((x.T@(z*w)+12*center)/(x.T@w+12)))
    return {k:torch.stack(values,-1) for k,values in fields.items()}


def augment(data, additions):
    z,t,w,p,q,pq,_ = data
    train, query = torch.cat(additions[:-1]), additions[-1]
    mean, std = train.mean((0,1)), train.std((0,1)).clamp_min(1e-5)
    def expand(own, extra):
        f = ((extra-mean)/std).clamp(-6,6)
        return torch.cat([own, f-f.mean(1,keepdim=True)],-1)
    return ridge(expand(z,train),t,w.float(),p,expand(q,query),pq)


def profiles(c, ids):
    """Pool symptoms in ID-local annuli, excluding the center and all labels."""
    ids = torch.tensor(ids)
    x = c.binary[c.indices(ids.tolist())].sqrt()
    x /= x.sum(1, keepdim=True).sqrt()
    prefix = torch.cat([torch.zeros_like(x[:1]), x.cumsum(0)])
    rows = torch.arange(len(ids))
    left, right = rows, rows + 1
    fields = [x]
    for radius in RADII:
        lo = torch.searchsorted(ids, ids - radius)
        hi = torch.searchsorted(ids, ids + radius, right=True)
        total = (prefix[left] - prefix[lo]) + (prefix[hi] - prefix[right])
        count = left - lo + hi - right
        fields.append(total / count[:, None].clamp_min(1))
        left, right = lo, hi
    return torch.stack(fields, 1)


def fields(c, y, n, a, b, pool, prior, context, index):
    x = c.binary[c.indices(a)]
    truth = targets(y, a, n)
    z = truth * (6 / (5 + truth.sum(1, keepdim=True)))
    p = z.mean(0)
    center = z - p
    profile = x.T @ center / (x.sum(0)[:, None] + 20)
    train = context[index[a]]
    query = context[index[b]]
    own = query[:, 0]
    prevalence = p[pool]
    base = prior.clamp(.005, .9)
    evidence = []
    for i in range(1, len(RADII)+1):
        q = query[:, i]
        local = (q @ profile).gather(1, pool)
        # Estimate herb affinity to surrounding symptoms conditional on own symptoms.
        t = train[:, i]
        residual = center - train[:, 0] @ profile
        cross = (t.T @ residual) / (t.square().sum(0)[:, None] + 12)
        beyond = (q @ cross).gather(1, pool)
        repeat = (own * q).sum(1, keepdim=True)
        concentration = q.square().sum(1, keepdim=True)
        for value in (local, beyond):
            evidence.extend([value, value * base, value / (prevalence + .025).sqrt(),
                             value * repeat, value * concentration])
        evidence.extend([repeat * base, repeat * prevalence, concentration * base,
                         concentration * prevalence])
    return torch.stack(evidence, -1)


def correct(features, target, test, baseline, variant):
    # Keep relative prototype scores as a fixed offset.
    def design(v):
        if variant == 'affinity':
            v = v.unflatten(-1, (len(RADII), 14))[:, :, :, :5].flatten(2)
        return v - v.mean(1, keepdim=True)
    x, q = design(features), design(test)
    scale = x.std((0, 1)).clamp_min(1e-6)
    x = (x / scale).clamp(-10, 10).flatten(0, 1).double()
    q = (q / scale).clamp(-10, 10)
    gram = x.T @ x
    gram.diagonal().add_(.05 * len(x))
    coef = torch.linalg.solve(gram, x.T @ target.flatten().double())
    return baseline + q @ coef.float()


def predict(c, x, y, n, a, b, pools, priors, baseline, shuffle=False, stress=False,
            query_context=None):
    cohort = sorted(a + b)
    context = profiles(c, cohort)
    if shuffle:
        order = torch.randperm(len(cohort), generator=torch.Generator().manual_seed(2026))
        context[:, 1:] = context[order, 1:]
    index = torch.full((max(cohort)+1,), -1, dtype=torch.long)
    index[cohort] = torch.arange(len(cohort))
    features, targets_oof = [], []
    for j, (train, held) in enumerate([*inner_parts(a, x, y), (a, b)]):
        if j == 4 and stress:
            order = torch.randperm(len(b), generator=torch.Generator().manual_seed(2026))
            context[index[b], 1:] = context[index[b][order], 1:]
        inv = c.indices(held).unique(return_inverse=True)[1]
        pool = pools[j][inv]
        prior = priors[j][inv]
        if j == 4 and query_context is not None:
            context = context.clone()
            context[index[b]] = query_context
        f = fields(c, y, n, train, held, pool, prior, context, index)
        if j == 4:
            break
        actual = targets(y, held, n)
        residual = actual.gather(1, pool) * (6/(5+actual.sum(1, keepdim=True))) - prior
        features.append(f)
        targets_oof.append(residual - residual.mean(1, keepdim=True))
    return {key: correct(torch.cat(features), torch.cat(targets_oof), f, baseline, key)
            for key in ('affinity', 'conditional')}


def corroboration(c, a, b):
    # Require support from both directions, with the same symptom replicated.
    cohort = sorted(a+b)
    center = torch.tensor(b)+4
    table = torch.zeros(max(cohort)+9, c.binary.size(1))
    table[torch.tensor(cohort)+4] = c.binary[c.indices(cohort)]
    own = table[center]
    left, right = torch.zeros_like(own), torch.zeros_like(own)
    masks = {}
    for width, key in enumerate(('adjacent','bilateral','three','four'),1):
        left += table[center-width]
        right += table[center+width]
        masks[key] = (own*left*right).sum(1)>0
    return masks

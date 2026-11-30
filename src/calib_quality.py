"""Phase 3 deliverable: per-action quality cost + before/after examples."""
import pickle, random, numpy as np, pandas as pd
from fastfeat import FastExtractor, ALL
from edits import Edits, ARMS, quality
from watermark import detokenize
lm = pickle.load(open('../data/lm.pkl','rb')); ex = FastExtractor(lm); E = Edits(lm)
d = pd.read_csv('../data/dataset.csv'); wm = d[d.label==1].tokens.head(40).tolist()
LP = ALL.index("mean_logprob"); rng = random.Random(0)
print("synonym-capable vocab words:", len(E.syn))
rows = []
for arm in ARMS:
    q1, q10, q30, q60, fails = [], [], [], [], 0
    for s in wm:
        t0 = s.split(); toks, org = list(t0), list(range(len(t0))); lp0 = ex.extract(t0)[LP]
        for k in range(1, 61):
            r = E.apply(arm, toks, org, rng)
            if r is None: fails += 1; continue
            toks, org = r
            if k in (1, 10, 30, 60):
                q = quality(t0, toks, org, lp0, ex.extract(toks)[LP])
                {1: q1, 10: q10, 30: q30, 60: q60}[k].append(q)
    rows.append(dict(action=arm, Q_after_1=np.mean(q1), Q_after_10=np.mean(q10), Q_after_30=np.mean(q30),
                     Q_after_60=np.mean(q60), n_not_applicable=fails))
T = pd.DataFrame(rows); T.to_csv("../data/action_quality_cost.csv", index=False)
print(T.round(3).to_string(index=False))
print("\n--- before/after examples (3 edits each) ---")
t0 = wm[0].split()[:25]
for arm in ARMS:
    toks, org = list(t0), list(range(len(t0)))
    for _ in range(3):
        r = E.apply(arm, toks, org, rng)
        if r: toks, org = r
    print(f"[{arm}]\n  before: {detokenize(t0)}\n  after : {detokenize(toks)}")

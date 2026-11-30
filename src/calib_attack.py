import random, numpy as np, pandas as pd, time
from attack_env import *
from sklearn.model_selection import train_test_split
d = pd.read_csv('../data/dataset.csv')
_, te = train_test_split(d.index, test_size=0.2, stratify=d.label, random_state=0)   # same split as detectors
wm = [d.tokens[i].split() for i in te if d.label[i] == 1][:24]
rows = []
for fs in ['keyed', 'keyfree']:
    for m in ['LogReg', 'SVM-RBF', 'RandomForest', 'AdaBoost', 'GradBoost']:
        lm, ex, E, o = setup(fs, [m]); env = AttackEnv(o, ex, E, q_min=0.0, budget=120)
        rng = random.Random(1); t0 = time.time(); evk, evq, init_det = [], [], 0
        for t in wm:
            env.reset(t)
            if env.evaded: continue
            init_det += 1
            while not env.done: env.step(rng.choice(ARMS), rng)
            evk.append(env.k if env.success else np.nan); evq.append(env.Q if env.success else np.nan)
        evk, evq = np.array(evk), np.array(evq)
        rows.append(dict(fs=fs, det=m, detected=init_det, evaded_120=int(np.sum(~np.isnan(evk))),
                         med_edits=np.nanmedian(evk), med_Q=np.nanmedian(evq),
                         frac_Q_ge_065=np.mean(evq >= 0.65), frac_Q_ge_060=np.mean(evq >= 0.60), sec=round(time.time()-t0,1)))
print(pd.DataFrame(rows).round(3).to_string(index=False))

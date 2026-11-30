"""Cached feature extraction + black-box detector oracle (fast path for attack loops)."""
import math, hashlib, pickle, warnings, numpy as np, joblib
from features import KEYED, KEYFREE
warnings.filterwarnings("ignore")
ALL = KEYED + KEYFREE

class FastExtractor:
    def __init__(self, lm, key=42, gamma=0.5):
        self.lm, self.key, self.gamma = lm, key, gamma
        self.ctx_cache, self.green_cache = {}, {}
        self.tot = sum(lm.uni.values())
        self.top100 = set(w for w, _ in lm.uni.most_common(100))
        self.lf = {}

    def green(self, p, t):
        k = (p, t); v = self.green_cache.get(k)
        if v is None:
            h = hashlib.sha256(f"{self.key}|{p}|{t}".encode()).digest()
            v = (int.from_bytes(h[:4], "big") / 2**32) < self.gamma
            self.green_cache[k] = v
        return v

    def ctx(self, a, b):
        k = (a, b); v = self.ctx_cache.get(k)
        if v is None:
            d = self.lm.next_dist(a, b)
            v = (d, -sum(p * math.log(p) for p in d.values()))
            self.ctx_cache[k] = v
        return v

    def extract(self, tokens):
        g = self.gamma
        flags = [self.green(p, t) for p, t in zip(tokens, tokens[1:])]
        T, gs = len(flags), sum(flags)
        sd = math.sqrt(T * g * (1 - g))
        z = (gs - g * T) / sd
        wz = []
        for s in range(0, max(1, T - 50 + 1), 10):
            w = flags[s:s + 50]; n = len(w)
            wz.append((sum(w) - g * n) / math.sqrt(n * g * (1 - g)))
        lps, ents = [], []
        for a, b, c in zip(tokens, tokens[1:], tokens[2:]):
            d, e = self.ctx(a, b)
            lps.append(math.log(d.get(c, 1e-6))); ents.append(e)
        words = [t for t in tokens if t.isalpha()]
        bg = list(zip(tokens, tokens[1:]))
        lfs = []
        for t in tokens:
            v = self.lf.get(t)
            if v is None:
                v = math.log((self.lm.uni[t] + 1) / self.tot); self.lf[t] = v
            lfs.append(v)
        return np.array([
            z, gs / T, max(wz), min(wz),
            np.mean(lps), np.std(lps), len(set(tokens)) / len(tokens),
            1 - len(set(bg)) / len(bg),
            np.mean([len(w) for w in words]) if words else 0.0,
            1 - len(words) / len(tokens), np.mean(lfs),
            np.mean([t in self.top100 for t in tokens]), np.mean(ents)])

def _fast_predictor(clf):
    """Exact, low-overhead single-row P(class=1) for RF / AdaBoost-stumps; generic otherwise."""
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    if isinstance(clf, RandomForestClassifier):
        trees = [e.tree_ for e in clf.estimators_]
        def f(xs):
            X = xs.reshape(1, -1).astype(np.float32); acc = 0.0
            for t in trees:
                v = t.predict(X)[0]; acc += v[1] / v.sum()
            return acc / len(trees)
        return f
    if isinstance(clf, AdaBoostClassifier) and all(e.tree_.node_count == 3 for e in clf.estimators_):
        feat = np.array([e.tree_.feature[0] for e in clf.estimators_])
        thr = np.array([e.tree_.threshold[0] for e in clf.estimators_])
        cl = np.array([[np.argmax(e.tree_.value[e.tree_.children_left[0]][0]),
                        np.argmax(e.tree_.value[e.tree_.children_right[0]][0])] for e in clf.estimators_])
        w = clf.estimator_weights_
        def f(xs):
            x32 = xs.astype(np.float32)
            go_left = x32[feat] <= thr
            pred1 = np.where(go_left, cl[:, 0], cl[:, 1]) == 1
            dec = 2 * np.sum(np.where(pred1, w, -w)) / w.sum()
            return clf._compute_proba_from_decision(np.array([dec]), 2)[0, 1]
        return f
    return lambda xs: clf.predict_proba(xs.reshape(1, -1))[0, 1]

class Oracle:
    """Black-box detector: text features -> P(watermarked). Attacker only sees p."""
    def __init__(self, fset, models, extractor):
        self.ex, self.fset = extractor, fset
        cols = {"keyed": KEYED, "keyfree": KEYFREE, "combined": KEYED + KEYFREE}[fset]
        self.idx = [ALL.index(c) for c in cols]
        self.parts = []
        for m in models:
            pipe = joblib.load(f"../models/{fset}_{m}.joblib")
            clf = pipe.named_steps["sc"], pipe.named_steps["clf"]
            self.parts.append((clf[0].mean_, clf[0].scale_, _fast_predictor(clf[1]), clf[1]))
        self.name = models[0] if len(models) == 1 else "Ensemble"
        self.queries = 0

    def p_from_feats(self, f):
        x = f[self.idx]
        ps = [fp((x - mu) / sc) for mu, sc, fp, _ in self.parts]
        return float(np.mean(ps))

    def p(self, tokens):
        self.queries += 1
        return self.p_from_feats(self.ex.extract(tokens))

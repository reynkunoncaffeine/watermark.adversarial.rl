"""Phase 4: K-armed bandit attackers (epsilon-greedy, UCB1) + episode runner."""
import math, random, numpy as np
from edits import ARMS

class Bandit:
    def __init__(self, kind, rng, K=len(ARMS), eps0=0.3, eps_min=0.05, decay=0.995, c=0.05, fixed_arm=None):
        self.kind, self.rng, self.K = kind, rng, K
        self.n, self.mean, self.t = np.zeros(K), np.zeros(K), 0
        self.eps0, self.eps_min, self.decay, self.c, self.fixed = eps0, eps_min, decay, c, fixed_arm
    def _argmax(self, v):
        m = np.max(v); return self.rng.choice([i for i in range(self.K) if v[i] >= m - 1e-12])
    def select(self):
        if self.kind == "random": return self.rng.randrange(self.K)
        if self.kind == "fixed":  return self.fixed
        if self.kind == "eps":
            eps = max(self.eps_min, self.eps0 * self.decay ** self.t)
            return self.rng.randrange(self.K) if self.rng.random() < eps else self._argmax(self.mean)
        if self.kind == "ucb":
            if (self.n == 0).any(): return int(np.argmin(self.n))
            return self._argmax(self.mean + self.c * np.sqrt(2 * math.log(self.t + 1) / self.n))
    def update(self, a, r):
        self.t += 1; self.n[a] += 1; self.mean[a] += (r - self.mean[a]) / self.n[a]

def run_episodes(env, texts, rng, choose, update=None, disc=None, trans=None, pulls=None, r_succ=2.0):
    """Run one attack episode per text. choose(env)->arm; update(arm,reward) for online learners.
    If disc/trans given, logs (s,a,r,s') transitions for model-based learning."""
    recs = []
    for t in texts:
        p0 = env.reset(t); rec = dict(p0=p0, detected=p0 >= 0.5, k=0, Q=1.0, p=p0, success=False, tokens=None, tokens0=" ".join(env.t0))
        if p0 >= 0.5:
            while not env.done:
                s = disc(env) if disc else None
                a = choose(env); r = env.step(a, rng)
                if update: update(a, r)
                if pulls is not None: pulls.append((a, r))
                if trans is not None:
                    if env.done: s2, rr = (disc.EVADED if env.success else disc.FAIL), r + (r_succ if env.success else 0.0)
                    else: s2, rr = disc(env), r
                    trans.append((s, a, rr, s2))
            rec.update(k=env.k, Q=env.Q, p=env.p, success=env.success, tokens=" ".join(env.toks))
        recs.append(rec)
    return recs

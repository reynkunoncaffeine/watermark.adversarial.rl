"""Black-box attack environment shared by the bandit and MDP attackers."""
import math, random, pickle, numpy as np
from fastfeat import FastExtractor, Oracle, ALL
from edits import Edits, ARMS, quality

LP = ALL.index("mean_logprob")
def logit(p, eps=1e-12):
    p = min(max(p, eps), 1 - eps); return math.log(p / (1 - p))

class AttackEnv:
    """State of one attack episode on one watermarked text.
    Attacker observes ONLY: detector probability p and its own quality Q."""
    def __init__(self, oracle, ex, edits, q_min=0.65, budget=60, lam=1.5):
        self.o, self.ex, self.E = oracle, ex, edits
        self.q_min, self.B, self.lam = q_min, budget, lam

    def reset(self, tokens):
        self.t0 = list(tokens); self.toks = list(tokens); self.org = list(range(len(tokens)))
        f = self.ex.extract(self.toks); self.lp0 = f[LP]
        self.p = self.o.p_from_feats(f); self.s = logit(self.p); self.s0 = max(self.s, 1.0)
        self.Q, self.k, self.evaded, self.done, self.success = 1.0, 0, self.p < 0.5, False, False
        return self.p

    def step(self, arm, rng):
        if not isinstance(arm, str): arm = ARMS[int(arm)]          # bandit/MDP pass arm indices
        r = self.E.apply(arm, self.toks, self.org, rng)
        self.k += 1
        if r is None:                      # action not applicable: wasted pull
            reward, evad = 0.0, False
        else:
            self.toks, self.org = r
            f = self.ex.extract(self.toks)
            p_new = self.o.p_from_feats(f); s_new = logit(p_new)
            q_new = quality(self.t0, self.toks, self.org, self.lp0, f[LP])
            reward = (self.s - s_new) / self.s0 - self.lam * (self.Q - q_new)
            self.p, self.s, self.Q = p_new, s_new, q_new
        self.evaded = self.p < 0.5
        if self.Q < self.q_min:            self.done = True                      # quality budget blown
        elif self.evaded:                  self.done, self.success = True, True  # evaded within quality
        elif self.k >= self.B:             self.done = True
        return reward

def setup(fset, models, seed=0):
    lm = pickle.load(open('../data/lm.pkl', 'rb')); ex = FastExtractor(lm)
    return lm, ex, Edits(lm), Oracle(fset, models, ex)

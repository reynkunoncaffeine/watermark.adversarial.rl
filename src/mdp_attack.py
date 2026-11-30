"""Phase 5: model-based MDP attacker. State = (confidence-bin, quality-bin, edits-bin);
transitions/rewards estimated from rollouts; solved by Value Iteration and Policy Iteration."""
import numpy as np
from edits import ARMS

class Discretizer:
    NF, NQ, NK = 5, 4, 5
    def __init__(self, s_ref, q_min, budget):
        self.s_ref, self.q_min, self.B = max(s_ref, 1.0), q_min, budget
        self.n = self.NF * self.NQ * self.NK; self.EVADED, self.FAIL = self.n, self.n + 1
    def parts(self, env):
        f = env.s / self.s_ref
        fb = 4 if f >= .8 else 3 if f >= .6 else 2 if f >= .4 else 1 if f >= .2 else 0
        qb = int(min(self.NQ - 1, max(0, (env.Q - self.q_min) / (1 - self.q_min) * self.NQ)))
        kb = min(self.NK - 1, env.k * self.NK // self.B)
        return fb, qb, kb
    def __call__(self, env):
        fb, qb, kb = self.parts(env); return fb * self.NQ * self.NK + qb * self.NK + kb
    def decode(self, s): return s // (self.NQ * self.NK), (s // self.NK) % self.NQ, s % self.NK

class MDP:
    def __init__(self, disc, K=len(ARMS), alpha=1.0, gamma=0.95):
        self.d, self.K, self.alpha, self.gamma = disc, K, alpha, gamma
    def fit(self, transitions):
        S, K = self.d.n, self.K; T = S + 2
        N = np.zeros((S, K, T)); Rs = np.zeros((S, K)); n = np.zeros((S, K))
        ra, rn = np.zeros(K), np.zeros(K)
        for s, a, r, s2 in transitions:
            N[s, a, s2] += 1; Rs[s, a] += r; n[s, a] += 1; ra[a] += r; rn[a] += 1
        Rbar = ra / np.maximum(rn, 1)                       # pooled per-arm reward prior
        P, R = np.zeros((S, K, T)), np.zeros((S, K))
        for s in range(S):
            fb, qb, kb = self.d.decode(s)
            prior = fb * self.d.NQ * self.d.NK + qb * self.d.NK + min(self.d.NK - 1, kb + 1)
            for a in range(K):
                P[s, a] = N[s, a]; P[s, a, prior] += self.alpha          # Laplace-style prior: "one more edit, same level"
                P[s, a] /= n[s, a] + self.alpha
                R[s, a] = (Rs[s, a] + self.alpha * Rbar[a]) / (n[s, a] + self.alpha)
        self.P, self.R, self.n_sa = P, R, n
        return self
    def _q(self, V):                                          # V over S non-terminal states; terminals = 0
        Vt = np.concatenate([V, [0.0, 0.0]])
        return self.R + self.gamma * self.P @ Vt
    def value_iteration(self, tol=1e-8, max_iter=5000):
        V = np.zeros(self.d.n)
        for it in range(1, max_iter + 1):
            Vn = self._q(V).max(axis=1)
            if np.max(np.abs(Vn - V)) < tol: V = Vn; break
            V = Vn
        return V, self._q(V).argmax(axis=1), it
    def policy_iteration(self, max_iter=200):
        S = self.d.n; pi = np.zeros(S, dtype=int)
        for it in range(1, max_iter + 1):
            Ppi = self.P[np.arange(S), pi][:, :S]; Rpi = self.R[np.arange(S), pi]
            V = np.linalg.solve(np.eye(S) - self.gamma * Ppi, Rpi)       # policy evaluation (exact)
            new = self._q(V).argmax(axis=1)
            # keep current action on ties to guarantee termination
            qv = self._q(V); keep = np.isclose(qv[np.arange(S), pi], qv.max(axis=1))
            new = np.where(keep, pi, new)
            if np.array_equal(new, pi): break
            pi = new
        return V, pi, it

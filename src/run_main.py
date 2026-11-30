"""Phases 4-6 main experiment: all attackers vs one detector, multiple seeds."""
import sys, random, time, pickle, copy, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from attack_env import AttackEnv, setup, logit, ARMS
from bandit_attack import Bandit, run_episodes
from mdp_attack import Discretizer, MDP

Q_MIN, BUDGET, LAM, R_SUCC, GAMMA = 0.60, 100, 1.5, 2.0, 0.95

def load_pools():
    d = pd.read_csv('../data/dataset.csv')
    _, te = train_test_split(d.index, test_size=0.2, stratify=d.label, random_state=0)
    wm = [d.tokens[i].split() for i in te if d.label[i] == 1]
    plain = [d.tokens[i].split() for i in te if d.label[i] == 0]
    return wm[:100], wm[100:], plain[:100]          # attacker-train pool, attacker-eval pool, plain negatives

def metrics(recs, plain_p):
    det = [r for r in recs if r["detected"]]
    succ = [r for r in det if r["success"]]
    pos0, pos1 = np.array([r["p0"] for r in recs]), np.array([r["p"] for r in recs])
    y = np.r_[np.ones(len(recs)), np.zeros(len(plain_p))]
    fpr = float(np.mean(plain_p >= 0.5))
    rb, ra = float(np.mean(pos0 >= .5)), float(np.mean(pos1 >= .5))
    return dict(n_detected=len(det), success_rate=len(succ) / max(1, len(det)),
                edits_success=np.mean([r["k"] for r in succ]) if succ else np.nan,
                Q_success=np.mean([r["Q"] for r in succ]) if succ else np.nan,
                Q_all=np.mean([r["Q"] for r in det]) if det else np.nan,
                edits_all=np.mean([r["k"] for r in det]) if det else np.nan,
                auc_before=roc_auc_score(y, np.r_[pos0, plain_p]), auc_after=roc_auc_score(y, np.r_[pos1, plain_p]),
                recall_before=rb, recall_after=ra, fpr=fpr,
                prec_before=rb / (rb + fpr + 1e-12), prec_after=ra / (ra + fpr + 1e-12))

def run_detector(fs, models, seeds=5, n_tr=30, n_extra=300, n_ev=30, tag=None, verbose=True, pools=None):
    lm, ex, E, o = setup(fs, models)
    tag = tag or f"{fs}_{o.name}"
    trp, evp, plain = pools or load_pools()
    plain_p = np.array([o.p(t) for t in plain])
    tr_det = [t for t in trp if o.p(t) >= 0.5]
    s_ref = float(np.median([logit(o.p(t)) for t in tr_det]))
    env = AttackEnv(o, ex, E, Q_MIN, BUDGET, LAM); disc = Discretizer(s_ref, Q_MIN, BUDGET)
    rows, store = [], dict(tag=tag, fs=fs, det=o.name, s_ref=s_ref, episodes={}, arm_means={}, mdp={}, pulls={})
    for seed in range(seeds):
        t0 = time.time(); rng = random.Random(1000 + seed)
        tr = rng.sample(tr_det, min(n_tr, len(tr_det))); extra = rng.choices(tr_det, k=n_extra)
        ev = rng.sample(evp, n_ev); trans, pulls = [], {}
        # ---- training phase (online learning on attacker-train pool) ----
        b_rand = Bandit("random", rng); pulls["random"] = []
        run_episodes(env, tr, rng, lambda e: b_rand.select(), b_rand.update, disc, trans, pulls["random"], R_SUCC)
        rew = np.array([r for _, r in pulls["random"]]); c_ucb = float(rew.std()) if len(rew) > 1 else 0.05
        fixed_arm = int(np.argmax(b_rand.mean))
        b_eps = Bandit("eps", rng); pulls["eps"] = []
        run_episodes(env, tr, rng, lambda e: b_eps.select(), b_eps.update, disc, trans, pulls["eps"], R_SUCC)
        b_ucb = Bandit("ucb", rng, c=c_ucb); pulls["ucb"] = []
        run_episodes(env, tr, rng, lambda e: b_ucb.select(), b_ucb.update, disc, trans, pulls["ucb"], R_SUCC)
        b_x = Bandit("random", rng)
        run_episodes(env, extra, rng, lambda e: b_x.select(), None, disc, trans, None, R_SUCC)
        # ---- MDP: fit model, solve with VI and PI ----
        mdp = MDP(disc, alpha=1.0, gamma=GAMMA).fit(trans)
        Vv, pi_v, it_v = mdp.value_iteration(); Vp, pi_p, it_p = mdp.policy_iteration()
        agree = float(np.mean(pi_v == pi_p)); Vdiff = float(np.max(np.abs(Vv - Vp)))
        # ---- evaluation phase (held-out eval pool, frozen MDP policy, online-warm-started bandits) ----
        att = {"random": (Bandit("random", rng), True), "fixed": (Bandit("fixed", rng, fixed_arm=fixed_arm), True),
               "eps": (copy.deepcopy(b_eps), True), "ucb": (copy.deepcopy(b_ucb), True), "mdp": (None, False)}
        for name, (b, online) in att.items():
            r2 = random.Random(5000 + seed)
            if name == "mdp": recs = run_episodes(env, ev, r2, lambda e: int(pi_p[disc(e)]))
            else:             recs = run_episodes(env, ev, r2, lambda e, b=b: b.select(), b.update)
            m = metrics(recs, plain_p); m.update(fs=fs, det=o.name, attacker=name, seed=seed); rows.append(m)
            store["episodes"][(name, seed)] = recs
        store["arm_means"][seed] = dict(random=b_rand.mean.copy(), eps=b_eps.mean.copy(), ucb=b_ucb.mean.copy(),
                                         eps_n=b_eps.n.copy(), ucb_n=b_ucb.n.copy(), fixed=fixed_arm)
        store["mdp"][seed] = dict(pi=pi_p, V=Vp, it_vi=it_v, it_pi=it_p, agree=agree, Vdiff=Vdiff,
                                  coverage=float(np.mean(mdp.n_sa > 0)), n_trans=len(trans))
        if seed == 0: store["pulls"] = pulls
        if verbose:
            print(f"[{tag}] seed {seed} done {time.time()-t0:.0f}s | VI {it_v} it, PI {it_p} it, policy agree {agree:.2f} | "
                  + " ".join(f"{r['attacker']}={r['success_rate']:.2f}" for r in rows[-5:]), flush=True)
    store["plain_p"] = plain_p
    pickle.dump(store, open(f"../data/main_{tag}.pkl", "wb"))
    pd.DataFrame(rows).to_csv(f"../data/main_{tag}.csv", index=False)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    fs, det = sys.argv[1], sys.argv[2]
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    df = run_detector(fs, [det], seeds=seeds)
    print(df.groupby("attacker")[["success_rate", "edits_success", "Q_success", "auc_before", "auc_after"]].mean().round(3))

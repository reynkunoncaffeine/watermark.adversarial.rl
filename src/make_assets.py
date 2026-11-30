"""Build all result tables and figures for the report."""
import glob, os, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from edits import ARMS
D, FG = "../data/", "../figures/"
MODELS = ["LogReg", "SVM-RBF", "RandomForest", "AdaBoost", "GradBoost"]
ATT = ["random", "fixed", "eps", "ucb", "mdp"]
ATT_LABEL = dict(random="Random", fixed="Fixed best arm", eps="eps-greedy", ucb="UCB1", mdp="MDP (VI/PI)")
COL = dict(random="#9e9e9e", fixed="#6baed6", eps="#fd8d3c", ucb="#31a354", mdp="#d62728")
ABBR = dict(synonym="SYN", swap_adjacent="SWa", swap_distant="SWd", delete="DEL", insert_filler="INS", lm_resample="RES", punct="PUN")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

def load_main(det_list=MODELS, suffix=""):
    out = []
    for fs in ("keyed", "keyfree"):
        for m in det_list:
            f = f"{D}main_{fs}_{m}{suffix}.csv"
            if os.path.exists(f): out.append(pd.read_csv(f))
    return pd.concat(out) if out else pd.DataFrame()

def summary(df):
    g = df.groupby(["fs", "det", "attacker"])
    cols = ["success_rate", "edits_success", "Q_success", "Q_all", "auc_before", "auc_after", "recall_before", "recall_after", "fpr"]
    m, s = g[cols].mean(), g[cols].std()
    out = m.join(s, rsuffix="_sd").reset_index(); return out

M = load_main(); S = summary(M); S.to_csv(D + "T1_attack_summary.csv", index=False)
print("main detectors loaded:", sorted(set(zip(M.fs, M.det))))

# ---------- F1 success rates ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, fs in zip(axes, ("keyed", "keyfree")):
    dets = [m for m in MODELS if ((S.fs == fs) & (S.det == m)).any()]
    w = 0.16
    for j, a in enumerate(ATT):
        v = [S[(S.fs == fs) & (S.det == m) & (S.attacker == a)].success_rate.iloc[0] for m in dets]
        e = [S[(S.fs == fs) & (S.det == m) & (S.attacker == a)].success_rate_sd.iloc[0] for m in dets]
        ax.bar(np.arange(len(dets)) + (j - 2) * w, v, w, yerr=e, color=COL[a], label=ATT_LABEL[a], capsize=1.5, error_kw=dict(lw=.6))
    ax.set_xticks(range(len(dets))); ax.set_xticklabels(dets, rotation=15); ax.set_title(f"{fs} detectors"); ax.set_ylim(0, 1.08)
axes[0].set_ylabel("Attack success rate (Q >= 0.60)")
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, ncol=5, fontsize=8, loc="lower center", frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FG + "fig_success_rates.png", dpi=150); plt.close(fig)

# ---------- F2 AUC before / after ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
for ax, fs in zip(axes, ("keyed", "keyfree")):
    dets = [m for m in MODELS if ((S.fs == fs) & (S.det == m)).any()]; w = 0.22
    b = [S[(S.fs == fs) & (S.det == m) & (S.attacker == "ucb")].auc_before.iloc[0] for m in dets]
    ax.bar(np.arange(len(dets)) - w, b, w, color="#bdbdbd", label="before attack")
    for j, a in enumerate(("random", "ucb", "mdp")):
        v = [S[(S.fs == fs) & (S.det == m) & (S.attacker == a)].auc_after.iloc[0] for m in dets]
        ax.bar(np.arange(len(dets)) + j * w, v, w, color=COL[a], label=f"after {ATT_LABEL[a]}")
    ax.axhline(.5, color="k", lw=.6, ls="--"); ax.set_xticks(range(len(dets))); ax.set_xticklabels(dets, rotation=15); ax.set_title(f"{fs} detectors"); ax.set_ylim(0.4, 1.02)
axes[0].set_ylabel("ROC-AUC (attacked watermarked vs plain)"); axes[0].legend(fontsize=7, loc="lower left"); fig.tight_layout(); fig.savefig(FG + "fig_auc_before_after.png", dpi=150); plt.close(fig)

# ---------- F3 bandit learning curves + arm frequencies ----------
show = [("keyed", "LogReg"), ("keyed", "GradBoost"), ("keyfree", "SVM-RBF")]
show = [x for x in show if os.path.exists(f"{D}main_{x[0]}_{x[1]}.pkl")]
if show:
    fig, axes = plt.subplots(len(show), 3, figsize=(13, 3.1 * len(show)))
    axes = np.atleast_2d(axes)
    for r, (fs, m) in enumerate(show):
        st = pickle.load(open(f"{D}main_{fs}_{m}.pkl", "rb")); best = st["arm_means"][0]["random"].max()
        for a, lab in (("random", "Random"), ("eps", "eps-greedy"), ("ucb", "UCB1")):
            rew = np.array([x[1] for x in st["pulls"][a]]); c = COL["random" if a == "random" else a]
            axes[r, 0].plot(np.cumsum(rew), color=c, label=lab); axes[r, 1].plot(np.arange(1, len(rew) + 1) * best - np.cumsum(rew), color=c, label=lab)
        axes[r, 0].set_title(f"{fs}/{m}: cumulative reward (seed 0, training)"); axes[r, 1].set_title("pseudo-regret vs best arm (random-run estimate)")
        n_eps = np.mean([st["arm_means"][s]["eps_n"] / st["arm_means"][s]["eps_n"].sum() for s in range(5)], axis=0)
        n_ucb = np.mean([st["arm_means"][s]["ucb_n"] / st["arm_means"][s]["ucb_n"].sum() for s in range(5)], axis=0)
        x = np.arange(len(ARMS)); axes[r, 2].bar(x - .2, n_eps, .4, color=COL["eps"], label="eps-greedy"); axes[r, 2].bar(x + .2, n_ucb, .4, color=COL["ucb"], label="UCB1")
        axes[r, 2].set_xticks(x); axes[r, 2].set_xticklabels([ABBR[a] for a in ARMS]); axes[r, 2].set_title("arm selection frequency (mean of 5 seeds)")
        axes[r, 0].set_xlabel("pull"); axes[r, 1].set_xlabel("pull")
    axes[0, 0].legend(fontsize=7); axes[0, 2].legend(fontsize=7); fig.tight_layout(); fig.savefig(FG + "fig_bandit_curves.png", dpi=150); plt.close(fig)

# ---------- F4 MDP policy table ----------
cmap = dict(zip(ARMS, plt.cm.tab10(np.arange(len(ARMS)))))
for fs, m in [("keyed", "LogReg"), ("keyfree", "SVM-RBF")]:
    f = f"{D}main_{fs}_{m}.pkl"
    if not os.path.exists(f): continue
    st = pickle.load(open(f, "rb")); pi = st["mdp"][0]["pi"]; V = st["mdp"][0]["V"]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.4), sharey=True)
    for kb, ax in enumerate(axes):
        for fb in range(5):
            for qb in range(4):
                s = fb * 20 + qb * 5 + kb; a = ARMS[pi[s]]
                ax.add_patch(plt.Rectangle((qb, fb), 1, 1, color=cmap[a], alpha=.55)); ax.text(qb + .5, fb + .5, ABBR[a], ha="center", va="center", fontsize=8)
        ax.set_xlim(0, 4); ax.set_ylim(0, 5); ax.set_xticks(np.arange(4) + .5); ax.set_xticklabels(["Q low", "", "", "Q high"], fontsize=7)
        ax.set_title(f"edits used: {kb * 20}-{kb * 20 + 19}", fontsize=8); ax.set_yticks(np.arange(5) + .5); ax.set_yticklabels(["<0.2", "0.2-.4", ".4-.6", ".6-.8", ">=.8"], fontsize=7)
    axes[0].set_ylabel("detector margin (fraction of initial)"); fig.suptitle(f"Learned MDP policy: {fs}/{m} (seed 0, Policy Iteration)", fontsize=10); fig.tight_layout(); fig.savefig(FG + f"fig_mdp_policy_{fs}_{m}.png", dpi=150); plt.close(fig)

# MDP solver diagnostics + policy composition
rows = []
for f in sorted(glob.glob(D + "main_*.pkl")):
    st = pickle.load(open(f, "rb"))
    if any(x in st["tag"] for x in ("Ensemble", "-AT", "sens_")): continue
    for s, mm in st["mdp"].items():
        h = np.bincount(mm["pi"], minlength=7) / len(mm["pi"])
        rows.append(dict(fs=st["fs"], det=st["det"], seed=s, it_vi=mm["it_vi"], it_pi=mm["it_pi"], vi_pi_policy_agree=mm["agree"], max_V_diff=mm["Vdiff"], sa_coverage=mm["coverage"], n_transitions=mm["n_trans"], **{f"pi_{ABBR[a]}": h[i] for i, a in enumerate(ARMS)}))
if rows: pd.DataFrame(rows).to_csv(D + "T_mdp_diagnostics.csv", index=False)

# ---------- F5/F6 success vs budget, vs quality ----------
for fs in ("keyed", "keyfree"):
    files = [f for m in MODELS for f in [f"{D}main_{fs}_{m}.pkl"] if os.path.exists(f)]
    if not files: continue
    eps = {a: [] for a in ATT}
    for f in files:
        st = pickle.load(open(f, "rb"))
        for (a, s), recs in st["episodes"].items(): eps[a] += [r for r in recs if r["detected"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for a in ATT:
        R = eps[a]; n = len(R)
        axes[0].plot(np.arange(0, 101), [np.mean([r["success"] and r["k"] <= b for r in R]) for b in range(101)], color=COL[a], label=ATT_LABEL[a])
        thr = np.linspace(0.6, 1.0, 41); axes[1].plot(thr, [np.mean([r["success"] and r["Q"] >= t for r in R]) for t in thr], color=COL[a], label=ATT_LABEL[a])
    axes[0].set_xlabel("edit budget"); axes[0].set_ylabel("fraction of attacks that evade"); axes[0].set_title(f"{fs}: success vs edit budget")
    axes[1].set_xlabel("required minimum text quality Q"); axes[1].set_title(f"{fs}: quality-vs-evasion trade-off"); axes[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(FG + f"fig_tradeoff_{fs}.png", dpi=150); plt.close(fig)

# ---------- Rankings, win counts ----------
if len(S):
    rk = S[S.attacker.isin(["ucb", "mdp"])].groupby(["fs", "det"]).agg(success=("success_rate", "mean"), edits=("edits_success", "mean"), Q=("Q_success", "mean"), auc_after=("auc_after", "mean")).reset_index()
    rk["robustness_rank"] = rk.groupby("fs").success.rank(method="min"); rk.to_csv(D + "T2_robustness_ranking.csv", index=False)
    wins = []
    for a, b in [("ucb", "random"), ("eps", "random"), ("mdp", "random"), ("mdp", "ucb"), ("mdp", "eps"), ("ucb", "fixed")]:
        P = M.pivot_table(index=["fs", "det", "seed"], columns="attacker", values="success_rate")
        wins.append(dict(A=a, B=b, mean_diff=(P[a] - P[b]).mean(), sd_diff=(P[a] - P[b]).std(), A_better=int((P[a] > P[b]).sum()), tie=int((P[a] == P[b]).sum()), B_better=int((P[a] < P[b]).sum()), cells=len(P)))
    pd.DataFrame(wins).to_csv(D + "T_paired_comparisons.csv", index=False)
print("assets (stage 1) done")

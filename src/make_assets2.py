"""Stage-2 assets: transfer, ensemble, adversarial training, sensitivity, cluster tables/figures."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D, FG = "../data/", "../figures/"
MODELS = ["LogReg", "SVM-RBF", "RandomForest", "AdaBoost", "GradBoost"]
COL = dict(random="#9e9e9e", fixed="#6baed6", eps="#fd8d3c", ucb="#31a354", mdp="#d62728")
LAB = dict(random="Random", fixed="Fixed best arm", eps="eps-greedy", ucb="UCB1", mdp="MDP")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
def rd(f): return pd.read_csv(D + f) if os.path.exists(D + f) else None

# ---- transfer heatmaps ----
t = rd("transfer.csv")
if t is not None:
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.4))
    for i, fs in enumerate(("keyed", "keyfree")):
        for j, (a, nm) in enumerate((("mdp", "MDP policy"), ("ucb_arm", "UCB best arm"))):
            P = t[(t.fs == fs) & (t.attacker == a)].pivot_table(index="source", columns="target", values="success_rate").loc[MODELS, MODELS]
            ax = axes[i, j]; im = ax.imshow(P.values, vmin=0, vmax=1, cmap="RdYlGn_r")
            ax.set_xticks(range(5)); ax.set_xticklabels(MODELS, rotation=30, fontsize=7); ax.set_yticks(range(5)); ax.set_yticklabels(MODELS, fontsize=7)
            for (r, c), v in np.ndenumerate(P.values): ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7)
            ax.set_title(f"{fs}: {nm}"); ax.set_xlabel("target detector"); ax.set_ylabel("source (trained against)")
    fig.tight_layout(); fig.savefig(FG + "fig_transfer.png", dpi=150); plt.close(fig)
    T = t.groupby(["fs", "attacker"]).apply(lambda g: pd.Series(dict(
        native=g[g.source == g.target].success_rate.mean(), transferred=g[g.source != g.target].success_rate.mean()))).reset_index()
    T.to_csv(D + "T_transfer_summary.csv", index=False)

# ---- ensemble vs singles ----
rows = []
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, fs in zip(axes, ("keyed", "keyfree")):
    e = rd(f"main_{fs}_Ensemble.csv")
    if e is None: continue
    singles = pd.concat([rd(f"main_{fs}_{m}.csv") for m in MODELS])
    atts = ["random", "eps", "ucb", "mdp"]; w = .27
    sm = singles.groupby("attacker").success_rate.mean(); sw = singles.groupby("attacker").success_rate.min(); sb = singles.groupby("attacker").success_rate.max()
    em = e.groupby("attacker").success_rate.mean()
    ax.bar(np.arange(4) - w / 2, [sm[a] for a in atts], w, color="#bdbdbd", label="mean of 5 single detectors")
    ax.bar(np.arange(4) + w / 2, [em[a] for a in atts], w, color="#d62728", label="soft-vote ensemble")
    ax.set_xticks(range(4)); ax.set_xticklabels([LAB[a] for a in atts]); ax.set_title(fs); ax.set_ylim(0, 1.25)
    for a in atts: rows.append(dict(fs=fs, attacker=a, singles_mean=sm[a], singles_min=sw[a], singles_max=sb[a], ensemble=em[a]))
axes[0].set_ylabel("attack success rate"); axes[0].legend(fontsize=7, loc="upper left", ncol=2); fig.tight_layout(); fig.savefig(FG + "fig_ensemble.png", dpi=150); plt.close(fig)
pd.DataFrame(rows).to_csv(D + "T_ensemble.csv", index=False)

# ---- adversarial training ----
rows = []
for fs in ("keyed", "keyfree"):
    for m in MODELS:
        a, b = rd(f"main_{fs}_{m}.csv"), rd(f"main_{fs}_{m}-AT.csv")
        if b is None: continue
        for att in ("random", "ucb", "mdp"):
            x, y = a[a.attacker == att], b[b.attacker == att]
            rows.append(dict(fs=fs, model=m, attacker=att, succ_before=x.success_rate.mean(), succ_after=y.success_rate.mean(),
                             edits_before=x.edits_success.mean(), edits_after=y.edits_success.mean(), Q_before=x.Q_success.mean(), Q_after=y.Q_success.mean(),
                             recall_after_attack_before=x.recall_after.mean(), recall_after_attack_AT=y.recall_after.mean(), fpr_before=x.fpr.mean(), fpr_AT=y.fpr.mean()))
AT = pd.DataFrame(rows)
if len(AT):
    AT.to_csv(D + "T_advtrain.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    for ax, fs in zip(axes, ("keyed", "keyfree")):
        s = AT[(AT.fs == fs) & (AT.attacker == "mdp")]; ms = list(s.model); x = np.arange(len(ms))
        ax.bar(x - .2, s.succ_before, .4, color="#d62728", label="standard detector"); ax.bar(x + .2, s.succ_after, .4, color="#1a3c6e", label="adversarially trained")
        ax.set_xticks(x); ax.set_xticklabels(ms, rotation=15); ax.set_title(f"{fs}: MDP attack success"); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("success rate"); axes[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(FG + "fig_advtrain.png", dpi=150); plt.close(fig)

# ---- sensitivity ----
s = rd("sensitivity.csv")
if s is not None:
    s = s.groupby(["fs", "delta", "ntok", "attacker"]).agg(success=("success_rate", "mean"), sd=("success_rate", "std"), edits=("edits_success", "mean"), clean_auc=("clean_auc", "first")).reset_index()
    s.to_csv(D + "T_sensitivity.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2))
    for i, fs in enumerate(("keyed", "keyfree")):
        for att in ("random", "ucb", "mdp"):
            a = s[(s.fs == fs) & (s.attacker == att) & (s.ntok == 200)].sort_values("delta"); axes[i, 0].plot(a.delta, a.success, "o-", color=COL[att], label=LAB[att])
            b = s[(s.fs == fs) & (s.attacker == att) & (s.delta == 2.0)].sort_values("ntok"); axes[i, 1].plot(b.ntok, b.success, "o-", color=COL[att], label=LAB[att])
        axes[i, 0].set_title(f"{fs}: watermark strength delta (200 tokens)"); axes[i, 1].set_title(f"{fs}: text length (delta = 2)")
        axes[i, 0].set_xlabel("delta"); axes[i, 1].set_xlabel("tokens"); axes[i, 0].set_ylabel("attack success rate"); axes[i, 0].set_ylim(0, 1.05); axes[i, 1].set_ylim(0, 1.05)
    axes[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(FG + "fig_sensitivity.png", dpi=150); plt.close(fig)
print("stage-2 assets done")

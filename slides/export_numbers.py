"""Export the numbers and cropped figure used by slides/build.js. Run from the repo root: python slides/export_numbers.py"""
import pandas as pd, json
from PIL import Image
D = "data/"; S = pd.read_csv(D + "T1_attack_summary.csv"); PC = pd.read_csv(D + "T_paired_comparisons.csv"); DG = pd.read_csv(D + "T_mdp_diagnostics.csv")
EN = pd.read_csv(D + "T_ensemble.csv"); TS = pd.read_csv(D + "T_transfer_summary.csv"); AT = pd.read_csv(D + "T_advtrain.csv"); AC = pd.read_csv(D + "action_quality_cost.csv")
DR = pd.read_csv(D + "detector_results.csv"); CL = pd.read_csv(D + "cluster_preservation.csv")
ATT = ["random", "fixed", "eps", "ucb", "mdp"]; M = ["LogReg", "SVM-RBF", "RandomForest", "AdaBoost", "GradBoost"]
ms = S.groupby(["fs", "attacker"]).success_rate.mean().unstack(); pc = lambda a, b: PC[(PC.A == a) & (PC.B == b)].iloc[0]
mdp = AT[AT.attacker == "mdp"].groupby("fs")[["succ_before", "succ_after", "fpr_before", "fpr_AT"]].mean()
im = Image.open("figures/fig_bandit_curves.png"); w, h = im.size; im.crop((0, 0, w, int(h / 3) + 5)).save("figures/fig_bandit_row1.png")
out = dict(
    mean_succ={fs: {a: float(ms.loc[fs, a]) for a in ATT} for fs in ("keyed", "keyfree")},
    det_mdp={fs: [float(S[(S.fs == fs) & (S.det == m) & (S.attacker == "mdp")].success_rate.iloc[0]) for m in M] for fs in ("keyed", "keyfree")},
    det_rand={fs: [float(S[(S.fs == fs) & (S.det == m) & (S.attacker == "random")].success_rate.iloc[0]) for m in M] for fs in ("keyed", "keyfree")},
    q30={r.action: float(r.Q_after_30) for r in AC.itertuples()}, vi=float(DG.it_vi.mean()), pi=float(DG.it_pi.mean()), agree=float(DG.vi_pi_policy_agree.mean()),
    mdp_ucb=dict(diff=float(pc("mdp", "ucb").mean_diff), w=int(pc("mdp", "ucb").A_better), l=int(pc("mdp", "ucb").B_better)),
    mdp_rand=dict(diff=float(pc("mdp", "random").mean_diff), w=int(pc("mdp", "random").A_better), l=int(pc("mdp", "random").B_better)),
    ens={fs: {"single": float(EN[(EN.fs == fs) & (EN.attacker == "mdp")].singles_mean.iloc[0]), "ens": float(EN[(EN.fs == fs) & (EN.attacker == "mdp")].ensemble.iloc[0])} for fs in ("keyed", "keyfree")},
    transfer={r.fs: {"native": float(r.native), "transferred": float(r.transferred)} for r in TS[TS.attacker == "mdp"].itertuples()},
    at={fs: {k: float(mdp.loc[fs, k]) for k in mdp.columns} for fs in mdp.index},
    keyfree_auc=[float(DR[DR.features == "keyfree"].test_auc.min()), float(DR[DR.features == "keyfree"].test_auc.max())],
    cluster=float(CL[CL.attacker == "mdp"].same_cluster.mean()), chance=float(CL.chance_level.iloc[0]),
    img={n: list(Image.open(f"figures/{n}.png").size) for n in ["pca_analysis", "fig_bandit_curves", "fig_bandit_row1", "fig_mdp_policy_keyed_LogReg", "fig_tradeoff_keyed"]})
json.dump(out, open("slides/numbers.json", "w"), indent=1); print("wrote slides/numbers.json")

"""Builds the final paper-style project report (docs/Project_Report_Adversarial_Watermark_Robustness.pdf) from the result files."""
import pickle, numpy as np, pandas as pd
from PIL import Image as PI
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib import colors
D, FG = "../data/", "../figures/"
MODELS = ["LogReg", "SVM-RBF", "RandomForest", "AdaBoost", "GradBoost"]; ATT = ["random", "fixed", "eps", "ucb", "mdp"]
AL = dict(random="Random", fixed="Fixed best arm", eps="Eps-greedy", ucb="UCB1", mdp="MDP (VI/PI)")
ARMS = ["synonym", "swap_adjacent", "swap_distant", "delete", "insert_filler", "lm_resample", "punct"]
pc0 = lambda v: f"{v:.0%}"

# ------------------------------------------------------------------ data
DR = pd.read_csv(D + "detector_results.csv"); S = pd.read_csv(D + "T1_attack_summary.csv"); PC = pd.read_csv(D + "T_paired_comparisons.csv")
DG = pd.read_csv(D + "T_mdp_diagnostics.csv"); TS = pd.read_csv(D + "T_transfer_summary.csv"); EN = pd.read_csv(D + "T_ensemble.csv")
AT = pd.read_csv(D + "T_advtrain.csv"); ATC = pd.read_csv(D + "advtrain_clean.csv"); SE = pd.read_csv(D + "T_sensitivity.csv")
CL = pd.read_csv(D + "cluster_preservation.csv"); AC = pd.read_csv(D + "action_quality_cost.csv"); DS = pd.read_csv(D + "dataset.csv")
ms = S.groupby(["fs", "attacker"]).success_rate.mean().unstack()
auc = S.groupby(["fs", "attacker"])[["auc_before", "auc_after", "recall_before", "recall_after"]].mean()
ed = S.groupby(["fs", "attacker"])[["edits_success", "Q_success"]].mean()
pcm = lambda a, b: PC[(PC.A == a) & (PC.B == b)].iloc[0]
outcomes, eps = {}, {a: [] for a in ATT}
for fs in ("keyed", "keyfree"):
    for a in ATT:
        c = dict(n=0, und=0, suc=0, fq=0, fb=0)
        for m in MODELS:
            st = pickle.load(open(f"{D}main_{fs}_{m}.pkl", "rb"))
            for s in range(5):
                for r in st["episodes"][(a, s)]:
                    c["n"] += 1
                    if not r["detected"]: c["und"] += 1
                    elif r["success"]: c["suc"] += 1
                    elif r["Q"] < 0.60: c["fq"] += 1
                    else: c["fb"] += 1
                    if fs == "keyed" and r["detected"]: eps[a].append(r)
        outcomes[(fs, a)] = c
tr = {a: dict(q60=np.mean([r["success"] for r in eps[a]]), q70=np.mean([r["success"] and r["Q"] >= .70 for r in eps[a]]),
              b50=np.mean([r["success"] and r["k"] <= 50 for r in eps[a]]), b20=np.mean([r["success"] and r["k"] <= 20 for r in eps[a]]),
              b10=np.mean([r["success"] and r["k"] <= 10 for r in eps[a]])) for a in ATT}
zs = DS.groupby("label").z_score.agg(["mean", "std"])
at_m = AT[AT.attacker == "mdp"]; atg = at_m.groupby("fs")[["succ_before", "succ_after", "edits_before", "edits_after", "fpr_before", "fpr_AT"]].mean()
cl = CL.groupby("attacker").same_cluster.mean(); chance = CL.chance_level.iloc[0]
n_adv = (int(ATC.n_adv.min()), int(ATC.n_adv.max()))
tsum = TS.set_index(["fs", "attacker"])
sens = SE.set_index(["fs", "delta", "ntok", "attacker"])
polshare = DG.groupby("fs")[[c for c in DG.columns if c.startswith("pi_")]].mean()

# ------------------------------------------------------------------ styles
ss = lambda **k: ParagraphStyle("x", **k)
body = ss(fontName="Times-Roman", fontSize=10.8, leading=14.6, alignment=TA_JUSTIFY, spaceAfter=6)
H1 = ss(fontName="Times-Bold", fontSize=14.5, leading=18, spaceBefore=12, spaceAfter=6, keepWithNext=1)
H2 = ss(fontName="Times-Bold", fontSize=11.8, leading=15, spaceBefore=8, spaceAfter=4, keepWithNext=1)
TT = ss(fontName="Times-Bold", fontSize=19, leading=23, spaceAfter=10)
cap = ss(fontName="Times-Bold", fontSize=10, leading=13, spaceBefore=4, spaceAfter=3)
fcap = ss(fontName="Times-Italic", fontSize=9.5, leading=12, alignment=TA_CENTER, spaceAfter=8)
cell = ss(fontName="Times-Roman", fontSize=9, leading=11)
cellb = ss(fontName="Times-Bold", fontSize=9, leading=11)
P = lambda t, s=body: Paragraph(t, s)
def T(rows, cw, hdr=1):
    data = [[Paragraph(str(c), cellb if i < hdr else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in cw], repeatRows=hdr)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .5, colors.HexColor("#888888")), ("BACKGROUND", (0, 0), (-1, hdr - 1), colors.HexColor("#e6e9ef")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return t
def TB(title, rows, cw, hdr=1): return KeepTogether([P(title, cap), T(rows, cw, hdr), Spacer(1, 7)])
def F(name, w, caption):
    iw, ih = PI.open(FG + name).size
    return KeepTogether([Image(FG + name, width=w * inch, height=w * inch * ih / iw), P(caption, fcap)])
def pagenum(c, d): c.setFont("Times-Roman", 9); c.drawCentredString(A4[0] / 2, 0.5 * inch, str(d.page))

st = []
st += [P("Adaptive Evasion of LLM Text Watermarks: A Reinforcement-Learning Robustness Study with Classical Detectors", TT)]

# ================================================================== 1 INTRODUCTION
st += [P("1. Introduction", H1), P("1.1 Background", H2), P(
    "Large language models now write text that readers cannot easily tell from human writing. That raises practical questions for teachers, publishers and platforms: who wrote this, and was a machine involved? "
    "One proposed answer is statistical watermarking. At generation time the model is nudged so that its output carries a faint, hidden pattern, and a detector that knows the secret can later test for that pattern. "
    "The best-known scheme splits the vocabulary at each step into a &ldquo;green&rdquo; and a &ldquo;red&rdquo; list, seeded by the previous token and a secret key, and raises the probability of green tokens (Kirchenbauer et al., 2023). "
    "A counting test then asks whether a passage contains more green tokens than chance would allow. Production-scale variants exist (Dathathri et al., 2024)."),
    P("A watermark is only as useful as it is hard to remove. If a determined writer can erase the signal cheaply, a negative result from the detector means little, and a positive one can be dodged. "
      "Studying removal is therefore not an attack paper in disguise; it is the way the strength of a watermark is measured. The difficulty is measuring it honestly. "
      "Removing a watermark is easy if one is willing to destroy the text, and meaningless if the edits that work are ones no real writer would accept.")]
st += [P("1.2 Where robustness evaluations tend to go wrong", H2), P(
    "Reading across the watermarking literature and the open-source removal tools we could find, we kept running into the same six gaps. We do not claim every paper has all of them; they are patterns to guard against."),
    P("The first is attacks that do not adapt. Studies commonly apply one attack family, such as a paraphraser, at a fixed strength and report detection afterwards (Krishna et al., 2023; Sadasivan et al., 2023). "
      "That describes the procedure, not what an adversary who tries several edits and keeps the ones that work could achieve. Detection-guided rewriting tools do loop until a check passes, but as far as their documentation shows, the tactic itself is fixed and the stopping rule is a heuristic (Meyer, n.d.). "
      "The second gap is evasion reported without a quality constraint, so that &ldquo;success&rdquo; can mean the text was wrecked. The third is that the detector is treated as one object: results are rarely compared across detector families, or between a defender who holds the key and one who does not, so attack numbers cannot be compared."),
    P("The fourth is a reliance on threshold-free metrics. ROC-AUC can stay high after an attack because the attacked text still scores above ordinary text, even though the deployed detector at its 0.5 threshold now misses it; we observed exactly this. "
      "The fifth is single runs with no spread across seeds. The sixth concerns defences: adversarial training is reported as a gain without the false-positive cost, and without retraining the attacker against the new detector.")]
st += [P("1.3 Scope and design principle", H2), P(
    "This project was built around those gaps. It is a controlled simulation, and it says so. A small n-gram language model stands in for the LLM and a green-list watermark is applied at sampling time, so that every part of the pipeline can be inspected and every result reproduced on one CPU core. "
    "The attacker is a black-box agent that only sees the detector&rsquo;s probability, never the key, and it must keep a lexical quality score above a stated floor. "
    "Every detector, attacker and analysis uses classical machine-learning methods from our course (logistic regression, support vector machines, random forests, boosting, PCA, K-means, K-armed bandits and Markov decision processes solved by value and policy iteration); no neural networks are used. "
    "We treat the work as a measurement study of robustness under a defined threat model, not as a tool for removing watermarks from real systems.")]
st += [P("1.4 Contributions", H2), P(
    "The study offers five things. We formulate watermark evasion as a sequential decision problem with an explicit quality constraint and a black-box score oracle. "
    "We compare five attacker strategies (random, a fixed best arm, epsilon-greedy, UCB1, and a model-based MDP solved by both value iteration and policy iteration) against ten classical detectors that differ in classifier family and in whether they know the key, over five random seeds. "
    "We measure three defences, namely soft-voting ensembles, cross-detector transfer and adversarial training, and report the false-positive cost of the last. "
    "We examine how robustness changes with watermark strength and text length. And we go through the attacker&rsquo;s failures by hand, looking at where and why evasion does not succeed.")]

# ================================================================== 2 METHODS
st += [P("2. Methods", H1), P("2.1 Data and the simulated language model", H2), P(
    "No pretrained LLM was available in our working environment, so the text generator is an interpolated trigram model. It was trained on about 1.5 million tokens from the Brown corpus (Francis &amp; Kucera, 1979) and Project Gutenberg texts, both distributed with NLTK (Bird et al., 2009). "
    "Text is lowercased and split into alphabetic words and the punctuation marks . , ; ? !, and the vocabulary is limited to the 4,000 most frequent tokens. "
    "The next-token distribution mixes trigram (weight 0.6), bigram (0.3, top 60 candidates) and unigram (0.1, top 40 words) estimates. Each text starts from a random observed bigram and is 200 tokens long. "
    "The output is low in fluency, which is acceptable here because the study concerns statistical structure, not readability."),
    P("We generated 2,000 texts, 1,000 watermarked and 1,000 plain, from the same model and sampler, so any difference between the two classes comes from the watermark alone. "
      "Table 1 shows how they were used. The detectors were trained on 80% of the texts and tested on the remaining 20%. The attacker never touches the detector&rsquo;s training data: the 200 watermarked test texts were divided into 100 for training the attacker and 100 for evaluating it, and 100 plain test texts serve as negatives when we compute AUC after an attack.")]
st += [TB("Table 1. Dataset partitions and their use", [["Partition", "Texts", "Watermarked", "Plain", "Used for"],
        ["Detector training", "1,600", "800", "800", "Fitting and cross-validating the detectors"], ["Detector test", "400", "200", "200", "Detector evaluation; source of attacker pools"],
        ["Attacker-training pool", "100", "100", "0", "Bandit learning, MDP model fitting"], ["Attacker-evaluation pool", "100", "100", "0", "Held-out attack evaluation (30 sampled per seed)"],
        ["Plain negatives", "100", "0", "100", "AUC, recall and false-positive rate after attack"]], [1.5, .6, .9, .6, 2.9])]
st += [P("2.2 The watermark and its test statistic", H2), P(
    "A token is green when SHA-256 of the secret key, the previous token and the candidate token, mapped to the unit interval, falls below gamma = 0.5. During sampling every green candidate receives a logit bonus of delta = 2.0. "
    "For a passage with T scored token pairs of which g are green, the detection statistic is z = (g - gamma T) / sqrt(T gamma (1 - gamma)). "
    f"In our data the mean z-score is {zs.loc[1,'mean']:.2f} (standard deviation {zs.loc[1,'std']:.2f}) for watermarked text and {zs.loc[0,'mean']:.2f} ({zs.loc[0,'std']:.2f}) for plain text, and about 86% of token pairs in watermarked text are green against about 52% in plain text. "
    "Because green status depends on the previous token, changing one token alters the status of the pairs on both sides of it. That dependence is what an attacker exploits, and it is why a single edit removes only a small amount of signal.")]
st += [P("2.3 Features", H2), P(
    "We built two feature sets. The <i>key-aware</i> set is available to a defender who holds the key: the z-score, the green fraction, and the largest and smallest z-score over sliding 50-token windows. "
    "The <i>key-free</i> set uses only properties observable without the key: the mean and standard deviation of the language model&rsquo;s log-probability of the text, type-token ratio, bigram repeat rate, mean word length, punctuation rate, mean unigram log-frequency, the share of the 100 most frequent words, and mean context entropy. "
    "The key-free set assumes the defender can query the generating model, which is reasonable for a provider-side detector. A third, combined set joined both.")]
st += [P("2.4 Detectors", H2), P(
    "For each feature set we trained five classifiers: logistic regression, an RBF-kernel support vector machine, a random forest, AdaBoost on decision stumps and gradient boosting (Hastie et al., 2009), using scikit-learn (Pedregosa et al., 2011) with standardised inputs. "
    "Hyperparameters were chosen by five-fold stratified cross-validation on ROC-AUC over small grids (C in {0.1, 1, 10} for logistic regression; C and gamma for the SVM; 100 or 300 trees with depth unlimited or 8 for the forest; 100 or 300 stumps with learning rate 0.5 or 1.0 for AdaBoost; 100 or 200 trees of depth 2 or 3 for gradient boosting). "
    "Each detector outputs P(watermarked | text), and a text is flagged when that probability is at least 0.5. We also used PCA and RBF kernel PCA to visualise how separable the two classes are in each feature space.")]
st += [P("2.5 Threat model and success criterion", H2), P(
    "The attacker is black-box. It never sees the key, the features or the detector&rsquo;s parameters; it can only submit a text and read back the detector&rsquo;s probability, and it can compute its own quality score. "
    "An attack episode starts from a watermarked text that the detector currently flags. The attacker may make at most 100 edits. The episode ends when the detector&rsquo;s probability drops below 0.5 while quality is still at least Q_min = 0.60 (success), when quality falls below 0.60, or when the budget is used up (failure). "
    "Success rate is always measured over texts the detector flagged at the start, because an unflagged text needs no attack. "
    "The budget and quality floor were set after a calibration run in which a random attacker needed roughly 50 to 59 edits, at a median quality of about 0.60, to defeat key-aware detectors; they are parameters of the study, not constants of nature, and Sections 3.6 and 3.9 show how the results move with them.")]
st += [P("2.6 Edit actions and the quality measure", H2), P(
    "The attacker chooses among seven discrete actions, each acting on one randomly chosen eligible position: <i>synonym</i> (replace a word with an in-vocabulary WordNet synonym; Miller, 1995), <i>swap_adjacent</i>, <i>swap_distant</i> (exchange two words two to five positions apart), <i>delete</i>, <i>insert_filler</i> (add one of the 40 most frequent words), <i>lm_resample</i> (replace a word with a draw from the unwatermarked language model) and <i>punct</i> (add or remove a comma)."),
    P("Text quality needs to be measurable without semantic embeddings. We define Q = 0.5 S + 0.25 J + 0.25 F, where S = 2 L / (n0 + n1) is an alignment similarity (L is the longest increasing run of surviving original tokens, n0 and n1 the original and edited lengths), J is the Jaccard overlap of the two word sets, "
      "and F = 1 - max(0, d)/2, clipped to [0, 1], is a fluency term in which d is the drop in the language model&rsquo;s mean log-probability. As an additional check we cluster the TF-IDF vectors of all 2,000 texts with K-means (K = 8) and ask whether an attacked text stays in its original cluster.")]
st += [P("2.7 Bandit attackers", H2), P(
    "In the first formulation the seven actions are the arms of a K-armed bandit. After each edit the agent receives a reward equal to the fraction of the detector&rsquo;s initial logit margin removed by that edit, minus 1.5 times the quality lost: r = (s_before - s_after) / s_0 - 1.5 (Q_before - Q_after), where s is the logit of the detector&rsquo;s probability. "
    "We implemented epsilon-greedy (epsilon decaying from 0.3 by a factor of 0.995 per pull to a floor of 0.05) and UCB1 (Auer et al., 2002), whose exploration constant is set to the standard deviation of the rewards seen in the random run so that it is on the same scale as the rewards. "
    "Two baselines complete the comparison: a uniformly random arm, and a fixed arm, the one with the highest mean reward in the random run. Bandits train online on 30 episodes and keep learning during evaluation.")]
st += [P("2.8 MDP attacker", H2), P(
    "A bandit has no memory of where it is in an episode, yet the value of an edit plausibly changes as the margin shrinks and the quality budget is spent. We therefore also model the attack as a Markov decision process (Sutton &amp; Barto, 2018). "
    "A state combines the remaining detector margin as a fraction of its initial value (five bins: at least 0.8, 0.6, 0.4, 0.2, below 0.2), the quality level (four equal bins between Q_min and 1) and the number of edits used (five bins of 20), giving 100 states plus two terminal states, evaded and failed. "
    "Transitions and rewards are estimated empirically from every training rollout plus 300 additional random rollouts. Because only part of the state-action space is visited, each (state, action) pair is given one pseudo-observation of the transition &ldquo;same levels, one more edit&rdquo; and a pooled per-arm reward prior. "
    "Evasion pays a terminal reward of +2 and the discount is 0.95. We solved the model both by value iteration (to a tolerance of 1e-8) and by policy iteration with exact policy evaluation by solving a linear system (Howard, 1960; Puterman, 1994). "
    "At evaluation time the frozen policy chooses the edit for whatever state the episode is in.")]
st += [P("2.9 Evaluation protocol", H2), P(
    "Every detector-attacker pair was run for five random seeds, with 30 evaluation episodes per seed drawn from the attacker-evaluation pool. We report the success rate, the number of edits and the quality at success, the ROC-AUC of attacked watermarked texts against plain texts before and after the attack, and recall and false-positive rate at the 0.5 threshold. "
    "Attackers are compared on the same detector-seed cells.")]
st += [P(
    f"Three defence experiments follow. A soft-voting <i>ensemble</i> averages the probabilities of the five detectors in a feature set. For <i>transfer</i>, the policy or best arm learned against one detector is run against another (two seeds of 24 episodes). "
    f"For <i>adversarial training</i>, each detector is retrained, with its tuned hyperparameters, on its clean training data plus {n_adv[0]} to {n_adv[1]} attacked watermarked training texts labelled as watermarked, produced by the MDP policy (150 texts) and a random attacker (50 texts); a fresh attacker is then trained from scratch against the new detector (three seeds). "
    "Finally, a <i>sensitivity</i> study regenerates the data at watermark strength delta of 1, 2 and 3, and at lengths of 100, 200 and 400 tokens, and attacks logistic-regression detectors (300 plus 300 texts per setting, three seeds).")]
st += [P("2.10 Pipeline overview", H2), P(
    "Putting it together: the language model generates plain and watermarked texts; features are extracted and five classifiers per feature set are trained and tuned; the attacker queries a detector as a black box, edits a flagged text through its seven actions, and stops on success, quality loss or budget exhaustion; "
    "its policy comes from a bandit or from a value-iteration/policy-iteration solution of the estimated MDP. Results are aggregated over detectors and seeds, and the defences are then tested against retrained attackers.")]

# ================================================================== 3 RESULTS
d = lambda fs, m, c: DR[(DR.features == fs) & (DR.model == m)].iloc[0][c]
st += [P("3. Results", H1), P("3.1 Detector performance", H2), P(
    "Every detector was trained on the 1,600 training texts and scored on the same 400 test texts. Table 2 gives the numbers. All ten detectors that see the key-aware features (the five in Table 2 and the five trained on the combined set) separate the classes perfectly, which is unsurprising since the z-score alone is a near-perfect statistic. "
    "The key-free detectors are the realistic case: their test ROC-AUC lies between "
    f"{DR[DR.features=='keyfree'].test_auc.min():.3f} and {DR[DR.features=='keyfree'].test_auc.max():.3f}. The SVM was best on accuracy ({d('keyfree','SVM-RBF','acc'):.1%}) and logistic regression best on ROC-AUC ({d('keyfree','LogReg','test_auc'):.3f}). "
    f"The random forest overfitted the key-free features (training AUC {d('keyfree','RandomForest','train_auc'):.3f} against cross-validated {d('keyfree','RandomForest','cv_auc'):.3f}), a small but clear illustration of the bias-variance trade-off. "
    "PCA shows why: in the key-aware space the two classes form two clean clouds, while in the key-free space, with or without a kernel, they overlap heavily.")]
rows = [["Features", "Detector", "CV AUC", "Test AUC", "Acc.", "Prec.", "Recall", "F1"]]
for fs in ("keyed", "keyfree"):
    for m in MODELS:
        r = DR[(DR.features == fs) & (DR.model == m)].iloc[0]; rows.append(["Key-aware" if fs == "keyed" else "Key-free", m, f"{r.cv_auc:.3f}", f"{r.test_auc:.3f}", f"{r.acc:.3f}", f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}"])
st += [TB("Table 2. Detector performance on the held-out test set (N = 400)", rows, [.9, 1.15, .7, .75, .6, .6, .65, .55])]

st += [P("3.2 What a single edit costs", H2), P(
    f"Before looking at attackers we measured how much quality each action costs when applied repeatedly (Table 3). Punctuation edits are almost free: sixty of them leave Q at {AC.set_index('action').loc['punct','Q_after_60']:.2f}. "
    f"Synonym swaps and distant swaps are the most expensive, dropping Q to {AC.set_index('action').loc['synonym','Q_after_60']:.2f} and {AC.set_index('action').loc['swap_distant','Q_after_60']:.2f} after sixty edits, because they change which words are present or where they sit. This spread is what makes the choice of action a real decision, and it is why the reward must include a quality term.")]
rows = [["Action", "After 1 edit", "After 10", "After 30", "After 60"]] + [[r.action, f"{r.Q_after_1:.3f}", f"{r.Q_after_10:.3f}", f"{r.Q_after_30:.3f}", f"{r.Q_after_60:.3f}"] for r in AC.itertuples()]
st += [TB("Table 3. Mean text quality Q after repeated edits of one type (40 watermarked texts)", rows, [1.6, 1.1, 1.0, 1.0, 1.0])]

st += [P("3.3 Attack success", H2), P(
    f"Table 4 gives the success rate for every detector and attacker, and Figure 1 plots it. On key-aware detectors a random attacker succeeds in {pc0(ms.loc['keyed','random'])} of attacks on average; the MDP attacker succeeds in {pc0(ms.loc['keyed','mdp'])}. "
    f"Against logistic regression the gap is largest, {pc0(S[(S.fs=='keyed')&(S.det=='LogReg')&(S.attacker=='random')].success_rate.iloc[0])} for random against {pc0(S[(S.fs=='keyed')&(S.det=='LogReg')&(S.attacker=='mdp')].success_rate.iloc[0])} for the MDP. "
    f"Successful attacks on key-aware detectors needed about {ed.loc[('keyed','mdp'),'edits_success']:.0f} edits on average for the MDP and left quality at {ed.loc[('keyed','mdp'),'Q_success']:.2f}, so a key makes evasion costly but not impossible."),
    P(f"The key-free detectors split into two groups. Logistic regression and the SVM are broken in essentially every episode by every attacker, including the random one: their decision margin is thin, and a few edits push the probability under 0.5. "
      f"The random forest and AdaBoost are the most robust of the key-free group, with MDP success of {pc0(S[(S.fs=='keyfree')&(S.det=='RandomForest')&(S.attacker=='mdp')].success_rate.iloc[0])} and {pc0(S[(S.fs=='keyfree')&(S.det=='AdaBoost')&(S.attacker=='mdp')].success_rate.iloc[0])}. "
      "We suspect, but did not test, that their step-like probability outputs, which stay saturated until a boundary is crossed, give a score-based attacker little to learn from. "
      f"ROC-AUC understates the damage. After an MDP attack the key-aware AUC is still {auc.loc[('keyed','mdp'),'auc_after']:.2f}, because attacked texts stop just below the 0.5 threshold and still score above plain text, yet recall at that threshold has fallen from {auc.loc[('keyed','mdp'),'recall_before']:.2f} to {auc.loc[('keyed','mdp'),'recall_after']:.2f}. "
      f"For key-free detectors AUC falls from {auc.loc[('keyfree','mdp'),'auc_before']:.2f} to {auc.loc[('keyfree','mdp'),'auc_after']:.2f} and recall from {auc.loc[('keyfree','mdp'),'recall_before']:.2f} to {auc.loc[('keyfree','mdp'),'recall_after']:.2f}.")]
rows = [["Features", "Detector"] + [AL[a] for a in ATT]]
for fs in ("keyed", "keyfree"):
    for m in MODELS:
        r = ["Key-aware" if fs == "keyed" else "Key-free", m]
        for a in ATT:
            x = S[(S.fs == fs) & (S.det == m) & (S.attacker == a)].iloc[0]; r.append(f"{x.success_rate:.2f} ({x.success_rate_sd:.2f})")
        rows.append(r)
rows.append(["Mean", "Key-aware"] + [f"{ms.loc['keyed', a]:.2f}" for a in ATT]); rows.append(["Mean", "Key-free"] + [f"{ms.loc['keyfree', a]:.2f}" for a in ATT])
st += [TB("Table 4. Attack success rate, mean over five seeds (standard deviation in brackets)", rows, [.85, 1.05, .8, .85, .85, .75, .85]),
       F("fig_success_rates.png", 6.2, "Figure 1. Attack success rate by detector and attacker (error bars: standard deviation over five seeds).")]

st += [P("3.4 Learned policies against random and against each other", H2), P(
    f"Learned attackers clearly beat random edits. Paired over the 50 detector-seed cells, the MDP&rsquo;s success rate exceeds the random attacker&rsquo;s by {pcm('mdp','random').mean_diff:.2f} on average (Table 5), "
    f"and the MDP was better in {int(pcm('mdp','random').A_better)} cells, tied in {int(pcm('mdp','random').tie)} and worse in {int(pcm('mdp','random').B_better)}. UCB1 and epsilon-greedy also beat random by {pcm('ucb','random').mean_diff:.2f} and {pcm('eps','random').mean_diff:.2f}."),
    P(f"The MDP is the strongest attacker on average, but its lead over the bandits is modest. It beats UCB1 by {pcm('mdp','ucb').mean_diff:.2f} (standard error {pcm('mdp','ucb').sd_diff/np.sqrt(50):.2f}) and epsilon-greedy by {pcm('mdp','eps').mean_diff:.2f}; the cells are not independent (each detector appears five times) and each holds only 30 episodes, so we treat this as suggestive, not as proof. "
      f"UCB1 does <i>not</i> beat simply playing the arm that looked best in the random run (difference {pcm('ucb','fixed').mean_diff:.2f}, {int(pcm('ucb','fixed').A_better)} wins against {int(pcm('ucb','fixed').B_better)} losses). This fits the structure of the problem: a stateless bandit converges to a single arm, and its continued exploration costs edits.")]
rows = [["Comparison", "Mean difference in success", "Std. error", "Better / tied / worse"]]
for a, b in [("mdp", "random"), ("ucb", "random"), ("eps", "random"), ("mdp", "ucb"), ("mdp", "eps"), ("ucb", "fixed")]:
    r = pcm(a, b); rows.append([f"{AL[a]} vs {AL[b]}", f"{r.mean_diff:+.3f}", f"{r.sd_diff/np.sqrt(r.cells):.3f}", f"{int(r.A_better)} / {int(r.tie)} / {int(r.B_better)}"])
st += [TB("Table 5. Paired differences in success rate over 50 detector-seed cells", rows, [2.4, 1.7, 1.0, 1.6])]
st += [P(
    f"Both solvers returned the same policy in every one of the {len(DG)} fitted MDPs (agreement {DG.vi_pi_policy_agree.mean():.2f}). Value iteration needed {DG.it_vi.mean():.0f} iterations on average (range {DG.it_vi.min()} to {DG.it_vi.max()}) while policy iteration needed {DG.it_pi.mean():.1f} (range {DG.it_pi.min()} to {DG.it_pi.max()}), "
    f"the usual pattern, since each policy-iteration step does exact evaluation. Only {DG.sa_coverage.mean():.0%} of (state, action) pairs were ever observed, so the priors matter, and individual cells of the policy table are noisy.")]

st += [P("3.5 What the policy does", H2), P(
    f"Because the MDP policy is a table, it can be read. On key-aware detectors the policy chooses distant swaps in {polshare.loc['keyed','pi_SWd']:.0%} of states and adjacent swaps in {polshare.loc['keyed','pi_SWa']:.0%}, and almost never uses synonyms or deletion. "
    "That is sensible: one swap of two words a few places apart disturbs the green-list status of about four token pairs, against about two for a substitution, at a moderate quality cost. "
    f"On key-free detectors the choice is more varied (distant swaps {polshare.loc['keyfree','pi_SWd']:.0%}, punctuation {polshare.loc['keyfree','pi_PUN']:.0%}, resampling {polshare.loc['keyfree','pi_RES']:.0%}), as there are no keyed pairs to disturb. "
    "Figure 2 shows the table for key-aware logistic regression. Distant swaps dominate everywhere, but in the low-quality columns, where the remaining budget is small, the policy turns to edits that cost little quality, namely punctuation, insertion and deletion. A one-arm bandit cannot express this switch.")]
st += [F("fig_mdp_policy_keyed_LogReg.png", 6.3, "Figure 2. Policy-iteration policy for key-aware logistic regression (seed 0). Rows give the remaining detector margin, columns the quality level, panels the edits used.")]

st += [P("3.6 Quality against evasion", H2), P(
    f"Figure 3 and Table 6 show how success depends on the budget and on the quality we insist on, pooled over the key-aware detectors. With a budget of 10 edits no attacker succeeds in more than {max(tr[a]['b10'] for a in ATT):.1%} of attacks, and with 20 edits at most {max(tr[a]['b20'] for a in ATT):.1%}. "
    f"A robustness test that stopped at a handful of edits would conclude that the watermark is intact. At 50 edits the MDP has evaded {pc0(tr['mdp']['b50'])} of the time against {pc0(tr['random']['b50'])} for random. "
    f"Raising the quality floor from 0.60 to 0.70 cuts success sharply for every attacker ({pc0(tr['mdp']['q70'])} for the MDP, {pc0(tr['random']['q70'])} for random). Here the fixed arm does better ({pc0(tr['fixed']['q70'])}): the MDP was trained for a floor of 0.60 and has no advantage at a stricter one without retraining. "
    f"Against K-means, {pc0(cl['mdp'])} of MDP-attacked texts and {pc0(cl['random'])} of randomly attacked ones remain in their original cluster, where chance would give {pc0(chance)}.")]
rows = [["Attacker", "Success (Q at least 0.60)", "Within 10 edits", "Within 20 edits", "Within 50 edits", "With Q at least 0.70"]]
for a in ATT: rows.append([AL[a], pc0(tr[a]["q60"]), pc0(tr[a]["b10"]), pc0(tr[a]["b20"]), pc0(tr[a]["b50"]), pc0(tr[a]["q70"])])
st += [TB("Table 6. Share of attacks on key-aware detectors that evade, by budget and quality floor (750 attacks per attacker)", rows, [1.4, 1.3, 1.0, 1.0, 1.0, 1.1]),
       F("fig_tradeoff_keyed.png", 5.6, "Figure 3. Key-aware detectors: success against the edit budget (left) and against the required minimum quality (right).")]

st += [P("3.7 Ensembles and transfer", H2), P(
    f"A soft-voting ensemble was not more robust than its members. Against the MDP attacker the key-aware ensemble was evaded in {pc0(EN[(EN.fs=='keyed')&(EN.attacker=='mdp')].ensemble.iloc[0])} of attacks against a single-detector mean of {pc0(EN[(EN.fs=='keyed')&(EN.attacker=='mdp')].singles_mean.iloc[0])}, "
    f"and the key-free ensemble in {pc0(EN[(EN.fs=='keyfree')&(EN.attacker=='mdp')].ensemble.iloc[0])} against {pc0(EN[(EN.fs=='keyfree')&(EN.attacker=='mdp')].singles_mean.iloc[0])}: averaging inherits the fragility of its weakest members, here key-free logistic regression and the SVM. "
    f"Attacks also transfer. On key-aware targets, a policy learned against a different detector reached {pc0(tsum.loc[('keyed','mdp'),'transferred'])} success, against {pc0(tsum.loc[('keyed','mdp'),'native'])} for a policy learned against the target itself, and a frozen best arm reached {pc0(tsum.loc[('keyed','ucb_arm'),'transferred'])} against {pc0(tsum.loc[('keyed','ucb_arm'),'native'])}. "
    "The attack exploits the watermark mechanism, not a quirk of one classifier, so black-box access to one detector is enough to attack others. Transfer cells rest on two seeds of 24 episodes, so individual cells should be read with care.")]
rows = [["Setting", "Key-aware", "Key-free"],
        ["MDP vs single detectors (mean)", pc0(EN[(EN.fs == 'keyed') & (EN.attacker == 'mdp')].singles_mean.iloc[0]), pc0(EN[(EN.fs == 'keyfree') & (EN.attacker == 'mdp')].singles_mean.iloc[0])],
        ["MDP vs soft-vote ensemble", pc0(EN[(EN.fs == 'keyed') & (EN.attacker == 'mdp')].ensemble.iloc[0]), pc0(EN[(EN.fs == 'keyfree') & (EN.attacker == 'mdp')].ensemble.iloc[0])],
        ["MDP policy on its own detector", pc0(tsum.loc[('keyed', 'mdp'), 'native']), pc0(tsum.loc[('keyfree', 'mdp'), 'native'])],
        ["MDP policy on a different detector", pc0(tsum.loc[('keyed', 'mdp'), 'transferred']), pc0(tsum.loc[('keyfree', 'mdp'), 'transferred'])],
        ["Frozen best arm, own detector", pc0(tsum.loc[('keyed', 'ucb_arm'), 'native']), pc0(tsum.loc[('keyfree', 'ucb_arm'), 'native'])],
        ["Frozen best arm, different detector", pc0(tsum.loc[('keyed', 'ucb_arm'), 'transferred']), pc0(tsum.loc[('keyfree', 'ucb_arm'), 'transferred'])]]
st += [TB("Table 7. Attack success against ensembles, and under transfer between detectors", rows, [3.3, 1.2, 1.2])]

st += [P("3.8 Adversarial training", H2), P(
    f"Adversarial training was the most effective defence we tried (Table 8). MDP success fell from {pc0(atg.loc['keyed','succ_before'])} to {pc0(atg.loc['keyed','succ_after'])} on key-aware detectors and from {pc0(atg.loc['keyfree','succ_before'])} to {pc0(atg.loc['keyfree','succ_after'])} on key-free ones, "
    f"and the edits needed against key-aware detectors rose from about {atg.loc['keyed','edits_before']:.0f} to {atg.loc['keyed','edits_after']:.0f}. Clean accuracy on key-aware detectors was unchanged. "
    f"The cost appears on the key-free side: clean ROC-AUC fell by 0.002 to 0.009 and the false-positive rate on plain text rose from {atg.loc['keyfree','fpr_before']:.2f} to {atg.loc['keyfree','fpr_AT']:.2f}, so the retrained detector flags more ordinary text. "
    "Two caveats apply. The new attacker uses the same seven-action vocabulary as the one that generated the training examples, so the result shows robustness to a retrained attacker of the same family, not to new attack types; and success is measured over texts the detector flags, a set that changes when the detector changes.")]
rows = [["Features", "Detector", "MDP success before", "After AT", "Clean AUC before", "After AT", "FPR before", "After AT"]]
for fs in ("keyed", "keyfree"):
    for m in MODELS:
        a = at_m[(at_m.fs == fs) & (at_m.model == m)].iloc[0]; c = ATC[(ATC.fs == fs) & (ATC.model == m)].iloc[0]
        rows.append(["Key-aware" if fs == "keyed" else "Key-free", m, f"{a.succ_before:.2f}", f"{a.succ_after:.2f}", f"{c.auc_clean_orig:.3f}", f"{c.auc_clean_AT:.3f}", f"{a.fpr_before:.2f}", f"{a.fpr_AT:.2f}"])
st += [TB("Table 8. Effect of adversarial training (AT) on MDP attack success, clean AUC and false-positive rate (FPR)", rows, [.8, 1.05, .95, .65, .9, .65, .7, .6])]

st += [P("3.9 Watermark strength and text length", H2), P(
    f"Text length matters for key-aware detectors (Table 9). With the budget fixed at 100 edits, MDP success falls from {pc0(sens.loc[('keyed',2.0,200,'mdp'),'success'])} at 200 tokens to {pc0(sens.loc[('keyed',2.0,400,'mdp'),'success'])} at 400 tokens, and random success from {pc0(sens.loc[('keyed',2.0,200,'random'),'success'])} to {pc0(sens.loc[('keyed',2.0,400,'random'),'success'])}, "
    "because the evidence accumulates over more tokens; the effect is confounded with the budget being a smaller share of a longer text. "
    f"Watermark strength shows no clean pattern for adaptive attackers: random attacks become harder as delta grows ({pc0(sens.loc[('keyed',1.0,200,'random'),'success'])} at delta 1 to {pc0(sens.loc[('keyed',3.0,200,'random'),'success'])} at delta 3), but MDP success does not fall ({pc0(sens.loc[('keyed',1.0,200,'mdp'),'success'])} to {pc0(sens.loc[('keyed',3.0,200,'mdp'),'success'])}), so we make no claim about it. "
    f"Key-free detectors are weak at low strength (clean AUC {SE[(SE.fs=='keyfree')&(SE.delta==1.0)&(SE.ntok==200)].clean_auc.iloc[0]:.2f} at delta 1) and are broken in nearly every episode in every setting.")]
rows = [["Features", "Delta", "Tokens", "Clean AUC", "Random", "UCB1", "MDP"]]
for fs in ("keyed", "keyfree"):
    for dl, nt in [(1.0, 200), (2.0, 200), (3.0, 200), (2.0, 100), (2.0, 400)]:
        rows.append(["Key-aware" if fs == "keyed" else "Key-free", f"{dl:.1f}", nt, f"{SE[(SE.fs==fs)&(SE.delta==dl)&(SE.ntok==nt)].clean_auc.iloc[0]:.3f}"] + [f"{sens.loc[(fs, dl, nt, a), 'success']:.2f}" for a in ("random", "ucb", "mdp")])
st += [TB("Table 9. Attack success against logistic-regression detectors at different watermark strengths and text lengths (three seeds)", rows, [1.0, .6, .7, .9, .8, .8, .8])]

oc = lambda fs, a, k: outcomes[(fs, a)][k]
st += [P("3.10 Looking closely at failures", H2), P(
    "Table 10 sorts every attack episode by how it ended. The way the attackers fail differs. On key-aware detectors, a random attacker never runs out of edits: all of its "
    f"{oc('keyed','random','fq')} failures are quality failures, since it spends quality on edits that do not help. The fixed-arm and epsilon-greedy attackers are gentler and more often fail by exhausting the budget ({oc('keyed','fixed','fb')} and {oc('keyed','eps','fb')} episodes). "
    f"The MDP almost never runs out of edits ({oc('keyed','mdp','fb')} of {oc('keyed','mdp','n')}); it evades more often, but when it fails it has spent its quality budget ({oc('keyed','mdp','fq')} episodes). "
    "That is the behaviour its reward and terminal bonus encourage, and it is also why it loses its edge when the quality floor is raised."),
    P("A worked example shows both outcomes on key-aware logistic regression. In a success (held-out text 0, detector confidence 98.7%), the policy used mostly distant swaps with an occasional comma; confidence fell to 94.7% after 5 edits, 79.9% after 15 and 44.4% after 21, while quality fell from 1.00 to 0.67. "
      "Most of the changed regions are word pairs exchanged a few positions apart (for example, &ldquo;goest&rdquo; and &ldquo;thereof&rdquo; trade places), so the text keeps nearly the same vocabulary and the detector&rsquo;s green-list count collapses. "
      "In a failure (text 1, initial confidence 99.8%), the policy again began with swaps, but after about 30 edits it switched to resampling, punctuation and deletion. Confidence fell to about 80% after 50 edits, then rose again to 93.1% by edit 70 while the policy was deleting words, "
      "and the episode ended at 82 edits with quality 0.596 and the detector still at 92.1%. A plausible reading, which we did not verify, is that this episode began from a stronger signal and reached a part of the state space that the training rollouts rarely visited, where the policy table rests on the prior rather than on data. "
      "That would be consistent with the noise visible in Figure 2 and with the sparse coverage reported in Section 3.4.")]
rows = [["Features", "Attacker", "Already undetected", "Evaded", "Failed: quality floor", "Failed: budget", "Total"]]
for fs in ("keyed", "keyfree"):
    for a in ATT:
        c = outcomes[(fs, a)]; rows.append(["Key-aware" if fs == "keyed" else "Key-free", AL[a], c["und"], f"{c['suc']} ({c['suc']/c['n']:.1%})", f"{c['fq']} ({c['fq']/c['n']:.1%})", f"{c['fb']} ({c['fb']/c['n']:.1%})", c["n"]])
st = st[:-1] + [TB("Table 10. How attack episodes ended (5 detectors x 5 seeds x 30 episodes per row)", rows, [.8, 1.2, .9, 1.0, 1.15, 1.0, .5])] + [st[-1]] if False else st
st.insert(len(st) - 1, TB("Table 10. How attack episodes ended (5 detectors x 5 seeds x 30 episodes per row)", rows, [.8, 1.2, .9, 1.0, 1.15, 1.0, .5]))

# ================================================================== 4 DISCUSSION
st += [P("4. Discussion", H1), P("4.1 Transparent components", H2), P(
    "Every component here can be inspected. The key-aware detectors reduce to a thresholded z-score, the bandits to seven running averages, and the MDP policy to a table that fits on one slide and can be read, as Figure 2 was, as a statement about which edit is worth making when. "
    f"We did not compare against neural attackers, so we cannot say they would do better or worse; we can say that a policy learned from 30 training episodes and 300 random rollouts was enough to raise success on key-aware detectors from {pc0(ms.loc['keyed','random'])} to {pc0(ms.loc['keyed','mdp'])}, and that the resulting policy can be audited.")]
st += [P("4.2 A key makes evasion costly, not impossible", H2), P(
    "Holding the key turns the detector into a near-perfect statistic, and no attacker found it easy to beat. But the same statistic is built from counts of green pairs, and each edit removes only a small, predictable amount of it. "
    f"With enough budget and a tolerance for quality loss, the MDP defeated key-aware detectors in {pc0(ms.loc['keyed','mdp'])} of attacks. The practical meaning is that the watermark&rsquo;s strength is a price, measured in edits and lost quality, and the price should be reported.")]
st += [P("4.3 Adaptive against static evaluation", H2), P(
    f"A test that applied a handful of edits would have declared every key-aware detector safe (Table 6: at most {max(tr[a]['b10'] for a in ATT):.1%} success within 10 edits). A random attacker given 100 edits succeeds in {pc0(ms.loc['keyed','random'])} of cases, and a learned one in {pc0(ms.loc['keyed','mdp'])}. "
    "The same detector therefore looks robust or weak depending on how hard and how cleverly it is attacked, which is the central reason to evaluate with an adaptive adversary and an explicit quality floor.")]
st += [P("4.4 What a defence costs", H2), P(
    "Adversarial training reduced success dramatically, but it is not free. On key-free detectors it raised the false-positive rate, which in a deployed setting means more genuine human text flagged as machine-written, a harm that falls on writers. "
    "A defence should therefore always be reported with its false-positive rate and with a retrained attacker, and ideally against attack types it did not see during training.")]
st += [P("4.5 Limitations", H2), P(
    "Several limits should be kept in mind. The text comes from a trigram model and the watermark is a simplified green-list scheme, so absolute numbers may not carry over to real LLMs; we expect the qualitative findings to be more portable than the percentages. "
    "Quality is a lexical proxy (alignment, word overlap, a language-model fluency term and cluster membership); it is not a semantic similarity measure, and Q_min = 0.60 is a judgement call. "
    "Each cell contains 30 episodes, so a single success rate has a standard error of roughly 0.07 to 0.09, and the MDP&rsquo;s lead over the bandits is only about one such error per cell. "
    "The MDP rests on sparse transition estimates and hand-chosen priors and bin boundaries. The attacker has only seven edit types and no paraphraser. "
    "Adversarial training and transfer were tested against attackers with the same action set, and the sensitivity study used only logistic regression. "
    "Finally, the conclusions about tree ensembles resisting score-based attacks are a conjecture about saturated outputs that we did not test directly.")]
st += [P("4.6 A protocol for evaluating watermark robustness", H2), P(
    "From these results we suggest a minimal protocol. State the quality measure and floor, and report success at that floor, not an unconstrained removal rate. Use an adaptive attacker with a stated budget, and report the number of edits and the quality at success. "
    "Evaluate more than one detector family, and say whether the detector knows the key. Report recall and false-positive rate at the operating threshold, not only ROC-AUC. Repeat over several seeds and show the spread. "
    "When claiming a defence, retrain the attacker against it and report the false-positive cost. And test sensitivity to text length and watermark strength before generalising.")]

# ================================================================== 5 CONCLUSION
st += [P("5. Conclusion", H1), P(
    "The aim of this study was to measure how robust a statistical LLM watermark really is when the adversary adapts, and to do so with a quality constraint, a black-box threat model and classical, inspectable methods. "
    f"Over ten detectors and five seeds, a model-based MDP attacker evaded key-aware detectors in {pc0(ms.loc['keyed','mdp'])} of attacks and key-free detectors in {pc0(ms.loc['keyfree','mdp'])}, against {pc0(ms.loc['keyed','random'])} and {pc0(ms.loc['keyfree','random'])} for random edits, "
    f"with value and policy iteration agreeing on every policy. The MDP&rsquo;s advantage over well-tuned bandits was modest, and a stateless bandit proved no better than its best single arm. "
    f"Key-aware detectors were hard but not impossible to beat; key-free logistic regression and SVM detectors were fragile; ensembles did not help; attacks transferred between detectors; and adversarial training cut success to {pc0(atg.loc['keyed','succ_after'])} (key-aware) and {pc0(atg.loc['keyfree','succ_after'])} (key-free) at a measurable false-positive cost on key-free detectors."),
    P("Taken together, the results suggest that a one-shot robustness test overstates the strength of a watermark, and that the honest way to report strength is as a cost in edits and quality against an adaptive adversary. The study remains a simulation, and its numbers describe this setting, not any deployed system."),
    P("There are three obvious directions for future work. The first is to replace the simulated model with a real LLM and real watermarking schemes, and to add an LLM paraphraser as an eighth action. "
      "The second is to move from a stateless bandit and a binned MDP to a contextual bandit or approximate dynamic programming that uses the detector margin directly, which should reduce the sparse-data problem. "
      "The third is to replace the lexical quality score with a semantic similarity measure and a small human evaluation, so that the quality floor means what a reader would mean by it.")]

# ================================================================== references
refs = [
 "Auer, P., Cesa-Bianchi, N., &amp; Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. <i>Machine Learning, 47</i>(2&ndash;3), 235&ndash;256.",
 "Bird, S., Klein, E., &amp; Loper, E. (2009). <i>Natural Language Processing with Python</i>. O&rsquo;Reilly Media.",
 "Dathathri, S., et al. (2024). Scalable watermarking for identifying large language model outputs. <i>Nature, 634</i>, 818&ndash;823.",
 "Francis, W. N., &amp; Kucera, H. (1979). <i>Manual of Information to Accompany a Standard Corpus of Present-Day Edited American English</i>. Brown University.",
 "Goodfellow, I. J., Shlens, J., &amp; Szegedy, C. (2015). Explaining and harnessing adversarial examples. <i>Proceedings of ICLR</i>.",
 "Hastie, T., Tibshirani, R., &amp; Friedman, J. (2009). <i>The Elements of Statistical Learning</i> (2nd ed.). Springer.",
 "Howard, R. A. (1960). <i>Dynamic Programming and Markov Processes</i>. MIT Press.",
 "Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., &amp; Goldstein, T. (2023). A watermark for large language models. <i>Proceedings of ICML, 202</i>, 17061&ndash;17084.",
 "Krishna, K., Song, Y., Karpinska, M., Wieting, J., &amp; Iyyer, M. (2023). Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense. <i>Advances in Neural Information Processing Systems, 36</i>.",
 "Madry, A., Makelov, A., Schmidt, L., Tsipras, D., &amp; Vladu, A. (2018). Towards deep learning models resistant to adversarial attacks. <i>Proceedings of ICLR</i>.",
 "Meyer, G. (n.d.). <i>watermarks-remover</i> [Software]. GitHub. https://github.com/guillaumemeyer/watermarks-remover",
 "Miller, G. A. (1995). WordNet: A lexical database for English. <i>Communications of the ACM, 38</i>(11), 39&ndash;41.",
 "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research, 12</i>, 2825&ndash;2830.",
 "Puterman, M. L. (1994). <i>Markov Decision Processes: Discrete Stochastic Dynamic Programming</i>. Wiley.",
 "Sadasivan, V. S., Kumar, A., Balasubramanian, S., Wang, W., &amp; Feizi, S. (2023). Can AI-generated text be reliably detected? <i>arXiv:2303.11156</i>.",
 "Sutton, R. S., &amp; Barto, A. G. (2018). <i>Reinforcement Learning: An Introduction</i> (2nd ed.). MIT Press."]
refstyle = ss(fontName="Times-Roman", fontSize=10, leading=13, leftIndent=18, firstLineIndent=-18, spaceAfter=4)
au = ss(fontName="Times-Roman", fontSize=11, leading=15)
st += [P("References", H1)] + [P(r, refstyle) for r in refs[:-3]] + [KeepTogether([P(r, refstyle) for r in refs[-3:]] + [Spacer(1, 14), P("- Sreyan Parida (Roll- 12, SIC 24BCSG57)", au), P("- Pritish Nayak (Roll- 14, SIC 24BECF84)", au)])]

doc = SimpleDocTemplate("../docs/Project_Report_Adversarial_Watermark_Robustness.pdf", pagesize=A4, topMargin=.85 * inch, bottomMargin=.85 * inch, leftMargin=.95 * inch, rightMargin=.95 * inch,
                        title="Adaptive Evasion of LLM Text Watermarks", author="Sreyan Parida, Pritish Nayak")
doc.build(st, onFirstPage=pagenum, onLaterPages=pagenum); print("report built")

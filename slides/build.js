const pptxgen = require("pptxgenjs");
const fs = require("fs");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");
const N = JSON.parse(fs.readFileSync("numbers.json", "utf8"));
const FIG = require("path").join(__dirname, "..", "figures") + "/";
const pct = v => Math.round(v * 100) + "%";

const THEME = { name: "Watermark Arms Race", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2A41", lt1: "FFFFFF", dk2: "324A5F", lt2: "EEF2F5", accent1: "E4572E", accent2: "17BEBB", accent3: "F2A541", accent4: "7A9E9F", accent5: "6B4E71", accent6: "9AA5B1", hlink: "17BEBB", folHlink: "6B4E71" } };
const HEX = { random: "9AA5B1", fixed: "7A9E9F", eps: "F2A541", ucb: "17BEBB", mdp: "E4572E" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Adversarial RL for Robustness Evaluation of LLM Text Watermarking";
pres.author = "Sreyan Parida, Pritish Nayak";
const C = pres.SchemeColor;

const titlePh = (color) => ({ placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9, h: 0.75, fontSize: 34, bold: true, color, align: "left", valign: "middle" }, text: "" } });
pres.defineSlideMaster({ title: "LIGHT", background: { color: C.background1 }, slideNumber: { x: 9.1, y: 5.2, color: C.text2, fontSize: 10 }, objects: [titlePh(C.text1)] });
pres.defineSlideMaster({ title: "DARK", background: { color: C.text1 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.2, w: 8.8, h: 1.6, fontSize: 38, bold: true, color: C.background1, align: "left", valign: "top" }, text: "" } }] });

function card(s, x, y, w, h, name, fill) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: fill || C.background2 }, line: { color: fill || C.background2 }, rectRadius: 0.12, objectName: name });
}
function stat(s, x, y, w, big, label, name, bigColor, labColor) {
  card(s, x, y, w, 1.15, name + " card");
  s.addText(big, { x: x + 0.1, y: y + 0.05, w: w - 0.2, h: 0.62, fontSize: 30, bold: true, color: bigColor || C.accent1, fontFace: THEME.headFontFace, isTextBox: true, margin: 0, align: "center", valign: "middle", objectName: name + " value" });
  s.addText(label, { x: x + 0.1, y: y + 0.68, w: w - 0.2, h: 0.42, fontSize: 12, color: labColor || C.text2, isTextBox: true, margin: 0, align: "center", valign: "top", objectName: name + " label" });
}
function tokenRow(s, x, y, pattern, dark) {            // motif: green-list tokens (teal) vs ordinary tokens (grey)
  pattern.forEach((g, i) => s.addShape(pres.ShapeType.roundRect, { x: x + i * 0.34, y, w: 0.26, h: 0.26, rectRadius: 0.05,
    fill: { color: g ? C.accent2 : (dark ? C.accent6 : C.accent6), transparency: g ? 0 : 35 }, line: { color: g ? C.accent2 : C.accent6, transparency: g ? 0 : 35 }, objectName: "token " + i }));
}
const light = (title, section) => { const s = pres.addSlide({ masterName: "LIGHT", sectionTitle: section }); s.addText(title, { placeholder: "title" }); return s; };
const body = (s, items, opts) => s.addText(items, Object.assign({ fontSize: 14, color: C.text1, isTextBox: true, margin: 0, valign: "top", paraSpaceAfter: 8 }, opts));
const chartFonts = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };

// ---- 1 title ----
pres.addSection({ title: "Intro" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Intro" });
s.addText("Can LLM text watermarks survive an adaptive attacker?", { placeholder: "title" });
s.addText("Adversarial reinforcement learning against classical-ML watermark detectors", { x: 0.6, y: 2.75, w: 8.8, h: 0.5, fontSize: 18, color: C.accent2, isTextBox: true, margin: 0, objectName: "subtitle" });
tokenRow(s, 0.6, 3.6, [1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1], true);
s.addText([{ text: "Sreyan Parida (SIC 24BCSG57, Roll 12)  |  Pritish Nayak (SIC 24BECF84, Roll 14)", options: { breakLine: true } }, { text: "Machine Learning (CS3002) course project" }],
  { x: 0.6, y: 4.3, w: 8.8, h: 0.8, fontSize: 14, color: C.background2, isTextBox: true, margin: 0, objectName: "team", paraSpaceAfter: 4 });
s.addNotes("Introduce the question: statistical LLM watermarks are usually tested against a few fixed edits. We ask what happens when the attacker adapts, using only classical ML methods from the CS3002 syllabus. The row of squares is our motif: teal squares are green-list tokens, the watermark signal.");

// ---- 2 problem ----
pres.addSection({ title: "Setup" });
s = light("The problem", "Setup");
body(s, [{ text: "Watermarks are tested with a few fixed edits. A real adversary adapts.", options: { bold: true, breakLine: true } },
  { text: "We model evasion as a sequential decision problem and ask:", options: { breakLine: true } },
  { text: "RQ1  Do learned edit policies beat random edits?", options: { bullet: true, breakLine: true } },
  { text: "RQ2  Does an MDP beat a stateless bandit?", options: { bullet: true, breakLine: true } },
  { text: "RQ3  Which detectors are robust, and do defences help?", options: { bullet: true } }],
  { x: 0.5, y: 1.35, w: 4.7, h: 3.3, objectName: "problem text" });
stat(s, 5.6, 1.35, 1.9, "7", "edit actions", "stat actions"); stat(s, 7.7, 1.35, 1.8, "10", "detectors", "stat detectors");
stat(s, 5.6, 2.75, 1.9, "5", "attackers", "stat attackers"); stat(s, 7.7, 2.75, 1.8, "5", "random seeds", "stat seeds");
card(s, 5.6, 4.15, 3.9, 0.8, "constraint card", C.text1);
s.addText("Classical ML only: no neural networks", { x: 5.7, y: 4.15, w: 3.7, h: 0.8, fontSize: 14, bold: true, color: C.background1, isTextBox: true, margin: 0, align: "center", valign: "middle", objectName: "constraint text" });
s.addNotes("The attacker is black-box: it sees only the detector's probability, never the secret key. Everything (detectors, bandits, MDP with value and policy iteration, PCA, K-means) is inside the syllabus.");

// ---- 3 dataset and detectors ----
s = light("Dataset and detectors", "Setup");
const chips = ["n-gram LM", "Green-list mark", "2,000 texts", "13 features", "5 classifiers"];
chips.forEach((t, i) => {
  const x = 0.5 + i * 1.85;
  s.addShape(pres.ShapeType.roundRect, { x, y: 1.3, w: 1.55, h: 0.55, rectRadius: 0.1, fill: { color: i % 2 ? C.accent2 : C.text1 }, line: { color: i % 2 ? C.accent2 : C.text1 }, objectName: "chip " + i });
  s.addText(t, { x, y: 1.3, w: 1.55, h: 0.55, fontSize: 14, bold: true, color: C.background1, isTextBox: true, margin: 0, align: "center", valign: "middle", objectName: "chip text " + i });
  if (i < 4) s.addShape(pres.ShapeType.rightArrow, { x: x + 1.6, y: 1.46, w: 0.2, h: 0.22, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: "arrow " + i });
});
stat(s, 0.5, 2.15, 2.3, "z = 10.1", "z-score, watermarked (plain 0.6)", "stat z");
stat(s, 3.0, 2.15, 2.3, "1.00", "AUC, key-aware (all five)", "stat keyed", C.accent2);
stat(s, 5.5, 2.15, 2.3, `${N.keyfree_auc[0].toFixed(2)}-${N.keyfree_auc[1].toFixed(2)}`, "AUC, key-free detectors", "stat keyfree");
s.addImage({ path: FIG + "pca_analysis.png", x: 0.5, y: 3.5, w: 5.6, h: 5.6 * N.img.pca_analysis[1] / N.img.pca_analysis[0], altText: "PCA and kernel PCA of detector features", objectName: "pca figure" });
body(s, [{ text: "Key-aware features separate the classes cleanly; key-free features overlap. The key-free case is the realistic, attackable one.", options: {} }], { x: 6.4, y: 3.5, w: 3.1, h: 1.6, objectName: "pca takeaway" });
s.addNotes("Phase 1 and 2. An interpolated trigram LM stands in for the LLM, with a KGW green-list watermark (delta 2). Key-aware features include the z-score; key-free features use LM log-probability, repetition and word statistics. Random Forest on key-free features overfits (train 1.0, CV 0.86): a bias-variance example. PCA needs 8 components for 95% of variance.");

// ---- 4 edit actions and quality ----
pres.addSection({ title: "Method" });
s = light("Edit actions and quality", "Method");
body(s, [
  { text: "Seven arms", options: { bold: true, breakLine: true } },
  { text: "synonym swap, adjacent swap, distant swap, delete, insert filler, LM resample, punctuation", options: { breakLine: true } },
  { text: "Quality Q (no embeddings)", options: { bold: true, breakLine: true } },
  { text: "0.5 alignment + 0.25 word-set Jaccard + 0.25 LM fluency", options: { breakLine: true } },
  { text: "Success = evade (p < 0.5) with Q at least 0.60 inside 100 edits", options: { bold: true, color: C.accent1 } }],
  { x: 0.5, y: 1.3, w: 4.4, h: 3.6, objectName: "actions text" });
const arms = Object.keys(N.q30);
s.addChart(pres.ChartType.bar, [{ name: "Q after 30 edits", labels: arms, values: arms.map(a => +N.q30[a].toFixed(3)) }],
  Object.assign({ x: 5.1, y: 1.2, w: 4.4, h: 3.8, barDir: "bar", chartColors: [HEX.ucb], showLegend: false, showTitle: true, title: "Quality Q after 30 edits of one type", titleFontSize: 13, titleColor: "1B2A41",
    showValue: true, dataLabelFormatCode: "0.00", dataLabelFontSize: 11, dataLabelColor: "1B2A41", dataLabelPosition: "outEnd", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFontSize: 11, catAxisLabelFontSize: 11,
    catAxisLabelColor: "324A5F", valAxisLabelColor: "324A5F", valGridLine: { color: "EEF2F5", size: 0.75 }, catGridLine: { style: "none" }, catAxisOrientation: "maxMin" }, chartFonts));
s.addNotes("Phase 3. Punctuation edits are almost free in quality while synonym swaps and LM resampling are the most destructive. Each edit changes one random eligible position. Only about two green-list checks are disturbed per substitution, which is why key-aware detectors need many edits.");

// ---- 5 bandits ----
s = light("Bandit attackers", "Method");
const bw = 8.4, bh = bw * N.img.fig_bandit_row1[1] / N.img.fig_bandit_row1[0];
s.addImage({ path: FIG + "fig_bandit_row1.png", x: 0.8, y: 1.2, w: bw, h: bh, altText: "Bandit learning curves, regret and arm frequencies for key-aware logistic regression", objectName: "bandit figure" });
body(s, [
  { text: "Epsilon-greedy and UCB1 over the 7 arms", options: { bullet: true, breakLine: true } },
  { text: "Reward = share of detector margin removed minus 1.5 x quality lost", options: { bullet: true } }],
  { x: 0.5, y: 1.2 + bh + 0.25, w: 4.5, h: 1.3, objectName: "bandit text left" });
body(s, [
  { text: "Both beat random; UCB1 is no better than the best fixed arm", options: { bullet: true, breakLine: true } },
  { text: "The best arm depends on the detector", options: { bullet: true } }],
  { x: 5.2, y: 1.2 + bh + 0.25, w: 4.3, h: 1.3, objectName: "bandit text right" });
s.addNotes("Phase 4. Bandit training is online on 30 episodes and learning continues during evaluation. A stateless bandit converges to a single arm, so it reduces to a fixed-arm strategy. That motivates a stateful model.");

// ---- 6 MDP ----
s = light("MDP attacker", "Method");
stat(s, 0.5, 1.25, 2.8, "100 states", "margin x quality x edits used", "stat states");
stat(s, 3.6, 1.25, 2.8, `${Math.round(N.vi)} vs ${N.pi.toFixed(0)}`, "iterations: value vs policy iteration", "stat iters", C.accent2);
stat(s, 6.7, 1.25, 2.8, pct(N.agree), "VI and PI policies identical", "stat agree");
const pw = 8.2, ph = pw * N.img.fig_mdp_policy_keyed_LogReg[1] / N.img.fig_mdp_policy_keyed_LogReg[0];
s.addImage({ path: FIG + "fig_mdp_policy_keyed_LogReg.png", x: 0.5, y: 2.6, w: pw, h: ph, altText: "Learned MDP policy for key-aware logistic regression", objectName: "policy figure" });
body(s, [{ text: "Distant swaps dominate; low quality budget shifts the policy to cheap edits", options: {} }], { x: 0.5, y: 2.6 + ph + 0.15, w: 9, h: 0.7, objectName: "policy takeaway" });
s.addNotes("Phase 5. Transitions and rewards are estimated from rollouts with a Laplace-style prior; only about 30% of state-action pairs are observed, so priors matter. Terminal reward +2 for evasion, gamma 0.95. Value iteration needs about 315 iterations at tolerance 1e-8; policy iteration about 4, with identical policies every time.");

// ---- 7 results ----
pres.addSection({ title: "Results" });
s = light("Learned attackers win", "Results");
const ATT = ["random", "fixed", "eps", "ucb", "mdp"], ALAB = { random: "Random", fixed: "Fixed arm", eps: "Eps-greedy", ucb: "UCB1", mdp: "MDP" };
s.addChart(pres.ChartType.bar, ATT.map(a => ({ name: ALAB[a], labels: ["Key-aware detectors", "Key-free detectors"], values: [+N.mean_succ.keyed[a].toFixed(3), +N.mean_succ.keyfree[a].toFixed(3)] })),
  Object.assign({ x: 0.5, y: 1.2, w: 6.0, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: ATT.map(a => HEX[a]), showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: "324A5F", showTitle: true, title: "Mean attack success rate (10 detectors, 5 seeds)", titleFontSize: 13, titleColor: "1B2A41",
    showValue: true, dataLabelFormatCode: "0%", dataLabelFontSize: 10, dataLabelColor: "1B2A41", dataLabelPosition: "outEnd", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", valAxisLabelFontSize: 11, catAxisLabelFontSize: 12,
    catAxisLabelColor: "324A5F", valAxisLabelColor: "324A5F", valGridLine: { color: "EEF2F5", size: 0.75 }, catGridLine: { style: "none" } }, chartFonts));
stat(s, 6.8, 1.3, 2.7, `+${Math.round(N.mdp_rand.diff * 100)} pts`, "MDP vs random (all 50 cells)", "stat mdp random");
stat(s, 6.8, 2.7, 2.7, `${N.mdp_ucb.w} - ${N.mdp_ucb.l}`, "MDP vs UCB1 wins - losses", "stat mdp ucb", C.accent2);
body(s, [{ text: "The MDP edge over the bandits is modest and only suggestive: 30 episodes per cell.", options: {} }], { x: 6.8, y: 4.05, w: 2.7, h: 1.0, objectName: "caveat text", fontSize: 14 });
s.addNotes("Success means evasion with Q at least 0.60 within 100 edits, measured on texts the detector initially flags. Paired over 50 detector-seed cells, MDP minus random is about +0.20, and MDP minus UCB1 about +0.07 with large spread. UCB1 does not beat the best fixed arm.");

// ---- 8 robustness ----
s = light("Which detectors hold up", "Results");
const M = ["LogReg", "SVM-RBF", "RandomForest", "AdaBoost", "GradBoost"];
s.addChart(pres.ChartType.bar, [{ name: "Key-aware", labels: M, values: N.det_mdp.keyed.map(v => +v.toFixed(3)) }, { name: "Key-free", labels: M, values: N.det_mdp.keyfree.map(v => +v.toFixed(3)) }],
  Object.assign({ x: 0.5, y: 1.2, w: 5.8, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: [HEX.fixed, HEX.mdp], showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: "324A5F", showTitle: true, title: "MDP attack success by detector", titleFontSize: 13, titleColor: "1B2A41",
    showValue: true, dataLabelFormatCode: "0%", dataLabelFontSize: 10, dataLabelColor: "1B2A41", dataLabelPosition: "outEnd", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0%", valAxisLabelFontSize: 11, catAxisLabelFontSize: 11,
    catAxisLabelColor: "324A5F", valAxisLabelColor: "324A5F", valGridLine: { color: "EEF2F5", size: 0.75 }, catGridLine: { style: "none" } }, chartFonts));
body(s, [
  { text: "Key-free LogReg and SVM: broken by every attacker, even random", options: { bullet: true, breakLine: true } },
  { text: "Key-aware: about 40-50 edits at Q near 0.64, so the key makes evasion costly, not impossible", options: { bullet: true, breakLine: true } },
  { text: "Raise the floor to Q 0.70 and success drops to 7-16% for every attacker", options: { bullet: true, breakLine: true } },
  { text: `${pct(N.cluster)} of attacked texts stay in their K-means cluster (chance ${pct(N.chance)})`, options: { bullet: true } }],
  { x: 6.6, y: 1.3, w: 2.9, h: 3.8, objectName: "robustness text", fontSize: 14 });
s.addNotes("Tree ensembles give saturated probabilities, which gives a score-based attacker little signal early in an episode. The MDP is trained for Q_min 0.60 and has no advantage at stricter floors; the fixed best arm keeps 16% at Q 0.70 versus 7% for the MDP.");

// ---- 9 defences ----
s = light("Defences", "Results");
const dcol = (x, head, big, bigColor, lines, name) => {
  card(s, x, 1.3, 2.9, 3.3, name + " card");
  s.addText(head, { x: x + 0.15, y: 1.4, w: 2.6, h: 0.4, fontSize: 18, bold: true, color: C.text1, fontFace: THEME.headFontFace, isTextBox: true, margin: 0, objectName: name + " head" });
  s.addText(big, { x: x + 0.15, y: 1.9, w: 2.6, h: 0.9, fontSize: 30, bold: true, color: bigColor, fontFace: THEME.headFontFace, isTextBox: true, margin: 0, valign: "middle", objectName: name + " value" });
  s.addText(lines, { x: x + 0.15, y: 2.9, w: 2.6, h: 1.9, fontSize: 14, color: C.text1, isTextBox: true, margin: 0, valign: "top", paraSpaceAfter: 6, objectName: name + " text" });
};
dcol(0.5, "Ensemble", "No gain", C.accent1, [{ text: `Key-aware: ${pct(N.ens.keyed.ens)} evaded vs ${pct(N.ens.keyed.single)} single`, options: { breakLine: true } }, { text: `Key-free: ${pct(N.ens.keyfree.ens)} vs ${pct(N.ens.keyfree.single)}` }], "ensemble");
dcol(3.55, "Transfer", "Carries over", C.accent2, [{ text: `MDP policy on other detectors: ${pct(N.transfer.keyed.transferred)} vs ${pct(N.transfer.keyed.native)} on its own (key-aware)`, options: {} }], "transfer");
dcol(6.6, "Adversarial training", `${pct(N.at.keyed.succ_before)} to ${pct(N.at.keyed.succ_after)}`, C.accent2, [{ text: `Key-free: ${pct(N.at.keyfree.succ_before)} to ${pct(N.at.keyfree.succ_after)}`, options: { breakLine: true } }, { text: `Cost: key-free false positives ${N.at.keyfree.fpr_before.toFixed(2)} to ${N.at.keyfree.fpr_AT.toFixed(2)}` }], "advtrain");
s.addNotes("Ensemble: soft-vote over five detectors inherits the weakness of key-free LogReg and SVM. Transfer: 2 seeds by 24 episodes per cell, treat single cells with caution. Adversarial training: retrained on about 160-200 attacked texts, then a fresh attacker was trained; same seven-action family, so this is not robustness to new attack types.");

// ---- 10 conclusions ----
pres.addSection({ title: "Wrap-up" });
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Wrap-up" });
s.addText("Conclusions and limits", { placeholder: "title" });
tokenRow(s, 0.6, 0.55, [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], true);
card(s, 0.6, 2.3, 4.2, 2.8, "conclusions card", C.text2);
card(s, 5.2, 2.3, 4.2, 2.8, "limits card", C.text2);
s.addText([{ text: "What we found", options: { bold: true, color: C.accent3, breakLine: true } },
  { text: "Adaptive edits beat one-shot tests", options: { bullet: true, breakLine: true } },
  { text: "MDP is best on average, modestly", options: { bullet: true, breakLine: true } },
  { text: "Key makes evasion costly, not impossible", options: { bullet: true, breakLine: true } },
  { text: "Adversarial training helps most", options: { bullet: true } }],
  { x: 0.85, y: 2.45, w: 3.7, h: 2.55, fontSize: 14, color: C.background1, isTextBox: true, margin: 0, valign: "top", paraSpaceAfter: 6, objectName: "conclusions text" });
s.addText([{ text: "Limits", options: { bold: true, color: C.accent3, breakLine: true } },
  { text: "Simulated n-gram LM, simplified KGW", options: { bullet: true, breakLine: true } },
  { text: "Lexical quality proxy, no semantics", options: { bullet: true, breakLine: true } },
  { text: "30 episodes per cell", options: { bullet: true, breakLine: true } },
  { text: "Same 7-action family in defence tests", options: { bullet: true } }],
  { x: 5.45, y: 2.45, w: 3.7, h: 2.55, fontSize: 14, color: C.background1, isTextBox: true, margin: 0, valign: "top", paraSpaceAfter: 6, objectName: "limits text" });
s.addNotes("Closing: one-shot robustness tests overstate watermark robustness. Be ready to explain why Q_min is 0.60 (calibrated so a random attacker needs about 50-59 edits against key-aware detectors) and how the MDP state bins were chosen. Future work: LLM paraphrase as an eighth arm, a contextual bandit, more episodes, a semantic similarity metric.");

(async () => {
  await pres.writeFile({ fileName: "deck.pptx" });
  await applyTheme("deck.pptx", THEME);
  console.log("deck written");
})();

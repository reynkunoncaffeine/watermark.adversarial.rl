# Adversarial RL for Robustness Evaluation of LLM Text Watermarking

Machine Learning (CS3002) course project.
**Team:** Sreyan Parida (SIC 24BCSG57, Roll 12) and Pritish Nayak (SIC 24BECF84, Roll 14)

Statistical LLM watermarks are usually tested against a few fixed edits. This project asks what happens when the attacker **adapts**.
An attacker chooses among 7 discrete text edits to push a classical-ML watermark detector below its decision threshold while a lexical quality score Q stays at or above 0.60.
The attacker is black-box (it sees only the detector's probability, never the secret key) and is solved with K-armed bandits (epsilon-greedy, UCB1) and a model-based **MDP solved by Value Iteration and Policy Iteration**.
Only classical, syllabus-level ML is used (no neural networks).

Deliverables: [`docs/Project_Report_Adversarial_Watermark_Robustness.pdf`](docs/Project_Report_Adversarial_Watermark_Robustness.pdf) (13 pages, paper-style), [`docs/Project_Slides.pptx`](docs/Project_Slides.pptx) (10 slides), [`docs/Problem_Statement.pdf`](docs/Problem_Statement.pdf).

## Pipeline
| Phase | What | Code |
|---|---|---|
| 1 | n-gram LM + KGW green-list watermark, 2,000 labelled texts | `lm.py`, `watermark.py`, `make_dataset.py` |
| 2 | key-aware / key-free features; LogReg, SVM, RF, AdaBoost, GradBoost; PCA | `features.py`, `build_features.py`, `train_detectors.py`, `pca_analysis.py` |
| 3 | 7 edit actions, quality metric Q, calibration | `edits.py`, `calib_quality.py`, `fastfeat.py`, `attack_env.py` |
| 4 | epsilon-greedy / UCB1 bandit attackers | `bandit_attack.py` |
| 5 | MDP attacker (Value Iteration, Policy Iteration) | `mdp_attack.py` |
| 6 | main study, ensemble, transfer, adversarial training, sensitivity, K-means check | `run_main.py`, `run_extras.py`, `make_assets.py`, `make_assets2.py` |
| 7 | report and slides | `make_report.py`, `slides/` |

## Headline results (10 detectors, 5 seeds, 30 evaluation episodes per cell)
Mean attack success rate (evade with Q >= 0.60 within 100 edits):

| Detectors | Random | Fixed best arm | Eps-greedy | UCB1 | MDP |
|---|---|---|---|---|---|
| Key-aware | 47% | 75% | 68% | 71% | **81%** |
| Key-free | 76% | 81% | 77% | 80% | **83%** |

- Learned attackers clearly beat random edits. The MDP is best on average (+20 points over random, wins 26 / loses 13 cells against UCB1) but its edge over the bandits is modest and only suggestive.
- Value Iteration needs about 315 iterations, Policy Iteration about 4, and they return identical policies.
- A soft-vote ensemble is not more robust. Attacks transfer between detectors.
- Adversarial training cuts MDP success to 19% (key-aware) and 13% (key-free); on key-free detectors the false-positive rate rises from 0.16 to 0.21.

## Limitations
Simulated setting (n-gram LM, simplified KGW watermark); lexical quality proxy with no semantic embeddings; small per-cell samples; adversarial training was tested against an attacker with the same 7-action family. See the report, section 5.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/setup_nltk.py                               # one-time corpus download (needs internet)
cd src
python make_assets.py && python make_assets2.py && python make_report.py   # rebuild figures + report (~1 min)
python run_main.py keyed LogReg 1                      # demo: all 5 attackers vs one detector, 1 seed (~30 s)
python demo_attack.py keyed LogReg 0                 # watch the MDP attacker break one text, step by step
```
Notes: the saved detectors in `models/` were pickled with scikit-learn 1.9.1 (Python 3.12), hence the pinned version.
If you cannot use that version, run `python train_detectors.py` once to retrain them with yours.
On Windows, `run_all_main.sh` needs Git Bash or WSL; the equivalent is
`for %f in (keyed keyfree) do for %d in (LogReg SVM-RBF GradBoost AdaBoost RandomForest) do python run_main.py %f %d 5`.

## Reproduce (full)
```bash
pip install -r requirements.txt
python src/setup_nltk.py            # downloads Brown, Gutenberg, WordNet from GitHub into ./nltk_data
cd src
python make_dataset.py && python build_features.py && python train_detectors.py && python pca_analysis.py
python calib_quality.py
./run_all_main.sh                   # 10 detectors x 5 seeds (about 35 min on one core)
python run_extras.py cluster && python run_extras.py ensemble && python run_extras.py transfer
python run_extras.py advtrain && python run_extras.py sens
python make_assets.py && python make_assets2.py && python make_report.py
```
All scripts run from `src/` and use relative paths; seeds are fixed. The repository already contains the generated data (`data/`), trained detectors (`models/`) and figures (`figures/`), so the figures and report can be rebuilt without re-running the experiments:
`cd src && python make_assets.py && python make_assets2.py && python make_report.py`.

The slide deck was generated with `slides/build.js` (pptxgenjs; it relies on the `apply_theme.js` helper of the PowerPoint skill it was built with, so treat it as reference). `python slides/export_numbers.py` regenerates `slides/numbers.json` from the result CSVs.
## Contributions
- **Sreyan Parida:** Phases 1-2 (watermarked dataset, features, detectors, PCA), defence experiments (ensemble, transfer, adversarial training, sensitivity, K-means check), project report.
- **Pritish Nayak:** Phases 3-5 (edit actions, quality metric, bandit and MDP attackers), main 10-detector study and figures, live demo, slide deck.

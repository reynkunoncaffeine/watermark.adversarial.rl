import pandas as pd, numpy as np, joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)
from features import KEYED, KEYFREE

F = pd.read_csv("../data/features.csv")
SETS = {"keyed": KEYED, "keyfree": KEYFREE, "combined": KEYED + KEYFREE}
MODELS = {
    "LogReg": (LogisticRegression(max_iter=2000), {"clf__C": [0.1, 1, 10]}),
    "SVM-RBF": (SVC(probability=True, random_state=0), {"clf__C": [1, 10], "clf__gamma": ["scale", 0.05]}),
    "RandomForest": (RandomForestClassifier(random_state=0), {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 8]}),
    "AdaBoost": (AdaBoostClassifier(random_state=0), {"clf__n_estimators": [100, 300], "clf__learning_rate": [0.5, 1.0]}),
    "GradBoost": (GradientBoostingClassifier(random_state=0), {"clf__n_estimators": [100, 200], "clf__max_depth": [2, 3]}),
}
tr_idx, te_idx = train_test_split(F.index, test_size=0.2, stratify=F.label, random_state=0)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
rows, fig, axes = [], *plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)

for ax, (sname, cols) in zip(axes, SETS.items()):
    Xtr, ytr = F.loc[tr_idx, cols], F.loc[tr_idx, "label"]
    Xte, yte = F.loc[te_idx, cols], F.loc[te_idx, "label"]
    for mname, (est, grid) in MODELS.items():
        pipe = Pipeline([("sc", StandardScaler()), ("clf", est)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr)
        best = gs.best_estimator_
        p = best.predict_proba(Xte)[:, 1]; yhat = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, yhat).ravel()
        rows.append(dict(features=sname, model=mname, cv_auc=gs.best_score_,
                         train_auc=roc_auc_score(ytr, best.predict_proba(Xtr)[:, 1]),
                         test_auc=roc_auc_score(yte, p), acc=accuracy_score(yte, yhat),
                         precision=precision_score(yte, yhat), recall=recall_score(yte, yhat),
                         f1=f1_score(yte, yhat), TN=tn, FP=fp, FN=fn, TP=tp,
                         best_params=str(gs.best_params_)))
        fpr, tpr, _ = roc_curve(yte, p)
        ax.plot(fpr, tpr, label=f"{mname} (AUC={rows[-1]['test_auc']:.3f})")
        joblib.dump(best, f"../models/{sname}_{mname}.joblib")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_title(f"ROC - {sname} features")
    ax.set_xlabel("False positive rate"); ax.legend(fontsize=8, loc="lower right")
axes[0].set_ylabel("True positive rate")
fig.tight_layout(); fig.savefig("../figures/roc_curves.png", dpi=140)

R = pd.DataFrame(rows); R.to_csv("../data/detector_results.csv", index=False)
pd.set_option("display.width", 200)
print(R[["features", "model", "cv_auc", "train_auc", "test_auc", "acc", "precision", "recall", "f1"]].round(3).to_string(index=False))

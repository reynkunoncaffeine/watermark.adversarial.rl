import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA, KernelPCA
from sklearn.preprocessing import StandardScaler
from features import KEYED, KEYFREE

F = pd.read_csv("../data/features.csv"); y = F.label.values
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

def scatter(a, Z, title):
    for lab, name, c in [(0, "plain", "tab:blue"), (1, "watermarked", "tab:red")]:
        a.scatter(Z[y == lab, 0], Z[y == lab, 1], s=6, alpha=0.5, c=c, label=name)
    a.set_title(title); a.legend(markerscale=2)

Xk = StandardScaler().fit_transform(F[KEYED + KEYFREE])
p = PCA().fit(Xk)
cum = np.cumsum(p.explained_variance_ratio_)
print("PCA (all 13 features) cumulative variance:", np.round(cum[:6], 3))
print("components for 95% variance:", int(np.argmax(cum >= 0.95)) + 1)
scatter(ax[0], p.transform(Xk)[:, :2], "PCA - all features")

Xf = StandardScaler().fit_transform(F[KEYFREE])
scatter(ax[1], PCA(2).fit_transform(Xf), "PCA - key-free features")
scatter(ax[2], KernelPCA(2, kernel="rbf", gamma=0.1).fit_transform(Xf), "Kernel PCA (RBF) - key-free")
fig.tight_layout(); fig.savefig("../figures/pca_analysis.png", dpi=140)

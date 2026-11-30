"""Phase 6 extra experiments: ensemble, transfer, adversarial training, sensitivity, cluster check."""
import sys, pickle, random, ast, time, numpy as np, pandas as pd, joblib, warnings
warnings.filterwarnings("ignore")
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from run_main import run_detector, load_pools, metrics, Q_MIN, BUDGET, LAM
from attack_env import AttackEnv, setup
from bandit_attack import Bandit, run_episodes
from mdp_attack import Discretizer
from fastfeat import ALL, FastExtractor
from features import KEYED, KEYFREE
from watermark import generate

MODELS = ["LogReg", "SVM-RBF", "RandomForest", "AdaBoost", "GradBoost"]
COLS = {"keyed": KEYED, "keyfree": KEYFREE}
def make_est(m):
    return dict(LogReg=LogisticRegression(max_iter=2000), **{"SVM-RBF": SVC(probability=True, random_state=0)},
                RandomForest=RandomForestClassifier(random_state=0), AdaBoost=AdaBoostClassifier(random_state=0),
                GradBoost=GradientBoostingClassifier(random_state=0))[m]
def load_store(fs, m): return pickle.load(open(f"../data/main_{fs}_{m}.pkl", "rb"))

def ensemble():
    for fs in COLS: run_detector(fs, MODELS, seeds=5, tag=f"{fs}_Ensemble")

def transfer(n_seeds=2, n_ev=24):
    _, evp, _ = load_pools(); rows = []
    for fs in COLS:
        stores = {m: load_store(fs, m) for m in MODELS}
        for B in MODELS:
            lm, ex, E, o = setup(fs, [B]); env = AttackEnv(o, ex, E, Q_MIN, BUDGET, LAM)
            disc = Discretizer(stores[B]["s_ref"], Q_MIN, BUDGET); plain_p = stores[B]["plain_p"]
            for seed in range(n_seeds):
                ev = random.Random(7000 + seed).sample(evp, n_ev)
                for A in MODELS:
                    pi = stores[A]["mdp"][seed]["pi"]; arm = int(np.argmax(stores[A]["arm_means"][seed]["ucb"]))
                    for name, ch in (("mdp", lambda e, pi=pi: int(pi[disc(e)])), ("ucb_arm", lambda e, arm=arm: arm)):
                        recs = run_episodes(env, ev, random.Random(9000 + seed), ch)
                        m = metrics(recs, plain_p); m.update(fs=fs, source=A, target=B, attacker=name, seed=seed); rows.append(m)
            print("transfer done", fs, B, flush=True)
    pd.DataFrame(rows).to_csv("../data/transfer.csv", index=False)

def advtrain(n_adv_mdp=150, n_adv_rand=50, seeds=3):
    import os
    if os.path.exists("../data/advtrain_clean.csv"): return advtrain_attacks(seeds)
    d = pd.read_csv("../data/dataset.csv"); F = pd.read_csv("../data/features.csv")
    tr_idx, te_idx = train_test_split(F.index, test_size=0.2, stratify=F.label, random_state=0)
    R = pd.read_csv("../data/detector_results.csv"); rows = []
    wm_train = [d.tokens[i].split() for i in tr_idx if d.label[i] == 1]
    adv_texts = random.Random(11).sample(wm_train, n_adv_mdp + n_adv_rand)
    for fs in COLS:
        cols = COLS[fs]; idx = [ALL.index(c) for c in cols]
        for m in MODELS:
            st = load_store(fs, m); lm, ex, E, o = setup(fs, [m]); env = AttackEnv(o, ex, E, Q_MIN, BUDGET, LAM)
            disc = Discretizer(st["s_ref"], Q_MIN, BUDGET); pi = st["mdp"][0]["pi"]
            r1 = run_episodes(env, adv_texts[:n_adv_mdp], random.Random(1), lambda e: int(pi[disc(e)]))
            br = Bandit("random", random.Random(2))
            r2 = run_episodes(env, adv_texts[n_adv_mdp:], random.Random(2), lambda e: br.select())
            adv = [r["tokens"].split() for r in r1 + r2 if r["tokens"]]
            Xadv = np.array([ex.extract(t)[idx] for t in adv])
            X = np.vstack([F.loc[tr_idx, cols].values, Xadv]); y = np.r_[F.loc[tr_idx, "label"].values, np.ones(len(Xadv))]
            bp = ast.literal_eval(R[(R.features == fs) & (R.model == m)].best_params.iloc[0])
            est = make_est(m).set_params(**{k.replace("clf__", ""): v for k, v in bp.items()})
            pipe = Pipeline([("sc", StandardScaler()), ("clf", est)]).fit(pd.DataFrame(X, columns=cols), y)
            joblib.dump(pipe, f"../models/{fs}_{m}-AT.joblib")
            Xte = F.loc[te_idx, cols]; yte = F.loc[te_idx, "label"]
            p_new = pipe.predict_proba(Xte)[:, 1]; p_old = joblib.load(f"../models/{fs}_{m}.joblib").predict_proba(Xte)[:, 1]
            rows.append(dict(fs=fs, model=m, n_adv=len(Xadv), auc_clean_orig=roc_auc_score(yte, p_old),
                             auc_clean_AT=roc_auc_score(yte, p_new), acc_clean_orig=accuracy_score(yte, p_old >= .5),
                             acc_clean_AT=accuracy_score(yte, p_new >= .5)))
            print("advtrain model", fs, m, rows[-1]["auc_clean_orig"], rows[-1]["auc_clean_AT"], flush=True)
    pd.DataFrame(rows).to_csv("../data/advtrain_clean.csv", index=False)
    advtrain_attacks(seeds)

def advtrain_attacks(seeds=3):
    import os
    for fs in COLS:
        for m in MODELS:
            if os.path.exists(f"../data/main_{fs}_{m}-AT.csv"): continue
            run_detector(fs, [f"{m}-AT"], seeds=seeds, tag=f"{fs}_{m}-AT", verbose=False); print("AT attack done", fs, m, flush=True)

def sensitivity(seeds=3):
    lm = pickle.load(open("../data/lm.pkl", "rb")); ex = FastExtractor(lm); rows = []
    for delta, ntok in [(1.0, 200), (2.0, 200), (3.0, 200), (2.0, 100), (2.0, 400)]:
        rng = random.Random(7); texts, y = [], []
        for lab in (1, 0):
            for _ in range(300): texts.append(generate(lm, ntok, watermark=bool(lab), delta=delta, rng=rng)); y.append(lab)
        X = np.array([ex.extract(t) for t in texts]); y = np.array(y)
        tr, te = train_test_split(np.arange(len(y)), test_size=1 / 3, stratify=y, random_state=0)
        wm_te = [texts[i] for i in te if y[i] == 1]; pl_te = [texts[i] for i in te if y[i] == 0]
        pools = (wm_te[:50], wm_te[50:], pl_te[:100])
        for fs in COLS:
            idx = [ALL.index(c) for c in COLS[fs]]
            name = f"LogReg-d{delta}-n{ntok}"
            pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]).fit(pd.DataFrame(X[tr][:, idx], columns=COLS[fs]), y[tr])
            joblib.dump(pipe, f"../models/{fs}_{name}.joblib")
            auc = roc_auc_score(y[te], pipe.predict_proba(pd.DataFrame(X[te][:, idx], columns=COLS[fs]))[:, 1])
            df = run_detector(fs, [name], seeds=seeds, tag=f"sens_{fs}_d{delta}_n{ntok}", pools=pools, verbose=False)
            df["delta"], df["ntok"], df["clean_auc"] = delta, ntok, auc; rows.append(df)
            print("sens done", fs, delta, ntok, round(auc, 3), flush=True)
    pd.concat(rows).to_csv("../data/sensitivity.csv", index=False)

def cluster():
    d = pd.read_csv("../data/dataset.csv")
    tf = TfidfVectorizer(max_features=3000).fit(d.text); km = KMeans(8, n_init=10, random_state=0).fit(tf.transform(d.text))
    lab = lambda toks: km.predict(tf.transform([" ".join(t.split()) for t in toks]))
    sizes = np.bincount(km.labels_) / len(d); chance = float((sizes ** 2).sum()); rows = []
    for fs in COLS:
        for m in MODELS:
            st = load_store(fs, m)
            for att in ("random", "fixed", "eps", "ucb", "mdp"):
                pairs = [(r["tokens0"], r["tokens"]) for s in range(5) for r in st["episodes"][(att, s)] if r["tokens"] and "tokens0" in r]
                if not pairs: continue
                a, b = lab([p[0] for p in pairs]), lab([p[1] for p in pairs])
                rows.append(dict(fs=fs, det=m, attacker=att, n=len(pairs), same_cluster=float(np.mean(a == b))))
    out = pd.DataFrame(rows); out["chance_level"] = chance; out.to_csv("../data/cluster_preservation.csv", index=False)
    print(out.groupby("attacker").same_cluster.mean().round(3), "chance:", round(chance, 3))

if __name__ == "__main__":
    {"ensemble": ensemble, "transfer": transfer, "advtrain": advtrain, "sens": sensitivity, "cluster": cluster}[sys.argv[1]]()

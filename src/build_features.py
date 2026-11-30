import pandas as pd, pickle, os
from lm import load_corpus, NGramLM
from features import extract

if os.path.exists("../data/lm.pkl"):
    lm = pickle.load(open("../data/lm.pkl", "rb"))
else:
    lm = NGramLM(load_corpus()); pickle.dump(lm, open("../data/lm.pkl", "wb"))
d = pd.read_csv("../data/dataset.csv")
rows = [extract(t.split(), lm) for t in d.tokens]
F = pd.concat([d[["id", "label"]], pd.DataFrame(rows)], axis=1)
F.to_csv("../data/features.csv", index=False)
print(F.groupby("label").mean(numeric_only=True).T.round(3))

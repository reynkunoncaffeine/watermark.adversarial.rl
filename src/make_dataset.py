import random, pandas as pd
from lm import load_corpus, NGramLM
from watermark import generate, green_stats, detokenize

def main(n_per_class=1000, n_tokens=200, out="../data/dataset.csv"):
    lm = NGramLM(load_corpus())
    rng = random.Random(0)
    rows = []
    for label in (1, 0):
        for i in range(n_per_class):
            toks = generate(lm, n_tokens, watermark=bool(label), rng=rng)
            g, T, z = green_stats(toks)
            rows.append(dict(id=f"{label}_{i}", label=label, text=detokenize(toks),
                             tokens=" ".join(toks), z_score=z))
    pd.DataFrame(rows).sample(frac=1, random_state=0).to_csv(out, index=False)
    print("saved", out, len(rows))

if __name__ == "__main__":
    main()

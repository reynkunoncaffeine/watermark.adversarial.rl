"""Feature extraction for watermark detection.
KEYED features need the secret key (defender's view); KEYFREE features do not."""
import math, numpy as np
from collections import Counter
from watermark import is_green, green_stats

KEYED = ["z_score", "green_frac", "max_window_z", "min_window_z"]
KEYFREE = ["mean_logprob", "std_logprob", "ttr", "bigram_repeat", "mean_wordlen",
           "punct_rate", "mean_uni_logfreq", "top100_frac", "mean_ctx_entropy"]

def _window_z(tokens, key, gamma, win=50, stride=10):
    flags = [is_green(p, t, key, gamma) for p, t in zip(tokens, tokens[1:])]
    zs = []
    for s in range(0, max(1, len(flags) - win + 1), stride):
        w = flags[s:s + win]
        n = len(w)
        zs.append((sum(w) - gamma * n) / math.sqrt(n * gamma * (1 - gamma)))
    return max(zs), min(zs)

def extract(tokens, lm, key=42, gamma=0.5):
    g, T, z = green_stats(tokens, key, gamma)
    mx, mn = _window_z(tokens, key, gamma)
    lps, ents = [], []
    for a, b, c in zip(tokens, tokens[1:], tokens[2:]):
        d = lm.next_dist(a, b)
        lps.append(math.log(d.get(c, 1e-6)))
        ents.append(-sum(p * math.log(p) for p in d.values()))
    words = [t for t in tokens if t.isalpha()]
    bigrams = list(zip(tokens, tokens[1:]))
    tot_uni = sum(lm.uni.values())
    top100 = set(w for w, _ in lm.uni.most_common(100))
    return dict(
        z_score=z, green_frac=g / T, max_window_z=mx, min_window_z=mn,
        mean_logprob=np.mean(lps), std_logprob=np.std(lps),
        ttr=len(set(tokens)) / len(tokens),
        bigram_repeat=1 - len(set(bigrams)) / len(bigrams),
        mean_wordlen=np.mean([len(w) for w in words]) if words else 0,
        punct_rate=1 - len(words) / len(tokens),
        mean_uni_logfreq=np.mean([math.log((lm.uni[t] + 1) / tot_uni) for t in tokens]),
        top100_frac=np.mean([t in top100 for t in tokens]),
        mean_ctx_entropy=np.mean(ents),
    )

"""KGW-style green-list watermark: at each step the previous token + secret key
pseudo-randomly split the vocabulary; green tokens get a logit bonus delta."""
import hashlib, math, random

def is_green(prev, tok, key=42, gamma=0.5):
    h = hashlib.sha256(f"{key}|{prev}|{tok}".encode()).digest()
    return (int.from_bytes(h[:4], "big") / 2**32) < gamma

def generate(lm, n_tokens=200, watermark=True, delta=2.0, gamma=0.5, key=42, rng=None):
    rng = rng or random.Random()
    w1, w2 = rng.choice(lm.starts)
    out = [w1, w2]
    for _ in range(n_tokens - 2):
        dist = lm.next_dist(out[-2], out[-1])
        toks = list(dist)
        logits = [math.log(dist[t]) for t in toks]
        if watermark:
            logits = [l + (delta if is_green(out[-1], t, key, gamma) else 0.0)
                      for l, t in zip(logits, toks)]
        m = max(logits)
        probs = [math.exp(l - m) for l in logits]
        out.append(rng.choices(toks, weights=probs)[0])
    return out

def green_stats(tokens, key=42, gamma=0.5):
    """Return (num_green, num_scored, z_score) using the standard one-proportion z-test."""
    flags = [is_green(p, t, key, gamma) for p, t in zip(tokens, tokens[1:])]
    T, g = len(flags), sum(flags)
    z = (g - gamma * T) / math.sqrt(T * gamma * (1 - gamma)) if T else 0.0
    return g, T, z

def detokenize(tokens):
    s = " ".join(tokens)
    for p in ".,;?!":
        s = s.replace(f" {p}", p)
    return s

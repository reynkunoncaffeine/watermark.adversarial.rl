"""Small n-gram language model used as the 'LLM' that we watermark.
Interpolated trigram/bigram/unigram, restricted to a fixed vocabulary."""
import re, random
from collections import Counter, defaultdict

TOKEN_RE = re.compile(r"[a-z]+|[.,;?!]")

def load_corpus(max_tokens=1_500_000):
    import nltk
    import os; [nltk.data.path.append(p) for p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'nltk_data'), '/home/claude/nltk_data')]
    from nltk.corpus import brown, gutenberg
    toks = []
    for w in brown.words():
        toks.extend(TOKEN_RE.findall(w.lower()))
        if len(toks) > max_tokens // 2: break
    for w in gutenberg.words():
        toks.extend(TOKEN_RE.findall(w.lower()))
        if len(toks) > max_tokens: break
    return toks

class NGramLM:
    def __init__(self, tokens, vocab_size=4000):
        freq = Counter(tokens)
        self.vocab = [w for w, _ in freq.most_common(vocab_size)]
        vs = set(self.vocab)
        toks = [t for t in tokens if t in vs]
        self.uni = Counter(toks)
        self.bi = defaultdict(Counter)
        self.tri = defaultdict(Counter)
        for a, b in zip(toks, toks[1:]):
            self.bi[a][b] += 1
        for a, b, c in zip(toks, toks[1:], toks[2:]):
            self.tri[(a, b)][c] += 1
        self.top_uni = [w for w, _ in self.uni.most_common(40)]
        self.starts = [(a, b) for (a, b) in self.tri if a.isalpha() and b.isalpha()]

    def next_dist(self, w1, w2, l3=0.6, l2=0.3, l1=0.1):
        """Return dict token -> probability for the next token."""
        cands = Counter()
        tri, bi = self.tri.get((w1, w2), {}), self.bi.get(w2, {})
        t_tot, b_tot = sum(tri.values()) or 1, sum(bi.values()) or 1
        u_tot = sum(self.uni[w] for w in self.top_uni)
        for w, c in tri.items(): cands[w] += l3 * c / t_tot
        for w, c in bi.most_common(60): cands[w] += l2 * c / b_tot
        for w in self.top_uni: cands[w] += l1 * self.uni[w] / u_tot
        z = sum(cands.values())
        return {w: p / z for w, p in cands.items()}

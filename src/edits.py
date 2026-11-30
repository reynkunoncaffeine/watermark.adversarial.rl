"""Discrete edit actions (the attacker's arms) and the text-quality metric Q."""
import bisect, random, math
from nltk.corpus import wordnet as wn
import nltk
import os; [nltk.data.path.append(p) for p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'nltk_data'), '/home/claude/nltk_data')]

ARMS = ["synonym", "swap_adjacent", "swap_distant", "delete", "insert_filler", "lm_resample", "punct"]
PUNCT = set(".,;?!")

class Edits:
    def __init__(self, lm):
        self.lm = lm
        vs = set(lm.vocab)
        self.syn = {}
        for w in lm.vocab:
            if not w.isalpha(): continue
            s = set()
            for ss in wn.synsets(w):
                for l in ss.lemma_names():
                    l = l.lower()
                    if l != w and l in vs and l.isalpha(): s.add(l)
            if s: self.syn[w] = sorted(s)
        self.fillers = [w for w in lm.top_uni if w.isalpha()]

    # each action takes (tokens, origins, rng) and returns new (tokens, origins) or None if not applicable
    def apply(self, arm, toks, org, rng):
        n = len(toks)
        alpha = [i for i, t in enumerate(toks) if t.isalpha()]
        toks, org = list(toks), list(org)
        if arm == "synonym":
            c = [i for i in alpha if toks[i] in self.syn]
            if not c: return None
            i = rng.choice(c); toks[i] = rng.choice(self.syn[toks[i]]); org[i] = -1
        elif arm == "swap_adjacent":
            c = [i for i in range(n - 1) if toks[i].isalpha() and toks[i + 1].isalpha() and toks[i] != toks[i + 1]]
            if not c: return None
            i = rng.choice(c)
            toks[i], toks[i + 1] = toks[i + 1], toks[i]; org[i], org[i + 1] = org[i + 1], org[i]
        elif arm == "swap_distant":
            c = [i for i in alpha if i + 3 < n]
            if not c: return None
            i = rng.choice(c); j = min(n - 1, i + rng.randint(2, 5))
            if not toks[j].isalpha() or toks[i] == toks[j]: return None
            toks[i], toks[j] = toks[j], toks[i]; org[i], org[j] = org[j], org[i]
        elif arm == "delete":
            if len(alpha) < 20: return None
            i = rng.choice(alpha); del toks[i]; del org[i]
        elif arm == "insert_filler":
            i = rng.randint(1, n - 1); toks.insert(i, rng.choice(self.fillers)); org.insert(i, -1)
        elif arm == "lm_resample":
            c = [i for i in alpha if i >= 2]
            if not c: return None
            i = rng.choice(c)
            d = self.lm.next_dist(toks[i - 2], toks[i - 1]); d.pop(toks[i], None)
            if not d: return None
            toks[i] = rng.choices(list(d), weights=list(d.values()))[0]; org[i] = -1
        elif arm == "punct":
            commas = [i for i, t in enumerate(toks) if t == ","]
            if commas and rng.random() < 0.5:
                i = rng.choice(commas); del toks[i]; del org[i]
            else:
                c = [i for i in alpha if i + 1 < n and toks[i + 1].isalpha()]
                if not c: return None
                i = rng.choice(c) + 1; toks.insert(i, ","); org.insert(i, -1)
        else:
            raise ValueError(f"unknown edit action: {arm!r}")
        return toks, org

def _lis(seq):
    tails = []
    for x in seq:
        if x < 0: continue
        j = bisect.bisect_left(tails, x)
        if j == len(tails): tails.append(x)
        else: tails[j] = x
    return len(tails)

def quality(orig_tokens, toks, org, lp_orig, lp_new):
    """Q in [0,1] = 0.5*alignment similarity + 0.25*word-set Jaccard + 0.25*fluency.
    No embeddings: purely lexical + n-gram-LM based."""
    s_tok = 2 * _lis(org) / (len(orig_tokens) + len(toks))
    a, b = set(orig_tokens), set(toks)
    jac = len(a & b) / len(a | b)
    fl = min(1.0, max(0.0, 1 - max(0.0, lp_orig - lp_new) / 2.0))
    return 0.5 * s_tok + 0.25 * jac + 0.25 * fl

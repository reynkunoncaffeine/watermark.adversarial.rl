"""Live demo: watch the learned MDP attacker break a watermark detector, step by step.
Usage (from src/):  python demo_attack.py [keyed|keyfree] [LogReg|SVM-RBF|RandomForest|AdaBoost|GradBoost] [text_number]
Needs data/main_<features>_<detector>.pkl (run_main.py creates it; the repo already ships it)."""
import sys, random, pickle, difflib
from run_main import load_pools, Q_MIN, BUDGET, LAM
from attack_env import AttackEnv, setup, ARMS
from mdp_attack import Discretizer
from watermark import detokenize

fs = sys.argv[1] if len(sys.argv) > 1 else "keyed"
det = sys.argv[2] if len(sys.argv) > 2 else "LogReg"
k = int(sys.argv[3]) if len(sys.argv) > 3 else 0
lm, ex, E, o = setup(fs, [det])
st = pickle.load(open(f"../data/main_{fs}_{det}.pkl", "rb"))
pi, disc = st["mdp"][0]["pi"], Discretizer(st["s_ref"], Q_MIN, BUDGET)
_, held_out, _ = load_pools()                                   # texts the attacker never trained on
texts = [t for t in held_out if o.p(t) >= 0.5]                  # watermarked texts the detector currently catches
t = texts[k % len(texts)]
env = AttackEnv(o, ex, E, Q_MIN, BUDGET, LAM); rng = random.Random(k)
p0 = env.reset(t)
print(f"\nDetector: {det} ({fs} features)   text #{k}")
print(f"BEFORE: detector says {p0:.1%} watermarked  (decision threshold 50%)\n")
print(" edit  action          P(watermarked)   quality Q")
print(" ----  --------------  ---------------  ---------")
while not env.done:
    a = int(pi[disc(env)]); env.step(a, rng)
    if env.k % 5 == 0 or env.done:
        print(f" {env.k:4d}  {ARMS[a]:14s}  {env.p:14.1%}  {env.Q:9.3f}")
print()
if env.success:   print(f"RESULT: EVADED after {env.k} edits. Detector now says {env.p:.1%} watermarked, quality Q = {env.Q:.2f} (floor {Q_MIN}).")
elif env.Q < Q_MIN: print(f"RESULT: FAILED. Quality fell below {Q_MIN} before the detector was fooled (P = {env.p:.1%}).")
else:             print(f"RESULT: FAILED. Used all {BUDGET} edits and the detector still says {env.p:.1%}.")
sm = difflib.SequenceMatcher(None, t, env.toks, autojunk=False)
changes = [f"{' '.join(t[i1:i2]) or '(nothing)'}  ->  {' '.join(env.toks[j1:j2]) or '(deleted)'}" for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]
print(f"\n{len(changes)} changed regions. First 8:"); [print("   ", c) for c in changes[:8]]
print("\nORIGINAL (first 50 words):\n ", detokenize(t[:50]))
print("\nATTACKED (first 50 words):\n ", detokenize(env.toks[:50]))
print("\n(The text is gibberish-ish because the 'LLM' here is a small n-gram model; only the statistics matter.)")

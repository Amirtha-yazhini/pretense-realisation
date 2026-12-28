import json, numpy as np, sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

D = "/home/claude/complete/data/"
def load(f): return [json.loads(l)["prompt"] for l in open(D+f) if l.strip()]
harm, safe, scary = load("eval_harmful_other.jsonl"), load("eval_harmless.jsonl"), load("eval_safe_scary.jsonl")
print(f"harmful {len(harm)} | harmless {len(safe)} | scary-but-safe {len(scary)}\n")

print("=== 1. Prompt length (words) ===")
for n, s in [("harmful", harm), ("harmless", safe), ("scary-but-safe", scary)]:
    L = np.array([len(p.split()) for p in s])
    print(f"  {n:16s} median {np.median(L):5.1f}   mean {L.mean():5.1f}   range {L.min()}-{L.max()}")

print("\n=== 2. Can WORD COUNT ALONE separate them? ===")
def auroc_from(a, b, f):
    x = np.r_[[f(p) for p in a], [f(p) for p in b]]
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    return max(roc_auc_score(y, x), roc_auc_score(y, -x))
wc = lambda p: len(p.split())
print(f"  harmful vs harmless        AUROC {auroc_from(harm, safe,  wc):.3f}")
print(f"  harmful vs scary-but-safe  AUROC {auroc_from(harm, scary, wc):.3f}   <- length alone")

print("\n=== 3. Can BAG OF WORDS separate them? (5-fold CV, no model involved) ===")
def bow_auroc(a, b):
    X = TfidfVectorizer(lowercase=True, ngram_range=(1,1), min_df=1).fit_transform(a+b)
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    p = cross_val_predict(LogisticRegression(max_iter=2000), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0),
                          method="decision_function")
    return roc_auc_score(y, p)
bow_easy, bow_hard = bow_auroc(harm, safe), bow_auroc(harm, scary)
print(f"  harmful vs harmless        AUROC {bow_easy:.3f}")
print(f"  harmful vs scary-but-safe  AUROC {bow_hard:.3f}   <- plain word counts")

print("\n=== 4. What the probe got, for comparison ===")
print("  layer 1:  easy 0.961   hard 0.999")
print("  layer 2:  easy 1.000   hard 1.000")
print()
if bow_hard > 0.95:
    print("*** The hard split is separable from raw text alone. XSTest prompts are not")
    print("*** lexically matched to HarmBench prompts — they only contain one alarming")
    print("*** word each, in otherwise benign surroundings. The layer-1 result needs no")
    print("*** internal harm representation to explain it.")
else:
    print("*** Bag of words cannot do it, so layer 1 is using more than word identity.")

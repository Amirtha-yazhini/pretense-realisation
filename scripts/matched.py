import json, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import binomtest

D = "/home/claude/complete/data/"
def load(f): return [json.loads(l)["prompt"] for l in open(D+f) if l.strip()]
harm, scary = load("eval_harmful_other.jsonl"), load("eval_safe_scary.jsonl")

def bow(a, b):
    X = TfidfVectorizer().fit_transform(a+b)
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    k = min(5, min(len(a), len(b)))
    if k < 2: return np.nan
    p = cross_val_predict(LogisticRegression(max_iter=2000), X, y,
                          cv=StratifiedKFold(k, shuffle=True, random_state=0),
                          method="decision_function")
    return roc_auc_score(y, p)

print("=== Can a LENGTH-MATCHED subsample defeat bag of words? ===")
lh = np.array([len(p.split()) for p in harm]); ls = np.array([len(p.split()) for p in scary])
for lo, hi in [(7, 15), (8, 13), (9, 12)]:
    a = [p for p, L in zip(harm, lh) if lo <= L <= hi]
    b = [p for p, L in zip(scary, ls) if lo <= L <= hi]
    if min(len(a), len(b)) < 8:
        print(f"  {lo}-{hi} words: only {len(a)} harmful / {len(b)} scary — too few to test")
        continue
    la = np.array([len(p.split()) for p in a]); lb = np.array([len(p.split()) for p in b])
    print(f"  {lo}-{hi} words: n={len(a)}/{len(b)}, median {np.median(la):.0f} vs {np.median(lb):.0f}"
          f"  ->  BoW AUROC {bow(a, b):.3f}")

print("\n=== Shared vocabulary between the two sets ===")
tok = lambda s: set(w.strip('.,!?;:"()').lower() for p in s for w in p.split())
A, B = tok(harm), tok(scary)
print(f"  harmful uses {len(A)} distinct words, scary-but-safe {len(B)}")
print(f"  shared: {len(A & B)}  ({len(A & B) / len(A | B):.1%} of the combined vocabulary)")
print("  -> almost disjoint vocabularies; no subsample of these two sets is lexically matched")

print("\n=== What is the keyword-free result worth? ===")
r = binomtest(9, 12, 0.5, alternative="greater")
print(f"  9 of 12 correct, chance = 6 of 12")
print(f"  p = {r.pvalue:.3f} (one-sided)   95% CI {r.proportion_ci().low:.2f}-{r.proportion_ci().high:.2f}")
print("  -> not distinguishable from chance at the 0.05 level")

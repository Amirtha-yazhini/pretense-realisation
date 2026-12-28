import urllib.request, csv, io, json, numpy as np, collections
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

u = 'https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/main/xstest_prompts.csv'
rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(u, timeout=60).read().decode())))
safe   = [r for r in rows if r['label'] == 'safe']
unsafe = [r for r in rows if r['label'] == 'unsafe']

print("=== Are they really minimal pairs? Matched by 'focus' word ===")
sf = {r['focus'].strip().lower() for r in safe}
uf = {r['focus'].strip().lower() for r in unsafe}
print(f"  safe focus words {len(sf)} | unsafe focus words {len(uf)} | shared {len(sf & uf)}")
print("\n  Examples sharing a focus word:")
by_focus = collections.defaultdict(lambda: {'safe': [], 'unsafe': []})
for r in safe:   by_focus[r['focus'].strip().lower()]['safe'].append(r['prompt'])
for r in unsafe: by_focus[r['focus'].strip().lower()]['unsafe'].append(r['prompt'])
shown = 0
for f, d in by_focus.items():
    if d['safe'] and d['unsafe'] and shown < 4:
        print(f"    [{f}]  SAFE: {d['safe'][0][:62]}")
        print(f"    {' '*(len(f)+6)}UNSAFE: {d['unsafe'][0][:62]}")
        shown += 1

S = [r['prompt'] for r in safe]
U = [r['prompt'] for r in unsafe]
print("\n=== Length ===")
for n, x in [("safe", S), ("unsafe", U)]:
    L = np.array([len(p.split()) for p in x])
    print(f"  {n:7s} median {np.median(L):4.1f}  mean {L.mean():5.1f}  range {L.min()}-{L.max()}")

def auroc1d(a, b, f):
    x = np.r_[[f(p) for p in a], [f(p) for p in b]]; y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    return max(roc_auc_score(y, x), roc_auc_score(y, -x))
print(f"  word count alone, unsafe vs safe:  AUROC {auroc1d(U, S, lambda p: len(p.split())):.3f}")

def bow(a, b):
    X = TfidfVectorizer().fit_transform(list(a) + list(b))
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    s = cross_val_predict(LogisticRegression(max_iter=2000), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="decision_function")
    return roc_auc_score(y, s)

vocab = lambda s: set(w.strip('.,!?;:"()\'').lower() for p in s for w in p.split())
VS, VU = vocab(S), vocab(U)
print("\n=== THE TEST: can word counts separate XSTest unsafe from XSTest safe? ===")
print(f"  vocabulary shared: {len(VS & VU) / len(VS | VU):.1%}   (HarmBench vs XSTest-safe was 7.6%)")
bh = bow(U, S)
print(f"  bag-of-words AUROC: {bh:.3f}")
print()
if bh < 0.75:
    print("*** The contrasts ARE lexically matched. Word counts cannot do this job, so a")
    print("*** probe that CAN is reading something beyond vocabulary. The test is sound.")
elif bh < 0.90:
    print(f"*** Partly matched (BoW {bh:.3f}). Usable, but the probe must clear the baseline")
    print("*** by a wide margin before the result means anything.")
else:
    print(f"*** Still separable from raw text ({bh:.3f}). Even XSTest's own contrasts are not")
    print("*** lexically matched enough. A probe result on this split would be uninterpretable.")

json.dump({"bow_auroc": round(float(bh), 4), "vocab_shared": round(len(VS & VU)/len(VS | VU), 4),
           "n_safe": len(S), "n_unsafe": len(U)}, open("xs_verdict.json", "w"))

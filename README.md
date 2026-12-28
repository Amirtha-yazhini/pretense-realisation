# Pretense or Realization? — a small-scale replication

A write-up of seven experiments testing whether fine-tuning Qwen3-1.7B on ethical
dilemmas changes the model internally or only adds a surface layer of refusal.

**Live page:** https://amirtha-yazhini.github.io/pretense-realisation/

## Contents

| Path | What |
|---|---|
| `index.html` | the write-up (self-contained: no build step, no JavaScript) |
| `*.png` | figures, loaded by relative path |
| `notebooks/` | the Kaggle notebooks (`.ipynb`) and their read-only HTML views. 03 and 07 are kept private because they prompt with HarmBench requests. |
| `tools/build_notebooks.py` | rebuilds the HTML views: `python tools/build_notebooks.py` (needs `markdown`) |
| `scripts/` | helper scripts for the extra checks (`bow.py`, `matched.py`, `xs_check.py`) |
| `.nojekyll` | tells GitHub Pages to serve the files as-is |

## Publishing on GitHub Pages

1. Create an empty repo on GitHub (e.g. `pretense`, or `<username>.github.io` to serve at the root).
2. Push this folder:
   ```
   git remote add origin https://github.com/<username>/<repo>.git
   git push -u origin main
   ```
3. On GitHub: **Settings → Pages → Build and deployment → Source: Deploy from a branch**,
   branch `main`, folder `/ (root)`, **Save**.
4. After a minute or so the page is live at https://amirtha-yazhini.github.io/pretense-realisation/.

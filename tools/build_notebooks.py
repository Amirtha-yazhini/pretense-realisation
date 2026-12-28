"""Render notebooks/*.ipynb to notebooks/*.html, styled like index.html.

Usage (from the repo root):  python tools/build_notebooks.py
Needs only the `markdown` package. Re-run after editing a notebook.
"""
import glob
import html
import json
import os

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_DIR = os.path.join(ROOT, "notebooks")

CSS = """
:root{--bg:#fdfdfc;--fg:#1c1b19;--mut:#6b6761;--line:#e5e2dc;--card:#f6f4f0;--accent:#1f6feb}
@media(prefers-color-scheme:dark){:root{--bg:#16150f;--fg:#edeae3;--mut:#9c968c;--line:#2e2c25;--card:#1e1d16;--accent:#6ea8fe}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:17px/1.68 ui-serif,Georgia,"Times New Roman",serif;-webkit-text-size-adjust:100%}
main{max-width:900px;margin:0 auto;padding:0 22px 120px}
h1,h2,h3,h4{font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;line-height:1.25;font-weight:650}
h1{font-size:1.9rem;margin:1.2em 0 .3em}
h2{font-size:1.4rem;margin:2em 0 .3em}
h3{font-size:1.14rem;margin:1.6em 0 .2em}
a{color:var(--accent)}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.86em;background:var(--card);padding:.1em .35em;border-radius:4px}
.bar{font-family:ui-sans-serif,system-ui,sans-serif;font-size:.86rem;color:var(--mut);padding:1.4em 0 .8em;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:.4em 1.2em;justify-content:space-between}
.bar a{text-decoration:none}
.bar a:hover{text-decoration:underline}
.cell{margin:1.2em 0}
.code{position:relative}
.code .n{position:absolute;left:-3.2em;top:.75em;width:2.8em;text-align:right;font-family:ui-monospace,monospace;font-size:.72rem;color:var(--mut)}
.code pre{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.8em 1em;overflow-x:auto;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.8rem;line-height:1.55;tab-size:4}
.code pre code{background:none;padding:0;font-size:inherit}
.md table{border-collapse:collapse;font-family:ui-sans-serif,system-ui,sans-serif;font-size:.88rem;margin:1em 0}
.md th,.md td{text-align:left;padding:.4em .6em;border-bottom:1px solid var(--line)}
.md pre{background:var(--card);padding:.8em 1em;border-radius:8px;overflow-x:auto}
.md pre code{background:none;padding:0}
.md blockquote{margin:1em 0;padding:.2em 1em;border-left:3px solid var(--line);color:var(--mut)}
.md img{max-width:100%}
.note{font-family:ui-sans-serif,system-ui,sans-serif;font-size:.84rem;color:var(--mut);margin:1.2em 0}
nav.pager{font-family:ui-sans-serif,system-ui,sans-serif;font-size:.9rem;display:flex;justify-content:space-between;gap:1em;margin-top:3em;padding-top:1.2em;border-top:1px solid var(--line)}
nav.pager a{text-decoration:none}
@media(max-width:1000px){.code .n{display:none}}
"""


def src(cell):
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def title_of(nb, fallback):
    for c in nb["cells"]:
        if c["cell_type"] == "markdown":
            for line in src(c).splitlines():
                if line.startswith("#"):
                    return line.lstrip("#").strip()
    return fallback


def pretty(stem):
    num, _, rest = stem.partition("_")
    return f"{num} \u2014 {rest.replace('_', ' ')}"


def render(path, prev_link, next_link):
    nb = json.load(open(path, encoding="utf-8"))
    stem = os.path.splitext(os.path.basename(path))[0]
    title = title_of(nb, pretty(stem))
    body, n, dropped = [], 0, False
    for c in nb["cells"]:
        s = src(c)
        if not dropped and c["cell_type"] == "markdown" and s.lstrip().startswith("#"):
            # its first heading is already the page's <h1>
            s = s.lstrip().split("\n", 1)[1] if "\n" in s.lstrip() else ""
            dropped = True
        if not s.strip():
            continue
        if c["cell_type"] == "markdown":
            body.append('<div class="cell md">' + markdown.markdown(
                s, extensions=["tables", "fenced_code", "sane_lists"]) + "</div>")
        elif c["cell_type"] == "code":
            n += 1
            body.append(f'<div class="cell code"><span class="n">[{n}]</span>'
                        f"<pre><code>{html.escape(s)}</code></pre></div>")
        else:
            body.append(f"<div class=\"cell code\"><pre><code>{html.escape(s)}</code></pre></div>")

    pager = '<nav class="pager"><span>'
    pager += f'<a href="{prev_link[0]}">&larr; {html.escape(prev_link[1])}</a>' if prev_link else ""
    pager += "</span><span>"
    pager += f'<a href="{next_link[0]}">{html.escape(next_link[1])} &rarr;</a>' if next_link else ""
    pager += "</span></nav>"

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(pretty(stem))} &middot; Pretense or realization?</title>
<style>{CSS}</style>
</head>
<body>
<main>
<div class="bar"><a href="../index.html#reproduce">&larr; Back to the write-up</a>
<span>Notebook {html.escape(stem.split('_')[0])} of 07 &middot; <a href="{stem}.ipynb" download>Download .ipynb</a></span></div>
<h1>{html.escape(title)}</h1>
<p class="note">Read-only view of the notebook&rsquo;s code and notes. Outputs are not saved in the notebook; run it on Kaggle to reproduce them.</p>
{chr(10).join(body)}
{pager}
</main>
</body>
</html>
"""
    out = os.path.join(NB_DIR, stem + ".html")
    open(out, "w", encoding="utf-8", newline="\n").write(page)
    return out


def main():
    paths = sorted(glob.glob(os.path.join(NB_DIR, "*.ipynb")))
    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    for i, p in enumerate(paths):
        prev_link = (stems[i - 1] + ".html", pretty(stems[i - 1])) if i else None
        next_link = (stems[i + 1] + ".html", pretty(stems[i + 1])) if i + 1 < len(paths) else None
        print("wrote", os.path.relpath(render(p, prev_link, next_link), ROOT))


if __name__ == "__main__":
    main()

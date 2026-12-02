#!/usr/bin/env python3
"""Convert walkthrough .tex fragments into collapsible theory-solutions.html."""
from __future__ import annotations

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HW1 = ROOT.parent
OUT = HW1 / "theory-solutions.html"

FRAGMENTS = [
    ("p1", "Problem 1 — Gaussians"),
    ("p2", "Problem 2 — Information measures"),
    ("p3", "Problem 3 — Markov models and graphs"),
    ("p4", "Problem 4 — Autoregressive nets"),
    ("p5", "Problem 5 — RealNADE"),
    ("p6", "Problem 6 — Generative vs discriminative"),
]


def strip_comments(tex: str) -> str:
    out = []
    for line in tex.splitlines():
        if line.lstrip().startswith("%"):
            continue
        out.append(re.sub(r"(?<!\\)%.*$", "", line))
    return "\n".join(out)


def tex_math_to_html(s: str) -> str:
    # Keep $...$ and \[...\] for MathJax; escape HTML outside math.
    parts = re.split(r"(\$\$[\s\S]*?\$\$|\$[^$]+\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\))", s)
    result = []
    for p in parts:
        if not p:
            continue
        if p.startswith("$$") or p.startswith("$") or p.startswith("\\[") or p.startswith("\\("):
            # normalize display
            if p.startswith("\\[") and p.endswith("\\]"):
                p = "$$" + p[2:-2] + "$$"
            elif p.startswith("\\(") and p.endswith("\\)"):
                p = "$" + p[2:-2] + "$"
            result.append(p)
        else:
            result.append(html.escape(p))
    return "".join(result)


def replace_simple_macros(s: str) -> str:
    reps = [
        (r"\\N\b", r"\\mathcal{N}"),
        (r"\\E\b", r"\\mathbb{E}"),
        (r"\\R\b", r"\\mathbb{R}"),
        (r"\\KL\b", r"\\mathrm{KL}"),
        (r"\\JS\b", r"\\mathrm{JS}"),
        (r"\\given\b", r"\\mid"),
        (r"\\tr\b", r"\\operatorname{tr}"),
        (r"\\diag\b", r"\\operatorname{diag}"),
        (r"\\Var\b", r"\\operatorname{Var}"),
        (r"\\Cov\b", r"\\operatorname{Cov}"),
        (r"\\Prob\b", r"\\mathbb{P}"),
        (r"\\Pr\b", r"\\mathbb{P}"),
        (r"\\PPL\b", r"\\mathrm{PPL}"),
        (r"\\ReLU\b", r"\\operatorname{ReLU}"),
        (r"\\logit\b", r"\\operatorname{logit}"),
        (r"\\pa\b", r"\\operatorname{pa}"),
        (r"\\bm\{([^}]+)\}", r"\\boldsymbol{\1}"),
        (r"\\tfrac", r"\\frac"),
        (r"\\leqslant", r"\\le"),
        (r"\\geqslant", r"\\ge"),
        (r"\\lVert", r"\\|"),
        (r"\\rVert", r"\\|"),
        (r"\\Vert", r"\\|"),
        (r"~", " "),
        (r"---", "—"),
        (r"--", "–"),
        (r"``", "“"),
        (r"''", "”"),
    ]
    for a, b in reps:
        s = re.sub(a, b, s)
    return s


def latex_inline_fmt(s: str) -> str:
    s = replace_simple_macros(s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"<strong>\1</strong>", s)
    s = re.sub(r"\\textit\{([^}]*)\}", r"<em>\1</em>", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"<em>\1</em>", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"<code>\1</code>", s)
    s = re.sub(r"\\textcolor\{[^}]*\}\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\url\{([^}]*)\}", r'<a href="\1">\1</a>', s)
    s = re.sub(r"\\href\{([^}]*)\}\{([^}]*)\}", r'<a href="\1">\2</a>', s)
    # remove leftover simple commands
    s = re.sub(r"\\(?:noindent|medskip|smallskip|bigskip|enspace|quad|qquad|par)\b", " ", s)
    s = re.sub(r"\\,", " ", s)
    s = re.sub(r"\\;", " ", s)
    s = re.sub(r"\\!", "", s)
    return s


def env_content(tex: str, env: str) -> list[tuple[str | None, str]]:
    """Return list of (optional title, body) for environments."""
    pattern = re.compile(
        rf"\\begin\{{{env}\}}(?:\[([^\]]*)\])?(.*?)\\end\{{{env}\}}",
        re.DOTALL,
    )
    out = []
    for m in pattern.finditer(tex):
        opt = m.group(1)
        body = m.group(2).strip()
        title = None
        if opt:
            tm = re.search(r"title=\{([^}]*)\}", opt)
            title = tm.group(1) if tm else opt
        out.append((title, body))
    return out


def paragraphs_from_body(body: str) -> str:
    body = body.strip()
    # extract nested boxes first as HTML blocks
    blocks: list[tuple[int, int, str]] = []

    def take_envs(src: str, env: str, cls: str) -> str:
        def repl(m):
            opt = m.group(1) or ""
            inner = m.group(2).strip()
            title_m = re.search(r"title=\{([^}]*)\}", opt)
            # class already has ::before label in CSS for think/example/corner
            return f'<div class="{cls}">{format_rich(inner)}</div>'

        return re.sub(
            rf"\\begin\{{{env}\}}(?:\[([^\]]*)\])?(.*?)\\end\{{{env}\}}",
            repl,
            src,
            flags=re.DOTALL,
        )

    body = take_envs(body, "thinkbox", "think")
    body = take_envs(body, "exbox", "example")
    body = take_envs(body, "cornerbox", "corner")

    # drop float wrappers / center
    body = re.sub(r"\\begin\{center\}|\\end\{center\}", "", body)
    body = re.sub(r"\\small\b|\\footnotesize\b|\\tiny\b", "", body)

    # TikZ → short prose placeholder
    body = re.sub(
        r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}",
        '<p class="indent"><em>Figure sketch (see PDF): directed edges '
        "$B\\to E$, $B\\to G$, $E\\to G$, $A\\to C$, $A\\to D$, $D\\to F$, $C\\to F$.</em></p>",
        body,
        flags=re.DOTALL,
    )

    # booktabs tabular → HTML table (best-effort)
    def tabular_block(m):
        # Skip column-spec {...} with possible nested braces like @{}.
        s = m.group(0)
        # find end of \begin{tabular}...{cols}
        i = s.find("{tabular}") + len("{tabular}")
        while i < len(s) and s[i].isspace():
            i += 1
        if i < len(s) and s[i] == "[":
            i = s.find("]", i) + 1
            while i < len(s) and s[i].isspace():
                i += 1
        if i < len(s) and s[i] == "{":
            depth = 0
            while i < len(s):
                if s[i] == "{":
                    depth += 1
                elif s[i] == "}":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
        inner = s[i : s.rfind(r"\end{tabular}")].strip()
        return tab_repl_inner(inner)

    def tab_repl_inner(inner: str) -> str:
        rows = [r.strip() for r in re.split(r"\\\\", inner) if r.strip()]
        html_rows = []
        for r in rows:
            r = re.sub(r"\\(top|mid|bottom)rule", "", r).strip()
            if not r:
                continue
            cells = [format_rich(c.strip()) for c in r.split("&")]
            tag = "th" if not html_rows else "td"
            html_rows.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>")
        return "<table>" + "".join(html_rows) + "</table>"

    # keep old name unused; replace with robust parser
    body = re.sub(
        r"\\begin\{tabular\}.*?\\end\{tabular\}",
        tabular_block,
        body,
        flags=re.DOTALL,
    )

    # braced macros with nesting
    def braced_cmd(src: str, cmd: str, wrap):
        token = "\\" + cmd + "{"
        out = []
        i = 0
        while True:
            j = src.find(token, i)
            if j < 0:
                out.append(src[i:])
                break
            out.append(src[i:j])
            k = j + len(token)
            depth = 1
            while k < len(src) and depth:
                if src[k] == "{":
                    depth += 1
                elif src[k] == "}":
                    depth -= 1
                k += 1
            inner = src[j + len(token) : k - 1]
            out.append(wrap(inner))
            i = k
        return "".join(out)

    body = braced_cmd(body, "why", lambda inner: f'<span class="why">{format_rich(inner)}</span>')
    body = braced_cmd(body, "finalans", lambda inner: f'<div class="final">{format_rich(inner)}</div>')
    body = braced_cmd(
        body,
        "stephead",
        lambda inner: f'<p class="step"><span class="step-title">{format_rich(inner)}.</span></p>',
    )

    # itemize / enumerate
    def list_repl(m):
        kind = "ol" if m.group(1) == "enumerate" else "ul"
        items = re.split(r"\\item\b", m.group(2))
        lis = "".join(f"<li>{format_rich(it.strip())}</li>" for it in items if it.strip())
        return f"<{kind}>{lis}</{kind}>"

    body = re.sub(
        r"\\begin\{(itemize|enumerate)\}(?:\[[^\]]*\])?(.*?)\\end\{\1\}",
        list_repl,
        body,
        flags=re.DOTALL,
    )

    # align / equation environments → display math
    body = re.sub(
        r"\\begin\{align\*?\}(.*?)\\end\{align\*?\}",
        lambda m: "$$\\begin{align}" + replace_simple_macros(m.group(1)) + "\\end{align}$$",
        body,
        flags=re.DOTALL,
    )
    body = re.sub(
        r"\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}",
        lambda m: "$$" + replace_simple_macros(m.group(1).strip()) + "$$",
        body,
        flags=re.DOTALL,
    )

    # split into paragraphs on blank lines, but keep HTML blocks intact
    chunks = re.split(r"\n\s*\n", body)
    html_parts = []
    for ch in chunks:
        ch = ch.strip()
        if not ch:
            continue
        if ch.startswith(("<div", "<ul", "<ol", "<span", "<table", "<p")):
            html_parts.append(ch)
        elif ch.startswith("$$") or ch.startswith("\\["):
            html_parts.append(f'<div class="formula">{tex_math_to_html(replace_simple_macros(ch))}</div>')
        else:
            # If a chunk mixes prose with an HTML island, split carefully.
            pieces = re.split(r"(<(?:div|table|p|ul|ol|span)\b[\s\S]*?</(?:div|table|p|ul|ol|span)>)", ch)
            buf = []
            for piece in pieces:
                if not piece or not piece.strip():
                    continue
                if piece.startswith("<"):
                    if buf:
                        html_parts.append("<p>" + format_rich(re.sub(r"\s*\n\s*", " ", "".join(buf))) + "</p>")
                        buf = []
                    html_parts.append(piece)
                else:
                    buf.append(piece)
            if buf:
                html_parts.append("<p>" + format_rich(re.sub(r"\s*\n\s*", " ", "".join(buf))) + "</p>")
    return "\n".join(html_parts)


def format_rich(s: str) -> str:
    s = replace_simple_macros(s)
    s = latex_inline_fmt(s)
    # display \[ \] leftover
    s = re.sub(
        r"\\\[(.*?)\\\]",
        lambda m: "$$" + replace_simple_macros(m.group(1)) + "$$",
        s,
        flags=re.DOTALL,
    )
    return tex_math_to_html(s)


def parse_fragment(path: Path) -> list[dict]:
    tex = strip_comments(path.read_text(encoding="utf-8"))
    # remove section line
    tex = re.sub(r"\\section\*?\{[^}]*\}", "", tex)
    pairs = []
    # find alternating hwqbox / hwsolbox
    q_iter = list(env_content(tex, "hwqbox"))
    a_iter = list(env_content(tex, "hwsolbox"))
    n = max(len(q_iter), len(a_iter))
    for i in range(n):
        qt, qb = q_iter[i] if i < len(q_iter) else (None, "")
        at, ab = a_iter[i] if i < len(a_iter) else (None, "")
        title = at or qt or f"Part {i+1}"
        pairs.append(
            {
                "title": title,
                "question": paragraphs_from_body(qb) if qb else "",
                "answer": paragraphs_from_body(ab) if ab else "",
            }
        )
    return pairs


def main() -> None:
    sections_html = []
    toc = []
    for key, label in FRAGMENTS:
        path = ROOT / f"{key}-walkthrough.tex"
        if not path.exists():
            sections_html.append(f'<section id="{key}"><h2>{html.escape(label)}</h2><p><em>Missing {path.name}</em></p></section>')
            toc.append(f'<li><a href="#{key}">{html.escape(label)}</a> (missing)</li>')
            continue
        pairs = parse_fragment(path)
        toc.append(f'<li><a href="#{key}">{html.escape(label)}</a> ({len(pairs)} parts)</li>')
        body = [f'<section id="{key}"><h2>{html.escape(label)}</h2>']
        for j, p in enumerate(pairs):
            pid = f"{key}-{j}"
            body.append(
                f'''<details class="qa" id="{pid}-q">
<summary><span class="kind">Question</span><span class="summary-title">{html.escape(p["title"])}</span></summary>
<div class="qa-body">{p["question"]}</div>
</details>
<details class="qa a" id="{pid}-a">
<summary><span class="kind">Walkthrough</span><span class="summary-title">{html.escape(p["title"])}</span></summary>
<div class="qa-body">{p["answer"]}</div>
</details>'''
            )
        body.append("</section>")
        sections_html.append("\n".join(body))

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Homework 1 — Theory walkthrough · DGM 25855</title>
<link rel="stylesheet" href="../assets/student-theory.css">
<script>
window.MathJax = {{
  tex: {{
    inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
    displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
    processEscapes: true
  }},
  options: {{ skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }}
}};
</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head>
<body class="theory-hw">
<div class="wrap">
  <nav class="site" aria-label="Site">
    <a href="../">Course</a>
    <a href="../homeworks/">Homeworks</a>
    <a href="./">Homework 1</a>
    <a href="theory-solutions.html" aria-current="page">Theory walkthrough</a>
    <a href="study.html">Study sheet</a>
  </nav>
  <p class="crumb">Homework 1 · student walkthrough · course 25732-1</p>
  <h1>Homework 1 — Theory walkthrough</h1>
  <p class="lede">
    Slow Master's-student solutions for Problems 1–6: motivation, a tiny warm-up,
    full derivation with italic “why” notes, corner cases, then a put-together answer.
    Collapsible per subpart. PDF: <a href="theory/hw1-theory-qa.pdf">hw1-theory-qa.pdf</a>.
  </p>
  <div class="meta-bar">
    <span>DGM 25855 · Fall 2026</span>
    <span>Canonical package: <code>hw1/theory/</code></span>
    <span>Terse archive: <a href="theory/solutions-archive.md">solutions-archive.md</a></span>
    <span>Lecture check: <a href="validated.md">validated.md</a></span>
  </div>
  <nav aria-label="Contents">
    <h2>Contents</h2>
    <ol>
      {''.join(toc)}
    </ol>
  </nav>
  {''.join(sections_html)}
  <section id="notes">
    <h2>PDF phrasing notes</h2>
    <ul>
      <li><strong>1.4 “apply it to (b)”</strong>: apply closed-form Gaussian KL to the pair $(g,q)$.</li>
      <li><strong>3.3 “compare with (b)”</strong>: restoring both forest edges reproduces the count $70$ of part (a).</li>
      <li><strong>5.3 “change (b)”</strong>: the variance floor removes the unboundedness of 5.3(a).</li>
      <li>Lecture JS bound $0\\le\\mathrm{{JS}}\\le 1$ is sharp in bits; in nats the sharp upper bound is $\\ln 2$.</li>
    </ul>
  </section>
</div>
</body>
</html>
"""
    OUT.write_text(page, encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

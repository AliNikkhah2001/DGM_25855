#!/usr/bin/env python3
"""Emit MD + TeX + HTML for the HW2 theory solutions from walkthrough_content.json.

Run:  python3 _gen_walkthrough.py   (then latexmk -pdf hw2-theory-qa.tex)
The PDF figures in figures/ are conversions of the SVG figures used by the HTML page.
Math in the HTML is typeset at build time (inline SVG, no JavaScript needed): run `npm install` once in this
folder (mathjax-full, see package.json); without node the page falls back to runtime MathJax.

Optional notation / watch / in_words / visual hints live in hints_data.py and are merged
onto each part by key ``n`` (e.g. ``"1.1"``) before rendering.
"""
from __future__ import annotations

import json
from pathlib import Path

from hints_data import HINTS
from walkgen_common import PREAMBLE, render_html, render_markdown, render_tex

THEORY = Path(__file__).resolve().parent
ROOT = THEORY.parent
CONTENT = THEORY / "walkthrough_content.json"

INTRO = (
    "Solutions for Problems 1–5 (all subparts). Each part states what is asked; "
    "gives a notation hint and an italic watch-the-notation box; paraphrases the idea in words; "
    "sometimes adds a picture or real-world analogy; works a small example; derives the result "
    "step by step with the reason for each step; checks a corner case; and ends with the conclusion."
)

CFG = {
    "md_title": "DGM 25855 — Homework 2 theoretical solutions",
    "intro_md": INTRO + " Handout: `DGM-HW2.pdf` (due Aban 27).",
    "intro_tex": INTRO.replace("–", "--"),
    "tex_title": r"Homework 2 -- Theoretical solutions\\[0.35em]\large Deep Generative Models (25732-1 / 25855)",
    "tex_author": "Problems 1--5",
    "tex_date": "Fall 2026 -- due Aban 27",
    "tex_extra": [],
    "html_title": "Homework 2 — Theoretical solutions · DGM 25855",
    "css": "../assets/student-theory.css",
    "mathjax_local": "../assets/vendor/mathjax/es5/tex-chtml.js",
    "nav": [("../index.html", "Course", False), ("../homeworks/index.html", "Homeworks", False),
            ("./index.html", "Homework 2", False), ("./theory-solutions.html", "Theory solutions", True),
            ("./theory-solutions-handwrite.html", "Handwriting sheet", False)],
    "crumb": "Homework 2 · theoretical solutions · due Aban 27",
    "h1": "Homework 2 — Theoretical solutions",
    "lede_html": (INTRO + " "
                  'PDF: <a href="theory/hw2-theory-qa.pdf">hw2-theory-qa.pdf</a> · '
                  'LaTeX: <a href="theory/hw2-theory-qa.tex">hw2-theory-qa.tex</a> · '
                  'Markdown: <a href="theory/solutions-walkthrough.md">solutions-walkthrough.md</a> · '
                  'Handwriting: <a href="theory-solutions-handwrite.html">HTML</a> · '
                  '<a href="theory/hw2-theory-handwrite.pdf">PDF</a>.'),
    "meta_html": ["DGM 25732-1 / 25855 · Fall 2026",
                  'Handout: <a href="theory/DGM-HW2.pdf">DGM-HW2.pdf</a>',
                  "VAEs · hierarchical latents · flows · Glow"],
}


def _with_hints(part: dict) -> dict:
    out = dict(part)
    hint = HINTS.get(part["n"])
    if hint:
        for key in ("notation", "watch", "in_words", "visual"):
            if hint.get(key):
                out.setdefault(key, hint[key])
    return out


def main() -> None:
    problems = json.loads(CONTENT.read_text(encoding="utf-8"))
    for prob in problems:
        prob["parts"] = [_with_hints(p) for p in prob["parts"]]
    (THEORY / "solutions-walkthrough.md").write_text(render_markdown(CFG, problems), encoding="utf-8")
    (THEORY / "student-walkthrough-preamble.tex").write_text(PREAMBLE, encoding="utf-8")
    (THEORY / "hw2-theory-qa.tex").write_text(render_tex(CFG, problems), encoding="utf-8")
    (ROOT / "theory-solutions.html").write_text(render_html(CFG, problems), encoding="utf-8")
    print("parts:", sum(len(p["parts"]) for p in problems))
    print("hints:", sum(1 for p in problems for part in p["parts"] if part.get("notation")))


if __name__ == "__main__":
    main()

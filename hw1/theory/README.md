# Homework 1 theory package (canonical)

Student-walkthrough solutions for DGM Homework 1 (Problems 1–6).

| File | Role |
|---|---|
| `hw1-theory-qa.tex` | Main LaTeX document (inputs `p*-walkthrough.tex`) |
| `hw1-theory-qa.pdf` | Compiled walkthrough PDF (`tectonic`) |
| `p1-walkthrough.tex` … `p6-walkthrough.tex` | Per-problem walkthrough fragments |
| `solutions-archive.md` | Terse pre-walkthrough answers (archive) |
| `build_html.py` | Builds `../theory-solutions.html` from the fragments |

Compile:

```bash
cd hw1/theory
/home/ali/.local/bin/tectonic hw1-theory-qa.tex
python3 build_html.py
```

Style: `_shared/latex/student-walkthrough-preamble.tex` and `assets/student-theory.css`.

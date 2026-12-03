# Homework 1 — theory walkthrough (canonical index)

The expanded Master's-student walkthrough lives in this package:

| Deliverable | Path |
|---|---|
| Collapsible HTML | [`../theory-solutions.html`](../theory-solutions.html) |
| PDF | [`hw1-theory-qa.pdf`](hw1-theory-qa.pdf) |
| LaTeX main | [`hw1-theory-qa.tex`](hw1-theory-qa.tex) |
| Per-problem sources | `p1-walkthrough.tex` … `p6-walkthrough.tex` |
| Terse archive | [`solutions-archive.md`](solutions-archive.md) (also [`../solutions.md`](../solutions.md)) |

## Coverage

Problems **1–6**, all subparts (63 Q/A pairs): Gaussians; Monte Carlo / KL / JS; Markov & Figure 1; FVSBN / NADE / MADE; RealNADE; generative vs discriminative classifiers.

**Labeling note:** Problems 3–5 are ordinary theory parts in the homework PDF (not “extra”). An older archive line that called P4–P5 “extra” was wrong relative to the statement; the walkthrough/HTML/PDF treat all six problems uniformly.

## PDF self-references (resolved)

- **1.4** “apply it to (b)” → closed-form Gaussian KL on $(g,q)$.
- **3.3** “compare with (b)” → restoring both forest edges recovers count $70$ from (a).
- **5.3** “change (b)” → variance floor removes unboundedness of 5.3(a).

Lecture JS bound $0\le\mathrm{JS}\le 1$ is sharp in **bits**; in nats the sharp upper bound is $\ln 2$.

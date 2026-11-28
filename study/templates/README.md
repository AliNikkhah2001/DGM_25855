# Homework theory Q&A template

Reusable pattern for boxed homework questions, numbered solution steps, and clickable **why** links into teaching sections.

## Files

| File | Role |
|---|---|
| `hw-theory-qa-template.tex` | Copy-paste LaTeX skeleton (`hwqbox` / `hwsolbox` / `solsteps` / `\why`) |
| `../tex/chapters/*.tex` | Real chapters; Homework 2 answers use this pattern in ch. 8–10 |
| `../tools/build_guide.py` | Converts TeX → HTML sections; maps `\why{label}{...}` → `#anchor` |

## Workflow for a later homework

1. Teach identities in a chapter (definitions, results, intuition) **before** the homework boxes.
2. Put `\label{sec:short-name}` on each result a solution step will cite.
3. Add that key to `ANCHORS` in `build_guide.py`.
4. Write each theory part as:
   - `\begin{hwqbox}[Homework N, problem X.Y]...\end{hwqbox}`
   - `\begin{hwsolbox}[...] \begin{solsteps} \step ... \why{sec:..}{name} \end{solsteps} \end{hwsolbox}`
5. Rebuild PDF (`pdflatex` twice from `study/`) and HTML (`python3 study/tools/build_guide.py` from the course root).
6. Open `study/guide/?guide=hw1-hw2` over HTTP and click the teal **why:** chips.

## HTML classes produced

- `.box.hwq` — amber question box  
- `.box.hwsol` — plum answer box  
- `ol.sol-steps` — numbered derivation steps  
- `a.why` — link to the teaching target  

Do not hand-edit `guides/*/sections/*.html` for content; regenerate from TeX.

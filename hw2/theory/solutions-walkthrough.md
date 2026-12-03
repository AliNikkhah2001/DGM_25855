# Homework 2 — theory walkthrough (canonical index)

Deep-teaching exports for HW2 theory (Problems 1–5). Prove spots expanded per TA feedback (toy −1.06, strict Jensen + Bayes, full 1-D KL, reparameterization estimator, tower-property ELBO, exact pushforward density, Jacobian blocks, dequantization KL both directions, Glow kernel argument).

| Deliverable | Path |
|---|---|
| Collapsible HTML (**Detailed walkthrough**) | [`../theory-solutions.html`](../theory-solutions.html) |
| PDF (**Detailed walkthrough**) | [`hw2-theory-qa.pdf`](hw2-theory-qa.pdf) |
| LaTeX Q&A | [`hw2-theory-qa.tex`](hw2-theory-qa.tex) |
| Prose mirror | [`solutions.md`](solutions.md) |
| Handout | [`DGM-HW2.pdf`](DGM-HW2.pdf) |

## Recent expansion (P3, P5)

- **3.1 / 3.2:** 1D/2D numeric Jacobian warm-ups; why flow priors; support mismatch corners; diagonal-Gaussian counterexample with explicit \(J_f=\begin{pmatrix}1&0\\2u_1&1\end{pmatrix}\).
- **5.1 / 5.2:** block-diagonal Jacobian; \(2\times 2\) \(W\) numeric example; full LU log-det derivation; \(C=2\) scale check.

Critique notes: [`critique.md`](critique.md).
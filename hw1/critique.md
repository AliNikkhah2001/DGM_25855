# Homework 1 theory — audit / critique

**Sources.** `solutions.md` (authoritative answers), `validated.md` (lecture recheck), study-guide `hwqbox`/`hwsolbox` pairs, figures under `hw1/figures/`.

**Verdict.** `solutions.md` agrees with `validated.md` on every final answer. No solution formula was withdrawn or patched for this packaging pass. The Q/A PDF (`theory/hw1-theory-qa.pdf`) reuses those answers; it does not reinvent them.

## Lecture agreement (from `validated.md`)

Explicit lecture claims that match the solutions:

| Claim | Source | Solution locus |
|---|---|---|
| \(\mathbb E[(X-1)^2]=4\) for \(X\sim\mathcal N(1,4)\) | L02 Monte Carlo | 2.1(a) |
| KL asymmetric, nonnegative, zero iff equal, not a distance | L02 KL | 2.3–2.4 |
| \(\mathrm{JS}=\tfrac12\mathrm{KL}(p\|m)+\tfrac12\mathrm{KL}(q\|m)\) | L02 | 2.3 |
| Binary simplex \(2^D-1\) | L03 | 4.3 |
| FVSBN \(D(D+1)/2\); NADE \(D_h(2D-1)+D\) | L03 | 4.1 |
| Real NADE variance \(e^{s_d}\) | L03 | 5 |
| MADE: ≤ degree in hidden, strict at output; parallel density / sequential samples | L03 / Germain et al. | 4.1(b), 4.4 |

## Numerical / figure checks

Present under `hw1/figures/` and recomputed in the validated pass:

- Ordering counts 70 / 210 / 105 / 140 / 70 (`figure1_bayesnet.png`)
- Mixture modes at \(a=1\) threshold (`mixture_modes.png`, `kurtosis.png`)
- IS second moment at \(s=\sqrt3\) to \(10^{-12}\) (`importance_variance.png`)
- Chernoff \(N=950\) (`monte_carlo.png`); perplexity closed form (`perplexity_bias.png`)
- Bernoulli KL asymmetry + triangle counterexample (`kl_asymmetry.png`, `kl_js_bernoulli.png`)
- MADE masks 12+12 ones (`made_masks.png`); param crossover \(D_h=195\) at \(D=784\) (`param_counts.png`)
- Parity ReLU-NADE checked for \(D=2,\ldots,8\)

## Residual ambiguity (not errors)

1. **PDF self-references** in 1.4 (“apply it to (b)”), 3.3 (“compare with (b)”), 5.3 (“change (b)”): answered by the only non-circular mathematical reading; checked against the neighbouring part.
2. **JS bound \(0\le\mathrm{JS}\le 1\)**: tight for \(\log_2\); sharp nats bound is \(\ln 2\). Problem 2.3(a) asks for both.
3. **4.1(a) product counts**: count affine-map multiplies only (not \(\sigma/\log/\phi\)); lectures do not define an op-count.
4. **NADE symmetry \(D_h!\,2^{D_h}\)**: generic fiber under sign+permutation; dead units are fixed points of a sign flip.

No residual disagreement between `solutions.md` and `validated.md`. Coding (CHW1) is out of scope here.

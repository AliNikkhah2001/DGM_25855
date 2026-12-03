# Homework 2 — Theory critique and numerical sanity

This file does not replace `solutions.md`. It audits that write-up against the official PDF text in `_shared/DGM-HW2.txt`, against standard VAE / flow literature, and against explicit toy calculations. Logs are natural.

---

## Verdict

No final answer in `solutions.md` had to be withdrawn. Every identity asked in Problems 1–5 is the standard one (conditional ELBO, hierarchical ELBO with nested KLs, change-of-variables prior, affine-coupling log-det, Flow++ dequantization bound, Glow LU log-det). Ambiguous PDF wording is called out below; each reading used in the solutions is the only mathematically consistent one.

---

## Theoretical consistency with lectures / literature

| Claim in solutions | Standard source | Status |
|---|---|---|
| Conditional ELBO via Jensen and via KL gap | Kingma & Welling (VAE); Sohn et al., CVAE | Matches |
| ELBO = reconstruction − KL to prior | Same | Matches |
| Posterior collapse when decoder ignores \(z\) | Bowman et al.; Alemi et al. | Matches; see pitfall below |
| Diagonal Gaussian KL closed form | Homework 1, 1.4(b); Book of Statistical Proofs | Matches numerical check |
| Hierarchical ELBO with \(\mathbb E_{q(z_2)}[\mathrm{KL}(q(z_1\mid z_2)\|p(z_1\mid z_2))]\) | Sønderby et al. (Ladder VAE); standard nested ELBO | Matches |
| \(L_H\le L_M\) with equality at \(q(z_2\mid z_1)=p(z_2\mid z_1)\) | Same decomposition | Matches |
| Variational representation of \(\log p(z_1)\) | Importance-weighted / wake-sleep style identity | Matches |
| Flow prior log-density and KL expansion | Rezende & Mohamed; Dinh et al. | Matches; Jacobian sign checked |
| Affine coupling inverse and \(\log\lvert\det J\rvert=\sum s_j\) | RealNVP | Matches |
| \(P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du\) | Theis et al.; Flow++ | Matches |
| Dequantization ELBO and KL gap to \(r_\theta\) | Flow++ (Ho et al., ICML 2019) | Matches |
| Glow \(W=PL(U+\mathrm{diag}(s))\), \(\log\lvert\det W\rvert=\sum\log\lvert s_i\rvert\) | Kingma & Dhariwal, Glow | Matches numerical check |

---

## Ambiguous or easy-to-misread PDF wording

1. **Problem 1.2, “the ELBO gap becomes \(\log\mathbb E[p]-\mathbb E[\log p]\).”**  
   The PDF writes this after assuming \(q_\phi=p_\theta(z\mid u)\). That assumption is required: without it the gap is the posterior KL, not the Jensen gap of the decoder alone. The solutions keep the assumption explicit.

2. **Problem 1.2, posterior collapse.**  
   Matching \(q\) to the prior alone does **not** force the gap to vanish. Collapse needs the decoder to ignore \(z\) (so the true posterior equals the prior) *and* a matching \(q\). Students often equate “KL regularization = 0” with collapse. The solutions separate the two.

3. **Problem 3.1, Jacobian sign.**  
   The PDF writes \(+\log\lvert\det J_{f_\psi}(f_\psi^{-1}(z))\rvert\) inside the KL. That is correct for \(\mathrm{KL}(q\|p_\psi)=\mathbb E_q[\log q-\log p_\psi]\) once \(\log p_\psi=\log p_0(f^{-1})-\log\lvert\det J_f(f^{-1})\rvert\). Writing the density with the wrong sign is a common exam error.

4. **Problem 3.2, “equivalence of ELBO optimization can break down.”**  
   The generative models remain equivalent. What breaks is *optimization over a restricted variational family* (diagonal Gaussians). The solutions state both facts.

5. **Problem 4.2, \(p_\theta(x)\) vs \(P_\theta(x)\).**  
   The PDF asks for the distinction. Evaluating the continuous density at the integer is not the discrete likelihood; the mass is the integral over the bin. Dequantization volume (unit cube) matters: omitting the integral and treating \(p_\theta(x)\) as a pmf is invalid.

6. **Problem 4.4, uniform entropy.**  
   With density \(q_U=1\) on \([0,1)^D\), differential entropy is \(0\). Some notes write \(H=\log 1=0\) explicitly; others absorb it. The reduced objective \(L_U=\int\log p_\theta(x+u)\,du\) is unambiguous.

7. **Problem 5.2, absolute values.**  
   Entries of \(s\) may be negative. The log-det uses \(\log\lvert s_i\rvert\), not \(\log s_i\). Glow typically parameterizes \(s\) to stay away from zero; the PDF already requires nonzero entries.

---

## Numerical toy checks

### A. Diagonal Gaussian KL (Problem 1.3)

Parameters:
\[
\mu_q=(0.5,-1),\quad
\sigma_q=(1.2,0.8),\quad
\mu_p=(0,0.2),\quad
\sigma_p=(1,1.5).
\]

Closed form:
\[
\mathrm{KL}(q\|p)=\tfrac12\sum_i\Big(\log\frac{\sigma_{p,i}^2}{\sigma_{q,i}^2}+\frac{\sigma_{q,i}^2+(\mu_{q,i}-\mu_{p,i})^2}{\sigma_{p,i}^2}-1\Big)
\approx 0.753509.
\]

Monte Carlo (\(N=2\cdot 10^5\) samples from \(q\)): \(\approx 0.75463\) (absolute error \(\approx 1.1\cdot 10^{-3}\)).

Standard-prior specialization with the same \(q\) and \(p=\mathcal N(0,I)\):
\[
\tfrac12\sum_i(\mu_{q,i}^2+\sigma_{q,i}^2-1-\log\sigma_{q,i}^2)\approx 0.705822.
\]

### B. Coupling Jacobian log-det sign (Problem 4.1)

For \(s=(0.3,-0.5,0.1)\), forward \(\log\lvert\det J_f\rvert=\sum s_j=-0.1\). The continuous log-density correction is \(-\sum s_j=+0.1\). Flipping the sign would train the wrong volume term.

### C. Glow LU log-det (Problem 5.2)

Constructed \(W=PL(U+\mathrm{diag}(s))\) with \(s=(1.5,-0.5,2.0,0.8)\). Numpy `slogdet(W)` equalled \(\sum\log\lvert s_i\rvert\approx 0.1823215567939546\) up to \(10^{-16}\). With \(H=4\), \(W_{\mathrm{spatial}}=5\), full \(\log\lvert\det J\rvert=HW\sum\log\lvert s_i\rvert\approx 3.64643\).

### D. Matched-prior Jensen gap (Problem 1.2)

Take \(z\sim\mathcal N(0,1)\), \(p(x\mid z)=\mathcal N(x;z,1)\), observe \(x=0\). Then
\[
\log\mathbb E_z[p(0\mid z)]=-\tfrac12\log(4\pi),\qquad
\mathbb E_z[\log p(0\mid z)]=-\tfrac12\log(2\pi)-\tfrac12,
\]
gap \(\approx 0.15343>0\). Decoder not constant in \(z\) \(\Rightarrow\) strict inequality, as claimed.

### E. Flow pushforward not diagonal Gaussian (Problem 3.2)

For \(f(u_1,u_2)=(u_1,u_2+u_1^2)\) and \(q(z)=\mathcal N(0,I_2)\),
\[
\log r(u)\propto -\tfrac12\big(u_1^2+(u_2+u_1^2)^2\big)=-\tfrac12(u_1^2+u_2^2+2u_2 u_1^2+u_1^4).
\]
Quartic and cross terms: not Gaussian. Hence not diagonal Gaussian. Confirms the restricted-family obstruction.

---

## Common student mistakes (checklist)

| Mistake | Why it is wrong | Where |
|---|---|---|
| “KL regularization = 0 means posterior collapse” | Collapse needs true posterior = prior (decoder ignores \(z\)); zero KL only matches \(q\) to the prior | 1.2 |
| Using \(\mathrm{KL}(p\|q)\) instead of \(\mathrm{KL}(q\|p)\) in the ELBO gap | The identity is \(\log p(x)=L+\mathrm{KL}(q\|p(\cdot\mid x))\); reversing arguments breaks nonnegativity orientation used for the bound | 1.1, 2.1 |
| Forgetting the average over \(q(z_2\mid x)\) on the inner KL | Nested KL is a random conditional KL; the outer expectation is required | 2.1 |
| Claiming \(L_H=L_M\) always | Equality only when \(q(z_2\mid z_1,x)=p(z_2\mid z_1)\) | 2.2 |
| Wrong Jacobian sign in flow prior / coupling | Density uses \(-\log\lvert\det J_{\mathrm{forward}}\rvert\) | 3.1, 4.1 |
| Treating diagonal-\(q\) ELBOs in \(z\) and \(u\) as the same optimization | Generative models equivalent; variational restrictions are not | 3.2 |
| Setting discrete likelihood \(P_\theta(x)=p_\theta(x)\) | Mass is the integral over the unit cube (dequantization volume) | 4.2 |
| Claiming uniform dequantization is always tight | Tight iff density flat on the bin | 4.4 |
| Writing \(\log\det W=\sum\log s_i\) without absolutes | \(s_i\) may be negative; need \(\log\lvert s_i\rvert\) | 5.2 |
| Computing \(\log\lvert\det J\rvert=\log\lvert\det W\rvert\) once, not \(HW\) times | Same \(W\) at every spatial site multiplies the determinant | 5.1 |

---

## PDF coverage audit

Every numbered ask in `DGM-HW2.txt` is answered in `solutions.md`:

- 1.1 two proofs, equality case
- 1.2 decomposition, matched prior gap, decoder-ignore collapse
- 1.3 general diagonal + standard prior KL
- 1.4 reparameterization map, justification, noise objective, chain-rule gradient
- 2.1 hierarchical identity, decomposed \(L_H\), averaged inner KL
- 2.2 \(L_H=L_M-\mathbb E[\mathrm{KL}]\), inequality, maximizer, variational \(\log p(z_1)\)
- 3.1 flow ELBO + KL expansion
- 3.2 equivalent model, pushforward \(r\), KL equality, diagonal-Gaussian counterexample
- 4.1 inverse, log-density, tractable det
- 4.2 discrete mass, pmf axioms, density vs mass
- 4.3 variational bound, entropy form, roles
- 4.4 KL gap identity, uniform objective, tightness, flow dequantization objective
- 5.1 invertibility, \(\log\lvert\det J\rvert=HW\log\lvert\det W\rvert\)
- 5.2 LU log-det and full Jacobian log-det

---

## References used for the audit

- Kingma & Welling, Auto-Encoding Variational Bayes (ICLR 2014).
- Sohn, Lee, Yan, Learning Structured Output Representation using Deep Conditional Generative Models (NeurIPS 2015).
- Sønderby et al., Ladder Variational Autoencoders (NeurIPS 2016).
- Rezende & Mohamed, Variational Inference with Normalizing Flows (ICML 2015).
- Dinh, Sohl-Dickstein, Bengio, Density estimation using Real NVP (ICLR 2017).
- Ho, Chen, Abbeel, Flow++ (ICML 2019).
- Kingma & Dhariwal, Glow (NeurIPS 2018).
- Course Homework 1 solutions (Gaussian KL formula).

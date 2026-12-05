# Deep Generative Models — Homework 2

Theory walkthrough for Problems 1–5 (all subparts). Written the way I actually work these: warm up on a toy case, grind the algebra with a “why” under each step, then sanity-check the corner cases. Math matches the short solutions; the voice is expanded on purpose. \(\log\) is natural. \(\mathrm{KL}(q\|p)=\mathbb E_q[\log(q/p)]\ge 0\), zero iff \(q=p\) a.e. Differential entropy \(H(q)=-\mathbb E_q[\log q]\).

Figures: CVAE plate, hierarchical VAE, affine coupling, Glow \(1\times 1\). See also `hw2-theory-qa.tex` / `.pdf` and `../theory-solutions.html`.

---

## Problem 1. Conditional Variational Autoencoders

Model: \(p_\theta(x,z\mid u)=p_\theta(x\mid z,u)\,p_\theta(z\mid u)\). Goal: maximize \(\log p_\theta(x\mid u)\). Approximate posterior \(q_\phi(z\mid x,u)\).

### 1.1. Deriving the Conditional ELBO

*What is this asking?*  
Okay so… we want a usable lower bound on \(\log p_\theta(x\mid u)\), because the marginal integral over \(z\) is nasty. The homework wants **two** proofs of the same bound: one via Jensen on an importance-weighted expectation, and one by expanding the KL between \(q_\phi\) and the true posterior. Then we have to say when equality holds.

**Warm-up / simple case.**  
Forget images for a second. Let \(z\in\{0,1\}\) be discrete with two values, fix \(u\), and invent numbers  
\(p(x,z{=}0\mid u)=0.3\), \(p(x,z{=}1\mid u)=0.1\) so \(p(x\mid u)=0.4\), and take \(q(z{=}0)=0.5\), \(q(z{=}1)=0.5\). Then  
\[
\mathbb E_q\Big[\frac{p(x,z\mid u)}{q(z)}\Big]
=0.5\cdot\frac{0.3}{0.5}+0.5\cdot\frac{0.1}{0.5}=0.4=p(x\mid u),
\]  
and  
\[
\mathbb E_q\Big[\log\frac{p(x,z\mid u)}{q}\Big]
=0.5\log(0.6)+0.5\log(0.2)\approx -1.06 < \log 0.4\approx -0.916.
\]  
So Jensen already shows up as a gap even in a two-point toy.

**Proof A (Jensen), step by step.**

1. Write the marginal as an integral, then multiply and divide by \(q_\phi\):
\[
p_\theta(x\mid u)
=\int p_\theta(x,z\mid u)\,dz
=\int q_\phi(z\mid x,u)\,\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\,dz
=\mathbb E_{q_\phi}\Big[\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\Big].
\]
*Why: this is just the definition of expectation under \(q_\phi\). We assume the ratio is defined \(q_\phi\)-a.e. (absolute continuity on the support we care about).*

2. Take \(\log\) of both sides:
\[
\log p_\theta(x\mid u)
=\log\mathbb E_{q_\phi}\Big[\frac{p_\theta(x,z\mid u)}{q_\phi}\Big].
\]
*Why: \(\log\) is applied to a single number \(p(x\mid u)\), not inside the integral yet.*

3. Use concavity of \(\log\): for any random variable \(Y>0\), \(\log\mathbb E[Y]\ge\mathbb E[\log Y]\). Set \(Y=p(x,z\mid u)/q_\phi\):
\[
\log p_\theta(x\mid u)
\ge\mathbb E_{q_\phi}\Big[\log\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\Big]
=:L(\theta,\phi;x,u).
\]
*Why: this is Jensen under the measure \(q_\phi\), not under the true posterior. I got stuck here until I realized “which distribution do I average under?” — it has to be the one I can sample from.*

**Proof B (KL identity), step by step.**

1. Start from the definition
\[
\mathrm{KL}\big(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid x,u)\big)
=\mathbb E_{q_\phi}\Big[\log\frac{q_\phi(z\mid x,u)}{p_\theta(z\mid x,u)}\Big].
\]

2. Use Bayes: \(p_\theta(z\mid x,u)=p_\theta(x,z\mid u)/p_\theta(x\mid u)\), so
\[
\log p_\theta(z\mid x,u)=\log p_\theta(x,z\mid u)-\log p_\theta(x\mid u).
\]
*Why: \(\log p(x\mid u)\) does not depend on \(z\), so it factors out of the expectation as a constant.*

3. Plug in:
\begin{align*}
\mathrm{KL}(q_\phi\|p_\theta(\cdot\mid x,u))
&=\mathbb E_{q_\phi}[\log q_\phi]
-\mathbb E_{q_\phi}[\log p_\theta(x,z\mid u)]
+\log p_\theta(x\mid u)\\
&=\log p_\theta(x\mid u)
-\mathbb E_{q_\phi}\Big[\log\frac{p_\theta(x,z\mid u)}{q_\phi}\Big]\\
&=\log p_\theta(x\mid u)-L(\theta,\phi;x,u).
\end{align*}
*Why: rearrange \(\mathbb E[\log q]-\mathbb E[\log p_{\mathrm{joint}}]=-\mathbb E[\log(p_{\mathrm{joint}}/q)]\).*

4. Therefore
\[
\log p_\theta(x\mid u)=L(\theta,\phi;x,u)+\mathrm{KL}\big(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid x,u)\big).
\]
Since \(\mathrm{KL}\ge 0\), we get \(L\le\log p_\theta(x\mid u)\). Equality holds iff \(\mathrm{KL}=0\) iff \(q_\phi(z\mid x,u)=p_\theta(z\mid x,u)\) almost everywhere.

**Corner case / sanity check.**  
If \(q_\phi\) is already the true posterior, both proofs say \(L=\log p(x\mid u)\) with zero gap. If \(q_\phi\) puts mass where \(p(x,z\mid u)=0\), the ratio blows up / the KL can be infinite — those pathological supports are excluded by the “expressions finite” vibe of the course notes.

**Putting it together.**  
\[
\log p_\theta(x\mid u)=L+\mathrm{KL}(q_\phi\|p_\theta(\cdot\mid x,u))\ge L,
\]  
with \(L=\mathbb E_{q_\phi}[\log(p_\theta(x,z\mid u)/q_\phi)]\), equality iff \(q_\phi=p_\theta(\cdot\mid x,u)\) a.e.

**Further.** Kingma & Welling, *An Introduction to VAEs* (ELBO via KL identity, not only Jensen); CMU 07380 Recitation 9 solutions; ETH Machine Perception Ex5.

---

### 1.2. Decomposing the ELBO

*What is this asking?*  
Split \(L\) into a reconstruction expectation and a KL to the **conditional prior** \(p_\theta(z\mid u)\). Then study two pathologies: (i) \(q\) matches the prior, and (ii) the decoder ignores \(z\) (posterior collapse).

**Warm-up.**  
In a plain VAE without \(u\), everyone knows \(L=\mathbb E_q[\log p(x\mid z)]-\mathrm{KL}(q(z\mid x)\|p(z))\). Here the same algebra happens, but every distribution is conditioned on \(u\).

**Decomposition, step by step.**

1. Factor the joint: \(p_\theta(x,z\mid u)=p_\theta(x\mid z,u)\,p_\theta(z\mid u)\).

2. Expand the ELBO:
\begin{align*}
L
&=\mathbb E_{q_\phi}\big[\log p_\theta(x\mid z,u)+\log p_\theta(z\mid u)-\log q_\phi(z\mid x,u)\big]\\
&=\mathbb E_{q_\phi}[\log p_\theta(x\mid z,u)]
-\mathbb E_{q_\phi}\Big[\log\frac{q_\phi(z\mid x,u)}{p_\theta(z\mid u)}\Big]\\
&=\underbrace{\mathbb E_{q_\phi}[\log p_\theta(x\mid z,u)]}_{\text{reconstruction}}
-\underbrace{\mathrm{KL}(q_\phi(z\mid x,u)\|p_\theta(z\mid u))}_{\text{regularization}}.
\end{align*}
*Why: the second expectation is exactly the definition of \(\mathrm{KL}(q\|p_{\mathrm{prior}})\).*

Roles in plain words: reconstruction pushes the decoder to explain \(x\) given samples of \(z\) (and \(u\)); regularization pulls the encoder toward the conditional prior so the latent space stays coherent for generation.

**Matched posterior and prior.**  
Assume \(q_\phi(z\mid x,u)=p_\theta(z\mid u)\). Then the KL is zero, so \(L=\mathbb E_{p_\theta(z\mid u)}[\log p_\theta(x\mid z,u)]\). The marginal is \(p_\theta(x\mid u)=\mathbb E_{p_\theta(z\mid u)}[p_\theta(x\mid z,u)]\), hence the gap from 1.1 is
\[
\log p_\theta(x\mid u)-L
=\log\mathbb E_{p(z\mid u)}[p(x\mid z,u)]
-\mathbb E_{p(z\mid u)}[\log p(x\mid z,u)].
\]
*Why: this is exactly Jensen’s gap for \(\log\) applied to the random variable \(p(x\mid z,u)\) under the prior. Strict concavity of \(\log\) \(\Rightarrow\) equality iff the decoder is a.s. constant in \(z\); otherwise the gap is strictly positive.*

**Toy numeric check (from critique).**  
Take \(z\sim\mathcal N(0,1)\), \(p(x\mid z)=\mathcal N(x;z,1)\), observe \(x=0\). Then \(\log\mathbb E_z[p(0\mid z)]=-\tfrac12\log(4\pi)\) and \(\mathbb E_z[\log p(0\mid z)]=-\tfrac12\log(2\pi)-\tfrac12\), gap \(\approx 0.153>0\).

**Decoder ignores \(z\).**  
Assume \(p_\theta(x\mid z,u)=p_\theta(x\mid u)\). Bayes gives
\[
p_\theta(z\mid x,u)
=\frac{p_\theta(x\mid z,u)\,p_\theta(z\mid u)}{p_\theta(x\mid u)}
=p_\theta(z\mid u).
\]
*Why: the likelihood cancels with the marginal because it does not depend on \(z\).*  
If also \(q_\phi=p_\theta(z\mid u)\), then regularization KL \(=0\) and the ELBO gap \(=0\) (reconstruction becomes exactly \(\log p(x\mid u)\)). That is **posterior collapse**: the latent carries no extra information about \(x\) given \(u\).

**Corner case.**  
Zero regularization KL alone is **not** collapse — it only means \(q\) matches the prior. Collapse needs the *true* posterior to equal the prior too (decoder independence of \(z\)).

**Putting it together.**  
\[
L=\mathbb E_q[\log p(x\mid z,u)]-\mathrm{KL}(q(z\mid x,u)\|p(z\mid u)).
\]  
Matched \(q=p(z\mid u)\) \(\Rightarrow\) gap \(=\log\mathbb E[p]-\mathbb E[\log p]\). Decoder ignores \(z\) and \(q\) matches prior \(\Rightarrow\) both KL and gap vanish (collapse).

**Further.** Same Kingma & Welling intro — reconstruction vs KL-to-prior decomposition; posterior-collapse discussion in the VAE literature.

---

### 1.3. Closed-Form KL Divergence

*What is this asking?*  
Derive \(\mathrm{KL}(q\|p)\) when both are diagonal Gaussians in \(\mathbb R^d\), then specialize to \(p=\mathcal N(0,I)\).

**Warm-up (1D).**  
For \(q=\mathcal N(\mu_q,\sigma_q^2)\), \(p=\mathcal N(\mu_p,\sigma_p^2)\),
\[
\mathrm{KL}(q\|p)=\log\frac{\sigma_p}{\sigma_q}+\frac{\sigma_q^2+(\mu_q-\mu_p)^2}{2\sigma_p^2}-\frac12.
\]  
(I re-derived this from \(\mathbb E_q[\log q-\log p]\) using \(\mathbb E_q[(z-\mu_p)^2]=\sigma_q^2+(\mu_q-\mu_p)^2\).)

**Step by step (diagonal \(d\)-D).**  
Because the covariances are diagonal, the joint densities factor across coordinates, and so does the KL:
\[
\mathrm{KL}(q\|p)=\sum_{i=1}^d\mathrm{KL}\big(\mathcal N(\mu_{q,i},\sigma_{q,i}^2)\,\|\,\mathcal N(\mu_{p,i},\sigma_{p,i}^2)\big).
\]
*Why: for product measures, \(\log(q/p)=\sum_i\log(q_i/p_i)\), and expectation separates.*  
Summing the 1D formula and clearing factors of \(1/2\) gives
\[
\mathrm{KL}(q\|p)
=\frac12\sum_{i=1}^d\Big(
\log\frac{\sigma_{p,i}^2}{\sigma_{q,i}^2}
+\frac{\sigma_{q,i}^2+(\mu_{q,i}-\mu_{p,i})^2}{\sigma_{p,i}^2}
-1\Big).
\]

For \(p=\mathcal N(0,I)\): \(\mu_{p,i}=0\), \(\sigma_{p,i}=1\), so
\[
\mathrm{KL}(q\|\mathcal N(0,I))
=\frac12\sum_{i=1}^d\big(\mu_{q,i}^2+\sigma_{q,i}^2-1-\log\sigma_{q,i}^2\big).
\]

**Corner / numeric check.**  
With \(\mu_q=(0.5,-1)\), \(\sigma_q=(1.2,0.8)\), \(\mu_p=(0,0.2)\), \(\sigma_p=(1,1.5)\), closed form \(\approx 0.7535\). Monte Carlo with \(2\cdot 10^5\) samples from \(q\) agreed within \(\approx 10^{-3}\). Standard-prior specialization for the same \(q\): \(\approx 0.7058\).

**Putting it together.**  
General diagonal formula above; standard prior is the specialization with \(\mu_p=0\), \(\sigma_p=1\).

**Further.** Closed-form Gaussian KL: Kingma & Welling 2014 Appx.; ETH MP Ex5 algebraic form.

---

### 1.4. Reparameterization Trick

*What is this asking?*  
The KL from 1.3 is closed form, but \(\mathbb E_{q_\phi}[\log p_\theta(x\mid z,u)]\) still needs samples. Build a Monte Carlo gradient w.r.t. \(\phi\) that does **not** try to differentiate through a discrete “sample” op — use a deterministic map of noise.

**Warm-up.**  
In 1D, if \(z=\mu+\sigma\varepsilon\) with \(\varepsilon\sim\mathcal N(0,1)\), then \(z\sim\mathcal N(\mu,\sigma^2)\). The randomness lives in \(\varepsilon\); \(\mu,\sigma\) are ordinary numbers we can differentiate.

**Steps.**

1. Sample \(\varepsilon\sim\mathcal N(0,I)\) and set
\[
z=g_\phi(\varepsilon;x,u):=\mu_q(x,u)+\sigma_q(x,u)\odot\varepsilon.
\]
*Why: an affine image of a standard Gaussian is Gaussian with that mean and diagonal covariance — this is the same fact as “linear transforms of Gaussians stay Gaussian,” applied coordinatewise.*

2. One-sample noise-based reconstruction objective:
\[
\widehat L_{\mathrm{rec}}(\theta,\phi;x,u,\varepsilon)
=\log p_\theta\big(x\mid g_\phi(\varepsilon;x,u),\,u\big).
\]

3. Chain rule for the \(\phi\)-gradient:
\[
\nabla_\phi\widehat L_{\mathrm{rec}}
=\frac{\partial}{\partial z}\log p_\theta(x\mid z,u)\Big|_{z=g_\phi}
\cdot\nabla_\phi g_\phi(\varepsilon;x,u).
\]
*Why: \(\varepsilon\) is treated as an independent input; all \(\phi\)-dependence of the sample runs through \(g_\phi\).*

**Corner case.**  
If \(\sigma_q\to 0\), \(g_\phi\) becomes deterministic and the Monte Carlo variance vanishes — but then \(q\) is a spike, which may be a bad approximate posterior. Also: the KL term should still be differentiated in closed form, not with the same Monte Carlo (unless you want extra noise).

**Putting it together.**  
\(z=\mu_q+\sigma_q\odot\varepsilon\), \(\widehat L_{\mathrm{rec}}=\log p_\theta(x\mid z,u)\), \(\nabla_\phi\widehat L_{\mathrm{rec}}=(\partial_z\log p_\theta)\cdot\nabla_\phi g_\phi\).

**Further.** Reparameterization trick: Kingma & Welling 2014; Rezende et al. 2014. Check with `verify_theory.py` Gaussian KL MC.

---

## Problem 2. Hierarchical VAEs

Joint: \(p_\theta(x,z_1,z_2)=p_\theta(z_2)\,p_\theta(z_1\mid z_2)\,p_\theta(x\mid z_1)\) with \(x\perp\!\!\!\perp z_2\mid z_1\). Variational: \(q_\phi(z_1,z_2\mid x)=q_\phi(z_2\mid x)\,q_\phi(z_1\mid z_2,x)\).

### 2.1. Hierarchical ELBO

*What is this asking?*  
Same KL-gap idea as 1.1, but now the latent is a pair \((z_1,z_2)\). Then unpack \(L_H\) into reconstruction minus two KL pieces (one of them nested / averaged).

**Warm-up.**  
Think of \(z_2\) as a “hyper-latent” that only talks to \(x\) through \(z_1\). If there were no \(z_2\), we’d recover a one-layer ELBO on \(z_1\). The extra layer adds an extra KL that depends on which \(z_2\) we sampled.

**Steps.**

1. Expand
\[
\mathrm{KL}\big(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x)\big)
=\mathbb E_q\Big[\log\frac{q}{p(z_1,z_2\mid x)}\Big].
\]
Insert \(p(z_1,z_2\mid x)=p(x,z_1,z_2)/p(x)\) and rearrange:
\[
\log p_\theta(x)=L_H(x)+\mathrm{KL}\big(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x)\big),
\]
\[
L_H(x)=\mathbb E_q\Big[\log\frac{p_\theta(x,z_1,z_2)}{q_\phi(z_1,z_2\mid x)}\Big].
\]
*Why: identical algebra to Proof B in 1.1, with \(z\) replaced by \((z_1,z_2)\).*

2. Expand the joint and the \(q\)-factorization:
\begin{align*}
L_H
&=\mathbb E_q[\log p(x\mid z_1)]
+\mathbb E_q[\log p(z_2)-\log q(z_2\mid x)]\\
&\quad+\mathbb E_q[\log p(z_1\mid z_2)-\log q(z_1\mid z_2,x)].
\end{align*}
*Why: \(p(x\mid z_1,z_2)=p(x\mid z_1)\) by the conditional independence in the generative model.*

3. Recognize KLs:
\[
\mathbb E_q[\log p(z_2)-\log q(z_2\mid x)]=-\mathrm{KL}(q(z_2\mid x)\|p(z_2)),
\]
and, by the law of total expectation,
\begin{align*}
&\mathbb E_q[\log p(z_1\mid z_2)-\log q(z_1\mid z_2,x)]\\
&=-\mathbb E_{q(z_2\mid x)}\Big[\mathrm{KL}\big(q(z_1\mid z_2,x)\,\|\,p(z_1\mid z_2)\big)\Big].
\end{align*}
*Why: for each fixed \(z_2\), the inner expression is a KL in \(z_1\); then we average that KL under the variational marginal on \(z_2\). I got stuck until I wrote “condition on \(z_2\) first.”*

4. Hence
\[
L_H(x)
=\mathbb E_q[\log p(x\mid z_1)]
-\mathrm{KL}(q(z_2\mid x)\|p(z_2))
-\mathbb E_{q(z_2\mid x)}\big[\mathrm{KL}(q(z_1\mid z_2,x)\|p(z_1\mid z_2))\big].
\]
The gap \(\log p(x)-L_H\) is exactly the joint posterior KL. The innermost KL is averaged under \(q(z_2\mid x)\) because that is how the joint variational expectation factors.

**Corner case.**  
If \(q(z_1\mid z_2,x)=p(z_1\mid z_2)\) for every \(z_2\) in the support of \(q(z_2\mid x)\), the nested KL vanishes and only the top-level KL and reconstruction remain.

**Putting it together.**  
\(\log p=L_H+\mathrm{KL}(q\|p(\cdot\mid x))\) with the three-term decomposition above.

**Further.** Hierarchical ELBO / ladder VAEs: Sønderby et al.; Kingma & Welling intro Ch. on hierarchical models.

---

### 2.2. Marginal Priors

*What is this asking?*  
Relate the hierarchical ELBO \(L_H\) to a “marginal” one-layer ELBO \(L_M\) that only uses \(z_1\), prove \(L_H\le L_M\), and then give a variational formula for the possibly intractable \(\log p_\theta(z_1)\).

**Warm-up.**  
Rewrite the same joint \(q\) with the other factorization \(q(z_1,z_2\mid x)=q(z_1\mid x)\,q(z_2\mid z_1,x)\). Same joint, different bookkeeping — like writing a joint as “row then column” vs “column then row.”

**Steps for \(L_H=L_M-\mathbb E[\mathrm{KL}]\).**

1. Define
\[
L_M(x)=\mathbb E_{q(z_1\mid x)}[\log p(x\mid z_1)]-\mathrm{KL}\big(q(z_1\mid x)\,\|\,p(z_1)\big).
\]

2. Expand \(L_H=\mathbb E_q[\log p(x\mid z_1)+\log p(z_1,z_2)-\log q(z_1,z_2\mid x)]\). Split \(p(z_1,z_2)=p(z_1)p(z_2\mid z_1)\) and \(q=q(z_1\mid x)q(z_2\mid z_1,x)\):
\begin{align*}
L_H
&=\mathbb E_{q(z_1\mid x)}[\log p(x\mid z_1)]
-\mathrm{KL}(q(z_1\mid x)\|p(z_1))\\
&\quad-\mathbb E_{q(z_1\mid x)}\big[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))\big]\\
&=L_M(x)-\mathbb E_{q(z_1\mid x)}\big[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))\big].
\end{align*}
*Why: reconstruction matches \(L_M\); the \(z_1\) KL matches \(L_M\); whatever is left is a conditional KL in \(z_2\), averaged under \(q(z_1\mid x)\).*

3. That conditional KL is \(\ge 0\), so \(L_H\le L_M\). Equality iff \(q(z_2\mid z_1,x)=p(z_2\mid z_1)\) for \(q(z_1\mid x)\)-almost every \(z_1\). For fixed marginal \(q(z_1\mid x)\), that conditional is exactly the maximizer of \(L_H\).

**Variational representation of \(\log p(z_1)\).**  
For arbitrary auxiliary \(r(z_2\mid z_1)\),
\begin{align*}
\mathrm{KL}\big(r(z_2\mid z_1)\,\|\,p(z_2\mid z_1)\big)
&=\mathbb E_r[\log r-\log p(z_1,z_2)+\log p(z_1)]\\
&=\mathbb E_r[\log r-\log p(z_2)-\log p(z_1\mid z_2)+\log p(z_1)].
\end{align*}
Rearrange:
\begin{align*}
\log p(z_1)
&=\mathbb E_r[\log p(z_1\mid z_2)]
-\mathrm{KL}(r\|p(z_2))
+\mathrm{KL}(r\|p(z_2\mid z_1)).
\end{align*}
*Why: identify \(\mathbb E_r[\log r-\log p(z_2)]=\mathrm{KL}(r\|p(z_2))\).*  
Drop the nonnegative leftover KL:
\[
\log p(z_1)
=\sup_r\Big\{\mathbb E_r[\log p(z_1\mid z_2)]-\mathrm{KL}(r\|p(z_2))\Big\},
\]
attained at \(r(z_2\mid z_1)=p(z_2\mid z_1)\).

**Corner case.**  
If you pick a terrible \(r\) far from \(p(z_2\mid z_1)\), the variational objective underestimates \(\log p(z_1)\) — same energy as a loose ELBO.

**Putting it together.**  
\(L_H=L_M-\mathbb E_{q(z_1)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]\le L_M\); equality at \(q(z_2\mid z_1,x)=p(z_2\mid z_1)\). And \(\log p(z_1)\) is the displayed supremum over auxiliary \(r\).

**Further.** Marginal priors via tower property — standard measure-theoretic probability; cf. hierarchical VAE notes.

---

## Problem 3. Flow-Based Priors in VAEs

Prior: \(u\sim p_0=\mathcal N(0,I_d)\), \(z=f_\psi(u)\), decoder \(p_\theta(x\mid z)\). Induced prior \(p_\psi(z)\) is the **pushforward** of \(p_0\) through the **normalizing flow** \(f_\psi\) (bijection with tractable Jacobian).

### 3.1. Flow Prior and ELBO

*What is this asking?*  
Write the usual VAE ELBO, but expand \(\mathrm{KL}(q\|p_\psi)\) using the change-of-variables formula for \(\log p_\psi\).

**Warm-up (1D numbers).**  
\(p_0=\mathcal N(0,1)\), \(f(u)=2u\), so \(|f'|=2\) and \(\log p_\psi(z)=\log p_0(z/2)-\log 2\). At \(z=2\), \(u=1\) and the Jacobian subtracts \(\log 2\approx 0.693\) from \(\log p_0\) — the **minus sign on the forward Jacobian in \(\log p_\psi\)** is the classic trap.

**Warm-up (2D).**  
\(f(u_1,u_2)=(2u_1,u_2)\) has \(J_f=\mathrm{diag}(2,1)\), \(\det J_f=2\); an extra \(-\log 2\) appears in \(\log p_\psi\) compared to evaluating \(\log p_0\) at \(f^{-1}(z)\) without the determinant term.

**Why a flow prior?**  
A diagonal Gaussian prior forces independent latents; flows keep \(p_0\) simple but make \(p_\psi\) curved and dependent — the same idea as VAE + normalizing-flow priors in the lecture arc.

**Steps.**

1. Change of variables on the support where \(f_\psi\) is a diffeomorphism:
\[
\log p_\psi(z)
=\log p_0\big(f_\psi^{-1}(z)\big)-\log\big|\det J_{f_\psi}\big(f_\psi^{-1}(z)\big)\big|.
\]
*Why: integration-by-substitution in log form — stretched \(u\)-volume divides probability in \(z\)-space.*

2. ELBO with prior \(p_\psi\):
\[
L_{\theta,\psi}(x)
=\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
-\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p_\psi(z)\big).
\]

3. Expand the KL (note the sign flip):
\[
\mathrm{KL}(q\|p_\psi)
=\mathbb E_q\Big[
\log q(z\mid x)
-\log p_0(f^{-1}(z))
+\log\big|\det J_f(f^{-1}(z))\big|
\Big].
\]

**Corner cases.**  
\(f=\mathrm{id}\Rightarrow\) standard Gaussian-prior VAE (Jacobian term \(0\)). **Support mismatch:** if \(q\) charges points where \(f^{-1}\) is undefined or \(\det J=0\), \(\log p_\psi\) is not finite and the KL diverges.

**Putting it together.**  
\(L_{\theta,\psi}=\mathbb E_q[\log p(x\mid z)]-\mathrm{KL}(q\|p_\psi)\) with the KL expansion above.

**Further.** Flow priors in VAEs: Kingma *et al.* IAF; Papamakarios et al. normalizing-flow survey.

---

### 3.2. Equivalent Models

*What is this asking?*  
Equivalent generative story via \(\tilde p(x\mid u)=p(x\mid f(u))\); pushforward posterior \(r(u\mid x)\); KL equality; counterexample when both sides are restricted to **diagonal Gaussians**.

**Warm-up (1D KL invariance).**  
For \(f(u)=2u\), pushforward densities satisfy \(\mathrm{KL}(\tilde q\|\tilde p)=\mathrm{KL}(q\|p)\) because Jacobians cancel in \(\log(\tilde q/\tilde p)\).

**Steps.**

1. \(\int p(x\mid f(u))p_0(u)\,du=\int p(x\mid z)p_\psi(z)\,dz\) by \(z=f(u)\), \(p_0\,du=p_\psi\,dz\).

2. \(r(u\mid x)=q(f(u)\mid x)\,|\det J_f(u)|\) when \(z\sim q\).

3. \(\mathrm{KL}(q\|p_\psi)=\mathrm{KL}(r\|p_0)\); reconstruction matches: \(\log p(x\mid z)=\log \tilde p(x\mid u)\) along \(z=f(u)\).

4. **Counterexample:** \(f(u_1,u_2)=(u_1,u_2+u_1^2)\), \(q=\mathcal N(0,I_2)\),
\[
J_f=\begin{pmatrix}1&0\\2u_1&1\end{pmatrix},\quad\det J_f=1,
\]
\[
r(u)=(2\pi)^{-1}\exp\Big(-\tfrac12(u_1^2+(u_2+u_1^2)^2)\Big).
\]
Expanding \((u_2+u_1^2)^2\) gives \(u_1^4\) and cross terms \(\Rightarrow\) not Gaussian / not diagonal Gaussian in \(u\).

**Corner case / moral.**  
Same \(p(x)\) and ELBO for unrestricted \(q\); generative equivalence does not imply optimization equivalence over diagonal Gaussians. Support must lie in the bijective region of \(f\).

**Putting it together.**  
Same \(p(x)\); \(\mathrm{KL}(q\|p_\psi)=\mathrm{KL}(r\|p_0)\); \(f(u_1,u_2)=(u_1,u_2+u_1^2)\) breaks diagonal-Gaussian equivalence.

**Further.** Equivalent models under pushforward — change-of-variables identity (same survey).

---

## Problem 4. Normalizing Flows

### 4.1. Affine Coupling Layers

*What is this asking?*  
Prove an affine coupling is invertible, write the inverse, derive \(\log p_\theta(y)\), and explain why the Jacobian determinant stays cheap even if \(s_\theta,t_\theta\) are big nets.

**Warm-up.**  
In 2D with \(h=(h_1,h_2)\), \(y_1=h_1\), \(y_2=h_2 e^{s(h_1)}+t(h_1)\). Knowing \(y_1\) recovers \(h_1\); then peel off \(t\) and divide by \(e^{s}\). The volume change is just the factor \(e^{s}\).

**Steps.**

1. Forward:
\[
y_A=h_A,\qquad
y_B=h_B\odot\exp(s_\theta(h_A))+t_\theta(h_A).
\]

2. Inverse: \(h_A=y_A\), then
\[
h_B=\big(y_B-t_\theta(y_A)\big)\odot\exp\big(-s_\theta(y_A)\big).
\]
*Why: subtract \(t\), then multiply by \(e^{-s}\) elementwise. So \(f_\theta\) is a \(C^1\) bijection whenever \(s_\theta,t_\theta\) are \(C^1\).*

3. Jacobian in coordinates \((h_A,h_B)\mapsto(y_A,y_B)\) is block triangular:
\[
J=\begin{pmatrix}I_{d_A}&0\\ \ast&\mathrm{diag}\big(\exp(s_\theta(h_A))\big)\end{pmatrix}.
\]
Hence \(\det J=\prod_j\exp(s_{\theta,j}(h_A))=\exp(\sum_j s_{\theta,j}(h_A))\), and
\[
\log\lvert\det J\rvert=\sum_{j=1}^{d_B}s_{\theta,j}(h_A)=\sum_{j=1}^{d_B}s_{\theta,j}(y_A).
\]
*Why: triangular determinant = product of diagonals; \(y_A=h_A\) so we can write \(s(y_A)\).*

4. Change of variables \(y=f_\theta(h)\), \(h\sim p_0\):
\[
\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_{j=1}^{d_B}s_{\theta,j}(y_A).
\]

**Why tractable for neural \(s,t\)?**  
The log-det never needs the dense Jacobian of the networks — only the diagonal scale \(\exp(s(h_A))\) enters \(\det J\). Evaluating \(s,t\) may be expensive; summing \(d_B\) scalars is cheap.

**Corner / sign check.**  
For \(s=(0.3,-0.5,0.1)\), \(\log|\det J_f|=\sum s_j=-0.1\), so the density correction is \(-\sum s_j=+0.1\). Flipping the sign trains the wrong volume term.

**Putting it together.**  
Inverse as above; \(\log p_\theta(y)=\log p_0(f^{-1}(y))-\sum_j s_{\theta,j}(y_A)\); det stays an \(O(d_B)\) sum.

**Further.** Affine coupling: Dinh et al. RealNVP. Numeric Jacobian check in `verify_theory.py`.

---

### 4.2. From Continuous Densities to Discrete Probabilities

*What is this asking?*  
Pixels are integers. A flow only gives a continuous density \(p_\theta(y)\). Turn that into a probability **mass** \(P_\theta(x)\) by integrating over the unit cube (quantization bin) of each integer \(x\).

**Warm-up.**  
In 1D, if \(x=3\), the bin is \([3,4)\). The probability of observing the integer 3 after flooring a continuous \(y\) is \(\int_3^4 p(y)\,dy=\int_0^1 p(3+u)\,du\).

**Steps.**

1. Bins \(B_x=x+[0,1)^D\) partition \(\mathbb R^D\) up to measure-zero boundaries. With \(x=\lfloor y\rfloor\),
\[
P_\theta(x)=\mathbb P(y\in B_x)=\int_{B_x}p_\theta(y)\,dy=\int_{[0,1)^D}p_\theta(x+u)\,du.
\]
*Why: substitute \(y=x+u\), \(u\in[0,1)^D\).*

2. Nonnegativity: \(p_\theta\ge 0\Rightarrow P_\theta(x)\ge 0\). Summation:
\[
\sum_{x\in\mathbb Z^D}P_\theta(x)=\sum_x\int_{B_x}p_\theta=\int_{\mathbb R^D}p_\theta=1.
\]
*Why: the bins cover almost all of \(\mathbb R^D\).*

3. **Distinction.** \(p_\theta(x)\) is a density value at the integer point (units: probability per volume). \(P_\theta(x)\) is a mass: the integral over the unit cube. In general \(P_\theta(x)\ne p_\theta(x)\).

**Corner case.**  
A very peaked density near \(x+0.9\) can make \(P_\theta(x)\) large even if \(p_\theta(x)\) (at the corner of the bin) is tiny.

**Putting it together.**  
\(P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du\) is a valid pmf; density \(\neq\) mass.

**Further.** Dequantization / discrete likelihoods: Theis et al.; Flow++ / variational dequantization literature.

---

### 4.3. Variational Dequantization

*What is this asking?*  
The bin integral for \(P_\theta(x)\) is intractable for a neural flow. Build a variational lower bound with a dequantization distribution \(q_\phi(u\mid x)\) on the unit cube, then rewrite it with entropy.

**Warm-up.**  
This is the same Jensen move as the ELBO, but the “latent” is the continuous offset \(u\) inside the bin.

**Steps.**

1. Write \(P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du\). Insert strictly positive \(q_\phi(u\mid x)\):
\[
P_\theta(x)=\mathbb E_{q_\phi(u\mid x)}\Big[\frac{p_\theta(x+u)}{q_\phi(u\mid x)}\Big].
\]
*Why: importance sampling / multiply-and-divide by \(q\).*

2. Jensen:
\[
\log P_\theta(x)
\ge\mathbb E_{q_\phi}\Big[\log\frac{p_\theta(x+u)}{q_\phi(u\mid x)}\Big]
=:L_{\mathrm{DQ}}(\theta,\phi;x).
\]

3. Expand:
\[
L_{\mathrm{DQ}}
=\mathbb E_{q_\phi}[\log p_\theta(x+u)]+H\big(q_\phi(\cdot\mid x)\big).
\]
*Why: \(-\mathbb E[\log q]=H(q)\).*

Roles: the likelihood term wants the continuous flow to put mass inside the bin of \(x\); the entropy term rewards diffuse dequantization noise (without it, a Dirac spike would not be penalized in the bound and would usually make the bound loose).

**Corner case.**  
If \(q_\phi\) is a Dirac at one point in the bin, \(H=-\infty\) in the differential-entropy sense / the bound becomes useless unless you interpret carefully — hence the problem assumes \(q\) strictly positive a.e. on the bin with finite expectations.

**Putting it together.**  
\(\log P\ge L_{\mathrm{DQ}}=\mathbb E_q[\log p(x+u)]+H(q(\cdot\mid x))\).

**Further.** Variational dequantization: Ho et al. Flow++. Depth First Learning VI+flows tutorial.

---

### 4.4. Uniform Dequantization

*What is this asking?*  
Identify the exact gap \(\log P-L_{\mathrm{DQ}}\) as a KL; specialize to uniform \(q\); then write the objective when \(q\) itself is a conditional flow.

**Warm-up.**  
Define the “ideal” dequantization density proportional to the continuous density inside the bin: \(r_\theta(u\mid x)=p_\theta(x+u)/P_\theta(x)\). If \(q=r\), the bound should be tight.

**Steps.**

1. Expand
\begin{align*}
\mathrm{KL}(q_\phi\|r_\theta)
&=\mathbb E_q\Big[\log\frac{q}{p_\theta(x+u)/P_\theta(x)}\Big]\\
&=\mathbb E_q[\log q-\log p_\theta(x+u)]+\log P_\theta(x)\\
&=\log P_\theta(x)-L_{\mathrm{DQ}}(\theta,\phi;x).
\end{align*}
*Why: rearrange using the definition of \(L_{\mathrm{DQ}}\).*  
So the bound is tight iff \(q_\phi(\cdot\mid x)=r_\theta(\cdot\mid x)\).

2. Uniform \(q_U\equiv 1\) on the bin: differential entropy \(H(q_U)=0\) (density 1 on a unit-volume cube), so
\[
L_U(\theta;x)=\int_{[0,1)^D}\log p_\theta(x+u)\,du.
\]
Tight iff \(q_U=r_\theta\) iff \(p_\theta(x+u)\) is constant a.e. on the bin.

3. Flow-based dequantization \(u=g_\phi(\varepsilon;x)\), \(\varepsilon\sim p_0\):
\[
\log q_\phi(u\mid x)=\log p_0(\varepsilon)-\log\lvert\det J_{g_\phi}(\varepsilon;x)\rvert,
\]
hence
\[
L_{\mathrm{DQ}}
=\mathbb E_{\varepsilon\sim p_0}\Big[
\log p_\theta\big(x+g_\phi(\varepsilon;x)\big)
+\log\lvert\det J_{g_\phi}(\varepsilon;x)\rvert
-\log p_0(\varepsilon)
\Big].
\]
*Why: substitute \(\log q\) into \(L_{\mathrm{DQ}}\) and change variables to \(\varepsilon\).*

A learned \(q_\phi\) can approximate \(r_\theta\) inside the bin and drive the KL gap to zero; uniform dequantization cannot unless the density is flat on every occupied bin (Flow++ idea).

**Corner case.**  
Uniform is tight on a bin only for flat \(p_\theta\) there — almost never true for image models. So the uniform objective is typically a **strict** lower bound.

**Putting it together.**  
\(\log P-L_{\mathrm{DQ}}=\mathrm{KL}(q\|r)\); \(L_U=\int\log p\); flow dequantization objective as displayed; learned \(q\) can be tighter.

**Further.** Uniform dequantization KL both directions — see solutions critique numerics; Papamakarios survey.

---

## Problem 5. Invertible \(1\times 1\) Convolutions in Glow

Transformation: \(Y_{:,i,j}=W X_{:,i,j}\) with the same \(W\in\mathbb R^{C\times C}\) at every spatial site \((i,j)\). A **\(1\times 1\) convolution** here means channel mixing only — no spatial neighbors.

### 5.1. Invertibility and Jacobian Determinant

*What is this asking?*  
(a) When is the map invertible, and what is the inverse? (b) What is \(\log|\det J|\) for the full spatial tensor?

**Warm-up.**  
At one site, \(y=Wx\in\mathbb R^C\). Invertible iff \(\det W\neq 0\).

**Numeric \(2\times 2\) channels.**  
\(W=\begin{pmatrix}2&1\\0&3\end{pmatrix}\), \(\det W=6\). With \(HW=6\) sites, \(\log|\det J|=6\log 6\approx 10.75\).

**Steps.**

**(a)** Global invertibility iff \(\det W\neq 0\); inverse \(X_{:,i,j}=W^{-1}Y_{:,i,j}\) site-wise.

**(b)** Vectorized Jacobian is block-diagonal:
\[
J=\mathrm{diag}(\underbrace{W,\ldots,W}_{HW\text{ times}}),\qquad
\log\lvert\det J\rvert=HW\log\lvert\det W\rvert.
\]

**Corner case.**  
\(\det W=0\) fails everywhere; LU parameterization must keep \(s_i\neq 0\).

**Putting it together.**  
Invertible iff \(\det W\neq 0\); \(\log|\det J|=HW\log|\det W|\).

**Further.** Glow 1×1 conv: Kingma & Dhariwal Glow. Block-diagonal Jacobian argument.

---

### 5.2. LU Parameterization

*What is this asking?*  
Glow sets \(W=PL(U+\mathrm{diag}(s))\). Prove \(\log|\det W|=\sum\log|s_i|\), then multiply by \(HW\).

**Warm-up.**  
\(\det(ABC)=\det A\det B\det C\); triangular \(\det\) = product of diagonal; \(\det P=\pm 1\).

**\(C=2\) example.**  
\(W=\mathrm{diag}(3,-0.5)\) has \(\log|\det W|=\log 3+\log 0.5=\sum\log|s_i|\).

**Steps.**

1. \(W=PL(U+\mathrm{diag}(s))\), \(\det W=\det P\cdot\det L\cdot\prod_i s_i\).

2. \(\log|\det P|=0\), \(\det L=1\), so \(\log|\det W|=\sum_{i=1}^C\log|s_i|\).

3. \(\log|\det J|=HW\sum_i\log|s_i|\).

**Corner / numeric check.**  
\(s=(1.5,-0.5,2.0,0.8)\): \(\sum\log|s_i|\approx 0.1823\); \(H=4\), width \(5\Rightarrow \log|\det J|\approx 3.64643\).

**Putting it together.**  
\(\log|\det W|=\sum\log|s_i|\); \(\log|\det J|=HW\sum\log|s_i|\).

**Further.** LU parameterization log-det: Glow paper; numeric 2×2 check in walkthrough / verify.

---

## What was checked

- Diagonal Gaussian KL (1.3): closed form vs Monte Carlo (\(\approx 0.7535\)).
- Coupling log-det sign (4.1): triangular Jacobian \(\sum s_j\) with minus in the density.
- Glow LU log-det (5.2): explicit matrix vs \(\sum\log|s_i|\).
- Jensen gap under matched prior (1.2): \(\approx 0.153>0\) for nonconstant 1D decoder.
- Flow pushforward \(r(u\mid x)\) in 3.2: quartic terms \(\Rightarrow\) not diagonal Gaussian.
- Literature alignment: Kingma & Welling; Sohn et al. (CVAE); Ladder VAE; RealNVP / Flow++; Glow.

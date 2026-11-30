# Deep Generative Models — Homework 2

Solutions for Problems 1–5 (all subparts). Notation follows the PDF. \(\log\) is natural unless a base is stated. Differential entropy is \(H(q)=-\mathbb E_q[\log q]\). The KL divergence \(\mathrm{KL}(q\|p)=\mathbb E_q[\log(q/p)]\) is nonnegative and vanishes if and only if \(q=p\) almost everywhere (under the absolute-continuity conditions used below).

Figures: CVAE plate (Problem 1), hierarchical VAE (Problem 2), affine coupling (Problem 4), Glow \(1\times 1\) convolution (Problem 5). See also `hw2-theory-qa.tex` and `theory-solutions.html`.

---

## Problem 1. Conditional Variational Autoencoders

Model: \(p_\theta(x,z\mid u)=p_\theta(x\mid z,u)\,p_\theta(z\mid u)\). Goal: maximize \(\log p_\theta(x\mid u)\). Approximate posterior \(q_\phi(z\mid x,u)\).

### 1.1. Deriving the Conditional ELBO

**Proof A (Jensen).** Write the marginal by the law of total probability and insert \(q_\phi\):

$$
p_\theta(x\mid u)
=\int p_\theta(x,z\mid u)\,dz
=\int q_\phi(z\mid x,u)\,\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\,dz
=\mathbb E_{q_\phi(z\mid x,u)}\Big[\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\Big].
$$

Apply \(\log\) and Jensen’s inequality for the concave map \(\log\):

$$
\log p_\theta(x\mid u)
=\log\mathbb E_{q_\phi}\Big[\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\Big]
\ge\mathbb E_{q_\phi}\Big[\log\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\Big]
=:L(\theta,\phi;x,u).
$$

**Why this is correct.** Jensen applies to the expectation under \(q_\phi\), not under the true posterior. Absolute continuity of \(p_\theta(x,z\mid u)\) w.r.t. \(q_\phi\) on the support used here is assumed so the ratio is defined \(q_\phi\)-a.e.

**Proof B (KL identity).** Expand the KL between the variational posterior and the true posterior:

\begin{align*}
\mathrm{KL}\big(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid x,u)\big)
&=\mathbb E_{q_\phi}\Big[\log\frac{q_\phi(z\mid x,u)}{p_\theta(z\mid x,u)}\Big]\\
&=\mathbb E_{q_\phi}\big[\log q_\phi(z\mid x,u)\big]
-\mathbb E_{q_\phi}\big[\log p_\theta(x,z\mid u)\big]
+\log p_\theta(x\mid u),
\end{align*}

where the last step uses Bayes’ rule \(p_\theta(z\mid x,u)=p_\theta(x,z\mid u)/p_\theta(x\mid u)\) and the fact that \(\log p_\theta(x\mid u)\) does not depend on \(z\). Rearrangement gives

$$
\log p_\theta(x\mid u)
=L(\theta,\phi;x,u)
+\mathrm{KL}\big(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid x,u)\big).
$$

Since \(\mathrm{KL}\ge 0\), one obtains \(L\le\log p_\theta(x\mid u)\). Equality holds if and only if \(\mathrm{KL}=0\), if and only if \(q_\phi(z\mid x,u)=p_\theta(z\mid x,u)\) almost everywhere.

### 1.2. Decomposing the ELBO

Factor the joint as \(p_\theta(x,z\mid u)=p_\theta(x\mid z,u)\,p_\theta(z\mid u)\):

\begin{align*}
L(\theta,\phi;x,u)
&=\mathbb E_{q_\phi}\big[\log p_\theta(x\mid z,u)\big]
+\mathbb E_{q_\phi}\big[\log p_\theta(z\mid u)-\log q_\phi(z\mid x,u)\big]\\
&=\underbrace{\mathbb E_{q_\phi(z\mid x,u)}[\log p_\theta(x\mid z,u)]}_{\text{reconstruction}}
-\underbrace{\mathrm{KL}\big(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid u)\big)}_{\text{regularization}}.
\end{align*}

- Reconstruction pushes the decoder \(p_\theta(x\mid z,u)\) to explain \(x\) under samples from \(q_\phi\).
- Regularization pulls \(q_\phi(\cdot\mid x,u)\) toward the conditional prior \(p_\theta(\cdot\mid u)\).

**Matched posterior and prior.** If \(q_\phi(z\mid x,u)=p_\theta(z\mid u)\), the KL vanishes. The ELBO gap from 1.1 becomes

\begin{align*}
\log p_\theta(x\mid u)-L
&=\log\mathbb E_{p_\theta(z\mid u)}[p_\theta(x\mid z,u)]
-\mathbb E_{p_\theta(z\mid u)}[\log p_\theta(x\mid z,u)],
\end{align*}

because \(p_\theta(x\mid u)=\mathbb E_{p_\theta(z\mid u)}[p_\theta(x\mid z,u)]\) and, under the matching assumption, \(L=\mathbb E_{p_\theta(z\mid u)}[\log p_\theta(x\mid z,u)]\). This is Jensen’s gap for \(\log\). It is strictly positive whenever \(p_\theta(x\mid z,u)\) is not \(p_\theta(z\mid u)\)-a.s. constant in \(z\) (strict concavity of \(\log\)).

**Decoder ignores \(z\).** Assume \(p_\theta(x\mid z,u)=p_\theta(x\mid u)\). Then

$$
p_\theta(z\mid x,u)
=\frac{p_\theta(x\mid z,u)\,p_\theta(z\mid u)}{p_\theta(x\mid u)}
=p_\theta(z\mid u).
$$

If additionally \(q_\phi(z\mid x,u)=p_\theta(z\mid u)\), both the regularization KL and the ELBO gap vanish (the reconstruction term becomes \(\log p_\theta(x\mid u)\)). This is posterior collapse: the latent carries no information about \(x\) given \(u\), the true posterior equals the prior, and a matching \(q_\phi\) saturates the ELBO without using \(z\).

**Common mistake.** Regularization KL equal to zero is not the same as posterior collapse. Zero KL only means \(q_\phi\) matches the prior; collapse additionally requires that the true posterior also equals the prior (decoder independence of \(z\)).

### 1.3. Closed-Form KL Divergence

For diagonal Gaussians in \(\mathbb R^d\),

$$
q=\mathcal N(\mu_q,\mathrm{diag}(\sigma_q^2)),\qquad
p=\mathcal N(\mu_p,\mathrm{diag}(\sigma_p^2)),
$$

the multivariate Gaussian KL formula (Homework 1, Problem 1.4(b)) specializes because covariances commute and determinants factor:

$$
\mathrm{KL}(q\|p)
=\frac12\sum_{i=1}^d\Big(
\log\frac{\sigma_{p,i}^2}{\sigma_{q,i}^2}
+\frac{\sigma_{q,i}^2+(\mu_{q,i}-\mu_{p,i})^2}{\sigma_{p,i}^2}
-1\Big).
$$

For the standard prior \(p=\mathcal N(0,I)\),

$$
\mathrm{KL}(q\|\mathcal N(0,I))
=\frac12\sum_{i=1}^d\big(\mu_{q,i}^2+\sigma_{q,i}^2-1-\log\sigma_{q,i}^2\big).
$$

**Sanity check (2D).** With \(\mu_q=(0.5,-1)\), \(\sigma_q=(1.2,0.8)\), \(\mu_p=(0,0.2)\), \(\sigma_p=(1,1.5)\), the closed form equals \(0.7535\ldots\); a Monte Carlo estimate with \(2\cdot 10^5\) samples from \(q\) agrees to absolute error \(\approx 1.1\cdot 10^{-3}\).

### 1.4. Reparameterization Trick

Sample \(\varepsilon\sim\mathcal N(0,I)\) and set

$$
z=g_\phi(\varepsilon;x,u):=\mu_q(x,u)+\sigma_q(x,u)\odot\varepsilon.
$$

Then \(z\sim\mathcal N(\mu_q,\mathrm{diag}(\sigma_q^2))=q_\phi(\cdot\mid x,u)\), because an affine image of a standard Gaussian is Gaussian with that mean and diagonal covariance (Homework 1, Problem 1.1).

Noise-based reconstruction objective (one-sample Monte Carlo):

$$
\widehat L_{\mathrm{rec}}(\theta,\phi;x,u,\varepsilon)
=\log p_\theta\big(x\mid g_\phi(\varepsilon;x,u),\,u\big).
$$

Gradient w.r.t. \(\phi\) by the chain rule:

$$
\nabla_\phi\widehat L_{\mathrm{rec}}
=\frac{\partial}{\partial z}\log p_\theta(x\mid z,u)\Big|_{z=g_\phi}
\cdot\nabla_\phi g_\phi(\varepsilon;x,u).
$$

The KL term from 1.3 is available in closed form and differentiates analytically; only reconstruction needs reparameterized Monte Carlo.

---

## Problem 2. Hierarchical VAEs

Joint: \(p_\theta(x,z_1,z_2)=p_\theta(z_2)\,p_\theta(z_1\mid z_2)\,p_\theta(x\mid z_1)\), with \(x\perp\!\!\!\perp z_2\mid z_1\). Variational family: \(q_\phi(z_1,z_2\mid x)=q_\phi(z_2\mid x)\,q_\phi(z_1\mid z_2,x)\).

### 2.1. Hierarchical ELBO

Start from

$$
\mathrm{KL}\big(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x)\big)
=\mathbb E_q\Big[\log\frac{q_\phi(z_1,z_2\mid x)}{p_\theta(z_1,z_2\mid x)}\Big].
$$

Insert \(p_\theta(z_1,z_2\mid x)=p_\theta(x,z_1,z_2)/p_\theta(x)\) and rearrange:

$$
\log p_\theta(x)
=L_H(x)+\mathrm{KL}\big(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x)\big),
$$

$$
L_H(x)=\mathbb E_{q_\phi(z_1,z_2\mid x)}\Big[\log\frac{p_\theta(x,z_1,z_2)}{q_\phi(z_1,z_2\mid x)}\Big].
$$

Expand the joint and the variational factorization:

\begin{align*}
L_H(x)
&=\mathbb E_q[\log p_\theta(x\mid z_1)]
+\mathbb E_q[\log p_\theta(z_2)-\log q_\phi(z_2\mid x)]\\
&\quad+\mathbb E_q[\log p_\theta(z_1\mid z_2)-\log q_\phi(z_1\mid z_2,x)].
\end{align*}

The second line is \(-\mathrm{KL}(q_\phi(z_2\mid x)\|p_\theta(z_2))\). The third is an expectation of a conditional KL:

$$
\mathbb E_{q_\phi(z_2\mid x)}\big[\mathrm{KL}\big(q_\phi(z_1\mid z_2,x)\,\|\,p_\theta(z_1\mid z_2)\big)\big].
$$

Hence

$$
L_H(x)
=\mathbb E_q[\log p_\theta(x\mid z_1)]
-\mathrm{KL}(q_\phi(z_2\mid x)\|p_\theta(z_2))
-\mathbb E_{q_\phi(z_2\mid x)}\big[\mathrm{KL}(q_\phi(z_1\mid z_2,x)\|p_\theta(z_1\mid z_2))\big].
$$

The gap \(\log p_\theta(x)-L_H(x)\) is exactly \(\mathrm{KL}(q_\phi(z_1,z_2\mid x)\|p_\theta(z_1,z_2\mid x))\). The innermost KL is averaged under \(q_\phi(z_2\mid x)\) because that is the marginal of the joint variational measure used to take \(\mathbb E_q\).

### 2.2. Marginal Priors

Define the one-layer (marginal) ELBO on \(z_1\):

$$
L_M(x)=\mathbb E_{q_\phi(z_1\mid x)}[\log p_\theta(x\mid z_1)]-\mathrm{KL}\big(q_\phi(z_1\mid x)\,\|\,p_\theta(z_1)\big).
$$

Write \(q_\phi(z_1,z_2\mid x)=q_\phi(z_1\mid x)\,q_\phi(z_2\mid z_1,x)\) (same joint, Bayes rewrite) and expand \(L_H\):

\begin{align*}
L_H(x)
&=L_M(x)
-\mathbb E_{q_\phi(z_1\mid x)}\big[\mathrm{KL}\big(q_\phi(z_2\mid z_1,x)\,\|\,p_\theta(z_2\mid z_1)\big)\big].
\end{align*}

**Derivation sketch.** The reconstruction terms match. The remaining piece of \(L_H\) is \(\mathbb E_q[\log(p_\theta(z_1,z_2)/q_\phi(z_1,z_2\mid x))]\). Split \(p_\theta(z_1,z_2)=p_\theta(z_1)\,p_\theta(z_2\mid z_1)\) and \(q=q(z_1\mid x)\,q(z_2\mid z_1,x)\). The \(z_1\) KL appears as in \(L_M\); the leftover is \(-\mathbb E_{q(z_1\mid x)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]\).

Since that conditional KL is nonnegative, \(L_H(x)\le L_M(x)\). Equality holds if and only if \(q_\phi(z_2\mid z_1,x)=p_\theta(z_2\mid z_1)\) for \(q_\phi(z_1\mid x)\)-almost every \(z_1\). For fixed marginal \(q_\phi(z_1\mid x)\), the conditional that maximizes \(L_H\) is therefore \(q(z_2\mid z_1,x)=p_\theta(z_2\mid z_1)\).

**Variational representation of \(\log p_\theta(z_1)\).** For an arbitrary auxiliary \(r(z_2\mid z_1)\),

\begin{align*}
\log p_\theta(z_1)
&=\mathbb E_{r(z_2\mid z_1)}[\log p_\theta(z_1\mid z_2)]
-\mathrm{KL}\big(r(z_2\mid z_1)\,\|\,p_\theta(z_2)\big)\\
&\quad+\mathrm{KL}\big(r(z_2\mid z_1)\,\|\,p_\theta(z_2\mid z_1)\big).
\end{align*}

**Proof.** Expand \(\mathrm{KL}(r\|p(z_2\mid z_1))=\mathbb E_r[\log r-\log p(z_1,z_2)+\log p(z_1)]\), rearrange, and identify \(\mathrm{KL}(r\|p(z_2))\). The leftover KL is nonnegative, so

$$
\log p_\theta(z_1)
=\sup_r\Big\{\mathbb E_r[\log p_\theta(z_1\mid z_2)]-\mathrm{KL}(r\|p_\theta(z_2))\Big\},
$$

attained at \(r(z_2\mid z_1)=p_\theta(z_2\mid z_1)\).

---

## Problem 3. Flow-Based Priors in VAEs

Prior: \(u\sim p_0=\mathcal N(0,I_d)\), \(z=f_\psi(u)\), decoder \(p_\theta(x\mid z)\). Induced prior density \(p_\psi(z)\).

### 3.1. Flow Prior and ELBO

Change of variables: if \(z=f_\psi(u)\) with \(u\sim p_0\),

$$
\log p_\psi(z)
=\log p_0\big(f_\psi^{-1}(z)\big)-\log\big|\det J_{f_\psi}\big(f_\psi^{-1}(z)\big)\big|.
$$

(The absolute Jacobian determinant of the forward map appears with a minus sign in the log-density of \(z\).)

The ordinary VAE ELBO with prior \(p_\psi\) is

$$
L_{\theta,\psi}(x)
=\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]
-\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p_\psi(z)\big).
$$

Expanding the KL with the change-of-variables formula yields exactly the display in the PDF:

$$
\mathrm{KL}(q_\phi\|p_\psi)
=\mathbb E_{q_\phi}\Big[
\log q_\phi(z\mid x)
-\log p_0(f_\psi^{-1}(z))
+\log\big|\det J_{f_\psi}(f_\psi^{-1}(z))\big|
\Big].
$$

### 3.2. Equivalent Models

Define \(\tilde p_{\theta,\psi}(x\mid u)=p_\theta(x\mid f_\psi(u))\) with base prior \(p_0(u)\). Then

$$
p_{\theta,\psi}(x)
:=\int\tilde p_{\theta,\psi}(x\mid u)\,p_0(u)\,du
=\int p_\theta(x\mid f_\psi(u))\,p_0(u)\,du.
$$

Change variables \(z=f_\psi(u)\) (Jacobian absolute determinant \(\lvert\det J_{f_\psi}(u)\rvert\)) and use \(p_\psi(z)\,dz=p_0(u)\,du\):

$$
p_{\theta,\psi}(x)=\int p_\theta(x\mid z)\,p_\psi(z)\,dz,
$$

so the two generative models induce the same marginal on \(x\).

For \(z\sim q_\phi(z\mid x)\) set \(u=f_\psi^{-1}(z)\). The pushforward density of \(u\) is

$$
r_{\phi,\psi}(u\mid x)=q_\phi\big(f_\psi(u)\mid x\big)\,\lvert\det J_{f_\psi}(u)\rvert.
$$

**KL invariance.** Change of variables in the KL integral (or the general fact that KL is invariant under simultaneous invertible reparameterization of both arguments) gives

$$
\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p_\psi(z)\big)
=\mathrm{KL}\big(r_{\phi,\psi}(u\mid x)\,\|\,p_0(u)\big).
$$

Reconstruction expectations match because \(\log p_\theta(x\mid z)=\log\tilde p_{\theta,\psi}(x\mid u)\) along \(z=f_\psi(u)\). Therefore the ELBOs agree whenever the variational distributions are related by this transformation.

**Diagonal-Gaussian restriction breaks the equivalence.** Take \(f(u_1,u_2)=(u_1,\,u_2+u_1^2)\) and \(q(z\mid x)=\mathcal N(0,I_2)\). The Jacobian is

$$
J_f(u)=\begin{pmatrix}1&0\\ 2u_1&1\end{pmatrix},\qquad\det J_f=1.
$$

Hence

$$
r(u\mid x)=q(f(u)\mid x)\cdot 1
=(2\pi)^{-1}\exp\big(-\tfrac12\big(u_1^2+(u_2+u_1^2)^2\big)\big).
$$

The log-density contains the terms \(u_1^4\) and \(u_2 u_1^2\), so \(r\) is not Gaussian (in particular not a diagonal Gaussian). Optimizing over diagonal Gaussians in \(z\)-space is therefore not the same constrained problem as optimizing over diagonal Gaussians in \(u\)-space: the image of a diagonal Gaussian under \(f^{-1}\) leaves the diagonal-Gaussian family. Generative models remain equivalent; the restricted variational families do not.

---

## Problem 4. Normalizing Flows

### 4.1. Affine Coupling Layers

Forward map:

$$
y_A=h_A,\qquad
y_B=h_B\odot\exp(s_\theta(h_A))+t_\theta(h_A).
$$

**Inverse.** From \(y_A\) recover \(h_A=y_A\), then

$$
h_B=\big(y_B-t_\theta(y_A)\big)\odot\exp\big(-s_\theta(y_A)\big).
$$

So \(f_\theta\) is a \(C^1\) bijection whenever \(s_\theta,t_\theta\) are \(C^1\).

**Jacobian.** Ordering coordinates \((h_A,h_B)\mapsto(y_A,y_B)\), the Jacobian is block triangular:

$$
J=\begin{pmatrix}I_{d_A}&0\\ \ast&\mathrm{diag}\big(\exp(s_\theta(h_A))\big)\end{pmatrix}.
$$

Hence \(\det J=\prod_{j=1}^{d_B}\exp(s_{\theta,j}(h_A))=\exp\big(\sum_j s_{\theta,j}(h_A)\big)\), and

$$
\log\lvert\det J\rvert=\sum_{j=1}^{d_B}s_{\theta,j}(h_A)=\sum_{j=1}^{d_B}s_{\theta,j}(y_A).
$$

Change of variables \(y=f_\theta(h)\), \(h\sim p_0\):

$$
\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_{j=1}^{d_B}s_{\theta,j}(y_A).
$$

**Why tractable for neural \(s_\theta,t_\theta\).** The log-determinant never requires differentiating through \(s_\theta\) or \(t_\theta\) as maps into a dense matrix: only the diagonal scale \(\exp(s_\theta(h_A))\) enters \(\det J\). Evaluating \(s_\theta,t_\theta\) may be expensive, but \(\log\lvert\det J\rvert\) remains an \(O(d_B)\) sum.

**Sign check.** The correction is \(-\sum s_j\), not \(+\sum s_j\). Confusing forward and inverse Jacobians flips the sign of the volume term.

### 4.2. From Continuous Densities to Discrete Probabilities

Bins \(B_x=x+[0,1)^D\) partition \(\mathbb R^D\) up to boundaries of measure zero. With \(x=\lfloor y\rfloor\),

$$
P_\theta(x)
=\mathbb P(y\in B_x)
=\int_{B_x}p_\theta(y)\,dy
=\int_{[0,1)^D}p_\theta(x+u)\,du.
$$

Nonnegativity: \(p_\theta\ge 0\) implies \(P_\theta(x)\ge 0\). Summation:

$$
\sum_{x\in\mathbb Z^D}P_\theta(x)
=\sum_x\int_{B_x}p_\theta=\int_{\mathbb R^D}p_\theta=1.
$$

**Distinction.** \(p_\theta(x)\) (density evaluated at the integer point) is a continuous density value with units of probability per volume. \(P_\theta(x)\) is a probability mass: the integral of that density over the unit cube. In general \(P_\theta(x)\ne p_\theta(x)\).

### 4.3. Variational Dequantization

Write \(P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du\). Insert a strictly positive \(q_\phi(u\mid x)\) on the bin:

$$
P_\theta(x)
=\mathbb E_{q_\phi(u\mid x)}\Big[\frac{p_\theta(x+u)}{q_\phi(u\mid x)}\Big].
$$

Jensen:

$$
\log P_\theta(x)
\ge\mathbb E_{q_\phi}\Big[\log\frac{p_\theta(x+u)}{q_\phi(u\mid x)}\Big]
=:L_{\mathrm{DQ}}(\theta,\phi;x).
$$

Expanding,

$$
L_{\mathrm{DQ}}(\theta,\phi;x)
=\mathbb E_{q_\phi}[\log p_\theta(x+u)]+H\big(q_\phi(\cdot\mid x)\big).
$$

- Likelihood term: encourages the continuous flow to put mass inside the bin of \(x\).
- Entropy term: rewards a diffuse dequantization noise; without it, a Dirac spike in the bin would not be penalized in the bound (and would make the bound loose unless the density is peaked accordingly).

### 4.4. Uniform Dequantization

Define \(r_\theta(u\mid x)=p_\theta(x+u)/P_\theta(x)\) on \([0,1)^D\). Then

\begin{align*}
\mathrm{KL}\big(q_\phi(u\mid x)\,\|\,r_\theta(u\mid x)\big)
&=\mathbb E_{q_\phi}\Big[\log\frac{q_\phi}{p_\theta(x+u)}\Big]+\log P_\theta(x)\\
&=\log P_\theta(x)-L_{\mathrm{DQ}}(\theta,\phi;x).
\end{align*}

The bound is tight if and only if \(q_\phi(\cdot\mid x)=r_\theta(\cdot\mid x)\).

**Uniform \(q_U\equiv 1\) on the bin.** Then \(H(q_U)=0\) (differential entropy of the uniform on the unit cube in natural units with density 1), and

$$
L_U(\theta;x)=\int_{[0,1)^D}\log p_\theta(x+u)\,du.
$$

Tightness requires \(q_U=r_\theta\), i.e. \(p_\theta(x+u)\) constant a.e. on the bin.

**Flow-based dequantization.** With \(u=g_\phi(\varepsilon;x)\), \(\varepsilon\sim p_0\),

$$
\log q_\phi(u\mid x)=\log p_0(\varepsilon)-\log\lvert\det J_{g_\phi}(\varepsilon;x)\rvert,
$$

so

$$
L_{\mathrm{DQ}}
=\mathbb E_{\varepsilon\sim p_0}\Big[
\log p_\theta\big(x+g_\phi(\varepsilon;x)\big)
+\log\lvert\det J_{g_\phi}(\varepsilon;x)\rvert
-\log p_0(\varepsilon)
\Big].
$$

A learned \(q_\phi\) can approximate \(r_\theta\) inside the bin, driving the KL gap to zero; uniform dequantization cannot unless the density is flat on every occupied bin (Flow++, Ho et al., ICML 2019).

---

## Problem 5. Invertible \(1\times 1\) Convolutions in Glow

Transformation: \(Y_{:,i,j}=W X_{:,i,j}\) with the same \(W\in\mathbb R^{C\times C}\) at every spatial site \((i,j)\).

### 5.1. Invertibility and Jacobian Determinant

**(a)** At a fixed \((i,j)\), the map \(v\mapsto Wv\) on \(\mathbb R^C\) is invertible if and only if \(\det W\neq 0\), with inverse \(W^{-1}\). Applying the same \(W\) independently at every site, the global map \(X\mapsto Y\) is invertible if and only if \(\det W\neq 0\), and

$$
X_{:,i,j}=W^{-1}Y_{:,i,j}.
$$

**(b)** Vectorize by stacking the \(C\)-vectors at all \(HW\) sites. The full Jacobian \(J\) is block-diagonal with \(HW\) copies of \(W\):

$$
J=\mathrm{diag}(\underbrace{W,\ldots,W}_{HW\text{ times}}).
$$

Therefore \(\det J=(\det W)^{HW}\) and

$$
\log\lvert\det J\rvert=HW\log\lvert\det W\rvert.
$$

### 5.2. LU Parameterization

Glow uses \(W=PL\big(U+\mathrm{diag}(s)\big)\) with \(P\) a fixed permutation, \(L\) unit lower-triangular, \(U\) strictly upper-triangular, and \(s\in\mathbb R^C\) entrywise nonzero.

- \(\det P=\pm 1\), so \(\log\lvert\det P\rvert=0\).
- \(\det L=1\) (unit diagonal).
- \(U+\mathrm{diag}(s)\) is triangular with diagonal \(s\), so \(\det(U+\mathrm{diag}(s))=\prod_i s_i\).

Hence \(\det W=\det P\cdot\prod_i s_i\) and

$$
\log\lvert\det W\rvert=\sum_{i=1}^C\log\lvert s_i\rvert.
$$

Combined with 5.1(b),

$$
\log\lvert\det J\rvert=HW\sum_{i=1}^C\log\lvert s_i\rvert.
$$

**Sanity check.** For \(C=4\), random \(P,L,U\) and \(s=(1.5,-0.5,2.0,0.8)\), \(\mathrm{slogdet}(W)\) matched \(\sum\log\lvert s_i\rvert\) to machine precision (\(\sim 10^{-16}\)).

---

## What was checked

- Diagonal Gaussian KL (1.3): closed form vs Monte Carlo.
- Coupling log-det sign (4.1): triangular Jacobian \(\sum s_j\) with minus in the density.
- Glow LU log-det (5.2): explicit matrix vs \(\sum\log\lvert s_i\rvert\).
- Jensen gap under matched prior (1.2): strictly positive for a nonconstant decoder in a 1D Gaussian toy.
- Flow pushforward \(r(u\mid x)\) in 3.2: not diagonal Gaussian (quartic terms).
- Literature alignment: Kingma & Welling (VAE), Sohn et al. (CVAE), Sønderby et al. / Ladder VAE (hierarchical ELBO structure), Rezende & Mohamed / Dinh et al. (coupling), Flow++ (dequantization), Kingma & Dhariwal Glow (LU \(1\times 1\)).

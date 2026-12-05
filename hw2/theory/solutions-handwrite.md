# DGM 25855 · Deep Generative Models — Homework 2 · handwriting sheet

*Fall 2026 · due Aban 27*

Handwriting sheet for Homework 2 theory. Every part keeps the full correct derivation and the final statement, but drops study-only prose (notation hints, in-words paraphrases, visuals, warm-up examples, why-asides, corner commentary). Use this to copy onto paper; keep the detailed walkthrough open when you want intuition.

## Problem 1. Conditional variational autoencoders

A CVAE has an observed variable $x$, a conditioning variable $u$ and a latent variable $z$, with model $p_\theta(x,z\mid u)=p_\theta(x\mid z,u)\,p_\theta(z\mid u)$. The goal is to maximize $\log p_\theta(x\mid u)$; the posterior $p_\theta(z\mid x,u)$ is intractable, so a variational distribution $q_\phi(z\mid x,u)$ is used. Throughout, $q_\phi(z\mid x,u)>0$ wherever $p_\theta(x,z\mid u)>0$, and all expectations are finite.

### 1.1 Deriving the conditional ELBO

**Question.** Using Jensen's inequality, prove $\log p_\theta(x\mid u)\ge\mathcal{L}(\theta,\phi;x,u):=\mathbb{E}_{q_\phi(z\mid x,u)}\Bigl[\log\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\Bigr]$. Then give a second proof from the definition of $\mathrm{KL}(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid x,u))$: prove $\log p_\theta(x\mid u)=\mathcal{L}+\mathrm{KL}(q_\phi\,\|\,p_\theta(z\mid x,u))$, deduce $\mathcal{L}\le\log p_\theta(x\mid u)$, and prove that equality holds if and only if $q_\phi(z\mid x,u)=p_\theta(z\mid x,u)$ almost everywhere.

**Write.**

1. Rewrite the marginal with an importance weight under $q_\phi>0$: $$\log p_\theta(x\mid u)=\log\mathbb{E}_{q_\phi}\Bigl[\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\Bigr].$$ Jensen for the concave $\log$: $\log\mathbb{E}[Y]\ge\mathbb{E}[\log Y]$ for $Y>0$, so the right-hand side is $\ge\mathcal{L}$.

2. Bayes: $p_\theta(z\mid x,u)=p_\theta(x,z\mid u)/p_\theta(x\mid u)$. Expand $\mathrm{KL}(q_\phi\|p_\theta(z\mid x,u))=\mathbb{E}_{q_\phi}[\log q_\phi-\log p_\theta(x,z\mid u)+\log p_\theta(x\mid u)]$ to get $\mathrm{KL}=\log p_\theta(x\mid u)-\mathcal{L}$.

3. Nonnegativity of KL (Gibbs): on $A=\{q>0\}$, $-\mathrm{KL}(q\|p)=\mathbb{E}_q[\log(p/q)]\le\log\mathbb{E}_q[p/q]=\log\int_A p\le\log 1=0$ (Jensen again, then $\int_A p\le 1$). Hence $\mathrm{KL}\ge 0$ and $\mathcal{L}\le\log p_\theta(x\mid u)$.

4. Equality: $\mathrm{KL}=0$ forces equality in both steps, so $p/q$ is $q$-a.s.\ constant and $\int_A p=1$, which together mean $q=p$ a.e.

**Answer.** $\log p_\theta(x\mid u)=\mathcal{L}+\mathrm{KL}(q_\phi\|p_\theta(z\mid x,u))\ge\mathcal{L}$, equality iff $q_\phi=p_\theta(z\mid x,u)$ a.e.

### 1.2 Decomposing the ELBO

**Question.** Prove $\mathcal{L}=\mathbb{E}_{q_\phi(z\mid x,u)}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid u))$ and explain both terms. If $q_\phi(z\mid x,u)=p_\theta(z\mid u)$, prove the regularization term vanishes and $\log p_\theta(x\mid u)-\mathcal{L}=\log\mathbb{E}_{p_\theta(z\mid u)}[p_\theta(x\mid z,u)]-\mathbb{E}_{p_\theta(z\mid u)}[\log p_\theta(x\mid z,u)]$, strictly positive whenever $p_\theta(x\mid z,u)$ is not constant in $z$. If the decoder ignores $z$, $p_\theta(x\mid z,u)=p_\theta(x\mid u)$, prove $p_\theta(z\mid x,u)=p_\theta(z\mid u)$; show that with $q_\phi=p_\theta(z\mid u)$ both the regularizer and the gap vanish, and relate this to posterior collapse.

**Write.**

1. Factor $p_\theta(x,z\mid u)=p_\theta(x\mid z,u)\,p_\theta(z\mid u)$: $$\log\frac{p_\theta(x,z\mid u)}{q_\phi}=\log p_\theta(x\mid z,u)+\log\frac{p_\theta(z\mid u)}{q_\phi}.$$ Take $\mathbb{E}_{q_\phi}$: $\mathcal{L}=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi\|p_\theta(z\mid u))$.

2. Reconstruction rewards encoder codes that the decoder explains well; the KL (nonnegative by 1.1) pulls $q_\phi$ toward the conditional prior.

3. If $q_\phi=p_\theta(z\mid u)$, the KL term is $0$ and $\mathcal{L}=\mathbb{E}_{p(z\mid u)}[\log p(x\mid z,u)]$. Also $\log p(x\mid u)=\log\mathbb{E}[Y]$ with $Y=p(x\mid z,u)$, so the gap is $\log\mathbb{E}Y-\mathbb{E}\log Y$ (Jensen gap for concave $\log$).

4. Strict concavity of $\log$: the tangent inequality $\log y\le\log\mu+(y-\mu)/\mu$ is equality only at $y=\mu$, so the gap is $>0$ unless $Y$ is a.s.\ constant in $z$.

5. If the decoder ignores $z$, then $p(x\mid z,u)=p(x\mid u)$, hence by Bayes $p(z\mid x,u)=p(z\mid u)$. Setting $q_\phi=$ prior makes both the KL and the gap zero (posterior collapse: $z$ carries no information about $x$).

**Answer.** $\mathcal{L}=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi\|p_\theta(z\mid u))$. Matched prior leaves a Jensen gap unless $p(x\mid z,u)$ is a.s.\ constant in $z$; decoder ignoring $z$ + $q=$ prior gives posterior collapse.

### 1.3 Closed-form KL divergence

**Question.** With $q_\phi(z\mid x,u)=\mathcal{N}(\mu_q,\mathrm{diag}(\sigma_q^2))$ and $p_\theta(z\mid u)=\mathcal{N}(\mu_p,\mathrm{diag}(\sigma_p^2))$ on $\mathbb{R}^d$, derive $\mathrm{KL}(q_\phi\,\|\,p_\theta)$ in closed form, for the general diagonal prior and for $p_\theta(z\mid u)=\mathcal{N}(0,I)$.

**Write.**

1. Diagonal covariances $\Rightarrow$ product densities $q=\prod_j q_j$, $p=\prod_j p_j$. Then $\log(q/p)=\sum_j\log(q_j/p_j)$, so $\mathrm{KL}(q\|p)=\sum_j\mathrm{KL}(q_j\|p_j)$ (no cross terms).

2. 1-D Gaussian KL by expanding $\mathbb{E}_{q_j}[\log q_j-\log p_j]$: with $q_j=\mathcal{N}(m_1,s_1^2)$, $p_j=\mathcal{N}(m_2,s_2^2)$, $$\mathrm{KL}=\log\frac{s_2}{s_1}+\frac{s_1^2+(m_1-m_2)^2}{2s_2^2}-\frac12$$ (use $\mathbb{E}(t-m_1)^2=s_1^2$ and expand $\mathbb{E}(t-m_2)^2$).

3. Sum and rewrite with $\sigma^2$: $$\mathrm{KL}=\frac12\sum_j\Bigl[\log\frac{\sigma_{p,j}^2}{\sigma_{q,j}^2}+\frac{\sigma_{q,j}^2+(\mu_{q,j}-\mu_{p,j})^2}{\sigma_{p,j}^2}-1\Bigr].$$

4. Special case $\mu_p=0$, $\sigma_p=1$: $\frac12\sum_j(\sigma_{q,j}^2+\mu_{q,j}^2-1-\log\sigma_{q,j}^2)$.

**Answer.** $\mathrm{KL}=\frac12\sum_j\bigl[\log(\sigma_{p,j}^2/\sigma_{q,j}^2)+(\sigma_{q,j}^2+(\mu_{q,j}-\mu_{p,j})^2)/\sigma_{p,j}^2-1\bigr]$; for $\mathcal{N}(0,I)$: $\frac12\sum_j(\sigma_{q,j}^2+\mu_{q,j}^2-1-\log\sigma_{q,j}^2)$.

### 1.4 Reparameterization trick

**Question.** Construct a Monte Carlo estimator of the gradient of the reconstruction term with respect to $\phi$ by reparameterization: give the transformation of $\epsilon\sim\mathcal{N}(0,I)$, justify that it produces the right Gaussian, and state the noise-based objective and its chain-rule gradient.

**Write.**

1. Reparameterize: $z=\mu_\phi(x,u)+\sigma_\phi(x,u)\odot\epsilon$ with $\epsilon\sim\mathcal{N}(0,I)$ independent of $\phi$.

2. Why the law is $q_\phi$: each $z_j=\mu_j+\sigma_j\epsilon_j$ with $\epsilon_j\sim\mathcal{N}(0,1)$ independent and $\sigma_j>0$, so $z_j\sim\mathcal{N}(\mu_j,\sigma_j^2)$ independent across $j$.

3. Change of variables for expectations (LOTUS): if $z=g_\phi(\epsilon)$ then $\mathbb{E}_{z\sim q_\phi}[h(z)]=\mathbb{E}_\epsilon[h(g_\phi(\epsilon))]$. With $h=\log p_\theta(x\mid\cdot,u)$ get $R(\phi)=\mathbb{E}_\epsilon[\log p_\theta(x\mid g_\phi(\epsilon),u)]$.

4. Differentiate under the expectation (dominated convergence / local domination): $$\nabla_\phi R=\mathbb{E}_\epsilon\bigl[(\partial\mu/\partial\phi)^\top\nabla_z\ell+(\partial\sigma/\partial\phi)^\top(\epsilon\odot\nabla_z\ell)\bigr],\quad\ell=\log p_\theta(x\mid z,u).$$

5. Monte Carlo: average that gradient over $S$ i.i.d.\ draws of $\epsilon$ — unbiased for $\nabla_\phi R$ because the noise law does not depend on $\phi$.

**Answer.** $z=\mu_\phi+\sigma_\phi\odot\epsilon$, $\epsilon\sim\mathcal{N}(0,I)$, has law $q_\phi$; $R(\phi)=\mathbb{E}_\epsilon[\log p_\theta(x\mid\mu_\phi+\sigma_\phi\odot\epsilon,u)]$ and $\nabla_\phi R=\mathbb{E}_\epsilon[(\partial\mu_\phi/\partial\phi)^\top\nabla_z\ell+(\partial\sigma_\phi/\partial\phi)^\top(\epsilon\odot\nabla_z\ell)]$, estimated without bias by averaging over $S$ noise samples.

## Problem 2. Hierarchical VAEs

Model $p_\theta(x,z_1,z_2)=p_\theta(z_2)\,p_\theta(z_1\mid z_2)\,p_\theta(x\mid z_1)$, so $x\perp\!\!\!\perp z_2\mid z_1$. Variational distribution $q_\phi(z_1,z_2\mid x)=q_\phi(z_2\mid x)\,q_\phi(z_1\mid z_2,x)$. All densities are positive and all expectations finite.

### 2.1 Hierarchical ELBO

**Question.** Starting from $\mathrm{KL}(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x))$, prove $\log p_\theta(x)=L_H(x)+\mathrm{KL}(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x))$ with $L_H(x)=\mathbb{E}_{q_\phi(z_1,z_2\mid x)}\bigl[\log\frac{p_\theta(x,z_1,z_2)}{q_\phi(z_1,z_2\mid x)}\bigr]$, and derive $$\begin{aligned}L_H(x)=\;&\mathbb{E}_{q_\phi(z_1,z_2\mid x)}[\log p_\theta(x\mid z_1)]-\mathrm{KL}(q_\phi(z_2\mid x)\,\|\,p_\theta(z_2))\\&-\mathbb{E}_{q_\phi(z_2\mid x)}\bigl[\mathrm{KL}(q_\phi(z_1\mid z_2,x)\,\|\,p_\theta(z_1\mid z_2))\bigr].\end{aligned}$$ Explain why the last KL is averaged over $q_\phi(z_2\mid x)$.

**Write.**

1. Same ELBO identity as 1.1 with latent $(z_1,z_2)$: Bayes $p(z_1,z_2\mid x)=p(x,z_1,z_2)/p(x)$ gives $\mathrm{KL}(q\|p(\cdot\mid x))=\log p(x)-L_H$ with $L_H=\mathbb{E}_q[\log p(x,z_1,z_2)-\log q]$.

2. Insert the hierarchical factorizations: $$\log\frac{p}{q}=\log p(x\mid z_1)+\log\frac{p(z_2)}{q(z_2\mid x)}+\log\frac{p(z_1\mid z_2)}{q(z_1\mid z_2,x)}.$$

3. The middle term depends only on $z_2$; integrating out $z_1$ under $q$ leaves $-\mathrm{KL}(q(z_2\mid x)\|p(z_2))$.

4. Tower / Fubini: $\mathbb{E}_q[h(z_1,z_2)]=\mathbb{E}_{q(z_2\mid x)}\bigl[\mathbb{E}_{q(z_1\mid z_2,x)}[h]\bigr]$. For $h=\log(p(z_1\mid z_2)/q(z_1\mid z_2,x))$ the inner expectation is $-\mathrm{KL}(q(z_1\mid z_2,x)\|p(z_1\mid z_2))$, hence an outer average over $q(z_2\mid x)$.

5. Collecting terms: $L_H=\mathbb{E}_q[\log p(x\mid z_1)]-\mathrm{KL}(q(z_2\mid x)\|p(z_2))-\mathbb{E}_{q(z_2\mid x)}[\mathrm{KL}(q(z_1\mid z_2,x)\|p(z_1\mid z_2))]$.

**Answer.** $\log p_\theta(x)-L_H(x)=\mathrm{KL}(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x))$, and $L_H=\mathbb{E}_q[\log p_\theta(x\mid z_1)]-\mathrm{KL}(q_\phi(z_2\mid x)\,\|\,p_\theta(z_2))-\mathbb{E}_{q_\phi(z_2\mid x)}[\mathrm{KL}(q_\phi(z_1\mid z_2,x)\,\|\,p_\theta(z_1\mid z_2))]$; the last KL depends on $z_2$, which is random under the encoder.

### 2.2 Marginal priors

**Question.** Prove $L_H(x)=L_M(x)-\mathbb{E}_{q_\phi(z_1\mid x)}\bigl[\mathrm{KL}(q_\phi(z_2\mid z_1,x)\,\|\,p_\theta(z_2\mid z_1))\bigr]$ with $L_M(x)=\mathbb{E}_{q_\phi(z_1\mid x)}[\log p_\theta(x\mid z_1)]-\mathrm{KL}(q_\phi(z_1\mid x)\,\|\,p_\theta(z_1))$. Prove $L_H\le L_M$, find the necessary and sufficient condition for equality, and, for fixed $q_\phi(z_1\mid x)$, the $q(z_2\mid z_1,x)$ that maximizes $L_H$. For an arbitrary $r(z_2\mid z_1)$ prove $\log p_\theta(z_1)=\mathbb{E}_r[\log p_\theta(z_1\mid z_2)]-\mathrm{KL}(r\,\|\,p_\theta(z_2))+\mathrm{KL}(r\,\|\,p_\theta(z_2\mid z_1))$, hence the variational representation $\log p_\theta(z_1)=\sup_r\{\mathbb{E}_r[\log p_\theta(z_1\mid z_2)]-\mathrm{KL}(r\,\|\,p_\theta(z_2))\}$, and determine when the supremum is attained.

**Write.**

1. Reverse factorization $q(z_1,z_2\mid x)=q(z_1\mid x)\,q(z_2\mid z_1,x)$. Marginal ELBO treating only $z_1$ as latent: $L_M=\mathbb{E}_{q(z_1\mid x)}[\log p(x,z_1)-\log q(z_1\mid x)]$ with prior $p(z_1)=\int p(z_1\mid z_2)p(z_2)\,dz_2$.

2. Expand $L_H$ with that reverse factorization and subtract $L_M$: the difference is exactly $\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]$.

3. KL $\ge 0$ by the Gibbs argument in 1.1, so $L_H=L_M-\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(\cdots)]\le L_M$, with equality iff $q(z_2\mid z_1,x)=p(z_2\mid z_1)$ a.e.

**Answer.** $L_H(x)=L_M(x)-\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]\le L_M(x)$.

## Problem 3. Flow-based priors in VAEs

Prior defined by an invertible flow: $u\sim p_0(u)=\mathcal{N}(u;0,I_d)$, $z=f_\psi(u)$, $x\sim p_\theta(x\mid z)$. The map $f_\psi$ and its inverse are continuously differentiable with nonsingular Jacobians. $p_\psi(z)$ is the induced prior and $q_\phi(z\mid x)$ the variational posterior. All expressions are finite.

### 3.1 Flow prior and ELBO

**Question.** Using change of variables, derive the ELBO for the flow prior and show $L_{\theta,\psi}(x)=\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\,\|\,p_\psi(z))$ with $\mathrm{KL}(q_\phi\,\|\,p_\psi)=\mathbb{E}_{q_\phi(z\mid x)}\bigl[\log q_\phi(z\mid x)-\log p_0(f_\psi^{-1}(z))+\log|\det J_{f_\psi}(f_\psi^{-1}(z))|\bigr]$.

**Write.**

1. Base $u\sim p_0=\mathcal{N}(0,I)$, $z=f_\psi(u)$ invertible $C^1$. Change of variables for densities: if $z=f(u)$ then $$p_\psi(z)=p_0(f^{-1}(z))\,\bigl|\det\tfrac{\partial f^{-1}}{\partial z}\bigr|$$ (absolute Jacobian accounts for volume distortion).

2. ELBO of 1.2 with this prior: $L_{\theta,\psi}(x)=\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\|p_\psi(z))$.

3. Expand the KL using the change-of-variables formula for $p_\psi$ to get an objective written in terms of $f_\psi^{-1}$ and $\log|\det|$.

**Answer.** $p_\psi(z)=p_0(f_\psi^{-1}(z))|\det J_{f^{-1}}(z)|$; $L=\mathbb{E}_{q}[\log p_\theta(x\mid z)]-\mathrm{KL}(q\|p_\psi)$.

### 3.2 Equivalent models

**Question.** With prior $p_0(u)$ and decoder $\tilde p_{\theta,\psi}(x\mid u)=p_\theta(x\mid f_\psi(u))$, prove $p_{\theta,\psi}(x)=\int p_\theta(x\mid f_\psi(u))\,p_0(u)\,du$. For $z\sim q_\phi(z\mid x)$ and $u=f_\psi^{-1}(z)$, derive $r_{\phi,\psi}(u\mid x)=q_\phi(f_\psi(u)\mid x)\,|\det J_{f_\psi}(u)|$, prove $\mathrm{KL}(q_\phi(z\mid x)\,\|\,p_\psi(z))=\mathrm{KL}(r_{\phi,\psi}(u\mid x)\,\|\,p_0(u))$, and show the two ELBOs are equal. Then for $f(u_1,u_2)=(u_1,u_2+u_1^2)$ and $q(z\mid x)=\mathcal{N}(z;0,I_2)$, find $r(u\mid x)$, prove it is not a diagonal Gaussian, and explain why equivalence of ELBO optimization can break down under a diagonal-Gaussian restriction.

**Write.**

1. Warped decoder $\tilde p(x\mid u)=p_\theta(x\mid f_\psi(u))$ with prior $p_0(u)$: $p(x)=\int p_\theta(x\mid f_\psi(u))\,p_0(u)\,du$.

2. Substitute $z=f_\psi(u)$ and use $|\det|$ cancellation from the change of variables: same integral as $\int p_\theta(x\mid z)p_\psi(z)\,dz$ (identical marginals).

3. Pushforward of the encoder: $z\sim q_\phi(z\mid x)$, $u=f_\psi^{-1}(z)$ has density $q_u(u\mid x)=q_\phi(f_\psi(u)\mid x)\,|\det J_f(u)|$ (again change of variables).

4. With that pushed $q_u$, the ELBO written in $u$-coordinates matches the $z$-flow ELBO term by term.

5. Caveat: a diagonal-Gaussian family for $q_\phi(z\mid x)$ is not generally closed under a nonlinear $f_\psi^{-1}$, so restricting to Gaussians in $u$-space need not recover the same variational optimum.

**Answer.** Flow-in-prior and flow-in-decoder induce the same $p(x)$. Equivalence of ELBOs requires pushing $q$ through $f_\psi^{-1}$; a fixed diagonal-Gaussian family in one space need not match the other.

## Problem 4. Normalizing flows and dequantization

Flows model continuous densities with invertible maps; images are discrete. Following Flow++, discrete data are modelled through dequantization. Throughout, $p_\theta$ is a density on $\mathbb{R}^D$, $x\in\mathbb{Z}^D$, and $B_x=x+[0,1)^D$.

### 4.1 Affine coupling layers

**Question.** For $h=(h_A,h_B)$ with $d_A+d_B=D$, $f_\theta$ is $y_A=h_A$, $y_B=h_B\odot\exp(s_\theta(h_A))+t_\theta(h_A)$, with $s_\theta,t_\theta:\mathbb{R}^{d_A}\to\mathbb{R}^{d_B}$ differentiable. With $h\sim p_0$ and $y=f_\theta(h)\sim p_\theta$, prove $f_\theta$ is invertible and $\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_{j=1}^{d_B}s_{\theta,j}(y_A)$. Give the inverse and explain why the determinant stays tractable for neural-network $s_\theta,t_\theta$.

**Write.**

1. Inverse: $y_A=h_A$ forces $h_A=y_A$; then $y_B=h_B\odot e^{s_\theta(y_A)}+t_\theta(y_A)$ with $e^{s_j}>0$ solves uniquely as $h_B=(y_B-t_\theta(y_A))\odot e^{-s_\theta(y_A)}$.

2. Jacobian is block lower-triangular: $J=\begin{pmatrix}I&0\\ *&\mathrm{diag}(e^{s_\theta(h_A)})\end{pmatrix}$. For block-triangular matrices $\det J=\det(I)\cdot\prod_j e^{s_j}=\exp(\sum_j s_{\theta,j}(h_A))$.

3. Change of variables: $\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_j s_{\theta,j}(y_A)$.

4. Cost is $O(d_B)$ plus one $s_\theta$ eval for any nets $s_\theta,t_\theta$. Alternate partitions across layers so every coordinate is eventually transformed.

**Answer.** $f_\theta^{-1}(y)=(y_A,(y_B-t_\theta(y_A))\odot e^{-s_\theta(y_A)})$, $\det J_{f_\theta}=\exp(\sum_js_{\theta,j}(h_A))$, $\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_{j}s_{\theta,j}(y_A)$; tractable because the Jacobian is triangular, for any networks $s_\theta,t_\theta$.

### 4.2 From continuous densities to discrete probabilities

**Question.** With $y\sim p_\theta$ and $x=\lfloor y\rfloor$ elementwise, prove $P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du$, prove that $P_\theta$ is a probability mass function on $\mathbb{Z}^D$, and explain the difference between the density $p_\theta(x)$ and the mass $P_\theta(x)$.

**Write.**

1. $\lfloor y_i\rfloor=x_i$ iff $x_i\le y_i<x_i+1$, so $\{\lfloor y\rfloor=x\}=B_x=x+[0,1)^D$ and $P_\theta(x)=\int_{B_x}p_\theta(y)\,dy$.

2. Translate $y=x+u$ (Jacobian determinant $1$): $P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du$.

3. Bins are pairwise disjoint and cover $\mathbb{R}^D$, so $\sum_x P_\theta(x)=\int_{\mathbb{R}^D}p_\theta=1$. With $P_\theta\ge 0$ this is a pmf on $\mathbb{Z}^D$.

4. $p_\theta(x)$ is a density value at a point (can exceed $1$; point mass is $0$). $P_\theta(x)$ is the probability of the whole unit cube around $x$.

**Answer.** $P_\theta(x)=\Pr(y\in B_x)=\int_{[0,1)^D}p_\theta(x+u)\,du\ge 0$, and $\sum_xP_\theta(x)=\int_{\mathbb{R}^D}p_\theta=1$ because the bins partition $\mathbb{R}^D$. $p_\theta(x)$ is a density value (can exceed $1$); $P_\theta(x)$ is the probability of a bin.

### 4.3 Variational dequantization

**Question.** With $q_\phi(u\mid x)$ supported on $[0,1)^D$, positive a.e. there, prove by importance sampling and Jensen that $\log P_\theta(x)\ge L_{DQ}(\theta,\phi;x)=\mathbb{E}_{q_\phi(u\mid x)}\bigl[\log\frac{p_\theta(x+u)}{q_\phi(u\mid x)}\bigr]$. With $H(q_\phi(\cdot\mid x))=-\mathbb{E}_{q_\phi}[\log q_\phi(u\mid x)]$, prove $L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$ and identify the roles of the two terms.

**Write.**

1. Importance sampling: since $q_\phi>0$ a.e.\ on the cube, $$P_\theta(x)=\int q_\phi\cdot\frac{p_\theta(x+u)}{q_\phi}\,du=\mathbb{E}_{q_\phi}\Bigl[\frac{p_\theta(x+u)}{q_\phi(u\mid x)}\Bigr].$$

2. Jensen for concave $\log$: $\log\mathbb{E}[W]\ge\mathbb{E}[\log W]$ with $W=p_\theta(x+u)/q_\phi>0$, hence $\log P_\theta(x)\ge L_{DQ}$.

3. Split: $L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]-\mathbb{E}_{q_\phi}[\log q_\phi]=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$.

**Answer.** $\log P_\theta(x)\ge L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$.

### 4.4 Uniform and flow dequantization

**Question.** With $r_\theta(u\mid x)=p_\theta(x+u)/P_\theta(x)$ on $[0,1)^D$ ($P_\theta(x)>0$), prove $\log P_\theta(x)-L_{DQ}=\mathrm{KL}(q_\phi(u\mid x)\,\|\,r_\theta(u\mid x))$ and find the $q_\phi$ that makes the bound tight. For uniform $q_U$, show $L_U(\theta;x)=\int_{[0,1)^D}\log p_\theta(x+u)\,du$ and prove the bound is tight iff $p_\theta(x+u)$ is constant a.e. in the bin. For a flow $u=g_\phi(\epsilon;x)$, $\epsilon\sim p_0$, with $g_\phi(\cdot;x):\mathbb{R}^D\to(0,1)^D$ a diffeomorphism, show $L_{DQ}=\mathbb{E}_{\epsilon\sim p_0}\bigl[\log p_\theta(x+g_\phi(\epsilon;x))+\log|\det J_{g_\phi}(\epsilon;x)|-\log p_0(\epsilon)\bigr]$ and explain why a learned flow can give a tighter bound than uniform dequantization.

**Write.**

1. Define $r_\theta(u\mid x)=p_\theta(x+u)/P_\theta(x)$ on the bin (a density by 4.2). Substitute into $L_{DQ}$: $\log P_\theta-L_{DQ}=\mathrm{KL}(q_\phi\|r_\theta)$ (same algebra as the ELBO gap in 1.1). Tight iff $q_\phi=r_\theta$ a.e.

2. Uniform $q_U\equiv 1$ on the cube: $H(q_U)=0$, so $L_U=\int_{[0,1)^D}\log p_\theta(x+u)\,du$. Gap vanishes iff $r_\theta\equiv 1$, i.e.\ $p_\theta(x+\cdot)$ a.e.\ constant on the bin.

3. Flow dequantizer $u=g_\phi(\epsilon;x)$, $\epsilon\sim p_0$: change of variables gives $q_\phi(u\mid x)=p_0(\epsilon)/|\det J_{g_\phi}|$, and LOTUS yields $L_{DQ}=\mathbb{E}_{p_0}[\log p_\theta(x+g_\phi)+\log|\det J_{g_\phi}|-\log p_0]$, which can match a non-uniform $r_\theta$.

**Answer.** $\log P_\theta(x)-L_{DQ}=\mathrm{KL}(q_\phi\,\|\,r_\theta)$, tight iff $q_\phi=r_\theta=p_\theta(x+u)/P_\theta(x)$ a.e. Uniform: $L_U=\int_{[0,1)^D}\log p_\theta(x+u)\,du$, tight iff $p_\theta(x+\cdot)$ is a.e. constant on the bin. Flow: $L_{DQ}=\mathbb{E}_{p_0}[\log p_\theta(x+g_\phi(\epsilon;x))+\log|\det J_{g_\phi}(\epsilon;x)|-\log p_0(\epsilon)]$, which can approach $r_\theta$ and so close more of the gap.

## Problem 5. Invertible $1\times 1$ convolutions in Glow

For $X\in\mathbb{R}^{C\times H\times W}$, the map is $Y_{:,i,j}=W X_{:,i,j}$ with the same $W\in\mathbb{R}^{C\times C}$ at every spatial location $(i,j)$.

### 5.1 Invertibility and Jacobian determinant

**Question.** (a) Prove that the transformation is invertible if and only if $\det W\neq 0$, with inverse $X_{:,i,j}=W^{-1}Y_{:,i,j}$. (b) Derive the Jacobian $J$ of the full transformation and prove $\log|\det J|=HW\log|\det W|$.

**Write.**

1. If $\det W\neq 0$: set $G(Y)_{:,i,j}=W^{-1}Y_{:,i,j}$. Then $G\circ F=F\circ G=\mathrm{id}$ sitewise, so $F$ is bijective with that inverse.

2. If $\det W=0$: pick $v\neq 0$ with $Wv=0$, put $v$ in one pixel and zeros elsewhere. Then $F(X^\star)=0=F(0)$ with $X^\star\neq 0$, so $F$ is not injective.

3. Linearity: $Y_{c,i,j}=\sum_{c'}W_{cc'}X_{c',i,j}$, hence $\partial Y_{c,i,j}/\partial X_{c',i',j'}=W_{cc'}\delta_{ii'}\delta_{jj'}$.

4. Pixel-major ordering: $J=\mathrm{blockdiag}(W,\dots,W)=I_{HW}\otimes W$. For block-diagonal matrices $\det$ multiplies, so $\det J=(\det W)^{HW}$ and $\log|\det J|=HW\log|\det W|$. Channel-major gives $W\otimes I_{HW}$, same $|\det|$ (permutation-similar).

**Answer.** (a) Invertible iff $\det W\neq 0$, with $X_{:,i,j}=W^{-1}Y_{:,i,j}$. (b) $\partial Y_{c,i,j}/\partial X_{c',i',j'}=W_{cc'}\delta_{ii'}\delta_{jj'}$, so $J=I_{HW}\otimes W$ (pixel-major), $\det J=(\det W)^{HW}$, and $\log|\det J|=HW\log|\det W|$ for any ordering of the coordinates.

### 5.2 LU parameterization

**Question.** With $W=PL(U+\mathrm{diag}(s))$, $P$ a fixed permutation, $L$ unit lower triangular, $U$ strictly upper triangular and $s\in\mathbb{R}^C$ with nonzero entries, prove $\log|\det W|=\sum_{i=1}^C\log|s_i|$, and hence $\log|\det J|=HW\sum_{i=1}^C\log|s_i|$.

**Write.**

1. Triangular determinant: expand along the first row/column inductively to get $\det T=\prod_i T_{ii}$. Unit lower $L$ has diagonal $1$, so $\det L=1$. Matrix $U+\mathrm{diag}(s)$ is upper triangular with diagonal $s$, so $\det=\prod_i s_i$.

2. Permutation matrix: each row swap flips the sign of $\det$, so $\det P=\mathrm{sgn}(\pi)=\pm 1$ and $|\det P|=1$.

3. Multiplicativity $\det(ABC)=\det A\det B\det C$: $\det W=\det P\cdot\det L\cdot\prod_i s_i$. With all $s_i\neq 0$, $\log|\det W|=\sum_i\log|s_i|$.

4. Combine with 5.1: $\log|\det J|=HW\sum_i\log|s_i|$.

**Answer.** $\det P=\pm1$, $\det L=1$, $\det(U+\mathrm{diag}(s))=\prod_is_i$, hence $\log|\det W|=\sum_{i=1}^C\log|s_i|$ and $\log|\det J|=HW\sum_{i=1}^C\log|s_i|$.

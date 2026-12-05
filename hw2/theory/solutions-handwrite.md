# DGM 25855 · Deep Generative Models — Homework 2 · handwriting sheet

*Fall 2026 · due Aban 27*

Handwriting sheet for Homework 2 theory. Every part keeps the full correct derivation and the final statement, but drops study-only prose (notation hints, in-words paraphrases, visuals, warm-up examples, why-asides, corner commentary). Use this to copy onto paper; keep the detailed walkthrough open when you want intuition.

## Problem 1. Conditional variational autoencoders

A CVAE has an observed variable $x$, a conditioning variable $u$ and a latent variable $z$, with model $p_\theta(x,z\mid u)=p_\theta(x\mid z,u)\,p_\theta(z\mid u)$. The goal is to maximize $\log p_\theta(x\mid u)$; the posterior $p_\theta(z\mid x,u)$ is intractable, so a variational distribution $q_\phi(z\mid x,u)$ is used. Throughout, $q_\phi(z\mid x,u)>0$ wherever $p_\theta(x,z\mid u)>0$, and all expectations are finite.

### 1.1 Deriving the conditional ELBO

**Question.** Using Jensen's inequality, prove $\log p_\theta(x\mid u)\ge\mathcal{L}(\theta,\phi;x,u):=\mathbb{E}_{q_\phi(z\mid x,u)}\Bigl[\log\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\Bigr]$. Then give a second proof from the definition of $\mathrm{KL}(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid x,u))$: prove $\log p_\theta(x\mid u)=\mathcal{L}+\mathrm{KL}(q_\phi\,\|\,p_\theta(z\mid x,u))$, deduce $\mathcal{L}\le\log p_\theta(x\mid u)$, and prove that equality holds if and only if $q_\phi(z\mid x,u)=p_\theta(z\mid x,u)$ almost everywhere.

**Write.**

1. Jensen. $\log p_\theta(x\mid u)=\log\mathbb{E}_{q_\phi}\bigl[p_\theta(x,z\mid u)/q_\phi(z\mid x,u)\bigr]\ge\mathbb{E}_{q_\phi}\bigl[\log(p_\theta(x,z\mid u)/q_\phi)\bigr]=\mathcal{L}$ (log concave).

2. KL identity. With $p_\theta(z\mid x,u)=p_\theta(x,z\mid u)/p_\theta(x\mid u)$: $$\mathrm{KL}(q_\phi\|p_\theta(z\mid x,u))=\log p_\theta(x\mid u)-\mathcal{L}.$$

3. Gibbs. $-\mathrm{KL}(q\|p)=\mathbb{E}_q[\log(p/q)]\le\log\mathbb{E}_q[p/q]=\log\int_A p\le 0$, so $\mathrm{KL}\ge 0$.

4. Equality. $\mathrm{KL}=0$ iff $q=p$ $q$-a.e.\ (strict concavity of $\log$ in Jensen).

**Answer.** $\log p_\theta(x\mid u)=\mathcal{L}+\mathrm{KL}(q_\phi\|p_\theta(z\mid x,u))\ge\mathcal{L}$, equality iff $q_\phi=p_\theta(z\mid x,u)$ a.e.

### 1.2 Decomposing the ELBO

**Question.** Prove $\mathcal{L}=\mathbb{E}_{q_\phi(z\mid x,u)}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid u))$ and explain both terms. If $q_\phi(z\mid x,u)=p_\theta(z\mid u)$, prove the regularization term vanishes and $\log p_\theta(x\mid u)-\mathcal{L}=\log\mathbb{E}_{p_\theta(z\mid u)}[p_\theta(x\mid z,u)]-\mathbb{E}_{p_\theta(z\mid u)}[\log p_\theta(x\mid z,u)]$, strictly positive whenever $p_\theta(x\mid z,u)$ is not constant in $z$. If the decoder ignores $z$, $p_\theta(x\mid z,u)=p_\theta(x\mid u)$, prove $p_\theta(z\mid x,u)=p_\theta(z\mid u)$; show that with $q_\phi=p_\theta(z\mid u)$ both the regularizer and the gap vanish, and relate this to posterior collapse.

**Write.**

1. Split: $\log(p_\theta(x,z\mid u)/q_\phi)=\log p_\theta(x\mid z,u)+\log(p_\theta(z\mid u)/q_\phi)$. Take $\mathbb{E}_{q_\phi}$: $$\mathcal{L}=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi\|p_\theta(z\mid u)).$$

2. Roles: reconstruction = expected decoder log-likelihood under encoder codes; KL = pull toward conditional prior ($\ge 0$).

3. Matched prior $q_\phi=p_\theta(z\mid u)$: KL term $=0$, $\mathcal{L}=\mathbb{E}_{p(z\mid u)}[\log p(x\mid z,u)]$, and $\log p(x\mid u)-\mathcal{L}=\log\mathbb{E}Y-\mathbb{E}\log Y$ with $Y=p(x\mid z,u)$ (Jensen gap).

4. Gap $>0$ unless $Y$ a.s.\ constant in $z$ (strict concavity of $\log$).

5. Decoder ignores $z$: $p(x\mid z,u)=p(x\mid u)\Rightarrow p(z\mid x,u)=p(z\mid u)$. With $q_\phi=$ prior, both KL and gap vanish (posterior collapse).

**Answer.** $\mathcal{L}=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi\|p_\theta(z\mid u))$. Matched prior leaves a Jensen gap unless $p(x\mid z,u)$ is a.s.\ constant in $z$; decoder ignoring $z$ + $q=$ prior gives posterior collapse.

### 1.3 Closed-form KL divergence

**Question.** With $q_\phi(z\mid x,u)=\mathcal{N}(\mu_q,\mathrm{diag}(\sigma_q^2))$ and $p_\theta(z\mid u)=\mathcal{N}(\mu_p,\mathrm{diag}(\sigma_p^2))$ on $\mathbb{R}^d$, derive $\mathrm{KL}(q_\phi\,\|\,p_\theta)$ in closed form, for the general diagonal prior and for $p_\theta(z\mid u)=\mathcal{N}(0,I)$.

**Write.**

1. Diagonal Gaussians factor: $\mathrm{KL}(q\|p)=\sum_{j=1}^d\mathrm{KL}(q_j\|p_j)$.

2. 1-D: for $\mathcal{N}(m_1,s_1^2)$ vs $\mathcal{N}(m_2,s_2^2)$, $$\mathrm{KL}=\log\frac{s_2}{s_1}+\frac{s_1^2+(m_1-m_2)^2}{2s_2^2}-\frac12.$$

3. Sum / rewrite: $$\mathrm{KL}=\frac12\sum_j\Bigl[\log\frac{\sigma_{p,j}^2}{\sigma_{q,j}^2}+\frac{\sigma_{q,j}^2+(\mu_{q,j}-\mu_{p,j})^2}{\sigma_{p,j}^2}-1\Bigr].$$

4. Prior $\mathcal{N}(0,I)$: $\frac12\sum_j(\sigma_{q,j}^2+\mu_{q,j}^2-1-\log\sigma_{q,j}^2)$.

**Answer.** $\mathrm{KL}=\frac12\sum_j\bigl[\log(\sigma_{p,j}^2/\sigma_{q,j}^2)+(\sigma_{q,j}^2+(\mu_{q,j}-\mu_{p,j})^2)/\sigma_{p,j}^2-1\bigr]$; for $\mathcal{N}(0,I)$: $\frac12\sum_j(\sigma_{q,j}^2+\mu_{q,j}^2-1-\log\sigma_{q,j}^2)$.

### 1.4 Reparameterization trick

**Question.** Construct a Monte Carlo estimator of the gradient of the reconstruction term with respect to $\phi$ by reparameterization: give the transformation of $\epsilon\sim\mathcal{N}(0,I)$, justify that it produces the right Gaussian, and state the noise-based objective and its chain-rule gradient.

**Write.**

1. $z=\mu_\phi(x,u)+\sigma_\phi(x,u)\odot\epsilon$, $\epsilon\sim\mathcal{N}(0,I)$.

2. Law: each $z_j=\mu_j+\sigma_j\epsilon_j\sim\mathcal{N}(\mu_j,\sigma_j^2)$ independent $\Rightarrow z\sim q_\phi$.

3. LOTUS: $R(\phi)=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]=\mathbb{E}_\epsilon[\log p_\theta(x\mid g_\phi(\epsilon),u)]$.

4. $\nabla_\phi R=\mathbb{E}_\epsilon\bigl[(\partial\mu/\partial\phi)^\top\nabla_z\ell+(\partial\sigma/\partial\phi)^\top(\epsilon\odot\nabla_z\ell)\bigr]$, $\ell=\log p_\theta(x\mid z,u)$.

5. MC: average that expression over $S$ i.i.d.\ $\epsilon^{(s)}$ (unbiased).

**Answer.** $z=\mu_\phi+\sigma_\phi\odot\epsilon$, $\epsilon\sim\mathcal{N}(0,I)$, has law $q_\phi$; $R(\phi)=\mathbb{E}_\epsilon[\log p_\theta(x\mid\mu_\phi+\sigma_\phi\odot\epsilon,u)]$ and $\nabla_\phi R=\mathbb{E}_\epsilon[(\partial\mu_\phi/\partial\phi)^\top\nabla_z\ell+(\partial\sigma_\phi/\partial\phi)^\top(\epsilon\odot\nabla_z\ell)]$, estimated without bias by averaging over $S$ noise samples.

## Problem 2. Hierarchical VAEs

Model $p_\theta(x,z_1,z_2)=p_\theta(z_2)\,p_\theta(z_1\mid z_2)\,p_\theta(x\mid z_1)$, so $x\perp\!\!\!\perp z_2\mid z_1$. Variational distribution $q_\phi(z_1,z_2\mid x)=q_\phi(z_2\mid x)\,q_\phi(z_1\mid z_2,x)$. All densities are positive and all expectations finite.

### 2.1 Hierarchical ELBO

**Question.** Starting from $\mathrm{KL}(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x))$, prove $\log p_\theta(x)=L_H(x)+\mathrm{KL}(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x))$ with $L_H(x)=\mathbb{E}_{q_\phi(z_1,z_2\mid x)}\bigl[\log\frac{p_\theta(x,z_1,z_2)}{q_\phi(z_1,z_2\mid x)}\bigr]$, and derive $$\begin{aligned}L_H(x)=\;&\mathbb{E}_{q_\phi(z_1,z_2\mid x)}[\log p_\theta(x\mid z_1)]-\mathrm{KL}(q_\phi(z_2\mid x)\,\|\,p_\theta(z_2))\\&-\mathbb{E}_{q_\phi(z_2\mid x)}\bigl[\mathrm{KL}(q_\phi(z_1\mid z_2,x)\,\|\,p_\theta(z_1\mid z_2))\bigr].\end{aligned}$$ Explain why the last KL is averaged over $q_\phi(z_2\mid x)$.

**Write.**

1. Identity: $\mathrm{KL}(q(z_1,z_2\mid x)\|p(z_1,z_2\mid x))=\log p(x)-L_H(x)$ with $L_H=\mathbb{E}_q[\log p(x,z_1,z_2)-\log q]$.

2. Factor: $\log(p/q)=\log p(x\mid z_1)+\log(p(z_2)/q(z_2\mid x))+\log(p(z_1\mid z_2)/q(z_1\mid z_2,x))$.

3. $\mathbb{E}_q[\log(p(z_2)/q(z_2\mid x))]=-\mathrm{KL}(q(z_2\mid x)\|p(z_2))$.

4. Tower: $\mathbb{E}_q[\log(p(z_1\mid z_2)/q(z_1\mid z_2,x))]=-\mathbb{E}_{q(z_2\mid x)}[\mathrm{KL}(q(z_1\mid z_2,x)\|p(z_1\mid z_2))]$.

5. Hence $L_H=\mathbb{E}_q[\log p(x\mid z_1)]-\mathrm{KL}(q(z_2\mid x)\|p(z_2))-\mathbb{E}_{q(z_2\mid x)}[\mathrm{KL}(q(z_1\mid z_2,x)\|p(z_1\mid z_2))]$.

**Answer.** $\log p_\theta(x)-L_H(x)=\mathrm{KL}(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x))$, and $L_H=\mathbb{E}_q[\log p_\theta(x\mid z_1)]-\mathrm{KL}(q_\phi(z_2\mid x)\,\|\,p_\theta(z_2))-\mathbb{E}_{q_\phi(z_2\mid x)}[\mathrm{KL}(q_\phi(z_1\mid z_2,x)\,\|\,p_\theta(z_1\mid z_2))]$; the last KL depends on $z_2$, which is random under the encoder.

### 2.2 Marginal priors

**Question.** Prove $L_H(x)=L_M(x)-\mathbb{E}_{q_\phi(z_1\mid x)}\bigl[\mathrm{KL}(q_\phi(z_2\mid z_1,x)\,\|\,p_\theta(z_2\mid z_1))\bigr]$ with $L_M(x)=\mathbb{E}_{q_\phi(z_1\mid x)}[\log p_\theta(x\mid z_1)]-\mathrm{KL}(q_\phi(z_1\mid x)\,\|\,p_\theta(z_1))$. Prove $L_H\le L_M$, find the necessary and sufficient condition for equality, and, for fixed $q_\phi(z_1\mid x)$, the $q(z_2\mid z_1,x)$ that maximizes $L_H$. For an arbitrary $r(z_2\mid z_1)$ prove $\log p_\theta(z_1)=\mathbb{E}_r[\log p_\theta(z_1\mid z_2)]-\mathrm{KL}(r\,\|\,p_\theta(z_2))+\mathrm{KL}(r\,\|\,p_\theta(z_2\mid z_1))$, hence the variational representation $\log p_\theta(z_1)=\sup_r\{\mathbb{E}_r[\log p_\theta(z_1\mid z_2)]-\mathrm{KL}(r\,\|\,p_\theta(z_2))\}$, and determine when the supremum is attained.

**Write.**

1. Rewrite $q(z_1,z_2\mid x)=q(z_1\mid x)\,q(z_2\mid z_1,x)$. Marginal ELBO $L_M=\mathbb{E}_{q(z_1\mid x)}[\log p(x,z_1)-\log q(z_1\mid x)]$ with prior $p(z_1)=\int p(z_1\mid z_2)p(z_2)\,dz_2$.

2. Expand $L_H$ with the reverse factorization and compare to $L_M$.

3. Difference is $\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]\ge 0$.

4. Thus $L_H=L_M-\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]\le L_M$, equality iff $q(z_2\mid z_1,x)=p(z_2\mid z_1)$ a.e.

**Answer.** $L_H(x)=L_M(x)-\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]\le L_M(x)$.

## Problem 3. Flow-based priors in VAEs

Prior defined by an invertible flow: $u\sim p_0(u)=\mathcal{N}(u;0,I_d)$, $z=f_\psi(u)$, $x\sim p_\theta(x\mid z)$. The map $f_\psi$ and its inverse are continuously differentiable with nonsingular Jacobians. $p_\psi(z)$ is the induced prior and $q_\phi(z\mid x)$ the variational posterior. All expressions are finite.

### 3.1 Flow prior and ELBO

**Question.** Using change of variables, derive the ELBO for the flow prior and show $L_{\theta,\psi}(x)=\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\,\|\,p_\psi(z))$ with $\mathrm{KL}(q_\phi\,\|\,p_\psi)=\mathbb{E}_{q_\phi(z\mid x)}\bigl[\log q_\phi(z\mid x)-\log p_0(f_\psi^{-1}(z))+\log|\det J_{f_\psi}(f_\psi^{-1}(z))|\bigr]$.

**Write.**

1. Flow prior: $u\sim p_0=\mathcal{N}(0,I)$, $z=f_\psi(u)$. Change of variables: $p_\psi(z)=p_0(f_\psi^{-1}(z))\,|\det\partial f_\psi^{-1}/\partial z|$.

2. ELBO as in 1.2 with prior $p_\psi$: $L_{\theta,\psi}(x)=\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\|p_\psi(z))$.

3. Expand KL with change of variables to get an explicit objective in $(f_\psi^{-1},|\det|)$.

**Answer.** $p_\psi(z)=p_0(f_\psi^{-1}(z))|\det J_{f^{-1}}(z)|$; $L=\mathbb{E}_{q}[\log p_\theta(x\mid z)]-\mathrm{KL}(q\|p_\psi)$.

### 3.2 Equivalent models

**Question.** With prior $p_0(u)$ and decoder $\tilde p_{\theta,\psi}(x\mid u)=p_\theta(x\mid f_\psi(u))$, prove $p_{\theta,\psi}(x)=\int p_\theta(x\mid f_\psi(u))\,p_0(u)\,du$. For $z\sim q_\phi(z\mid x)$ and $u=f_\psi^{-1}(z)$, derive $r_{\phi,\psi}(u\mid x)=q_\phi(f_\psi(u)\mid x)\,|\det J_{f_\psi}(u)|$, prove $\mathrm{KL}(q_\phi(z\mid x)\,\|\,p_\psi(z))=\mathrm{KL}(r_{\phi,\psi}(u\mid x)\,\|\,p_0(u))$, and show the two ELBOs are equal. Then for $f(u_1,u_2)=(u_1,u_2+u_1^2)$ and $q(z\mid x)=\mathcal{N}(z;0,I_2)$, find $r(u\mid x)$, prove it is not a diagonal Gaussian, and explain why equivalence of ELBO optimization can break down under a diagonal-Gaussian restriction.

**Write.**

1. Warped decoder: $\tilde p(x\mid u)=p_\theta(x\mid f_\psi(u))$, prior $p_0(u)$. Marginal $p(x)=\int p_\theta(x\mid f_\psi(u))p_0(u)\,du$.

2. Substitute $z=f_\psi(u)$: same as $\int p_\theta(x\mid z)p_\psi(z)\,dz$ (equivalent marginals).

3. Pushforward encoder: if $z\sim q_\phi(z\mid x)$ and $u=f_\psi^{-1}(z)$, then $q_u(u\mid x)=q_\phi(f_\psi(u)\mid x)\,|\det J_f(u)|$.

4. ELBO in $u$-coordinates matches the $z$-flow ELBO after the change of variables.

5. Caveat: a diagonal-Gaussian $q_\phi(z\mid x)$ is generally not closed under a nonlinear $f_\psi^{-1}$, so a matched Gaussian family in $u$-space need not recover the same variational optimum.

**Answer.** Flow-in-prior and flow-in-decoder induce the same $p(x)$. Equivalence of ELBOs requires pushing $q$ through $f_\psi^{-1}$; a fixed diagonal-Gaussian family in one space need not match the other.

## Problem 4. Normalizing flows and dequantization

Flows model continuous densities with invertible maps; images are discrete. Following Flow++, discrete data are modelled through dequantization. Throughout, $p_\theta$ is a density on $\mathbb{R}^D$, $x\in\mathbb{Z}^D$, and $B_x=x+[0,1)^D$.

### 4.1 Affine coupling layers

**Question.** For $h=(h_A,h_B)$ with $d_A+d_B=D$, $f_\theta$ is $y_A=h_A$, $y_B=h_B\odot\exp(s_\theta(h_A))+t_\theta(h_A)$, with $s_\theta,t_\theta:\mathbb{R}^{d_A}\to\mathbb{R}^{d_B}$ differentiable. With $h\sim p_0$ and $y=f_\theta(h)\sim p_\theta$, prove $f_\theta$ is invertible and $\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_{j=1}^{d_B}s_{\theta,j}(y_A)$. Give the inverse and explain why the determinant stays tractable for neural-network $s_\theta,t_\theta$.

**Write.**

1. Inverse: $h_A=y_A$, $h_B=(y_B-t_\theta(y_A))\odot\exp(-s_\theta(y_A))$.

2. Jacobian block-triangular: $J=\begin{pmatrix}I&0\\ *&\mathrm{diag}(e^{s_\theta(h_A)})\end{pmatrix}$, so $|\det J|=\exp(\sum_j s_{\theta,j}(h_A))$.

3. $\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_j s_{\theta,j}(y_A)$.

4. Tractable for any $s_\theta,t_\theta$; stack layers with alternating partitions so every coordinate is updated.

**Answer.** $f_\theta^{-1}(y)=(y_A,(y_B-t_\theta(y_A))\odot e^{-s_\theta(y_A)})$, $\det J_{f_\theta}=\exp(\sum_js_{\theta,j}(h_A))$, $\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_{j}s_{\theta,j}(y_A)$; tractable because the Jacobian is triangular, for any networks $s_\theta,t_\theta$.

### 4.2 From continuous densities to discrete probabilities

**Question.** With $y\sim p_\theta$ and $x=\lfloor y\rfloor$ elementwise, prove $P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du$, prove that $P_\theta$ is a probability mass function on $\mathbb{Z}^D$, and explain the difference between the density $p_\theta(x)$ and the mass $P_\theta(x)$.

**Write.**

1. $\{\lfloor y\rfloor=x\}=B_x=x+[0,1)^D$, so $P_\theta(x)=\int_{B_x}p_\theta(y)\,dy$.

2. $y=x+u$: $P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du$.

3. Bins partition $\mathbb{R}^D\Rightarrow\sum_x P_\theta(x)=\int p_\theta=1$, and $P_\theta\ge 0$: a pmf on $\mathbb{Z}^D$.

4. $p_\theta(x)$ = density value (can be $>1$); $P_\theta(x)$ = probability of the whole bin.

**Answer.** $P_\theta(x)=\Pr(y\in B_x)=\int_{[0,1)^D}p_\theta(x+u)\,du\ge 0$, and $\sum_xP_\theta(x)=\int_{\mathbb{R}^D}p_\theta=1$ because the bins partition $\mathbb{R}^D$. $p_\theta(x)$ is a density value (can exceed $1$); $P_\theta(x)$ is the probability of a bin.

### 4.3 Variational dequantization

**Question.** With $q_\phi(u\mid x)$ supported on $[0,1)^D$, positive a.e. there, prove by importance sampling and Jensen that $\log P_\theta(x)\ge L_{DQ}(\theta,\phi;x)=\mathbb{E}_{q_\phi(u\mid x)}\bigl[\log\frac{p_\theta(x+u)}{q_\phi(u\mid x)}\bigr]$. With $H(q_\phi(\cdot\mid x))=-\mathbb{E}_{q_\phi}[\log q_\phi(u\mid x)]$, prove $L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$ and identify the roles of the two terms.

**Write.**

1. IS: $P_\theta(x)=\mathbb{E}_{q_\phi(u\mid x)}[p_\theta(x+u)/q_\phi(u\mid x)]$.

2. Jensen: $\log P_\theta(x)\ge\mathbb{E}_{q_\phi}[\log(p_\theta(x+u)/q_\phi)]=L_{DQ}$.

3. $L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$.

**Answer.** $\log P_\theta(x)\ge L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$.

### 4.4 Uniform and flow dequantization

**Question.** With $r_\theta(u\mid x)=p_\theta(x+u)/P_\theta(x)$ on $[0,1)^D$ ($P_\theta(x)>0$), prove $\log P_\theta(x)-L_{DQ}=\mathrm{KL}(q_\phi(u\mid x)\,\|\,r_\theta(u\mid x))$ and find the $q_\phi$ that makes the bound tight. For uniform $q_U$, show $L_U(\theta;x)=\int_{[0,1)^D}\log p_\theta(x+u)\,du$ and prove the bound is tight iff $p_\theta(x+u)$ is constant a.e. in the bin. For a flow $u=g_\phi(\epsilon;x)$, $\epsilon\sim p_0$, with $g_\phi(\cdot;x):\mathbb{R}^D\to(0,1)^D$ a diffeomorphism, show $L_{DQ}=\mathbb{E}_{\epsilon\sim p_0}\bigl[\log p_\theta(x+g_\phi(\epsilon;x))+\log|\det J_{g_\phi}(\epsilon;x)|-\log p_0(\epsilon)\bigr]$ and explain why a learned flow can give a tighter bound than uniform dequantization.

**Write.**

1. $r_\theta(u\mid x)=p_\theta(x+u)/P_\theta(x)$ on the bin. Then $\log P_\theta-L_{DQ}=\mathrm{KL}(q_\phi\|r_\theta)$, tight iff $q_\phi=r_\theta$.

2. Uniform $q_U\equiv 1$: $L_U=\int_{[0,1)^D}\log p_\theta(x+u)\,du$, tight iff $p_\theta(x+\cdot)$ a.e.\ constant on the bin.

3. Flow dequantizer $u=g_\phi(\epsilon;x)$: $L_{DQ}=\mathbb{E}_{p_0}[\log p_\theta(x+g_\phi)+\log|\det J_{g_\phi}|-\log p_0]$, can match non-uniform $r_\theta$.

**Answer.** $\log P_\theta(x)-L_{DQ}=\mathrm{KL}(q_\phi\,\|\,r_\theta)$, tight iff $q_\phi=r_\theta=p_\theta(x+u)/P_\theta(x)$ a.e. Uniform: $L_U=\int_{[0,1)^D}\log p_\theta(x+u)\,du$, tight iff $p_\theta(x+\cdot)$ is a.e. constant on the bin. Flow: $L_{DQ}=\mathbb{E}_{p_0}[\log p_\theta(x+g_\phi(\epsilon;x))+\log|\det J_{g_\phi}(\epsilon;x)|-\log p_0(\epsilon)]$, which can approach $r_\theta$ and so close more of the gap.

## Problem 5. Invertible $1\times 1$ convolutions in Glow

For $X\in\mathbb{R}^{C\times H\times W}$, the map is $Y_{:,i,j}=W X_{:,i,j}$ with the same $W\in\mathbb{R}^{C\times C}$ at every spatial location $(i,j)$.

### 5.1 Invertibility and Jacobian determinant

**Question.** (a) Prove that the transformation is invertible if and only if $\det W\neq 0$, with inverse $X_{:,i,j}=W^{-1}Y_{:,i,j}$. (b) Derive the Jacobian $J$ of the full transformation and prove $\log|\det J|=HW\log|\det W|$.

**Write.**

1. If $\det W\neq 0$: inverse $X_{:,i,j}=W^{-1}Y_{:,i,j}$ (same $W^{-1}$ at every site).

2. If $\det W=0$: null vector $v\neq 0$ at one pixel gives $F(X^\star)=F(0)$ with $X^\star\neq 0$ (not injective).

3. $\partial Y_{c,i,j}/\partial X_{c',i',j'}=W_{cc'}\delta_{ii'}\delta_{jj'}$.

4. Pixel-major: $J=I_{HW}\otimes W$, $\det J=(\det W)^{HW}$, $\log|\det J|=HW\log|\det W|$. (Channel-major $W\otimes I_{HW}$ same $|\det|$.)

**Answer.** (a) Invertible iff $\det W\neq 0$, with $X_{:,i,j}=W^{-1}Y_{:,i,j}$. (b) $\partial Y_{c,i,j}/\partial X_{c',i',j'}=W_{cc'}\delta_{ii'}\delta_{jj'}$, so $J=I_{HW}\otimes W$ (pixel-major), $\det J=(\det W)^{HW}$, and $\log|\det J|=HW\log|\det W|$ for any ordering of the coordinates.

### 5.2 LU parameterization

**Question.** With $W=PL(U+\mathrm{diag}(s))$, $P$ a fixed permutation, $L$ unit lower triangular, $U$ strictly upper triangular and $s\in\mathbb{R}^C$ with nonzero entries, prove $\log|\det W|=\sum_{i=1}^C\log|s_i|$, and hence $\log|\det J|=HW\sum_{i=1}^C\log|s_i|$.

**Write.**

1. Triangular: $\det T=\prod_i T_{ii}$. Unit lower $L\Rightarrow\det L=1$. Strictly upper $U$ + $\mathrm{diag}(s)\Rightarrow\det=\prod_i s_i$.

2. $\det P=\mathrm{sgn}(\pi)=\pm 1$.

3. $\det W=\det P\cdot\det L\cdot\prod_i s_i\Rightarrow\log|\det W|=\sum_i\log|s_i|$.

4. With 5.1: $\log|\det J|=HW\sum_i\log|s_i|$.

**Answer.** $\det P=\pm1$, $\det L=1$, $\det(U+\mathrm{diag}(s))=\prod_is_i$, hence $\log|\det W|=\sum_{i=1}^C\log|s_i|$ and $\log|\det J|=HW\sum_{i=1}^C\log|s_i|$.

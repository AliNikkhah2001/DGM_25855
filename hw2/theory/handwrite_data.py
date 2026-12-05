# -*- coding: utf-8 -*-
"""Condensed write-ups for the DGM HW2 handwriting sheet.

Every named tool (Jensen, Gibbs/KL, change of variables, tower property, …)
is stated in-line with a short reason, so the sheet is self-contained for
copying onto paper.

Keys: part id ``"1.1"``, … matching ``walkthrough_content.json`` ``n``.
"""

OVERRIDES = {
    "1.1": {
        "steps": [
            r'''Rewrite the marginal with an importance weight under $q_\phi>0$: $$\log p_\theta(x\mid u)=\log\mathbb{E}_{q_\phi}\Bigl[\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\Bigr].$$ Jensen for the concave $\log$: $\log\mathbb{E}[Y]\ge\mathbb{E}[\log Y]$ for $Y>0$, so the right-hand side is $\ge\mathcal{L}$.''',
            r'''Bayes: $p_\theta(z\mid x,u)=p_\theta(x,z\mid u)/p_\theta(x\mid u)$. Expand $\mathrm{KL}(q_\phi\|p_\theta(z\mid x,u))=\mathbb{E}_{q_\phi}[\log q_\phi-\log p_\theta(x,z\mid u)+\log p_\theta(x\mid u)]$ to get $\mathrm{KL}=\log p_\theta(x\mid u)-\mathcal{L}$.''',
            r'''Nonnegativity of KL (Gibbs): on $A=\{q>0\}$, $-\mathrm{KL}(q\|p)=\mathbb{E}_q[\log(p/q)]\le\log\mathbb{E}_q[p/q]=\log\int_A p\le\log 1=0$ (Jensen again, then $\int_A p\le 1$). Hence $\mathrm{KL}\ge 0$ and $\mathcal{L}\le\log p_\theta(x\mid u)$.''',
            r'''Equality: $\mathrm{KL}=0$ forces equality in both steps, so $p/q$ is $q$-a.s.\ constant and $\int_A p=1$, which together mean $q=p$ a.e.''',
        ],
        "final": r'''$\log p_\theta(x\mid u)=\mathcal{L}+\mathrm{KL}(q_\phi\|p_\theta(z\mid x,u))\ge\mathcal{L}$, equality iff $q_\phi=p_\theta(z\mid x,u)$ a.e.''',
    },
    "1.2": {
        "steps": [
            r'''Factor $p_\theta(x,z\mid u)=p_\theta(x\mid z,u)\,p_\theta(z\mid u)$: $$\log\frac{p_\theta(x,z\mid u)}{q_\phi}=\log p_\theta(x\mid z,u)+\log\frac{p_\theta(z\mid u)}{q_\phi}.$$ Take $\mathbb{E}_{q_\phi}$: $\mathcal{L}=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi\|p_\theta(z\mid u))$.''',
            r'''Reconstruction rewards encoder codes that the decoder explains well; the KL (nonnegative by 1.1) pulls $q_\phi$ toward the conditional prior.''',
            r'''If $q_\phi=p_\theta(z\mid u)$, the KL term is $0$ and $\mathcal{L}=\mathbb{E}_{p(z\mid u)}[\log p(x\mid z,u)]$. Also $\log p(x\mid u)=\log\mathbb{E}[Y]$ with $Y=p(x\mid z,u)$, so the gap is $\log\mathbb{E}Y-\mathbb{E}\log Y$ (Jensen gap for concave $\log$).''',
            r'''Strict concavity of $\log$: the tangent inequality $\log y\le\log\mu+(y-\mu)/\mu$ is equality only at $y=\mu$, so the gap is $>0$ unless $Y$ is a.s.\ constant in $z$.''',
            r'''If the decoder ignores $z$, then $p(x\mid z,u)=p(x\mid u)$, hence by Bayes $p(z\mid x,u)=p(z\mid u)$. Setting $q_\phi=$ prior makes both the KL and the gap zero (posterior collapse: $z$ carries no information about $x$).''',
        ],
        "final": r'''$\mathcal{L}=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi\|p_\theta(z\mid u))$. Matched prior leaves a Jensen gap unless $p(x\mid z,u)$ is a.s.\ constant in $z$; decoder ignoring $z$ + $q=$ prior gives posterior collapse.''',
    },
    "1.3": {
        "steps": [
            r'''Diagonal covariances $\Rightarrow$ product densities $q=\prod_j q_j$, $p=\prod_j p_j$. Then $\log(q/p)=\sum_j\log(q_j/p_j)$, so $\mathrm{KL}(q\|p)=\sum_j\mathrm{KL}(q_j\|p_j)$ (no cross terms).''',
            r'''1-D Gaussian KL by expanding $\mathbb{E}_{q_j}[\log q_j-\log p_j]$: with $q_j=\mathcal{N}(m_1,s_1^2)$, $p_j=\mathcal{N}(m_2,s_2^2)$, $$\mathrm{KL}=\log\frac{s_2}{s_1}+\frac{s_1^2+(m_1-m_2)^2}{2s_2^2}-\frac12$$ (use $\mathbb{E}(t-m_1)^2=s_1^2$ and expand $\mathbb{E}(t-m_2)^2$).''',
            r'''Sum and rewrite with $\sigma^2$: $$\mathrm{KL}=\frac12\sum_j\Bigl[\log\frac{\sigma_{p,j}^2}{\sigma_{q,j}^2}+\frac{\sigma_{q,j}^2+(\mu_{q,j}-\mu_{p,j})^2}{\sigma_{p,j}^2}-1\Bigr].$$''',
            r'''Special case $\mu_p=0$, $\sigma_p=1$: $\frac12\sum_j(\sigma_{q,j}^2+\mu_{q,j}^2-1-\log\sigma_{q,j}^2)$.''',
        ],
    },
    "1.4": {
        "steps": [
            r'''Reparameterize: $z=\mu_\phi(x,u)+\sigma_\phi(x,u)\odot\epsilon$ with $\epsilon\sim\mathcal{N}(0,I)$ independent of $\phi$.''',
            r'''Why the law is $q_\phi$: each $z_j=\mu_j+\sigma_j\epsilon_j$ with $\epsilon_j\sim\mathcal{N}(0,1)$ independent and $\sigma_j>0$, so $z_j\sim\mathcal{N}(\mu_j,\sigma_j^2)$ independent across $j$.''',
            r'''Change of variables for expectations (LOTUS): if $z=g_\phi(\epsilon)$ then $\mathbb{E}_{z\sim q_\phi}[h(z)]=\mathbb{E}_\epsilon[h(g_\phi(\epsilon))]$. With $h=\log p_\theta(x\mid\cdot,u)$ get $R(\phi)=\mathbb{E}_\epsilon[\log p_\theta(x\mid g_\phi(\epsilon),u)]$.''',
            r'''Differentiate under the expectation (dominated convergence / local domination): $$\nabla_\phi R=\mathbb{E}_\epsilon\bigl[(\partial\mu/\partial\phi)^\top\nabla_z\ell+(\partial\sigma/\partial\phi)^\top(\epsilon\odot\nabla_z\ell)\bigr],\quad\ell=\log p_\theta(x\mid z,u).$$''',
            r'''Monte Carlo: average that gradient over $S$ i.i.d.\ draws of $\epsilon$ — unbiased for $\nabla_\phi R$ because the noise law does not depend on $\phi$.''',
        ],
    },
    "2.1": {
        "steps": [
            r'''Same ELBO identity as 1.1 with latent $(z_1,z_2)$: Bayes $p(z_1,z_2\mid x)=p(x,z_1,z_2)/p(x)$ gives $\mathrm{KL}(q\|p(\cdot\mid x))=\log p(x)-L_H$ with $L_H=\mathbb{E}_q[\log p(x,z_1,z_2)-\log q]$.''',
            r'''Insert the hierarchical factorizations: $$\log\frac{p}{q}=\log p(x\mid z_1)+\log\frac{p(z_2)}{q(z_2\mid x)}+\log\frac{p(z_1\mid z_2)}{q(z_1\mid z_2,x)}.$$''',
            r'''The middle term depends only on $z_2$; integrating out $z_1$ under $q$ leaves $-\mathrm{KL}(q(z_2\mid x)\|p(z_2))$.''',
            r'''Tower / Fubini: $\mathbb{E}_q[h(z_1,z_2)]=\mathbb{E}_{q(z_2\mid x)}\bigl[\mathbb{E}_{q(z_1\mid z_2,x)}[h]\bigr]$. For $h=\log(p(z_1\mid z_2)/q(z_1\mid z_2,x))$ the inner expectation is $-\mathrm{KL}(q(z_1\mid z_2,x)\|p(z_1\mid z_2))$, hence an outer average over $q(z_2\mid x)$.''',
            r'''Collecting terms: $L_H=\mathbb{E}_q[\log p(x\mid z_1)]-\mathrm{KL}(q(z_2\mid x)\|p(z_2))-\mathbb{E}_{q(z_2\mid x)}[\mathrm{KL}(q(z_1\mid z_2,x)\|p(z_1\mid z_2))]$.''',
        ],
    },
    "2.2": {
        "steps": [
            r'''Reverse factorization $q(z_1,z_2\mid x)=q(z_1\mid x)\,q(z_2\mid z_1,x)$. Marginal ELBO treating only $z_1$ as latent: $L_M=\mathbb{E}_{q(z_1\mid x)}[\log p(x,z_1)-\log q(z_1\mid x)]$ with prior $p(z_1)=\int p(z_1\mid z_2)p(z_2)\,dz_2$.''',
            r'''Expand $L_H$ with that reverse factorization and subtract $L_M$: the difference is exactly $\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]$.''',
            r'''KL $\ge 0$ by the Gibbs argument in 1.1, so $L_H=L_M-\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(\cdots)]\le L_M$, with equality iff $q(z_2\mid z_1,x)=p(z_2\mid z_1)$ a.e.''',
        ],
        "final": r'''$L_H(x)=L_M(x)-\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]\le L_M(x)$.''',
    },
    "3.1": {
        "steps": [
            r'''Base $u\sim p_0=\mathcal{N}(0,I)$, $z=f_\psi(u)$ invertible $C^1$. Change of variables for densities: if $z=f(u)$ then $$p_\psi(z)=p_0(f^{-1}(z))\,\bigl|\det\tfrac{\partial f^{-1}}{\partial z}\bigr|$$ (absolute Jacobian accounts for volume distortion).''',
            r'''ELBO of 1.2 with this prior: $L_{\theta,\psi}(x)=\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\|p_\psi(z))$.''',
            r'''Expand the KL using the change-of-variables formula for $p_\psi$ to get an objective written in terms of $f_\psi^{-1}$ and $\log|\det|$.''',
        ],
        "final": r'''$p_\psi(z)=p_0(f_\psi^{-1}(z))|\det J_{f^{-1}}(z)|$; $L=\mathbb{E}_{q}[\log p_\theta(x\mid z)]-\mathrm{KL}(q\|p_\psi)$.''',
    },
    "3.2": {
        "steps": [
            r'''Warped decoder $\tilde p(x\mid u)=p_\theta(x\mid f_\psi(u))$ with prior $p_0(u)$: $p(x)=\int p_\theta(x\mid f_\psi(u))\,p_0(u)\,du$.''',
            r'''Substitute $z=f_\psi(u)$ and use $|\det|$ cancellation from the change of variables: same integral as $\int p_\theta(x\mid z)p_\psi(z)\,dz$ (identical marginals).''',
            r'''Pushforward of the encoder: $z\sim q_\phi(z\mid x)$, $u=f_\psi^{-1}(z)$ has density $q_u(u\mid x)=q_\phi(f_\psi(u)\mid x)\,|\det J_f(u)|$ (again change of variables).''',
            r'''With that pushed $q_u$, the ELBO written in $u$-coordinates matches the $z$-flow ELBO term by term.''',
            r'''Caveat: a diagonal-Gaussian family for $q_\phi(z\mid x)$ is not generally closed under a nonlinear $f_\psi^{-1}$, so restricting to Gaussians in $u$-space need not recover the same variational optimum.''',
        ],
        "final": r'''Flow-in-prior and flow-in-decoder induce the same $p(x)$. Equivalence of ELBOs requires pushing $q$ through $f_\psi^{-1}$; a fixed diagonal-Gaussian family in one space need not match the other.''',
    },
    "4.1": {
        "steps": [
            r'''Inverse: $y_A=h_A$ forces $h_A=y_A$; then $y_B=h_B\odot e^{s_\theta(y_A)}+t_\theta(y_A)$ with $e^{s_j}>0$ solves uniquely as $h_B=(y_B-t_\theta(y_A))\odot e^{-s_\theta(y_A)}$.''',
            r'''Jacobian is block lower-triangular: $J=\begin{pmatrix}I&0\\ *&\mathrm{diag}(e^{s_\theta(h_A)})\end{pmatrix}$. For block-triangular matrices $\det J=\det(I)\cdot\prod_j e^{s_j}=\exp(\sum_j s_{\theta,j}(h_A))$.''',
            r'''Change of variables: $\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_j s_{\theta,j}(y_A)$.''',
            r'''Cost is $O(d_B)$ plus one $s_\theta$ eval for any nets $s_\theta,t_\theta$. Alternate partitions across layers so every coordinate is eventually transformed.''',
        ],
    },
    "4.2": {
        "steps": [
            r'''$\lfloor y_i\rfloor=x_i$ iff $x_i\le y_i<x_i+1$, so $\{\lfloor y\rfloor=x\}=B_x=x+[0,1)^D$ and $P_\theta(x)=\int_{B_x}p_\theta(y)\,dy$.''',
            r'''Translate $y=x+u$ (Jacobian determinant $1$): $P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du$.''',
            r'''Bins are pairwise disjoint and cover $\mathbb{R}^D$, so $\sum_x P_\theta(x)=\int_{\mathbb{R}^D}p_\theta=1$. With $P_\theta\ge 0$ this is a pmf on $\mathbb{Z}^D$.''',
            r'''$p_\theta(x)$ is a density value at a point (can exceed $1$; point mass is $0$). $P_\theta(x)$ is the probability of the whole unit cube around $x$.''',
        ],
    },
    "4.3": {
        "steps": [
            r'''Importance sampling: since $q_\phi>0$ a.e.\ on the cube, $$P_\theta(x)=\int q_\phi\cdot\frac{p_\theta(x+u)}{q_\phi}\,du=\mathbb{E}_{q_\phi}\Bigl[\frac{p_\theta(x+u)}{q_\phi(u\mid x)}\Bigr].$$''',
            r'''Jensen for concave $\log$: $\log\mathbb{E}[W]\ge\mathbb{E}[\log W]$ with $W=p_\theta(x+u)/q_\phi>0$, hence $\log P_\theta(x)\ge L_{DQ}$.''',
            r'''Split: $L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]-\mathbb{E}_{q_\phi}[\log q_\phi]=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$.''',
        ],
        "final": r'''$\log P_\theta(x)\ge L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$.''',
    },
    "4.4": {
        "steps": [
            r'''Define $r_\theta(u\mid x)=p_\theta(x+u)/P_\theta(x)$ on the bin (a density by 4.2). Substitute into $L_{DQ}$: $\log P_\theta-L_{DQ}=\mathrm{KL}(q_\phi\|r_\theta)$ (same algebra as the ELBO gap in 1.1). Tight iff $q_\phi=r_\theta$ a.e.''',
            r'''Uniform $q_U\equiv 1$ on the cube: $H(q_U)=0$, so $L_U=\int_{[0,1)^D}\log p_\theta(x+u)\,du$. Gap vanishes iff $r_\theta\equiv 1$, i.e.\ $p_\theta(x+\cdot)$ a.e.\ constant on the bin.''',
            r'''Flow dequantizer $u=g_\phi(\epsilon;x)$, $\epsilon\sim p_0$: change of variables gives $q_\phi(u\mid x)=p_0(\epsilon)/|\det J_{g_\phi}|$, and LOTUS yields $L_{DQ}=\mathbb{E}_{p_0}[\log p_\theta(x+g_\phi)+\log|\det J_{g_\phi}|-\log p_0]$, which can match a non-uniform $r_\theta$.''',
        ],
    },
    "5.1": {
        "steps": [
            r'''If $\det W\neq 0$: set $G(Y)_{:,i,j}=W^{-1}Y_{:,i,j}$. Then $G\circ F=F\circ G=\mathrm{id}$ sitewise, so $F$ is bijective with that inverse.''',
            r'''If $\det W=0$: pick $v\neq 0$ with $Wv=0$, put $v$ in one pixel and zeros elsewhere. Then $F(X^\star)=0=F(0)$ with $X^\star\neq 0$, so $F$ is not injective.''',
            r'''Linearity: $Y_{c,i,j}=\sum_{c'}W_{cc'}X_{c',i,j}$, hence $\partial Y_{c,i,j}/\partial X_{c',i',j'}=W_{cc'}\delta_{ii'}\delta_{jj'}$.''',
            r'''Pixel-major ordering: $J=\mathrm{blockdiag}(W,\dots,W)=I_{HW}\otimes W$. For block-diagonal matrices $\det$ multiplies, so $\det J=(\det W)^{HW}$ and $\log|\det J|=HW\log|\det W|$. Channel-major gives $W\otimes I_{HW}$, same $|\det|$ (permutation-similar).''',
        ],
    },
    "5.2": {
        "steps": [
            r'''Triangular determinant: expand along the first row/column inductively to get $\det T=\prod_i T_{ii}$. Unit lower $L$ has diagonal $1$, so $\det L=1$. Matrix $U+\mathrm{diag}(s)$ is upper triangular with diagonal $s$, so $\det=\prod_i s_i$.''',
            r'''Permutation matrix: each row swap flips the sign of $\det$, so $\det P=\mathrm{sgn}(\pi)=\pm 1$ and $|\det P|=1$.''',
            r'''Multiplicativity $\det(ABC)=\det A\det B\det C$: $\det W=\det P\cdot\det L\cdot\prod_i s_i$. With all $s_i\neq 0$, $\log|\det W|=\sum_i\log|s_i|$.''',
            r'''Combine with 5.1: $\log|\det J|=HW\sum_i\log|s_i|$.''',
        ],
    },
}

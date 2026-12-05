# -*- coding: utf-8 -*-
"""Condensed write-ups for the DGM HW2 handwriting sheet.

Keys: part id ``"1.1"``, … matching ``walkthrough_content.json`` ``n``.
  steps : list of write-ready derivation lines (full math, less prose)
  final : optional override of the boxed answer
  note  : optional one-liner
"""

OVERRIDES = {
    "1.1": {
        "steps": [
            r'''Jensen. $\log p_\theta(x\mid u)=\log\mathbb{E}_{q_\phi}\bigl[p_\theta(x,z\mid u)/q_\phi(z\mid x,u)\bigr]\ge\mathbb{E}_{q_\phi}\bigl[\log(p_\theta(x,z\mid u)/q_\phi)\bigr]=\mathcal{L}$ (log concave).''',
            r'''KL identity. With $p_\theta(z\mid x,u)=p_\theta(x,z\mid u)/p_\theta(x\mid u)$: $$\mathrm{KL}(q_\phi\|p_\theta(z\mid x,u))=\log p_\theta(x\mid u)-\mathcal{L}.$$''',
            r'''Gibbs. $-\mathrm{KL}(q\|p)=\mathbb{E}_q[\log(p/q)]\le\log\mathbb{E}_q[p/q]=\log\int_A p\le 0$, so $\mathrm{KL}\ge 0$.''',
            r'''Equality. $\mathrm{KL}=0$ iff $q=p$ $q$-a.e.\ (strict concavity of $\log$ in Jensen).''',
        ],
        "final": r'''$\log p_\theta(x\mid u)=\mathcal{L}+\mathrm{KL}(q_\phi\|p_\theta(z\mid x,u))\ge\mathcal{L}$, equality iff $q_\phi=p_\theta(z\mid x,u)$ a.e.''',
    },
    "1.2": {
        "steps": [
            r'''Split: $\log(p_\theta(x,z\mid u)/q_\phi)=\log p_\theta(x\mid z,u)+\log(p_\theta(z\mid u)/q_\phi)$. Take $\mathbb{E}_{q_\phi}$: $$\mathcal{L}=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi\|p_\theta(z\mid u)).$$''',
            r'''Roles: reconstruction = expected decoder log-likelihood under encoder codes; KL = pull toward conditional prior ($\ge 0$).''',
            r'''Matched prior $q_\phi=p_\theta(z\mid u)$: KL term $=0$, $\mathcal{L}=\mathbb{E}_{p(z\mid u)}[\log p(x\mid z,u)]$, and $\log p(x\mid u)-\mathcal{L}=\log\mathbb{E}Y-\mathbb{E}\log Y$ with $Y=p(x\mid z,u)$ (Jensen gap).''',
            r'''Gap $>0$ unless $Y$ a.s.\ constant in $z$ (strict concavity of $\log$).''',
            r'''Decoder ignores $z$: $p(x\mid z,u)=p(x\mid u)\Rightarrow p(z\mid x,u)=p(z\mid u)$. With $q_\phi=$ prior, both KL and gap vanish (posterior collapse).''',
        ],
        "final": r'''$\mathcal{L}=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi\|p_\theta(z\mid u))$. Matched prior leaves a Jensen gap unless $p(x\mid z,u)$ is a.s.\ constant in $z$; decoder ignoring $z$ + $q=$ prior gives posterior collapse.''',
    },
    "1.3": {
        "steps": [
            r'''Diagonal Gaussians factor: $\mathrm{KL}(q\|p)=\sum_{j=1}^d\mathrm{KL}(q_j\|p_j)$.''',
            r'''1-D: for $\mathcal{N}(m_1,s_1^2)$ vs $\mathcal{N}(m_2,s_2^2)$, $$\mathrm{KL}=\log\frac{s_2}{s_1}+\frac{s_1^2+(m_1-m_2)^2}{2s_2^2}-\frac12.$$''',
            r'''Sum / rewrite: $$\mathrm{KL}=\frac12\sum_j\Bigl[\log\frac{\sigma_{p,j}^2}{\sigma_{q,j}^2}+\frac{\sigma_{q,j}^2+(\mu_{q,j}-\mu_{p,j})^2}{\sigma_{p,j}^2}-1\Bigr].$$''',
            r'''Prior $\mathcal{N}(0,I)$: $\frac12\sum_j(\sigma_{q,j}^2+\mu_{q,j}^2-1-\log\sigma_{q,j}^2)$.''',
        ],
    },
    "1.4": {
        "steps": [
            r'''$z=\mu_\phi(x,u)+\sigma_\phi(x,u)\odot\epsilon$, $\epsilon\sim\mathcal{N}(0,I)$.''',
            r'''Law: each $z_j=\mu_j+\sigma_j\epsilon_j\sim\mathcal{N}(\mu_j,\sigma_j^2)$ independent $\Rightarrow z\sim q_\phi$.''',
            r'''LOTUS: $R(\phi)=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]=\mathbb{E}_\epsilon[\log p_\theta(x\mid g_\phi(\epsilon),u)]$.''',
            r'''$\nabla_\phi R=\mathbb{E}_\epsilon\bigl[(\partial\mu/\partial\phi)^\top\nabla_z\ell+(\partial\sigma/\partial\phi)^\top(\epsilon\odot\nabla_z\ell)\bigr]$, $\ell=\log p_\theta(x\mid z,u)$.''',
            r'''MC: average that expression over $S$ i.i.d.\ $\epsilon^{(s)}$ (unbiased).''',
        ],
    },
    "2.1": {
        "steps": [
            r'''Identity: $\mathrm{KL}(q(z_1,z_2\mid x)\|p(z_1,z_2\mid x))=\log p(x)-L_H(x)$ with $L_H=\mathbb{E}_q[\log p(x,z_1,z_2)-\log q]$.''',
            r'''Factor: $\log(p/q)=\log p(x\mid z_1)+\log(p(z_2)/q(z_2\mid x))+\log(p(z_1\mid z_2)/q(z_1\mid z_2,x))$.''',
            r'''$\mathbb{E}_q[\log(p(z_2)/q(z_2\mid x))]=-\mathrm{KL}(q(z_2\mid x)\|p(z_2))$.''',
            r'''Tower: $\mathbb{E}_q[\log(p(z_1\mid z_2)/q(z_1\mid z_2,x))]=-\mathbb{E}_{q(z_2\mid x)}[\mathrm{KL}(q(z_1\mid z_2,x)\|p(z_1\mid z_2))]$.''',
            r'''Hence $L_H=\mathbb{E}_q[\log p(x\mid z_1)]-\mathrm{KL}(q(z_2\mid x)\|p(z_2))-\mathbb{E}_{q(z_2\mid x)}[\mathrm{KL}(q(z_1\mid z_2,x)\|p(z_1\mid z_2))]$.''',
        ],
    },
    "2.2": {
        "steps": [
            r'''Rewrite $q(z_1,z_2\mid x)=q(z_1\mid x)\,q(z_2\mid z_1,x)$. Marginal ELBO $L_M=\mathbb{E}_{q(z_1\mid x)}[\log p(x,z_1)-\log q(z_1\mid x)]$ with prior $p(z_1)=\int p(z_1\mid z_2)p(z_2)\,dz_2$.''',
            r'''Expand $L_H$ with the reverse factorization and compare to $L_M$.''',
            r'''Difference is $\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]\ge 0$.''',
            r'''Thus $L_H=L_M-\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]\le L_M$, equality iff $q(z_2\mid z_1,x)=p(z_2\mid z_1)$ a.e.''',
        ],
        "final": r'''$L_H(x)=L_M(x)-\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]\le L_M(x)$.''',
    },
    "3.1": {
        "steps": [
            r'''Flow prior: $u\sim p_0=\mathcal{N}(0,I)$, $z=f_\psi(u)$. Change of variables: $p_\psi(z)=p_0(f_\psi^{-1}(z))\,|\det\partial f_\psi^{-1}/\partial z|$.''',
            r'''ELBO as in 1.2 with prior $p_\psi$: $L_{\theta,\psi}(x)=\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\|p_\psi(z))$.''',
            r'''Expand KL with change of variables to get an explicit objective in $(f_\psi^{-1},|\det|)$.''',
        ],
        "final": r'''$p_\psi(z)=p_0(f_\psi^{-1}(z))|\det J_{f^{-1}}(z)|$; $L=\mathbb{E}_{q}[\log p_\theta(x\mid z)]-\mathrm{KL}(q\|p_\psi)$.''',
    },
    "3.2": {
        "steps": [
            r'''Warped decoder: $\tilde p(x\mid u)=p_\theta(x\mid f_\psi(u))$, prior $p_0(u)$. Marginal $p(x)=\int p_\theta(x\mid f_\psi(u))p_0(u)\,du$.''',
            r'''Substitute $z=f_\psi(u)$: same as $\int p_\theta(x\mid z)p_\psi(z)\,dz$ (equivalent marginals).''',
            r'''Pushforward encoder: if $z\sim q_\phi(z\mid x)$ and $u=f_\psi^{-1}(z)$, then $q_u(u\mid x)=q_\phi(f_\psi(u)\mid x)\,|\det J_f(u)|$.''',
            r'''ELBO in $u$-coordinates matches the $z$-flow ELBO after the change of variables.''',
            r'''Caveat: a diagonal-Gaussian $q_\phi(z\mid x)$ is generally not closed under a nonlinear $f_\psi^{-1}$, so a matched Gaussian family in $u$-space need not recover the same variational optimum.''',
        ],
        "final": r'''Flow-in-prior and flow-in-decoder induce the same $p(x)$. Equivalence of ELBOs requires pushing $q$ through $f_\psi^{-1}$; a fixed diagonal-Gaussian family in one space need not match the other.''',
    },
    "4.1": {
        "steps": [
            r'''Inverse: $h_A=y_A$, $h_B=(y_B-t_\theta(y_A))\odot\exp(-s_\theta(y_A))$.''',
            r'''Jacobian block-triangular: $J=\begin{pmatrix}I&0\\ *&\mathrm{diag}(e^{s_\theta(h_A)})\end{pmatrix}$, so $|\det J|=\exp(\sum_j s_{\theta,j}(h_A))$.''',
            r'''$\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_j s_{\theta,j}(y_A)$.''',
            r'''Tractable for any $s_\theta,t_\theta$; stack layers with alternating partitions so every coordinate is updated.''',
        ],
    },
    "4.2": {
        "steps": [
            r'''$\{\lfloor y\rfloor=x\}=B_x=x+[0,1)^D$, so $P_\theta(x)=\int_{B_x}p_\theta(y)\,dy$.''',
            r'''$y=x+u$: $P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du$.''',
            r'''Bins partition $\mathbb{R}^D\Rightarrow\sum_x P_\theta(x)=\int p_\theta=1$, and $P_\theta\ge 0$: a pmf on $\mathbb{Z}^D$.''',
            r'''$p_\theta(x)$ = density value (can be $>1$); $P_\theta(x)$ = probability of the whole bin.''',
        ],
    },
    "4.3": {
        "steps": [
            r'''IS: $P_\theta(x)=\mathbb{E}_{q_\phi(u\mid x)}[p_\theta(x+u)/q_\phi(u\mid x)]$.''',
            r'''Jensen: $\log P_\theta(x)\ge\mathbb{E}_{q_\phi}[\log(p_\theta(x+u)/q_\phi)]=L_{DQ}$.''',
            r'''$L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$.''',
        ],
        "final": r'''$\log P_\theta(x)\ge L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$.''',
    },
    "4.4": {
        "steps": [
            r'''$r_\theta(u\mid x)=p_\theta(x+u)/P_\theta(x)$ on the bin. Then $\log P_\theta-L_{DQ}=\mathrm{KL}(q_\phi\|r_\theta)$, tight iff $q_\phi=r_\theta$.''',
            r'''Uniform $q_U\equiv 1$: $L_U=\int_{[0,1)^D}\log p_\theta(x+u)\,du$, tight iff $p_\theta(x+\cdot)$ a.e.\ constant on the bin.''',
            r'''Flow dequantizer $u=g_\phi(\epsilon;x)$: $L_{DQ}=\mathbb{E}_{p_0}[\log p_\theta(x+g_\phi)+\log|\det J_{g_\phi}|-\log p_0]$, can match non-uniform $r_\theta$.''',
        ],
    },
    "5.1": {
        "steps": [
            r'''If $\det W\neq 0$: inverse $X_{:,i,j}=W^{-1}Y_{:,i,j}$ (same $W^{-1}$ at every site).''',
            r'''If $\det W=0$: null vector $v\neq 0$ at one pixel gives $F(X^\star)=F(0)$ with $X^\star\neq 0$ (not injective).''',
            r'''$\partial Y_{c,i,j}/\partial X_{c',i',j'}=W_{cc'}\delta_{ii'}\delta_{jj'}$.''',
            r'''Pixel-major: $J=I_{HW}\otimes W$, $\det J=(\det W)^{HW}$, $\log|\det J|=HW\log|\det W|$. (Channel-major $W\otimes I_{HW}$ same $|\det|$.)''',
        ],
    },
    "5.2": {
        "steps": [
            r'''Triangular: $\det T=\prod_i T_{ii}$. Unit lower $L\Rightarrow\det L=1$. Strictly upper $U$ + $\mathrm{diag}(s)\Rightarrow\det=\prod_i s_i$.''',
            r'''$\det P=\mathrm{sgn}(\pi)=\pm 1$.''',
            r'''$\det W=\det P\cdot\det L\cdot\prod_i s_i\Rightarrow\log|\det W|=\sum_i\log|s_i|$.''',
            r'''With 5.1: $\log|\det J|=HW\sum_i\log|s_i|$.''',
        ],
    },
}

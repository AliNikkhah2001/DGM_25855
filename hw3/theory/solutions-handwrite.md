# DGM 25855 · Deep Generative Models — Homework 3 · handwriting sheet

*Fall 2026 · due Azar 20*

Handwriting sheet for Homework 3 theory. Every part keeps the full correct derivation and the final statement, but drops study-only prose (notation hints, in-words paraphrases, visuals, warm-up examples, why-asides, corner commentary). Use this to copy onto paper; keep the detailed walkthrough open when you want intuition.

## Problem 1. Gradient saturation and divergence minimization

A GAN has generator $G_\theta$ and discriminator $D_\phi$. Let $p_\theta$ be the pushforward of $z\sim\mathcal{N}(0,I)$ through $x=G_\theta(z)$. The discriminator minimizes $L_D(\phi;\theta)=-\mathbb{E}_{x\sim p_{\mathrm{data}}}[\log D_\phi(x)]-\mathbb{E}_{x\sim p_\theta}[\log(1-D_\phi(x))]$. Assume enough capacity to attain the pointwise optimum, and that the densities/expectations below are well defined.

### 1.1 Optimal discriminator

**Question.** For fixed $\theta$, show that an optimal discriminator is $D^*(x)=\dfrac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x)+p_\theta(x)}$. Hint: minimize the loss pointwise in $D_\phi(x)$.

**Write.**

1. Write expectations as integrals. The integrand depending on the value $d=D_\phi(x)\in(0,1)$ is $$J(d)=-p_{\mathrm{data}}(x)\log d-p_\theta(x)\log(1-d)$$ (up to the measure $dx$). Minimizing $L_D$ is equivalent to minimizing $J(d)$ separately at each $x$.

2. Differentiate: $J'(d)=-p_{\mathrm{data}}(x)/d+p_\theta(x)/(1-d)$. Set $J'(d)=0$: $$p_{\mathrm{data}}(x)(1-d)=p_\theta(x)\,d\implies d=\frac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x)+p_\theta(x)}.$$

3. $J''(d)=p_{\mathrm{data}}(x)/d^2+p_\theta(x)/(1-d)^2>0$ whenever at least one density is positive, so the critical point is a minimum. At the boundary $d\to 0^+$ or $1^-$, $J\to+\infty$ if the corresponding density is positive, so the interior critical point is the global minimizer.

**Answer.** $D^*(x)=\dfrac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x)+p_\theta(x)}$ pointwise minimizes $L_D$ for fixed $\theta$.

### 1.2 Density-ratio estimation

**Question.** Suppose $D_\phi(x)=\sigma(h_\phi(x))$ with $\sigma(t)=1/(1+e^{-t})$. Show that at the optimum $h_\phi(x)=\log\dfrac{p_{\mathrm{data}}(x)}{p_\theta(x)}$ wherever both densities are positive.

**Write.**

1. Let $D=\sigma(h)=1/(1+e^{-h})$. Then $D(1+e^{-h})=1\implies e^{-h}=(1-D)/D\implies h=\log\dfrac{D}{1-D}$.

2. With $D^*=p_{\mathrm{data}}/(p_{\mathrm{data}}+p_\theta)$, $$1-D^*=\frac{p_\theta}{p_{\mathrm{data}}+p_\theta},\qquad \frac{D^*}{1-D^*}=\frac{p_{\mathrm{data}}}{p_\theta}.$$ Hence $h^*=\log(p_{\mathrm{data}}/p_\theta)$ wherever both densities are positive.

**Answer.** At optimum, $h_\phi(x)=\log(p_{\mathrm{data}}(x)/p_\theta(x))$ (density-ratio logit).

### 1.3 Gradient saturation

**Question.** For $L_{\mathrm{MM}}(\theta;\phi)=\mathbb{E}_{z\sim p(z)}[\log(1-D_\phi(G_\theta(z)))]$ and $L_{\mathrm{NS}}(\theta;\phi)=-\mathbb{E}_{z\sim p(z)}[\log D_\phi(G_\theta(z))]$, fix $z$ and write $h=h_\phi(G_\theta(z))$. Compute per-sample derivatives w.r.t.\ $h$. If $D_\phi(G_\theta(z))\approx 0$, compare them and explain why the non-saturating objective is preferred.

**Write.**

1. Per-sample MM: $\ell_{\mathrm{MM}}(h)=\log(1-\sigma(h))$. Per-sample NS: $\ell_{\mathrm{NS}}(h)=-\log\sigma(h)$. Use $\sigma'(h)=\sigma(h)(1-\sigma(h))$.

2. $$\frac{d\ell_{\mathrm{MM}}}{dh}=\frac{-\sigma'(h)}{1-\sigma(h)}=-\sigma(h),\qquad \frac{d\ell_{\mathrm{NS}}}{dh}=-\frac{\sigma'(h)}{\sigma(h)}=-(1-\sigma(h)).$$

3. If $D=\sigma(h)\approx 0$, then $d\ell_{\mathrm{MM}}/dh\approx 0$ while $d\ell_{\mathrm{NS}}/dh\approx -1$. Minimizing NS still pushes $h$ up (generator tries to look real). Minimizing MM gives almost no signal: the discriminator already ``won,'' so the generator gradient saturates.

**Answer.** $\partial\ell_{\mathrm{MM}}/\partial h=-\sigma(h)$, $\partial\ell_{\mathrm{NS}}/\partial h=-(1-\sigma(h))$. When $D\approx 0$, MM saturates and NS stays $O(1)$, so NS is preferred.

### 1.4 Divergence minimization

**Question.** For $L_G(\theta;\phi)=\mathbb{E}_{x\sim p_\theta}[\log(1-D_\phi(x))]-\mathbb{E}_{x\sim p_\theta}[\log D_\phi(x)]$, show that with $D=D^*$ one has $L_G(\theta;D^*)=\mathrm{KL}(p_\theta\|p_{\mathrm{data}})$, assuming $p_\theta\ll p_{\mathrm{data}}$ and the KL is finite.

**Write.**

1. With $D^*=p_{\mathrm{data}}/(p_{\mathrm{data}}+p_\theta)$, $$1-D^*=\frac{p_\theta}{p_{\mathrm{data}}+p_\theta},\qquad \frac{1-D^*}{D^*}=\frac{p_\theta}{p_{\mathrm{data}}}.$$ Hence $$\log(1-D^*)-\log D^*=\log\frac{p_\theta}{p_{\mathrm{data}}}.$$

2. $$L_G(\theta;D^*)=\mathbb{E}_{x\sim p_\theta}\Bigl[\log\frac{p_\theta(x)}{p_{\mathrm{data}}(x)}\Bigr]=\mathrm{KL}(p_\theta\|p_{\mathrm{data}}).$$ Absolute continuity $p_\theta\ll p_{\mathrm{data}}$ keeps the log density ratio finite $p_\theta$-a.e.

**Answer.** $L_G(\theta;D^*)=\mathrm{KL}(p_\theta\|p_{\mathrm{data}})$.

### 1.5 Comparison with VAEs

**Question.** Show $-\mathbb{E}_{x\sim p_{\mathrm{data}}}[\log p_\theta(x)]=\mathrm{KL}(p_{\mathrm{data}}\|p_\theta)+H(p_{\mathrm{data}})$ with $H(p_{\mathrm{data}})=-\mathbb{E}_{p_{\mathrm{data}}}[\log p_{\mathrm{data}}(x)]$ independent of $\theta$. Does a VAE (ELBO) and a GAN with the combined generator objective of part 1.4 (the handout writes ``part 4'') optimize the same objective? Explain.

**Write.**

1. $$-\mathbb{E}_{p_{\mathrm{data}}}[\log p_\theta]=-\mathbb{E}_{p_{\mathrm{data}}}[\log p_{\mathrm{data}}]+\mathbb{E}_{p_{\mathrm{data}}}\Bigl[\log\frac{p_{\mathrm{data}}}{p_\theta}\Bigr]=H(p_{\mathrm{data}})+\mathrm{KL}(p_{\mathrm{data}}\|p_\theta).$$

2. The GAN combined objective at $D^*$ is $\mathrm{KL}(p_\theta\|p_{\mathrm{data}})$ (reverse KL, part 1.4). Maximum likelihood / NLL is $\mathrm{KL}(p_{\mathrm{data}}\|p_\theta)$ up to the $\theta$-free entropy. A VAE minimizes $-\mathrm{ELBO}\ge-\log p_\theta(x)$, since $\log p_\theta(x)=\mathrm{ELBO}+\mathrm{KL}(q_\phi(z|x)\|p_\theta(z|x))$ and KL $\ge0$ (from $-\log u\ge1-u$): it targets the forward KL / NLL only through this upper bound. Even without the gap, forward KL $\neq$ reverse KL (mode-covering vs mode-seeking).

**Answer.** NLL $=H(p_{\mathrm{data}})+\mathrm{KL}(p_{\mathrm{data}}\|p_\theta)$. No: VAE $\approx$ forward KL (via an upper bound); the GAN objective of 1.4 $=$ reverse KL.

## Problem 2. f-GAN and variational divergence estimation

For convex $f:(0,\infty)\to\mathbb{R}$ with $f(1)=0$, $D_f(P\|Q_\theta)=\mathbb{E}_{x\sim Q_\theta}[f(p(x)/q_\theta(x))]$. Fenchel conjugate $f^*(t)=\sup_{u>0}\{ut-f(u)\}$ yields $D_f(P\|Q_\theta)\ge\sup_T\{\mathbb{E}_P[T]-\mathbb{E}_{Q_\theta}[f^*(T)]\}$. Take $f(u)=(u-1)^2$. Assume strictly positive densities on a common support and enough capacity for a pointwise optimal $T$.

### 2.1 Identifying the divergence

**Question.** Verify $f(u)=(u-1)^2$ is convex with $f(1)=0$. Substitute into $D_f$ and show $D_f(P\|Q_\theta)=\int (p-q_\theta)^2/q_\theta\,dx$ (Pearson $\chi^2$).

**Write.**

1. $f(u)=(u-1)^2$ is a square of an affine map, hence convex; $f''(u)=2\ge 0$. Also $f(1)=0$.

2. $$D_f(P\|Q_\theta)=\mathbb{E}_{Q_\theta}\Bigl[\Bigl(\frac{p}{q_\theta}-1\Bigr)^2\Bigr]=\int q_\theta\Bigl(\frac{p-q_\theta}{q_\theta}\Bigr)^2 dx=\int\frac{(p-q_\theta)^2}{q_\theta}\,dx.$$

**Answer.** $f$ is convex, $f(1)=0$, and $D_f=\int(p-q_\theta)^2/q_\theta\,dx$ (Pearson $\chi^2$).

### 2.2 Fenchel conjugate

**Question.** From $f^*(t)=\sup_{u>0}\{ut-(u-1)^2\}$, show $f^*(t)=t+t^2/4$ for $t\ge -2$, and determine $f^*(t)$ for $t<-2$. Hint: respect $u>0$.

**Write.**

1. $g'(u)=t-2(u-1)=0\implies u=1+t/2$. Second derivative $g''(u)=-2<0$, so this is a maximum when it is feasible.

2. Plug $u^*=1+t/2>0$: $$f^*(t)=t\Bigl(1+\frac{t}{2}\Bigr)-\Bigl(\frac{t}{2}\Bigr)^2=t+\frac{t^2}{2}-\frac{t^2}{4}=t+\frac{t^2}{4}.$$ Continuity gives the same formula at $t=-2$: $f^*(-2)=-2+1=-1$.

3. Then $u^*=1+t/2<0$ is outside $(0,\infty)$. On $(0,\infty)$, $g'(u)=t-2(u-1)<t-2(0-1)=t+2<0$, so $g$ is strictly decreasing and the supremum is approached as $u\to 0^+$: $f^*(t)=\lim_{u\downarrow 0}(ut-(u-1)^2)=-1$.

**Answer.** $f^*(t)=t+t^2/4$ ($t\ge -2$); $f^*(t)=-1$ ($t<-2$).

### 2.3 Variational f-GAN objective

**Question.** Restrict $T(x)\ge -2$. Substitute $f^*(T)$ into the variational bound and show the f-GAN objective is $\min_\theta\sup_{T\ge -2}\{\mathbb{E}_P[T]-\mathbb{E}_{Q_\theta}[T]-\tfrac14\mathbb{E}_{Q_\theta}[T^2]\}$. Briefly explain the roles of the generator and of $T$.

**Write.**

1. Variational lower bound: $\sup_T\{\mathbb{E}_P[T]-\mathbb{E}_{Q_\theta}[f^*(T)]\}$. With $T\ge -2$, $f^*(T)=T+T^2/4$, hence $$\mathbb{E}_P[T]-\mathbb{E}_{Q_\theta}\Bigl[T+\frac{T^2}{4}\Bigr]=\mathbb{E}_P[T]-\mathbb{E}_{Q_\theta}[T]-\frac14\mathbb{E}_{Q_\theta}[T^2].$$

2. The variational network $T$ maximizes this expression (best lower bound / critic for Pearson $\chi^2$). The generator parameters $\theta$ (hence $Q_\theta$) minimize the resulting value, pushing $Q_\theta$ toward $P$ in $D_f$.

**Answer.** Objective $\min_\theta\sup_{T\ge -2}\{\mathbb{E}_P T-\mathbb{E}_{Q}T-\tfrac14\mathbb{E}_{Q}T^2\}$; $T$ maximizes, $\theta$ minimizes $D_f$.

### 2.4 Optimal variational function

**Question.** By maximizing the part-2.3 objective pointwise, show $T^*(x)=2(p(x)/q_\theta(x)-1)$, verify $T^*\ge -2$, and show the optimal value equals $\int(p-q_\theta)^2/q_\theta\,dx$.

**Write.**

1. Integrand density: $p(x)T-q_\theta(x)(T+T^2/4)$. Derivative in $T$: $p-q_\theta(1+T/2)$. Set to $0$: $$T^*=2\Bigl(\frac{p}{q_\theta}-1\Bigr).$$ Second derivative $-q_\theta/2<0$, so maximum.

2. Since $p/q_\theta>0$, $T^*=2(p/q_\theta-1)>-2$, so $T^*$ is feasible under $T\ge -2$.

3. With $r=p/q_\theta$, $T^*=2(r-1)$: per unit $q_\theta$, $rT^*-T^*-\tfrac14(T^*)^2=(r-1)T^*-\tfrac14(T^*)^2=2(r-1)^2-(r-1)^2=(r-1)^2$. Multiply by $q_\theta$: $(p-q_\theta)^2/q_\theta$. Integrating gives $D_f(P\|Q_\theta)$.

**Answer.** $T^*=2(p/q_\theta-1)\ge -2$, and $\sup_T=\int(p-q_\theta)^2/q_\theta\,dx=D_f$.

## Problem 3. Conditional GANs and auxiliary classification

Labeled data $(x,c)\sim p_{\mathrm{data}}(x,c)$, $c\in\{1,\ldots,C\}$. Generator gets $(z,c)$ and forms $\tilde x=G_\theta(z,c)$, inducing $p_G(x,c)=p(c)\,p_G(x\mid c)$. AC-GAN discriminator outputs $D_{\mathrm{adv}}(x)\in(0,1)$ and $D_{\mathrm{class}}(c\mid x)$ (softmax).

### 3.1 Conditional and joint distributions

**Question.** Explain the difference between $p_G(x\mid c)$ and $p_G(x,c)$. If the generator perfectly learns every class-conditional, what condition on $p(c)$ guarantees $p_G(x,c)=p_{\mathrm{data}}(x,c)$?

**Write.**

1. $p_G(x\mid c)$ is the law of images given a fixed label (what $G_\theta(\cdot,c)$ produces as $z$ varies). $p_G(x,c)=p(c)p_G(x\mid c)$ is the joint of a randomly drawn label and the corresponding image.

2. If $p_G(x\mid c)=p_{\mathrm{data}}(x\mid c)$ for every $c$, then $p_G(x,c)=p(c)p_{\mathrm{data}}(x\mid c)$. This equals $p_{\mathrm{data}}(x,c)=p_{\mathrm{data}}(c)p_{\mathrm{data}}(x\mid c)$ for all $(x,c)$ iff $p(c)=p_{\mathrm{data}}(c)$ for all $c$.

**Answer.** $p_G(x\mid c)$ vs joint $p(c)p_G(x\mid c)$; need $p(c)=p_{\mathrm{data}}(c)$ to match joints given perfect conditionals.

### 3.2(a) Adversarial and classification losses

**Question.** Explain why the four losses $L_{\mathrm{adv}}(D)$, $L_{\mathrm{adv}}(G)$, $L_{\mathrm{class}}(D)$, $L_{\mathrm{class}}(G)$ are reasonable. In particular, why does $G$ use $-\log D_{\mathrm{adv}}(G_\theta(z,c))$ rather than $-\log(1-D_{\mathrm{adv}}(G_\theta(z,c)))$?

**Write.**

1. $D$ (real/fake): binary cross-entropy $-y\log D-(1-y)\log(1-D)$ with $y=1$ on real $x$ and $y=0$ on fakes $G_\theta(z,c)$ gives exactly $L_{\mathrm{adv}}(D)$. Example: $D(\text{real})=0.9$, $D(\text{fake})=0.2$ costs $-\ln0.9-\ln0.8=0.329$; a fooled $D$ ($0.1$, $0.8$) costs $3.912$.

2. $G$ (real/fake): it wants fakes called real, so use the same BCE with flipped target $y=1$: $L_{\mathrm{adv}}(G)=-\mathbb{E}[\log D_{\mathrm{adv}}(G_\theta(z,c))]$.

3. Why not the minimax term: $G$ in minimax minimizes $\log(1-D)$ (literally minimizing $-\log(1-D)$ would help $D$). With $D_{\mathrm{adv}}(G)=\sigma(h)$, from 1.3: $d\ell_{\mathrm{MM}}/dh=-\sigma(h)$, $d\ell_{\mathrm{NS}}/dh=-(1-\sigma(h))$. At $D_{\mathrm{adv}}(G)=0.01$: $-0.01$ vs $-0.99$ (factor $99$), so minimax saturates exactly when $D$ is rejecting the fakes, while $-\log D$ keeps a gradient.

4. Class head (softmax, categorical cross-entropy $-\log D_{\mathrm{class}}(c\mid x)$): $L_{\mathrm{class}}(D)$ is the log-loss on real labeled pairs $(x,c)$; $L_{\mathrm{class}}(G)$ is the same log-loss on $G_\theta(z,c)$ with the label $c$ that was requested, so it is small only when the generated image is recognised as class $c$. (For $C=10$: uniform guess $2.303$, $0.9$ on the true class $0.105$.)

**Answer.** Four losses = BCE real/fake ($y=1$ real, $0$ fake) + CCE class for $D$; BCE with flipped target ($-\log D_{\mathrm{adv}}(G)$) + CCE on the requested label for $G$. NS because the logit slope is $-(1-\sigma(h))\approx-1$ at $D\approx0$ versus $-\sigma(h)\approx0$ for minimax (e.g. $-0.99$ vs $-0.01$).

### 3.2(b) Role of $\lambda$

**Question.** For $L(D)=L_{\mathrm{adv}}(D)+\lambda L_{\mathrm{class}}(D)$ and $L(G)=L_{\mathrm{adv}}(G)+\lambda L_{\mathrm{class}}(G)$, explain $\lambda$ and what happens if it is very small or very large.

**Write.**

1. $\lambda>0$ weights how much the auxiliary classifier objective matters relative to the real/fake game.

2. Small $\lambda$: classification signal is weak: generator may produce realistic images that ignore $c$ (class leakage / wrong class), and $D_{\mathrm{class}}$ may underfit.

3. Large $\lambda$: class accuracy dominates: generator may emit easy-to-classify but low-diversity or artifacty samples; discriminator capacity is spent on labels rather than detecting fakes, weakening the adversarial signal. $D_{\mathrm{class}}$ sees only real images, so $G$ can also find unrealistic images it labels $c$ confidently.

**Answer.** $\lambda$ trades realism vs class consistency; too small $\Rightarrow$ ignore labels; too large $\Rightarrow$ class-easy but poor/collapsed images.

### 3.3(a) Class coverage

**Question.** Explain how conditioning on labels and using the classification loss can help prevent the generator from ignoring certain classes.

**Write.**

1. Sampling $c\sim p(c)$ and feeding it to $G$ means every mini-batch can request underrepresented classes explicitly, rather than hoping noise $z$ alone discovers them.

2. $L_{\mathrm{class}}(G)$ penalizes $G(z,c)$ that $D_{\mathrm{class}}$ does not assign to $c$. Ignoring a class makes that loss large whenever that $c$ is requested, so gradient pressure restores coverage across labels.

**Answer.** Feeding $c$ + $L_{\mathrm{class}}(G)$ punishes class omission whenever that label is requested.

### 3.3(b) Within-class diversity

**Question.** Does the classification loss guarantee diversity within each class? Could $G$ emit the same realistic image for every $z$ at fixed $c$ yet keep $L_{\mathrm{class}}$ small? Explain.

**Write.**

1. $L_{\mathrm{class}}(G)$ depends on $(G(z,c),c)$ only through $D_{\mathrm{class}}(c\mid G(z,c))$. Any set of images that are confidently labeled $c$ can achieve small loss, including a Dirac mass on one good prototype.

2. Yes: fix $c$ and set $G(z,c)=x_c^\star$ independent of $z$, with $x_c^\star$ a realistic class-$c$ image. Then $L_{\mathrm{class}}(G)$ can be near zero while within-class diversity is zero. $D_{\mathrm{adv}}(x)$ does not see $c$, so it only constrains the mixture $\sum_c p(c)p_G(x\mid c)$, not each class.

**Answer.** No: classification can be small under within-class mode collapse to one prototype image per label.

## Problem 4. From divergence limitations to Wasserstein GANs

Let $p_\theta=\mathcal{N}(\theta,\varepsilon^2)$ and $p_{\mathrm{data}}=\mathcal{N}(\theta_0,\varepsilon^2)$ on $\mathbb{R}$. Unless stated otherwise, fix $\theta\neq\theta_0$ and consider $\varepsilon\to 0^+$ (approaching $\delta_\theta$ and $\delta_{\theta_0}$).

### 4.1 KL between concentrated Gaussians

**Question.** Show $\mathrm{KL}(p_\theta\|p_{\mathrm{data}})=(\theta-\theta_0)^2/(2\varepsilon^2)$. Hint: $\mathbb{E}_{p_\theta}[X]=\theta$.

**Write.**

1. Both have density $(2\pi\varepsilon^2)^{-1/2}\exp(-(x-m)^2/(2\varepsilon^2))$. So $$\log\frac{p_\theta(x)}{p_{\mathrm{data}}(x)}=\frac{-(x-\theta)^2+(x-\theta_0)^2}{2\varepsilon^2}=\frac{2x(\theta-\theta_0)-(\theta^2-\theta_0^2)}{2\varepsilon^2}.$$

2. $$\mathrm{KL}=\mathbb{E}_{p_\theta}\Bigl[\frac{2X(\theta-\theta_0)-(\theta^2-\theta_0^2)}{2\varepsilon^2}\Bigr]=\frac{2\theta(\theta-\theta_0)-(\theta^2-\theta_0^2)}{2\varepsilon^2}=\frac{(\theta-\theta_0)^2}{2\varepsilon^2},$$ using $\mathbb{E}[X]=\theta$.

**Answer.** $\mathrm{KL}(p_\theta\|p_{\mathrm{data}})=(\theta-\theta_0)^2/(2\varepsilon^2)$.

### 4.2 Separation pathology

**Question.** Differentiate the KL from 4.1 in $\theta$. What happens to the divergence and $|\partial_\theta\mathrm{KL}|$ as $\varepsilon\to 0^+$? Why does this make generator steps hard?

**Write.**

1. $\partial_\theta\mathrm{KL}=(\theta-\theta_0)/\varepsilon^2$. As $\varepsilon\to 0^+$ with $\theta\neq\theta_0$ fixed, $\mathrm{KL}\to+\infty$ and $|\partial_\theta\mathrm{KL}|\to+\infty$.

2. The landscape becomes extremely steep away from $\theta_0$ and infinite in the disjoint-support limit. Step sizes that are stable for moderate $\varepsilon$ either explode or, if manually shrunk, make no progress; there is no gentle slope connecting separated point masses under KL.

**Answer.** KL and $|\partial_\theta\mathrm{KL}|$ both $\to\infty$ as $\varepsilon\to 0^+$ ($\theta\neq\theta_0$), making stable generator steps difficult.

### 4.3 Why constrain the critic?

**Question.** For $L_D=\mathbb{E}_{p_\theta}[D_\phi]-\mathbb{E}_{p_{\mathrm{data}}}[D_\phi]$ and $L_G=-\mathbb{E}_{p_\theta}[D_\phi]$, in the point-mass limit express $L_D$ via $D_\phi(\theta),D_\phi(\theta_0)$. Show unrestricted $D_\phi$ makes $L_D$ unbounded below when $\theta\neq\theta_0$ (e.g.\ $D_a(x)=ax$). Explain why dropping the probability constraint alone is not enough.

**Write.**

1. As $\varepsilon\to 0^+$, $L_D\to D_\phi(\theta)-D_\phi(\theta_0)$.

2. For $D_a(x)=ax$, $L_D\to a(\theta-\theta_0)$. If $\theta>\theta_0$, take $a\to-\infty$; if $\theta<\theta_0$, take $a\to+\infty$. In either case $L_D\to-\infty$. So an unrestricted real-valued critic can drive $L_D$ arbitrarily negative and never defines a useful distance. (Exact for every $\varepsilon$: $\mathbb{E}[aX]=a\,\mathbb{E}[X]$.)

3. Removing the $(0,1)$ sigmoid constraint is not enough: without restricting the critic class, the ``max critic / min generator'' game is ill-posed. WGAN will add a Lipschitz constraint next.

**Answer.** $L_D\to D(\theta)-D(\theta_0)$; unrestricted critics make this $-\infty$; need a constraint (Lipschitz), not only real-valued outputs.

### 4.4(a) Wasserstein distance for point masses

**Question.** Under $|D(x)-D(y)|\le|x-y|$, show $L_D\ge -|\theta-\theta_0|$ in the point-mass limit. Find a linear critic achieving the bound and conclude $W_1(\delta_{\theta_0},\delta_\theta)=|\theta-\theta_0|$.

**Write.**

1. In the limit $L_D=D(\theta)-D(\theta_0)\ge -|D(\theta)-D(\theta_0)|\ge -|\theta-\theta_0|$ (1-Lipschitz).

2. Take $D(x)=-s\,x$ with $s=\mathrm{sign}(\theta-\theta_0)$ (slope $\mp1$, so 1-Lipschitz). Then $L_D=D(\theta)-D(\theta_0)=-s(\theta-\theta_0)=-|\theta-\theta_0|$: the bound is attained.

3. KR dual: $W_1=\sup_{\mathrm{Lip}\le1}\{\mathbb{E}_{p_{\mathrm{data}}}D-\mathbb{E}_{p_\theta}D\}=-\inf_{\mathrm{Lip}\le1}L_D=|\theta-\theta_0|$.

**Answer.** $L_D\ge-|\theta-\theta_0|$, attained by $D(x)=-\mathrm{sign}(\theta-\theta_0)\,x$; $W_1(\delta_{\theta_0},\delta_\theta)=|\theta-\theta_0|$.

### 4.4(b) Generator signal under an optimal critic

**Question.** Let $\bar\theta\neq\theta_0$ be the current generator parameter. Using an optimal critic for $\bar\theta$, compute $\partial L_G/\partial\theta$ at $\theta=\bar\theta$ with critic held fixed, show it equals $\mathrm{sign}(\bar\theta-\theta_0)$, explain why GD moves toward the data, and compare with KL as $\varepsilon\to 0^+$.

**Write.**

1. The Kantorovich--Rubinstein form is $W_1=\sup_{\mathrm{Lip}(D)\le 1}\bigl(\mathbb{E}_{p_{\mathrm{data}}}[D]-\mathbb{E}_{p_\theta}[D]\bigr)$. With generator loss $L_G=-\mathbb{E}_{p_\theta}[D]$ and a frozen optimal critic, in the point-mass limit $L_G=-D(\theta)$. An optimal $1$-Lipschitz critic that saturates $W_1=|\bar\theta-\theta_0|$ is $D^*(x)=-\mathrm{sign}(\bar\theta-\theta_0)\,x$ (the critic of 4.4(a) with $\theta\to\bar\theta$; affine shift irrelevant): it increases toward the data atom. Then $D^{*\prime}=-\mathrm{sign}(\bar\theta-\theta_0)$, so $$\frac{\partial L_G}{\partial\theta}\Big|_{\theta=\bar\theta}=-D^{*\prime}(\bar\theta)=\mathrm{sign}(\bar\theta-\theta_0).$$

2. GD on $L_G$ updates $\theta\leftarrow\theta-\eta\,\mathrm{sign}(\bar\theta-\theta_0)$. If $\bar\theta>\theta_0$, the step decreases $\theta$; if $\bar\theta<\theta_0$, it increases $\theta$. So the parameter moves toward $\theta_0$.

3. As $\varepsilon\to 0^+$, $W_1\to|\theta-\theta_0|$ stays finite and $\partial L_G/\partial\theta$ stays $\pm 1$ (informative, non-exploding); for equal-width Gaussians $W_1=|\theta-\theta_0|$ for every $\varepsilon$. KL and $|\partial_\theta\mathrm{KL}|$ both diverge (4.1–4.2). Wasserstein therefore still provides a usable training signal when distributions are highly concentrated and separated.

**Answer.** $\partial L_G/\partial\theta|_{\bar\theta}=\mathrm{sign}(\bar\theta-\theta_0)$; GD moves toward $\theta_0$; $W_1$ and its gradient stay well-behaved unlike KL as $\varepsilon\to 0^+$.

# DGM 25855 — Homework 3 theoretical solutions

Solutions for Problems 1–4 (all subparts). Each part states what is asked; gives a notation hint and an italic watch-the-notation box; paraphrases the idea in words; sometimes adds a picture or real-world analogy; works a small example; derives the result step by step with the reason for each step; checks a corner case; and ends with the conclusion. Handout: `DGM-HW03.pdf` (due Azar 20).

## Problem 1. Gradient saturation and divergence minimization

A GAN has generator $G_\theta$ and discriminator $D_\phi$. Let $p_\theta$ be the pushforward of $z\sim\mathcal{N}(0,I)$ through $x=G_\theta(z)$. The discriminator minimizes $L_D(\phi;\theta)=-\mathbb{E}_{x\sim p_{\mathrm{data}}}[\log D_\phi(x)]-\mathbb{E}_{x\sim p_\theta}[\log(1-D_\phi(x))]$. Assume enough capacity to attain the pointwise optimum, and that the densities/expectations below are well defined.

### 1.1 Optimal discriminator

**Question.** For fixed $\theta$, show that an optimal discriminator is $D^*(x)=\dfrac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x)+p_\theta(x)}$. Hint: minimize the loss pointwise in $D_\phi(x)$.

*What is being asked.* I need the best score $D(x)\in(0,1)$ at each $x$, treating the two densities as fixed numbers. This is a 1-D calculus problem, not a neural-net argument.

**Notation hint.** $p_{\mathrm{data}}$ is the real data density, $p_\theta$ the generator density, $D_\phi(x)\in(0,1)$ the discriminator probability that $x$ is real. The optimum is denoted $D^*$.

*Watch the notation.* Optimize pointwise in the scalar $d=D(x)$; do not treat this as a constrained variational problem over networks until after the calculus step.

**In words.** At each location $x$, balance how much density comes from data vs the generator. The best coin-flip probability that ``this point is real'' is the data share of the total density.

**Picture / real-world.** Picture two overlapping histograms. Where data is taller, $D^*$ is near 1; where they match, $D^*=1/2$.

**Warm-up.** Warm-up: if $p_{\mathrm{data}}(x)=0.6$ and $p_\theta(x)=0.2$ at a point, then $D^*=0.6/(0.6+0.2)=0.75$. If the densities are equal, $D^*=1/2$.

**Derivation.**

1. **Pointwise objective.** Write expectations as integrals. The integrand depending on the value $d=D_\phi(x)\in(0,1)$ is $$J(d)=-p_{\mathrm{data}}(x)\log d-p_\theta(x)\log(1-d)$$ (up to the measure $dx$). Minimizing $L_D$ is equivalent to minimizing $J(d)$ separately at each $x$.

   *No coupling across $x$ once densities are fixed, so calculus in one variable $d$ is enough.*

2. **Critical point.** Differentiate: $J'(d)=-p_{\mathrm{data}}(x)/d+p_\theta(x)/(1-d)$. Set $J'(d)=0$: $$p_{\mathrm{data}}(x)(1-d)=p_\theta(x)\,d\implies d=\frac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x)+p_\theta(x)}.$$

   *Clearing denominators is valid for $d\in(0,1)$ when both densities are finite.*

3. **Second-derivative check.** $J''(d)=p_{\mathrm{data}}(x)/d^2+p_\theta(x)/(1-d)^2>0$ whenever at least one density is positive, so the critical point is a minimum. At the boundary $d\to 0^+$ or $1^-$, $J\to+\infty$ if the corresponding density is positive, so the interior critical point is the global minimizer.

   *Convexity of $-p\log d-q\log(1-d)$ in $d$ is the same reason logistic loss is convex.*

**Corner case.** If $p_{\mathrm{data}}(x)=p_\theta(x)=0$ the integrand is zero for every $d$; any value is optimal. If only one density is positive, $D^*$ hits $0$ or $1$ and the log terms need the usual conventions for $0\log 0$. Further: Put $D^*$ back into $L_D$. With $m=\tfrac12(p_{\mathrm{data}}+p_\theta)$ we have $D^*=p_{\mathrm{data}}/(2m)$, so $-\mathbb{E}_{p_{\mathrm{data}}}[\log D^*]=\log 2-\mathrm{KL}(p_{\mathrm{data}}\|m)$, and likewise $-\mathbb{E}_{p_\theta}[\log(1-D^*)]=\log 2-\mathrm{KL}(p_\theta\|m)$. Adding, $L_D(D^*)=2\log 2-2\,\mathrm{JS}(p_{\mathrm{data}}\|p_\theta)$ with $\mathrm{JS}(p\|q)=\tfrac12\mathrm{KL}(p\|m)+\tfrac12\mathrm{KL}(q\|m)$. So the best achievable discriminator loss is largest ($2\log 2\approx 1.386$) exactly when the two densities coincide (I checked this numerically on two Gaussians). This is the minimax picture in the GAN lecture (Presentation 6).

**Putting it together.** $D^*(x)=\dfrac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x)+p_\theta(x)}$ pointwise minimizes $L_D$ for fixed $\theta$.

### 1.2 Density-ratio estimation

**Question.** Suppose $D_\phi(x)=\sigma(h_\phi(x))$ with $\sigma(t)=1/(1+e^{-t})$. Show that at the optimum $h_\phi(x)=\log\dfrac{p_{\mathrm{data}}(x)}{p_\theta(x)}$ wherever both densities are positive.

*What is being asked.* I already know $D^*$. Invert the sigmoid to recover the logit $h$.

**Notation hint.** $\sigma(h)=1/(1+e^{-h})$ maps logits $h\in\mathbb{R}$ to probabilities. The logit of $D^*$ is the log density ratio.

*Watch the notation.* Ratio is $p_{\mathrm{data}}/p_\theta$, not the reverse. Sigmoid inverse is $\mathrm{logit}(D)=\log(D/(1-D))$.

**In words.** Once you know the optimal probability, undo the sigmoid to read the log-odds; those log-odds equal how many times more likely the data density is than the generator density.

**Warm-up.** Warm-up: $\sigma(h)=0.75\implies h=\log(0.75/0.25)=\log 3$. With the densities from 1.1, $p_{\mathrm{data}}/p_\theta=3$, matching.

**Derivation.**

1. **Invert the sigmoid.** Let $D=\sigma(h)=1/(1+e^{-h})$. Then $D(1+e^{-h})=1\implies e^{-h}=(1-D)/D\implies h=\log\dfrac{D}{1-D}$.

   *This is the logit transform; it is a bijection $(0,1)\leftrightarrow\mathbb{R}$.*

2. **Plug in $D^*$.** With $D^*=p_{\mathrm{data}}/(p_{\mathrm{data}}+p_\theta)$, $$1-D^*=\frac{p_\theta}{p_{\mathrm{data}}+p_\theta},\qquad \frac{D^*}{1-D^*}=\frac{p_{\mathrm{data}}}{p_\theta}.$$ Hence $h^*=\log(p_{\mathrm{data}}/p_\theta)$ wherever both densities are positive.

   *Positivity avoids $\log 0$ and division by zero.*

**Corner case.** If $p_\theta(x)=0$ but $p_{\mathrm{data}}(x)>0$, then $D^*=1$ and the logit diverges to $+\infty$ — the network can only approximate large logits.

**Putting it together.** At optimum, $h_\phi(x)=\log(p_{\mathrm{data}}(x)/p_\theta(x))$ (density-ratio logit).

### 1.3 Gradient saturation

**Question.** For $L_{\mathrm{MM}}(\theta;\phi)=\mathbb{E}_{z\sim p(z)}[\log(1-D_\phi(G_\theta(z)))]$ and $L_{\mathrm{NS}}(\theta;\phi)=-\mathbb{E}_{z\sim p(z)}[\log D_\phi(G_\theta(z))]$, fix $z$ and write $h=h_\phi(G_\theta(z))$. Compute per-sample derivatives w.r.t.\ $h$. If $D_\phi(G_\theta(z))\approx 0$, compare them and explain why the non-saturating objective is preferred.

*What is being asked.* I am differentiating the scalar losses as functions of the logit $h$, not yet back through $G_\theta$. Saturation means the MM gradient vanishes when the discriminator is confident that a fake is fake.

**Notation hint.** $L_{\mathrm{MM}}$ is minimax / saturating; $L_{\mathrm{NS}}$ is non-saturating. $h$ is the discriminator logit on a fake sample.

*Watch the notation.* Derivatives are w.r.t.\ $h$, not yet $\theta$. Saturation means MM gradient $\approx 0$ when $D\approx 0$ on fakes.

**In words.** When the discriminator is sure a fake is fake, telling the generator ``minimize $\log(1-D)$'' (the minimax loss) gives almost no nudge. Telling it ``minimize $-\log D$'' (i.e.\ maximize $\log D$) still pulls hard toward looking real.

**Picture / real-world.** Think of a teacher who already gave a 0/100: the saturating loss shrugs; the non-saturating loss still says ``move toward looking like an A.''

**Warm-up.** Warm-up: take $h=-5$, so $D=\sigma(-5)\approx 0.0067$ (the discriminator is 99.3% sure the sample is fake). MM: loss $\log(1-D)\approx -0.0067$, slope $-\sigma(h)\approx -0.0067$. NS: loss $-\log D\approx 5.007$, slope $-(1-\sigma(h))\approx -0.993$. So right where the generator is losing, the MM slope is about 150 times smaller than the NS slope.

**Derivation.**

1. **Express losses through $\sigma$.** Per-sample MM: $\ell_{\mathrm{MM}}(h)=\log(1-\sigma(h))$. Per-sample NS: $\ell_{\mathrm{NS}}(h)=-\log\sigma(h)$. Use $\sigma'(h)=\sigma(h)(1-\sigma(h))$.

   *Chain rule only needs the sigmoid derivative identity.*

2. **Derivatives.** $$\frac{d\ell_{\mathrm{MM}}}{dh}=\frac{-\sigma'(h)}{1-\sigma(h)}=-\sigma(h),\qquad \frac{d\ell_{\mathrm{NS}}}{dh}=-\frac{\sigma'(h)}{\sigma(h)}=-(1-\sigma(h)).$$

   *Algebra: $-\sigma(1-\sigma)/(1-\sigma)=-\sigma$ when $\sigma\neq 1$; $-\sigma(1-\sigma)/\sigma=-(1-\sigma)$ when $\sigma\neq 0$.*

3. **Saturation regime.** If $D=\sigma(h)\approx 0$, then $d\ell_{\mathrm{MM}}/dh\approx 0$ while $d\ell_{\mathrm{NS}}/dh\approx -1$. Minimizing NS still pushes $h$ up (generator tries to look real). Minimizing MM gives almost no signal: the discriminator already ``won,'' so the generator gradient saturates.

   *Early training often has a strong discriminator; NS avoids vanishing generator updates.*

**Corner case.** If $D\approx 1$ (generator already fools $D$), NS has small gradient magnitude $1-D\approx 0$ while MM has gradient $\approx -1$; the interesting failure mode for vanilla MM is the $D\approx 0$ side.

**Putting it together.** $\partial\ell_{\mathrm{MM}}/\partial h=-\sigma(h)$, $\partial\ell_{\mathrm{NS}}/\partial h=-(1-\sigma(h))$. When $D\approx 0$, MM saturates and NS stays $O(1)$, so NS is preferred.

### 1.4 Divergence minimization

**Question.** For $L_G(\theta;\phi)=\mathbb{E}_{x\sim p_\theta}[\log(1-D_\phi(x))]-\mathbb{E}_{x\sim p_\theta}[\log D_\phi(x)]$, show that with $D=D^*$ one has $L_G(\theta;D^*)=\mathrm{KL}(p_\theta\|p_{\mathrm{data}})$, assuming $p_\theta\ll p_{\mathrm{data}}$ and the KL is finite.

*What is being asked.* Substitute the closed form $D^*$ into $L_G$ and recognize a KL integrand.

**Notation hint.** $L_G$ here combines both $\log(1-D)$ and $-\log D$ under $p_\theta$. Reverse KL is $\mathrm{KL}(p_\theta\|p_{\mathrm{data}})$.

*Watch the notation.* Argument order in KL matters: this is generator-on-the-left (mode-seeking) KL, not data-on-the-left.

**In words.** Plug the optimal discriminator into that combined generator loss and the integrand becomes exactly the reverse-KL integrand.

**Warm-up.** Warm-up: if $p_\theta=p_{\mathrm{data}}$, then $D^*=1/2$ and $L_G=\log(1/2)-\log(1/2)=0=\mathrm{KL}$.

**Derivation.**

1. **Substitute $D^*$.** With $D^*=p_{\mathrm{data}}/(p_{\mathrm{data}}+p_\theta)$, $$1-D^*=\frac{p_\theta}{p_{\mathrm{data}}+p_\theta},\qquad \frac{1-D^*}{D^*}=\frac{p_\theta}{p_{\mathrm{data}}}.$$ Hence $$\log(1-D^*)-\log D^*=\log\frac{p_\theta}{p_{\mathrm{data}}}.$$

   *Same ratio algebra as in 1.2, rearranged.*

2. **Take expectation under $p_\theta$.** $$L_G(\theta;D^*)=\mathbb{E}_{x\sim p_\theta}\Bigl[\log\frac{p_\theta(x)}{p_{\mathrm{data}}(x)}\Bigr]=\mathrm{KL}(p_\theta\|p_{\mathrm{data}}).$$ Absolute continuity $p_\theta\ll p_{\mathrm{data}}$ keeps the log density ratio finite $p_\theta$-a.e.

   *Definition of KL as $\mathbb{E}_{p_\theta}[\log(p_\theta/p_{\mathrm{data}})]$.*

**Corner case.** If $p_\theta$ puts mass where $p_{\mathrm{data}}=0$, KL is infinite and the substitution is not justified — matching the assumption in the handout. Also remember this is an identity at $D=D^*$ for the current $\theta$; during training $D$ is only an approximation, so the generator sees a noisy estimate of this reverse KL.

**Putting it together.** $L_G(\theta;D^*)=\mathrm{KL}(p_\theta\|p_{\mathrm{data}})$.

### 1.5 Comparison with VAEs

**Question.** Show $-\mathbb{E}_{x\sim p_{\mathrm{data}}}[\log p_\theta(x)]=\mathrm{KL}(p_{\mathrm{data}}\|p_\theta)+H(p_{\mathrm{data}})$ with $H(p_{\mathrm{data}})=-\mathbb{E}_{p_{\mathrm{data}}}[\log p_{\mathrm{data}}(x)]$ independent of $\theta$. Does a VAE (ELBO) and a GAN with the combined generator objective of part 1.4 (the handout writes ``part 4'') optimize the same objective? Explain.

*What is being asked.* Expand the cross-entropy identity, then compare KL directions and the fact that VAEs optimize a bound, not the KL the GAN sees.

**Notation hint.** Forward KL $\mathrm{KL}(p_{\mathrm{data}}\|p_\theta)$ appears in MLE. $H(p_{\mathrm{data}})$ is data entropy, constant in $\theta$.

*Watch the notation.* VAE optimizes an ELBO upper bound on NLL, not the reverse KL from 1.4. Forward $\neq$ reverse.

**In words.** Maximum likelihood cares about putting mass everywhere the data lives (forward KL). The GAN objective in 1.4 cares about not putting generator mass where data is thin (reverse KL). VAEs chase the likelihood side, and only through a bound.

**Warm-up.** Warm-up: cross-entropy $H(p_{\mathrm{data}},p_\theta)=-\mathbb{E}_{p_{\mathrm{data}}}[\log p_\theta]=H(p_{\mathrm{data}})+\mathrm{KL}(p_{\mathrm{data}}\|p_\theta)$.

**Derivation.**

1. **Algebraic identity.** $$-\mathbb{E}_{p_{\mathrm{data}}}[\log p_\theta]=-\mathbb{E}_{p_{\mathrm{data}}}[\log p_{\mathrm{data}}]+\mathbb{E}_{p_{\mathrm{data}}}\Bigl[\log\frac{p_{\mathrm{data}}}{p_\theta}\Bigr]=H(p_{\mathrm{data}})+\mathrm{KL}(p_{\mathrm{data}}\|p_\theta).$$

   *Add and subtract $\mathbb{E}[\log p_{\mathrm{data}}]$ inside the expectation.*

2. **Different objectives.** The GAN combined objective at $D^*$ is $\mathrm{KL}(p_\theta\|p_{\mathrm{data}})$ (reverse KL). Maximum-likelihood / NLL is $\mathrm{KL}(p_{\mathrm{data}}\|p_\theta)$ up to the $\theta$-free entropy. A VAE minimizes $-\mathrm{ELBO}\ge -\log p_\theta(x)$ in expectation, i.e.\ it targets the forward KL / NLL only as an upper bound, with an extra variational gap: $\log p_\theta(x)=\mathrm{ELBO}(x)+\mathrm{KL}(q_\phi(z\mid x)\|p_\theta(z\mid x))$, and any KL is $\ge 0$ because $-\log u\ge 1-u$ gives $\mathrm{KL}(q\|p)=\mathbb{E}_q[-\log(p/q)]\ge\mathbb{E}_q[1-p/q]\ge 0$, so $-\mathrm{ELBO}\ge-\log p_\theta(x)$ and the gap is that second KL. Even ignoring that gap, forward KL $\neq$ reverse KL: they penalize different mismatches (mode-covering vs mode-seeking).

   *Same family of distributions can have $\mathrm{KL}(p\|q)\neq\mathrm{KL}(q\|p)$.*

**Corner case.** If supports mismatch, one KL can be infinite while the other is finite — another reason the objectives disagree.

**Putting it together.** NLL $=H(p_{\mathrm{data}})+\mathrm{KL}(p_{\mathrm{data}}\|p_\theta)$. No: VAE$\approx$forward KL (upper bound); GAN objective of 1.4 $=$ reverse KL.

## Problem 2. f-GAN and variational divergence estimation

For convex $f:(0,\infty)\to\mathbb{R}$ with $f(1)=0$, $D_f(P\|Q_\theta)=\mathbb{E}_{x\sim Q_\theta}[f(p(x)/q_\theta(x))]$. Fenchel conjugate $f^*(t)=\sup_{u>0}\{ut-f(u)\}$ yields $D_f(P\|Q_\theta)\ge\sup_T\{\mathbb{E}_P[T]-\mathbb{E}_{Q_\theta}[f^*(T)]\}$. Take $f(u)=(u-1)^2$. Assume strictly positive densities on a common support and enough capacity for a pointwise optimal $T$.

### 2.1 Identifying the divergence

**Question.** Verify $f(u)=(u-1)^2$ is convex with $f(1)=0$. Substitute into $D_f$ and show $D_f(P\|Q_\theta)=\int (p-q_\theta)^2/q_\theta\,dx$ (Pearson $\chi^2$).

*What is being asked.* Check the checklist for an $f$-divergence generator, then expand $f(p/q)$.

**Notation hint.** $f$-divergence generator $f$ must be convex with $f(1)=0$. Pearson $\chi^2$ is $\int(p-q)^2/q$.

*Watch the notation.* Expectation is under $Q_\theta$, not $P$. Expanding $(p/q-1)^2$ brings a $q$ in the denominator after multiplying by $q$.

**In words.** This particular $f$ turns the abstract $f$-divergence into a weighted squared density gap — the Pearson chi-squared.

**Warm-up.** Warm-up: $f''(u)=2>0$ so strictly convex; $f(1)=0$.

**Derivation.**

1. **Convexity and normalization.** $f(u)=(u-1)^2$ is a square of an affine map, hence convex; $f''(u)=2\ge 0$. Also $f(1)=0$.

   *Nonnegative second derivative is a sufficient convexity test on $(0,\infty)$.*

2. **Expand the definition.** $$D_f(P\|Q_\theta)=\mathbb{E}_{Q_\theta}\Bigl[\Bigl(\frac{p}{q_\theta}-1\Bigr)^2\Bigr]=\int q_\theta\Bigl(\frac{p-q_\theta}{q_\theta}\Bigr)^2 dx=\int\frac{(p-q_\theta)^2}{q_\theta}\,dx.$$

   *Multiply by $q_\theta/q_\theta$ inside the square.*

**Corner case.** If $q_\theta$ vanishes somewhere $p$ does not, the integral can explode — consistent with requiring common support / absolute continuity ideas.

**Putting it together.** $f$ is convex, $f(1)=0$, and $D_f=\int(p-q_\theta)^2/q_\theta\,dx$ (Pearson $\chi^2$).

### 2.2 Fenchel conjugate

**Question.** From $f^*(t)=\sup_{u>0}\{ut-(u-1)^2\}$, show $f^*(t)=t+t^2/4$ for $t\ge -2$, and determine $f^*(t)$ for $t<-2$. Hint: respect $u>0$.

*What is being asked.* Unconstrained maximizer of the quadratic, then project onto $u>0$.

**Notation hint.** Fenchel conjugate $f^*(t)=\sup_{u>0}(ut-f(u))$. Domain constraint $u>0$ changes the answer for very negative $t$.

*Watch the notation.* Do not drop $u>0$. For $t<-2$ the unconstrained maximizer is illegal; the sup is at the boundary $u\to 0^+$.

**In words.** Complete the square / take a derivative in $u$, then check whether that best $u$ is positive. If not, slide to the edge of the allowed set.

**Warm-up.** Warm-up: take $t=2$. The unconstrained best $u$ is $1+t/2=2>0$, giving $ut-(u-1)^2=4-1=3=t+t^2/4$. Now $t=-4$: the formula wants $u=1-2=-1<0$, which is illegal. At the legal point $u=0.01$ the value is $-0.04-0.98\approx-1.02$, and it climbs to $-1$ as $u\to 0^+$.

**Derivation.**

1. **Critical point in $u$.** $g'(u)=t-2(u-1)=0\implies u=1+t/2$. Second derivative $g''(u)=-2<0$, so this is a maximum when it is feasible.

   *Feasibility means $u>0$, i.e.\ $t>-2$ for a strict interior point; $t=-2$ gives $u=0^+$ boundary.*

2. **Case $t>-2$.** Plug $u^*=1+t/2>0$: $$f^*(t)=t\Bigl(1+\frac{t}{2}\Bigr)-\Bigl(\frac{t}{2}\Bigr)^2=t+\frac{t^2}{2}-\frac{t^2}{4}=t+\frac{t^2}{4}.$$ Continuity gives the same formula at $t=-2$: $f^*(-2)=-2+1=-1$.

   *Direct substitution into $ut-(u-1)^2$.*

3. **Case $t<-2$.** Then $u^*=1+t/2<0$ is outside $(0,\infty)$. On $(0,\infty)$, $g'(u)=t-2(u-1)<t-2(0-1)=t+2<0$, so $g$ is strictly decreasing and the supremum is approached as $u\to 0^+$: $f^*(t)=\lim_{u\downarrow 0}(ut-(u-1)^2)=-1$.

   *When the unconstrained max is left of $0$, the constrained max sits on the right boundary.*

**Corner case.** At $t=-2$ both formulas agree ($t+t^2/4=-1$), so one may write $f^*(t)=t+t^2/4$ for $t\ge -2$ and $f^*(t)=-1$ for $t<-2$.

**Putting it together.** $f^*(t)=t+t^2/4$ ($t\ge -2$); $f^*(t)=-1$ ($t<-2$).

### 2.3 Variational f-GAN objective

**Question.** Restrict $T(x)\ge -2$. Substitute $f^*(T)$ into the variational bound and show the f-GAN objective is $\min_\theta\sup_{T\ge -2}\{\mathbb{E}_P[T]-\mathbb{E}_{Q_\theta}[T]-\tfrac14\mathbb{E}_{Q_\theta}[T^2]\}$. Briefly explain the roles of the generator and of $T$.

*What is being asked.* Use the conjugate formula on the allowed set $T\ge -2$, then rearrange signs into a saddle-point.

**Notation hint.** Variational $T(x)$ is the critic network for $f$-GAN. Restriction $T\ge -2$ matches the conjugate domain piece.

*Watch the notation.* Signs: the objective has $-\mathbb{E}_Q[T]-\frac14\mathbb{E}_Q[T^2]$ plus $\mathbb{E}_P[T]$.

**In words.** Replace $f^*$ by $T+T^2/4$, rearrange, and you get a saddle problem: $T$ climbs, $\theta$ descends.

**Warm-up.** Warm-up: at $T=2$, $f^*(2)=2+1=3$; at the boundary $T=-2$, $f^*(-2)=-1$, where the two branches of 2.2 meet. So on $T\ge -2$ the single formula $T+T^2/4$ covers every value we allow, and $-f^*(T)=-T-T^2/4$.

**Derivation.**

1. **Substitute conjugate.** Variational lower bound: $\sup_T\{\mathbb{E}_P[T]-\mathbb{E}_{Q_\theta}[f^*(T)]\}$. With $T\ge -2$, $f^*(T)=T+T^2/4$, hence $$\mathbb{E}_P[T]-\mathbb{E}_{Q_\theta}\Bigl[T+\frac{T^2}{4}\Bigr]=\mathbb{E}_P[T]-\mathbb{E}_{Q_\theta}[T]-\frac14\mathbb{E}_{Q_\theta}[T^2].$$

   *Linearity of expectation splits the two $T$ terms.*

2. **Saddle-point roles.** The variational network $T$ maximizes this expression (best lower bound / critic for Pearson $\chi^2$). The generator parameters $\theta$ (hence $Q_\theta$) minimize the resulting value, pushing $Q_\theta$ toward $P$ in $D_f$.

   *Same adversarial pattern as a GAN: max over critic, min over generator.*

**Corner case.** Without the restriction $T\ge -2$ one would need the $t<-2$ branch of $f^*$, which replaces $T+T^2/4$ by the constant $-1$ and changes the objective.

**Putting it together.** Objective $\min_\theta\sup_{T\ge -2}\{\mathbb{E}_P T-\mathbb{E}_{Q}T-\tfrac14\mathbb{E}_{Q}T^2\}$; $T$ maximizes, $\theta$ minimizes $D_f$.

### 2.4 Optimal variational function

**Question.** By maximizing the part-2.3 objective pointwise, show $T^*(x)=2(p(x)/q_\theta(x)-1)$, verify $T^*\ge -2$, and show the optimal value equals $\int(p-q_\theta)^2/q_\theta\,dx$.

*What is being asked.* Write expectations as integrals and maximize the integrand in the scalar $T(x)$ at each $x$.

**Notation hint.** $T^*$ is the pointwise optimal critic. Tightness means the variational lower bound equals true $D_f$.

*Watch the notation.* $T^*=2(p/q-1)$, not $p/q-1$. Verify $T^*>-2$ under positive densities.

**In words.** At each $x$, maximize a quadratic in the scalar $T(x)$. Plug the winner back in and the Pearson integrand reappears — so the bound is sharp.

**Picture / real-world.** Like 1.1: best critic closed form turns the game back into an explicit divergence.

**Warm-up.** Warm-up: suppose at some $x$ the ratio is $p/q_\theta=3$. The recipe gives $T^*=2(3-1)=4$, and per unit $q_\theta$ the integrand is $3\cdot 4-(4+4^2/4)=12-8=4=(3-1)^2$, the Pearson integrand there. Try $T=3$ instead: $9-(3+9/4)=3.75<4$.

**Derivation.**

1. **Pointwise maximizer.** Integrand density: $p(x)T-q_\theta(x)(T+T^2/4)$. Derivative in $T$: $p-q_\theta(1+T/2)$. Set to $0$: $$T^*=2\Bigl(\frac{p}{q_\theta}-1\Bigr).$$ Second derivative $-q_\theta/2<0$, so maximum.

   *Same 1-D calculus spirit as the optimal discriminator in 1.1.*

2. **Constraint.** Since $p/q_\theta>0$, $T^*=2(p/q_\theta-1)>-2$, so $T^*$ is feasible under $T\ge -2$.

   *Equality $T=-2$ would require $p=0$; under strict positivity, $T^*>-2$.*

3. **Optimal value.** Write $r=p/q_\theta$ and $T^*=2(r-1)$. Per unit $q_\theta$ the integrand is $rT^*-T^*-\tfrac14 (T^*)^2=(r-1)T^*-\tfrac14(T^*)^2=2(r-1)^2-(r-1)^2=(r-1)^2.$ Multiply back by $q_\theta$: $q_\theta(r-1)^2=\dfrac{(p-q_\theta)^2}{q_\theta}$. Integrating recovers $D_f(P\|Q_\theta)$.

   *The variational bound is tight at $T^*$, recovering Pearson $\chi^2$.*

**Corner case.** If capacity of $T$ is limited, the bound may be loose and training minimizes a surrogate, not exact $D_f$.

**Putting it together.** $T^*=2(p/q_\theta-1)\ge -2$, and $\sup_T=\int(p-q_\theta)^2/q_\theta\,dx=D_f$.

## Problem 3. Conditional GANs and auxiliary classification

Labeled data $(x,c)\sim p_{\mathrm{data}}(x,c)$, $c\in\{1,\ldots,C\}$. Generator gets $(z,c)$ and forms $\tilde x=G_\theta(z,c)$, inducing $p_G(x,c)=p(c)\,p_G(x\mid c)$. AC-GAN discriminator outputs $D_{\mathrm{adv}}(x)\in(0,1)$ and $D_{\mathrm{class}}(c\mid x)$ (softmax).

### 3.1 Conditional and joint distributions

**Question.** Explain the difference between $p_G(x\mid c)$ and $p_G(x,c)$. If the generator perfectly learns every class-conditional, what condition on $p(c)$ guarantees $p_G(x,c)=p_{\mathrm{data}}(x,c)$?

*What is being asked.* Conditional vs joint is the chain rule; matching joints also needs matching label marginals.

**Notation hint.** $p_G(x\mid c)$ is class-conditional image law; $p_G(x,c)=p(c)p_G(x\mid c)$ uses the label prior you sample.

*Watch the notation.* Matching every conditional is not enough if $p(c)$ mismatches $p_{\mathrm{data}}(c)$.

**In words.** Conditionals describe each class's images; the joint also cares how often you ask for each class.

**Warm-up.** Warm-up: even if $p_G(x\mid c)=p_{\mathrm{data}}(x\mid c)$ for all $c$, using a wrong $p(c)$ mis-weights rare classes in the joint.

**Derivation.**

1. **Definitions.** $p_G(x\mid c)$ is the law of images given a fixed label (what $G_\theta(\cdot,c)$ produces as $z$ varies). $p_G(x,c)=p(c)p_G(x\mid c)$ is the joint of a randomly drawn label and the corresponding image.

   *Same relationship as $p(x,c)=p(c)p(x\mid c)$ on the data side.*

2. **Matching condition.** If $p_G(x\mid c)=p_{\mathrm{data}}(x\mid c)$ for every $c$, then $p_G(x,c)=p(c)p_{\mathrm{data}}(x\mid c)$. This equals $p_{\mathrm{data}}(x,c)=p_{\mathrm{data}}(c)p_{\mathrm{data}}(x\mid c)$ for all $(x,c)$ iff $p(c)=p_{\mathrm{data}}(c)$ for all $c$.

   *The label prior used when sampling $c$ for the generator must match the data label frequencies.*

**Corner case.** If some class never appears in training, $p_{\mathrm{data}}(c)=0$ and ``perfect conditionals'' for that class are undefined from data — another reason the prior on $c$ matters.

**Putting it together.** $p_G(x\mid c)$ vs joint $p(c)p_G(x\mid c)$; need $p(c)=p_{\mathrm{data}}(c)$ to match joints given perfect conditionals.

### 3.2(a) Adversarial and classification losses

**Question.** Explain why the four losses $L_{\mathrm{adv}}(D)$, $L_{\mathrm{adv}}(G)$, $L_{\mathrm{class}}(D)$, $L_{\mathrm{class}}(G)$ are reasonable. In particular, why does $G$ use $-\log D_{\mathrm{adv}}(G_\theta(z,c))$ rather than $-\log(1-D_{\mathrm{adv}}(G_\theta(z,c)))$?

*What is being asked.* Read each term as binary or categorical cross-entropy against the natural target (real=1, fake=0, true class), and then reuse the saturation computation from 1.3 for the generator.

**Notation hint.** $D_{\mathrm{adv}}$ real/fake head; $D_{\mathrm{class}}$ softmax over labels. $L_{\mathrm{adv}}(G)$ is non-saturating.

*Watch the notation.* Generator uses $-\log D_{\mathrm{adv}}(G)$, not the minimax term $\log(1-D_{\mathrm{adv}}(G))$ — same saturation story as 1.3. Mind the sign: $G$ *minimizes* $\log(1-D)$ in minimax; literally minimizing $-\log(1-D)$ would help the discriminator.

**In words.** Discriminator learns ``real vs fake'' and ``which class.'' Generator tries to look real and to match the requested class, with the non-saturating real/fake term so gradients do not die early.

**Warm-up.** Warm-up with numbers. Let $D_{\mathrm{adv}}(x_{\mathrm{real}})=0.9$ and $D_{\mathrm{adv}}(\tilde x_{\mathrm{fake}})=0.2$. Then the two terms of $L_{\mathrm{adv}}(D)$ are $-\ln 0.9=0.105$ and $-\ln(1-0.2)=0.223$, total $0.329$; a discriminator that is fooled ($0.1$ on the real image, $0.8$ on the fake) pays $2.303+1.609=3.912$. So smaller $L_{\mathrm{adv}}(D)$ means a better detector. For the class head with $C=10$ labels, a clueless uniform guess costs $-\ln(1/10)=2.303$, a $0.9$-confident correct guess costs $0.105$, and a $0.01$-confident one costs $4.605$. For $G$ the target of the real/fake head is flipped: it wants $D_{\mathrm{adv}}(\tilde x)\to 1$.

**Derivation.**

1. **Adversarial BCE for $D$.** Binary cross-entropy of a prediction $D\in(0,1)$ against a target $y\in\{0,1\}$ is $-y\log D-(1-y)\log(1-D)$. Give real images the target $y=1$ and generated images $y=0$: this is exactly $L_{\mathrm{adv}}(D)=-\mathbb{E}_{p_{\mathrm{data}}}[\log D_{\mathrm{adv}}(x)]-\mathbb{E}[\log(1-D_{\mathrm{adv}}(G_\theta(z,c)))]$, the same loss as $L_D$ in Problem 1 (and by 1.1 its pointwise minimizer is $p_{\mathrm{data}}(x)/(p_{\mathrm{data}}(x)+p_G(x))$ with $p_G(x)=\sum_c p(c)p_G(x\mid c)$, since $D_{\mathrm{adv}}$ does not see $c$). Numerically, $0.329$ for the good $D$ above versus $3.912$ for the fooled one.

   *Cross-entropy is the negative log-likelihood of the correct label under the head's prediction, so minimizing it is maximum-likelihood for the real/fake classifier.*

2. **Adversarial loss for $G$: flip the target.** $G$ wants fakes to be called real, i.e. target $y=1$ on its own samples. BCE with $y=1$ is $-\log D_{\mathrm{adv}}(G_\theta(z,c))=L_{\mathrm{adv}}(G)$. For $D_{\mathrm{adv}}(\tilde x)=0.01$ this costs $-\ln 0.01=4.605$ (large, so $G$ is punished heavily for being caught), and it falls to $0$ as $D_{\mathrm{adv}}\to 1$. Only $G_\theta$ is updated in this step; $D$'s weights are held fixed while the gradient flows through $D$ into $G$.

   *Sign check: we minimize $L_{\mathrm{adv}}(G)$, and $-\log D$ decreases when $D$ increases, so $G$ moves toward being judged real.*

3. **Why $-\log D$ and not the "opposite" $\log(1-D)$ term.** Be careful about the sign: literally minimizing $-\log(1-D_{\mathrm{adv}}(G))$ would push $D_{\mathrm{adv}}(G)\to 0$, i.e. help the discriminator. The minimax generator instead *minimizes* $\ell_{\mathrm{MM}}=\log(1-D_{\mathrm{adv}}(G))$ (equivalently maximizes the fake-term $-\log(1-D_{\mathrm{adv}}(G))$ of $L_{\mathrm{adv}}(D)$). Write $D_{\mathrm{adv}}(G)=\sigma(h)$. From 1.3, $d\ell_{\mathrm{MM}}/dh=-\sigma(h)$ and $d\ell_{\mathrm{NS}}/dh=-(1-\sigma(h))$ for $\ell_{\mathrm{NS}}=-\log\sigma(h)$. At the early-training value $D_{\mathrm{adv}}(G)=0.01$ (so $h=\ln(0.01/0.99)=-4.595$): minimax slope $-0.01$, NS slope $-0.99$, a factor $99$. At $D_{\mathrm{adv}}(G)=0.5$ both slopes equal $-0.5$; at $0.9$ the minimax slope is the larger ($-0.9$ vs $-0.1$), but by then $G$ is already winning.

   *Both losses push $h$ upward (both slopes are negative), so they have the same goal. They differ only in how hard they push when $D$ is confidently rejecting the fakes, which is exactly when a new $G$ needs help.*

4. **Classification CCE.** Categorical cross-entropy for a softmax head is $-\log D_{\mathrm{class}}(c\mid x)$, the log-loss on the true class. $L_{\mathrm{class}}(D)$ applies it to real pairs $(x,c)\sim p_{\mathrm{data}}$, which is supervised learning of the label from the image. $L_{\mathrm{class}}(G)$ applies the same loss to a generated image with the label $c$ that was fed to $G$: it is small only when the head recognises $G_\theta(z,c)$ as class $c$. With $C=10$: uniform guess $2.303$, $0.9$ on the right class $0.105$, $0.01$ on it $4.605$.

   *The label the head should predict for a generated image is the label we asked $G$ for, so the same softmax head gives $G$ a class-consistency signal for free.*

**Corner case.** What if $D_{\mathrm{adv}}(G)\to 1$ (the generator is winning)? Then the NS slope $-(1-\sigma(h))\to 0$ and the loss itself $\to 0$, which is fine: nothing is left to fix. NS is a heuristic with the same goal as minimax (raise $D_{\mathrm{adv}}(G)$), not the same function; it only changes the gradient size. In $L_{\mathrm{class}}(D)$ the head sees only real images, so it can be confidently wrong on off-manifold fakes: that is the seed of the large-$\lambda$ failure in 3.2(b). If labels are extremely noisy, a large classification weight can also hurt image realism.

**Putting it together.** Four losses = BCE real/fake (target 1 real, 0 fake) + CCE class for $D$; for $G$ the same BCE with flipped target $1$, i.e. $-\log D_{\mathrm{adv}}(G)$, plus CCE on the requested label. $G$ uses $-\log D$ because its slope in the logit is $-(1-\sigma(h))\approx-1$ when $D_{\mathrm{adv}}(G)\approx0$, whereas minimax has slope $-\sigma(h)\approx0$ (saturates), e.g. $-0.99$ vs $-0.01$ at $D=0.01$.

### 3.2(b) Role of $\lambda$

**Question.** For $L(D)=L_{\mathrm{adv}}(D)+\lambda L_{\mathrm{class}}(D)$ and $L(G)=L_{\mathrm{adv}}(G)+\lambda L_{\mathrm{class}}(G)$, explain $\lambda$ and what happens if it is very small or very large.

*What is being asked.* $\lambda$ trades realism against label fidelity for both players.

**Notation hint.** $\lambda>0$ weights auxiliary classification vs adversarial terms for both $D$ and $G$.

*Watch the notation.* Very large $\lambda$ can make class accuracy win while image quality collapses; very small $\lambda$ ignores labels.

**In words.** $\lambda$ is the knob between ``fool the real/fake head'' and ``satisfy the class head.''

**Warm-up.** Warm-up: $\lambda=0$ reduces to an unconditional-looking adversarial game that ignores class heads.

**Derivation.**

1. **Meaning of $\lambda$.** $\lambda>0$ weights how much the auxiliary classifier objective matters relative to the real/fake game.

   *Shared $\lambda$ on $D$ and $G$ keeps the two players' class pressures comparable, though one could choose separately in variants.*

2. **Small $\lambda$.** Classification signal is weak: generator may produce realistic images that ignore $c$ (class leakage / wrong class), and $D_{\mathrm{class}}$ may underfit.

   *Adversarial term dominates the gradients.*

3. **Large $\lambda$.** Class accuracy dominates: generator may emit easy-to-classify but low-diversity or artifacty samples; discriminator capacity is spent on labels rather than detecting fakes, weakening the adversarial signal. Since $D_{\mathrm{class}}$ is trained only on real images, $G$ can also find unrealistic images that $D_{\mathrm{class}}$ labels $c$ with high confidence (adversarial-example style).

   *Optimization focuses on CCE at the expense of image quality.*

**Corner case.** The ``right'' $\lambda$ is empirical; monitoring both FID-like quality and class accuracy (or confusion matrices) is the practical check.

**Putting it together.** $\lambda$ trades realism vs class consistency; too small $\Rightarrow$ ignore labels; too large $\Rightarrow$ class-easy but poor/collapsed images.

### 3.3(a) Class coverage

**Question.** Explain how conditioning on labels and using the classification loss can help prevent the generator from ignoring certain classes.

*What is being asked.* Mode collapse across classes vs forcing every requested $c$ to be recognizable.

**Notation hint.** Class coverage means every label $c$ that we sample still appears as recognizable outputs.

*Watch the notation.* Conditioning alone does not force coverage without a loss that checks the label.

**In words.** Asking for class $c$ and punishing wrong class predictions stops the generator from quietly deleting that class.

**Warm-up.** Warm-up: an unconditional GAN can drop a rare class entirely; a cGAN that is fed $c$ still needs a loss that punishes wrong-class fakes.

**Derivation.**

1. **Conditioning provides a handle.** Sampling $c\sim p(c)$ and feeding it to $G$ means every mini-batch can request underrepresented classes explicitly, rather than hoping noise $z$ alone discovers them.

   *Control of the class input is necessary but not sufficient.*

2. **Classification loss enforces the handle.** $L_{\mathrm{class}}(G)$ penalizes $G(z,c)$ that $D_{\mathrm{class}}$ does not assign to $c$. Ignoring a class makes that loss large whenever that $c$ is requested, so gradient pressure restores coverage across labels.

   *The auxiliary head supplies a class-conditional training signal missing from pure $D_{\mathrm{adv}}$.*

**Corner case.** If $p(c)$ never samples a class, conditioning cannot help that class — again matching 3.1.

**Putting it together.** Feeding $c$ + $L_{\mathrm{class}}(G)$ punishes class omission whenever that label is requested.

### 3.3(b) Within-class diversity

**Question.** Does the classification loss guarantee diversity within each class? Could $G$ emit the same realistic image for every $z$ at fixed $c$ yet keep $L_{\mathrm{class}}$ small? Explain.

*What is being asked.* Classification only constrains the label of the image, not variability across $z$.

**Notation hint.** Within-class diversity means many different images for one fixed $c$ as $z$ varies.

*Watch the notation.* Small $L_{\mathrm{class}}$ does not imply entropy over $z$. One prototype per class can look ``perfectly classified.''

**In words.** The class loss only checks the label, not whether $z$ still changes the picture.

**Picture / real-world.** A folder of 10,000 identical photos of the same dog is still labeled ``dog'' with zero classification loss.

**Warm-up.** Warm-up: a constant image of a clear ``digit 3'' is perfectly classified as $3$ for every $z$.

**Derivation.**

1. **What $L_{\mathrm{class}}$ sees.** $L_{\mathrm{class}}(G)$ depends on $(G(z,c),c)$ only through $D_{\mathrm{class}}(c\mid G(z,c))$. Any set of images that are confidently labeled $c$ can achieve small loss, including a Dirac mass on one good prototype.

   *No explicit entropy / pairwise diversity term appears in $L_{\mathrm{class}}$.*

2. **Collapse within a class.** Yes: fix $c$ and set $G(z,c)=x_c^\star$ independent of $z$, with $x_c^\star$ a realistic class-$c$ image. Then $L_{\mathrm{class}}(G)$ can be near zero while within-class diversity is zero. Adversarial loss may still push for realism but need not restore within-class modes.

   *Class coverage $\neq$ intra-class diversity.*

**Corner case.** Even the adversarial term does not fix this by itself: $D_{\mathrm{adv}}(x)$ never sees $c$, so at best it forces the mixture $\sum_c p(c)p_G(x\mid c)$ to look like $p_{\mathrm{data}}(x)$, not each class separately. Extra remedies (minibatch discrimination, unrolling, stronger $z$-conditioning, reconstruction terms) are outside this loss set.

**Putting it together.** No: classification can be small under within-class mode collapse to one prototype image per label.

## Problem 4. From divergence limitations to Wasserstein GANs

Let $p_\theta=\mathcal{N}(\theta,\varepsilon^2)$ and $p_{\mathrm{data}}=\mathcal{N}(\theta_0,\varepsilon^2)$ on $\mathbb{R}$. Unless stated otherwise, fix $\theta\neq\theta_0$ and consider $\varepsilon\to 0^+$ (approaching $\delta_\theta$ and $\delta_{\theta_0}$).

### 4.1 KL between concentrated Gaussians

**Question.** Show $\mathrm{KL}(p_\theta\|p_{\mathrm{data}})=(\theta-\theta_0)^2/(2\varepsilon^2)$. Hint: $\mathbb{E}_{p_\theta}[X]=\theta$.

*What is being asked.* Use the closed-form KL for 1-D Gaussians with equal variance, or expand the log-density ratio.

**Notation hint.** Equal-variance 1-D Gaussians; KL reduces to squared mean gap over $2\varepsilon^2$.

*Watch the notation.* Use $\mathbb{E}_{p_\theta}[X]=\theta$, not $\theta_0$.

**In words.** Same width bells; only the centers differ. KL becomes a simple function of how far apart those centers are, scaled by $1/\varepsilon^2$.

**Warm-up.** Warm-up: equal variances cancel the $\log(\sigma_p/\sigma_q)$ and $\sigma_q^2/\sigma_p^2$ terms, leaving only the mean gap.

**Derivation.**

1. **Log-density ratio.** Both have density $(2\pi\varepsilon^2)^{-1/2}\exp(-(x-m)^2/(2\varepsilon^2))$. So $$\log\frac{p_\theta(x)}{p_{\mathrm{data}}(x)}=\frac{-(x-\theta)^2+(x-\theta_0)^2}{2\varepsilon^2}=\frac{2x(\theta-\theta_0)-(\theta^2-\theta_0^2)}{2\varepsilon^2}.$$

   *The normalizing constants cancel.*

2. **Expectation under $p_\theta$.** $$\mathrm{KL}=\mathbb{E}_{p_\theta}\Bigl[\frac{2X(\theta-\theta_0)-(\theta^2-\theta_0^2)}{2\varepsilon^2}\Bigr]=\frac{2\theta(\theta-\theta_0)-(\theta^2-\theta_0^2)}{2\varepsilon^2}=\frac{(\theta-\theta_0)^2}{2\varepsilon^2},$$ using $\mathbb{E}[X]=\theta$.

   *Hint used exactly here.*

**Corner case.** If variances differed, extra $\log$ and variance-ratio terms would appear; equal $\varepsilon$ is what yields the pure squared mean gap.

**Putting it together.** $\mathrm{KL}(p_\theta\|p_{\mathrm{data}})=(\theta-\theta_0)^2/(2\varepsilon^2)$.

### 4.2 Separation pathology

**Question.** Differentiate the KL from 4.1 in $\theta$. What happens to the divergence and $|\partial_\theta\mathrm{KL}|$ as $\varepsilon\to 0^+$? Why does this make generator steps hard?

*What is being asked.* Polynomial blow-up of both value and gradient as supports concentrate and stay apart.

**Notation hint.** $\partial_\theta\mathrm{KL}=(\theta-\theta_0)/\varepsilon^2$.

*Watch the notation.* Fix $\theta\neq\theta_0$ while $\varepsilon\to 0^+$ — both value and gradient explode.

**In words.** As the bells become spikes sitting apart, KL screams to infinity and its slope becomes insanely steep — nasty for step-size tuning.

**Warm-up.** Warm-up: take $\theta-\theta_0=1$. For $\varepsilon=1$: KL $=0.5$, slope $1$. For $\varepsilon=0.1$: KL $=50$, slope $100$. For $\varepsilon=0.01$: KL $=5000$, slope $10^4$.

**Derivation.**

1. **Gradient.** $\partial_\theta\mathrm{KL}=(\theta-\theta_0)/\varepsilon^2$. As $\varepsilon\to 0^+$ with $\theta\neq\theta_0$ fixed, $\mathrm{KL}\to+\infty$ and $|\partial_\theta\mathrm{KL}|\to+\infty$.

   *Both scale like $1/\varepsilon^2$.*

2. **Optimization difficulty.** The landscape becomes extremely steep away from $\theta_0$ and infinite in the disjoint-support limit. Step sizes that are stable for moderate $\varepsilon$ either explode or, if manually shrunk, make no progress; there is no gentle slope connecting separated point masses under KL.

   *This is the classic ``vanishing/ exploding signal / flat then cliff'' story for $f$-divergences when supports separate.*

**Corner case.** Exactly at $\theta=\theta_0$ the KL is $0$ for every $\varepsilon$, so the pathology is about approaching across a gap, not about the matched point.

**Putting it together.** KL and $|\partial_\theta\mathrm{KL}|$ both $\to\infty$ as $\varepsilon\to 0^+$ ($\theta\neq\theta_0$), making stable generator steps difficult.

### 4.3 Why constrain the critic?

**Question.** For $L_D=\mathbb{E}_{p_\theta}[D_\phi]-\mathbb{E}_{p_{\mathrm{data}}}[D_\phi]$ and $L_G=-\mathbb{E}_{p_\theta}[D_\phi]$, in the point-mass limit express $L_D$ via $D_\phi(\theta),D_\phi(\theta_0)$. Show unrestricted $D_\phi$ makes $L_D$ unbounded below when $\theta\neq\theta_0$ (e.g.\ $D_a(x)=ax$). Explain why dropping the probability constraint alone is not enough.

*What is being asked.* With Dirac limits, expectations become point evaluations; linear critics can send $L_D\to-\infty$.

**Notation hint.** Critic $D_\phi:\mathbb{R}\to\mathbb{R}$ (not a probability). $L_D=\mathbb{E}_{p_\theta}D-\mathbb{E}_{p_{\mathrm{data}}}D$.

*Watch the notation.* Without Lipschitz (or similar) constraints, linear critics send $L_D\to-\infty$.

**In words.** If the critic can be arbitrarily steep, it can always invent a larger gap between two distinct points — the game has no finite optimum.

**Warm-up.** Warm-up: $\mathbb{E}_{\delta_\theta}[D]=D(\theta)$.

**Derivation.**

1. **Point-mass loss.** As $\varepsilon\to 0^+$, $L_D\to D_\phi(\theta)-D_\phi(\theta_0)$.

   *Weak convergence of Gaussians to Diracs under continuous $D_\phi$ (assume continuous critics).*

2. **Unbounded below.** For $D_a(x)=ax$, $L_D\to a(\theta-\theta_0)$. If $\theta>\theta_0$, take $a\to-\infty$; if $\theta<\theta_0$, take $a\to+\infty$. In either case $L_D\to-\infty$. So an unrestricted real-valued critic can drive $L_D$ arbitrarily negative and never defines a useful distance. (For linear critics this is even exact for every $\varepsilon>0$, because $\mathbb{E}[aX]=a\,\mathbb{E}[X]$ is just $a$ times the mean; no limit is needed.)

   *No Lipschitz / bounded-slope constraint is present yet.*

3. **Message.** Removing the $(0,1)$ sigmoid constraint is not enough: without restricting the critic class, the ``max critic / min generator'' game is ill-posed. WGAN will add a Lipschitz constraint next.

   *Probability outputs were one regularizer; Lipschitz is another, aimed at Wasserstein.*

**Corner case.** Pathological critics need not be linear; any family with unbounded slope between $\theta$ and $\theta_0$ works.

**Putting it together.** $L_D\to D(\theta)-D(\theta_0)$; unrestricted critics make this $-\infty$; need a constraint (Lipschitz), not only real-valued outputs.

### 4.4(a) Wasserstein distance for point masses

**Question.** Under $|D(x)-D(y)|\le|x-y|$, show $L_D\ge -|\theta-\theta_0|$ in the point-mass limit. Find a linear critic achieving the bound and conclude $W_1(\delta_{\theta_0},\delta_\theta)=|\theta-\theta_0|$.

*What is being asked.* 1-Lipschitz bounds the critic gap; a slope-$\pm 1$ line saturates it.

**Notation hint.** 1-Lipschitz: $|D(x)-D(y)|\le|x-y|$. $W_1$ is the KR dual $\sup_{\mathrm{Lip}\le 1}(\mathbb{E}_{p_{\mathrm{data}}}D-\mathbb{E}_{p_\theta}D)$.

*Watch the notation.* For Diracs, $W_1$ is literally the distance between atoms.

**In words.** Lipschitz caps how fast $D$ can grow, so the best gap between two points is exactly their distance.

**Picture / real-world.** Earth mover: pile of dirt at $\theta$ must be moved to $\theta_0$; cost is $|\theta-\theta_0|$ per unit mass.

**Warm-up.** Warm-up: take $\theta_0=0$, $\theta=3$. The critic $D(x)=-x$ has slope $-1$ (so it is 1-Lipschitz) and gives $L_D=D(3)-D(0)=-3=-|\theta-\theta_0|$. The opposite critic $D(x)=x$ gives $+3$, which is the maximizer of $L_D$, not the minimizer.

**Derivation.**

1. **Lower bound on $L_D$.** In the limit $L_D=D(\theta)-D(\theta_0)\ge -|D(\theta)-D(\theta_0)|\ge -|\theta-\theta_0|$.

   *Lipschitz gives the second inequality.*

2. **Matching critic.** Let $s=\mathrm{sign}(\theta-\theta_0)\in\{\pm1\}$ and take $D_s(x)=-s\,x$. It is linear with $|D_s(x)-D_s(y)|=|x-y|$, so it is 1-Lipschitz. In the point-mass limit $$L_D=D_s(\theta)-D_s(\theta_0)=-s(\theta-\theta_0)=-|\theta-\theta_0|,$$ which is exactly the lower bound of step 1. So the minimizing critic has slope $-1$ if $\theta>\theta_0$ and $+1$ if $\theta<\theta_0$: it is low at the generator atom and high at the data atom.

   *$L_D=\mathbb{E}_{p_\theta}D-\mathbb{E}_{p_{\mathrm{data}}}D$ is small when $D$ is small on the generator side and large on the data side.*

3. **Conclude $W_1$.** The Kantorovich--Rubinstein form quoted in the handout is $W_1(p_{\mathrm{data}},p_\theta)=\sup_{\mathrm{Lip}(D)\le1}\{\mathbb{E}_{p_{\mathrm{data}}}D-\mathbb{E}_{p_\theta}D\}$. Inside the sup this is $-L_D$, so $W_1=-\inf_{\mathrm{Lip}\le1}L_D$. Steps 1--2 give $\inf L_D=-|\theta-\theta_0|$, hence $$W_1(\delta_{\theta_0},\delta_\theta)=|\theta-\theta_0|.$$

   *The only fact about $W_1$ used here is that dual formula; its sign convention (data minus generator) is the negative of $L_D$.*

**Corner case.** Sign trap: with the handout's $L_D=\mathbb{E}_{p_\theta}D-\mathbb{E}_{p_{\mathrm{data}}}D$, the natural-looking critic $D(x)=\mathrm{sign}(\theta-\theta_0)(x-\theta_0)$ gives $L_D=+|\theta-\theta_0|$, the wrong end; the minimizer has the opposite slope. The bound is sharp because any 1-Lipschitz $D$ has $|D(\theta)-D(\theta_0)|\le|\theta-\theta_0|$. For equal-width Gaussians $W_1=|\theta-\theta_0|$ for every $\varepsilon$ (one is the other shifted), so the limit changes nothing.

**Putting it together.** $L_D\ge-|\theta-\theta_0|$, attained by the line $D(x)=-\mathrm{sign}(\theta-\theta_0)\,x$ (slope $\mp1$); hence $W_1(\delta_{\theta_0},\delta_\theta)=|\theta-\theta_0|$.

### 4.4(b) Generator signal under an optimal critic

**Question.** Let $\bar\theta\neq\theta_0$ be the current generator parameter. Using an optimal critic for $\bar\theta$, compute $\partial L_G/\partial\theta$ at $\theta=\bar\theta$ with critic held fixed, show it equals $\mathrm{sign}(\bar\theta-\theta_0)$, explain why GD moves toward the data, and compare with KL as $\varepsilon\to 0^+$.

*What is being asked.* Freeze the optimal critic from 4.4(a); differentiate only the generator's expectation.

**Notation hint.** Frozen optimal critic at current $\bar\theta$; $L_G=-\mathbb{E}_{p_\theta}D$. Handout claims $\partial L_G/\partial\theta|_{\bar\theta}=\mathrm{sign}(\bar\theta-\theta_0)$.

*Watch the notation.* Critic fixed during the generator step. Compare finite $W_1$ gradient with exploding KL gradient.

**In words.** With a good Lipschitz critic, the generator always sees a unit push toward the data location — even when the distributions are tiny spikes far apart — unlike KL which blows up.

**Warm-up.** Warm-up: $L_G=-\mathbb{E}_{p_\theta}[D]=-D(\theta)$ in the Dirac limit for continuous $D$.

**Derivation.**

1. **Kantorovich--Rubinstein sign.** The Kantorovich--Rubinstein form is $W_1=\sup_{\mathrm{Lip}(D)\le 1}\bigl(\mathbb{E}_{p_{\mathrm{data}}}[D]-\mathbb{E}_{p_\theta}[D]\bigr)$. With generator loss $L_G=-\mathbb{E}_{p_\theta}[D]$ and a frozen optimal critic, in the point-mass limit $L_G=-D(\theta)$. An optimal $1$-Lipschitz critic that saturates $W_1=|\bar\theta-\theta_0|$ is $D^*(x)=-\mathrm{sign}(\bar\theta-\theta_0)\,x$ (this is exactly the critic $D_s$ of 4.4(a); an affine shift is irrelevant): it increases toward the data atom. Then $D^{*\prime}=-\mathrm{sign}(\bar\theta-\theta_0)$, so $$\frac{\partial L_G}{\partial\theta}\Big|_{\theta=\bar\theta}=-D^{*\prime}(\bar\theta)=\mathrm{sign}(\bar\theta-\theta_0).$$

   *Flip the critic sign so it increases toward the data atom; then $-D^{*\prime}$ recovers the handout gradient $+\mathrm{sign}(\bar\theta-\theta_0)$.*

2. **Gradient descent direction.** GD on $L_G$ updates $\theta\leftarrow\theta-\eta\,\mathrm{sign}(\bar\theta-\theta_0)$. If $\bar\theta>\theta_0$, the step decreases $\theta$; if $\bar\theta<\theta_0$, it increases $\theta$. So the parameter moves toward $\theta_0$.

   *The gradient is a unit-magnitude direction toward the data location.*

3. **Compare with KL.** As $\varepsilon\to 0^+$, $W_1\to|\theta-\theta_0|$ stays finite and $\partial L_G/\partial\theta$ stays $\pm 1$ (informative, non-exploding). In fact for equal-width Gaussians $W_1=|\theta-\theta_0|$ for every $\varepsilon$. KL and $|\partial_\theta\mathrm{KL}|$ both diverge (4.1–4.2). Wasserstein therefore still provides a usable training signal when distributions are highly concentrated and separated.

   *This is the punchline of WGAN motivation in 1-D.*

**Corner case.** If the critic is not re-optimized after $\theta$ moves, the sign is correct only locally near $\bar\theta$; in practice one alternates critic and generator updates. A constant-size gradient also means a fixed step $\eta$ overshoots and bounces within $\eta$ of $\theta_0$ (e.g. $\theta_0=0$, start $1$, $\eta=0.3$: $0.7,\,0.4,\,0.1,\,-0.2,\,0.1,\dots$), so in practice $\eta$ is decayed.

**Putting it together.** $\partial L_G/\partial\theta|_{\bar\theta}=\mathrm{sign}(\bar\theta-\theta_0)$; GD moves toward $\theta_0$; $W_1$ and its gradient stay well-behaved unlike KL as $\varepsilon\to 0^+$.

# DGM 25855 — Homework 2 theoretical solutions

Solutions for Problems 1–5 (all subparts). Each part states what is asked; gives a notation hint and an italic watch-the-notation box; paraphrases the idea in words; sometimes adds a picture or real-world analogy; works a small example; derives the result step by step with the reason for each step; checks a corner case; and ends with the conclusion. Handout: `DGM-HW2.pdf` (due Aban 27).

## Problem 1. Conditional variational autoencoders

A CVAE has an observed variable $x$, a conditioning variable $u$ and a latent variable $z$, with model $p_\theta(x,z\mid u)=p_\theta(x\mid z,u)\,p_\theta(z\mid u)$. The goal is to maximize $\log p_\theta(x\mid u)$; the posterior $p_\theta(z\mid x,u)$ is intractable, so a variational distribution $q_\phi(z\mid x,u)$ is used. Throughout, $q_\phi(z\mid x,u)>0$ wherever $p_\theta(x,z\mid u)>0$, and all expectations are finite.

### 1.1 Deriving the conditional ELBO

**Question.** Using Jensen's inequality, prove $\log p_\theta(x\mid u)\ge\mathcal{L}(\theta,\phi;x,u):=\mathbb{E}_{q_\phi(z\mid x,u)}\Bigl[\log\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\Bigr]$. Then give a second proof from the definition of $\mathrm{KL}(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid x,u))$: prove $\log p_\theta(x\mid u)=\mathcal{L}+\mathrm{KL}(q_\phi\,\|\,p_\theta(z\mid x,u))$, deduce $\mathcal{L}\le\log p_\theta(x\mid u)$, and prove that equality holds if and only if $q_\phi(z\mid x,u)=p_\theta(z\mid x,u)$ almost everywhere.

*What is being asked.* Two routes to the same inequality. Route 1 writes the marginal likelihood as an expectation under $q$ and moves the logarithm inside with Jensen. Route 2 is an exact identity: the gap between $\log p_\theta(x\mid u)$ and $\mathcal{L}$ is a KL divergence, so the inequality and its equality case both reduce to Gibbs' inequality, which is proved here as well.

**Notation hint.** $x$ is the observed data (e.g.\ an image), $u$ is the conditioning input that is always observed at train and test time (e.g.\ a class label or a text prompt), and $z$ is the latent code we invent for modelling. The joint $p_\theta(x,z\mid u)=p_\theta(x\mid z,u)\,p_\theta(z\mid u)$ is the generative model conditioned on $u$. The encoder $q_\phi(z\mid x,u)$ is a variational posterior that may use both $x$ and $u$. The conditional ELBO is $\mathcal{L}(\theta,\phi;x,u)=\mathbb{E}_{q_\phi(z\mid x,u)}[\log p_\theta(x,z\mid u)-\log q_\phi(z\mid x,u)]$. The KL divergence $\mathrm{KL}(q\|p)=\mathbb{E}_q[\log(q/p)]$ is always $\ge 0$, with equality iff $q=p$ almost everywhere.

*Watch the notation.* Everything is conditioned on $u$: do not drop ``$\mid u$'' from the ELBO or from $p(z\mid u)$. The variational family is $q_\phi(z\mid x,u)$, not $q_\phi(z\mid x)$ — the encoder is allowed to see the condition. $\mathcal{L}$ is a lower bound on $\log p_\theta(x\mid u)$, not on the joint $\log p_\theta(x,z\mid u)$. Jensen applies to $\log\mathbb{E}[Y]\ge\mathbb{E}[\log Y]$, never the other way.

**In words.** In words: you want the probability of the data given the condition, $\log p(x\mid u)$, but that requires integrating out $z$. Instead of doing the integral, pick a cheap proposal $q(z\mid x,u)$, rewrite the marginal as an expectation under $q$, and pull the log inside with Jensen. The price of that pull is a nonnegative KL gap to the true posterior. Route 2 of the proof just names that gap explicitly: $\log p(x\mid u)=\mathcal{L}+\mathrm{KL}(q\|p(z\mid x,u))$, so maximizing $\mathcal{L}$ is equivalent to minimizing that KL while staying close to the data likelihood.

**Picture / real-world.** Picture a captioned image generator: $u=$``a red bicycle'', $x=$ the pixels, $z=$ a style/pose code. The CVAE plate (figure above) has arrows $u\to z$, $u\to x$, $z\to x$: the caption shapes both the latent prior and the decoder. Training never sees the true posterior $p(z\mid x,u)$; the encoder $q$ is a stand-in that must learn to put probability mass where the decoder actually needs it.

**Warm-up.** Let $z\in\{0,1\}$, $p(z\mid u)=\tfrac12$ for both values, and for the observed $x$ let $p(x\mid z=0,u)=0.8$, $p(x\mid z=1,u)=0.2$. Then $p(x\mid u)=\tfrac12(0.8+0.2)=0.5$, $\log p(x\mid u)=-0.6931$, and the posterior is $(0.8,0.2)$. For $q=(0.7,0.3)$: $\mathcal{L}=0.7\log\frac{0.4}{0.7}+0.3\log\frac{0.1}{0.3}=-0.7213$, and $\mathrm{KL}(q\,\|\,p(z\mid x,u))=0.7\log\frac{0.7}{0.8}+0.3\log\frac{0.3}{0.2}=0.0282$. Indeed $-0.7213+0.0282=-0.6931$.

**Derivation.**

1. **Jensen proof.** Marginalize and multiply and divide by $q_\phi$ (allowed because $q_\phi>0$ wherever the integrand is positive): $$\log p_\theta(x\mid u)=\log\int p_\theta(x,z\mid u)\,dz=\log\int q_\phi(z\mid x,u)\,\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\,dz=\log\mathbb{E}_{q_\phi}\Bigl[\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\Bigr].$$ The logarithm is concave, so Jensen's inequality $\log\mathbb{E}[Y]\ge\mathbb{E}[\log Y]$ for a positive random variable $Y$ gives $$\log p_\theta(x\mid u)\ge\mathbb{E}_{q_\phi}\Bigl[\log\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}\Bigr]=\mathcal{L}(\theta,\phi;x,u).$$

   *Why Jensen applies: the expectation is over $z\sim q_\phi$, and the random variable is the importance weight $p_\theta(x,z\mid u)/q_\phi(z\mid x,u)$.*

2. **The KL identity.** By Bayes' rule, $p_\theta(z\mid x,u)=p_\theta(x,z\mid u)/p_\theta(x\mid u)$. Insert this into the definition of KL: $$\begin{aligned}\mathrm{KL}(q_\phi\,\|\,p_\theta(z\mid x,u))&=\mathbb{E}_{q_\phi}\bigl[\log q_\phi(z\mid x,u)-\log p_\theta(x,z\mid u)+\log p_\theta(x\mid u)\bigr]\\&=-\mathcal{L}(\theta,\phi;x,u)+\log p_\theta(x\mid u),\end{aligned}$$ since $\log p_\theta(x\mid u)$ does not depend on $z$ and $\mathbb{E}_{q_\phi}[1]=1$. Rearranging, $\log p_\theta(x\mid u)=\mathcal{L}(\theta,\phi;x,u)+\mathrm{KL}(q_\phi\,\|\,p_\theta(z\mid x,u))$.

   *Why this is stronger than Jensen: it names the gap exactly.*

3. **Gibbs' inequality: KL is nonnegative.** Let $q,p$ be densities and $A=\{z:q(z)>0\}$. Then $$-\mathrm{KL}(q\,\|\,p)=\mathbb{E}_q\Bigl[\log\frac{p(z)}{q(z)}\Bigr]\le\log\mathbb{E}_q\Bigl[\frac{p(z)}{q(z)}\Bigr]=\log\int_A p(z)\,dz\le\log 1=0,$$ by Jensen and then $\int_A p\le\int p=1$. Hence $\mathrm{KL}(q\,\|\,p)\ge 0$, and with Step 2, $\mathcal{L}\le\log p_\theta(x\mid u)$.

   *Why a proof is included: the equality case below needs to know exactly where the two inequalities in this chain can be tight.*

4. **Equality case.** If $q_\phi=p_\theta(\cdot\mid x,u)$ a.e., then $\log(q/p)=0$ $q$-a.s. and $\mathrm{KL}=0$. Conversely, suppose $\mathrm{KL}(q\,\|\,p)=0$. Then both inequalities in Step 3 are equalities. Equality in Jensen for the strictly concave $\log$ forces $p(z)/q(z)=c$ for $q$-almost every $z$, for some constant $c$. Equality in $\int_Ap\le 1$ gives $\int_Ap=1$, and $\int_Ap=\int_A c\,q=c$, so $c=1$. Thus $p=q$ a.e. on $A$, and $p$ puts no mass outside $A$, where $q=0$; so $p=q$ almost everywhere. With Step 2, $\mathcal{L}=\log p_\theta(x\mid u)$ if and only if $q_\phi(z\mid x,u)=p_\theta(z\mid x,u)$ a.e.

   *Strict concavity is what makes the equality case sharp: Jensen is tight only for almost surely constant arguments.*

**Corner case.** If $q_\phi$ vanishes on a set where $p_\theta(x,z\mid u)>0$, the first display of Step 1 loses that part of the integral and only $\log p_\theta(x\mid u)\ge\log\int_{q>0}p_\theta(x,z\mid u)\,dz$ survives; the inequality still holds but equality becomes impossible. This is why the support assumption is stated.

**Putting it together.** $\log p_\theta(x\mid u)=\mathcal{L}(\theta,\phi;x,u)+\mathrm{KL}(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid x,u))\ge\mathcal{L}$, with equality if and only if $q_\phi(z\mid x,u)=p_\theta(z\mid x,u)$ a.e.

### 1.2 Decomposing the ELBO

**Question.** Prove $\mathcal{L}=\mathbb{E}_{q_\phi(z\mid x,u)}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid u))$ and explain both terms. If $q_\phi(z\mid x,u)=p_\theta(z\mid u)$, prove the regularization term vanishes and $\log p_\theta(x\mid u)-\mathcal{L}=\log\mathbb{E}_{p_\theta(z\mid u)}[p_\theta(x\mid z,u)]-\mathbb{E}_{p_\theta(z\mid u)}[\log p_\theta(x\mid z,u)]$, strictly positive whenever $p_\theta(x\mid z,u)$ is not constant in $z$. If the decoder ignores $z$, $p_\theta(x\mid z,u)=p_\theta(x\mid u)$, prove $p_\theta(z\mid x,u)=p_\theta(z\mid u)$; show that with $q_\phi=p_\theta(z\mid u)$ both the regularizer and the gap vanish, and relate this to posterior collapse.

*What is being asked.* The decomposition is one line of algebra on the logarithm. The matched-prior gap is the Jensen gap of the logarithm, so its strict positivity is strict Jensen, proved below. The last part shows that when the decoder ignores $z$, encoder equal to prior is optimal: that is posterior collapse.

**Notation hint.** The reconstruction term is $\mathbb{E}_{q_\phi(z\mid x,u)}[\log p_\theta(x\mid z,u)]$ — how well the decoder explains $x$ when $z$ is drawn from the encoder. The regularizer is $\mathrm{KL}(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid u))$ — how far the encoder's code distribution sits from the conditional prior. Together $\mathcal{L}=\text{reconstruction}-\mathrm{KL}$. When $q_\phi(z\mid x,u)=p_\theta(z\mid u)$ (encoder ignores $x$), the KL vanishes and $\mathcal{L}$ collapses to $\mathbb{E}_{p(z\mid u)}[\log p(x\mid z,u)]$, which is typically a much weaker bound.

*Watch the notation.* The KL is $q$ versus the prior $p(z\mid u)$, not versus the posterior $p(z\mid x,u)$. Swapping those two is the most common algebra slip in this part. The minus sign in front of the KL is load-bearing: a large KL shrinks the ELBO. ``Matched prior'' here means $q=p(z\mid u)$, which is different from ``matched posterior'' $q=p(z\mid x,u)$ from 1.1.

**In words.** In words: split the ELBO into ``how good is the reconstruction under sampled codes'' minus ``how weird are those codes relative to the prior.'' The first term wants informative latents that help decode $x$; the second term pulls the encoder toward the prior so that at test time you can sample $z\sim p(z\mid u)$ without an encoder. If you force the encoder to equal the prior, you throw away the information in $x$, and the bound becomes a simple prior-average of the decoder — usually much looser.

**Warm-up.** Same discrete example as in 1.1, with $q=p(z\mid u)=(0.5,0.5)$. The gap is $\log 0.5-\tfrac12(\log 0.8+\log 0.2)=-0.6931+0.9163=0.2231>0$, because $p(x\mid z,u)$ takes two different values $0.8\neq 0.2$. If instead $p(x\mid z,u)=0.5$ for both $z$, the gap is $\log 0.5-\log 0.5=0$.

**Derivation.**

1. **Split the logarithm.** Using $p_\theta(x,z\mid u)=p_\theta(x\mid z,u)\,p_\theta(z\mid u)$, $$\log\frac{p_\theta(x,z\mid u)}{q_\phi(z\mid x,u)}=\log p_\theta(x\mid z,u)+\log\frac{p_\theta(z\mid u)}{q_\phi(z\mid x,u)}.$$ Take $\mathbb{E}_{q_\phi}$ and use linearity; the second expectation is $-\mathrm{KL}(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid u))$ by definition. So $$\mathcal{L}=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi(z\mid x,u)\,\|\,p_\theta(z\mid u)).$$

   *Linearity of expectation is allowed because both terms are assumed integrable.*

2. **Role of the two terms.** The reconstruction term is the expected log-likelihood of $x$ when $z$ is drawn from the encoder; it rewards codes $z$ from which the decoder explains $x$ well. The regularization term is the KL divergence from the encoder to the conditional prior; it is $\ge 0$ (Gibbs, 1.1) and penalizes encoders that move far from $p_\theta(z\mid u)$, which keeps the codes usable for generation by sampling $z\sim p_\theta(z\mid u)$.

   *The two terms pull in opposite directions: informative codes versus codes that look like prior samples.*

3. **Matched prior: the regularizer vanishes and the gap is a Jensen gap.** If $q_\phi(z\mid x,u)=p_\theta(z\mid u)$, then $\mathrm{KL}(p_\theta(z\mid u)\,\|\,p_\theta(z\mid u))=\mathbb{E}[\log 1]=0$ and $\mathcal{L}=\mathbb{E}_{p_\theta(z\mid u)}[\log p_\theta(x\mid z,u)]$. Also $\log p_\theta(x\mid u)=\log\int p_\theta(x\mid z,u)\,p_\theta(z\mid u)\,dz=\log\mathbb{E}_{p_\theta(z\mid u)}[p_\theta(x\mid z,u)]$. Subtracting, $$\log p_\theta(x\mid u)-\mathcal{L}=\log\mathbb{E}_{p_\theta(z\mid u)}[p_\theta(x\mid z,u)]-\mathbb{E}_{p_\theta(z\mid u)}[\log p_\theta(x\mid z,u)].$$

   *Both terms are evaluated under the prior, so the gap only compares the log of an average with the average of the log.*

4. **Strict Jensen gives a strictly positive gap.** Let $Y=p_\theta(x\mid z,u)$ with $z\sim p_\theta(z\mid u)$, and $\mu=\mathbb{E}Y>0$. For the strictly concave $\log$, the tangent line at $\mu$ satisfies $\log y\le\log\mu+(y-\mu)/\mu$ for all $y>0$, with equality only at $y=\mu$ (the function $\log\mu+(y-\mu)/\mu-\log y$ has derivative $1/\mu-1/y$, so it decreases on $(0,\mu)$, increases on $(\mu,\infty)$, and vanishes only at $y=\mu$). Taking expectations, $\mathbb{E}\log Y\le\log\mu$, and the inequality is strict whenever $\Pr(Y\neq\mu)>0$, because then the nonnegative difference is strictly positive on a set of positive probability. ``Not constant in $z$'' means exactly that $Y$ is not $p_\theta(z\mid u)$-a.s. constant, so $\Pr(Y\neq\mu)>0$ and the gap is strictly positive.

   *Why strictness matters: an encoder equal to the prior is never exact unless the decoder ignores $z$.*

5. **A decoder that ignores $z$.** If $p_\theta(x\mid z,u)=p_\theta(x\mid u)$ for all $z$, Bayes' rule gives $$p_\theta(z\mid x,u)=\frac{p_\theta(x\mid z,u)\,p_\theta(z\mid u)}{p_\theta(x\mid u)}=\frac{p_\theta(x\mid u)\,p_\theta(z\mid u)}{p_\theta(x\mid u)}=p_\theta(z\mid u).$$ With $q_\phi=p_\theta(z\mid u)$, the regularizer is $0$ by Step 3, and the gap is $\mathrm{KL}(q_\phi\,\|\,p_\theta(z\mid x,u))=\mathrm{KL}(p_\theta(z\mid u)\,\|\,p_\theta(z\mid u))=0$ by 1.1. (Equivalently, in Step 3 the variable $Y$ is constant.)

   *Observing $x$ tells nothing about $z$ when the decoder does not use $z$, so the posterior equals the prior.*

6. **Posterior collapse.** In this configuration the ELBO is exact and the KL term is zero, so it is an optimum of $\mathcal{L}$ for that decoder: the encoder output is the prior for every $x$, and $z$ carries no information about $x$. A decoder expressive enough to model $p_\theta(x\mid u)$ on its own (for example an autoregressive decoder) can reach this point, because the regularizer rewards it; this is posterior collapse.

   *Collapse is not an optimization failure of the bound; it is a legitimate optimum of the ELBO once the decoder no longer needs $z$.*

**Corner case.** If $p_\theta(x\mid z,u)$ is constant in $z$ only on a $p_\theta(z\mid u)$-null set of exceptions, it is a.s. constant and the gap in Step 4 is still $0$: the condition is about almost sure constancy, not pointwise constancy.

**Putting it together.** $\mathcal{L}=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]-\mathrm{KL}(q_\phi\,\|\,p_\theta(z\mid u))$. With $q_\phi=p_\theta(z\mid u)$ the gap is $\log\mathbb{E}[p_\theta(x\mid z,u)]-\mathbb{E}[\log p_\theta(x\mid z,u)]>0$ unless $p_\theta(x\mid z,u)$ is a.s. constant in $z$. If the decoder ignores $z$, $p_\theta(z\mid x,u)=p_\theta(z\mid u)$, and encoder equal to prior makes both the KL term and the gap zero: posterior collapse.

### 1.3 Closed-form KL divergence

**Question.** With $q_\phi(z\mid x,u)=\mathcal{N}(\mu_q,\mathrm{diag}(\sigma_q^2))$ and $p_\theta(z\mid u)=\mathcal{N}(\mu_p,\mathrm{diag}(\sigma_p^2))$ on $\mathbb{R}^d$, derive $\mathrm{KL}(q_\phi\,\|\,p_\theta)$ in closed form, for the general diagonal prior and for $p_\theta(z\mid u)=\mathcal{N}(0,I)$.

*What is being asked.* Diagonal Gaussians are products of independent one-dimensional Gaussians, and KL divergence between product densities is the sum of the coordinate KLs. So the work is one one-dimensional computation, which only needs the first two moments of $q$.

**Notation hint.** Both Gaussians are diagonal: $q=\mathcal{N}(\mu_q,\mathrm{diag}(\sigma_q^2))$ and $p=\mathcal{N}(\mu_p,\mathrm{diag}(\sigma_p^2))$ on $\mathbb{R}^d$. Component $i$ has means $\mu_{q,i},\mu_{p,i}$ and standard deviations $\sigma_{q,i},\sigma_{p,i}>0$ (or variances $\sigma_{q,i}^2,\sigma_{p,i}^2$). Because a diagonal Gaussian factors as $\prod_{i=1}^d\mathcal{N}(\mu_i,\sigma_i^2)$, the KL also factors: $\mathrm{KL}(q\|p)=\sum_{i=1}^d\mathrm{KL}(q_i\|p_i)$. The 1-D formula is $\mathrm{KL}=\log(\sigma_p/\sigma_q)+\bigl(\sigma_q^2+(\mu_q-\mu_p)^2\bigr)/(2\sigma_p^2)-1/2$.

*Watch the notation.* $\sigma$ is a standard deviation, $\sigma^2$ a variance — mixing them inside the formula is a classic bug. The log term is $\log(\sigma_p/\sigma_q)$, not $\log(\sigma_q/\sigma_p)$. When $\sigma_p=1$ and $\mu_p=0$ (standard normal prior) the formula collapses to $\tfrac12\sum_i(\mu_{q,i}^2+\sigma_{q,i}^2-\log\sigma_{q,i}^2-1)$, which is the usual VAE textbook case. Diagonal does not mean isotropic: each coordinate may have its own $\sigma_i$.

**In words.** In words: with independent coordinates you never need a matrix determinant. Compute the KL for one scalar Gaussian against another (complete the square in the log-density ratio, or quote the known 1-D formula), then sum over dimensions. That closed form is why people stick to diagonal Gaussians in the encoder: the KL regularizer becomes a cheap elementwise expression with no Monte Carlo noise.

**Picture / real-world.** Imagine $d$ separate 1-D ``sliders.'' Each slider compares how wide and how centered the encoder's Gaussian is against the prior's Gaussian on that axis. The total KL is just the sum of the slider penalties — there is no cross-talk between axes when both covariances are diagonal.

**Warm-up.** For $d=1$, $q=\mathcal{N}(0.5,1.2^2)$ and $p=\mathcal{N}(0,1)$: $\mathrm{KL}=\log\frac{1}{1.2}+\frac{1.2^2+0.5^2}{2}-\frac12=-0.1823+0.8450-0.5=0.1627$.

**Derivation.**

1. **KL of a product is a sum.** Write $q(z)=\prod_{j=1}^dq_j(z_j)$ and $p(z)=\prod_jp_j(z_j)$ with $q_j=\mathcal{N}(\mu_{q,j},\sigma_{q,j}^2)$, $p_j=\mathcal{N}(\mu_{p,j},\sigma_{p,j}^2)$; a Gaussian with diagonal covariance has independent coordinates, because its density factorizes. Then $\log\frac{q(z)}{p(z)}=\sum_j\log\frac{q_j(z_j)}{p_j(z_j)}$, and the $j$-th term depends only on $z_j$, whose law under $q$ is $q_j$. Taking $\mathbb{E}_q$, $$\mathrm{KL}(q\,\|\,p)=\sum_{j=1}^d\mathrm{KL}(q_j\,\|\,p_j).$$

   *Why marginals suffice: the expectation of a function of $z_j$ alone only involves the distribution of $z_j$.*

2. **One-dimensional computation.** For $q_j=\mathcal{N}(m_1,s_1^2)$ and $p_j=\mathcal{N}(m_2,s_2^2)$, $$\log q_j(t)-\log p_j(t)=\log\frac{s_2}{s_1}-\frac{(t-m_1)^2}{2s_1^2}+\frac{(t-m_2)^2}{2s_2^2}.$$ Under $t\sim q_j$: $\mathbb{E}(t-m_1)^2=s_1^2$, and $\mathbb{E}(t-m_2)^2=\mathbb{E}\bigl((t-m_1)+(m_1-m_2)\bigr)^2=s_1^2+(m_1-m_2)^2$, because the cross term has $\mathbb{E}(t-m_1)=0$. Hence $$\mathrm{KL}(q_j\,\|\,p_j)=\log\frac{s_2}{s_1}+\frac{s_1^2+(m_1-m_2)^2}{2s_2^2}-\frac12.$$

   *Only the mean and the variance of $q_j$ enter, because the log-density ratio is a quadratic polynomial in $t$.*

3. **General diagonal prior.** Summing over coordinates, $$\begin{aligned}\mathrm{KL}(q_\phi\,\|\,p_\theta)&=\sum_{j=1}^d\Bigl[\log\frac{\sigma_{p,j}}{\sigma_{q,j}}+\frac{\sigma_{q,j}^2+(\mu_{q,j}-\mu_{p,j})^2}{2\sigma_{p,j}^2}-\frac12\Bigr]\\&=\frac12\sum_{j=1}^d\Bigl[\log\frac{\sigma_{p,j}^2}{\sigma_{q,j}^2}+\frac{\sigma_{q,j}^2+(\mu_{q,j}-\mu_{p,j})^2}{\sigma_{p,j}^2}-1\Bigr].\end{aligned}$$

   *Each coordinate is nonnegative and is zero exactly when $\mu_{q,j}=\mu_{p,j}$ and $\sigma_{q,j}=\sigma_{p,j}$.*

4. **Standard normal prior.** Put $\mu_p=0$ and $\sigma_p=1$: $$\mathrm{KL}(q_\phi\,\|\,\mathcal{N}(0,I))=\frac12\sum_{j=1}^d\bigl(\sigma_{q,j}^2+\mu_{q,j}^2-1-\log\sigma_{q,j}^2\bigr).$$

   *This is the term used in VAE code, usually with the encoder outputting $\log\sigma_q^2$ for numerical stability.*

**Corner case.** Each coordinate term $\tfrac12(\sigma^2-1-\log\sigma^2)+\tfrac12\mu^2$ is $\ge 0$ because $a-1-\log a\ge 0$ for $a>0$ (minimum $0$ at $a=1$). It blows up both as $\sigma_q\to 0$ (through $-\log\sigma_q^2$) and as $\sigma_q\to\infty$, so the regularizer prevents both a collapsed and an exploding encoder variance.

**Putting it together.** $\mathrm{KL}=\frac12\sum_j\bigl[\log(\sigma_{p,j}^2/\sigma_{q,j}^2)+(\sigma_{q,j}^2+(\mu_{q,j}-\mu_{p,j})^2)/\sigma_{p,j}^2-1\bigr]$; for $\mathcal{N}(0,I)$: $\frac12\sum_j(\sigma_{q,j}^2+\mu_{q,j}^2-1-\log\sigma_{q,j}^2)$.

### 1.4 Reparameterization trick

**Question.** Construct a Monte Carlo estimator of the gradient of the reconstruction term with respect to $\phi$ by reparameterization: give the transformation of $\epsilon\sim\mathcal{N}(0,I)$, justify that it produces the right Gaussian, and state the noise-based objective and its chain-rule gradient.

*What is being asked.* The expectation $\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]$ depends on $\phi$ through the sampling distribution, which blocks differentiating inside. Writing $z$ as a deterministic, differentiable function of $\phi$ and parameter-free noise moves $\phi$ into the integrand; then the gradient is an expectation of an ordinary chain-rule derivative, which can be estimated by sampling.

**Notation hint.** Reparameterization writes $z=g_\phi(\epsilon;x,u)$ with $\epsilon\sim\mathcal{N}(0,I)$ independent of $\phi$. For a diagonal Gaussian encoder, $z=\mu_q(x,u)+\sigma_q(x,u)\odot\epsilon$ (elementwise scale-and-shift). The reconstruction term becomes $\mathbb{E}_{\epsilon\sim\mathcal{N}(0,I)}[\log p_\theta(x\mid g_\phi(\epsilon;x,u),u)]$, so gradients w.r.t.\ $\phi$ pass through $g_\phi$ by ordinary backprop. A one-sample Monte Carlo estimator is $\nabla_\phi\log p_\theta(x\mid z,u)$ with $z=\mu_q+\sigma_q\odot\epsilon$ for a fresh $\epsilon$.

*Watch the notation.* $\epsilon$ does not depend on $\phi$ — that is the whole point. Do not try to differentiate through a sampling node of $q_\phi$ itself (score-function / REINFORCE); reparameterization moves the $\phi$-dependence into a deterministic path. $\odot$ is elementwise multiply, not a matrix product. The estimator is unbiased for the gradient of the reconstruction expectation, not for the KL term (the KL usually has a closed form from 1.3 and needs no samples).

**In words.** In words: sampling $z\sim q_\phi$ looks like a nondifferentiable coin flip. Trick: sample a fixed noise $\epsilon$ from a $\phi$-free distribution, then stretch and shift it with $\mu_q(\phi)$ and $\sigma_q(\phi)$. Now $z$ is a smooth function of the encoder parameters, so autodiff just works. At training time you draw $\epsilon$, build $z$, decode, and backprop into both decoder and encoder.

**Picture / real-world.** Think of a baking recipe: $\epsilon$ is a random ``shake of the wrist,'' while $\mu_q$ and $\sigma_q$ are the learned mean location and spread of the batter. Changing the recipe ($\phi$) smoothly changes the loaf ($z$) for the same shake, so you can taste the loaf and adjust the recipe by gradient descent.

**Warm-up.** For $d=1$, $q=\mathcal{N}(\mu,\sigma^2)$ and integrand $z^2$: $\mathbb{E}[z^2]=\mu^2+\sigma^2$, so the exact gradients are $2\mu$ and $2\sigma$. With $z=\mu+\sigma\epsilon$: $\mathbb{E}[\partial_\mu(\mu+\sigma\epsilon)^2]=\mathbb{E}[2(\mu+\sigma\epsilon)]=2\mu$ and $\mathbb{E}[\partial_\sigma(\mu+\sigma\epsilon)^2]=\mathbb{E}[2(\mu+\sigma\epsilon)\epsilon]=2\sigma$, using $\mathbb{E}\epsilon=0$, $\mathbb{E}\epsilon^2=1$.

**Derivation.**

1. **The transformation.** Let the encoder output $\mu_\phi(x,u)\in\mathbb{R}^d$ and $\sigma_\phi(x,u)\in(0,\infty)^d$, and set $$z=g_\phi(\epsilon;x,u)=\mu_\phi(x,u)+\sigma_\phi(x,u)\odot\epsilon,\qquad\epsilon\sim\mathcal{N}(0,I_d).$$

   *The randomness lives in $\epsilon$, whose law does not depend on $\phi$.*

2. **It produces $q_\phi(z\mid x,u)$.** The coordinates $\epsilon_j$ are independent $\mathcal{N}(0,1)$, and $z_j=\mu_j+\sigma_j\epsilon_j$ depends only on $\epsilon_j$, so the $z_j$ are independent. For each $j$ and $t\in\mathbb{R}$, since $\sigma_j>0$, $\Pr(z_j\le t)=\Pr\bigl(\epsilon_j\le(t-\mu_j)/\sigma_j\bigr)=\Phi\bigl((t-\mu_j)/\sigma_j\bigr)$, which is the CDF of $\mathcal{N}(\mu_j,\sigma_j^2)$. Independent coordinates with these marginals form exactly $\mathcal{N}(\mu_\phi,\mathrm{diag}(\sigma_\phi^2))=q_\phi(z\mid x,u)$.

   *Why $\sigma_j>0$ matters: dividing by $\sigma_j$ keeps the direction of the inequality.*

3. **Noise-based objective.** By the law of the unconscious statistician, for any integrable $h$, $\mathbb{E}_{q_\phi}[h(z)]=\mathbb{E}_{\epsilon\sim\mathcal{N}(0,I)}[h(g_\phi(\epsilon;x,u))]$. With $h(z)=\log p_\theta(x\mid z,u)$, $$R(\phi)=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)]=\mathbb{E}_{\epsilon}\bigl[\log p_\theta\bigl(x\mid\mu_\phi+\sigma_\phi\odot\epsilon,u\bigr)\bigr].$$

   *Now $\phi$ appears only inside the integrand, and the measure is fixed.*

4. **Chain-rule gradient.** Assume $z\mapsto\log p_\theta(x\mid z,u)$ and $\phi\mapsto(\mu_\phi,\sigma_\phi)$ are differentiable, and that the gradient below is dominated by an integrable function of $\epsilon$ locally uniformly in $\phi$, so differentiation and expectation can be exchanged (dominated convergence). Write $\nabla_z\ell=\nabla_z\log p_\theta(x\mid z,u)$ at $z=g_\phi(\epsilon)$. Since $\partial z_j/\partial\mu_j=1$ and $\partial z_j/\partial\sigma_j=\epsilon_j$, $$\nabla_\phi R(\phi)=\mathbb{E}_\epsilon\Bigl[\Bigl(\frac{\partial\mu_\phi}{\partial\phi}\Bigr)^{\!\top}\nabla_z\ell+\Bigl(\frac{\partial\sigma_\phi}{\partial\phi}\Bigr)^{\!\top}\bigl(\epsilon\odot\nabla_z\ell\bigr)\Bigr],$$ where $\partial\mu_\phi/\partial\phi$ and $\partial\sigma_\phi/\partial\phi$ are the encoder Jacobians. If the encoder outputs $v=\log\sigma^2$, then $\sigma=e^{v/2}$ and $\partial\sigma_j/\partial v_j=\tfrac12\sigma_j$ is one more chain-rule factor.

   *Why the exchange needs a condition: differentiation under the integral sign is a limit interchange, justified here by dominated convergence.*

5. **Monte Carlo estimator.** Draw $\epsilon^{(1)},\dots,\epsilon^{(S)}\stackrel{\mathrm{iid}}{\sim}\mathcal{N}(0,I)$ and set $z^{(s)}=\mu_\phi+\sigma_\phi\odot\epsilon^{(s)}$. The estimator $$\widehat{\nabla_\phi R}=\frac1S\sum_{s=1}^S\Bigl[\Bigl(\frac{\partial\mu_\phi}{\partial\phi}\Bigr)^{\!\top}\nabla_z\log p_\theta(x\mid z^{(s)},u)+\Bigl(\frac{\partial\sigma_\phi}{\partial\phi}\Bigr)^{\!\top}\bigl(\epsilon^{(s)}\odot\nabla_z\log p_\theta(x\mid z^{(s)},u)\bigr)\Bigr]$$ is unbiased (each term has expectation $\nabla_\phi R$ by Step 4), and its variance is the single-sample variance divided by $S$. In practice it is obtained by automatic differentiation of $\frac1S\sum_s\log p_\theta(x\mid z^{(s)},u)$.

   *Unbiasedness is linearity of expectation; the $1/S$ variance uses independence of the samples.*

**Corner case.** Reparameterization needs a differentiable path from $\phi$ to $z$. For discrete latents there is no such path, and one uses the score-function (REINFORCE) estimator $\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z,u)\,\nabla_\phi\log q_\phi(z\mid x,u)]$ or a continuous relaxation instead.

**Putting it together.** $z=\mu_\phi+\sigma_\phi\odot\epsilon$, $\epsilon\sim\mathcal{N}(0,I)$, has law $q_\phi$; $R(\phi)=\mathbb{E}_\epsilon[\log p_\theta(x\mid\mu_\phi+\sigma_\phi\odot\epsilon,u)]$ and $\nabla_\phi R=\mathbb{E}_\epsilon[(\partial\mu_\phi/\partial\phi)^\top\nabla_z\ell+(\partial\sigma_\phi/\partial\phi)^\top(\epsilon\odot\nabla_z\ell)]$, estimated without bias by averaging over $S$ noise samples.

## Problem 2. Hierarchical VAEs

Model $p_\theta(x,z_1,z_2)=p_\theta(z_2)\,p_\theta(z_1\mid z_2)\,p_\theta(x\mid z_1)$, so $x\perp\!\!\!\perp z_2\mid z_1$. Variational distribution $q_\phi(z_1,z_2\mid x)=q_\phi(z_2\mid x)\,q_\phi(z_1\mid z_2,x)$. All densities are positive and all expectations finite.

### 2.1 Hierarchical ELBO

**Question.** Starting from $\mathrm{KL}(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x))$, prove $\log p_\theta(x)=L_H(x)+\mathrm{KL}(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x))$ with $L_H(x)=\mathbb{E}_{q_\phi(z_1,z_2\mid x)}\bigl[\log\frac{p_\theta(x,z_1,z_2)}{q_\phi(z_1,z_2\mid x)}\bigr]$, and derive $$\begin{aligned}L_H(x)=\;&\mathbb{E}_{q_\phi(z_1,z_2\mid x)}[\log p_\theta(x\mid z_1)]-\mathrm{KL}(q_\phi(z_2\mid x)\,\|\,p_\theta(z_2))\\&-\mathbb{E}_{q_\phi(z_2\mid x)}\bigl[\mathrm{KL}(q_\phi(z_1\mid z_2,x)\,\|\,p_\theta(z_1\mid z_2))\bigr].\end{aligned}$$ Explain why the last KL is averaged over $q_\phi(z_2\mid x)$.

*What is being asked.* The identity is 1.1 with the pair $(z_1,z_2)$ playing the role of $z$. The decomposition comes from splitting the log-ratio along both factorizations and then taking expectations with the tower property, integrating out $z_1$ first.

**Notation hint.** Two latents: $z_2$ is higher-level, $z_1$ is lower-level, with generative factorization $p_\theta(x,z_1,z_2)=p_\theta(z_2)\,p_\theta(z_1\mid z_2)\,p_\theta(x\mid z_1)$. Conditional independence $x\perp\!\!\!\perp z_2\mid z_1$ means that once $z_1$ is known, $z_2$ adds no extra information about $x$ in the generative model. The encoder factorizes as $q_\phi(z_1,z_2\mid x)=q_\phi(z_2\mid x)\,q_\phi(z_1\mid z_2,x)$ (top-down inference matching the generative order). The hierarchical ELBO is $L_H(x)=\mathbb{E}_{q(z_1,z_2\mid x)}[\log p(x,z_1,z_2)-\log q(z_1,z_2\mid x)]$.

*Watch the notation.* Do not confuse the generative order ($z_2\to z_1\to x$) with the inference order written in $q$. The KL in the identity is the joint KL $\mathrm{KL}(q(z_1,z_2\mid x)\|p(z_1,z_2\mid x))$, not a sum of two unrelated 1-D KLs until you expand it. $x\perp\!\!\!\perp z_2\mid z_1$ is a property of $p$, not automatically of $q$.

**In words.** In words: treat the pair $(z_1,z_2)$ exactly like the single $z$ from Problem 1. The same ELBO identity says $\log p(x)=L_H+\mathrm{KL}(q\|p(\cdot\mid x))$. Expanding the joint log-density with the hierarchical factorization gives a reconstruction term that only needs $z_1$, plus KL pieces that compare the encoder's $z_2$ and $z_1\mid z_2$ against the generative prior chain.

**Picture / real-world.** Think of $z_2$ as a coarse sketch (``landscape, dusk'') and $z_1$ as a detailed layout that already includes that sketch. The pixels $x$ are painted only from $z_1$; $z_2$ influences $x$ only by shaping $z_1$. That is what $x\perp z_2\mid z_1$ looks like in a drawing pipeline.

**Warm-up.** If $z_2$ is dropped (a one-layer model with $p(z_1)$ fixed), the formula reduces to the usual $\mathbb{E}_q[\log p(x\mid z_1)]-\mathrm{KL}(q(z_1\mid x)\,\|\,p(z_1))$. The hierarchical version splits the single KL into a top-layer KL and an averaged bottom-layer KL.

**Derivation.**

1. **The exact identity.** Bayes: $p_\theta(z_1,z_2\mid x)=p_\theta(x,z_1,z_2)/p_\theta(x)$. Write $q=q_\phi(z_1,z_2\mid x)$. Then $$\mathrm{KL}(q\,\|\,p_\theta(z_1,z_2\mid x))=\mathbb{E}_q\bigl[\log q-\log p_\theta(x,z_1,z_2)+\log p_\theta(x)\bigr]=-L_H(x)+\log p_\theta(x).$$ So $\log p_\theta(x)=L_H(x)+\mathrm{KL}(q\,\|\,p_\theta(z_1,z_2\mid x))$, and $\log p_\theta(x)-L_H(x)$ is the KL divergence between the approximate and the true posterior.

   *Same algebra as 1.1, with the latent variable $(z_1,z_2)$.*

2. **Split the log-ratio.** Using both factorizations, $$\log\frac{p_\theta(x,z_1,z_2)}{q(z_1,z_2\mid x)}=\log p_\theta(x\mid z_1)+\log\frac{p_\theta(z_2)}{q_\phi(z_2\mid x)}+\log\frac{p_\theta(z_1\mid z_2)}{q_\phi(z_1\mid z_2,x)}.$$

   *Each prior factor is paired with the variational factor for the same variable and the same conditioning.*

3. **Second term: only $z_2$ appears.** The $z_2$-marginal of $q$ is $\int q_\phi(z_2\mid x)\,q_\phi(z_1\mid z_2,x)\,dz_1=q_\phi(z_2\mid x)$, because $q_\phi(\cdot\mid z_2,x)$ integrates to $1$. Hence $$\mathbb{E}_q\Bigl[\log\frac{p_\theta(z_2)}{q_\phi(z_2\mid x)}\Bigr]=\mathbb{E}_{q_\phi(z_2\mid x)}\Bigl[\log\frac{p_\theta(z_2)}{q_\phi(z_2\mid x)}\Bigr]=-\mathrm{KL}(q_\phi(z_2\mid x)\,\|\,p_\theta(z_2)).$$

   *A function of $z_2$ alone only sees the marginal law of $z_2$.*

4. **Third term: tower property.** For an integrable $h(z_1,z_2)$, Fubini's theorem gives $\mathbb{E}_q[h]=\int q_\phi(z_2\mid x)\Bigl(\int q_\phi(z_1\mid z_2,x)\,h(z_1,z_2)\,dz_1\Bigr)dz_2$. With $h=\log\frac{p_\theta(z_1\mid z_2)}{q_\phi(z_1\mid z_2,x)}$ the inner integral is $-\mathrm{KL}(q_\phi(z_1\mid z_2,x)\,\|\,p_\theta(z_1\mid z_2))$, a function of $z_2$. So the third term is $-\mathbb{E}_{q_\phi(z_2\mid x)}\bigl[\mathrm{KL}(q_\phi(z_1\mid z_2,x)\,\|\,p_\theta(z_1\mid z_2))\bigr]$. The first term stays $\mathbb{E}_q[\log p_\theta(x\mid z_1)]$. Adding the three terms gives the stated form of $L_H(x)$.

   *Why this order: $q$ generates $z_2$ first and then $z_1$ given $z_2$, so integrating $z_1$ first leaves a function of $z_2$.*

5. **Why the last KL is averaged over $q_\phi(z_2\mid x)$.** Both $q_\phi(z_1\mid z_2,x)$ and $p_\theta(z_1\mid z_2)$ are conditional on $z_2$, so their KL is a different number for each value of $z_2$. In $L_H$ the value of $z_2$ is not fixed; it is drawn from the encoder, $z_2\sim q_\phi(z_2\mid x)$. The bottom-layer penalty is therefore the average of these conditional KLs over the top-layer codes the encoder actually produces.

   *In code: sample $z_2$ from the encoder, then compute the bottom-layer KL at that $z_2$; averaging over samples estimates the expectation.*

**Corner case.** If $q_\phi(z_1\mid z_2,x)=p_\theta(z_1\mid z_2)$ for all $z_2$, the averaged KL is $0$ and the bottom layer contributes only through the reconstruction term; this is the hierarchical analogue of the collapse in 1.2.

**Putting it together.** $\log p_\theta(x)-L_H(x)=\mathrm{KL}(q_\phi(z_1,z_2\mid x)\,\|\,p_\theta(z_1,z_2\mid x))$, and $L_H=\mathbb{E}_q[\log p_\theta(x\mid z_1)]-\mathrm{KL}(q_\phi(z_2\mid x)\,\|\,p_\theta(z_2))-\mathbb{E}_{q_\phi(z_2\mid x)}[\mathrm{KL}(q_\phi(z_1\mid z_2,x)\,\|\,p_\theta(z_1\mid z_2))]$; the last KL depends on $z_2$, which is random under the encoder.

### 2.2 Marginal priors

**Question.** Prove $L_H(x)=L_M(x)-\mathbb{E}_{q_\phi(z_1\mid x)}\bigl[\mathrm{KL}(q_\phi(z_2\mid z_1,x)\,\|\,p_\theta(z_2\mid z_1))\bigr]$ with $L_M(x)=\mathbb{E}_{q_\phi(z_1\mid x)}[\log p_\theta(x\mid z_1)]-\mathrm{KL}(q_\phi(z_1\mid x)\,\|\,p_\theta(z_1))$. Prove $L_H\le L_M$, find the necessary and sufficient condition for equality, and, for fixed $q_\phi(z_1\mid x)$, the $q(z_2\mid z_1,x)$ that maximizes $L_H$. For an arbitrary $r(z_2\mid z_1)$ prove $\log p_\theta(z_1)=\mathbb{E}_r[\log p_\theta(z_1\mid z_2)]-\mathrm{KL}(r\,\|\,p_\theta(z_2))+\mathrm{KL}(r\,\|\,p_\theta(z_2\mid z_1))$, hence the variational representation $\log p_\theta(z_1)=\sup_r\{\mathbb{E}_r[\log p_\theta(z_1\mid z_2)]-\mathrm{KL}(r\,\|\,p_\theta(z_2))\}$, and determine when the supremum is attained.

*What is being asked.* The joint $q_\phi(z_1,z_2\mid x)$ can be factorized the other way round, as the marginal of $z_1$ times the conditional of $z_2$ given $z_1$; the model joint $p_\theta(z_1,z_2)$ can also be factorized the other way round. Splitting the log-ratio along these reversed factorizations gives $L_H$ as $L_M$ minus an averaged KL. Everything else follows from KL $\ge 0$ and its equality case.

**Notation hint.** The marginal ELBO $L_M(x)$ treats only $z_1$ as latent, with prior $p_\theta(z_1)=\int p_\theta(z_1\mid z_2)p_\theta(z_2)\,dz_2$ and encoder $q_\phi(z_1\mid x)$. The identity to prove is $L_H(x)=L_M(x)-\mathbb{E}_{q(z_1\mid x)}[\mathrm{KL}(q(z_2\mid z_1,x)\|p(z_2\mid z_1))]$. Here $p(z_2\mid z_1)$ is the true generative reverse conditional from Bayes on the prior chain, and $q(z_2\mid z_1,x)$ is the encoder's conditional when $q$ is rewritten as $q(z_1\mid x)\,q(z_2\mid z_1,x)$.

*Watch the notation.* $L_H$ and $L_M$ are two different bounds on the same $\log p(x)$. The correction term is a KL that is $\ge 0$, so $L_H\le L_M$ — the hierarchical ELBO is never better than the marginal one for a fixed $q(z_1\mid x)$, and is strictly worse unless $q(z_2\mid z_1,x)=p(z_2\mid z_1)$. Do not mix $p(z_2\mid z_1)$ (prior reverse) with $p(z_2\mid z_1,x)$ (full posterior).

**In words.** In words: if you only care about $z_1$, the tightest ELBO uses the marginal prior of $z_1$. Introducing an extra latent $z_2$ inside the variational family can only add a nonnegative KL penalty on top. That penalty vanishes precisely when the encoder's $z_2\mid z_1,x$ matches the prior reverse $p(z_2\mid z_1)$ — i.e.\ when $x$ gives no extra information about $z_2$ once $z_1$ is known, matching the generative conditional independence.

**Warm-up.** Take $z_2\sim\mathcal{N}(0,1)$ and $z_1\mid z_2\sim\mathcal{N}(z_2,1)$. Then $p(z_1)=\mathcal{N}(0,2)$ and $p(z_2\mid z_1)=\mathcal{N}(z_1/2,1/2)$. The representation says that, among all $r(z_2\mid z_1)$, the bound $\mathbb{E}_r[\log p(z_1\mid z_2)]-\mathrm{KL}(r\,\|\,\mathcal{N}(0,1))$ reaches $\log p(z_1)=\log\mathcal{N}(z_1;0,2)$ exactly at $r=\mathcal{N}(z_1/2,1/2)$.

**Derivation.**

1. **Reversed factorizations.** Define the variational marginal and conditional $$q_\phi(z_1\mid x)=\int q_\phi(z_2\mid x)\,q_\phi(z_1\mid z_2,x)\,dz_2,\qquad q_\phi(z_2\mid z_1,x)=\frac{q_\phi(z_2\mid x)\,q_\phi(z_1\mid z_2,x)}{q_\phi(z_1\mid x)}$$ (Bayes' rule inside $q$), so that $q_\phi(z_1,z_2\mid x)=q_\phi(z_1\mid x)\,q_\phi(z_2\mid z_1,x)$. In the model, $$p_\theta(z_1)=\int p_\theta(z_2)\,p_\theta(z_1\mid z_2)\,dz_2,\qquad p_\theta(z_2\mid z_1)=\frac{p_\theta(z_2)\,p_\theta(z_1\mid z_2)}{p_\theta(z_1)},$$ so $p_\theta(z_2)\,p_\theta(z_1\mid z_2)=p_\theta(z_1)\,p_\theta(z_2\mid z_1)$.

   *These are the objects that appear in $L_M$ and in the KL term; they are defined, not assumed.*

2. **Split the log-ratio and take expectations.** With the reversed factorizations, $$\log\frac{p_\theta(x,z_1,z_2)}{q_\phi(z_1,z_2\mid x)}=\log p_\theta(x\mid z_1)+\log\frac{p_\theta(z_1)}{q_\phi(z_1\mid x)}+\log\frac{p_\theta(z_2\mid z_1)}{q_\phi(z_2\mid z_1,x)}.$$ The first two terms depend only on $z_1$, whose marginal under $q$ is $q_\phi(z_1\mid x)$; they give $\mathbb{E}_{q_\phi(z_1\mid x)}[\log p_\theta(x\mid z_1)]-\mathrm{KL}(q_\phi(z_1\mid x)\,\|\,p_\theta(z_1))=L_M(x)$. For the third, the tower property (now integrating $z_2$ first, given $z_1$) gives $-\mathbb{E}_{q_\phi(z_1\mid x)}\bigl[\mathrm{KL}(q_\phi(z_2\mid z_1,x)\,\|\,p_\theta(z_2\mid z_1))\bigr]$. Therefore $$L_H(x)=L_M(x)-\mathbb{E}_{q_\phi(z_1\mid x)}\bigl[\mathrm{KL}(q_\phi(z_2\mid z_1,x)\,\|\,p_\theta(z_2\mid z_1))\bigr].$$

   *Same technique as 2.1, applied to the reversed factorizations.*

3. **Inequality, equality condition, and the optimal top layer.** The averaged KL is an expectation of a nonnegative quantity (Gibbs' inequality, 1.1), so $L_H\le L_M$. Equality holds if and only if $\mathbb{E}_{q_\phi(z_1\mid x)}[K(z_1)]=0$ with $K(z_1)=\mathrm{KL}(q_\phi(z_2\mid z_1,x)\,\|\,p_\theta(z_2\mid z_1))\ge 0$; a nonnegative function with zero expectation vanishes almost surely, so this holds if and only if $K(z_1)=0$ for $q_\phi(z_1\mid x)$-a.e. $z_1$, i.e. (by the equality case of Gibbs) $$q_\phi(z_2\mid z_1,x)=p_\theta(z_2\mid z_1)\quad\text{for }q_\phi(z_1\mid x)\text{-a.e. }z_1\text{ and a.e. }z_2.$$ For fixed $q_\phi(z_1\mid x)$, the term $L_M(x)$ does not depend on the conditional $q(z_2\mid z_1,x)$. So $L_H$ is maximized exactly when the averaged KL is $0$, by the same condition: the optimal conditional is the model's top-layer posterior $p_\theta(z_2\mid z_1)$, which does not depend on $x$, and the maximal value is $L_M(x)$.

   *Interpretation: the hierarchical bound loses exactly the mismatch between the encoder's top layer and the model's own posterior over $z_2$.*

4. **The identity for $\log p_\theta(z_1)$.** Fix $z_1$ and let $r=r(z_2\mid z_1)$ be any density with $r>0$ only where $p_\theta(z_2\mid z_1)>0$. For every such $z_2$, Step 1 gives $\log p_\theta(z_1)=\log p_\theta(z_2)+\log p_\theta(z_1\mid z_2)-\log p_\theta(z_2\mid z_1)$. Add and subtract $\log r(z_2\mid z_1)$ and take $\mathbb{E}_r$; the left side does not depend on $z_2$: $$\begin{aligned}\log p_\theta(z_1)&=\mathbb{E}_r[\log p_\theta(z_1\mid z_2)]+\mathbb{E}_r\Bigl[\log\frac{p_\theta(z_2)}{r}\Bigr]+\mathbb{E}_r\Bigl[\log\frac{r}{p_\theta(z_2\mid z_1)}\Bigr]\\&=\mathbb{E}_r[\log p_\theta(z_1\mid z_2)]-\mathrm{KL}(r\,\|\,p_\theta(z_2))+\mathrm{KL}(r\,\|\,p_\theta(z_2\mid z_1)).\end{aligned}$$

   *This is the ELBO identity of 1.1 with $z_1$ playing the role of the observation and $z_2$ the role of the latent.*

5. **Variational representation and when the supremum is attained.** Let $F(r)=\mathbb{E}_r[\log p_\theta(z_1\mid z_2)]-\mathrm{KL}(r\,\|\,p_\theta(z_2))$. Step 4 gives $\log p_\theta(z_1)=F(r)+\mathrm{KL}(r\,\|\,p_\theta(z_2\mid z_1))\ge F(r)$ for every $r$, so $\sup_rF(r)\le\log p_\theta(z_1)$. The choice $r=p_\theta(z_2\mid z_1)$ makes the KL zero, so $F(r)=\log p_\theta(z_1)$ and the supremum equals $\log p_\theta(z_1)$ and is a maximum. It is attained by $r$ if and only if $\mathrm{KL}(r\,\|\,p_\theta(z_2\mid z_1))=0$, i.e. if and only if $r(\cdot\mid z_1)=p_\theta(\cdot\mid z_1)$ almost everywhere.

   *Why this is useful: $\log p_\theta(z_1)$ inside $L_M$ is intractable, but $F(r)$ only needs the tractable factors $p_\theta(z_1\mid z_2)$ and $p_\theta(z_2)$.*

6. **How the pieces fit.** Replace $\log p_\theta(z_1)$ in $L_M$ by $F(r)$ with the choice $r=q_\phi(z_2\mid z_1,x)$: $$\begin{aligned}&\mathbb{E}_{q_\phi(z_1\mid x)}\Bigl[\log p_\theta(x\mid z_1)+\mathbb{E}_{q_\phi(z_2\mid z_1,x)}\bigl[\log p_\theta(z_1\mid z_2)+\log p_\theta(z_2)-\log q_\phi(z_2\mid z_1,x)\bigr]\\&\qquad-\log q_\phi(z_1\mid x)\Bigr]=L_H(x),\end{aligned}$$ since the integrand is $\log\frac{p_\theta(x,z_1,z_2)}{q_\phi(z_1,z_2\mid x)}$. So $L_H$ is $L_M$ with the intractable $\log p_\theta(z_1)$ replaced by its variational lower bound, which explains $L_H\le L_M$ a second way, with the same equality condition.

   *The averaged KL in Step 2 is exactly the slack of this inner variational bound.*

**Corner case.** If $q_\phi(z_2\mid z_1,x)$ is restricted to a parametric family that does not contain $p_\theta(z_2\mid z_1)$, the gap $L_M-L_H$ stays strictly positive; this is one reason hierarchical VAEs use top-down inference networks that share parameters with the prior.

**Putting it together.** $L_H=L_M-\mathbb{E}_{q_\phi(z_1\mid x)}[\mathrm{KL}(q_\phi(z_2\mid z_1,x)\,\|\,p_\theta(z_2\mid z_1))]\le L_M$, with equality iff $q_\phi(z_2\mid z_1,x)=p_\theta(z_2\mid z_1)$ for $q_\phi(z_1\mid x)$-a.e. $z_1$; that conditional is the maximizer for fixed $q_\phi(z_1\mid x)$. $\log p_\theta(z_1)=\max_r\{\mathbb{E}_r[\log p_\theta(z_1\mid z_2)]-\mathrm{KL}(r\,\|\,p_\theta(z_2))\}$, attained exactly at $r=p_\theta(z_2\mid z_1)$.

## Problem 3. Flow-based priors in VAEs

Prior defined by an invertible flow: $u\sim p_0(u)=\mathcal{N}(u;0,I_d)$, $z=f_\psi(u)$, $x\sim p_\theta(x\mid z)$. The map $f_\psi$ and its inverse are continuously differentiable with nonsingular Jacobians. $p_\psi(z)$ is the induced prior and $q_\phi(z\mid x)$ the variational posterior. All expressions are finite.

### 3.1 Flow prior and ELBO

**Question.** Using change of variables, derive the ELBO for the flow prior and show $L_{\theta,\psi}(x)=\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\,\|\,p_\psi(z))$ with $\mathrm{KL}(q_\phi\,\|\,p_\psi)=\mathbb{E}_{q_\phi(z\mid x)}\bigl[\log q_\phi(z\mid x)-\log p_0(f_\psi^{-1}(z))+\log|\det J_{f_\psi}(f_\psi^{-1}(z))|\bigr]$.

*What is being asked.* Two ingredients: the density of $z=f_\psi(u)$ from the change-of-variables formula, and the ELBO of 1.1 and 1.2 with prior $p_\psi$. Substituting the first into the KL term of the second gives the formula.

**Notation hint.** Base density $p_0(u)=\mathcal{N}(u;0,I_d)$. Invertible flow $z=f_\psi(u)$ with inverse $u=f_\psi^{-1}(z)$ and Jacobian $J_f(u)=\partial f_\psi(u)/\partial u$. Change of variables: $p_\psi(z)=p_0(f_\psi^{-1}(z))\,|\det\partial f_\psi^{-1}(z)/\partial z|$. Equivalently $p_\psi(z)=p_0(u)\,|\det J_f(u)|^{-1}$ at $u=f_\psi^{-1}(z)$. The ELBO with this prior is $L_{\theta,\psi}(x)=\mathbb{E}_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\|p_\psi(z))$.

*Watch the notation.* The flow parameters $\psi$ live in the prior, not in the decoder, in this part. $|\det|$ is the absolute value of the determinant — a missing absolute value flips signs of oriented volumes. Change-of-variables uses the inverse Jacobian when expressing the density in $z$-coordinates; mixing $f$ and $f^{-1}$ is the usual trap. $p_\psi(z)$ is still a density on the same $\mathbb{R}^d$ as $z$.

**In words.** In words: a plain Gaussian prior is often too rigid for the codes the encoder wants to use. Push a simple Gaussian $u$ through a flexible invertible map $f_\psi$ to get a warped prior $p_\psi(z)$. Because $f_\psi$ is invertible, you still have an exact density via the change-of-variables formula, so the KL term in the ELBO remains well-defined (and, with a careful architecture, still tractable).

**Picture / real-world.** Imagine pouring sand ($u\sim\mathcal{N}(0,I)$) onto a rubber sheet and then stretching the sheet with $f_\psi$. The sand piles into a fancy shape in $z$-space, but because you know exactly how the sheet stretched ($|\det J|$), you still know the height of the pile everywhere.

**Warm-up.** For $d=1$ and $f(u)=au+b$ with $a\neq 0$: $f^{-1}(z)=(z-b)/a$ and $J_f=a$, so the formula gives $p_\psi(z)=\mathcal{N}((z-b)/a;0,1)/|a|=\mathcal{N}(z;b,a^2)$, the familiar density of $au+b$.

**Derivation.**

1. **Change of variables for $z=f_\psi(u)$.** For a Borel set $A$, $\Pr(z\in A)=\Pr(u\in f_\psi^{-1}(A))=\int_{f_\psi^{-1}(A)}p_0(u)\,du$. The substitution $u=f_\psi^{-1}(z)$, a $C^1$ bijection with $C^1$ inverse, turns this into $\int_Ap_0(f_\psi^{-1}(z))\,|\det J_{f_\psi^{-1}}(z)|\,dz$ (multivariate substitution rule). Since this holds for every $A$, $$p_\psi(z)=p_0(f_\psi^{-1}(z))\,|\det J_{f_\psi^{-1}}(z)|.$$ Differentiating $f_\psi(f_\psi^{-1}(z))=z$ gives $J_{f_\psi}(f_\psi^{-1}(z))\,J_{f_\psi^{-1}}(z)=I$, so $\det J_{f_\psi^{-1}}(z)=1/\det J_{f_\psi}(f_\psi^{-1}(z))$ and $$\log p_\psi(z)=\log p_0(f_\psi^{-1}(z))-\log|\det J_{f_\psi}(f_\psi^{-1}(z))|.$$

   *Why the absolute value: densities are nonnegative and the substitution rule uses $|\det|$, which measures volume change regardless of orientation.*

2. **ELBO with the flow prior.** The marginal likelihood is $p_{\theta,\psi}(x)=\int p_\theta(x\mid z)\,p_\psi(z)\,dz$. Exactly as in 1.1 (Jensen) and 1.2 (splitting the logarithm), $$\log p_{\theta,\psi}(x)\ge L_{\theta,\psi}(x)=\mathbb{E}_{q_\phi}\Bigl[\log\frac{p_\theta(x\mid z)\,p_\psi(z)}{q_\phi(z\mid x)}\Bigr]=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\,\|\,p_\psi(z)).$$

   *Nothing about the ELBO depends on the prior being Gaussian; any prior density can be used.*

3. **Expand the KL term.** Insert the log-density of Step 1 into $\mathrm{KL}(q_\phi\,\|\,p_\psi)=\mathbb{E}_{q_\phi}[\log q_\phi(z\mid x)-\log p_\psi(z)]$: $$\mathrm{KL}(q_\phi\,\|\,p_\psi)=\mathbb{E}_{q_\phi(z\mid x)}\bigl[\log q_\phi(z\mid x)-\log p_0(f_\psi^{-1}(z))+\log|\det J_{f_\psi}(f_\psi^{-1}(z))|\bigr].$$

   *Every term is computable for a sample $z\sim q_\phi$, provided $f_\psi^{-1}$ and the Jacobian determinant are cheap, which is what flow architectures are designed for.*

**Corner case.** If $f_\psi$ is the identity, $J=I$, the log-determinant term is $0$ and $p_\psi=p_0$: the formula reduces to the standard VAE with prior $\mathcal{N}(0,I)$.

**Putting it together.** $p_\psi(z)=p_0(f_\psi^{-1}(z))/|\det J_{f_\psi}(f_\psi^{-1}(z))|$, so $L_{\theta,\psi}=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z)]-\mathbb{E}_{q_\phi}[\log q_\phi(z\mid x)-\log p_0(f_\psi^{-1}(z))+\log|\det J_{f_\psi}(f_\psi^{-1}(z))|]$.

### 3.2 Equivalent models

**Question.** With prior $p_0(u)$ and decoder $\tilde p_{\theta,\psi}(x\mid u)=p_\theta(x\mid f_\psi(u))$, prove $p_{\theta,\psi}(x)=\int p_\theta(x\mid f_\psi(u))\,p_0(u)\,du$. For $z\sim q_\phi(z\mid x)$ and $u=f_\psi^{-1}(z)$, derive $r_{\phi,\psi}(u\mid x)=q_\phi(f_\psi(u)\mid x)\,|\det J_{f_\psi}(u)|$, prove $\mathrm{KL}(q_\phi(z\mid x)\,\|\,p_\psi(z))=\mathrm{KL}(r_{\phi,\psi}(u\mid x)\,\|\,p_0(u))$, and show the two ELBOs are equal. Then for $f(u_1,u_2)=(u_1,u_2+u_1^2)$ and $q(z\mid x)=\mathcal{N}(z;0,I_2)$, find $r(u\mid x)$, prove it is not a diagonal Gaussian, and explain why equivalence of ELBO optimization can break down under a diagonal-Gaussian restriction.

*What is being asked.* The flow can be placed either in the prior ($z$-space) or in the decoder ($u$-space). The change of variables $z=f_\psi(u)$ maps every object of one representation to the matching object of the other, and KL divergence is invariant under a common bijection. Restricting the variational family breaks the symmetry, because the bijection does not map diagonal Gaussians to diagonal Gaussians.

**Notation hint.** Equivalent model: keep prior $p_0(u)$ and define a warped decoder $\tilde p_{\theta,\psi}(x\mid u)=p_\theta(x\mid f_\psi(u))$. Marginal likelihood $p_{\theta,\psi}(x)=\int p_\theta(x\mid f_\psi(u))\,p_0(u)\,du$. Pushforward of the encoder: if $z\sim q_\phi(z\mid x)$ and $u=f_\psi^{-1}(z)$, then $u$ has density $q_\phi(f_\psi(u)\mid x)\,|\det J_f(u)|$. The claim is that the two parameterizations induce the same family of marginals $p(x)$.

*Watch the notation.* ``Equivalent'' means same marginal $p(x)$, not same ELBO numerical value for a fixed $q$ without adjusting the encoder. When you move the flow from the prior into the decoder, the variational distribution must be pushed through $f_\psi^{-1}$ as well, or the KL comparison is in the wrong space. $u$ and $z$ are two coordinate systems for the same latent degree of freedom.

**In words.** In words: putting the flow in the prior ($z$-space) or folding it into the decoder ($u$-space) is a change of bookkeeping. Integrating $p(x\mid f(u))p_0(u)$ is exactly the same calculation as integrating $p(x\mid z)p_\psi(z)$ after the substitution $z=f(u)$. So expressivity is unchanged; what changes is where you implement the Jacobian correction in code.

**Warm-up.** For $d=1$, $f(u)=2u$ and $q=\mathcal{N}(0,1)$: $r(u)=q(2u)\cdot 2=\mathcal{N}(u;0,1/4)$, and $p_\psi=\mathcal{N}(0,4)$. Both $\mathrm{KL}(\mathcal{N}(0,1)\,\|\,\mathcal{N}(0,4))$ and $\mathrm{KL}(\mathcal{N}(0,\tfrac14)\,\|\,\mathcal{N}(0,1))$ equal $\log 2+\tfrac18-\tfrac12=0.3181$ by the formula of 1.3.

**Derivation.**

1. **Marginal likelihood in $u$-space.** $p_{\theta,\psi}(x)=\int p_\theta(x\mid z)\,p_\psi(z)\,dz$. Substitute $z=f_\psi(u)$, so $dz=|\det J_{f_\psi}(u)|\,du$, and use 3.1 in the form $p_\psi(f_\psi(u))\,|\det J_{f_\psi}(u)|=p_0(u)$: $$\begin{aligned}p_{\theta,\psi}(x)&=\int p_\theta(x\mid f_\psi(u))\,p_\psi(f_\psi(u))\,|\det J_{f_\psi}(u)|\,du\\&=\int p_\theta(x\mid f_\psi(u))\,p_0(u)\,du=\int\tilde p_{\theta,\psi}(x\mid u)\,p_0(u)\,du.\end{aligned}$$

   *The two generative models define the same distribution of $x$.*

2. **Density of $u=f_\psi^{-1}(z)$.** Apply the change-of-variables formula of 3.1 to the bijection $f_\psi^{-1}$, whose inverse is $f_\psi$: $$r_{\phi,\psi}(u\mid x)=q_\phi(f_\psi(u)\mid x)\,|\det J_{f_\psi}(u)|.$$

   *Same formula as 3.1 with the roles of $f_\psi$ and $f_\psi^{-1}$ exchanged.*

3. **KL invariance.** Divide the density of Step 2 by $p_0(u)=p_\psi(f_\psi(u))\,|\det J_{f_\psi}(u)|$; the Jacobian factors cancel: $\frac{r_{\phi,\psi}(u\mid x)}{p_0(u)}=\frac{q_\phi(f_\psi(u)\mid x)}{p_\psi(f_\psi(u))}$. Hence, substituting $z=f_\psi(u)$ at the end, $$\begin{aligned}\mathrm{KL}(r_{\phi,\psi}\,\|\,p_0)&=\int q_\phi(f_\psi(u)\mid x)\,|\det J_{f_\psi}(u)|\log\frac{q_\phi(f_\psi(u)\mid x)}{p_\psi(f_\psi(u))}\,du\\&=\int q_\phi(z\mid x)\log\frac{q_\phi(z\mid x)}{p_\psi(z)}\,dz=\mathrm{KL}(q_\phi\,\|\,p_\psi).\end{aligned}$$

   *KL divergence only compares two distributions, and applying the same bijection to both does not change the comparison.*

4. **Equal ELBOs.** If $u\sim r_{\phi,\psi}(\cdot\mid x)$, then $f_\psi(u)\sim q_\phi(\cdot\mid x)$ (Step 2 read backwards). So the reconstruction terms agree: $\mathbb{E}_{r_{\phi,\psi}}[\log\tilde p_{\theta,\psi}(x\mid u)]=\mathbb{E}_{r_{\phi,\psi}}[\log p_\theta(x\mid f_\psi(u))]=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z)]$. With Step 3, $$\tilde L(x)=\mathbb{E}_{r_{\phi,\psi}}[\log\tilde p_{\theta,\psi}(x\mid u)]-\mathrm{KL}(r_{\phi,\psi}\,\|\,p_0)=\mathbb{E}_{q_\phi}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi\,\|\,p_\psi)=L_{\theta,\psi}(x).$$

   *The ELBOs are equal whenever the variational distributions are related by $u=f_\psi^{-1}(z)$.*

5. **The counterexample density.** For $f(u_1,u_2)=(u_1,u_2+u_1^2)$: $J_f(u)=\begin{pmatrix}1&0\\2u_1&1\end{pmatrix}$, so $\det J_f(u)=1$, and $f$ is a bijection of $\mathbb{R}^2$ with inverse $f^{-1}(z_1,z_2)=(z_1,z_2-z_1^2)$. With $q=\mathcal{N}(0,I_2)$, Step 2 gives $$r(u\mid x)=\mathcal{N}(u_1;0,1)\,\mathcal{N}(u_2+u_1^2;0,1)=\frac{1}{2\pi}\exp\Bigl(-\frac{u_1^2}{2}-\frac{(u_2+u_1^2)^2}{2}\Bigr).$$

   *The Jacobian determinant is $1$, so only the argument of $q$ changes.*

6. **$r$ is not a diagonal Gaussian (not even Gaussian).** The logarithm of any Gaussian density on $\mathbb{R}^2$ is a polynomial of degree at most $2$ in $(u_1,u_2)$. Here $$\log r(u\mid x)=-\log(2\pi)-\frac{u_1^2}{2}-\frac{u_2^2}{2}-u_1^2u_2-\frac{u_1^4}{2},$$ which contains the degree-$4$ term $-u_1^4/2$ and the degree-$3$ term $-u_1^2u_2$. A polynomial identity cannot hold with different degrees, so $r$ is not Gaussian, in particular not a diagonal Gaussian. (Moments confirm it: under $r$, $u_2=z_2-z_1^2$ has mean $-1$, variance $3$ and third central moment $-\mathbb{E}[(z_1^2-1)^3]=-8\neq 0$, while a Gaussian has zero third central moment.)

   *Why the cross term matters: $u_2$ is shifted by $-u_1^2$, so the two coordinates of $u$ are dependent, although uncorrelated, which no diagonal Gaussian allows.*

7. **Why equivalence breaks under the restriction.** Without restrictions, Step 4 shows that the map $q\mapsto r$ is a bijection between all variational distributions in the two spaces that preserves the ELBO, so both problems have the same optimum. With the restriction, the problems are $\max_{q\in\mathcal{D}_z}L(q)$ and $\max_{r\in\mathcal{D}_u}\tilde L(r)$, where $\mathcal{D}$ denotes diagonal Gaussians. Steps 5–6 show that this bijection sends the diagonal Gaussian $q=\mathcal{N}(0,I_2)$ outside $\mathcal{D}_u$, so the two restricted problems search over different sets of distributions and their optima can differ. Concretely, suppose that for some $x$ the true posterior in $z$-space is $\mathcal{N}(0,I_2)$. Such a decoder exists: for instance $p_\theta(\cdot\mid z)=\mathcal{N}(x,s(z)^2)$ with $s(z)$ chosen so that $p_\theta(x\mid z)$ is proportional to $\mathcal{N}(z;0,I_2)/p_\psi(z)$. Then the $z$-family attains $L=\log p_{\theta,\psi}(x)$. The $u$-space posterior is the pushforward, which is the non-Gaussian $r$ above, and by 1.1 the ELBO equals $\log p(x)$ only when the variational distribution equals the posterior a.e.; so no diagonal Gaussian in $u$-space attains $\log p_{\theta,\psi}(x)$.

   *The generative models are equivalent, but restricted variational inference is not invariant under a nonlinear change of variables.*

**Corner case.** If $f_\psi$ is affine with a diagonal linear part, $f(u)=a\odot u+b$, it maps diagonal Gaussians to diagonal Gaussians in both directions, and the restricted problems are equivalent too. The breakdown needs a map that mixes coordinates or is nonlinear.

**Putting it together.** $p_{\theta,\psi}(x)=\int p_\theta(x\mid f_\psi(u))p_0(u)\,du$, $r_{\phi,\psi}(u\mid x)=q_\phi(f_\psi(u)\mid x)|\det J_{f_\psi}(u)|$, the KL terms and the ELBOs coincide. For $f(u)=(u_1,u_2+u_1^2)$ and $q=\mathcal{N}(0,I_2)$, $r(u)=\mathcal{N}(u_1;0,1)\,\mathcal{N}(u_2+u_1^2;0,1)$, whose log-density has a $u_1^4$ term, so it is not Gaussian; diagonal-Gaussian families in the two spaces are different sets, and their best ELBOs can differ.

## Problem 4. Normalizing flows and dequantization

Flows model continuous densities with invertible maps; images are discrete. Following Flow++, discrete data are modelled through dequantization. Throughout, $p_\theta$ is a density on $\mathbb{R}^D$, $x\in\mathbb{Z}^D$, and $B_x=x+[0,1)^D$.

### 4.1 Affine coupling layers

**Question.** For $h=(h_A,h_B)$ with $d_A+d_B=D$, $f_\theta$ is $y_A=h_A$, $y_B=h_B\odot\exp(s_\theta(h_A))+t_\theta(h_A)$, with $s_\theta,t_\theta:\mathbb{R}^{d_A}\to\mathbb{R}^{d_B}$ differentiable. With $h\sim p_0$ and $y=f_\theta(h)\sim p_\theta$, prove $f_\theta$ is invertible and $\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_{j=1}^{d_B}s_{\theta,j}(y_A)$. Give the inverse and explain why the determinant stays tractable for neural-network $s_\theta,t_\theta$.

*What is being asked.* Because $y_A=h_A$, the block $h_A$ is read off directly from $y$, and then $h_B$ solves an elementwise affine equation whose coefficients are known. The Jacobian is block lower-triangular with a diagonal block, so its determinant is a product of exponentials and never involves the Jacobians of the networks.

**Notation hint.** Split $h=(h_A,h_B)$ with dimensions $d_A+d_B=D$. Affine coupling: $y_A=h_A$ (identity) and $y_B=h_B\odot\exp(s_\theta(h_A))+t_\theta(h_A)$ with scale net $s_\theta$ and shift net $t_\theta$. Inverse: $h_A=y_A$, $h_B=(y_B-t_\theta(y_A))\odot\exp(-s_\theta(y_A))$. The Jacobian of $f_\theta$ is triangular in a suitable ordering, so $\log|\det J|=\sum_{j=1}^{d_B}s_\theta(h_A)_j$ (sum of the scales).

*Watch the notation.* $s_\theta$ outputs log-scales, not raw multipliers — that is why you see $\exp(s_\theta)$. The identity half $y_A=h_A$ is what makes the map trivially invertible and the Jacobian triangular. Do not apply $s_\theta,t_\theta$ to $h_B$; they may only look at $h_A$. Stacking couplings with alternating partitions is needed so every coordinate eventually gets transformed.

**In words.** In words: change half of the coordinates with an affine transform whose slope and intercept are neural nets of the other half. Because the first half is copied unchanged, you can undo the map by reading $h_A$ off $y_A$ and subtracting/dividing on $h_B$. The volume change collapses to the sum of the log-slopes — cheap, exact, and GPU-friendly. That is why RealNVP/Glow-style couplings are popular.

**Picture / real-world.** Look at the affine-coupling figure: the $A$ wires pass straight through; the $B$ wires get a learned stretch-and-shift controlled by $A$. Invertibility is ``read $A$, then undo the stretch on $B$.'' No iterative solver, no approximate inverse.

**Warm-up.** For $D=2$, $d_A=d_B=1$, $s(a)=a$, $t(a)=0$: $y=(h_1,\,h_2e^{h_1})$, inverse $h=(y_1,\,y_2e^{-y_1})$, Jacobian $\begin{pmatrix}1&0\\h_2e^{h_1}&e^{h_1}\end{pmatrix}$ with determinant $e^{h_1}=e^{y_1}$, so $\log p_\theta(y)=\log p_0(y_1,y_2e^{-y_1})-y_1$.

**Derivation.**

1. **Inverse map.** Given $y$, the first block forces $h_A=y_A$. Then $y_B=h_B\odot e^{s_\theta(y_A)}+t_\theta(y_A)$ with known $s_\theta(y_A),t_\theta(y_A)$, and $e^{s_{\theta,j}}>0$, so the unique solution is $$h_A=y_A,\qquad h_B=\bigl(y_B-t_\theta(y_A)\bigr)\odot\exp(-s_\theta(y_A)).$$ The map $g(y)=(y_A,(y_B-t_\theta(y_A))\odot e^{-s_\theta(y_A)})$ satisfies $g(f_\theta(h))=h$ and $f_\theta(g(y))=y$ (direct substitution), so $f_\theta$ is a bijection of $\mathbb{R}^D$ with inverse $g$, and $g$ is differentiable because $s_\theta,t_\theta$ are.

   *No network needs to be inverted: $s_\theta$ and $t_\theta$ are only evaluated, at $y_A=h_A$.*

2. **Jacobian and its determinant.** In block form, $$J_{f_\theta}(h)=\begin{pmatrix}I_{d_A}&0\\[2pt]\dfrac{\partial y_B}{\partial h_A}&\mathrm{diag}\bigl(e^{s_\theta(h_A)}\bigr)\end{pmatrix},$$ since $y_A$ does not depend on $h_B$ and $\partial y_{B,j}/\partial h_{B,k}=e^{s_{\theta,j}(h_A)}\delta_{jk}$. A block lower-triangular matrix is lower-triangular, and the determinant of a triangular matrix is the product of its diagonal entries (expand along the first row and use induction). Hence $\det J_{f_\theta}(h)=\prod_{j=1}^{d_B}e^{s_{\theta,j}(h_A)}=\exp\bigl(\sum_js_{\theta,j}(h_A)\bigr)>0$.

   *The off-diagonal block $\partial y_B/\partial h_A$, which contains the network Jacobians, does not enter the determinant.*

3. **Log-density.** By the change-of-variables formula of 3.1, $p_\theta(y)=p_0(f_\theta^{-1}(y))\,/\,|\det J_{f_\theta}(f_\theta^{-1}(y))|$. At $h=f_\theta^{-1}(y)$ we have $h_A=y_A$, so $$\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_{j=1}^{d_B}s_{\theta,j}(y_A).$$

   *Why $y_A$ appears: the determinant is evaluated at the preimage, whose $A$-block equals $y_A$.*

4. **Why it stays tractable, and compositions.** Computing $\log|\det J|$ costs $O(d_B)$ additions and one evaluation of $s_\theta$, whatever the architecture of $s_\theta$ and $t_\theta$; a general $D\times D$ determinant costs $O(D^3)$. A single layer leaves $h_A$ unchanged, so flows alternate the partition between layers (or permute coordinates). For a composition $f=f_K\circ\cdots\circ f_1$, the chain rule gives $J_f=J_{f_K}\cdots J_{f_1}$ evaluated along the intermediate points, and $\det$ is multiplicative, so $\log|\det J_f|=\sum_k\log|\det J_{f_k}|$: still a sum of cheap terms.

   *Expressiveness comes from arbitrary networks $s_\theta,t_\theta$; tractability comes from the triangular structure.*

**Corner case.** With $s_\theta\equiv 0$ the layer is volume preserving (NICE-style additive coupling): $\log|\det J|=0$ and $p_\theta(y)=p_0(f_\theta^{-1}(y))$.

**Putting it together.** $f_\theta^{-1}(y)=(y_A,(y_B-t_\theta(y_A))\odot e^{-s_\theta(y_A)})$, $\det J_{f_\theta}=\exp(\sum_js_{\theta,j}(h_A))$, $\log p_\theta(y)=\log p_0(f_\theta^{-1}(y))-\sum_{j}s_{\theta,j}(y_A)$; tractable because the Jacobian is triangular, for any networks $s_\theta,t_\theta$.

### 4.2 From continuous densities to discrete probabilities

**Question.** With $y\sim p_\theta$ and $x=\lfloor y\rfloor$ elementwise, prove $P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du$, prove that $P_\theta$ is a probability mass function on $\mathbb{Z}^D$, and explain the difference between the density $p_\theta(x)$ and the mass $P_\theta(x)$.

*What is being asked.* The event $\lfloor y\rfloor=x$ is exactly $y\in B_x$, so the mass is the integral of the density over the bin, and a translation moves the bin to the unit cube. The bins partition space, which gives total mass $1$.

**Notation hint.** Discrete observation $x\in\mathbb{Z}^D$ (e.g.\ integer pixel intensities). Continuous density $p_\theta$ on $\mathbb{R}^D$. Dequantization bin $B_x=[0,1)^D+x=\{y:x\le y<x+1\text{ coordinatewise}\}$. The discrete probability is $P_\theta(x)=\int_{B_x}p_\theta(y)\,dy=\int_{[0,1)^D}p_\theta(x+u)\,du$. A pmf on $\mathbb{Z}^D$ must satisfy $P_\theta(x)\ge 0$ and $\sum_{x\in\mathbb{Z}^D}P_\theta(x)=1$.

*Watch the notation.* $P_\theta$ (capital) is a probability mass function; $p_\theta$ (lowercase) is a continuous density — different objects. The bin is half-open $[0,1)^D$, matching $\lfloor y\rfloor$. $\lfloor\cdot\rfloor$ is elementwise. Summing $P_\theta(x)$ over all integer $x$ recovers $\int_{\mathbb{R}^D}p_\theta=1$ by partitioning $\mathbb{R}^D$ into unit cubes.

**In words.** In words: images are discrete (0–255 integers), but normalizing flows give continuous densities. The honest link is: pretend each integer pixel $x_i$ stands for a continuous value smeared uniformly across the unit interval $[x_i,x_i+1)$. The probability of the discrete image is the integral of the continuous density over that little cube. That integral is automatically a valid pmf because the cubes tile space.

**Picture / real-world.** Picture a histogram: each integer bin has width 1. A continuous density $p_\theta$ is a smooth curve; $P_\theta(x)$ is the area under the curve inside bin $x$. Training a flow on raw integers without this step would put Dirac spikes on a lattice — which a smooth invertible map from a Gaussian cannot represent.

**Warm-up.** For $D=1$ and $p_\theta$ uniform on $[0,\tfrac12)$, i.e. $p_\theta=2$ there: $P_\theta(0)=\int_0^1p_\theta(u)\,du=1$, while $p_\theta(0)=2>1$. A density value is not a probability.

**Derivation.**

1. **The event is the bin.** For each coordinate, $\lfloor y_i\rfloor=x_i$ if and only if $x_i\le y_i<x_i+1$. So $\{\lfloor y\rfloor=x\}=\{y\in x+[0,1)^D\}=\{y\in B_x\}$, and $$P_\theta(x)=\Pr(\lfloor y\rfloor=x)=\int_{B_x}p_\theta(y)\,dy.$$

   *The floor is applied elementwise, so the bin is a product of half-open unit intervals.*

2. **Translate to the unit cube.** Substitute $y=x+u$, a translation with Jacobian determinant $1$, which maps $[0,1)^D$ onto $B_x$: $$P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du.$$

   *Translations preserve volume.*

3. **A valid probability mass function.** $P_\theta(x)\ge 0$ because $p_\theta\ge 0$. The half-open bins are pairwise disjoint and their union is $\mathbb{R}^D$: every $y$ lies in exactly one bin, namely $B_{\lfloor y\rfloor}$. By countable additivity of the probability measure of $y$ (equivalently, monotone convergence for the nonnegative integrand), $$\sum_{x\in\mathbb{Z}^D}P_\theta(x)=\sum_{x\in\mathbb{Z}^D}\int_{B_x}p_\theta(y)\,dy=\int_{\mathbb{R}^D}p_\theta(y)\,dy=1.$$

   *With half-open bins the partition is exact; boundaries are not even an issue, and in any case they have Lebesgue measure zero.*

4. **Density versus mass.** $p_\theta(x)$ is the value of a density at the single point $x$: it has units of probability per unit volume, can exceed $1$, and the probability of the single point $\{x\}$ under $p_\theta$ is $0$. $P_\theta(x)$ is a probability, in $[0,1]$, of the whole bin $B_x$. They are related by $P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du$, so $P_\theta(x)\approx p_\theta(x)$ only when $p_\theta$ is nearly constant on the unit bin. Maximizing $p_\theta$ at the integer points alone is ill-posed: a density can put arbitrarily tall, narrow spikes at the integers, so $\sum_i\log p_\theta(x_i)$ is unbounded, while $\sum_i\log P_\theta(x_i)\le 0$.

   *This is why discrete data require dequantization: the continuous model has to be evaluated on bins, not points.*

**Corner case.** If pixel values are rescaled to $[0,1]$ with bin width $1/256$, the bin has volume $256^{-D}$ and $\log P_\theta(x)\approx\log p_\theta(x)-D\log 256$ when $p_\theta$ is nearly constant on the bin; this is the source of the $\log 256$ correction in bits-per-dimension.

**Putting it together.** $P_\theta(x)=\Pr(y\in B_x)=\int_{[0,1)^D}p_\theta(x+u)\,du\ge 0$, and $\sum_xP_\theta(x)=\int_{\mathbb{R}^D}p_\theta=1$ because the bins partition $\mathbb{R}^D$. $p_\theta(x)$ is a density value (can exceed $1$); $P_\theta(x)$ is the probability of a bin.

### 4.3 Variational dequantization

**Question.** With $q_\phi(u\mid x)$ supported on $[0,1)^D$, positive a.e. there, prove by importance sampling and Jensen that $\log P_\theta(x)\ge L_{DQ}(\theta,\phi;x)=\mathbb{E}_{q_\phi(u\mid x)}\bigl[\log\frac{p_\theta(x+u)}{q_\phi(u\mid x)}\bigr]$. With $H(q_\phi(\cdot\mid x))=-\mathbb{E}_{q_\phi}[\log q_\phi(u\mid x)]$, prove $L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$ and identify the roles of the two terms.

*What is being asked.* This is an ELBO with the offset $u$ in the bin as the latent variable: $P_\theta(x)$ is an integral over $u$, which is rewritten as an expectation under $q_\phi$ and bounded by Jensen.

**Notation hint.** Variational dequantization: introduce a density $q_\phi(u\mid x)$ supported on the unit cube $[0,1)^D$. Importance-sampling identity: $P_\theta(x)=\mathbb{E}_{q_\phi(u\mid x)}[p_\theta(x+u)/q_\phi(u\mid x)]$. Jensen then yields the dequantization ELBO $\log P_\theta(x)\ge L_{DQ}(\theta,\phi;x)=\mathbb{E}_{q_\phi(u\mid x)}[\log p_\theta(x+u)-\log q_\phi(u\mid x)]$.

*Watch the notation.* $u$ lives in $[0,1)^D$, not in $\mathbb{R}^D$. The expectation is over $q_\phi(u\mid x)$, not over a uniform unless you choose uniform. $L_{DQ}$ lower-bounds $\log P_\theta(x)$, the discrete log-likelihood — the training objective for discrete data. Do not drop the $-\log q_\phi$ term; that is the entropy of the dequantizer.

**In words.** In words: the bin integral $\int_{[0,1)^D}p_\theta(x+u)\,du$ is itself an intractable expectation. Treat the offset $u$ like a VAE latent: pick a variational density $q(u\mid x)$ on the cube, rewrite the integral as an importance-weighted expectation, and apply Jensen. Maximizing $L_{DQ}$ pushes $p_\theta$ to put mass inside the right bins while letting $q$ learn where inside each bin the mass should sit.

**Warm-up.** For $D=1$ and uniform $q=1$ on $[0,1)$: $H(q)=0$ and $L_{DQ}=\int_0^1\log p_\theta(x+u)\,du$. If $p_\theta(x+u)=2u$ on the bin, then $P_\theta(x)=1$, $\log P_\theta(x)=0$, and $L_{DQ}=\int_0^1\log(2u)\,du=\log 2-1=-0.3069<0$.

**Derivation.**

1. **Importance-sampling identity.** Since $q_\phi(u\mid x)>0$ for a.e. $u\in[0,1)^D$, multiplying and dividing by $q_\phi$ changes the integrand only on a null set: $$P_\theta(x)=\int_{[0,1)^D}p_\theta(x+u)\,du=\int_{[0,1)^D}q_\phi(u\mid x)\,\frac{p_\theta(x+u)}{q_\phi(u\mid x)}\,du=\mathbb{E}_{q_\phi(u\mid x)}\Bigl[\frac{p_\theta(x+u)}{q_\phi(u\mid x)}\Bigr].$$

   *This is the importance-sampling form: an unbiased estimator of $P_\theta(x)$ is the average of the weights $p_\theta(x+u)/q_\phi(u\mid x)$ for $u\sim q_\phi$.*

2. **Jensen.** $\log$ is concave, so $\log\mathbb{E}[W]\ge\mathbb{E}[\log W]$ for the positive weight $W=p_\theta(x+u)/q_\phi(u\mid x)$: $$\log P_\theta(x)\ge\mathbb{E}_{q_\phi(u\mid x)}\Bigl[\log\frac{p_\theta(x+u)}{q_\phi(u\mid x)}\Bigr]=L_{DQ}(\theta,\phi;x).$$

   *Same step as 1.1.*

3. **Entropy form.** Split the logarithm and use linearity: $L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]-\mathbb{E}_{q_\phi}[\log q_\phi(u\mid x)]=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$.

   *Both expectations are finite by assumption.*

4. **Roles of the two terms.** The likelihood term $\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]$ trains the flow to put density on the dequantized points $x+u$, and pulls $q_\phi$ toward regions of the bin where $p_\theta$ is large. The entropy term rewards spreading $q_\phi$ over the bin; it is $\le 0$ for any density on a set of volume $1$ (because $-H(q)=\mathrm{KL}(q\,\|\,\mathrm{Unif})\ge 0$), with maximum $0$ at the uniform distribution, and it keeps $q_\phi$ from collapsing to a point, where $H\to-\infty$.

   *The balance of the two terms is optimal exactly at the normalized density of 4.4.*

**Corner case.** If $q_\phi$ vanished on part of the bin with positive volume where $p_\theta>0$, Step 1 would only give $\mathbb{E}_{q_\phi}[W]=\int_{\{q_\phi>0\}}p_\theta(x+u)\,du\le P_\theta(x)$; the bound still holds but can never be tight.

**Putting it together.** $P_\theta(x)=\mathbb{E}_{q_\phi}[p_\theta(x+u)/q_\phi(u\mid x)]$, so by Jensen $\log P_\theta(x)\ge L_{DQ}=\mathbb{E}_{q_\phi}[\log p_\theta(x+u)]+H(q_\phi(\cdot\mid x))$: a likelihood term on dequantized points plus an entropy term that keeps $q_\phi$ spread over the bin.

### 4.4 Uniform and flow dequantization

**Question.** With $r_\theta(u\mid x)=p_\theta(x+u)/P_\theta(x)$ on $[0,1)^D$ ($P_\theta(x)>0$), prove $\log P_\theta(x)-L_{DQ}=\mathrm{KL}(q_\phi(u\mid x)\,\|\,r_\theta(u\mid x))$ and find the $q_\phi$ that makes the bound tight. For uniform $q_U$, show $L_U(\theta;x)=\int_{[0,1)^D}\log p_\theta(x+u)\,du$ and prove the bound is tight iff $p_\theta(x+u)$ is constant a.e. in the bin. For a flow $u=g_\phi(\epsilon;x)$, $\epsilon\sim p_0$, with $g_\phi(\cdot;x):\mathbb{R}^D\to(0,1)^D$ a diffeomorphism, show $L_{DQ}=\mathbb{E}_{\epsilon\sim p_0}\bigl[\log p_\theta(x+g_\phi(\epsilon;x))+\log|\det J_{g_\phi}(\epsilon;x)|-\log p_0(\epsilon)\bigr]$ and explain why a learned flow can give a tighter bound than uniform dequantization.

*What is being asked.* $r_\theta$ is the exact posterior of the offset $u$ given $x$, so the gap is the usual KL to the posterior (as in 1.1). Uniform dequantization is the special case $q=1$, and a flow-based $q$ is handled by the change of variables of 3.1 followed by the law of the unconscious statistician.

**Notation hint.** True posterior of the offset: $r_\theta(u\mid x)=p_\theta(x+u)/P_\theta(x)$ on $[0,1)^D$ (assuming $P_\theta(x)>0$). Gap identity: $\log P_\theta(x)-L_{DQ}=\mathrm{KL}(q_\phi(u\mid x)\|r_\theta(u\mid x))$. Uniform dequantization is $q(u\mid x)=\mathbf{1}_{[0,1)^D}(u)$, which is optimal iff $r_\theta$ is uniform on the cube. Flow dequantization lets $q_\phi$ be a flexible conditional flow on the cube so it can match non-uniform $r_\theta$.

*Watch the notation.* $r_\theta$ depends on $\theta$ — it is not a fixed target independent of the model. Uniform dequantization is free but can leave a large KL gap when $p_\theta$ is highly nonuniform inside bins. Equality $L_{DQ}=\log P_\theta$ holds iff $q=r_\theta$, same as any ELBO. The indicator $\mathbf{1}_{[0,1)^D}$ is a density equal to 1 on the cube (volume 1), not a Dirac.

**In words.** In words: the missing piece between the discrete log-likelihood and $L_{DQ}$ is exactly how wrong your dequantizer is relative to the true distribution of offsets inside the bin. If the model density is flat on each bin, uniform noise is perfect. If the model piles up near bin edges, you need a learned $q_\phi$ (Flow++ style) to close the gap.

**Picture / real-world.** Uniform dequantization is like saying ``I have no idea where inside the pixel bin the continuous value sits, so sprinkle noise evenly.'' Flow dequantization is like learning a preferred landing zone inside each bin — useful when neighboring discrete levels have very different continuous densities.

**Warm-up.** Continue the example of 4.3: $p_\theta(x+u)=2u$ on $[0,1)$, so $P_\theta(x)=1$ and $r_\theta(u)=2u$. Then $\mathrm{KL}(q_U\,\|\,r_\theta)=\int_0^1\log\frac{1}{2u}\,du=1-\log 2=0.3069$, which matches the gap $0-(\log 2-1)$ found in 4.3. The choice $q=r_\theta$ closes the gap.

**Derivation.**

1. **The exact gap.** $r_\theta$ is a probability density on the bin: $r_\theta\ge 0$ and $\int r_\theta=P_\theta(x)/P_\theta(x)=1$ by 4.2. From $p_\theta(x+u)=P_\theta(x)\,r_\theta(u\mid x)$, $$L_{DQ}=\mathbb{E}_{q_\phi}\Bigl[\log\frac{P_\theta(x)\,r_\theta(u\mid x)}{q_\phi(u\mid x)}\Bigr]=\log P_\theta(x)-\mathrm{KL}(q_\phi(u\mid x)\,\|\,r_\theta(u\mid x)).$$ So $\log P_\theta(x)-L_{DQ}=\mathrm{KL}(q_\phi\,\|\,r_\theta)\ge 0$, and by the equality case of Gibbs (1.1) the bound is tight if and only if $q_\phi(u\mid x)=r_\theta(u\mid x)=p_\theta(x+u)/P_\theta(x)$ for a.e. $u$ in the bin.

   *$r_\theta$ is the conditional density of the offset $y-x$ given $\lfloor y\rfloor=x$.*

2. **Uniform dequantization.** For $q_U=1$ on $[0,1)^D$, $\log q_U=0$ on the bin, so $H(q_U)=0$ and $$L_U(\theta;x)=\int_{[0,1)^D}1\cdot\log p_\theta(x+u)\,du=\int_{[0,1)^D}\log p_\theta(x+u)\,du.$$ By Step 1 the bound is tight if and only if $r_\theta(u\mid x)=1$ a.e., i.e. $p_\theta(x+u)=P_\theta(x)$ for a.e. $u\in[0,1)^D$. Conversely, if $p_\theta(x+u)=c$ a.e. in the bin, then $P_\theta(x)=c$ and $r_\theta=1=q_U$ a.e. So uniform dequantization is tight if and only if $p_\theta(x+\cdot)$ is constant a.e. on the bin.

   *Equivalently by strict Jensen (1.2): $\int\log p_\theta\le\log\int p_\theta$ with equality iff $p_\theta$ is a.e. constant on the bin.*

3. **Flow-based dequantization.** For fixed $x$, $u=g_\phi(\epsilon;x)$ with $\epsilon\sim p_0$ has density on $(0,1)^D$, by the change of variables of 3.1, $$q_\phi(u\mid x)=p_0(\epsilon)\,\bigl|\det J_{g_\phi}(\epsilon;x)\bigr|^{-1},\qquad\epsilon=g_\phi^{-1}(u;x).$$ By the law of the unconscious statistician, $\mathbb{E}_{q_\phi}[h(u)]=\mathbb{E}_{p_0}[h(g_\phi(\epsilon;x))]$. Applying this to $h(u)=\log p_\theta(x+u)-\log q_\phi(u\mid x)$: $$L_{DQ}=\mathbb{E}_{\epsilon\sim p_0}\Bigl[\log p_\theta\bigl(x+g_\phi(\epsilon;x)\bigr)+\log\bigl|\det J_{g_\phi}(\epsilon;x)\bigr|-\log p_0(\epsilon)\Bigr].$$ Every term is computable from a sample $\epsilon$, and the expression is differentiable in $\phi$ (reparameterization, as in 1.4).

   *The handout writes $\log\det J$; the absolute value is needed in general and can be dropped when the flow is orientation preserving.*

4. **Why a learned flow can be tighter.** By Step 1, the gap is $\mathrm{KL}(q_\phi\,\|\,r_\theta)$, and uniform dequantization pays $\mathrm{KL}(q_U\,\|\,r_\theta)$, which is strictly positive whenever $p_\theta$ is not a.e. constant on the bin (Step 2). A flow family can represent non-uniform densities on the bin and is trained to minimize exactly this KL, since maximizing $L_{DQ}$ over $\phi$ for fixed $\theta$ is the same as minimizing $\mathrm{KL}(q_\phi\,\|\,r_\theta)$. If the family contains the uniform distribution, for example $g(\epsilon)=\Phi(\epsilon)$ coordinatewise with $p_0=\mathcal{N}(0,I)$, where $\Phi$ is the standard normal CDF, then its optimum satisfies $\max_\phi L_{DQ}\ge L_U$, with strict inequality whenever some member is closer to $r_\theta$ in KL than $q_U$. A tighter bound also gives a better training signal for $\theta$: the flow is no longer forced to make $p_\theta$ flat inside every bin.

   *Uniform dequantization makes the model spend capacity on being constant inside bins; learned dequantization lets the bound adapt to the model instead.*

**Corner case.** If $p_\theta(x+\cdot)$ is already constant on the bin, then $r_\theta=q_U$, uniform dequantization is exact, and a learned flow cannot improve the bound.

**Putting it together.** $\log P_\theta(x)-L_{DQ}=\mathrm{KL}(q_\phi\,\|\,r_\theta)$, tight iff $q_\phi=r_\theta=p_\theta(x+u)/P_\theta(x)$ a.e. Uniform: $L_U=\int_{[0,1)^D}\log p_\theta(x+u)\,du$, tight iff $p_\theta(x+\cdot)$ is a.e. constant on the bin. Flow: $L_{DQ}=\mathbb{E}_{p_0}[\log p_\theta(x+g_\phi(\epsilon;x))+\log|\det J_{g_\phi}(\epsilon;x)|-\log p_0(\epsilon)]$, which can approach $r_\theta$ and so close more of the gap.

## Problem 5. Invertible $1\times 1$ convolutions in Glow

For $X\in\mathbb{R}^{C\times H\times W}$, the map is $Y_{:,i,j}=W X_{:,i,j}$ with the same $W\in\mathbb{R}^{C\times C}$ at every spatial location $(i,j)$.

### 5.1 Invertibility and Jacobian determinant

**Question.** (a) Prove that the transformation is invertible if and only if $\det W\neq 0$, with inverse $X_{:,i,j}=W^{-1}Y_{:,i,j}$. (b) Derive the Jacobian $J$ of the full transformation and prove $\log|\det J|=HW\log|\det W|$.

*What is being asked.* The map acts independently on the $HW$ channel vectors with the same matrix. Invertibility is therefore a property of $W$, and the full Jacobian is block diagonal with $HW$ copies of $W$ once the coordinates are ordered pixel by pixel. Any other ordering is a permutation of coordinates, which does not change $|\det J|$.

**Notation hint.** Activation tensor $X\in\mathbb{R}^{C\times H\times W}$ with $C$ channels and spatial size $H\times W$. At every spatial site $(i,j)$, the channel vector $X_{:,i,j}\in\mathbb{R}^C$ is multiplied by the same matrix $W\in\mathbb{R}^{C\times C}$: $Y_{:,i,j}=W X_{:,i,j}$. The full map $\mathbb{R}^{C\cdot H\cdot W}\to\mathbb{R}^{C\cdot H\cdot W}$ has Jacobian $J$. Because the sites do not mix, $J$ is block-diagonal with $HW$ copies of $W$, so $\det J=(\det W)^{HW}$ and $\log|\det J|=HW\log|\det W|$. Invertibility of the map $\Leftrightarrow\det W\neq 0$, with inverse $X_{:,i,j}=W^{-1}Y_{:,i,j}$.

*Watch the notation.* This is a $1\times 1$ convolution: no spatial neighborhood, only channel mixing. $W$ is shared across all spatial locations — one matrix, not a different $W_{i,j}$ per pixel. The exponent on $\det W$ is $HW$, not $C$. $\log|\det J|$ needs the absolute value. Invertibility fails exactly when $W$ is singular, even if $W$ is nonzero.

**In words.** In words: Glow mixes channels at each pixel with a learned invertible linear map, the same map everywhere. Because pixels do not talk to each other in this layer, the big Jacobian determinant factors into one tiny $\det W$ repeated once per pixel. That makes the flow volume term $HW\log|\det W|$ — cheap once you can compute $\det W$.

**Picture / real-world.** See the Glow figure: every spatial site sends its $C$-vector through the same mixer $W$. Picture a stack of $C$ feature maps; the $1\times 1$ conv recolors the stack by a linear remix, identically at every $(i,j)$. Spatial structure is untouched; only the channel basis rotates/scales.

**Warm-up.** $C=1$: $W=(w)$ is a scalar, $Y=wX$ elementwise on $HW$ entries, $J=wI_{HW}$, and $\det J=w^{HW}$, so $\log|\det J|=HW\log|w|$.

**Derivation.**

1. **(a) If $\det W\neq 0$, the map is invertible.** Define $G(Y)_{:,i,j}=W^{-1}Y_{:,i,j}$. Then $G(F(X))_{:,i,j}=W^{-1}WX_{:,i,j}=X_{:,i,j}$ and $F(G(Y))_{:,i,j}=WW^{-1}Y_{:,i,j}=Y_{:,i,j}$ for every $(i,j)$, so $F$ is a bijection with inverse $X_{:,i,j}=W^{-1}Y_{:,i,j}$.

   *Both compositions must be checked to conclude that $G$ is a two-sided inverse.*

2. **(a) If $\det W=0$, the map is not invertible.** Then $W$ has a nonzero null vector $v$ with $Wv=0$. Let $X^\star$ have $X^\star_{:,1,1}=v$ and all other entries $0$. Then $F(X^\star)=0=F(0)$ with $X^\star\neq 0$, so $F$ is not injective and has no inverse. Together with Step 1: $F$ is invertible if and only if $\det W\neq 0$.

   *A singular $W$ collapses one channel direction at every pixel.*

3. **(b) Jacobian in index form.** $F$ is linear, so its Jacobian is constant and given by $$\frac{\partial Y_{c,i,j}}{\partial X_{c',i',j'}}=W_{cc'}\,\delta_{ii'}\,\delta_{jj'},$$ because $Y_{c,i,j}=\sum_{c'}W_{cc'}X_{c',i,j}$ depends only on the channels at the same pixel.

   *The Kronecker deltas say that different pixels do not interact.*

4. **(b) Pixel-major ordering: block diagonal.** Order the coordinates pixel by pixel, $\mathrm{vec}(X)=(X_{:,1,1};X_{:,1,2};\dots;X_{:,H,W})\in\mathbb{R}^{CHW}$. By Step 3, $$J=\mathrm{blockdiag}(W,\dots,W)=I_{HW}\otimes W\quad(HW\text{ blocks}).$$ For block-diagonal matrices $\det\mathrm{blockdiag}(A,B)=\det A\det B$: write $\mathrm{blockdiag}(A,B)=\mathrm{blockdiag}(A,I)\,\mathrm{blockdiag}(I,B)$ and expand each factor along the identity rows (Laplace expansion), which gives $\det A$ and $\det B$. By induction, $\det J=(\det W)^{HW}$ and $$\log|\det J|=HW\log|\det W|.$$

   *Each pixel contributes one factor $\det W$, and there are $HW$ pixels.*

5. **(b) Channel-major ordering gives the same result.** If the coordinates are ordered channel by channel, $\mathrm{vec}'(X)=(X_{1,:,:};\dots;X_{C,:,:})$, the Jacobian is $J'=W\otimes I_{HW}$, the matrix with blocks $W_{cc'}I_{HW}$. The two orderings differ by a permutation matrix $\Pi$ (the commutation matrix), $\mathrm{vec}'=\Pi\,\mathrm{vec}$, so $J'=\Pi J\Pi^\top$. Since $\Pi$ is orthogonal, $\det\Pi=\pm 1$ and $\det J'=\det\Pi\,\det J\,\det\Pi^\top=(\det\Pi)^2\det J=\det J$.

   *The value of $\log|\det J|$ does not depend on how the tensor is flattened.*

**Corner case.** Even a nearly singular $W$ gives a valid flow, but $\log|\det W|\to-\infty$ makes the density blow up; this is one reason Glow parameterizes $W$ so that $\log|\det W|$ is computed stably (5.2).

**Putting it together.** (a) Invertible iff $\det W\neq 0$, with $X_{:,i,j}=W^{-1}Y_{:,i,j}$. (b) $\partial Y_{c,i,j}/\partial X_{c',i',j'}=W_{cc'}\delta_{ii'}\delta_{jj'}$, so $J=I_{HW}\otimes W$ (pixel-major), $\det J=(\det W)^{HW}$, and $\log|\det J|=HW\log|\det W|$ for any ordering of the coordinates.

### 5.2 LU parameterization

**Question.** With $W=PL(U+\mathrm{diag}(s))$, $P$ a fixed permutation, $L$ unit lower triangular, $U$ strictly upper triangular and $s\in\mathbb{R}^C$ with nonzero entries, prove $\log|\det W|=\sum_{i=1}^C\log|s_i|$, and hence $\log|\det J|=HW\sum_{i=1}^C\log|s_i|$.

*What is being asked.* The determinant is multiplicative, so $\det W$ is the product of three determinants. A permutation matrix has determinant $\pm 1$, and a triangular matrix has determinant equal to the product of its diagonal entries.

**Notation hint.** LU parameterization: $W=PL(U+\mathrm{diag}(s))$ with fixed permutation $P$, unit lower-triangular $L$ (ones on the diagonal, free entries below), strictly upper-triangular $U$ (zeros on and below the diagonal), and free diagonal $s\in\mathbb{R}^C$ with nonzero entries. Then $\det W=\det(P)\,\det(L)\,\det(U+\mathrm{diag}(s))$. One has $\det(P)=\pm 1$, $\det(L)=1$, and $\det(U+\mathrm{diag}(s))=\prod_{c=1}^C s_c$, hence $\log|\det W|=\sum_{c=1}^C\log|s_c|$.

*Watch the notation.* $U$ is strictly upper triangular — its diagonal is zero; the diagonal lives entirely in $s$. $L$ is unit lower triangular — its diagonal is fixed to 1 and is not learned. $P$ is fixed (not optimized) so that $\mathrm{sign}(\det P)$ is a constant. You must keep every $s_c\neq 0$ for invertibility; in practice people optimize $\log|s_c|$ directly. Do not write $\log|\det W|=\log|\prod s_c|$ and then drop the absolute values on individual $s_c$ when some are negative.

**In words.** In words: computing $\det W$ for a dense $C\times C$ matrix every training step is annoying, and naively parameterizing $W$ can wander into singular matrices. Factor $W$ into permutation $\times$ unit-lower $\times$ (upper + explicit diagonal). The determinant collapses to the product of the explicit diagonal entries $s_c$, so the flow's $\log|\det|$ term is just $\sum\log|s_c|$ — and keeping $s_c\neq 0$ keeps $W$ invertible by construction.

**Warm-up.** $C=2$, $P=\begin{pmatrix}0&1\\1&0\end{pmatrix}$, $L=\begin{pmatrix}1&0\\0.5&1\end{pmatrix}$, $U=\begin{pmatrix}0&2\\0&0\end{pmatrix}$, $s=(1.2,-1)$. Then $U+\mathrm{diag}(s)=\begin{pmatrix}1.2&2\\0&-1\end{pmatrix}$ and $W=\begin{pmatrix}0.6&0\\1.2&2\end{pmatrix}$, so $\det W=1.2$. The formula gives $\log|1.2|+\log|-1|=0.182322=\log 1.2$. For $H\times W=4\times 5$, $\log|\det J|=20\times 0.182322=3.6464$.

**Derivation.**

1. **Triangular determinants.** For an upper or lower triangular matrix $T$, $\det T=\prod_iT_{ii}$. Proof by induction on the size: for lower triangular $T$, expanding along the first row leaves only the entry $T_{11}$ times the determinant of the lower-right block, which is again lower triangular; upper triangular matrices follow by transposition since $\det T^\top=\det T$. Hence $\det L=1$ (unit diagonal) and $\det(U+\mathrm{diag}(s))=\prod_is_i$, because $U$ is strictly upper triangular and adds nothing to the diagonal.

   *Only the diagonal matters for a triangular matrix.*

2. **Permutation determinant.** $P$ is the identity matrix with its rows permuted by some permutation $\pi$; swapping two rows changes the sign of the determinant, so $\det P=\mathrm{sgn}(\pi)\in\{-1,+1\}$ and $|\det P|=1$.

   *Equivalently, $P^\top P=I$ gives $(\det P)^2=1$.*

3. **Multiply.** By multiplicativity of the determinant, $\det W=\det P\cdot\det L\cdot\det(U+\mathrm{diag}(s))=\pm\prod_{i=1}^Cs_i$. All $s_i\neq 0$, so $W$ is invertible and $$\log|\det W|=\sum_{i=1}^C\log|s_i|.$$

   *The sign of $\det P$ disappears in the absolute value.*

4. **Full Jacobian.** Insert into 5.1(b): $$\log|\det J|=HW\log|\det W|=HW\sum_{i=1}^C\log|s_i|.$$

   *The cost drops from $O(C^3)$ for a general determinant to $O(C)$ per layer.*

**Corner case.** The parameterization keeps $W$ invertible during training as long as no $s_i$ reaches $0$; in practice $s_i=\mathrm{sign}_i\cdot e^{\log|s_i|}$ is stored with a fixed sign and a free $\log|s_i|$, so invertibility is automatic.

**Putting it together.** $\det P=\pm1$, $\det L=1$, $\det(U+\mathrm{diag}(s))=\prod_is_i$, hence $\log|\det W|=\sum_{i=1}^C\log|s_i|$ and $\log|\det J|=HW\sum_{i=1}^C\log|s_i|$.

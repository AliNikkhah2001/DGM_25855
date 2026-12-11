# -*- coding: utf-8 -*-
"""Notation / watch / in_words / visual hints for DGM HW3."""

HINTS = {
    "1.1": {
        "notation": "$p_{\\mathrm{data}}$ is the real data density, $p_\\theta$ the generator density, $D_\\phi(x)\\in(0,1)$ the discriminator probability that $x$ is real. The optimum is denoted $D^*$.",
        "watch": "Optimize pointwise in the scalar $d=D(x)$; do not treat this as a constrained variational problem over networks until after the calculus step.",
        "in_words": "At each location $x$, balance how much density comes from data vs the generator. The best coin-flip probability that ``this point is real'' is the data share of the total density.",
        "visual": "Picture two overlapping histograms. Where data is taller, $D^*$ is near 1; where they match, $D^*=1/2$.",
    },
    "1.2": {
        "notation": "$\\sigma(h)=1/(1+e^{-h})$ maps logits $h\\in\\mathbb{R}$ to probabilities. The logit of $D^*$ is the log density ratio.",
        "watch": "Ratio is $p_{\\mathrm{data}}/p_\\theta$, not the reverse. Sigmoid inverse is $\\mathrm{logit}(D)=\\log(D/(1-D))$.",
        "in_words": "Once you know the optimal probability, undo the sigmoid to read the log-odds; those log-odds equal how many times more likely the data density is than the generator density.",
    },
    "1.3": {
        "notation": "$L_{\\mathrm{MM}}$ is minimax / saturating; $L_{\\mathrm{NS}}$ is non-saturating. $h$ is the discriminator logit on a fake sample.",
        "watch": "Derivatives are w.r.t.\\ $h$, not yet $\\theta$. Saturation means MM gradient $\\approx 0$ when $D\\approx 0$ on fakes.",
        "in_words": "When the discriminator is sure a fake is fake, telling the generator ``minimize $\\log(1-D)$'' (the minimax loss) gives almost no nudge. Telling it ``minimize $-\\log D$'' (i.e.\\ maximize $\\log D$) still pulls hard toward looking real.",
        "visual": "Think of a teacher who already gave a 0/100: the saturating loss shrugs; the non-saturating loss still says ``move toward looking like an A.''",
    },
    "1.4": {
        "notation": "$L_G$ here combines both $\\log(1-D)$ and $-\\log D$ under $p_\\theta$. Reverse KL is $\\mathrm{KL}(p_\\theta\\|p_{\\mathrm{data}})$.",
        "watch": "Argument order in KL matters: this is generator-on-the-left (mode-seeking) KL, not data-on-the-left.",
        "in_words": "Plug the optimal discriminator into that combined generator loss and the integrand becomes exactly the reverse-KL integrand.",
    },
    "1.5": {
        "notation": "Forward KL $\\mathrm{KL}(p_{\\mathrm{data}}\\|p_\\theta)$ appears in MLE. $H(p_{\\mathrm{data}})$ is data entropy, constant in $\\theta$.",
        "watch": "VAE optimizes an ELBO upper bound on NLL, not the reverse KL from 1.4. Forward $\\neq$ reverse.",
        "in_words": "Maximum likelihood cares about putting mass everywhere the data lives (forward KL). The GAN objective in 1.4 cares about not putting generator mass where data is thin (reverse KL). VAEs chase the likelihood side, and only through a bound.",
    },
    "2.1": {
        "notation": "$f$-divergence generator $f$ must be convex with $f(1)=0$. Pearson $\\chi^2$ is $\\int(p-q)^2/q$.",
        "watch": "Expectation is under $Q_\\theta$, not $P$. Expanding $(p/q-1)^2$ brings a $q$ in the denominator after multiplying by $q$.",
        "in_words": "This particular $f$ turns the abstract $f$-divergence into a weighted squared density gap \u2014 the Pearson chi-squared.",
    },
    "2.2": {
        "notation": "Fenchel conjugate $f^*(t)=\\sup_{u>0}(ut-f(u))$. Domain constraint $u>0$ changes the answer for very negative $t$.",
        "watch": "Do not drop $u>0$. For $t<-2$ the unconstrained maximizer is illegal; the sup is at the boundary $u\\to 0^+$.",
        "in_words": "Complete the square / take a derivative in $u$, then check whether that best $u$ is positive. If not, slide to the edge of the allowed set.",
    },
    "2.3": {
        "notation": "Variational $T(x)$ is the critic network for $f$-GAN. Restriction $T\\ge -2$ matches the conjugate domain piece.",
        "watch": "Signs: the objective has $-\\mathbb{E}_Q[T]-\\frac14\\mathbb{E}_Q[T^2]$ plus $\\mathbb{E}_P[T]$.",
        "in_words": "Replace $f^*$ by $T+T^2/4$, rearrange, and you get a saddle problem: $T$ climbs, $\\theta$ descends.",
    },
    "2.4": {
        "notation": "$T^*$ is the pointwise optimal critic. Tightness means the variational lower bound equals true $D_f$.",
        "watch": "$T^*=2(p/q-1)$, not $p/q-1$. Verify $T^*>-2$ under positive densities.",
        "in_words": "At each $x$, maximize a quadratic in the scalar $T(x)$. Plug the winner back in and the Pearson integrand reappears \u2014 so the bound is sharp.",
        "visual": "Like 1.1: best critic closed form turns the game back into an explicit divergence.",
    },
    "3.1": {
        "notation": "$p_G(x\\mid c)$ is class-conditional image law; $p_G(x,c)=p(c)p_G(x\\mid c)$ uses the label prior you sample.",
        "watch": "Matching every conditional is not enough if $p(c)$ mismatches $p_{\\mathrm{data}}(c)$.",
        "in_words": "Conditionals describe each class's images; the joint also cares how often you ask for each class.",
    },
    "3.2a": {
        "notation": "$D_{\\mathrm{adv}}$ real/fake head; $D_{\\mathrm{class}}$ softmax over labels. $L_{\\mathrm{adv}}(G)$ is non-saturating.",
        "watch": "Generator uses $-\\log D_{\\mathrm{adv}}(G)$, not the minimax term $\\log(1-D_{\\mathrm{adv}}(G))$ \u2014 same saturation story as 1.3. Mind the sign: $G$ *minimizes* $\\log(1-D)$ in minimax; literally minimizing $-\\log(1-D)$ would help the discriminator.",
        "in_words": "Discriminator learns ``real vs fake'' and ``which class.'' Generator tries to look real and to match the requested class, with the non-saturating real/fake term so gradients do not die early.",
    },
    "3.2b": {
        "notation": "$\\lambda>0$ weights auxiliary classification vs adversarial terms for both $D$ and $G$.",
        "watch": "Very large $\\lambda$ can make class accuracy win while image quality collapses; very small $\\lambda$ ignores labels.",
        "in_words": "$\\lambda$ is the knob between ``fool the real/fake head'' and ``satisfy the class head.''",
    },
    "3.3a": {
        "notation": "Class coverage means every label $c$ that we sample still appears as recognizable outputs.",
        "watch": "Conditioning alone does not force coverage without a loss that checks the label.",
        "in_words": "Asking for class $c$ and punishing wrong class predictions stops the generator from quietly deleting that class.",
    },
    "3.3b": {
        "notation": "Within-class diversity means many different images for one fixed $c$ as $z$ varies.",
        "watch": "Small $L_{\\mathrm{class}}$ does not imply entropy over $z$. One prototype per class can look ``perfectly classified.''",
        "in_words": "The class loss only checks the label, not whether $z$ still changes the picture.",
        "visual": "A folder of 10,000 identical photos of the same dog is still labeled ``dog'' with zero classification loss.",
    },
    "4.1": {
        "notation": "Equal-variance 1-D Gaussians; KL reduces to squared mean gap over $2\\varepsilon^2$.",
        "watch": "Use $\\mathbb{E}_{p_\\theta}[X]=\\theta$, not $\\theta_0$.",
        "in_words": "Same width bells; only the centers differ. KL becomes a simple function of how far apart those centers are, scaled by $1/\\varepsilon^2$.",
    },
    "4.2": {
        "notation": "$\\partial_\\theta\\mathrm{KL}=(\\theta-\\theta_0)/\\varepsilon^2$.",
        "watch": "Fix $\\theta\\neq\\theta_0$ while $\\varepsilon\\to 0^+$ \u2014 both value and gradient explode.",
        "in_words": "As the bells become spikes sitting apart, KL screams to infinity and its slope becomes insanely steep \u2014 nasty for step-size tuning.",
    },
    "4.3": {
        "notation": "Critic $D_\\phi:\\mathbb{R}\\to\\mathbb{R}$ (not a probability). $L_D=\\mathbb{E}_{p_\\theta}D-\\mathbb{E}_{p_{\\mathrm{data}}}D$.",
        "watch": "Without Lipschitz (or similar) constraints, linear critics send $L_D\\to-\\infty$.",
        "in_words": "If the critic can be arbitrarily steep, it can always invent a larger gap between two distinct points \u2014 the game has no finite optimum.",
    },
    "4.4a": {
        "notation": "1-Lipschitz: $|D(x)-D(y)|\\le|x-y|$. $W_1$ is the KR dual $\\sup_{\\mathrm{Lip}\\le 1}(\\mathbb{E}_{p_{\\mathrm{data}}}D-\\mathbb{E}_{p_\\theta}D)$.",
        "watch": "For Diracs, $W_1$ is literally the distance between atoms.",
        "in_words": "Lipschitz caps how fast $D$ can grow, so the best gap between two points is exactly their distance.",
        "visual": "Earth mover: pile of dirt at $\\theta$ must be moved to $\\theta_0$; cost is $|\\theta-\\theta_0|$ per unit mass.",
    },
    "4.4b": {
        "notation": "Frozen optimal critic at current $\\bar\\theta$; $L_G=-\\mathbb{E}_{p_\\theta}D$. Handout claims $\\partial L_G/\\partial\\theta|_{\\bar\\theta}=\\mathrm{sign}(\\bar\\theta-\\theta_0)$.",
        "watch": "Critic fixed during the generator step. Compare finite $W_1$ gradient with exploding KL gradient.",
        "in_words": "With a good Lipschitz critic, the generator always sees a unit push toward the data location \u2014 even when the distributions are tiny spikes far apart \u2014 unlike KL which blows up.",
    },
}

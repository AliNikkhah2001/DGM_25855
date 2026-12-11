# -*- coding: utf-8 -*-
"""Condensed handwriting overrides for DGM HW3 (keyed by part n)."""

OVERRIDES = {
    '1.1': {
        'steps': ['Write expectations as integrals. The integrand depending on the value $d=D_\\phi(x)\\in(0,1)$ is $$J(d)=-p_{\\mathrm{data}}(x)\\log d-p_\\theta(x)\\log(1-d)$$ (up to the measure $dx$). Minimizing $L_D$ is equivalent to minimizing $J(d)$ separately at each $x$.', "Differentiate: $J'(d)=-p_{\\mathrm{data}}(x)/d+p_\\theta(x)/(1-d)$. Set $J'(d)=0$: $$p_{\\mathrm{data}}(x)(1-d)=p_\\theta(x)\\,d\\implies d=\\frac{p_{\\mathrm{data}}(x)}{p_{\\mathrm{data}}(x)+p_\\theta(x)}.$$", "$J''(d)=p_{\\mathrm{data}}(x)/d^2+p_\\theta(x)/(1-d)^2>0$ whenever at least one density is positive, so the critical point is a minimum. At the boundary $d\\to 0^+$ or $1^-$, $J\\to+\\infty$ if the corresponding density is positive, so the interior critical point is the global minimizer."],
        'final': '$D^*(x)=\\dfrac{p_{\\mathrm{data}}(x)}{p_{\\mathrm{data}}(x)+p_\\theta(x)}$ pointwise minimizes $L_D$ for fixed $\\theta$.',
    },
    '1.2': {
        'steps': ['Let $D=\\sigma(h)=1/(1+e^{-h})$. Then $D(1+e^{-h})=1\\implies e^{-h}=(1-D)/D\\implies h=\\log\\dfrac{D}{1-D}$.', 'With $D^*=p_{\\mathrm{data}}/(p_{\\mathrm{data}}+p_\\theta)$, $$1-D^*=\\frac{p_\\theta}{p_{\\mathrm{data}}+p_\\theta},\\qquad \\frac{D^*}{1-D^*}=\\frac{p_{\\mathrm{data}}}{p_\\theta}.$$ Hence $h^*=\\log(p_{\\mathrm{data}}/p_\\theta)$ wherever both densities are positive.'],
        'final': 'At optimum, $h_\\phi(x)=\\log(p_{\\mathrm{data}}(x)/p_\\theta(x))$ (density-ratio logit).',
    },
    '1.3': {
        'steps': ["Per-sample MM: $\\ell_{\\mathrm{MM}}(h)=\\log(1-\\sigma(h))$. Per-sample NS: $\\ell_{\\mathrm{NS}}(h)=-\\log\\sigma(h)$. Use $\\sigma'(h)=\\sigma(h)(1-\\sigma(h))$.", "$$\\frac{d\\ell_{\\mathrm{MM}}}{dh}=\\frac{-\\sigma'(h)}{1-\\sigma(h)}=-\\sigma(h),\\qquad \\frac{d\\ell_{\\mathrm{NS}}}{dh}=-\\frac{\\sigma'(h)}{\\sigma(h)}=-(1-\\sigma(h)).$$", "If $D=\\sigma(h)\\approx 0$, then $d\\ell_{\\mathrm{MM}}/dh\\approx 0$ while $d\\ell_{\\mathrm{NS}}/dh\\approx -1$. Minimizing NS still pushes $h$ up (generator tries to look real). Minimizing MM gives almost no signal: the discriminator already ``won,'' so the generator gradient saturates."],
        'final': '$\\partial\\ell_{\\mathrm{MM}}/\\partial h=-\\sigma(h)$, $\\partial\\ell_{\\mathrm{NS}}/\\partial h=-(1-\\sigma(h))$. When $D\\approx 0$, MM saturates and NS stays $O(1)$, so NS is preferred.',
    },
    '1.4': {
        'steps': ['With $D^*=p_{\\mathrm{data}}/(p_{\\mathrm{data}}+p_\\theta)$, $$1-D^*=\\frac{p_\\theta}{p_{\\mathrm{data}}+p_\\theta},\\qquad \\frac{1-D^*}{D^*}=\\frac{p_\\theta}{p_{\\mathrm{data}}}.$$ Hence $$\\log(1-D^*)-\\log D^*=\\log\\frac{p_\\theta}{p_{\\mathrm{data}}}.$$', '$$L_G(\\theta;D^*)=\\mathbb{E}_{x\\sim p_\\theta}\\Bigl[\\log\\frac{p_\\theta(x)}{p_{\\mathrm{data}}(x)}\\Bigr]=\\mathrm{KL}(p_\\theta\\|p_{\\mathrm{data}}).$$ Absolute continuity $p_\\theta\\ll p_{\\mathrm{data}}$ keeps the log density ratio finite $p_\\theta$-a.e.'],
        'final': '$L_G(\\theta;D^*)=\\mathrm{KL}(p_\\theta\\|p_{\\mathrm{data}})$.',
    },
    '1.5': {
        'steps': ['$$-\\mathbb{E}_{p_{\\mathrm{data}}}[\\log p_\\theta]=-\\mathbb{E}_{p_{\\mathrm{data}}}[\\log p_{\\mathrm{data}}]+\\mathbb{E}_{p_{\\mathrm{data}}}\\Bigl[\\log\\frac{p_{\\mathrm{data}}}{p_\\theta}\\Bigr]=H(p_{\\mathrm{data}})+\\mathrm{KL}(p_{\\mathrm{data}}\\|p_\\theta).$$', 'The GAN combined objective at $D^*$ is $\\mathrm{KL}(p_\\theta\\|p_{\\mathrm{data}})$ (reverse KL, part 1.4). Maximum likelihood / NLL is $\\mathrm{KL}(p_{\\mathrm{data}}\\|p_\\theta)$ up to the $\\theta$-free entropy. A VAE minimizes $-\\mathrm{ELBO}\\ge-\\log p_\\theta(x)$, since $\\log p_\\theta(x)=\\mathrm{ELBO}+\\mathrm{KL}(q_\\phi(z|x)\\|p_\\theta(z|x))$ and KL $\\ge0$ (from $-\\log u\\ge1-u$): it targets the forward KL / NLL only through this upper bound. Even without the gap, forward KL $\\neq$ reverse KL (mode-covering vs mode-seeking).'],
        'final': 'NLL $=H(p_{\\mathrm{data}})+\\mathrm{KL}(p_{\\mathrm{data}}\\|p_\\theta)$. No: VAE $\\approx$ forward KL (via an upper bound); the GAN objective of 1.4 $=$ reverse KL.',
    },
    '2.1': {
        'steps': ["$f(u)=(u-1)^2$ is a square of an affine map, hence convex; $f''(u)=2\\ge 0$. Also $f(1)=0$.", '$$D_f(P\\|Q_\\theta)=\\mathbb{E}_{Q_\\theta}\\Bigl[\\Bigl(\\frac{p}{q_\\theta}-1\\Bigr)^2\\Bigr]=\\int q_\\theta\\Bigl(\\frac{p-q_\\theta}{q_\\theta}\\Bigr)^2 dx=\\int\\frac{(p-q_\\theta)^2}{q_\\theta}\\,dx.$$'],
        'final': '$f$ is convex, $f(1)=0$, and $D_f=\\int(p-q_\\theta)^2/q_\\theta\\,dx$ (Pearson $\\chi^2$).',
    },
    '2.2': {
        'steps': ["$g'(u)=t-2(u-1)=0\\implies u=1+t/2$. Second derivative $g''(u)=-2<0$, so this is a maximum when it is feasible.", 'Plug $u^*=1+t/2>0$: $$f^*(t)=t\\Bigl(1+\\frac{t}{2}\\Bigr)-\\Bigl(\\frac{t}{2}\\Bigr)^2=t+\\frac{t^2}{2}-\\frac{t^2}{4}=t+\\frac{t^2}{4}.$$ Continuity gives the same formula at $t=-2$: $f^*(-2)=-2+1=-1$.', "Then $u^*=1+t/2<0$ is outside $(0,\\infty)$. On $(0,\\infty)$, $g'(u)=t-2(u-1)<t-2(0-1)=t+2<0$, so $g$ is strictly decreasing and the supremum is approached as $u\\to 0^+$: $f^*(t)=\\lim_{u\\downarrow 0}(ut-(u-1)^2)=-1$."],
        'final': '$f^*(t)=t+t^2/4$ ($t\\ge -2$); $f^*(t)=-1$ ($t<-2$).',
    },
    '2.3': {
        'steps': ['Variational lower bound: $\\sup_T\\{\\mathbb{E}_P[T]-\\mathbb{E}_{Q_\\theta}[f^*(T)]\\}$. With $T\\ge -2$, $f^*(T)=T+T^2/4$, hence $$\\mathbb{E}_P[T]-\\mathbb{E}_{Q_\\theta}\\Bigl[T+\\frac{T^2}{4}\\Bigr]=\\mathbb{E}_P[T]-\\mathbb{E}_{Q_\\theta}[T]-\\frac14\\mathbb{E}_{Q_\\theta}[T^2].$$', 'The variational network $T$ maximizes this expression (best lower bound / critic for Pearson $\\chi^2$). The generator parameters $\\theta$ (hence $Q_\\theta$) minimize the resulting value, pushing $Q_\\theta$ toward $P$ in $D_f$.'],
        'final': 'Objective $\\min_\\theta\\sup_{T\\ge -2}\\{\\mathbb{E}_P T-\\mathbb{E}_{Q}T-\\tfrac14\\mathbb{E}_{Q}T^2\\}$; $T$ maximizes, $\\theta$ minimizes $D_f$.',
    },
    '2.4': {
        'steps': ['Integrand density: $p(x)T-q_\\theta(x)(T+T^2/4)$. Derivative in $T$: $p-q_\\theta(1+T/2)$. Set to $0$: $$T^*=2\\Bigl(\\frac{p}{q_\\theta}-1\\Bigr).$$ Second derivative $-q_\\theta/2<0$, so maximum.', 'Since $p/q_\\theta>0$, $T^*=2(p/q_\\theta-1)>-2$, so $T^*$ is feasible under $T\\ge -2$.', 'With $r=p/q_\\theta$, $T^*=2(r-1)$: per unit $q_\\theta$, $rT^*-T^*-\\tfrac14(T^*)^2=(r-1)T^*-\\tfrac14(T^*)^2=2(r-1)^2-(r-1)^2=(r-1)^2$. Multiply by $q_\\theta$: $(p-q_\\theta)^2/q_\\theta$. Integrating gives $D_f(P\\|Q_\\theta)$.'],
        'final': '$T^*=2(p/q_\\theta-1)\\ge -2$, and $\\sup_T=\\int(p-q_\\theta)^2/q_\\theta\\,dx=D_f$.',
    },
    '3.1': {
        'steps': ['$p_G(x\\mid c)$ is the law of images given a fixed label (what $G_\\theta(\\cdot,c)$ produces as $z$ varies). $p_G(x,c)=p(c)p_G(x\\mid c)$ is the joint of a randomly drawn label and the corresponding image.', 'If $p_G(x\\mid c)=p_{\\mathrm{data}}(x\\mid c)$ for every $c$, then $p_G(x,c)=p(c)p_{\\mathrm{data}}(x\\mid c)$. This equals $p_{\\mathrm{data}}(x,c)=p_{\\mathrm{data}}(c)p_{\\mathrm{data}}(x\\mid c)$ for all $(x,c)$ iff $p(c)=p_{\\mathrm{data}}(c)$ for all $c$.'],
        'final': '$p_G(x\\mid c)$ vs joint $p(c)p_G(x\\mid c)$; need $p(c)=p_{\\mathrm{data}}(c)$ to match joints given perfect conditionals.',
    },
    '3.2a': {
        'steps': ['$D$ (real/fake): binary cross-entropy $-y\\log D-(1-y)\\log(1-D)$ with $y=1$ on real $x$ and $y=0$ on fakes $G_\\theta(z,c)$ gives exactly $L_{\\mathrm{adv}}(D)$. Example: $D(\\text{real})=0.9$, $D(\\text{fake})=0.2$ costs $-\\ln0.9-\\ln0.8=0.329$; a fooled $D$ ($0.1$, $0.8$) costs $3.912$.', '$G$ (real/fake): it wants fakes called real, so use the same BCE with flipped target $y=1$: $L_{\\mathrm{adv}}(G)=-\\mathbb{E}[\\log D_{\\mathrm{adv}}(G_\\theta(z,c))]$.', 'Why not the minimax term: $G$ in minimax minimizes $\\log(1-D)$ (literally minimizing $-\\log(1-D)$ would help $D$). With $D_{\\mathrm{adv}}(G)=\\sigma(h)$, from 1.3: $d\\ell_{\\mathrm{MM}}/dh=-\\sigma(h)$, $d\\ell_{\\mathrm{NS}}/dh=-(1-\\sigma(h))$. At $D_{\\mathrm{adv}}(G)=0.01$: $-0.01$ vs $-0.99$ (factor $99$), so minimax saturates exactly when $D$ is rejecting the fakes, while $-\\log D$ keeps a gradient.', 'Class head (softmax, categorical cross-entropy $-\\log D_{\\mathrm{class}}(c\\mid x)$): $L_{\\mathrm{class}}(D)$ is the log-loss on real labeled pairs $(x,c)$; $L_{\\mathrm{class}}(G)$ is the same log-loss on $G_\\theta(z,c)$ with the label $c$ that was requested, so it is small only when the generated image is recognised as class $c$. (For $C=10$: uniform guess $2.303$, $0.9$ on the true class $0.105$.)'],
        'final': 'Four losses = BCE real/fake ($y=1$ real, $0$ fake) + CCE class for $D$; BCE with flipped target ($-\\log D_{\\mathrm{adv}}(G)$) + CCE on the requested label for $G$. NS because the logit slope is $-(1-\\sigma(h))\\approx-1$ at $D\\approx0$ versus $-\\sigma(h)\\approx0$ for minimax (e.g. $-0.99$ vs $-0.01$).',
    },
    '3.2b': {
        'steps': ['$\\lambda>0$ weights how much the auxiliary classifier objective matters relative to the real/fake game.', 'Small $\\lambda$: classification signal is weak: generator may produce realistic images that ignore $c$ (class leakage / wrong class), and $D_{\\mathrm{class}}$ may underfit.', 'Large $\\lambda$: class accuracy dominates: generator may emit easy-to-classify but low-diversity or artifacty samples; discriminator capacity is spent on labels rather than detecting fakes, weakening the adversarial signal. $D_{\\mathrm{class}}$ sees only real images, so $G$ can also find unrealistic images it labels $c$ confidently.'],
        'final': '$\\lambda$ trades realism vs class consistency; too small $\\Rightarrow$ ignore labels; too large $\\Rightarrow$ class-easy but poor/collapsed images.',
    },
    '3.3a': {
        'steps': ['Sampling $c\\sim p(c)$ and feeding it to $G$ means every mini-batch can request underrepresented classes explicitly, rather than hoping noise $z$ alone discovers them.', '$L_{\\mathrm{class}}(G)$ penalizes $G(z,c)$ that $D_{\\mathrm{class}}$ does not assign to $c$. Ignoring a class makes that loss large whenever that $c$ is requested, so gradient pressure restores coverage across labels.'],
        'final': 'Feeding $c$ + $L_{\\mathrm{class}}(G)$ punishes class omission whenever that label is requested.',
    },
    '3.3b': {
        'steps': ['$L_{\\mathrm{class}}(G)$ depends on $(G(z,c),c)$ only through $D_{\\mathrm{class}}(c\\mid G(z,c))$. Any set of images that are confidently labeled $c$ can achieve small loss, including a Dirac mass on one good prototype.', 'Yes: fix $c$ and set $G(z,c)=x_c^\\star$ independent of $z$, with $x_c^\\star$ a realistic class-$c$ image. Then $L_{\\mathrm{class}}(G)$ can be near zero while within-class diversity is zero. $D_{\\mathrm{adv}}(x)$ does not see $c$, so it only constrains the mixture $\\sum_c p(c)p_G(x\\mid c)$, not each class.'],
        'final': 'No: classification can be small under within-class mode collapse to one prototype image per label.',
    },
    '4.1': {
        'steps': ['Both have density $(2\\pi\\varepsilon^2)^{-1/2}\\exp(-(x-m)^2/(2\\varepsilon^2))$. So $$\\log\\frac{p_\\theta(x)}{p_{\\mathrm{data}}(x)}=\\frac{-(x-\\theta)^2+(x-\\theta_0)^2}{2\\varepsilon^2}=\\frac{2x(\\theta-\\theta_0)-(\\theta^2-\\theta_0^2)}{2\\varepsilon^2}.$$', '$$\\mathrm{KL}=\\mathbb{E}_{p_\\theta}\\Bigl[\\frac{2X(\\theta-\\theta_0)-(\\theta^2-\\theta_0^2)}{2\\varepsilon^2}\\Bigr]=\\frac{2\\theta(\\theta-\\theta_0)-(\\theta^2-\\theta_0^2)}{2\\varepsilon^2}=\\frac{(\\theta-\\theta_0)^2}{2\\varepsilon^2},$$ using $\\mathbb{E}[X]=\\theta$.'],
        'final': '$\\mathrm{KL}(p_\\theta\\|p_{\\mathrm{data}})=(\\theta-\\theta_0)^2/(2\\varepsilon^2)$.',
    },
    '4.2': {
        'steps': ['$\\partial_\\theta\\mathrm{KL}=(\\theta-\\theta_0)/\\varepsilon^2$. As $\\varepsilon\\to 0^+$ with $\\theta\\neq\\theta_0$ fixed, $\\mathrm{KL}\\to+\\infty$ and $|\\partial_\\theta\\mathrm{KL}|\\to+\\infty$.', 'The landscape becomes extremely steep away from $\\theta_0$ and infinite in the disjoint-support limit. Step sizes that are stable for moderate $\\varepsilon$ either explode or, if manually shrunk, make no progress; there is no gentle slope connecting separated point masses under KL.'],
        'final': 'KL and $|\\partial_\\theta\\mathrm{KL}|$ both $\\to\\infty$ as $\\varepsilon\\to 0^+$ ($\\theta\\neq\\theta_0$), making stable generator steps difficult.',
    },
    '4.3': {
        'steps': ['As $\\varepsilon\\to 0^+$, $L_D\\to D_\\phi(\\theta)-D_\\phi(\\theta_0)$.', 'For $D_a(x)=ax$, $L_D\\to a(\\theta-\\theta_0)$. If $\\theta>\\theta_0$, take $a\\to-\\infty$; if $\\theta<\\theta_0$, take $a\\to+\\infty$. In either case $L_D\\to-\\infty$. So an unrestricted real-valued critic can drive $L_D$ arbitrarily negative and never defines a useful distance. (Exact for every $\\varepsilon$: $\\mathbb{E}[aX]=a\\,\\mathbb{E}[X]$.)', "Removing the $(0,1)$ sigmoid constraint is not enough: without restricting the critic class, the ``max critic / min generator'' game is ill-posed. WGAN will add a Lipschitz constraint next."],
        'final': '$L_D\\to D(\\theta)-D(\\theta_0)$; unrestricted critics make this $-\\infty$; need a constraint (Lipschitz), not only real-valued outputs.',
    },
    '4.4a': {
        'steps': ['In the limit $L_D=D(\\theta)-D(\\theta_0)\\ge -|D(\\theta)-D(\\theta_0)|\\ge -|\\theta-\\theta_0|$ (1-Lipschitz).', 'Take $D(x)=-s\\,x$ with $s=\\mathrm{sign}(\\theta-\\theta_0)$ (slope $\\mp1$, so 1-Lipschitz). Then $L_D=D(\\theta)-D(\\theta_0)=-s(\\theta-\\theta_0)=-|\\theta-\\theta_0|$: the bound is attained.', 'KR dual: $W_1=\\sup_{\\mathrm{Lip}\\le1}\\{\\mathbb{E}_{p_{\\mathrm{data}}}D-\\mathbb{E}_{p_\\theta}D\\}=-\\inf_{\\mathrm{Lip}\\le1}L_D=|\\theta-\\theta_0|$.'],
        'final': '$L_D\\ge-|\\theta-\\theta_0|$, attained by $D(x)=-\\mathrm{sign}(\\theta-\\theta_0)\\,x$; $W_1(\\delta_{\\theta_0},\\delta_\\theta)=|\\theta-\\theta_0|$.',
    },
    '4.4b': {
        'steps': ['The Kantorovich--Rubinstein form is $W_1=\\sup_{\\mathrm{Lip}(D)\\le 1}\\bigl(\\mathbb{E}_{p_{\\mathrm{data}}}[D]-\\mathbb{E}_{p_\\theta}[D]\\bigr)$. With generator loss $L_G=-\\mathbb{E}_{p_\\theta}[D]$ and a frozen optimal critic, in the point-mass limit $L_G=-D(\\theta)$. An optimal $1$-Lipschitz critic that saturates $W_1=|\\bar\\theta-\\theta_0|$ is $D^*(x)=-\\mathrm{sign}(\\bar\\theta-\\theta_0)\\,x$ (the critic of 4.4(a) with $\\theta\\to\\bar\\theta$; affine shift irrelevant): it increases toward the data atom. Then $D^{*\\prime}=-\\mathrm{sign}(\\bar\\theta-\\theta_0)$, so $$\\frac{\\partial L_G}{\\partial\\theta}\\Big|_{\\theta=\\bar\\theta}=-D^{*\\prime}(\\bar\\theta)=\\mathrm{sign}(\\bar\\theta-\\theta_0).$$', 'GD on $L_G$ updates $\\theta\\leftarrow\\theta-\\eta\\,\\mathrm{sign}(\\bar\\theta-\\theta_0)$. If $\\bar\\theta>\\theta_0$, the step decreases $\\theta$; if $\\bar\\theta<\\theta_0$, it increases $\\theta$. So the parameter moves toward $\\theta_0$.', 'As $\\varepsilon\\to 0^+$, $W_1\\to|\\theta-\\theta_0|$ stays finite and $\\partial L_G/\\partial\\theta$ stays $\\pm 1$ (informative, non-exploding); for equal-width Gaussians $W_1=|\\theta-\\theta_0|$ for every $\\varepsilon$. KL and $|\\partial_\\theta\\mathrm{KL}|$ both diverge (4.1–4.2). Wasserstein therefore still provides a usable training signal when distributions are highly concentrated and separated.'],
        'final': '$\\partial L_G/\\partial\\theta|_{\\bar\\theta}=\\mathrm{sign}(\\bar\\theta-\\theta_0)$; GD moves toward $\\theta_0$; $W_1$ and its gradient stay well-behaved unlike KL as $\\varepsilon\\to 0^+$.',
    },
}

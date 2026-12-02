#!/usr/bin/env python3
"""One-off patch: expand thin Micro-quiz hosts and convex-sets slide."""
import json
import re
from pathlib import Path

DECKS = Path(__file__).resolve().parents[1] / "decks"
DEEP = Path(__file__).resolve().parent / "deep_data"

CONVEX_SETS_PREFIX = r'''<figure class="figure"><svg viewBox="0 0 440 200" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Convex disk versus non-convex crescent">
  <text x="70" y="24" font-size="13" fill="#3e4a59">convex disk</text>
  <circle cx="100" cy="110" r="55" fill="none" stroke="#1f4e79" stroke-width="2.5"/>
  <circle cx="70" cy="95" r="4" fill="#8d3b2e"/>
  <circle cx="130" cy="125" r="4" fill="#8d3b2e"/>
  <line x1="70" y1="95" x2="130" y2="125" stroke="#8d3b2e" stroke-width="2" stroke-dasharray="5 3"/>
  <text x="280" y="24" font-size="13" fill="#3e4a59">not convex (crescent)</text>
  <path d="M 280 60 A 55 55 0 1 1 280 160 A 45 45 0 1 0 280 60" fill="none" stroke="#8d3b2e" stroke-width="2.5"/>
  <circle cx="255" cy="100" r="4" fill="#1f4e79"/>
  <circle cx="310" cy="120" r="4" fill="#1f4e79"/>
  <line x1="255" y1="100" x2="310" y2="120" stroke="#c0392b" stroke-width="1.5" opacity="0.7"/>
  <text x="200" y="185" font-size="11" fill="#5c564c">segment stays inside iff set is convex</text>
</svg><div class="cap">Convex = no dents. A crescent fails because chords can leave the set.</div></figure>
<aside class="box think"><p class="box-title">Orient: segments before symbols</p><p>I keep catching myself trying to memorize halfspace inequalities before I can draw a segment test. The whole hop rests on one picture: pick two points in the set, slide a knob \(t\) from zero to one, and watch the blend \(tx+(1-t)y\). If any interior point on that segment falls outside, convexity is dead on arrival — no theorem rescue needed.</p><p><em>Why</em> the probability simplex shows up in DGM: mixing coefficients \(t\) and \(1-t\) are valid weights, so \(\sum p_i=1\) and \(p_i\ge 0\) stay true. That is the honest convex set where KL is convex in \(q\) for fixed \(p\), before a neural net re-parameterizes \(q\) and wrenches the landscape.</p></aside>'''

CONVEX_SETS_SUFFIX = r'''<aside class="box watch"><p class="box-title">What if the set is unbounded?</p><p>Convexity does not require boundedness. A halfspace \(\{x: a^\top x\le b\}\) is convex and stretches forever; the segment test still passes. Bounded versus unbounded is a separate question from dent-free geometry.</p></aside><aside class="box corner"><p class="box-title">Corner: sublevel sets \(\neq\) convex functions</p><p>Every sublevel \(\{x:f(x)\le\alpha\}\) of a convex \(f\) is a convex set, but a family of convex sublevel blobs does not prove \(f\) is convex — need the chord/epigraph definition on the next slide.</p></aside>'''

QUIZ_FULL = {
    "01-calculus.json": (
        '<aside class="box think"><p class="box-title">Check yourself</p>'
        '<p>Answer without scrolling if you can. If an item feels unfair, a hop-2 piece is still fuzzy: the limit definition of a derivative, chain-rule sign along compositions, Jensen direction for concave log, or why ELBO Path A dies if log is misclassified as convex.</p></aside>'
        '<aside class="box example"><p class="box-title">Warm-up before you click</p>'
        '<p>Quick mental check: for \(f(x)=x^2\), the difference quotient at \(x=3\) is \(((3+h)^2-9)/h=6+h\rightarrow 6\). For \(y=\log(x^2)\) with \(x>0\), chain rule gives \(y\'=2/x\), not \(1/x^2\). Concave log means \(\mathbb{E}[\log X]\le \log\mathbb{E}[X]\) — inequality direction is the usual trap. Keep those three anchors; the quiz is the same ideas with one ELBO convexity trap.</p></aside>'
        '<aside class="box watch"><p class="box-title">What breaks if…</p>'
        '<p>One item asks what fails if you treat \(\log\) as convex when deriving ELBO Path A. The bound direction flips and Jensen becomes a useless upper bound — the variational story stops being a lower bound on \(\log p(x)\).</p></aside>'
        '<aside class="box practice"><p class="box-title">Quiz mindset</p>'
        '<p>Compute the tiny numeric warm-up on paper before you read choices. Autodiff and Jacobians are conceptual checks here, not coding tricks. Four items below: limit derivative, log chain rule, Jensen direction, ELBO wrong-convexity what-if. Click a choice for feedback from the quiz renderer.</p></aside>'
        '<aside class="box think"><p class="box-title">Module spine (restated)</p>'
        '<p>Derivative = local stretch via a limit; chain rule = multiply stretches along a composition; autodiff = chain rule on a graph; gradients stack partials; Jacobians stack partials for vector maps; concave \(\log\) plus LOTUS feeds Jensen; epigraphs hand convexity to Boyd-style geometry.</p></aside>'
    ),
    "02-linear-algebra.json": (
        '<aside class="box think"><p class="box-title">Check yourself</p>'
        '<p>Answer without scrolling back. If an item feels unfair, revisit hop 2: \(|\det|\) as volume scale, triangular log-determinants, \(P^{-1}x\) for change of basis, or why a zero Jacobian determinant kills invertible change-of-variables.</p></aside>'
        '<aside class="box example"><p class="box-title">Warm-up before you click</p>'
        '<p>Quick mental check: \(\mathrm{diag}(2,3)\) has \(|\det|=6\) — areas scale by six, not five. A triangular Jacobian makes \(\log|\det|\) a sum of diagonal logs — that is why Glow\'s LU story matters. For 2-D basis change, columns of \(P\) are the new basis vectors; coordinates recover via \(P^{-1}x\). Keep RealNVP\'s block-triangular picture in mind for the coupling question.</p></aside>'
        '<aside class="box watch"><p class="box-title">What breaks if…</p>'
        '<p>One item asks what fails when \(\det J=0\) somewhere on the map. The transformation is not locally invertible — density pushforward and flow log-det bookkeeping need a nonsingular Jacobian almost everywhere.</p></aside>'
        '<aside class="box practice"><p class="box-title">Quiz mindset</p>'
        '<p>Predict from geometry, then click. Four quiz items: diagonal det meaning, triangular \(\log|\det|\), Glow LU motivation, and the \(\det=0\) break. Wrong feedback still teaches — read the why line and remap it onto the 3Blue1Brown volume cartoon.</p></aside>'
        '<aside class="box think"><p class="box-title">Module spine (restated)</p>'
        '<p>A matrix is a linear map; \(|\det|\) scales volumes; change of basis uses columns of \(P\); triangular determinants multiply diagonals; Glow channels LU for cheap log-dets; the Jacobian is the local linearization \(P\); singular means \(\det=0\); coupling layers force triangular Jacobians.</p></aside>'
    ),
    "04-probability.json": (
        '<aside class="box think"><p class="box-title">Check yourself</p>'
        '<p>Answer without scrolling if you can. If an item feels unfair, a hop-2 habit is still fuzzy: normalization of densities, Bayes as reweighting, LOTUS for expectations of \(g(X)\), or why support mismatch makes KL infinite under variational inference.</p></aside>'
        '<aside class="box example"><p class="box-title">Warm-up before you click</p>'
        '<p>Quick mental check: a density can be tall on a short interval — area one, not height one. For a uniform on \([0,0.1]\) with height 10, the probability of that interval is \(10\times 0.1=1\). Bayes multiplies likelihood by prior and renormalizes. Before clicking, say out loud what LOTUS does to \(\mathbb{E}[g(X)]\) when you do not need the law of \(g(X)\) first.</p></aside>'
        '<aside class="box watch"><p class="box-title">What breaks if…</p>'
        '<p>One item asks what fails when \(q\) puts mass where the prior \(p\) is exactly zero. The KL integrand sees \(\log(q/p)\rightarrow -\infty\) under the \(q\)-average — the penalty is infinite, not merely large.</p></aside>'
        '<aside class="box practice"><p class="box-title">Quiz mindset</p>'
        '<p>Three conceptual checks and one numeric density trap. Use the playground slide if you want a calculator; the quiz prose itself is closed-book. Explanations unlock after you commit to an answer in the UI — treat guesses as drafts, not final grades.</p></aside>'
        '<aside class="box think"><p class="box-title">Module spine (restated)</p>'
        '<p>Continuous laws need \(\int p=1\); expectations linearize; LOTUS computes \(\mathbb{E}[g(X)]\) via \(\int g(x)p(x)\,dx\); Bayes updates beliefs; independence factorizes joint densities; marginalization integrates nuisances away. Every ELBO term is one of these moves dressed in neural nets.</p></aside>'
    ),
    "06-gaussian-mc.json": (
        '<aside class="box think"><p class="box-title">Check yourself</p>'
        '<p>Answer without scrolling. If affine-Gaussian law or MC variance trips you, reopen hop 2: expectation of \(\varepsilon\), variance of the sample mean, importance support, and reparameterization versus score-function gradients.</p></aside>'
        '<aside class="box example"><p class="box-title">Warm-up before you click</p>'
        '<p>Quick mental check: if \(\varepsilon\sim\mathcal{N}(0,1)\) and \(z=\mu+\sigma\varepsilon\), then \(z\sim\mathcal{N}(\mu,\sigma^2)\), not \(\mathcal{N}(\mu,\sigma)\). Sample mean variance scales like \(\sigma^2/n\). Importance sampling needs support coverage — weights blow up otherwise. Reparam routes noise outside \(\phi\); score-function multiplies by \(\nabla\log q_\phi\).</p></aside>'
        '<aside class="box watch"><p class="box-title">What breaks if…</p>'
        '<p>One item contrasts reparam with REINFORCE-style score gradients: higher variance and noisier learning curves are the usual failure mode when reparameterization is impossible.</p></aside>'
        '<aside class="box practice"><p class="box-title">Quiz mindset</p>'
        '<p>Four items: affine Gaussian law, variance of \(\bar X_n\), IS support condition, reparam-versus-score. Predict, then click. Feedback ties each trap back to the Chebyshev \(\rightarrow\) WLLN slide if MC error still feels hand-wavy.</p></aside>'
        '<aside class="box think"><p class="box-title">Module spine (restated)</p>'
        '<p>Affine maps preserve Gaussianity; MC averages converge when variance is finite; importance reweights with coverage; reparameterization passes gradients through \(g_\phi(\varepsilon)\) while score estimators multiply by \(\nabla\log q_\phi\).</p></aside>'
    ),
}

QUIZ_PREFIX = {
    "05-kl.json": (
        '<aside class="box think"><p class="box-title">Check yourself</p>'
        '<p>Pause before clicking. If Binomial-versus-Uniform decimals blur, reopen the asymmetric warm-up. If Gaussian KL feels magical, re-derive the diagonal closed form once with completion of squares — the quiz assumes you can restate identities, not re-memorize stickers.</p></aside>'
        '<aside class="box example"><p class="box-title">Warm-up before you click</p>'
        '<p>Quick mental check: \(\mathrm{KL}(P\|Q)=\mathbb{E}_P[\log(p/q)]=H(P,Q)-H(P)\). Jensen on concave log proves nonnegativity. Swapping arguments changes the answer — compute both directions on the three-point uniform mismatch if needed. Bits conversion divides by \(\ln 2\). Support mismatch can send KL to \(+\infty\) even when means look close.</p></aside>'
        '<aside class="box watch"><p class="box-title">What breaks if…</p>'
        '<p>One item targets variational support failure: positive \(q\) mass where \(p=0\) makes \(\log(q/p)\) undefined under the \(q\)-average. Full-support Gaussians dodge this in homework, but discrete or truncated families may not.</p></aside>'
        '<aside class="box practice"><p class="box-title">Quiz mindset</p>'
        '<p>Four items: algebra identity, numeric non-symmetry, support failure, nats-to-bits. Read each choice as an equation to check, not as vibes. Click for feedback from the CoursePlayground quiz renderer.</p></aside>'
        '<aside class="box think"><p class="box-title">Module spine (restated)</p>'
        '<p>KL is an expectation of a log-ratio under the first argument; equals cross-entropy minus entropy; nonnegative by concave-log Jensen; asymmetric; can be infinite on support mismatch; for diagonal Gaussian versus \(\mathcal{N}(0,I)\) collapses to \(\tfrac12\sum(\mu^2+\sigma^2-1-\log\sigma^2)\).</p></aside>'
    ),
    "07-vae.json": (
        '<aside class="box think"><p class="box-title">Check yourself</p>'
        '<p>Before clicking, sketch Path A (importance plus Jensen) and Path B (KL to the true posterior) in one sentence each. If the discrete toy Jensen gap is fuzzy, recompute \(\mathbb{E}_q[\log(p/q)]\) versus \(\log p(x)\) on paper once more.</p></aside>'
        '<aside class="box example"><p class="box-title">Warm-up before you click</p>'
        '<p>Quick mental check: Path A rewrites \(\log p(x)\) as \(\log\mathbb{E}_q[p(x,z)/q(z)]\) so concave \(\log\) yields a lower bound. Path B is tight exactly when \(q\) equals the posterior. Reparameterization \(z=\mu_\phi(x)+\sigma_\phi(x)\odot\varepsilon\) keeps \(\varepsilon\) outside \(\phi\) so backprop flows through \(\mu,\sigma\). The discrete toy has exact importance identity but strict Jensen unless \(p/q\) is constant under \(q\).</p></aside>'
        '<aside class="box watch"><p class="box-title">What breaks if…</p>'
        '<p>One item asks when equality holds in Path B. If you answer “decoder ignores \(z\)” or “one MC sample,” you are mixing optimization tricks with the KL equality condition \(q=p(z\mid x)\) almost everywhere.</p></aside>'
        '<aside class="box practice"><p class="box-title">Quiz mindset</p>'
        '<p>Four ELBO-path checks. Answer from the discrete warm-up arithmetic when possible — several traps reuse the same \(p(x,0)=0.3\), \(p(x,1)=0.1\), \(q=(1/2,1/2)\) story. Click for feedback; then rerun the playground if Path B still slips.</p></aside>'
    ),
    "09-flows.json": (
        '<aside class="box think"><p class="box-title">Check yourself</p>'
        '<p>Before clicking, write the change-of-variables log-density once from memory. If coupling log-dets still feel mystical, redraw the block-triangular Jacobian — identity on \(A\), \(\mathrm{diag}(e^{s})\) on \(B\).</p></aside>'
        '<aside class="box example"><p class="box-title">Warm-up before you click</p>'
        '<p>Quick mental check: \(\log p(y)=\log p_0(f^{-1}(y))-\log|\det J_f(f^{-1}(y))|\). RealNVP coupling makes \(\log|\det J|=\sum s_j(h_A)\) independent of internal net Jacobians. Discrete pixels need bin probabilities — dequantization links integers to a continuous flow density. Glow multiplies \(\log|\det W|\) by \(HW\) spatial sites.</p></aside>'
        '<aside class="box watch"><p class="box-title">What breaks if…</p>'
        '<p>One item targets pixel integers without dequantization: evaluating a continuous density at a corner point is not the same as assigning probability mass to the unit bin that owns that pixel value.</p></aside>'
        '<aside class="box practice"><p class="box-title">Quiz mindset</p>'
        '<p>Four items on change-of-variables, coupling structure, dequantization, and Glow scaling. Keep the 1-D stretch cartoon in mind — high-D traps only add products of singular values across space.</p></aside>'
    ),
}

CONVEXITY_QUIZ = (
    '<aside class="box think"><p class="box-title">Check yourself</p>'
    '<p>Answer without scrolling. If convex-set definition, Jensen direction, or the neural nonconvex what-if still wobble, reopen hop 2 segments and the concave-log slide — this quiz assumes you can separate convex in \(q\) from nonconvex in \(\phi\).</p></aside>'
    '<aside class="box example"><p class="box-title">Warm-up before you click</p>'
    '<p>Quick mental check: convex set = every segment between members stays inside. Convex function = chord above graph; Jensen for concave \(\log\) gives \(\mathbb{E}[\log X]\le\log\mathbb{E}[X]\). Variational KL in \(q\) is convex for fixed \(p\), but \(q_\phi\) reparameterization is not — local minima in \(\phi\) are allowed.</p></aside>'
    '<aside class="box watch"><p class="box-title">What breaks if…</p>'
    '<p>One item asks what fails if you pretend training a VAE is a convex optimization problem because KL is convex in abstract \(q\). SGD can stall in bad \(\phi\) basins even when the ideal variational problem is convex.</p></aside>'
    '<aside class="box practice"><p class="box-title">Quiz mindset</p>'
    '<p>Four items on sets, functions, Jensen, and the neural reparameterization trap. Draw a segment test before you read set-definition choices. Click for feedback tied back to Boyd Ch.2–3 vocabulary.</p></aside>'
    '<aside class="box think"><p class="box-title">Module spine (restated)</p>'
    '<p>Convex sets close under segments; convex functions have convex epigraphs; Jensen packages concavity into expectation inequalities; \(-\log\) and KL pieces behave when distributions are honest; local=min global only in genuinely convex problems — not in end-to-end VAE training.</p></aside>'
)


def patch_deck(path: Path) -> list:
    data = json.loads(path.read_text())
    name = path.name
    changed = []
    for i, s in enumerate(data["slides"]):
        if name == "03-convexity.json" and s["title"] == "Hop 1: convex sets":
            if "Orient: segments before symbols" not in s["html"]:
                s["html"] = CONVEX_SETS_PREFIX + s["html"] + CONVEX_SETS_SUFFIX
                changed.append((i, s["title"]))
        if name == "03-convexity.json" and s["title"] == "Micro-quiz":
            s["html"] = CONVEXITY_QUIZ
            changed.append((i, s["title"]))
        if name in QUIZ_FULL and s["title"] == "Micro-quiz":
            s["html"] = QUIZ_FULL[name]
            changed.append((i, s["title"]))
        if name in QUIZ_PREFIX and s["title"] == "Micro-quiz":
            html = s["html"]
            m = re.search(r"<div data-quiz=", html)
            if m:
                s["html"] = QUIZ_PREFIX[name] + html[m.start() :]
            else:
                s["html"] = QUIZ_PREFIX[name] + html
            changed.append((i, s["title"]))
    if changed:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return changed


def main():
    for root in (DECKS, DEEP):
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*.json")):
            ch = patch_deck(path)
            if ch:
                print(root.name, path.name, ch)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""Canonical deep-teaching deck for 07-vae (VAEs / ELBO / reparameterization).

Loaded by build_decks.deck_vae(). Edit this file, then run build_decks.py.
Sources: pipeline/DGM_25855/07-vae/research.json.
"""

from __future__ import annotations

import json
from typing import Any


def _box(kind: str, title: str, body: str) -> str:
    return (
        f'<aside class="box {kind}"><p class="box-title">{title}</p>'
        f"{body}</aside>"
    )


def _p(text: str) -> str:
    return f"<p>{text}</p>"


def _slide(
    title: str,
    html: str,
    sources: list[dict] | None = None,
    videos: list[dict] | None = None,
    quiz: list[dict] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "title": title,
        "html": html,
        "sources": sources or [],
        "videos": videos or [],
    }
    if quiz is not None:
        out["quiz"] = quiz
    return out


L4 = {
    "label": "Lecture 4 VAEs (local)",
    "href": "../../lectures/DGM_Presentation-4_Variational_Autoencoders.pdf",
    "kind": "local",
}
GUIDE = {
    "label": "Theory guide (HTML)",
    "href": "../guide/?guide=hw1-hw2",
    "kind": "local",
}
HW2 = {
    "label": "HW2 theory walkthrough",
    "href": "../../hw2/theory-solutions.html",
    "kind": "local",
}
AEVB = {
    "label": "Kingma & Welling AEVB (local)",
    "href": "./sources/papers/kingma-welling-aevb.pdf",
    "kind": "paper",
}
VAE_TUT = {
    "label": "VAE tutorial arXiv:1906.02691",
    "href": "https://arxiv.org/abs/1906.02691",
    "kind": "web",
}
VAE_TUT_LOCAL = {
    "label": "Kingma & Welling VAE tutorial (local)",
    "href": "./sources/papers/kingma-welling-vae-tutorial.pdf",
    "kind": "paper",
}
CS236_L6 = {
    "label": "Stanford CS236 Lecture 6 (PDF)",
    "href": "https://deepgenerativemodels.github.io/assets/slides/cs236_lecture6.pdf",
    "kind": "web",
}
CS236_NOTES = {
    "label": "CS236 notes — VAEs",
    "href": "https://deepgenerativemodels.github.io/notes/vae/",
    "kind": "web",
}
SP_JENSEN = {
    "label": "StatProofBook — Jensen",
    "href": "https://statproofbook.github.io/P/jens-ineq.html",
    "kind": "web",
}
SP_KL = {
    "label": "StatProofBook — KL definition",
    "href": "https://statproofbook.github.io/D/kl.html",
    "kind": "web",
}
CVAE = {
    "label": "Sohn et al. CVAE (NeurIPS 2015)",
    "href": "https://papers.nips.cc/paper/5775-learning-structured-output-representation-using-deep-conditional-generative-models",
    "kind": "web",
}
EDIN_W2 = {
    "label": "Edinburgh ATML Week 2 problems",
    "href": "https://opencourse.inf.ed.ac.uk/sites/default/files/https/opencourse.inf.ed.ac.uk/atml/2026/problems1.pdf",
    "kind": "web",
}
EDIN_W3 = {
    "label": "Edinburgh ATML Week 3 problems (IW-ELBO)",
    "href": "https://opencourse.inf.ed.ac.uk/sites/default/files/https/opencourse.inf.ed.ac.uk/atml/2026/problems2.pdf",
    "kind": "web",
}
MURPHY = {
    "label": "Murphy PML2 (HTML)",
    "href": "https://probml.github.io/pml-book/book2.html",
    "kind": "web",
}
V_CS236 = {
    "label": "Stanford CS236 Deep Generative Models",
    "href": "https://deepgenerativemodels.github.io/",
    "kind": "video",
}

DIAGRAM = """<figure class="figure"><svg viewBox="0 0 440 170" xmlns="http://www.w3.org/2000/svg">
  <circle cx="80" cy="50" r="22" fill="#f6ebe7" stroke="#8d3b2e" stroke-width="2"/>
  <text x="80" y="55" text-anchor="middle" font-size="14">z</text>
  <text x="80" y="90" text-anchor="middle" font-size="11" fill="#555">prior p(z)</text>
  <circle cx="220" cy="120" r="22" fill="#e7f0f7" stroke="#1f4e79" stroke-width="2"/>
  <text x="220" y="125" text-anchor="middle" font-size="14">x</text>
  <text x="220" y="155" text-anchor="middle" font-size="11" fill="#555">decoder p(x|z)</text>
  <line x1="95" y1="68" x2="200" y2="108" stroke="#334" stroke-width="2" marker-end="url(#arr)"/>
  <circle cx="360" cy="50" r="22" fill="#e5f4ef" stroke="#1d6a5a" stroke-width="2"/>
  <text x="360" y="55" text-anchor="middle" font-size="13">q_φ</text>
  <text x="360" y="90" text-anchor="middle" font-size="11" fill="#555">encoder q(z|x)</text>
  <line x1="242" y1="108" x2="345" y2="68" stroke="#1d6a5a" stroke-width="2" stroke-dasharray="4 3"/>
  <defs><marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
    <path d="M0,0 L6,3 L0,6 Z" fill="#334"/></marker></defs>
</svg><div class="cap">Generative story (solid): sample z then decode. Inference (dashed): approximate posterior q_φ(z|x).</div></figure>"""

PLAYGROUND = """<pre class="playground">import math

# Discrete latent warm-up: two values z in {0,1}
# Joint masses p(x,z); marginal p(x)=0.4
p_joint = {0: 0.3, 1: 0.1}
q = {0: 0.5, 1: 0.5}
p_x = sum(p_joint.values())

# Importance identity: E_q[p(x,z)/q(z)] == p(x)
imp = sum(q[z] * (p_joint[z] / q[z]) for z in q)
# ELBO = E_q[log(p(x,z)/q(z))]
elbo = sum(q[z] * math.log(p_joint[z] / q[z]) for z in q)

print("p(x) =", p_x)
print("E_q[p/q] =", round(imp, 6), "(should equal p(x))")
print("ELBO =", round(elbo, 4))
print("log p(x) =", round(math.log(p_x), 4))
print("gap = log p - ELBO =", round(math.log(p_x) - elbo, 4))
# Gap equals KL(q || true posterior)
post = {z: p_joint[z] / p_x for z in p_joint}
kl = sum(q[z] * math.log(q[z] / post[z]) for z in q)
print("KL(q||posterior) =", round(kl, 4), "(should match gap)")
</pre>"""

QUIZ = [
    {
        "q": "In Path A, why do we rewrite p(x) as E_q[p(x,z)/q(z)] before taking log?",
        "choices": [
            "So that Jensen for concave log can pass inside an expectation we can sample",
            "Because q is always equal to the prior",
            "To make the KL term disappear automatically",
            "Because the decoder must be Gaussian",
        ],
        "answer": "So that Jensen for concave log can pass inside an expectation we can sample",
        "why": "Multiplying and dividing by q turns the marginal integral into an expectation under a sampler we control. Then log E[·] ≥ E[log ·] by concavity of log — that is the ELBO.",
    },
    {
        "q": "Path B says log p_θ(x) = L + KL(q || p_θ(z|x)). What does equality of L and log p require?",
        "choices": [
            "That the decoder ignore z",
            "That q equal the true posterior almost everywhere",
            "That the prior be standard normal",
            "That we use one Monte Carlo sample",
        ],
        "answer": "That q equal the true posterior almost everywhere",
        "why": "KL≥0 with equality iff the two arguments match. So the bound is tight exactly when the variational family hits the Bayes posterior.",
    },
    {
        "q": "Why does z = μ_φ(x) + σ_φ(x) ⊙ ε with ε~N(0,I) help training?",
        "choices": [
            "It removes the need for a decoder",
            "Noise is parameter-free; gradients of the ELBO flow through the affine map without a score-function estimator",
            "It forces σ=1 always",
            "It makes KL(q||p) identically zero",
        ],
        "answer": "Noise is parameter-free; gradients of the ELBO flow through the affine map without a score-function estimator",
        "why": "Reparameterization moves randomness outside φ. The loss is a differentiable function of μ,σ for fixed ε, so ordinary backprop works and variance is typically much lower than ∇ log q score-function gradients.",
    },
    {
        "q": "In the discrete toy with p(x,0)=0.3, p(x,1)=0.1, q=(1/2,1/2), which is true?",
        "choices": [
            "ELBO equals log p(x) exactly",
            "E_q[p/q]=p(x) but E_q[log(p/q)] < log p(x)",
            "The KL gap is negative",
            "q is already the true posterior",
        ],
        "answer": "E_q[p/q]=p(x) but E_q[log(p/q)] < log p(x)",
        "why": "Importance identity is exact (0.4=0.4). Jensen is strict unless p/q is constant under q; here the ratios differ, so ELBO < log p and the gap equals KL(q||posterior).",
    },
]


def build() -> dict[str, Any]:
    return {
        "id": "07-vae",
        "title": "VAEs, ELBO, reparameterization",
        "slides": [
            _slide(
                "What is this asking? (orient)",
                "".join(
                    [
                        _box(
                            "think",
                            "What is this asking?",
                            _p(
                                "We want to learn a neural decoder \\(p_\\theta(x\\mid z)\\) that explains "
                                "data \\(x\\) via a latent code \\(z\\). Maximum likelihood asks for "
                                "\\(\\log p_\\theta(x)\\), but that is an integral over \\(z\\) with no closed "
                                "form. So the real question is: what tractable surrogate can we optimize "
                                "instead, and how do we know how much likelihood we lost?"
                            )
                            + _p(
                                "This module builds the <strong>evidence lower bound</strong> (ELBO) two "
                                "ways, splits it into reconstruction minus KL, then makes the Monte Carlo "
                                "gradient cheap with the <strong>reparameterization trick</strong>. "
                                "Conditional VAEs are the same story with a label \\(u\\) written into every density."
                            ),
                        ),
                        _box(
                            "prereq",
                            "Two-hop map (why these first)",
                            _p(
                                "<strong>Hop 0:</strong> latent-variable model, ELBO, reparameterization. "
                                "<strong>Hop 1:</strong> marginal likelihood; variational posterior "
                                "\\(q_\\phi\\); diagonal-Gaussian KL. "
                                "<strong>Hop 2:</strong> Bayes posterior; Jensen for concave log; "
                                "importance-sampling rewrite of an integral; affine maps of Gaussians; "
                                "Monte Carlo gradients vs score-function estimators. "
                                "You need hop 2 because every ELBO line is one of those tools applied to "
                                "\\(p_\\theta(x,z)\\) — not a new black-box theorem."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary (preview)",
                            _p(
                                "A <em>latent variable</em> \\(z\\) is unobserved; a <em>marginal</em> "
                                "integrates it out; a <em>variational posterior</em> \\(q_\\phi(z\\mid x)\\) "
                                "is a parameterized stand-in for the true Bayes posterior; the "
                                "<em>ELBO</em> is a lower bound on \\(\\log p_\\theta(x)\\)."
                            ),
                        ),
                    ]
                ),
                sources=[L4, AEVB, VAE_TUT, GUIDE],
                videos=[V_CS236],
            ),
            _slide(
                "History: AEVB and amortized inference",
                "".join(
                    [
                        _box(
                            "think",
                            "Where did this idea show up?",
                            _p(
                                "Kingma &amp; Welling’s <cite>Auto-Encoding Variational Bayes</cite> "
                                "(ICLR 2014; local PDF in the course sources) introduced a practical "
                                "stochastic gradient estimator for variational inference with continuous "
                                "latents: the <strong>SGVB</strong> estimator "
                                "(<dfn>Stochastic Gradient Variational Bayes</dfn>) — the "
                                "reparameterized Monte Carlo gradient of the ELBO from AEVB. Around the same "
                                "time, Rezende et al. (2014) developed related stochastic backpropagation "
                                "ideas. The later Foundations &amp; Trends tutorial "
                                "(arXiv:1906.02691) expands the same algebra with amortized inference language."
                            )
                            + _p(
                                "“Amortized” means: instead of running a separate optimization to fit "
                                "\\(q\\) for every datapoint \\(x\\), share an encoder network "
                                "\\(q_\\phi(z\\mid x)\\) across the dataset. That is why a VAE feels like "
                                "an autoencoder — encode, decode — while still being a proper latent-variable "
                                "likelihood bound."
                            ),
                        ),
                        _box(
                            "intuition",
                            "How this showed up in our course",
                            _p(
                                "Lecture 4 walks Path A (Jensen) and Path B (KL identity), then "
                                "reconstruction−KL and reparameterization. Homework 2 problem 1 asks you "
                                "to repeat both proofs with a condition \\(u\\). Stanford CS236 Lecture 6 "
                                "is a parallel public presentation of the same identities."
                            ),
                        ),
                        _box(
                            "result",
                            "Takeaway",
                            _p(
                                "VAE training = maximize an ELBO with an amortized encoder and a "
                                "reparameterized Monte Carlo estimate. Primary citation: Kingma &amp; "
                                "Welling (2014); course spine: Lecture 4 + HW2."
                            ),
                        ),
                    ]
                ),
                sources=[AEVB, VAE_TUT, VAE_TUT_LOCAL, L4, CS236_L6],
                videos=[V_CS236],
            ),
            _slide(
                "Hop 1: latent-variable model and marginal likelihood",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: joint, prior, decoder, marginal",
                            _p(
                                "A <strong>latent-variable model</strong> specifies a joint "
                                "\\(p_\\theta(x,z)=p_\\theta(x\\mid z)\\,p_\\theta(z)\\). Here "
                                "\\(p_\\theta(z)\\) is the <em>prior</em> on the code, and "
                                "\\(p_\\theta(x\\mid z)\\) is the <em>decoder</em> (often a neural net "
                                "that outputs Bernoulli or Gaussian parameters for \\(x\\)). The "
                                "<strong>marginal likelihood</strong> (evidence) is "
                                "\\(p_\\theta(x)=\\int p_\\theta(x,z)\\,dz\\)."
                            ),
                        ),
                        DIAGRAM,
                        _box(
                            "example",
                            "Warm-up story (digit “3”)",
                            _p(
                                "Many images of a handwritten 3 share a hidden style code: slant, "
                                "thickness, loop size. Generation is easy: sample \\(z\\) from the prior, "
                                "decode to pixels. Learning by maximizing \\(\\sum_n\\log p_\\theta(x_n)\\) "
                                "is hard because each term hides that integral."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why the integral is the obstacle",
                            _p(
                                "<em>Why</em> can’t we just “sum over \\(z\\)”? For continuous "
                                "\\(z\\in\\mathbb{R}^d\\) and a nonlinear decoder, there is no closed form. "
                                "Even a discrete \\(z\\) with \\(2^{100}\\) codes is hopeless. So we need "
                                "a bound or an estimate that uses samples we can actually draw."
                            ),
                        ),
                        _box(
                            "whatif",
                            "Corner / what if the decoder ignores z?",
                            _p(
                                "If \\(p_\\theta(x\\mid z)=p_\\theta(x)\\), the latent is useless for "
                                "explaining \\(x\\). Bayes then forces the true posterior to equal the "
                                "prior. That pathology returns as <em>posterior collapse</em> later."
                            ),
                        ),
                    ]
                ),
                sources=[L4, GUIDE, CS236_NOTES, MURPHY],
            ),
            _slide(
                "Hop 2: Bayes posterior (why inference is hard too)",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: Bayes posterior",
                            _p(
                                "Given a joint, the <strong>posterior</strong> is "
                                "\\(p_\\theta(z\\mid x)=p_\\theta(x,z)/p_\\theta(x)\\). It answers: "
                                "“which codes are plausible after seeing this \\(x\\)?” You need the "
                                "marginal in the denominator — the same intractable integral."
                            ),
                        ),
                        _box(
                            "example",
                            "Tiny discrete Bayes",
                            _p(
                                "Take \\(z\\in\\{0,1\\}\\), \\(p(z=0)=p(z=1)=1/2\\), and suppose for a "
                                "fixed \\(x\\) the decoder gives \\(p(x\\mid 0)=0.6\\), "
                                "\\(p(x\\mid 1)=0.2\\). Then "
                                "\\(p(x)=0.5\\cdot 0.6+0.5\\cdot 0.2=0.4\\), and "
                                "\\(p(z=0\\mid x)=(0.5\\cdot 0.6)/0.4=0.75\\). Exact because the sum "
                                "had two terms. Neural decoders replace that sum by an integral."
                            ),
                        ),
                        _box(
                            "intuition",
                            "You need this because…",
                            _p(
                                "Path B of the ELBO compares a variational \\(q\\) to this true "
                                "posterior. If you never write Bayes with the marginal in the "
                                "denominator, the KL-identity rearrangement will feel like magic."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if we could sample the true posterior?",
                            _p(
                                "Then we would not need a variational family for that \\(x\\). MCMC "
                                "can target \\(p(z\\mid x)\\) in principle, but each datapoint needs "
                                "its own chain — expensive at dataset scale. Amortized \\(q_\\phi\\) "
                                "trades exactness for a single encoder pass."
                            ),
                        ),
                    ]
                ),
                sources=[L4, CS236_L6, GUIDE, SP_KL],
            ),
            _slide(
                "Hop 2: Jensen for log (local, not a black box)",
                "".join(
                    [
                        _box(
                            "think",
                            "What we need for Path A",
                            _p(
                                "Path A applies \\(\\log\\) to an expectation and pulls it inside. "
                                "That step is legal only because \\(\\log\\) is concave. We re-derive "
                                "the inequality here so the ELBO slide never says “by Jensen” without "
                                "a local reason (StatProofBook’s Jensen page is the proof pointer)."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: concave + Jensen (discrete)",
                            _p(
                                "\\(f\\) is <strong>concave</strong> on an interval if \\(f''\\le 0\\) "
                                "(when twice differentiable). For \\(f(u)=\\log u\\) on "
                                "\\((0,\\infty)\\), differentiate once to get \\(f'(u)=1/u\\), then "
                                "again: \\(f''(u)=-1/u^2&lt;0\\) everywhere on the domain — that is the "
                                "local second-derivative check, not a black-box appeal. Discrete Jensen: "
                                "if \\(w_i\\ge 0\\), \\(\\sum w_i=1\\), \\(u_i&gt;0\\), then "
                                "\\(\\sum w_i f(u_i)\\le f(\\sum w_i u_i)\\). For log: "
                                "\\(\\mathbb{E}[\\log U]\\le\\log\\mathbb{E}[U]\\)."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up numbers (two checks)",
                            _p(
                                "First: let \\(U\\in\\{1,e\\}\\) equally likely. Left: "
                                "\\(\\tfrac12\\log 1+\\tfrac12\\log e=\\tfrac12\\). Right: "
                                "\\(\\log(\\tfrac12(1+e))&gt;\\tfrac12\\). Same direction we will use "
                                "on \\(\\log\\mathbb{E}_q[p/q]\\ge\\mathbb{E}_q[\\log(p/q)]\\)."
                            )
                            + _p(
                                "Second check, closer to ELBO ratios: take "
                                "\\(U\\in\\{0.6,0.2\\}\\) with weights \\((1/2,1/2)\\). Then "
                                "\\(\\mathbb{E}[\\log U]=\\tfrac12\\log 0.6+\\tfrac12\\log 0.2"
                                "\\approx -1.049\\), while "
                                "\\(\\log\\mathbb{E}[U]=\\log 0.4\\approx -0.916\\). The gap is "
                                "strict — and these are exactly the numbers from the discrete latent "
                                "toy on the next warm-up slide."
                            ),
                        ),
                        _box(
                            "result",
                            "Equality case (when the gap vanishes)",
                            _p(
                                "For a strictly concave \\(f\\) (log is), Jensen’s inequality is "
                                "equality if and only if \\(U\\) is constant almost surely under the "
                                "weights. So if \\(p(x,z)/q(z)\\) does not depend on \\(z\\) under "
                                "\\(q\\), the log and the expectation commute and Path A becomes "
                                "tight. That is the same condition Path B will rename as "
                                "\\(q=p(z\\mid x)\\)."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if log were convex?",
                            _p(
                                "The inequality would flip and Path A would give an <em>upper</em> "
                                "bound — useless for maximizing a likelihood surrogate from below. "
                                "Concavity of log is load-bearing."
                            ),
                        ),
                    ]
                ),
                sources=[SP_JENSEN, L4, GUIDE],
            ),
            _slide(
                "Hop 2: importance-sampling identity",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: importance rewrite",
                            _p(
                                "For any density \\(q\\) that is positive wherever the integrand "
                                "needs mass,"
                                "\\["
                                "\\int f(z)\\,dz"
                                "=\\mathbb{E}_{z\\sim q}\\Big[\\frac{f(z)}{q(z)}\\Big]"
                                "\\]"
                                "when the expectation exists. <em>Why?</em> Multiply and divide by "
                                "\\(q(z)\\) inside the integral; the definition of expectation under "
                                "\\(q\\) is exactly that weighted integral."
                            ),
                        ),
                        _box(
                            "example",
                            "Worked discrete multiply-and-divide",
                            _p(
                                "Two-point latent, joints \\(p(x,0)=0.3\\), \\(p(x,1)=0.1\\), so "
                                "the marginal is the plain sum "
                                "\\(p(x)=0.3+0.1=0.4\\). Pick "
                                "\\(q=(1/2,1/2)\\). Multiply-and-divide each joint by its "
                                "\\(q\\)-mass: "
                                "\\(0.3=q(0)\\cdot(0.3/q(0))=\\tfrac12\\cdot 0.6\\) and "
                                "\\(0.1=\\tfrac12\\cdot 0.2\\). Summing those pieces is exactly "
                                "\\(\\mathbb{E}_q[p(x,z)/q(z)]="
                                "\\tfrac12\\cdot 0.6+\\tfrac12\\cdot 0.2=0.4\\). Same number as "
                                "the marginal — identity, not approximation."
                            ),
                        ),
                        _box(
                            "example",
                            "Apply to the marginal (general)",
                            _p(
                                "Set \\(f(z)=p_\\theta(x,z)\\) (\\(x\\) fixed). Then "
                                "\\(p_\\theta(x)=\\mathbb{E}_{q}[p_\\theta(x,z)/q(z)]\\). This is an "
                                "<em>identity</em>, not a bound — equality holds before we touch log."
                            ),
                        ),
                        _box(
                            "intuition",
                            "You need this because…",
                            _p(
                                "Without rewriting the marginal as an expectation under a sampler we "
                                "control, Jensen has nothing to grab. Path A is literally: importance "
                                "identity, then concave-log Jensen."
                            ),
                        ),
                        _box(
                            "whatif",
                            "Support hole — numeric counterexample",
                            _p(
                                "Same joints, but now set \\(q(0)=1\\), \\(q(1)=0\\) (a Dirac on "
                                "\\(z=0\\)). The multiply-and-divide rewrite asks for "
                                "\\(p(x,1)/q(1)=0.1/0\\) — undefined. Any Monte Carlo that only "
                                "samples from this \\(q\\) never sees \\(z=1\\), so it reports "
                                "\\(p(x)\\approx 0.3\\) and silently drops the other "
                                "\\(0.1\\) of mass. Variational families usually use full-support "
                                "Gaussians precisely so this hole cannot happen."
                            ),
                        ),
                    ]
                ),
                sources=[L4, GUIDE, CS236_NOTES, SP_JENSEN],
            ),
            _slide(
                "Warm-up: discrete latent toy (feel the gap)",
                "".join(
                    [
                        _box(
                            "think",
                            "Orient",
                            _p(
                                "Before neural nets, compute both sides of Jensen by hand on a "
                                "two-point latent. This is the same energy as the HW2 discrete check: "
                                "identity for the expectation of the ratio, strict inequality after log."
                            ),
                        ),
                        _box(
                            "example",
                            "Numbers",
                            _p(
                                "Let \\(z\\in\\{0,1\\}\\) with joints \\(p(x,0)=0.3\\), "
                                "\\(p(x,1)=0.1\\), so \\(p(x)=0.4\\). Take "
                                "\\(q=(1/2,1/2)\\). Then "
                                "\\(\\mathbb{E}_q[p(x,z)/q(z)]="
                                "\\tfrac12\\cdot(0.3/0.5)+\\tfrac12\\cdot(0.1/0.5)=0.4\\), "
                                "matching \\(p(x)\\)."
                            )
                            + _p(
                                "Now the ELBO-style average: "
                                "\\(\\mathbb{E}_q[\\log(p/q)]="
                                "\\tfrac12\\log(0.6)+\\tfrac12\\log(0.2)"
                                "\\approx -1.049\\), while "
                                "\\(\\log p(x)=\\log 0.4\\approx -0.916\\). Gap "
                                "\\(\\approx 0.133\\) nats."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why the gap is KL",
                            _p(
                                "True posterior: \\(p(z=0\\mid x)=0.3/0.4=0.75\\), "
                                "\\(p(z=1\\mid x)=0.25\\). Then "
                                "\\(\\mathrm{KL}(q\\|\\mathrm{posterior})="
                                "\\tfrac12\\log((1/2)/0.75)+\\tfrac12\\log((1/2)/0.25)"
                                "\\approx 0.133\\) — same gap. Path B will explain why that is not a coincidence."
                            ),
                        ),
                        _box(
                            "practice",
                            "Try before scrolling",
                            _p(
                                "Recompute the ELBO if \\(q=(0.75,0.25)\\) (the true posterior). "
                                "You should get ELBO \\(=\\log 0.4\\) exactly (up to rounding). "
                                "Then try a worse \\(q=(0.9,0.1)\\) and watch the gap grow — that is "
                                "Path B’s KL increasing while \\(\\log p(x)\\) stays fixed."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if the joints were equal?",
                            _p(
                                "If \\(p(x,0)=p(x,1)=0.2\\), then \\(p(x)=0.4\\) still, but the "
                                "true posterior is uniform. A uniform \\(q\\) then makes the ELBO "
                                "tight. Same marginal, different gap — the bound cares about "
                                "matching the posterior shape, not only about \\(p(x)\\)."
                            ),
                        ),
                    ]
                ),
                sources=[HW2, L4, GUIDE],
            ),
            _slide(
                "ELBO — Path A (importance + Jensen)",
                "".join(
                    [
                        _box(
                            "think",
                            "What is this asking?",
                            _p(
                                "Produce a lower bound on \\(\\log p_\\theta(x)\\) that is an expectation "
                                "under a sampler \\(q\\). Three algebra moves in words: (1) rewrite the "
                                "marginal as an expectation under \\(q\\) via the importance identity; "
                                "(2) take \\(\\log\\) of both sides; (3) pull \\(\\log\\) inside using "
                                "concave-log Jensen, which turns the identity into a lower bound."
                            ),
                        ),
                        _p(
                            "Line by line: start from "
                            "\\(p_\\theta(x)=\\mathbb{E}_{q}[p_\\theta(x,z)/q(z)]\\) (importance). "
                            "Take log of both sides — still an equality: "
                            "\\(\\log p_\\theta(x)"
                            "=\\log\\mathbb{E}_{q}[p_\\theta(x,z)/q(z)]\\). "
                            "Now apply \\(\\log\\mathbb{E}[U]\\ge\\mathbb{E}[\\log U]\\) with "
                            "\\(U=p/q\\):"
                            "\\["
                            "\\log p_\\theta(x)"
                            "=\\log\\mathbb{E}_{q}\\Big[\\frac{p_\\theta(x,z)}{q(z)}\\Big]"
                            "\\ge"
                            "\\mathbb{E}_{q}\\Big[\\log\\frac{p_\\theta(x,z)}{q(z)}\\Big]"
                            "=:\\mathcal{L}(x;\\theta,q)."
                            "\\]"
                            "The right-hand side is the <strong>evidence lower bound</strong> (ELBO)."
                        ),
                        _box(
                            "intuition",
                            "Why each move",
                            _p(
                                "<em>Why</em> average under \\(q\\)? That is the distribution we can "
                                "sample from (later: the encoder). <em>Why</em> the inequality? "
                                "\\(\\log\\mathbb{E}[U]\\ge\\mathbb{E}[\\log U]\\) from the previous "
                                "hop-2 slide — not a new theorem. <em>Why</em> call it a bound on "
                                "evidence? Evidence means \\(p_\\theta(x)\\); we lower-bounded its log."
                            ),
                        ),
                        _box(
                            "result",
                            "Equality condition + Path A vs Path B preview",
                            _p(
                                "Equality holds iff \\(p_\\theta(x,z)/q(z)\\) is constant "
                                "\\(q\\)-almost surely — equivalently, \\(q(z)=p_\\theta(z\\mid x)\\). "
                                "Path A gives you the bound by Jensen; the next slide (Path B) "
                                "diagnoses the missing gap as exactly "
                                "\\(\\mathrm{KL}(q\\| p_\\theta(z\\mid x))\\), so "
                                "\\(\\log p=\\mathcal{L}+\\mathrm{KL}\\). Same ELBO, two stories."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What you gained and lost",
                            _p(
                                "Gained: a Monte-Carlo-friendly objective "
                                "\\(\\frac1S\\sum_s\\log(p(x,z^{(s)})/q(z^{(s)}))\\). Lost: equality "
                                "with \\(\\log p\\) unless the ratio is constant under \\(q\\) "
                                "(i.e. \\(q\\) matches the posterior). That is the price of a "
                                "sampler-friendly surrogate."
                            ),
                        ),
                    ]
                ),
                sources=[L4, AEVB, VAE_TUT, SP_JENSEN, CS236_L6],
            ),
            _slide(
                "ELBO — Path B (KL identity)",
                "".join(
                    [
                        _box(
                            "think",
                            "What is this asking?",
                            _p(
                                "Diagnose the Jensen gap exactly. Expand "
                                "\\(\\mathrm{KL}(q(z)\\| p_\\theta(z\\mid x))\\) using Bayes and "
                                "rearrange — no inequality until the end."
                            ),
                        ),
                        _p(
                            "Write "
                            "\\("
                            "\\mathrm{KL}(q\\| p_\\theta(z\\mid x))"
                            "=\\mathbb{E}_q[\\log q(z)-\\log p_\\theta(x,z)+\\log p_\\theta(x)]."
                            "\\) "
                            "<em>Why</em> \\(+\\log p(x)\\)? Because "
                            "\\(\\log p(z\\mid x)=\\log p(x,z)-\\log p(x)\\). The last term does not "
                            "depend on \\(z\\), so it factors out of the expectation:"
                            "\\["
                            "\\mathrm{KL}(q\\| p_\\theta(z\\mid x))"
                            "=\\log p_\\theta(x)"
                            "-\\mathbb{E}_q\\Big[\\log\\frac{p_\\theta(x,z)}{q(z)}\\Big]."
                            "\\]"
                            "Rearrange:"
                            "\\["
                            "\\log p_\\theta(x)"
                            "=\\mathcal{L}+\\mathrm{KL}\\big(q(z)\\| p_\\theta(z\\mid x)\\big)."
                            "\\]"
                        ),
                        _box(
                            "intuition",
                            "Gap diagnosis",
                            _p(
                                "Because KL is nonnegative (previous module / StatProofBook), "
                                "\\(\\mathcal{L}\\le\\log p\\). The missing likelihood mass is exactly "
                                "that KL. Equality iff \\(q=p_\\theta(z\\mid x)\\). This matches the "
                                "discrete warm-up: gap \\(=\\) KL to the true posterior."
                            ),
                        ),
                        _box(
                            "example",
                            "Toy with fixed likelihood",
                            _p(
                                "Suppose \\(\\log p(x)=0\\) in some units and "
                                "\\(\\mathrm{KL}(q\\|\\mathrm{posterior})=0.3\\). Then "
                                "\\(\\mathcal{L}=-0.3\\). Improving \\(q\\) to drop the KL to "
                                "\\(0.05\\) raises the ELBO to \\(-0.05\\) without changing the true "
                                "likelihood — that is what fitting the encoder does when "
                                "\\(\\theta\\) is held fixed."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if someone averages under the prior instead?",
                            _p(
                                "Then you are not computing KL\\((q\\|\\mathrm{posterior})\\) and the "
                                "rearrangement fails. The order of KL arguments is load-bearing — same "
                                "asymmetry lesson as the KL module."
                            ),
                        ),
                    ]
                ),
                sources=[L4, SP_KL, VAE_TUT, CS236_L6, GUIDE],
            ),
            _slide(
                "Reconstruction minus KL",
                "".join(
                    [
                        _box(
                            "think",
                            "Orient",
                            _p(
                                "Homework and Lecture 4 rewrite the ELBO so it looks like an autoencoder "
                                "loss plus a regularizer. Start from "
                                "\\(\\mathcal{L}=\\mathbb{E}_q[\\log p(x,z)-\\log q(z)]\\) and split "
                                "\\(\\log p(x,z)=\\log p(x\\mid z)+\\log p(z)\\)."
                            ),
                        ),
                        _p(
                            "\\["
                            "\\mathcal{L}"
                            "=\\mathbb{E}_q[\\log p_\\theta(x\\mid z)]"
                            "-\\mathrm{KL}(q(z)\\| p(z))."
                            "\\]"
                            "<em>Why</em> the second term is a KL: "
                            "\\(\\mathbb{E}_q[\\log p(z)-\\log q(z)]=-\\mathrm{KL}(q\\| p)\\) by definition."
                        ),
                        _box(
                            "result",
                            "Two jobs",
                            _p(
                                "<strong>Reconstruction:</strong> make the decoder explain \\(x\\) from "
                                "sampled \\(z\\) (Bernoulli cross-entropy or Gaussian log-likelihood). "
                                "<strong>Regularization:</strong> keep \\(q\\) near the prior so ancestral "
                                "sampling \\(z\\sim p(z)\\) at test time still lands in regions the "
                                "decoder understands."
                            ),
                        ),
                        _box(
                            "watch",
                            "Posterior collapse",
                            _p(
                                "If the decoder learns to ignore \\(z\\), Bayes forces "
                                "\\(p(z\\mid x)=p(z)\\). Then a \\(q\\) that matches the prior makes "
                                "Path B’s KL gap zero — the bound is tight and useless, because "
                                "\\(z\\) carries no information about \\(x\\). Zero KL-to-prior alone "
                                "is not collapse if the decoder still uses \\(z\\); collapse is the "
                                "decoder-ignores-\\(z\\) regime."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if q matches the prior but the decoder still uses z?",
                            _p(
                                "Regularization KL is zero, yet Path B’s gap to the <em>true</em> "
                                "posterior can remain. Matching the prior is not the same as matching "
                                "the posterior."
                            ),
                        ),
                    ]
                ),
                sources=[L4, VAE_TUT, GUIDE, HW2],
            ),
            _slide(
                "Hop 1–2 bridge: diagonal Gaussian KL",
                "".join(
                    [
                        _box(
                            "think",
                            "Why this appears inside a VAE deck",
                            _p(
                                "The regularization term is often analytic: "
                                "\\(q_\\phi(z\\mid x)=\\mathcal{N}(\\mu,\\mathrm{diag}(\\sigma^2))\\), "
                                "\\(p(z)=\\mathcal{N}(0,I)\\). The KL module derived"
                                "\\["
                                "\\mathrm{KL}(q\\| p)"
                                "=\\tfrac12\\sum_j\\big(\\mu_j^2+\\sigma_j^2-1-\\log\\sigma_j^2\\big)."
                                "\\]"
                                "We recall the 1-D skeleton so ELBO code never treats this as a mystery constant."
                            ),
                        ),
                        _box(
                            "example",
                            "1-D skeleton",
                            _p(
                                "Log-densities differ by completing the square / taking "
                                "\\(\\mathbb{E}_q[z^2]=\\sigma^2+\\mu^2\\) and "
                                "\\(\\mathbb{E}_q[(z-\\mu)^2]=\\sigma^2\\). The \\(\\log(2\\pi)\\) pieces "
                                "cancel up to \\(-\\tfrac12\\log\\sigma^2\\). Result: "
                                "\\(\\tfrac12(\\mu^2+\\sigma^2-1-\\log\\sigma^2)\\)."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why each piece (VAE reading)",
                            _p(
                                "<em>Why</em> \\(\\mu^2\\)? Prior wants codes near 0. <em>Why</em> "
                                "\\(\\sigma^2-1-\\log\\sigma^2\\)? A bowl minimized at \\(\\sigma=1\\). "
                                "<em>Why</em> sum over coordinates? Product (diagonal) Gaussians make "
                                "joint KL a sum of 1-D KLs."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if σ→0?",
                            _p(
                                "Then \\(-\\log\\sigma^2\\to+\\infty\\): a spike encoder cannot look "
                                "like a wide prior, so the regularizer refuses collapse of variance to "
                                "zero without paying. What if means drift far from 0? The "
                                "\\(\\mu^2\\) terms accumulate across dimensions — high-dimensional "
                                "encoders that wander pay a large analytic KL even before reconstruction."
                            ),
                        ),
                        _box(
                            "practice",
                            "Quick numeric",
                            _p(
                                "For \\(d=1\\), \\(\\mu=0\\), \\(\\sigma^2=e\\), compute "
                                "\\(\\mathrm{KL}=\\tfrac12(e-2)\\). Compare to \\(\\sigma^2=1\\) "
                                "(must be 0). This is the same drill as the KL module’s practice slide."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, L4, HW2, SP_KL],
            ),
            _slide(
                "Reparameterization: move noise outside φ",
                "".join(
                    [
                        _box(
                            "think",
                            "What is this asking?",
                            _p(
                                "We need \\(\\nabla_\\phi\\mathbb{E}_{z\\sim q_\\phi}[f(z)]\\) for "
                                "\\(f\\) built from the decoder log-likelihood. Sampling \\(z\\) from "
                                "a density whose parameters we differentiate through is awkward unless "
                                "we rewrite the sample as a deterministic map of parameter-free noise."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: reparameterization (affine Gaussian)",
                            _p(
                                "If \\(\\varepsilon\\sim\\mathcal{N}(0,I)\\) and "
                                "\\(z=\\mu_\\phi(x)+\\sigma_\\phi(x)\\odot\\varepsilon\\), then "
                                "\\(z\\sim\\mathcal{N}(\\mu,\\mathrm{diag}(\\sigma^2))\\). The "
                                "randomness sits in \\(\\varepsilon\\); \\(\\mu,\\sigma\\) enter a "
                                "differentiable map. This is the affine-Gaussian fact from the "
                                "Gaussians module: location-scale transforms preserve Gaussianity."
                            ),
                        ),
                        _p(
                            "Then "
                            "\\("
                            "\\mathbb{E}_{z\\sim q_\\phi}[f(z)]"
                            "=\\mathbb{E}_{\\varepsilon}[f(\\mu+\\sigma\\odot\\varepsilon)],"
                            "\\) "
                            "and the gradient passes inside under standard regularity:"
                            "\\["
                            "\\nabla_\\phi\\mathbb{E}_\\varepsilon[f(\\mu_\\phi+\\sigma_\\phi\\odot\\varepsilon)]"
                            "=\\mathbb{E}_\\varepsilon\\big[\\nabla_\\phi f(\\mu_\\phi+\\sigma_\\phi\\odot\\varepsilon)\\big]."
                            "\\]"
                        ),
                        _box(
                            "example",
                            "1-D derivatives",
                            _p(
                                "\\(\\partial z/\\partial\\mu=1\\), \\(\\partial z/\\partial\\sigma=\\varepsilon\\). "
                                "Both reach the reconstruction loss through the decoder. No "
                                "\\(\\nabla_\\phi\\log q\\) term appears."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why this beat score-function gradients in homework",
                            _p(
                                "The score-function (REINFORCE) identity "
                                "\\(\\nabla_\\phi\\mathbb{E}_q[f]=\\mathbb{E}_q[f\\,\\nabla_\\phi\\log q]\\) "
                                "is valid but often high variance. Reparameterization uses the pathwise "
                                "derivative through \\(f\\) — typically much quieter for continuous "
                                "latents (Kingma &amp; Welling; Edinburgh ATML Week 2 problem 3 practices "
                                "exactly this comparison)."
                            ),
                        ),
                    ]
                ),
                sources=[L4, AEVB, HW2, EDIN_W2, GUIDE],
            ),
            _slide(
                "Hop 2: Monte Carlo gradients — what breaks",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: Monte Carlo estimate of a gradient",
                            _p(
                                "A <strong>Monte Carlo gradient</strong> replaces an expectation by a "
                                "sample mean of pathwise derivatives (reparameterized) or of "
                                "score-weighted payoffs (score function). Unbiasedness needs that you "
                                "may interchange \\(\\nabla\\) and \\(\\mathbb{E}\\)."
                            ),
                        ),
                        _box(
                            "example",
                            "Failure mode story (course guide)",
                            _p(
                                "If you naively draw \\(z\\sim q_\\phi\\) with a sampler whose "
                                "internal randomness you cannot differentiate, and then treat "
                                "\\(z\\) as a constant w.r.t. \\(\\phi\\), the reconstruction term’s "
                                "gradient w.r.t. encoder parameters vanishes incorrectly. "
                                "Reparameterization makes the dependence on \\(\\phi\\) explicit in "
                                "the graph."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if latents are discrete?",
                            _p(
                                "Affine reparameterization does not apply to categorical \\(z\\). "
                                "People use score-function estimators, continuous relaxations "
                                "(Gumbel-softmax), or other tricks. Standard Gaussian VAEs dodge this "
                                "by staying continuous."
                            ),
                        ),
                        _box(
                            "practice",
                            "Edinburgh ATML Week 2 (real problem sketch)",
                            _p(
                                "Problem 3 asks you to rewrite gradients via \\(\\varepsilon\\sim\\mathcal{N}(0,1)\\) "
                                "and compare to the score-function form for Monte Carlo friendliness. "
                                "Work the PDF — do not invent a fake contest problem; this is a real "
                                "course exercise cited in the research pack."
                            ),
                        ),
                    ]
                ),
                sources=[EDIN_W2, AEVB, L4, GUIDE],
            ),
            _slide(
                "Playground: discrete ELBO and the KL gap",
                "".join(
                    [
                        _box(
                            "think",
                            "Verify the warm-up yourself",
                            _p(
                                "CoursePlayground (Pyodide) runs in the browser. Execute the snippet: "
                                "it checks the importance identity, prints ELBO vs \\(\\log p(x)\\), "
                                "and confirms the gap equals \\(\\mathrm{KL}(q\\|\\mathrm{posterior})\\). "
                                "Then edit \\(q\\) toward \\((0.75,0.25)\\) and watch the gap shrink."
                            ),
                        ),
                        PLAYGROUND,
                        _box(
                            "whatif",
                            "What if you set a q mass to 0?",
                            _p(
                                "Dividing by \\(q(z)\\) breaks — same support warning as the "
                                "importance-identity hop. Keep positive masses for this toy."
                            ),
                        ),
                        _box(
                            "practice",
                            "Try this",
                            _p(
                                "Change joints to \\(p(x,0)=0.35\\), \\(p(x,1)=0.05\\) and recompute. "
                                "Does a uniform \\(q\\) get a larger or smaller gap than before?"
                            ),
                        ),
                    ]
                ),
                sources=[HW2, L4, GUIDE, SP_KL],
            ),
            _slide(
                "Conditional VAE: write u everywhere",
                "".join(
                    [
                        _box(
                            "think",
                            "Orient",
                            _p(
                                "A condition \\(u\\) (digit label, class, attributes) enters the prior "
                                "and/or decoder. Conceptually nothing new — careful bookkeeping. "
                                "Sohn et al. (NeurIPS 2015) popularized structured-output CVAEs; "
                                "HW2 problem 1 is the course’s unconditional ELBO with \\(u\\) inserted."
                            ),
                        ),
                        _p(
                            "\\["
                            "p_\\theta(x,z\\mid u)=p_\\theta(x\\mid z,u)\\,p_\\theta(z\\mid u),"
                            "\\qquad"
                            "q_\\phi(z\\mid x,u)\\ \\text{approximates}\\ p_\\theta(z\\mid x,u)."
                            "\\]"
                            "Path A and Path B go through unchanged with every density conditioned on "
                            "\\(u\\). Reconstruction−KL becomes "
                            "\\(\\mathbb{E}_q[\\log p(x\\mid z,u)]-\\mathrm{KL}(q(z\\mid x,u)\\| p(z\\mid u))\\)."
                        ),
                        _box(
                            "intuition",
                            "How the formula showed up",
                            _p(
                                "Lecture 4 derives the unconditional case; the homework asks you to "
                                "repeat both proofs with conditioning. If a step feels new, you "
                                "probably dropped a \\(\\mid u\\) in one factor only — asymmetric "
                                "conditioning breaks Bayes."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if u is independent of z in the prior?",
                            _p(
                                "Then \\(p(z\\mid u)=p(z)\\), but the decoder may still use "
                                "\\(u\\). That is a common design (label only in the decoder). The "
                                "ELBO algebra still holds; only the KL target simplifies."
                            ),
                        ),
                        _box(
                            "hwq",
                            "Sample from HW2, problem 1 (paraphrase)",
                            _p(
                                "Prove the conditional ELBO two ways; decompose into reconstruction "
                                "− KL; derive diagonal Gaussian KL; write the reparameterized MC "
                                "gradient. Walkthrough: HW2 theory solutions §§1.1–1.4."
                            ),
                        ),
                    ]
                ),
                sources=[L4, HW2, CVAE, GUIDE],
            ),
            _slide(
                "Harder practice: IW-ELBO (Edinburgh ATML)",
                "".join(
                    [
                        _box(
                            "think",
                            "Real advanced exercise (not fabricated)",
                            _p(
                                "The research pack found Edinburgh ATML Week 3, Problem 1 on the "
                                "<strong>importance-weighted ELBO</strong> (IW-ELBO / IWAE). Sketch: "
                                "with \\(K\\) samples from \\(q\\), form "
                                "\\(\\log\\frac1K\\sum_{k=1}^K p(x,z_k)/q(z_k)\\). As "
                                "\\(K\\to\\infty\\) this approaches \\(\\log p(x)\\); Jensen on "
                                "\\(\\log(\\mathrm{avg})\\) shows it is at least as tight as the "
                                "usual ELBO (\\(K=1\\))."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why this sits on top of Path A",
                            _p(
                                "Ordinary ELBO is Jensen on one sample’s ratio (or the expectation "
                                "of log-ratio). IW applies log to an average of several importance "
                                "weights — still Path A’s ingredients, with a tighter concave-log "
                                "application. Work the PDF for the full Gibbs/Jensen argument."
                            ),
                        ),
                        _box(
                            "practice",
                            "What to submit mentally",
                            _p(
                                "Open the Week 3 PDF, prove IW → log p as K→∞, and show IW ≥ ELBO. "
                                "Then contrast with our discrete toy: average two different "
                                "\\(p/q\\) ratios before logging and watch the bound rise."
                            ),
                        ),
                        _box(
                            "further",
                            "Further study",
                            _p(
                                "Murphy PML2 Ch.10 (VI) / Ch.21 (VAEs); CS236 VAE notes; course "
                                "guide chapter on VAEs. Next interactive module: hierarchical VAEs "
                                "(two latents)."
                            ),
                        ),
                    ]
                ),
                sources=[EDIN_W3, VAE_TUT, MURPHY, CS236_NOTES],
            ),
            _slide(
                "Applications, corners, and course bridge",
                "".join(
                    [
                        _box(
                            "result",
                            "Applications",
                            _p(
                                "<strong>Course:</strong> HW2 theory + VAE coding notebooks; Lecture 4. "
                                "<strong>Outside:</strong> representation learning, conditional image "
                                "generation (CVAE), anomaly scores via ELBO, semi-supervised variants. "
                                "Flows (next modules) replace the ELBO with exact likelihood when "
                                "invertible maps are available."
                            ),
                        ),
                        _box(
                            "whatif",
                            "Corner checklist",
                            _p(
                                "Support holes in \\(q\\); decoder ignoring \\(z\\) (collapse); "
                                "discrete latents without reparameterization; using reverse KL "
                                "accidentally in Path B; forgetting to condition both encoder and "
                                "prior on \\(u\\) in a CVAE."
                            ),
                        ),
                        _box(
                            "practice",
                            "Textbook-style check",
                            _p(
                                "Show: if \\(p(x\\mid z)=p(x)\\) and \\(q(z)=p(z)\\), then "
                                "\\(\\mathcal{L}=\\log p(x)\\). Hint: reconstruction becomes "
                                "\\(\\log p(x)\\); KL vanishes. Guide practice set B. "
                                "Then argue the converse failure: matching \\(q\\) to the prior "
                                "alone does <em>not</em> imply a tight ELBO if the true posterior "
                                "differs from the prior (decoder still uses \\(z\\))."
                            ),
                        ),
                        _box(
                            "result",
                            "Module takeaway",
                            _p(
                                "\\(\\log p=\\mathcal{L}+\\mathrm{KL}(q\\|\\mathrm{posterior})\\); "
                                "\\(\\mathcal{L}=\\mathbb{E}_q[\\log p(x\\mid z)]-\\mathrm{KL}(q\\| p)\\); "
                                "sample with \\(z=\\mu+\\sigma\\odot\\varepsilon\\). Everything else "
                                "is bookkeeping and failure modes. If you can derive Path A and Path B "
                                "on a blank page with the discrete toy as a checksum, you are ready "
                                "for HW2 problem 1’s conditional version."
                            ),
                        ),
                    ]
                ),
                sources=[L4, HW2, GUIDE, CVAE, AEVB],
                videos=[V_CS236],
            ),
            _slide(
                "Micro-quiz",
                "".join(
                    [
                        _box(
                            "think",
                            "Check yourself",
                            _p(
                                "Before clicking, sketch Path A (importance plus Jensen) and Path B "
                                "(KL to the true posterior) in one sentence each. If the discrete toy "
                                "Jensen gap is fuzzy, recompute \\(\\mathbb{E}_q[\\log(p/q)]\\) versus "
                                "\\(\\log p(x)\\) on paper once more."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up before you click",
                            _p(
                                "Quick mental check: Path A rewrites \\(\\log p(x)\\) as "
                                "\\(\\log\\mathbb{E}_q[p(x,z)/q(z)]\\) so concave \\(\\log\\) yields a "
                                "lower bound. Path B is tight exactly when \\(q\\) equals the posterior. "
                                "Reparameterization \\(z=\\mu_\\phi(x)+\\sigma_\\phi(x)\\odot\\varepsilon\\) "
                                "keeps \\(\\varepsilon\\) outside \\(\\phi\\) so backprop flows through "
                                "\\(\\mu,\\sigma\\). The discrete toy has exact importance identity but "
                                "strict Jensen unless \\(p/q\\) is constant under \\(q\\)."
                            ),
                        ),
                        _box(
                            "watch",
                            "What breaks if…",
                            _p(
                                "One item asks when equality holds in Path B. If you answer “decoder "
                                "ignores \\(z\\)” or “one MC sample,” you are mixing optimization tricks "
                                "with the KL equality condition \\(q=p(z\\mid x)\\) almost everywhere."
                            ),
                        ),
                        _box(
                            "practice",
                            "Quiz mindset",
                            _p(
                                "Four ELBO-path checks. Answer from the discrete warm-up arithmetic when "
                                "possible — several traps reuse the same \\(p(x,0)=0.3\\), \\(p(x,1)=0.1\\), "
                                "\\(q=(1/2,1/2)\\) story. Click for feedback; then rerun the playground if "
                                "Path B still slips."
                            ),
                        ),
                        f'<div data-quiz="{json.dumps(QUIZ)}"></div>',
                        _box(
                            "result",
                            "After the quiz",
                            _p(
                                "If Path B’s identity still feels slippery, recompute the discrete "
                                "warm-up’s KL gap by hand once more, then rerun the playground. Next: "
                                "hierarchical VAEs, then normalizing flows for exact likelihood."
                            ),
                        ),
                    ]
                ),
                sources=[L4, AEVB, HW2, SP_KL, SP_JENSEN],
                quiz=QUIZ,
            ),
        ],
    }


if __name__ == "__main__":
    deck = build()
    print(f"{deck['id']}: {len(deck['slides'])} slides")

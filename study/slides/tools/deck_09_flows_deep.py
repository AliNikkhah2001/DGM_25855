#!/usr/bin/env python3
"""Canonical deep-teaching deck for 09-flows (normalizing flows).

Loaded by build_decks.deck_flows(). Edit this file, then run build_decks.py.
Sources: pipeline/DGM_25855/09-flows/research.json.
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
L5 = {
    "label": "Lecture 5 Flows (local)",
    "href": "../../lectures/DGM_Presentation-5_Flow_Models.pdf",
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
REALNVP = {
    "label": "RealNVP (local)",
    "href": "./sources/papers/realnvp.pdf",
    "kind": "paper",
}
REALNVP_ARX = {
    "label": "RealNVP arXiv:1605.08803",
    "href": "https://arxiv.org/abs/1605.08803",
    "kind": "web",
}
NICE = {
    "label": "NICE (local)",
    "href": "./sources/papers/nice.pdf",
    "kind": "paper",
}
GLOW = {
    "label": "Glow (local)",
    "href": "./sources/papers/glow.pdf",
    "kind": "paper",
}
GLOW_ARX = {
    "label": "Glow arXiv:1807.03039",
    "href": "https://arxiv.org/abs/1807.03039",
    "kind": "web",
}
FLOWPP = {
    "label": "Flow++ (local)",
    "href": "./sources/papers/flowpp.pdf",
    "kind": "paper",
}
FLOWPP_ARX = {
    "label": "Flow++ arXiv:1902.00275",
    "href": "https://arxiv.org/abs/1902.00275",
    "kind": "web",
}
MAF = {
    "label": "MAF (local)",
    "href": "./sources/papers/maf.pdf",
    "kind": "paper",
}
SURVEY = {
    "label": "Papamakarios et al. NF survey (JMLR)",
    "href": "https://jmlr.org/papers/volume22/19-1028/19-1028.pdf",
    "kind": "web",
}
SP_PDF = {
    "label": "StatProofBook — PDF under invertible transform",
    "href": "https://statproofbook.github.io/P/pdf-invfct.html",
    "kind": "web",
}
SP_KL_INV = {
    "label": "StatProofBook — KL under affine transform",
    "href": "https://statproofbook.github.io/P/kl-inv.html",
    "kind": "web",
}
CS236_L7 = {
    "label": "CS236 Lecture 7 Flows (PDF)",
    "href": "https://deepgenerativemodels.github.io/assets/slides/cs236_lecture7.pdf",
    "kind": "web",
}
CS236_L8 = {
    "label": "CS236 Lecture 8 Flows continued",
    "href": "https://deepgenerativemodels.github.io/assets/slides/cs236_lecture8.pdf",
    "kind": "web",
}
MURPHY = {
    "label": "Murphy PML2 (HTML)",
    "href": "https://probml.github.io/pml-book/book2.html",
    "kind": "web",
}
V_3B1B_DET = {
    "label": "3Blue1Brown — Determinant (volume scale)",
    "href": "https://www.youtube.com/watch?v=Ip3X9LOh2dk",
    "kind": "video",
}
V_CS236 = {
    "label": "Stanford CS236 Deep Generative Models",
    "href": "https://deepgenerativemodels.github.io/",
    "kind": "video",
}

COUPLING_SVG = """<figure class="figure"><svg viewBox="0 0 460 170" xmlns="http://www.w3.org/2000/svg">
  <rect x="20" y="40" width="70" height="90" fill="#e7f0f7" stroke="#1f4e79" stroke-width="2"/>
  <text x="55" y="85" text-anchor="middle" font-size="13">h_A</text>
  <rect x="20" y="40" width="70" height="40" fill="#f6ebe7" stroke="#8d3b2e" stroke-width="2"/>
  <text x="55" y="65" text-anchor="middle" font-size="12">h_B</text>
  <text x="130" y="55" font-size="12" fill="#1d6a5a">s(h_A), t(h_A)</text>
  <path d="M95 85 C 130 85, 130 50, 160 50" fill="none" stroke="#1d6a5a" stroke-width="2"/>
  <rect x="200" y="40" width="70" height="90" fill="#e7f0f7" stroke="#1f4e79" stroke-width="2"/>
  <text x="235" y="110" text-anchor="middle" font-size="13">y_A=h_A</text>
  <rect x="200" y="40" width="70" height="40" fill="#e5f4ef" stroke="#1d6a5a" stroke-width="2"/>
  <text x="235" y="65" text-anchor="middle" font-size="11">y_B=h_B⊙e^{s}+t</text>
  <text x="320" y="80" font-size="12">J triangular</text>
  <text x="320" y="100" font-size="12">log|det|=Σ s_j(h_A)</text>
  <text x="30" y="155" font-size="11" fill="#555">Split → leave A fixed → scale/shift B → det ignores nets' internal Jacobians</text>
</svg><div class="cap">Affine coupling (RealNVP): identity on A, affine on B conditioned on A.</div></figure>"""

DEQUANT_SVG = """<figure class="figure"><svg viewBox="0 0 420 160" xmlns="http://www.w3.org/2000/svg">
  <line x1="30" y1="130" x2="390" y2="130" stroke="#1f4e79" stroke-width="2"/>
  <rect x="150" y="40" width="60" height="90" fill="#f6ebe7" stroke="#8d3b2e" stroke-width="2"/>
  <path d="M40 120 C 100 20, 180 20, 220 70 S 320 140, 380 90" fill="none" stroke="#1d6a5a" stroke-width="3"/>
  <text x="155" y="30" font-size="12" fill="#8d3b2e">P(x)=area</text>
  <text x="250" y="50" font-size="11" fill="#1d6a5a">continuous density p(x+u)</text>
</svg><div class="cap">Integer pixels own unit bins; probability is area under the density, not the corner height.</div></figure>"""

PLAYGROUND = """<pre class="playground">import math

# 2-D affine coupling toy from the guide / HW2 energy
# y1 = h1; y2 = h2 * exp(s(h1)) + t(h1)
# Example: s(h1)=h1, t(h1)=h1**2  (matches deck 2-D toy)

def forward(h1, h2):
    s = h1
    t = h1 ** 2
    y1 = h1
    y2 = h2 * math.exp(s) + t
    logdet = s  # log|det J| = s(h1) for 1-D B-block
    return y1, y2, logdet

def inverse(y1, y2):
    s = y1
    t = y1 ** 2
    h1 = y1
    h2 = (y2 - t) * math.exp(-s)
    return h1, h2

h = (1.0, 3.0)
y1, y2, ld = forward(*h)
h_back = inverse(y1, y2)
print("forward:", (y1, y2), "log|det| =", ld)
print("inverse:", h_back, "round-trip ok?", all(abs(a-b)<1e-12 for a,b in zip(h, h_back)))

# Change-of-variables check in 1-D stretch: U~Unif[0,1], Y=2U
# p_Y(y) = p_U(y/2) * |dy/du|^{-1} = 1 * (1/2) on [0,2]
print("1-D stretch density on [0,2] should be 0.5:", 1.0 / 2.0)
</pre>"""

QUIZ = [
    {
        "q": "For an invertible map y=f(u) with base density p0, which is the change-of-variables log-density?",
        "choices": [
            "log p(y) = log p0(y) + log|det J_f(y)|",
            "log p(y) = log p0(f^{-1}(y)) - log|det J_f(f^{-1}(y))|",
            "log p(y) = log p0(f(y)) - KL(f||p0)",
            "log p(y) = E_q[log p0] with no Jacobian term",
        ],
        "answer": "log p(y) = log p0(f^{-1}(y)) - log|det J_f(f^{-1}(y))|",
        "why": "Probability mass is conserved; stretching volume by |det J| thins the density. Evaluating the base at the preimage and subtracting log|det J| is the standard formula (StatProofBook / RealNVP).",
    },
    {
        "q": "In RealNVP affine coupling, why is log|det J| equal to Σ s_j(h_A) and independent of the nets' internal Jacobians?",
        "choices": [
            "Because s and t are required to be invertible networks",
            "Because the overall Jacobian is triangular: identity on A and diag(e^{s}) on B",
            "Because coupling layers are volume-preserving always",
            "Because we ignore the Jacobian in training",
        ],
        "answer": "Because the overall Jacobian is triangular: identity on A and diag(e^{s}) on B",
        "why": "Block-triangular structure makes det = product of e^{s_j}. Derivatives of s,t w.r.t. their parameters never enter that product — only the scale values do.",
    },
    {
        "q": "Why do discrete images need dequantization before a continuous flow density?",
        "choices": [
            "Flows cannot use GPUs otherwise",
            "Pixel values are integers; P(x) is the integral of a continuous density over a unit bin, not the density height at the corner",
            "Dequantization removes the need for invertibility",
            "Because Glow convolutions require binary inputs",
        ],
        "answer": "Pixel values are integers; P(x) is the integral of a continuous density over a unit bin, not the density height at the corner",
        "why": "A density on R^D does not assign probabilities to points. Each integer x owns a unit cube; Flow++ / uniform dequantization lower-bound or estimate that bin probability.",
    },
    {
        "q": "For Glow's 1×1 convolution Y_{:,i,j}=W X_{:,i,j} on an H×W map, log|det J| equals…",
        "choices": [
            "log|det W| only once",
            "HW log|det W| (and with LU, HW Σ log|s_i|)",
            "Always 0 because convolutions preserve volume",
            "H+W + log|det W|",
        ],
        "answer": "HW log|det W| (and with LU, HW Σ log|s_i|)",
        "why": "The same W applies at every spatial location; log-dets add across HW positions. LU replaces log|det W| by Σ log|s_i|.",
    },
]


def build() -> dict[str, Any]:
    return {
        "id": "09-flows",
        "title": "Normalizing flows",
        "slides": [
            _slide(
                "What is this asking? (orient)",
                "".join(
                    [
                        _box(
                            "think",
                            "What is this asking?",
                            _p(
                                "VAEs gave us a lower bound on likelihood. Flows ask a sharper "
                                "question: can we build a flexible density where \\(\\log p(y)\\) is "
                                "<em>exact</em> and trainable? The answer is yes — if every layer is "
                                "an invertible map with a tractable Jacobian determinant."
                            )
                            + _p(
                                "Plan: change of variables → why determinants measure volume → "
                                "affine coupling (RealNVP) → flow as a VAE prior → dequantization "
                                "for discrete pixels → Glow’s invertible \\(1\\times 1\\) convolution."
                            ),
                        ),
                        _box(
                            "prereq",
                            "Two-hop map (why these first)",
                            _p(
                                "<strong>Hop 0:</strong> normalizing flow via change of variables; "
                                "coupling; dequantization; Glow. "
                                "<strong>Hop 1:</strong> invertible map; triangular Jacobian; "
                                "flow prior inside a VAE. "
                                "<strong>Hop 2:</strong> determinant as volume scale; chain rule for "
                                "compositions; absolute continuity / density vs mass; VAE ELBO’s "
                                "prior role. Skip hop 2 and the Jacobian term looks like a random "
                                "penalty instead of probability conservation."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary (preview)",
                            _p(
                                "A <em>normalizing flow</em> pushes a simple base density through "
                                "invertible maps; a <em>coupling layer</em> updates one coordinate "
                                "block while leaving another fixed; <em>dequantization</em> turns "
                                "integer data into a continuous density learning problem."
                            ),
                        ),
                    ]
                ),
                sources=[L5, REALNVP, SURVEY, GUIDE],
                videos=[V_CS236],
            ),
            _slide(
                "History: NICE → RealNVP → Glow → Flow++",
                "".join(
                    [
                        _box(
                            "think",
                            "Where did this idea show up?",
                            _p(
                                "Dinh et al.’s <cite>NICE</cite> (2015) introduced additive coupling "
                                "— volume-preserving maps with identity Jacobian determinant. "
                                "<cite>RealNVP</cite> (ICLR 2017; local PDF) upgraded to affine "
                                "coupling with scale and shift, multi-scale architectures, and "
                                "exact likelihood training on images."
                            )
                            + _p(
                                "Kingma &amp; Dhariwal’s <cite>Glow</cite> (NeurIPS 2018) added "
                                "<strong>ActNorm</strong> "
                                "(<dfn>activation normalization</dfn>: a learned per-channel scale "
                                "and bias, usually data-dependently initialized so the first "
                                "minibatch has channelwise mean 0 and variance 1) and invertible "
                                "\\(1\\times 1\\) convolutions (LU parameterization). Ho et al.’s "
                                "<cite>Flow++</cite> (ICML 2019) pushed "
                                "<em>variational dequantization</em> for discrete data. "
                                "Papamakarios et al.’s JMLR survey unifies the design space "
                                "(coupling, autoregressive, residual)."
                            ),
                        ),
                        _box(
                            "intuition",
                            "How this showed up in our course",
                            _p(
                                "Lecture 5 covers change of variables, RealNVP, and MAF. HW2 "
                                "problems 3–5 drill flow priors, coupling inverses, dequantization, "
                                "and Glow log-dets. CS236 Lectures 7–8 are a parallel public spine."
                            ),
                        ),
                        _box(
                            "result",
                            "Takeaway",
                            _p(
                                "Flows buy exact likelihood by restricting architectures to "
                                "invertible, cheap-determinant maps. Course citations live in "
                                "\\(study/slides/sources/papers/\\)."
                            ),
                        ),
                    ]
                ),
                sources=[NICE, REALNVP, GLOW, FLOWPP, SURVEY, L5],
            ),
            _slide(
                "Hop 2: determinant as volume scale",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: Jacobian determinant",
                            _p(
                                "For a differentiable map \\(f:\\mathbb{R}^D\\to\\mathbb{R}^D\\), the "
                                "<strong>Jacobian</strong> \\(J_f(u)\\) is the matrix of partial "
                                "derivatives. Its determinant’s absolute value "
                                "\\(|\\det J_f(u)|\\) is the local volume scaling factor: how much "
                                "a tiny parallelepiped at \\(u\\) is stretched."
                            ),
                        ),
                        _box(
                            "example",
                            "2-D warm-up (axis scale + shear)",
                            _p(
                                "Axis-aligned: \\(f(u_1,u_2)=(2u_1,3u_2)\\) has "
                                "\\(J=\\mathrm{diag}(2,3)\\), \\(|\\det J|=6\\). A unit square of "
                                "area 1 becomes a rectangle of area 6. Densities must compensate: "
                                "height drops by \\(1/6\\) so probability mass is unchanged."
                            )
                            + _p(
                                "Shear: \\(g(u_1,u_2)=(u_1+2u_2,u_2)\\) has "
                                "\\(J=\\begin{pmatrix}1&amp;2\\\\0&amp;1\\end{pmatrix}\\), so "
                                "\\(\\det J=1\\). Area is preserved even though the square becomes "
                                "a parallelogram — volume scale is 1, not “shape unchanged.” A "
                                "rotation by any angle likewise has \\(|\\det J|=1\\): orientation "
                                "can flip or turn, but absolute volume factor stays one."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Bridge to −log|det J| in change of variables",
                            _p(
                                "If a tiny region’s volume multiplies by \\(|\\det J|\\), density "
                                "height must divide by the same factor to keep mass fixed. In log "
                                "space that compensation is exactly the "
                                "\\(-\\log|\\det J_f(u)|\\) term in "
                                "\\(\\log p_Y(y)=\\log p_U(u)-\\log|\\det J_f(u)|\\) with "
                                "\\(u=f^{-1}(y)\\). Without volume intuition, students treat that "
                                "term as an arbitrary regularizer rather than mass conservation."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if det J = 0 at a point?",
                            _p(
                                "The map is not locally invertible there; volume collapses to a "
                                "lower-dimensional set and a density on \\(\\mathbb{R}^D\\) cannot "
                                "be defined via the usual formula. Flow layers are designed to keep "
                                "\\(|\\det J|&gt;0\\) everywhere (e.g. \\(\\exp(s)\\) scales)."
                            ),
                        ),
                    ]
                ),
                sources=[SP_PDF, L5, GUIDE, V_3B1B_DET],
                videos=[V_3B1B_DET],
            ),
            _slide(
                "Video: determinants as volume (3Blue1Brown)",
                "".join(
                    [
                        _box(
                            "think",
                            "Visual hop-2",
                            _p(
                                "Grant Sanderson’s determinant video is the geometric warm-up for "
                                "\\(|\\det J|\\) in flows: linear maps scale area/volume by the "
                                "absolute determinant. Watch with the flow formula in mind — the "
                                "log-det term is log of that scale factor."
                            ),
                        ),
                        """<figure class="media">
<iframe width="100%" height="360" src="https://www.youtube.com/embed/Ip3X9LOh2dk" title="3Blue1Brown: Determinant" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>
<div class="cap">3Blue1Brown — Determinant as scaling factor (youtube.com/watch?v=Ip3X9LOh2dk). Research pack media_found.</div>
</figure>""",
                        _box(
                            "intuition",
                            "Bridge back to densities",
                            _p(
                                "If a region’s volume multiplies by \\(|\\det J|\\), density height "
                                "divides by the same factor. In log space that is "
                                "\\(-\\log|\\det J|\\). Nonlinear flows use the <em>local</em> "
                                "linearization \\(J_f(u)\\) at each point."
                            ),
                        ),
                        _box(
                            "further",
                            "Further",
                            _p(
                                "StatProofBook “PDF under invertible transform” derives the same "
                                "fact via the CDF route — useful if you prefer analysis to geometry."
                            ),
                        ),
                    ]
                ),
                sources=[V_3B1B_DET, SP_PDF, L5],
                videos=[V_3B1B_DET],
            ),
            _slide(
                "Hop 2: density vs mass and absolute continuity",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: density vs probability mass",
                            _p(
                                "A continuous <strong>density</strong> \\(p(y)\\) is not a "
                                "probability; probabilities are integrals of \\(p\\) over sets. A "
                                "<strong>pmf</strong> assigns probabilities to discrete atoms. "
                                "Flows output densities on \\(\\mathbb{R}^D\\). Digital images are "
                                "integer vectors — discrete — so connecting them needs "
                                "dequantization (later)."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: absolute continuity (flow reading)",
                            _p(
                                "A <strong>diffeomorphism</strong> is a smooth map with a smooth "
                                "inverse (continuously differentiable both ways). The pushforward "
                                "of a base measure through \\(f\\) has a density w.r.t. Lebesgue "
                                "measure when \\(f\\) is such a diffeomorphism on the support we "
                                "care about. Informally: no collapsing dimensions, so probability "
                                "stays spread on full-dimensional volume. That is why invertibility "
                                "+ nonzero Jacobian matter."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up contrast",
                            _p(
                                "Uniform on \\(\\{0,1,2\\}\\) is a pmf. Uniform density on "
                                "\\([0,1]\\) has height 1 but "
                                "\\(P(\\{0.3\\})=0\\). Evaluating a flow density at an integer "
                                "pixel corner is not the pixel’s probability."
                            ),
                        ),
                        _box(
                            "intuition",
                            "You need this because…",
                            _p(
                                "Dequantization and “exact likelihood on images” only make sense "
                                "once density≠mass is clear. Students who treat \\(p(x)\\) at an "
                                "integer as \\(P(X=x)\\) get confused by Flow++."
                            ),
                        ),
                    ]
                ),
                sources=[L5, FLOWPP, GUIDE, SP_PDF],
            ),
            _slide(
                "Warm-up: stretch on the line",
                "".join(
                    [
                        _box(
                            "think",
                            "Orient",
                            _p(
                                "Before \\(D\\)-dimensional Jacobians, watch probability conserve "
                                "in 1-D. This is the course guide’s stretch example and the "
                                "calculus module’s change-of-variables seed."
                            ),
                        ),
                        _box(
                            "example",
                            "Uniform stretch",
                            _p(
                                "Let \\(U\\sim\\mathrm{Uniform}[0,1]\\), \\(Y=2U\\) on "
                                "\\([0,2]\\). Then \\(\\mathbb{P}(Y\\in[0,1])=\\mathbb{P}(U\\in[0,1/2])=1/2\\). "
                                "So the density of \\(Y\\) cannot stay at height 1:"
                                "\\["
                                "p_Y(y)=p_U(u)\\,\\bigl|du/dy\\bigr|=1\\cdot\\tfrac12=\\tfrac12,"
                                "\\quad y\\in[0,2]."
                                "\\]"
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why absolute value",
                            _p(
                                "<em>Why</em> \\(|du/dy|\\)? Orientation reversal (e.g. "
                                "\\(Y=-2U\\)) still stretches lengths by 2; probability cares "
                                "about volume, not signed orientation. In \\(D\\) dimensions the "
                                "factor becomes \\(|\\det J|^{-1}\\)."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if the map is not monotone?",
                            _p(
                                "In 1-D you sum contributions from all preimages. Flows stick to "
                                "globally invertible layers so there is a single preimage and a "
                                "clean formula."
                            ),
                        ),
                        _box(
                            "practice",
                            "Quick check",
                            _p(
                                "If \\(Y=3U+1\\) with \\(U\\sim\\mathrm{Unif}[0,1]\\), what is "
                                "\\(p_Y\\) on the support? (Height \\(1/3\\) on \\([1,4]\\).) "
                                "Also write the log-density: \\(\\log p_Y(y)=\\log 1-\\log 3=-\\log 3\\) "
                                "on that interval — same pattern as "
                                "\\(\\log p_0(f^{-1})-\\log|det J|\\) with constant Jacobian."
                            ),
                        ),
                        _box(
                            "result",
                            "Bridge to D dimensions",
                            _p(
                                "Replace the scalar \\(|du/dy|\\) by \\(|\\det J_f|^{-1}\\). Every "
                                "later slide (coupling, Glow, dequantization) is this conservation "
                                "law plus an architecture that makes \\(\\det J\\) cheap."
                            ),
                        ),
                    ]
                ),
                sources=[L5, GUIDE, SP_PDF],
            ),
            _slide(
                "Change of variables as a generative model",
                "".join(
                    [
                        _box(
                            "think",
                            "What is this asking?",
                            _p(
                                "Turn the 1-D stretch into a training objective. Pick a base "
                                "\\(p_0\\) (usually \\(\\mathcal{N}(0,I)\\)) and a bijection "
                                "\\(y=f(u)\\). The density of \\(y\\) is fully determined."
                            ),
                        ),
                        _p(
                            "With \\(u=f^{-1}(y)\\),"
                            "\\["
                            "\\log p(y)"
                            "=\\log p_0\\big(f^{-1}(y)\\big)"
                            "-\\log\\big|\\det J_f\\big(f^{-1}(y)\\big)\\big|."
                            "\\]"
                            "Stack maps \\(f=f_K\\circ\\cdots\\circ f_1\\). Log-dets add by the "
                            "chain rule for Jacobians of compositions "
                            "(hop 2): "
                            "\\(\\log|\\det J_f|=\\sum_k\\log|\\det J_{f_k}|\\) at the appropriate "
                            "intermediate points."
                        ),
                        _box(
                            "example",
                            "Warm-up numbers plugged into CoV",
                            _p(
                                "Take 1-D again: base \\(p_0=\\mathcal{N}(0,1)\\), map "
                                "\\(y=2u\\) so \\(u=y/2\\) and \\(|\\mathrm{d}y/\\mathrm{d}u|=2\\). "
                                "Then "
                                "\\(\\log p(y)=\\log p_0(y/2)-\\log 2\\). "
                                "<em>Why subtract \\(\\log 2\\)?</em> Stretching doubles "
                                "lengths, so probability mass spreads thinner — density must "
                                "drop by the same factor. If a layer <em>reversed orientation</em> "
                                "(e.g. \\(y=-2u\\)), the absolute value still contributes "
                                "\\(+\\log 2\\); the sign of the Jacobian never appears once we "
                                "take \\(|\\det|\\)."
                            ),
                        ),
                        _box(
                            "intuition",
                            "No ELBO",
                            _p(
                                "If every layer is invertible with a tractable determinant, this "
                                "\\(\\log p(y)\\) is exact. Training maximizes the average log "
                                "density on data — volume correction included. That is the survey "
                                "formula \\(p_x(x)=p_u(T^{-1}(x))\\,|\\det J_{T^{-1}}|\\)."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: tractable Jacobian",
                            _p(
                                "“Tractable” means computing \\(\\log|\\det J|\\) is cheap "
                                "(ideally \\(O(D)\\)), not a generic \\(O(D^3)\\) determinant. "
                                "Coupling and autoregressive designs force triangular structure."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if we used a generic neural net?",
                            _p(
                                "It is typically not invertible, and even if you force "
                                "invertibility, \\(\\det J\\) is expensive. Flows spend capacity "
                                "on architectures where the determinant is closed form."
                            ),
                        ),
                    ]
                ),
                sources=[L5, SURVEY, SP_PDF, CS236_L7, GUIDE],
            ),
            _slide(
                "Hop 2: chain rule for composed flows",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: Jacobian of a composition",
                            _p(
                                "If \\(f=f_2\\circ f_1\\), then "
                                "\\(J_f(u)=J_{f_2}(f_1(u))\\,J_{f_1}(u)\\). Taking determinants, "
                                "\\(\\det J_f=(\\det J_{f_2})(\\det J_{f_1})\\), so logs add. "
                                "This is ordinary multivariable calculus — the reason deep flows "
                                "can sum per-layer log-dets."
                            ),
                        ),
                        _box(
                            "example",
                            "Two stretches",
                            _p(
                                "\\(f_1(u)=2u\\), \\(f_2(v)=3v\\) on \\(\\mathbb{R}\\). Composition "
                                "multiplies by 6; \\(\\log|det|=\\log 2+\\log 3\\). Same bookkeeping "
                                "in \\(D\\) dimensions with matrices."
                            ),
                        ),
                        _box(
                            "intuition",
                            "You need this because…",
                            _p(
                                "Implementations accumulate \\(\\texttt{logdet} += \\texttt{layer.logdet}\\). "
                                "That line is the chain rule, not a new generative-model axiom."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if a middle layer is not invertible?",
                            _p(
                                "The composition loses a global inverse; you cannot evaluate "
                                "\\(f^{-1}(y)\\) or train with the exact formula. Each layer must "
                                "earn its place in the sum. Numerically, people also store "
                                "intermediate activations for the reverse pass — same chain-rule "
                                "bookkeeping as backprop, but for densities."
                            ),
                        ),
                        _box(
                            "practice",
                            "Add three log-dets",
                            _p(
                                "Suppose three layers contribute \\(\\log|det|\\) values "
                                "\\(0.2\\), \\(-0.5\\), \\(1.1\\). Total correction is "
                                "\\(0.8\\). The base log-density is evaluated only at the deepest "
                                "preimage \\(f^{-1}(y)\\), not once per layer."
                            ),
                        ),
                    ]
                ),
                sources=[L5, SURVEY, CS236_L7, GUIDE],
            ),
            _slide(
                "Affine coupling (RealNVP)",
                "".join(
                    [
                        _box(
                            "think",
                            "Design idea",
                            _p(
                                "Split coordinates \\(h=(h_A,h_B)\\). Leave \\(h_A\\) untouched. "
                                "Predict scale and shift for \\(h_B\\) with nets that see only "
                                "\\(h_A\\). RealNVP:"
                            ),
                        ),
                        _p(
                            "\\["
                            "y_A=h_A,"
                            "\\qquad"
                            "y_B=h_B\\odot\\exp\\big(s(h_A)\\big)+t(h_A)."
                            "\\]"
                        ),
                        COUPLING_SVG,
                        _box(
                            "result",
                            "Why the Jacobian is easy",
                            _p(
                                "Order coordinates \\((A,B)\\). The Jacobian is block-triangular:"
                                "\\["
                                "J=\\begin{pmatrix}I&0\\\\ \\ast&\\mathrm{diag}(e^{s(h_A)})\\end{pmatrix},"
                                "\\quad"
                                "\\log|\\det J|=\\sum_j s_j(h_A)."
                                "\\]"
                                "Internal Jacobians of \\(s,t\\) never appear. The nets need not "
                                "be invertible as functions — only the overall map on "
                                "\\((h_A,h_B)\\) must be."
                            ),
                        ),
                        _box(
                            "example",
                            "2-D toy (guide / HW2)",
                            _p(
                                "\\(y_1=h_1\\), \\(y_2=h_2 e^{h_1}+h_1^2\\). Inverse: "
                                "\\(h_1=y_1\\), \\(h_2=(y_2-y_1^2)e^{-y_1}\\). Forward log-det "
                                "\\(=h_1\\). NICE is the special case \\(s\\equiv 0\\) (additive "
                                "coupling, \\(\\det J=1\\))."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if we never permute which half is updated?",
                            _p(
                                "Then \\(h_A\\) is never transformed. Alternating masks / "
                                "permutations between couplings let every coordinate be updated "
                                "across depth."
                            ),
                        ),
                    ]
                ),
                sources=[REALNVP, REALNVP_ARX, NICE, L5, HW2, GUIDE],
            ),
            _slide(
                "Playground: coupling forward, inverse, log-det",
                "".join(
                    [
                        _box(
                            "think",
                            "Run the 2-D toy",
                            _p(
                                "CoursePlayground executes the coupling from the previous slide: "
                                "forward, inverse round-trip, and log-det. Then compare with the "
                                "1-D stretch density factor. Edit \\(s\\) / \\(t\\) and confirm the "
                                "inverse formula still undoes the map."
                            ),
                        ),
                        PLAYGROUND,
                        _box(
                            "practice",
                            "Try this",
                            _p(
                                "Set \\(s=\\log 2\\) (constant) and \\(t(h_1)=h_1\\) as in the "
                                "guide practice box. Forward-map \\((1,3)\\) — you should get "
                                "\\((1,7)\\) and log-det \\(\\log 2\\)."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if exp(s) underflows?",
                            _p(
                                "Very negative scales squash \\(h_B\\) and can hurt optimization; "
                                "RealNVP initializes scales carefully. Numerically, always invert "
                                "with \\(\\exp(-s)\\) rather than dividing by a computed "
                                "\\(\\exp(s)\\) that might overflow."
                            ),
                        ),
                    ]
                ),
                sources=[HW2, GUIDE, REALNVP, L5],
            ),
            _slide(
                "Flow prior inside a VAE",
                "".join(
                    [
                        _box(
                            "think",
                            "Orient (hop 1 ↔ VAE module)",
                            _p(
                                "Keep the decoder \\(p_\\theta(x\\mid z)\\), but let the prior on "
                                "\\(z\\) be a flow pushforward of \\(\\mathcal{N}(0,I)\\). The ELBO "
                                "is still reconstruction minus KL; only \\(\\log p(z)\\) changes "
                                "via change of variables."
                            ),
                        ),
                        _p(
                            "\\["
                            "\\log p_\\psi(z)"
                            "=\\log p_0(f^{-1}(z))"
                            "-\\log|\\det J_f(f^{-1}(z))|."
                            "\\]"
                        ),
                        _box(
                            "intuition",
                            "Equivalence in base space",
                            _p(
                                "Define \\(\\tilde p(x\\mid u)=p(x\\mid f(u))\\). Integrating "
                                "\\(u\\sim p_0\\) matches integrating \\(z\\sim p_\\psi\\). With "
                                "matched variational families, KL\\((q\\| p_\\psi)\\) equals a KL "
                                "in \\(u\\)-space — StatProofBook’s KL-under-affine-transform page "
                                "is the linear special case of “Jacobians cancel in KL.”"
                            ),
                        ),
                        _box(
                            "watch",
                            "Diagonal-Gaussian trap (HW2 §3.2)",
                            _p(
                                "Restrict both variational families to diagonal Gaussians. A shear "
                                "\\(f(u_1,u_2)=(u_1,u_2+u_1^2)\\) has \\(\\det J=1\\), but the "
                                "induced density in \\(u\\)-space is not diagonal-Gaussian. "
                                "Optimizing diagonal \\(q\\) in \\(z\\)-space vs \\(u\\)-space are "
                                "<em>different</em> problems even though the generative models match. "
                                "That counterexample is Homework 2 — work the walkthrough."
                            ),
                        ),
                        _box(
                            "hwq",
                            "Sample from HW2 problem 3 (paraphrase)",
                            _p(
                                "Rewrite the ELBO with a flow prior; then prove equivalence vs "
                                "nonequivalence under diagonal \\(q\\)."
                            ),
                        ),
                    ]
                ),
                sources=[L4, L5, HW2, GUIDE, SP_KL_INV, SURVEY],
            ),
            _slide(
                "Dequantization for discrete data",
                "".join(
                    [
                        _box(
                            "think",
                            "The problem in one picture",
                            _p(
                                "A flow outputs a continuous density. A digital image is "
                                "\\(x\\in\\mathbb{Z}^D\\). The integer \\(x\\) owns the unit cube "
                                "\\(B_x=x+[0,1)^D\\). The probability is the <em>area</em> of the "
                                "density over that cube:"
                            ),
                        ),
                        DEQUANT_SVG,
                        _p(
                            "\\["
                            "P_\\theta(x)=\\int_{[0,1)^D}p_\\theta(x+u)\\,du."
                            "\\]"
                        ),
                        _box(
                            "intuition",
                            "Why another Jensen / IS bound",
                            _p(
                                "Uniform dequantization samples \\(u\\sim\\mathrm{Unif}[0,1)^D\\) "
                                "and uses "
                                "\\(\\log P_\\theta(x)\\ge\\mathbb{E}[\\log p_\\theta(x+u)]\\) "
                                "(up to the uniform density factor). More generally,"
                                "\\["
                                "\\log P_\\theta(x)"
                                "\\ge"
                                "\\mathbb{E}_{q(u\\mid x)}\\Big[\\log\\frac{p_\\theta(x+u)}{q(u\\mid x)}\\Big]."
                                "\\]"
                                "Flow++ learns \\(q\\) (variational dequantization) because uniform "
                                "\\(q\\) is tight only when the density is flat on the bin."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if dequantization noise is uniform but density is tilted?",
                            _p(
                                "The bound is strict — not tight. Optimal \\(q\\) tracks the density "
                                "shape inside the bin (Flow++)."
                            ),
                        ),
                        _box(
                            "practice",
                            "HW2 flavor",
                            _p(
                                "Write the dequantization lower bound carefully with the "
                                "\\(q(u\\mid x)\\) denominator — missing it is a common algebra slip."
                            ),
                        ),
                    ]
                ),
                sources=[FLOWPP, FLOWPP_ARX, L5, HW2, GUIDE],
            ),
            _slide(
                "Glow: invertible 1×1 convolution + LU",
                "".join(
                    [
                        _box(
                            "think",
                            "Orient",
                            _p(
                                "Between coupling layers, Glow mixes channels with an invertible "
                                "\\(1\\times 1\\) convolution — a learned permutation/mixing of "
                                "channel axes at every spatial location. Glow’s stack also uses "
                                "<strong>ActNorm</strong> (activation normalization): a learned "
                                "per-channel scale and bias with data-dependent init, sitting where "
                                "batch-norm would sit but remaining invertible as an affine map."
                            ),
                        ),
                        _p(
                            "\\["
                            "Y_{:,i,j}=W X_{:,i,j},"
                            "\\qquad"
                            "\\log|\\det J|=HW\\log|\\det W|."
                            "\\]"
                            "<em>Why</em> the factor \\(HW\\)? The same \\(W\\) applies at each of "
                            "\\(H\\times W\\) spatial sites; log-determinants add. Factor "
                            "\\(W=PLU\\): \\(P\\) is a permutation matrix (\\(|\\det P|=1\\)), "
                            "\\(L\\) is unit lower-triangular (ones on the diagonal, so "
                            "\\(\\det L=1\\)), and \\(U\\) is upper-triangular whose diagonal "
                            "entries \\(s_i\\) carry the whole determinant. Thus "
                            "\\(\\log|\\det W|=\\sum_i\\log|s_i|\\), and "
                            "\\(\\log|\\det J|=HW\\sum_i\\log|s_i|\\)."
                        ),
                        _box(
                            "example",
                            "Tiny C=2 channel numeric",
                            _p(
                                "Take \\(H=W=1\\) (one spatial site) and "
                                "\\(W=\\begin{pmatrix}2&amp;1\\\\0&amp;3\\end{pmatrix}\\) "
                                "(already upper-triangular, so \\(P=L=I\\), "
                                "\\(s=(2,3)\\)). Then "
                                "\\(\\log|\\det W|=\\log 2+\\log 3=\\log 6\\), and with "
                                "\\(HW=1\\) the layer log-det is just \\(\\log 6\\). If instead "
                                "the feature map were \\(2\\times 2\\) "
                                "(\\(\\mathrm{HW}=4\\)), the same \\(W\\) would contribute "
                                "\\(4\\log 6\\) — four identical channel mixes, four additive "
                                "copies of the volume factor."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Course bridge",
                            _p(
                                "Same volume story as the linear-algebra module’s determinant. "
                                "HW2 §5 asks for the spatial factor and the LU reduction. NICE’s "
                                "fixed permutations are the discrete ancestor of learned "
                                "\\(1\\times 1\\) mixes."
                            ),
                        ),
                        _box(
                            "example",
                            "Permutation special case",
                            _p(
                                "If \\(W\\) is a permutation matrix, \\(|\\det W|=1\\), so "
                                "log-det is 0 even after multiplying by \\(HW\\). Channel order "
                                "changes; volume does not."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if W is not invertible?",
                            _p(
                                "Then the layer is not a flow layer. Glow parameterizes \\(W\\) to "
                                "stay invertible (LU with nonzero diagonal \\(s_i\\))."
                            ),
                        ),
                    ]
                ),
                sources=[GLOW, GLOW_ARX, L5, HW2, GUIDE],
            ),
            _slide(
                "MAF sketch + applications",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: masked autoregressive flow",
                            _p(
                                "An autoregressive map "
                                "\\(y_d=\\mu_d(y_{&lt;d})+\\sigma_d(y_{&lt;d})\\varepsilon_d\\) "
                                "is triangular; "
                                "\\(\\log|\\det J|=\\sum_d\\log\\sigma_d\\). MADE masks evaluate "
                                "all \\(\\mu_d,\\sigma_d\\) in one pass (Papamakarios et al., MAF, "
                                "NeurIPS 2017; local PDF). Likelihood is parallel; sampling is "
                                "sequential. Inverse autoregressive flows (IAF) swap the costs."
                            ),
                        ),
                        _box(
                            "result",
                            "Applications",
                            _p(
                                "<strong>Course:</strong> exact likelihood models; flow priors in "
                                "VAEs; HW2 theory 3–5; flow notebooks. "
                                "<strong>Outside:</strong> density estimation on tabular data, "
                                "lossless compression research, expressive Bayesian priors, "
                                "components inside modern hybrid generative systems."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Contrast with VAEs",
                            _p(
                                "VAEs: flexible decoder, approximate posterior, ELBO gap. Flows: "
                                "restricted invertible decoder-from-base, exact \\(\\log p\\), no "
                                "encoder required for likelihood (an encoder may still help other "
                                "tasks)."
                            ),
                        ),
                        _box(
                            "further",
                            "Further study",
                            _p(
                                "JMLR survey; Murphy PML2 Ch.23; CS236 Lectures 7–8; course guide "
                                "chapter Normalizing flows. Research pack left hard_problems empty "
                                "for olympiad items — use HW2, not invented contests."
                            ),
                        ),
                    ]
                ),
                sources=[MAF, SURVEY, MURPHY, CS236_L8, L5],
            ),
            _slide(
                "Corners, practice, homework bridge",
                "".join(
                    [
                        _box(
                            "whatif",
                            "Corner checklist",
                            _p(
                                "Non-invertible layer; \\(\\det J=0\\); forgetting "
                                "\\(HW\\) in Glow; treating density height as pixel probability; "
                                "assuming diagonal-Gaussian variational equivalence after a "
                                "nonlinear flow prior; never alternating coupling masks."
                            ),
                        ),
                        _box(
                            "practice",
                            "Textbook-style",
                            _p(
                                "A \\(1\\times 1\\) convolution uses a permutation \\(W\\) on a "
                                "\\(3\\times 4\\) map with 2 channels. What is "
                                "\\(\\log|\\det J|\\)? Hint: \\(|\\det W|=1\\Rightarrow\\) log-det "
                                "0 after multiplying by \\(HW=12\\). Guide practice E."
                            ),
                        ),
                        _box(
                            "hwq",
                            "Sample from HW2, problems 3–5 (paraphrase)",
                            _p(
                                "Flow-prior ELBO; shear equivalence counterexample; coupling "
                                "inverse + log-det; dequantization bound; Glow log-det with LU. "
                                "Walkthrough: HW2 theory; guide ch. Normalizing flows."
                            ),
                        ),
                        _box(
                            "result",
                            "Module takeaway",
                            _p(
                                "\\(\\log p(y)=\\log p_0(f^{-1}(y))-\\log|\\det J_f|\\); coupling "
                                "makes \\(\\log|\\det|\\) a sum of scales; discrete data need "
                                "dequantization; Glow multiplies channel log-det by "
                                "\\(HW\\). If you can invert a 2-D coupling by hand and explain "
                                "why \\(s,t\\) Jacobians never enter the det, you are ready for "
                                "HW2 problems 4–5."
                            ),
                        ),
                        _box(
                            "further",
                            "Next",
                            _p(
                                "Homework bridge module maps every HW1/HW2 theory part to a slide "
                                "cluster. Keep RealNVP / Glow / Flow++ PDFs open while coding the "
                                "flow notebook."
                            ),
                        ),
                    ]
                ),
                sources=[HW2, GUIDE, L5, GLOW, FLOWPP, REALNVP],
            ),
            _slide(
                "Micro-quiz",
                "".join(
                    [
                        _box(
                            "think",
                            "Check yourself",
                            _p(
                                "Before clicking, write the change-of-variables log-density once from "
                                "memory. If coupling log-dets still feel mystical, redraw the "
                                "block-triangular Jacobian — identity on \\(A\\), "
                                "\\(\\mathrm{diag}(e^{s})\\) on \\(B\\)."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up before you click",
                            _p(
                                "Quick mental check: \\(\\log p(y)=\\log p_0(f^{-1}(y))-"
                                "\\log|\\det J_f(f^{-1}(y))|\\). RealNVP coupling makes "
                                "\\(\\log|\\det J|=\\sum s_j(h_A)\\) independent of internal net "
                                "Jacobians. Discrete pixels need bin probabilities — dequantization "
                                "links integers to a continuous flow density. Glow multiplies "
                                "\\(\\log|\\det W|\\) by \\(HW\\) spatial sites."
                            ),
                        ),
                        _box(
                            "watch",
                            "What breaks if…",
                            _p(
                                "One item targets pixel integers without dequantization: evaluating a "
                                "continuous density at a corner point is not the same as assigning "
                                "probability mass to the unit bin that owns that pixel value."
                            ),
                        ),
                        _box(
                            "practice",
                            "Quiz mindset",
                            _p(
                                "Four items on change-of-variables, coupling structure, dequantization, "
                                "and Glow scaling. Keep the 1-D stretch cartoon in mind — high-D traps "
                                "only add products of singular values across space."
                            ),
                        ),
                        f'<div data-quiz="{json.dumps(QUIZ)}"></div>',
                        _box(
                            "result",
                            "After the quiz",
                            _p(
                                "If volume scaling is still fuzzy, rewatch the 3Blue1Brown "
                                "determinant clip and redo the 1-D stretch. Next module: homework "
                                "bridge — map every HW1/HW2 theory part to a slide cluster."
                            ),
                        ),
                    ]
                ),
                sources=[L5, REALNVP, FLOWPP, GLOW, SP_PDF, V_3B1B_DET],
                quiz=QUIZ,
            ),
        ],
    }


if __name__ == "__main__":
    deck = build()
    print(f"{deck['id']}: {len(deck['slides'])} slides")

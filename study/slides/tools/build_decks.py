#!/usr/bin/env python3
"""Generate interactive slide decks for the DGM teaching session.

Edit this file to add modules/slides, then run:
  python3 study/slides/tools/build_decks.py
from the course root (or any cwd; paths are absolute to this file).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECKS = ROOT / "decks"


def box(kind: str, title: str, *parts: str) -> str:
    body = "".join(
        part if part.startswith("<") or part.startswith("\\[") else f"<p>{part}</p>"
        for part in parts
    )
    return (
        f'<aside class="box {kind}"><p class="box-title">{title}</p>'
        f"{body}</aside>"
    )


def p(*parts: str) -> str:
    return "".join(
        part if part.startswith("<") or part.startswith("\\[") else f"<p>{part}</p>"
        for part in parts
    )


def ul(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


def ol(items: list[str]) -> str:
    return "<ol>" + "".join(f"<li>{item}</li>" for item in items) + "</ol>"


def fig(svg: str, cap: str) -> str:
    return f'<figure class="figure">{svg}<div class="cap">{cap}</div></figure>'


def slide(title: str, html: str, sources=None, videos=None) -> dict:
    return {
        "title": title,
        "html": html,
        "sources": sources or [],
        "videos": videos or [],
    }


L2 = {"label": "Lecture 2 Foundation (local)", "href": "../../lectures/DGM_Presentation-2_Foundation.pdf", "kind": "local"}
L4 = {"label": "Lecture 4 VAEs (local)", "href": "../../lectures/DGM_Presentation-4_Variational_Autoencoders.pdf", "kind": "local"}
L5 = {"label": "Lecture 5 Flows (local)", "href": "../../lectures/DGM_Presentation-5_Flow_Models.pdf", "kind": "local"}
GUIDE = {"label": "Theory guide (HTML)", "href": "../guide/?guide=hw1-hw2", "kind": "local"}
MAP = {"label": "HW2 study map", "href": "../", "kind": "local"}

V_3B1B_CALC = {"label": "3Blue1Brown — Essence of calculus", "href": "https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr"}
V_3B1B_LA = {"label": "3Blue1Brown — Essence of linear algebra", "href": "https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab"}
V_MIT_PROB = {"label": "MIT RES.6-012 Probability", "href": "https://www.youtube.com/playlist?list=PLUl4u3cNGP60hI9OQeCQ5N3TIhngZKv7s"}
V_CS236 = {"label": "Stanford CS236 Deep Generative Models", "href": "https://deepgenerativemodels.github.io/"}


def deck_session() -> dict:
    return {
        "id": "00-session",
        "title": "How this session works",
        "slides": [
            slide(
                "Interactive theory session",
                p(
                    '<p class="lede">A bottom-up path from calculus and linear algebra to the mathematics of Homework 1 and Homework 2.</p>',
                    box(
                        "prereq",
                        "How to navigate",
                        ul(
                            [
                                "Use <strong>Next / Prev</strong>, arrow keys, or Space.",
                                "<strong>T</strong> opens the table of contents; <strong>S</strong> opens sources; <strong>F</strong> fullscreen.",
                                "Teal / navy / plum chips under a slide open papers, local PDFs, and videos.",
                                "Modules are ordered bottom-up: finish prerequisites before VAE and flow modules.",
                            ]
                        ),
                    ),
                    box(
                        "intuition",
                        "Design of the curriculum",
                        p(
                            "Each module starts with prerequisites, builds intuition with a picture or tiny example, then states the formal result. "
                            "Homework proofs are rearrangements of these blocks—not new inventions."
                        ),
                    ),
                ),
                sources=[GUIDE, MAP, L2],
            ),
            slide(
                "Map of modules",
                p(
                    ol(
                        [
                            "<strong>Foundations:</strong> calculus, linear algebra, convexity",
                            "<strong>Probability & information:</strong> densities, Bayes, Jensen, KL, Gaussians, Monte Carlo",
                            "<strong>Generative models:</strong> latent variables, ELBO, reparameterization, CVAE, hierarchical VAEs",
                            "<strong>Flows:</strong> change of variables, coupling, dequantization, Glow",
                            "<strong>Homework bridge:</strong> how each HW2 problem uses the blocks above",
                        ]
                    ),
                    box(
                        "sources",
                        "Where heavier reading lives",
                        p(
                            "Open papers are mirrored under <code>study/slides/sources/papers/</code>. "
                            "Books (Tomczak, Murphy, Bishop) are linked externally—buy or use library access; this platform does not redistribute copyrighted books."
                        ),
                    ),
                ),
                sources=[GUIDE],
                videos=[V_CS236],
            ),
        ],
    }


def deck_calculus() -> dict:
    jensen_svg = """<svg viewBox="0 0 420 200" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Concave log with chord">
      <line x1="40" y1="170" x2="390" y2="170" stroke="#3e4a59" stroke-width="2"/>
      <line x1="40" y1="170" x2="40" y2="20" stroke="#3e4a59" stroke-width="2"/>
      <path d="M50 160 Q 160 20 380 40" fill="none" stroke="#1d6a5a" stroke-width="3"/>
      <line x1="90" y1="120" x2="300" y2="55" stroke="#8d3b2e" stroke-width="2" stroke-dasharray="6 4"/>
      <circle cx="90" cy="120" r="4" fill="#8d3b2e"/>
      <circle cx="300" cy="55" r="4" fill="#8d3b2e"/>
      <text x="100" y="145" font-size="12" fill="#5c564c">chord below curve ⇒ concave</text>
    </svg>"""
    return {
        "id": "01-calculus",
        "title": "Calculus refresh",
        "slides": [
            slide(
                "What you need from calculus",
                p(
                    box(
                        "prereq",
                        "Assumed comfort",
                        ul(
                            [
                                "Limits and continuity at the level of a first calculus course",
                                "Derivative as local slope; integral as area / antiderivative",
                                "Familiarity with \\(\\log\\), \\(\\exp\\), polynomials",
                            ]
                        ),
                    ),
                    p(
                        "Deep generative models mostly need three calculus skills: "
                        "the <strong>chain rule</strong>, <strong>gradients of scalars</strong>, and "
                        "<strong>concavity of \\(\\log\\)</strong> (for Jensen)."
                    ),
                ),
                videos=[V_3B1B_CALC],
                sources=[{"label": "MIT OCW Single Variable Calculus", "href": "https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/"}],
            ),
            slide(
                "Derivative and chain rule",
                p(
                    box(
                        "def",
                        "Definition",
                        p(
                            "If \\(f\\) is differentiable at \\(x\\), \\(f'(x)=\\lim_{h\\to 0}\\frac{f(x+h)-f(x)}{h}\\). "
                            "For a composition \\(y=f(g(x))\\),"
                        ),
                        "\\[\\frac{dy}{dx}=f'(g(x))\\,g'(x).\\]",
                    ),
                    box(
                        "intuition",
                        "Why VAEs care",
                        p(
                            "The reparameterization \\(z=\\mu+\\sigma\\varepsilon\\) is a composition. "
                            "Backpropagation is the chain rule applied to a computation graph."
                        ),
                    ),
                    box(
                        "result",
                        "Useful derivatives",
                        ul(
                            [
                                "\\((\\log x)'=1/x\\) for \\(x>0\\)",
                                "\\((e^{ax})'=a e^{ax}\\)",
                                "\\(\\nabla_x \\tfrac12\\|x\\|^2=x\\)",
                            ]
                        ),
                    ),
                ),
                videos=[V_3B1B_CALC],
            ),
            slide(
                "Concavity and Jensen's inequality",
                p(
                    fig(jensen_svg, "A concave function lies above its chords. log is concave."),
                    box(
                        "result",
                        "Jensen",
                        p(
                            "If \\(\\psi\\) is concave, then \\(\\psi(\\mathbb{E}[X])\\ge \\mathbb{E}[\\psi(X)]\\). "
                            "For \\(\\psi=\\log\\),"
                        ),
                        "\\[\\log \\mathbb{E}[X]\\ge \\mathbb{E}[\\log X]\\quad (X>0).\\]",
                        p("Equality when \\(X\\) is almost surely constant."),
                    ),
                    box(
                        "intuition",
                        "The ELBO in one line",
                        p(
                            "Write a positive quantity as an expectation, take \\(\\log\\), apply Jensen. "
                            "That single move creates every evidence lower bound in this course."
                        ),
                    ),
                ),
                sources=[L2, GUIDE],
                videos=[V_3B1B_CALC],
            ),
            slide(
                "Multivariable gradients",
                p(
                    box(
                        "def",
                        "Gradient",
                        p(
                            "For \\(L:\\mathbb{R}^d\\to\\mathbb{R}\\), \\(\\nabla L\\) is the vector of partial derivatives. "
                            "The first-order change is \\(dL=\\langle \\nabla L,\\, d\\theta\\rangle\\)."
                        ),
                    ),
                    box(
                        "result",
                        "Linear and quadratic forms",
                        "\\[\\nabla_x(a^\\top x)=a,\\qquad \\nabla_x(x^\\top A x)=(A+A^\\top)x.\\]",
                        p("If \\(A\\) is symmetric, the second gradient is \\(2Ax\\)."),
                    ),
                    p("These identities unlock Gaussian log-likelihood gradients and many KL calculations."),
                ),
                sources=[{"label": "Matrix Cookbook (Petersen & Pedersen)", "href": "https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf"}],
            ),
        ],
    }


def deck_linalg() -> dict:
    shear = """<svg viewBox="0 0 420 180" xmlns="http://www.w3.org/2000/svg">
      <polygon points="60,140 140,140 140,60 60,60" fill="#e7f0f7" stroke="#1f4e79" stroke-width="2"/>
      <polygon points="220,140 300,140 340,60 260,60" fill="#e5f4ef" stroke="#1d6a5a" stroke-width="2"/>
      <text x="70" y="160" font-size="12" fill="#5c564c">unit square</text>
      <text x="250" y="160" font-size="12" fill="#5c564c">sheared (det = 1)</text>
    </svg>"""
    return {
        "id": "02-linear-algebra",
        "title": "Linear algebra for flows",
        "slides": [
            slide(
                "Vectors, matrices, and maps",
                p(
                    box(
                        "prereq",
                        "Prerequisites",
                        ul(
                            [
                                "Vectors in \\(\\mathbb{R}^d\\), matrix–vector product \\(Wv\\)",
                                "Identity and diagonal matrices",
                                "Basic systems \\(Ax=b\\)",
                            ]
                        ),
                    ),
                    p(
                        "A matrix \\(W\\in\\mathbb{R}^{C\\times C}\\) is a linear map. "
                        "Glow's invertible \\(1\\times 1\\) convolution applies the same \\(W\\) at every spatial site."
                    ),
                ),
                videos=[V_3B1B_LA],
            ),
            slide(
                "Determinant as volume scale",
                p(
                    fig(shear, "Shears can change shape while preserving volume (determinant 1)."),
                    box(
                        "result",
                        "Facts you will use constantly",
                        ul(
                            [
                                "\\(\\det(AB)=\\det(A)\\det(B)\\)",
                                "Triangular matrix: determinant = product of diagonal entries",
                                "Permutation matrix: \\(\\det=\\pm 1\\)",
                                "\\(W\\) invertible iff \\(\\det W\\neq 0\\)",
                            ]
                        ),
                    ),
                    box(
                        "intuition",
                        "Why flows obsess over triangular Jacobians",
                        p(
                            "A generic Jacobian determinant costs \\(O(D^3)\\). "
                            "Coupling layers force a triangular structure so the log-determinant is a cheap sum."
                        ),
                    ),
                ),
                sources=[L5],
                videos=[V_3B1B_LA],
            ),
            slide(
                "LU parameterization (Glow)",
                p(
                    box(
                        "result",
                        "Triangular determinant lemma",
                        p("If \\(W=PL(U+\\mathrm{diag}(s))\\) with unit-lower \\(L\\), strictly-upper \\(U\\), permutation \\(P\\), then"),
                        "\\[\\log|\\det W|=\\sum_{i=1}^{C}\\log|s_i|.\\]",
                    ),
                    p(
                        "Across \\(H\\times W\\) spatial sites the full log-determinant is "
                        "\\(HW\\sum_i\\log|s_i|\\). Cost linear in channels, not cubic per pixel."
                    ),
                ),
                sources=[
                    L5,
                    {"label": "Glow paper (local PDF)", "href": "./sources/papers/glow.pdf", "kind": "paper"},
                    {"label": "Glow — arXiv:1807.03039", "href": "https://arxiv.org/abs/1807.03039"},
                ],
            ),
        ],
    }


def deck_convex() -> dict:
    return {
        "id": "03-convexity",
        "title": "Convexity & optimization intuition",
        "slides": [
            slide(
                "Convex sets and convex functions",
                p(
                    box(
                        "prereq",
                        "Prerequisites",
                        p("Calculus refresh module; vectors in \\(\\mathbb{R}^d\\)."),
                    ),
                    box(
                        "def",
                        "Convex function",
                        p(
                            "\\(f\\) is convex if for all \\(x,y\\) and \\(t\\in[0,1]\\),"
                        ),
                        "\\[f(tx+(1-t)y)\\le t f(x)+(1-t)f(y).\\]",
                        p("\\(-\\log\\) is convex; \\(\\log\\) is concave."),
                    ),
                    box(
                        "intuition",
                        "Why this course mentions convexity",
                        p(
                            "You will not solve a constrained convex program by hand in HW2. "
                            "You need convexity language for Jensen, for KL as a Bregman divergence of negative entropy, "
                            "and for recognizing when a bound is tight."
                        ),
                    ),
                ),
                sources=[{"label": "Boyd & Vandenberghe, Convex Optimization (free PDF)", "href": "https://web.stanford.edu/~boyd/cvxbook/"}],
                videos=[{"label": "Boyd Convex Optimization lectures", "href": "https://www.youtube.com/playlist?list=PL3940DD9568612174"}],
            ),
            slide(
                "What \"training\" means here",
                p(
                    box(
                        "def",
                        "Empirical risk / likelihood",
                        p(
                            "VAE and flow training maximize an average log-likelihood (or ELBO) over a dataset using stochastic gradients."
                        ),
                    ),
                    ul(
                        [
                            "Parameters \\(\\theta\\) live in a high-dimensional Euclidean space",
                            "Minibatch gradients approximate the full gradient (Monte Carlo over data)",
                            "Adam / SGD are first-order methods—no Hessian required for the homework",
                        ]
                    ),
                    box(
                        "watch",
                        "Nonconvex landscape",
                        p(
                            "Neural ELBOs and flow likelihoods are nonconvex. Local optima exist. "
                            "The math of the bound still holds at every parameter value even when optimization is imperfect."
                        ),
                    ),
                ),
                sources=[{"label": "Deep Learning Book — ch. Optimization", "href": "https://www.deeplearningbook.org/contents/optimization.html"}],
            ),
        ],
    }


def deck_probability() -> dict:
    coins = """<svg viewBox="0 0 460 160" xmlns="http://www.w3.org/2000/svg">
      <rect x="20" y="30" width="120" height="90" rx="8" fill="#e7f0f7" stroke="#1f4e79"/>
      <text x="40" y="60" font-size="13">Coin A fair</text>
      <text x="40" y="82" font-size="12" fill="#5c564c">P(H|A)=1/2</text>
      <rect x="170" y="30" width="120" height="90" rx="8" fill="#f6ebe7" stroke="#8d3b2e"/>
      <text x="190" y="60" font-size="13">Coin B biased</text>
      <text x="190" y="82" font-size="12" fill="#5c564c">P(H|B)=3/4</text>
      <rect x="320" y="30" width="120" height="90" rx="8" fill="#e5f4ef" stroke="#1d6a5a"/>
      <text x="340" y="60" font-size="13">Observe H</text>
      <text x="335" y="82" font-size="12" fill="#5c564c">P(B|H)=3/5</text>
    </svg>"""
    return {
        "id": "04-probability",
        "title": "Probability foundations",
        "slides": [
            slide(
                "Density is height; probability is area",
                p(
                    box(
                        "prereq",
                        "Prerequisites",
                        p("Integrals of nonnegative functions; discrete sums."),
                    ),
                    box(
                        "def",
                        "Density vs mass",
                        p(
                            "A continuous density satisfies \\(p(x)\\ge 0\\) and \\(\\int p=1\\). "
                            "It may exceed 1. The probability of a set \\(A\\) is \\(\\int_A p\\)."
                        ),
                    ),
                    box(
                        "watch",
                        "Flows and pixels",
                        p(
                            "A flow density at an integer pixel is not the probability of that pixel. "
                            "The probability is the integral over the unit cube (dequantization)."
                        ),
                    ),
                ),
                sources=[L2, GUIDE],
                videos=[V_MIT_PROB],
            ),
            slide(
                "Joints, conditionals, Bayes",
                p(
                    fig(coins, "Pick a coin at random, flip once, observe heads — update the belief."),
                    "\\[p(z\\mid x)=\\frac{p(x\\mid z)p(z)}{p(x)},\\qquad p(x)=\\int p(x\\mid z)p(z)\\,dz.\\]",
                    box(
                        "intuition",
                        "Generative vs inferential factorization",
                        p(
                            "\\(p(z)p(x\\mid z)\\) is the story a decoder tells. "
                            "\\(p(x)p(z\\mid x)\\) is the story an encoder approximates. Same joint, two readings."
                        ),
                    ),
                ),
                sources=[L2],
                videos=[V_MIT_PROB],
            ),
            slide(
                "Expectation as a weighted average",
                p(
                    "\\[\\mathbb{E}_{x\\sim p}[f(x)]=\\int f(x)p(x)\\,dx.\\]",
                    p("Linearity always holds. Independence makes variances add; dependence does not."),
                    box(
                        "result",
                        "Jensen (again)",
                        "\\[\\log\\mathbb{E}[X]\\ge\\mathbb{E}[\\log X].\\]",
                        p("This is the ELBO engine and the dequantization engine."),
                    ),
                ),
                sources=[GUIDE],
            ),
        ],
    }


def deck_info() -> dict:
    return {
        "id": "05-kl",
        "title": "KL divergence",
        "slides": [
            slide(
                "KL as expected surprise",
                p(
                    box(
                        "prereq",
                        "Prerequisites",
                        p("Expectations; Jensen for log; densities."),
                    ),
                    "\\[\\mathrm{KL}(p\\|q)=\\mathbb{E}_{x\\sim p}\\Big[\\log\\frac{p(x)}{q(x)}\\Big].\\]",
                    box(
                        "intuition",
                        "Read the order carefully",
                        p(
                            "Average under \\(p\\): \"if truth is \\(p\\), how costly is using \\(q\\)?\" "
                            "In a VAE you see \\(\\mathrm{KL}(q_\\phi(z\\mid x)\\| p(z))\\)—encoder first, prior second."
                        ),
                    ),
                ),
                sources=[L2, GUIDE],
            ),
            slide(
                "Nonnegativity and equality",
                p(
                    box(
                        "result",
                        "Properties",
                        ol(
                            [
                                "\\(\\mathrm{KL}\\ge 0\\)",
                                "Zero iff the densities agree almost everywhere",
                                "Not symmetric",
                                "Not a metric",
                                "Can be infinite when supports disagree",
                            ]
                        ),
                    ),
                    p(
                        "Proof sketch: \\(-\\mathrm{KL}=\\mathbb{E}_p[\\log(q/p)]\\le\\log\\mathbb{E}_p[q/p]=0\\) by Jensen."
                    ),
                ),
                sources=[L2],
            ),
            slide(
                "Diagonal Gaussian KL (the VAE formula)",
                p(
                    box(
                        "result",
                        "Closed form",
                        "\\[\\mathrm{KL}(q\\|\\mathcal{N}(0,I))=\\frac12\\sum_j\\big(\\mu_j^2+\\sigma_j^2-1-\\log\\sigma_j^2\\big).\\]",
                    ),
                    box(
                        "intuition",
                        "Three pieces per coordinate",
                        ul(
                            [
                                "Mean penalty \\(\\mu^2\\)",
                                "Variance bowl \\(\\sigma^2-1-\\log\\sigma^2\\) (minimum 0 at \\(\\sigma=1\\))",
                                "Overall factor \\(1/2\\)",
                            ]
                        ),
                    ),
                    p("Homework 2 problem 1.3 asks for the general diagonal–diagonal case, then this specialization."),
                ),
                sources=[GUIDE, L4],
            ),
        ],
    }


def deck_gaussian_mc() -> dict:
    return {
        "id": "06-gaussian-mc",
        "title": "Gaussians & Monte Carlo",
        "slides": [
            slide(
                "Affine images of Gaussians",
                p(
                    box(
                        "prereq",
                        "Prerequisites",
                        p("Univariate Gaussian density; mean and variance."),
                    ),
                    box(
                        "result",
                        "Reparameterization seed",
                        p("If \\(\\varepsilon\\sim\\mathcal{N}(0,1)\\) and \\(z=\\mu+\\sigma\\varepsilon\\) with \\(\\sigma>0\\), then \\(z\\sim\\mathcal{N}(\\mu,\\sigma^2)\\)."),
                    ),
                    p("This is why the VAE encoder can output \\((\\mu,\\log\\sigma^2)\\) and still sample differentiably."),
                ),
                sources=[GUIDE, L4],
            ),
            slide(
                "Monte Carlo averages",
                p(
                    "\\[\\widehat f_N=\\frac1N\\sum_{n=1}^N f(x^{(n)}),\\qquad x^{(n)}\\stackrel{iid}{\\sim}p.\\]",
                    box(
                        "intuition",
                        "Unbiased ≠ accurate",
                        p(
                            "The average of many surveys centres on the truth. One sample is usually a rough sketch. "
                            "Error scales like \\(1/\\sqrt{N}\\)."
                        ),
                    ),
                ),
                sources=[L2],
            ),
            slide(
                "Importance sampling",
                p(
                    "\\[\\mathbb{E}_p[f]=\\mathbb{E}_q\\Big[f(x)\\frac{p(x)}{q(x)}\\Big].\\]",
                    box(
                        "watch",
                        "Same rewrite as the ELBO, different ending",
                        p(
                            "Importance sampling averages the weights (unbiased, possibly wild). "
                            "The ELBO takes log + Jensen instead (biased low, trainable)."
                        ),
                    ),
                ),
                sources=[L4, L2],
            ),
        ],
    }


def deck_vae() -> dict:
    return {
        "id": "07-vae",
        "title": "VAEs, ELBO, reparameterization",
        "slides": [
            slide(
                "Latent-variable story",
                p(
                    box(
                        "prereq",
                        "Prerequisites",
                        p("Bayes; Jensen; KL; Gaussians; Monte Carlo."),
                    ),
                    "\\[p_\\theta(x,z)=p_\\theta(x\\mid z)p_\\theta(z),\\qquad p_\\theta(x)=\\int p_\\theta(x\\mid z)p_\\theta(z)\\,dz.\\]",
                    box(
                        "intuition",
                        "Digit \"3\"",
                        p(
                            "Many images share a hidden style code \\(z\\). Generation: sample \\(z\\), decode to \\(x\\). "
                            "Learning needs \\(\\log p_\\theta(x)\\), which is intractable for neural decoders."
                        ),
                    ),
                ),
                sources=[L4, {"label": "Kingma & Welling AEVB (local)", "href": "./sources/papers/kingma-welling-aevb.pdf", "kind": "paper"}],
                videos=[V_CS236],
            ),
            slide(
                "ELBO — Path A (Jensen)",
                p(
                    "\\["
                    "p_\\theta(x)=\\mathbb{E}_{q}\\Big[\\frac{p_\\theta(x,z)}{q(z)}\\Big]"
                    "\\implies"
                    "\\log p_\\theta(x)\\ge\\mathbb{E}_q\\Big[\\log\\frac{p_\\theta(x,z)}{q(z)}\\Big]=:\\mathcal{L}."
                    "\\]",
                    box(
                        "intuition",
                        "What you traded",
                        p("Gained a Monte-Carlo-friendly objective. Lost equality with the true likelihood unless \\(q\\) is perfect."),
                    ),
                ),
                sources=[L4, GUIDE],
            ),
            slide(
                "ELBO — Path B (KL identity)",
                p(
                    "\\[\\log p_\\theta(x)=\\mathcal{L}+\\mathrm{KL}\\big(q(z)\\| p_\\theta(z\\mid x)\\big).\\]",
                    box(
                        "result",
                        "Gap diagnosis",
                        p(
                            "The missing likelihood mass is exactly the KL from approximate to true posterior. "
                            "Equality iff \\(q=p_\\theta(z\\mid x)\\)."
                        ),
                    ),
                ),
                sources=[L4],
            ),
            slide(
                "Reconstruction minus KL",
                p(
                    "\\[\\mathcal{L}=\\mathbb{E}_q[\\log p_\\theta(x\\mid z)]-\\mathrm{KL}(q(z)\\| p(z)).\\]",
                    ul(
                        [
                            "<strong>Reconstruction</strong> — make the decoder explain \\(x\\) from sampled \\(z\\)",
                            "<strong>Regularization</strong> — keep the encoder near the prior so generation works",
                        ]
                    ),
                    box(
                        "watch",
                        "Posterior collapse",
                        p(
                            "If the decoder ignores \\(z\\), Bayes forces posterior = prior. Matching \\(q\\) to the prior makes the bound tight and useless."
                        ),
                    ),
                ),
                sources=[L4, {"label": "VAE tutorial (Kingma & Welling FnT)", "href": "https://arxiv.org/abs/1906.02691"}],
            ),
            slide(
                "Reparameterization trick",
                p(
                    "\\[\\varepsilon\\sim\\mathcal{N}(0,I),\\qquad z=\\mu_\\phi(x)+\\sigma_\\phi(x)\\odot\\varepsilon.\\]",
                    box(
                        "intuition",
                        "Move randomness outside the parameters",
                        p(
                            "Noise has no parameters. Parameters enter a differentiable map. "
                            "Gradients flow through \\(z\\), never through a score \\(\\nabla_\\phi\\log q\\)."
                        ),
                    ),
                ),
                sources=[L4],
            ),
            slide(
                "Conditional VAE",
                p(
                    "Insert a condition \\(u\\) (e.g. digit label) everywhere:",
                    "\\[p_\\theta(x,z\\mid u)=p_\\theta(x\\mid z,u)p_\\theta(z\\mid u).\\]",
                    p("Homework 2 problem 1 is exactly the unconditional ELBO with \\(u\\) written into every density."),
                ),
                sources=[
                    L4,
                    {"label": "Sohn et al. CVAE (NeurIPS 2015)", "href": "https://papers.nips.cc/paper/5775-learning-structured-output-representation-using-deep-conditional-generative-models"},
                ],
            ),
        ],
    }


def deck_hier() -> dict:
    return {
        "id": "08-hierarchical",
        "title": "Hierarchical VAEs",
        "slides": [
            slide(
                "Why two latents?",
                p(
                    box(
                        "prereq",
                        "Prerequisites",
                        p("ELBO–KL identity; chain rule for three variables."),
                    ),
                    "\\[p(x,z_1,z_2)=p(z_2)p(z_1\\mid z_2)p(x\\mid z_1),\\quad x\\perp z_2\\mid z_1.\\]",
                    box(
                        "intuition",
                        "Coarse then fine",
                        p("\\(z_2\\) picks a style family; \\(z_1\\) fills in strokes; pixels depend on \\(z_1\\) only."),
                    ),
                ),
                sources=[GUIDE, {"label": "Tomczak §5.5.2 (book)", "href": "https://github.com/jmtomczak/intro_dgm"}],
            ),
            slide(
                "Hierarchical ELBO",
                p(
                    p("Treat \\((z_1,z_2)\\) as one latent; expand the joint:"),
                    "\\[\\mathcal{L}_H=\\mathbb{E}[\\log p(x\\mid z_1)]-\\mathrm{KL}(q(z_2\\mid x)\\| p(z_2))-\\mathbb{E}_{q(z_2\\mid x)}[\\mathrm{KL}(q(z_1\\mid z_2,x)\\| p(z_1\\mid z_2))].\\]",
                    box(
                        "intuition",
                        "Why the outer expectation?",
                        p("The fine-code KL is a function of the random coarse code, so it must be averaged."),
                    ),
                ),
                sources=[GUIDE],
            ),
        ],
    }


def deck_flows() -> dict:
    bins = """<svg viewBox="0 0 420 160" xmlns="http://www.w3.org/2000/svg">
      <line x1="30" y1="130" x2="390" y2="130" stroke="#1f4e79" stroke-width="2"/>
      <rect x="150" y="40" width="60" height="90" fill="#f6ebe7" stroke="#8d3b2e" stroke-width="2"/>
      <path d="M40 120 C 100 20, 180 20, 220 70 S 320 140, 380 90" fill="none" stroke="#1d6a5a" stroke-width="3"/>
      <text x="155" y="30" font-size="12" fill="#8d3b2e">P(x)=area</text>
    </svg>"""
    return {
        "id": "09-flows",
        "title": "Normalizing flows",
        "slides": [
            slide(
                "Change of variables as a model",
                p(
                    box(
                        "prereq",
                        "Prerequisites",
                        p("Determinant as volume; chain rule; density vs mass."),
                    ),
                    "\\[\\log p(y)=\\log p_0(f^{-1}(y))-\\log|\\det J_f(f^{-1}(y))|.\\]",
                    box(
                        "intuition",
                        "No ELBO",
                        p("Exact likelihood if every layer is invertible with a tractable Jacobian determinant."),
                    ),
                ),
                sources=[L5, {"label": "RealNVP (local)", "href": "./sources/papers/realnvp.pdf", "kind": "paper"}],
            ),
            slide(
                "Affine coupling (RealNVP)",
                p(
                    "\\[y_A=h_A,\\qquad y_B=h_B\\odot\\exp(s(h_A))+t(h_A).\\]",
                    box(
                        "result",
                        "Tractable log-det",
                        p("Jacobian is triangular; \\(\\log|\\det J|=\\sum_j s_j(h_A)\\). Nets \\(s,t\\) never enter the determinant."),
                    ),
                ),
                sources=[L5, {"label": "RealNVP arXiv", "href": "https://arxiv.org/abs/1605.08803"}],
            ),
            slide(
                "Flow prior inside a VAE",
                p(
                    p("Replace \\(p(z)\\) by a flow pushforward of \\(\\mathcal{N}(0,I)\\). ELBO stays reconstruction minus KL; only \\(\\log p(z)\\) changes."),
                    box(
                        "watch",
                        "Diagonal-Gaussian trap",
                        p(
                            "Generative models in \\(z\\)-space and \\(u\\)-space can be equivalent while restricted variational families are not "
                            "(Homework 2 problem 3.2 shear counterexample)."
                        ),
                    ),
                ),
                sources=[GUIDE, L4, L5],
            ),
            slide(
                "Dequantization for discrete data",
                p(
                    fig(bins, "Integer pixels own unit bins; probability is area under the density."),
                    "\\[\\log P_\\theta(x)\\ge\\mathbb{E}_{q(u\\mid x)}\\Big[\\log\\frac{p_\\theta(x+u)}{q(u\\mid x)}\\Big].\\]",
                    p("Uniform dequantization is tight only for flat density on the bin; Flow++ learns \\(q\\)."),
                ),
                sources=[
                    {"label": "Flow++ (local)", "href": "./sources/papers/flowpp.pdf", "kind": "paper"},
                    {"label": "Flow++ arXiv:1902.00275", "href": "https://arxiv.org/abs/1902.00275"},
                ],
            ),
            slide(
                "Glow 1×1 convolution",
                p(
                    "\\[Y_{:,i,j}=W X_{:,i,j},\\qquad \\log|\\det J|=HW\\log|\\det W|.\\]",
                    p("With LU parameterization the log-det collapses to \\(HW\\sum_i\\log|s_i|\\)."),
                ),
                sources=[
                    {"label": "Glow (local)", "href": "./sources/papers/glow.pdf", "kind": "paper"},
                    {"label": "Glow arXiv", "href": "https://arxiv.org/abs/1807.03039"},
                    L5,
                ],
            ),
        ],
    }


def deck_hw_bridge() -> dict:
    return {
        "id": "10-hw-bridge",
        "title": "Homework bridge",
        "slides": [
            slide(
                "Homework 2 theory → modules",
                p(
                    ol(
                        [
                            "<strong>1.1–1.2</strong> CVAE ELBO, collapse → modules Probability, KL, VAE",
                            "<strong>1.3–1.4</strong> Gaussian KL, reparameterization → Gaussians & Monte Carlo, VAE",
                            "<strong>2.x</strong> Hierarchical ELBO → Hierarchical VAEs",
                            "<strong>3.x</strong> Flow prior → Flows + VAE",
                            "<strong>4.x</strong> Coupling & dequantization → Flows",
                            "<strong>5.x</strong> Glow → Linear algebra + Flows",
                        ]
                    ),
                    box(
                        "sources",
                        "Worked proofs",
                        p(
                            "Open the theory guide for boxed questions with numbered solutions and why-chips that jump to tutorials."
                        ),
                    ),
                ),
                sources=[GUIDE, MAP, {"label": "HW2 PDF", "href": "../../hw2/theory/DGM-HW2.pdf", "kind": "local"}],
            ),
            slide(
                "Homework 1 reminders still in play",
                p(
                    ul(
                        [
                            "Gaussian KL algebra (problem 1) → reused in VAE regularization",
                            "Monte Carlo / importance sampling (problem 2) → reconstruction estimates, dequantization",
                            "MADE masks / autoregression (problems 3–4) → MAF in the flow notebook",
                        ]
                    ),
                ),
                sources=[GUIDE, L2],
            ),
            slide(
                "Suggested study loop",
                p(
                    ol(
                        [
                            "Watch the linked intuition video for a module (optional but high leverage)",
                            "Work the slides until you can explain each box aloud without looking",
                            "Skim the linked paper section (ELBO / RealNVP / Flow++ / Glow)",
                            "Attempt the matching HW proof; use why-chips in the theory guide when stuck",
                            "Only then open the coding notebooks",
                        ]
                    ),
                ),
                sources=[MAP, GUIDE],
                videos=[V_CS236, V_3B1B_LA, V_MIT_PROB],
            ),
        ],
    }


MODULES = [
    {
        "id": "intro",
        "title": "0 · Session",
        "decks": [deck_session()],
    },
    {
        "id": "foundations",
        "title": "1 · Mathematical foundations",
        "decks": [deck_calculus(), deck_linalg(), deck_convex()],
    },
    {
        "id": "prob-info",
        "title": "2 · Probability & information",
        "decks": [deck_probability(), deck_info(), deck_gaussian_mc()],
    },
    {
        "id": "generative",
        "title": "3 · Deep generative models",
        "decks": [deck_vae(), deck_hier(), deck_flows()],
    },
    {
        "id": "homework",
        "title": "4 · Homework bridge",
        "decks": [deck_hw_bridge()],
    },
]


def main() -> None:
    DECKS.mkdir(parents=True, exist_ok=True)
    catalog_modules = []
    for module in MODULES:
        entry_decks = []
        for deck in module["decks"]:
            path = DECKS / f"{deck['id']}.json"
            path.write_text(json.dumps(deck, indent=2) + "\n", encoding="utf-8")
            entry_decks.append(
                {
                    "id": deck["id"],
                    "title": deck["title"],
                    "file": f"decks/{deck['id']}.json",
                    "slides": len(deck["slides"]),
                }
            )
            print(f"wrote {path.name} ({len(deck['slides'])} slides)")
        catalog_modules.append(
            {"id": module["id"], "title": module["title"], "decks": entry_decks}
        )

    catalog = {
        "title": "Interactive theory session",
        "summary": "Bottom-up slides from calculus to VAEs and flows for Homeworks 1–2.",
        "modules": catalog_modules,
    }
    (ROOT / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print("catalog.json updated")


if __name__ == "__main__":
    main()

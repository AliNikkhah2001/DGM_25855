#!/usr/bin/env python3
"""Canonical deep-teaching deck for 08-hierarchical (Hierarchical VAEs).

Loaded by build_decks.deck_hier(). Edit this file, then run build_decks.py.
Sources: pipeline/DGM_25855/08-hierarchical/research.json.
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
HW2_PDF = {
    "label": "HW2 theory PDF",
    "href": "../../hw2/theory/DGM-HW2.pdf",
    "kind": "local",
}
LADDER = {
    "label": "Sønderby et al. Ladder VAE (arXiv:1602.02282)",
    "href": "https://arxiv.org/abs/1602.02282",
    "kind": "web",
}
LADDER_PDF = {
    "label": "Ladder VAE NeurIPS PDF",
    "href": "https://proceedings.neurips.cc/paper_files/paper/2016/file/6ae07dcb33ec3b7c814df797cbda0f87-Paper.pdf",
    "kind": "web",
}
ERMON = {
    "label": "Ermon group — hierarchical features blog",
    "href": "https://ermongroup.github.io/blog/hierarchy/",
    "kind": "web",
}
HAVAE = {
    "label": "Hierarchical VAEs Know What They Don’t Know",
    "href": "https://arxiv.org/abs/2102.08248",
    "kind": "web",
}
VAE_TUT = {
    "label": "Kingma & Welling VAE tutorial (local)",
    "href": "./sources/papers/kingma-welling-vae-tutorial.pdf",
    "kind": "paper",
}
TOMCZAK = {
    "label": "Tomczak intro_dgm (book repo)",
    "href": "https://github.com/jmtomczak/intro_dgm",
    "kind": "web",
}
SP_TOWER = {
    "label": "StatProofBook — law of total expectation",
    "href": "https://statproofbook.github.io/P/mean-tot.html",
    "kind": "web",
}
SP_KL = {
    "label": "StatProofBook — KL definition",
    "href": "https://statproofbook.github.io/D/kl.html",
    "kind": "web",
}
EDIN_W3 = {
    "label": "Edinburgh ATML Week 3 (IW-ELBO)",
    "href": "https://opencourse.inf.ed.ac.uk/sites/default/files/https/opencourse.inf.ed.ac.uk/atml/2026/problems2.pdf",
    "kind": "web",
}
MURPHY = {
    "label": "Murphy PML2 (HTML)",
    "href": "https://probml.github.io/pml-book/book2.html",
    "kind": "web",
}

DIAGRAM = """<figure class="figure"><svg viewBox="0 0 460 210" xmlns="http://www.w3.org/2000/svg">
  <circle cx="80" cy="40" r="22" fill="#f6ebe7" stroke="#8d3b2e" stroke-width="2"/>
  <text x="80" y="45" text-anchor="middle" font-size="14">z₂</text>
  <text x="80" y="78" text-anchor="middle" font-size="11" fill="#555">coarse</text>
  <circle cx="80" cy="120" r="22" fill="#f6ebe7" stroke="#8d3b2e" stroke-width="2"/>
  <text x="80" y="125" text-anchor="middle" font-size="14">z₁</text>
  <text x="80" y="158" text-anchor="middle" font-size="11" fill="#555">fine</text>
  <circle cx="80" cy="185" r="0"/>
  <circle cx="80" cy="190" r="22" fill="#e7f0f7" stroke="#1f4e79" stroke-width="2"/>
  <text x="80" y="195" text-anchor="middle" font-size="14">x</text>
  <line x1="80" y1="62" x2="80" y2="98" stroke="#334" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="80" y1="142" x2="80" y2="168" stroke="#334" stroke-width="2" marker-end="url(#arr)"/>
  <text x="200" y="50" font-size="12" fill="#555">p(z₂)</text>
  <text x="200" y="125" font-size="12" fill="#555">p(z₁|z₂)</text>
  <text x="200" y="195" font-size="12" fill="#555">p(x|z₁)  ·  x ⊥ z₂ | z₁</text>
  <circle cx="360" cy="40" r="20" fill="#e5f4ef" stroke="#1d6a5a" stroke-width="2"/>
  <text x="360" y="45" text-anchor="middle" font-size="12">q(z₂|x)</text>
  <circle cx="360" cy="120" r="20" fill="#e5f4ef" stroke="#1d6a5a" stroke-width="2"/>
  <text x="360" y="125" text-anchor="middle" font-size="11">q(z₁|z₂,x)</text>
  <line x1="340" y1="50" x2="110" y2="50" stroke="#1d6a5a" stroke-width="1.5" stroke-dasharray="4 3"/>
  <line x1="340" y1="120" x2="110" y2="120" stroke="#1d6a5a" stroke-width="1.5" stroke-dasharray="4 3"/>
  <defs><marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
    <path d="M0,0 L6,3 L0,6 Z" fill="#334"/></marker></defs>
</svg><div class="cap">Solid: generative factorization. Dashed: variational factorization matching HW2 problem 2.</div></figure>"""

PLAYGROUND = """<pre class="playground">import math

# Discrete hierarchical toy (all variables binary).
# Generative: p(z2), p(z1|z2), p(x|z1) with x ⊥ z2 | z1.
p_z2 = {0: 0.5, 1: 0.5}
p_z1_given_z2 = {
    0: {0: 0.8, 1: 0.2},
    1: {0: 0.3, 1: 0.7},
}
p_x_given_z1 = {
    0: {0: 0.9, 1: 0.1},  # P(x|z1)
    1: {0: 0.2, 1: 0.8},
}

# Fix observed x=1. Build joint q(z1,z2|x) factorized as q(z2|x) q(z1|z2,x).
q_z2 = {0: 0.4, 1: 0.6}
q_z1_given_z2 = {
    0: {0: 0.5, 1: 0.5},
    1: {0: 0.25, 1: 0.75},
}

x = 1
# Exact p(x) by enumerating latents
p_x = 0.0
for z2 in (0, 1):
    for z1 in (0, 1):
        joint = p_z2[z2] * p_z1_given_z2[z2][z1] * p_x_given_z1[z1][x]
        p_x += joint

# Hierarchical ELBO terms
recon = 0.0
kl_coarse = 0.0
kl_fine_avg = 0.0
for z2 in (0, 1):
    kl_coarse += q_z2[z2] * math.log(q_z2[z2] / p_z2[z2])
    # fine KL at this z2
    kl_f = 0.0
    for z1 in (0, 1):
        q = q_z1_given_z2[z2][z1]
        p = p_z1_given_z2[z2][z1]
        kl_f += q * math.log(q / p)
        recon += q_z2[z2] * q * math.log(p_x_given_z1[z1][x])
    kl_fine_avg += q_z2[z2] * kl_f

L_H = recon - kl_coarse - kl_fine_avg
print("p(x=1) =", round(p_x, 4))
print("log p(x) =", round(math.log(p_x), 4))
print("L_H =", round(L_H, 4))
print("gap = log p - L_H =", round(math.log(p_x) - L_H, 4), "(≥ 0)")
print("coarse KL =", round(kl_coarse, 4))
print("E[fine KL] =", round(kl_fine_avg, 4))
</pre>"""

QUIZ = [
    {
        "q": "In the three-term hierarchical ELBO, why is the fine-code KL inside an expectation over q(z₂|x)?",
        "choices": [
            "Because the fine KL is a function of the random coarse code under the variational joint",
            "Because z₂ is observed",
            "Because KL is always an expectation by definition of density",
            "Because the decoder depends on z₂ directly",
        ],
        "answer": "Because the fine KL is a function of the random coarse code under the variational joint",
        "why": "KL(q(z₁|z₂,x)||p(z₁|z₂)) depends on z₂. The joint draws z₂ ~ q(z₂|x) first. Freezing one z₂ would describe a different inference distribution.",
    },
    {
        "q": "For a fixed marginal q(z₁|x), how does L_H compare to the one-layer ELBO L_M that uses only z₁?",
        "choices": [
            "Always L_H > L_M because two latents are richer",
            "L_H = L_M − E[KL(q(z₂|z₁,x)||p(z₂|z₁))] ≤ L_M",
            "L_H is unrelated to L_M",
            "L_H ≥ L_M with equality only when the decoder ignores z₁",
        ],
        "answer": "L_H = L_M − E[KL(q(z₂|z₁,x)||p(z₂|z₁))] ≤ L_M",
        "why": "The subtracted conditional KL is nonnegative. Adding a latent does not automatically raise the ELBO; a bad q(z₂|z₁,x) can make the hierarchical bound worse.",
    },
    {
        "q": "In the discrete toy with x⊥z₂|z₁, which factorization is the generative model?",
        "choices": [
            "p(x)p(z₁|x)p(z₂|z₁)",
            "p(z₂)p(z₁|z₂)p(x|z₁)",
            "q(z₂|x)q(z₁|z₂,x) only",
            "p(x|z₁,z₂) with no conditional independence",
        ],
        "answer": "p(z₂)p(z₁|z₂)p(x|z₁)",
        "why": "Coarse prior, conditional prior for the fine code, decoder depending only on z₁ — matching HW2’s x ⊥ z₂ | z₁ assumption.",
    },
    {
        "q": "Equality L_H = log p(x) holds when…",
        "choices": [
            "The decoder is Gaussian",
            "q(z₁,z₂|x) equals the true joint posterior p(z₁,z₂|x) almost everywhere",
            "We use one Monte Carlo sample",
            "q(z₂|x) equals the prior p(z₂) only",
        ],
        "answer": "q(z₁,z₂|x) equals the true joint posterior p(z₁,z₂|x) almost everywhere",
        "why": "Same ELBO–KL identity as the single-latent case, applied to the pair (z₁,z₂). Gap = KL(q||joint posterior).",
    },
]


def build() -> dict[str, Any]:
    return {
        "id": "08-hierarchical",
        "title": "Hierarchical VAEs",
        "slides": [
            _slide(
                "What is this asking? (orient)",
                "".join(
                    [
                        _box(
                            "think",
                            "What is this asking?",
                            _p(
                                "One latent can be too blunt: a single code has to explain both coarse "
                                "structure and fine detail. Hierarchical VAEs stack latents so a coarse "
                                "code \\(z_2\\) shapes a fine code \\(z_1\\), which then shapes \\(x\\). "
                                "The real question is not “more latents = better samples” — it is: "
                                "write the ELBO for the pair, see why one KL sits inside an expectation, "
                                "and compare honestly to a one-layer bound."
                            )
                            + _p(
                                "This module treats \\((z_1,z_2)\\) as one big latent for the ordinary "
                                "ELBO–KL identity, then expands using generative and variational "
                                "factorizations. That is exactly Homework 2 problem 2."
                            ),
                        ),
                        _box(
                            "prereq",
                            "Two-hop map",
                            _p(
                                "<strong>Hop 0:</strong> hierarchical generative model; hierarchical "
                                "ELBO; comparison to one-layer. "
                                "<strong>Hop 1:</strong> conditional prior \\(p(z_1\\mid z_2)\\); "
                                "matching inference factorization; amortized encoders at each level. "
                                "<strong>Hop 2:</strong> single-layer ELBO–KL identity; chain rule for "
                                "three variables; tower property / nested expectations; KL chain "
                                "decomposition. You need hop 2 because every hierarchical line is "
                                "those tools applied to a pair — not a new black-box theorem."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary (preview)",
                            _p(
                                "A <dfn>hierarchical VAE</dfn> is a latent-variable model with stacked "
                                "codes (here two). The <dfn>coarse code</dfn> \\(z_2\\) is higher in "
                                "the generative chain; the <dfn>fine code</dfn> \\(z_1\\) sits closer "
                                "to \\(x\\). <dfn>Conditional independence</dfn> "
                                "\\(x\\perp z_2\\mid z_1\\) means: once strokes are fixed, the family "
                                "label adds nothing about pixels."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, L4, TOMCZAK, HW2],
            ),
            _slide(
                "History: Ladder VAEs and stacked latents",
                "".join(
                    [
                        _box(
                            "think",
                            "Where did this idea show up?",
                            _p(
                                "Sønderby, Raiko, Maaløe, Sønderby &amp; Winther’s "
                                "<cite>Ladder Variational Autoencoders</cite> (NeurIPS 2016; "
                                "arXiv:1602.02282) popularized a practical hierarchical VAE with "
                                "top-down inference that recursively corrects the generative prior "
                                "using approximate likelihood information — their Fig.&nbsp;1 contrasts "
                                "bottom-up-only inference with the ladder path on an identical "
                                "generative model. Earlier and parallel work stacks latents for "
                                "feature hierarchies; the Ermon-group blog "
                                "“Learning Hierarchical Features from Generative Models” walks the "
                                "factorization \\(p(x\\mid z)=p(x\\mid z_1)\\prod_\\ell p(z_\\ell\\mid z_{\\ell+1})\\) "
                                "in plain language."
                            )
                            + _p(
                                "Kingma &amp; Welling’s VAE tutorial discusses deeper latent "
                                "hierarchies as an extension of the single-layer story. Murphy’s "
                                "PML2 chapter on VAEs and Tomczak §5.5.2.1 (two-level VAEs) are the "
                                "outside readings named on the course study map for HW2 problem 2."
                            ),
                        ),
                        _box(
                            "intuition",
                            "How this showed up in our course",
                            _p(
                                "Lecture 4 builds the single-latent ELBO–KL identity. Hierarchical "
                                "discussion reuses that template on a pair. HW2 problem 2 asks for "
                                "the decomposed three-term ELBO and for the comparison / variational "
                                "prior representation in 2.2. Diffusion models later in the course "
                                "are also hierarchical latents — but they are <em>not</em> the model "
                                "in problem 2; leave them until this homework is done."
                            ),
                        ),
                        _box(
                            "result",
                            "Takeaway",
                            _p(
                                "Canonical paper trail: Ladder VAE (2016) + Tomczak §5.5.2 for the "
                                "two-level ELBO algebra this homework grades. Course spine: Lecture 4 "
                                "identity + guide chapter Hierarchical latents."
                            ),
                        ),
                    ]
                ),
                sources=[LADDER, LADDER_PDF, ERMON, VAE_TUT, TOMCZAK, MURPHY, L4],
            ),
            _slide(
                "Hop 2: chain rule for three variables",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: chain rule",
                            _p(
                                "For random variables \\(A,B,C\\) with a joint density (or mass), the "
                                "<strong>chain rule</strong> says "
                                "\\(p(a,b,c)=p(a)\\,p(b\\mid a)\\,p(c\\mid a,b)\\) "
                                "(any variable order works if conditionals match). "
                                "You need this because the hierarchical joint is literally a "
                                "three-factor chain: \\(p(z_2)p(z_1\\mid z_2)p(x\\mid z_1)\\)."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up: three binary bits",
                            _p(
                                "Let \\(Z_2,Z_1,X\\in\\{0,1\\}\\) with "
                                "\\(p(z_2=1)=1/2\\), "
                                "\\(p(z_1=1\\mid z_2)=0.2+0.5 z_2\\) "
                                "(so 0.2 if \\(z_2=0\\), 0.7 if \\(z_2=1\\)), and "
                                "\\(p(x=1\\mid z_1)=0.1+0.7 z_1\\). "
                                "Then one joint atom is "
                                "\\(p(0,0,1)=p(z_2=0)p(z_1=0\\mid 0)p(x=1\\mid 0)"
                                "=(1/2)(0.8)(0.1)=0.04\\). "
                                "No new idea — just multiply conditionals."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Conditional independence as a missing arrow",
                            _p(
                                "<em>Why</em> write \\(p(x\\mid z_1)\\) instead of "
                                "\\(p(x\\mid z_1,z_2)\\)? Because we assume "
                                "\\(x\\perp z_2\\mid z_1\\): the second argument drops. "
                                "Graphically that is “no direct arrow from \\(z_2\\) to \\(x\\).” "
                                "HW2 writes that independence into the model statement."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if we keep p(x|z₁,z₂)?",
                            _p(
                                "The algebra still works, but reconstruction depends on both codes "
                                "and the three-term split changes. The course homework uses the "
                                "cleaner factorization so reconstruction is only a function of "
                                "\\(z_1\\)."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, L4],
            ),
            _slide(
                "Hop 2: tower property (nested expectations)",
                "".join(
                    [
                        _box(
                            "think",
                            "Why nested expectations appear",
                            _p(
                                "When we write "
                                "\\(\\mathbb{E}_{q(z_2\\mid x)}[\\mathrm{KL}(q(z_1\\mid z_2,x)\\| p(z_1\\mid z_2))]\\), "
                                "we are using the fact that an expectation of a conditional "
                                "expectation is the joint expectation. That is the "
                                "<strong>law of total expectation</strong> (tower property): "
                                "\\(\\mathbb{E}[\\mathbb{E}[U\\mid V]]=\\mathbb{E}[U]\\). "
                                "StatProofBook’s page is the proof pointer; we sketch it locally."
                            ),
                        ),
                        _box(
                            "def",
                            "Local derivation (discrete)",
                            _p(
                                "Let \\(U=f(Z_1,Z_2)\\) and sum over a finite support. "
                                "\\(\\mathbb{E}[\\mathbb{E}[U\\mid Z_2]]"
                                "=\\sum_{z_2} q(z_2)\\Big(\\sum_{z_1} q(z_1\\mid z_2) f(z_1,z_2)\\Big)"
                                "=\\sum_{z_1,z_2} q(z_1,z_2) f(z_1,z_2)=\\mathbb{E}[U]\\). "
                                "<em>Why</em> the parentheses move: multiplying "
                                "\\(q(z_2)q(z_1\\mid z_2)\\) rebuilds the joint mass — that is the "
                                "definition of the conditional."
                            ),
                        ),
                        _box(
                            "example",
                            "Tiny numbers",
                            _p(
                                "Let \\(Z_2\\in\\{0,1\\}\\) equally likely, and "
                                "\\(U=Z_2+1\\) (so \\(U\\) is already a function of \\(Z_2\\)). "
                                "Then \\(\\mathbb{E}[U\\mid Z_2]=Z_2+1\\) and "
                                "\\(\\mathbb{E}[\\mathbb{E}[U\\mid Z_2]]=\\tfrac12(1)+\\tfrac12(2)=1.5"
                                "=\\mathbb{E}[U]\\). When \\(U\\) is a KL that depends on "
                                "\\(Z_2\\), the same move produces the outer expectation in "
                                "\\(\\mathcal L_H\\)."
                            ),
                        ),
                        _box(
                            "intuition",
                            "You need this because…",
                            _p(
                                "Students often ask “why not plug in the mean of \\(z_2\\)?” "
                                "Because KL is nonlinear in the conditional distributions: "
                                "averaging the KL is not the KL at the average. The tower "
                                "property tells you which average the joint ELBO actually wrote."
                            ),
                        ),
                    ]
                ),
                sources=[SP_TOWER, GUIDE, HW2],
            ),
            _slide(
                "Hop 2: single-layer ELBO reminder",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: ELBO–KL identity (one latent)",
                            _p(
                                "For a single latent \\(z\\) and variational \\(q(z\\mid x)\\), "
                                "the ELBO–KL identity states that the log evidence splits into a "
                                "tractable lower bound plus a nonnegative gap:"
                            ),
                        )
                        + "\\[\\log p(x)=\\mathcal L(x)+\\mathrm{KL}\\big(q(z\\mid x)\\| p(z\\mid x)\\big),\\]"
                        + _p(
                            "with "
                            "\\(\\mathcal L(x)=\\mathbb{E}_q[\\log p(x,z)-\\log q(z\\mid x)]\\). "
                            "Because KL\\(\\ge 0\\), \\(\\mathcal L\\le\\log p\\), with equality iff "
                            "\\(q\\) matches the true posterior almost everywhere. Module 07 derived "
                            "this two ways (Jensen path and KL path); here we only need the identity "
                            "as a reusable tool — not a black-box name."
                        ),
                        _box(
                            "example",
                            "Reconstruction − KL form",
                            _p(
                                "Expanding the joint "
                                "\\(p(x,z)=p(x\\mid z)p(z)\\) yields "
                                "\\(\\mathcal L=\\mathbb{E}_q[\\log p(x\\mid z)]"
                                "-\\mathrm{KL}(q(z\\mid x)\\| p(z))\\). "
                                "Read it as “how well we reconstruct, minus how far the encoder "
                                "strays from the prior.” Hierarchical ELBO is the same split after "
                                "substituting a <em>longer</em> factorization for the joint — the "
                                "reconstruction piece still looks like "
                                "\\(\\mathbb{E}[\\log p(x\\mid z_1)]\\), while the KL piece splits "
                                "across coarse and fine codes."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Bridge into hop 0",
                            _p(
                                "<em>Why</em> start from the single-layer identity? Because treating "
                                "\\((z_1,z_2)\\) as one big latent means we inherit "
                                "\\(\\log p(x)-\\mathcal L_H=\\mathrm{KL}(q(z_1,z_2\\mid x)\\|"
                                "p(z_1,z_2\\mid x))\\) for free — then the work is only expanding "
                                "\\(\\mathcal L_H\\) with chain-rule factorizations. If this slide "
                                "feels unfamiliar, you are missing hop 2, not “hierarchical magic.”"
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if you never saw Path B?",
                            _p(
                                "Reopen module 07’s KL-identity slide before continuing. Hierarchical "
                                "homework assumes that gap-equals-KL move is muscle memory. A common "
                                "failure mode is rewriting \\(\\mathcal L_H\\) from scratch with "
                                "Jensen while forgetting that the gap is still a joint KL on the pair."
                            ),
                        ),
                    ]
                ),
                sources=[L4, GUIDE, SP_KL],
            ),
            _slide(
                "Hop 1: hierarchical generative model",
                "".join(
                    [
                        DIAGRAM,
                        _box(
                            "def",
                            "Generative factorization",
                            _p(
                                "The model HW2 writes down is"
                            ),
                        )
                        + "\\[p_\\theta(x,z_1,z_2)=p_\\theta(z_2)\\,p_\\theta(z_1\\mid z_2)\\,p_\\theta(x\\mid z_1),\\]"
                        + _p(
                            "with conditional independence \\(x\\perp z_2\\mid z_1\\). "
                            "Intuition story: \\(z_2\\) = “digit family,” \\(z_1\\) = “stroke plan,” "
                            "\\(x\\) = pixels. Once strokes are fixed, the family label adds nothing "
                            "about pixels."
                        ),
                        _box(
                            "example",
                            "Warm-up story continued",
                            _p(
                                "Sampling is top-down: draw \\(z_2\\sim p(z_2)\\), then "
                                "\\(z_1\\sim p(z_1\\mid z_2)\\), then \\(x\\sim p(x\\mid z_1)\\). "
                                "That matches the solid arrows in the diagram. Inference will need "
                                "dashed arrows going the other way — approximate posteriors — "
                                "because the true joint posterior is intractable for neural decoders. "
                                "Notice there is no solid arrow from \\(z_2\\) to \\(x\\>: that missing "
                                "edge is exactly \\(x\\perp z_2\\mid z_1\\)."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why conditional independence",
                            _p(
                                "<em>Why:</em> it matches the generative factorization HW2 writes "
                                "down, and it makes reconstruction depend only on \\(z_1\\). Without "
                                "it, every ELBO term would carry both latents and the comparison to "
                                "a one-layer bound gets messier. You need this hop because the "
                                "three-term split’s first term is "
                                "\\(\\mathbb{E}[\\log p(x\\mid z_1)]\\) — that formula is illegal "
                                "unless the independence assumption holds."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, ERMON, TOMCZAK, HW2_PDF],
            ),
            _slide(
                "Hop 1: inference factorization (bottom-up vs ladder)",
                "".join(
                    [
                        _box(
                            "def",
                            "Variational family in HW2",
                            _p(
                                "Inference uses a matching factorization"
                            ),
                        )
                        + "\\[q_\\phi(z_1,z_2\\mid x)=q_\\phi(z_2\\mid x)\\,q_\\phi(z_1\\mid z_2,x).\\]"
                        + _p(
                            "Read left to right: first guess the coarse code from the image, then "
                            "guess the fine code given both the image and the coarse code. Both "
                            "factors are typically diagonal Gaussians with neural means/variances "
                            "(<dfn>amortized inference</dfn>: one encoder network per factor, shared "
                            "across the dataset)."
                        ),
                        _box(
                            "think",
                            "Bottom-up vs top-down / ladder",
                            _p(
                                "A purely bottom-up scheme predicts every latent from \\(x\\) (and "
                                "maybe lower latents) without using the generative prior’s top-down "
                                "structure. Ladder VAEs instead let approximate likelihood "
                                "information correct the generative prior recursively when forming "
                                "\\(q\\) — same generative model, richer inference path "
                                "(Sønderby et al., Fig.&nbsp;1). HW2’s algebra does not force the "
                                "ladder parameterization; it only needs some factorized \\(q\\) of "
                                "the form above. Papers such as "
                                "<cite>Hierarchical VAEs Know What They Don’t Know</cite> "
                                "(arXiv:2102.08248) catalogue bottom-up vs top-down \\(q\\) factorizations "
                                "while still training with an ELBO."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Same joint, richer latent",
                            _p(
                                "Treat \\((z_1,z_2)\\) as one big latent for the ordinary ELBO–KL "
                                "identity; then expand using the factorizations. The inference "
                                "diagram’s dashed arrows are exactly those \\(q\\) factors."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if q ignores z₂ in the fine encoder?",
                            _p(
                                "If \\(q(z_1\\mid z_2,x)=q(z_1\\mid x)\\), you threw away the "
                                "conditional prior’s dependence structure. The fine KL may stay "
                                "large for every \\(z_2\\), hurting \\(\\mathcal L_H\\)."
                            ),
                        ),
                    ]
                ),
                sources=[LADDER, HAVAE, GUIDE, HW2],
            ),
            _slide(
                "Hierarchical ELBO — derivation",
                "".join(
                    [
                        _box(
                            "think",
                            "Start from the pair identity",
                            _p(
                                "Apply the single-latent ELBO–KL identity to the pair "
                                "\\((z_1,z_2)\\). Mentally rename “the latent” to “the pair” and "
                                "copy the same gap equation:"
                            ),
                        )
                        + "\\[\\log p_\\theta(x)=\\mathcal L_H(x)"
                        "+\\mathrm{KL}\\big(q_\\phi(z_1,z_2\\mid x)\\|"
                        "p_\\theta(z_1,z_2\\mid x)\\big),\\]"
                        + _p(
                            "where "
                            "\\(\\mathcal L_H=\\mathbb{E}_q[\\log p(x,z_1,z_2)-\\log q(z_1,z_2\\mid x)]\\). "
                            "Nothing new yet — only a larger latent. The homework’s first ask is "
                            "exactly this recognition: hierarchical ELBO is ordinary ELBO on a "
                            "bigger code."
                        ),
                        _box(
                            "step",
                            "Substitute factorizations",
                            _p(
                                "Plug in "
                                "\\(p=p(z_2)p(z_1\\mid z_2)p(x\\mid z_1)\\) and "
                                "\\(q=q(z_2\\mid x)q(z_1\\mid z_2,x)\\). Expand every log, then "
                                "group terms that depend only on \\(z_2\\), terms that are "
                                "conditional on \\(z_2\\), and leftover reconstruction:"
                            ),
                        )
                        + "\\[\\begin{aligned}\\mathcal L_H="
                        "&\\mathbb{E}_q[\\log p(x\\mid z_1)]"
                        "-\\mathrm{KL}\\big(q(z_2\\mid x)\\| p(z_2)\\big)\\\\"
                        "&-\\mathbb{E}_{q(z_2\\mid x)}"
                        "\\Big[\\mathrm{KL}\\big(q(z_1\\mid z_2,x)\\| p(z_1\\mid z_2)\\big)\\Big]."
                        "\\end{aligned}\\]",
                        _box(
                            "intuition",
                            "Read each line (why)",
                            _p(
                                "<em>Why</em> reconstruction only depends on \\(z_1\\): "
                                "\\(x\\perp z_2\\mid z_1\\), so \\(\\log p(x\\mid z_1)\\) never "
                                "sees \\(z_2\\). "
                                "<em>Why</em> a coarse KL: the "
                                "\\(\\log p(z_2)-\\log q(z_2\\mid x)\\) pieces are exactly the "
                                "definition of \\(\\mathrm{KL}(q(z_2\\mid x)\\| p(z_2))\\). "
                                "<em>Why</em> the outer expectation: the fine-code KL is a function "
                                "of the random coarse code, so the joint forces an average under "
                                "\\(q(z_2\\mid x)\\) — tower property from the hop-2 slide. "
                                "Freezing one \\(z_2\\) would describe a different, degenerate "
                                "inference distribution."
                            ),
                        ),
                        _box(
                            "watch",
                            "Common algebra slip",
                            _p(
                                "Do not replace "
                                "\\(\\mathbb{E}_{q(z_2)}[\\mathrm{KL}(\\cdot\\mid z_2)]\\) by "
                                "\\(\\mathrm{KL}\\) at \\(\\mathbb{E}[z_2]\\). KL is not linear in "
                                "that sense. Also watch signs: both KL terms enter "
                                "\\(\\mathcal L_H\\) with a minus, because they came from "
                                "\\(-\\log q\\) pieces in the ELBO definition."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, HW2, L4, TOMCZAK],
            ),
            _slide(
                "Numerical toy: discrete hierarchical ELBO",
                "".join(
                    [
                        _box(
                            "example",
                            "End-to-end numbers (before the playground)",
                            _p(
                                "Take binary \\(z_2,z_1,x\\) with "
                                "\\(p(z_2)=(\\tfrac12,\\tfrac12)\\), "
                                "\\(p(z_1\\mid z_2=0)=(0.8,0.2)\\), "
                                "\\(p(z_1\\mid z_2=1)=(0.3,0.7)\\), "
                                "\\(p(x=1\\mid z_1=0)=0.1\\), "
                                "\\(p(x=1\\mid z_1=1)=0.8\\). "
                                "There are only eight joint atoms, so you can sum "
                                "\\(p(z_2)p(z_1\\mid z_2)p(x\\mid z_1)\\) by hand to get "
                                "\\(p(x=1)\\). With a variational "
                                "\\(q(z_2\\mid x=1)=(0.4,0.6)\\) and fine conditionals "
                                "\\(q(z_1\\mid z_2,x)\\) that are <em>not</em> equal to "
                                "\\(p(z_1\\mid z_2)\\), the three-term \\(\\mathcal L_H\\) is "
                                "strictly below \\(\\log p(x)\\). The playground on the next slide "
                                "prints recon, coarse KL, averaged fine KL, and the gap so you can "
                                "watch each term move when you edit \\(q\\)."
                            ),
                        ),
                        _box(
                            "intuition",
                            "What to watch for",
                            _p(
                                "<em>Why</em> enumerate? Because with eight joint atoms you can "
                                "compute the exact joint posterior and see the gap equal "
                                "\\(\\mathrm{KL}(q\\|\\text{true joint posterior})\\) — the same "
                                "identity as module 07’s discrete ELBO playground, now with two "
                                "latents. If the printed gap ever goes negative, a sign error crept "
                                "into the three-term split."
                            ),
                        ),
                        _box(
                            "practice",
                            "Before running code",
                            _p(
                                "On paper: if you set "
                                "\\(q(z_1\\mid z_2,x)=p(z_1\\mid z_2)\\) for every \\(z_2\\), "
                                "which term of \\(\\mathcal L_H\\) vanishes? (Answer: the averaged "
                                "fine KL.) Does that make \\(\\mathcal L_H=\\log p\\)? "
                                "Only if the coarse \\(q(z_2\\mid x)\\) also matches the true "
                                "marginal posterior — both factors of the joint must match. "
                                "That is the equality case of the pair identity, not a property of "
                                "the fine KL alone."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, HW2],
            ),
            _slide(
                "Playground: discrete L_H and the gap",
                "".join(
                    [
                        _box(
                            "think",
                            "Run the three-term split",
                            _p(
                                "This Pyodide playground enumerates the toy above, prints "
                                "\\(p(x)\\), \\(\\mathcal L_H\\), and the nonnegative gap. Try "
                                "editing \\(q\\) toward the true posterior factors and watch the "
                                "gap shrink; try a terrible fine conditional and watch "
                                "\\(\\mathbb{E}[\\mathrm{KL}_{\\mathrm{fine}}]\\) dominate."
                            ),
                        ),
                        PLAYGROUND,
                        _box(
                            "result",
                            "Checkpoint",
                            _p(
                                "If gap printed negative, a coding bug crept in — KL terms must "
                                "enter with minus signs in \\(\\mathcal L_H\\). If gap is positive "
                                "and shrinks as \\(q\\to p(\\cdot\\mid x)\\), you have verified the "
                                "identity on a finite support."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, SP_TOWER, SP_KL],
            ),
            _slide(
                "Compare to one-layer bound (HW2 §2.2)",
                "".join(
                    [
                        _box(
                            "think",
                            "Same marginal on z₁, two bounds",
                            _p(
                                "Let \\(q(z_1\\mid x)\\) be the marginal of the variational joint, "
                                "and define the ordinary one-layer ELBO that uses only \\(z_1\\) "
                                "with prior \\(p(z_1)\\):"
                            ),
                        )
                        + "\\[\\mathcal L_M="
                        "\\mathbb{E}_{q(z_1\\mid x)}[\\log p(x\\mid z_1)]"
                        "-\\mathrm{KL}\\big(q(z_1\\mid x)\\| p(z_1)\\big).\\]",
                        _box(
                            "step",
                            "Rewrite q and expand",
                            _p(
                                "Factor \\(q=q(z_1\\mid x)q(z_2\\mid z_1,x)\\) and "
                                "\\(p(z_1,z_2)=p(z_1)p(z_2\\mid z_1)\\). Expanding "
                                "\\(\\mathcal L_H\\) yields"
                            ),
                        )
                        + "\\[\\mathcal L_H=\\mathcal L_M"
                        "-\\mathbb{E}_{q(z_1\\mid x)}"
                        "\\Big[\\mathrm{KL}\\big(q(z_2\\mid z_1,x)\\| p(z_2\\mid z_1)\\big)\\Big].\\]",
                        _box(
                            "intuition",
                            "What this is saying",
                            _p(
                                "The subtracted term is nonnegative, so "
                                "\\(\\mathcal L_H\\le\\mathcal L_M\\). Equality iff "
                                "\\(q(z_2\\mid z_1,x)=p(z_2\\mid z_1)\\) almost everywhere. For "
                                "fixed marginal \\(q(z_1\\mid x)\\), that true conditional is "
                                "exactly the unique maximizer of \\(\\mathcal L_H\\). "
                                "<em>Why</em> this matters for homework and for research intuition: "
                                "adding a second latent does <strong>not</strong> automatically "
                                "raise the ELBO. A bad variational family for "
                                "\\(z_2\\mid z_1,x\\) can make the hierarchical bound "
                                "<em>worse</em> than a carefully tuned one-layer bound. The math is "
                                "honest about that cost — Tomczak §5.5.2.1 makes the same point."
                            ),
                        ),
                        _box(
                            "whatif",
                            "Intractable marginal prior p(z₁)",
                            _p(
                                "Often \\(p(z_1)=\\int p(z_1\\mid z_2)p(z_2)\\,dz_2\\) has no closed "
                                "form, so the one-layer prior KL against \\(p(z_1)\\) is itself "
                                "awkward. HW2 §2.2 asks for a variational representation: for an "
                                "arbitrary positive auxiliary \\(r(z_2\\mid z_1)\\),"
                            )
                            + "\\[\\log p(z_1)"
                            "=\\mathbb{E}_r[\\log p(z_1\\mid z_2)]"
                            "-\\mathrm{KL}(r\\| p(z_2))"
                            "+\\mathrm{KL}(r\\| p(z_2\\mid z_1)).\\]"
                            + _p(
                                "Drop the last nonnegative KL to obtain a lower bound; taking the "
                                "supremum over \\(r\\) recovers \\(\\log p(z_1)\\) exactly at "
                                "\\(r=p(z_2\\mid z_1)\\). That is the ELBO–KL pattern in disguise — "
                                "same algebra as Path B, now aimed at the marginal prior."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, HW2, HW2_PDF, TOMCZAK, MURPHY],
            ),
            _slide(
                "Corner cases, applications, hard practice",
                "".join(
                    [
                        _box(
                            "whatif",
                            "What if q(z₁|z₂,x) is a bad match to p(z₁|z₂)?",
                            _p(
                                "The third term grows and the hierarchical bound can be worse than "
                                "a careful one-layer bound — same message as "
                                "\\(\\mathcal L_H\\le\\mathcal L_M\\)."
                            ),
                        ),
                        _box(
                            "result",
                            "Applications (course + outside)",
                            _p(
                                "Course: HW2 problem 2; Lecture 4’s single-latent slides as the "
                                "template; later diffusion lectures reuse hierarchical latents in a "
                                "different guise. Outside: Ladder VAEs for richer image latents; "
                                "OOD detection papers using hierarchical VAEs; any stacked latent "
                                "model where you must decide whether the variational family matches "
                                "the generative chain."
                            ),
                        ),
                        _box(
                            "practice",
                            "Harder practice (Edinburgh ATML Week 3 — found, not invented)",
                            _p(
                                "Research pack cites Edinburgh ATML Week 3 on the IW-ELBO: show the "
                                "importance-weighted bound is tighter than the ELBO for any "
                                "\\(K\\ge 1\\) using \\(\\log\\)-average \\(\\ge\\) average-\\(\\log\\). "
                                "That argument applies whenever hierarchical posteriors are loose — "
                                "tighter bounds are one response to a large KL gap. Walk through "
                                "the PDF; do not confuse IW-ELBO with inventing a new hierarchical "
                                "identity."
                            ),
                        ),
                        _box(
                            "hwq",
                            "Sample from HW2, problem 2.1 (paraphrase)",
                            _p(
                                "From the joint KL between approximate and true posteriors, prove "
                                "\\(\\log p(x)=\\mathcal L_H+\\mathrm{KL}(q(z_1,z_2\\mid x)\\|"
                                "p(z_1,z_2\\mid x))\\) and derive the three-term ELBO. Then attempt "
                                "2.2’s comparison before opening "
                                "<a href=\"../../hw2/theory-solutions.html\">HW2 theory</a>."
                            ),
                        ),
                    ]
                ),
                sources=[HW2, EDIN_W3, LADDER, ERMON, GUIDE],
            ),
            _slide(
                "Further study / next bridge",
                "".join(
                    [
                        _box(
                            "sources",
                            "Where to read more",
                            _p(
                                "Guide chapter Hierarchical latents (local course narrative); "
                                "Tomczak §5.5.2.1 for the two-level ELBO write-up named on the study "
                                "map; Murphy’s VAE / hierarchical chapter for a second textbook "
                                "voice; Ladder VAE (Sønderby et al.) for the inference-path story; "
                                "Ermon hierarchy blog for stacked-feature intuition; Kingma–Welling "
                                "tutorial (local PDF) for hierarchical remarks. Proof pointer for "
                                "nested expectations: StatProofBook law of total expectation. "
                                "Harder bound practice: Edinburgh ATML Week 3 IW-ELBO PDF."
                            ),
                        ),
                        _box(
                            "result",
                            "Module takeaway",
                            _p(
                                "Carry this three-term split into the exam room:"
                                " \\(\\mathcal L_H=\\mathbb{E}[\\log p(x\\mid z_1)]"
                                "-\\mathrm{KL}(q(z_2\\mid x)\\| p(z_2))"
                                "-\\mathbb{E}_{q(z_2\\mid x)}[\\mathrm{KL}(q(z_1\\mid z_2,x)\\|"
                                "p(z_1\\mid z_2))]\\). "
                                "For fixed \\(q(z_1\\mid x)\\), "
                                "\\(\\mathcal L_H\\le\\mathcal L_M\\) with equality iff the reverse "
                                "conditional matches the true "
                                "\\(p(z_2\\mid z_1)\\). If you can explain the outer expectation "
                                "and that comparison inequality aloud — without saying “by "
                                "theorem” — you are ready for HW2 problem 2."
                            ),
                        ),
                        _box(
                            "further",
                            "Next",
                            _p(
                                "Module 09 normalizing flows — exact likelihood when maps are "
                                "invertible. Hierarchical VAEs still optimize a bound; flows remove "
                                "the bound when the architecture allows a tractable Jacobian. After "
                                "flows, module 10 places every HW2 part on the module map so you "
                                "know when to reopen this deck."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, TOMCZAK, LADDER, SP_TOWER, HW2],
            ),
            _slide(
                "Micro-quiz",
                "".join(
                    [
                        _box(
                            "think",
                            "Check yourself",
                            _p(
                                "Before clicking: write the three-term \\(\\mathcal L_H\\) from "
                                "memory, explain the outer expectation in one sentence, and state "
                                "whether adding a latent automatically raises the ELBO. Then use "
                                "the quiz."
                            ),
                        ),
                        f'<div data-quiz="{json.dumps(QUIZ)}"></div>',
                        _box(
                            "result",
                            "After the quiz",
                            _p(
                                "If the comparison inequality is still fuzzy, re-read the "
                                "\\(\\mathcal L_H\\le\\mathcal L_M\\) slide and redo the discrete "
                                "playground with a deliberately bad "
                                "\\(q(z_2\\mid z_1,x)\\). Next: flows, or homework bridge to place "
                                "problem 2 on the map."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, HW2, LADDER, SP_TOWER],
                quiz=QUIZ,
            ),
        ],
    }


if __name__ == "__main__":
    deck = build()
    print(f"{deck['id']}: {len(deck['slides'])} slides")

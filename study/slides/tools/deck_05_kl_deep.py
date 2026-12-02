#!/usr/bin/env python3
"""Canonical deep-teaching deck for 05-kl (Kullback–Leibler divergence).

Loaded by build_decks.deck_info(). Edit this file, then run build_decks.py.
"""

from __future__ import annotations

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


L2 = {
    "label": "Lecture 2 Foundation (local)",
    "href": "../../lectures/DGM_Presentation-2_Foundation.pdf",
    "kind": "local",
}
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
HW1 = {
    "label": "HW1 theory walkthrough",
    "href": "../../hw1/theory-solutions.html",
    "kind": "local",
}
HW2 = {
    "label": "HW2 theory walkthrough",
    "href": "../../hw2/theory-solutions.html",
    "kind": "local",
}
SP_KL = {
    "label": "StatProofBook — KL definition",
    "href": "https://statproofbook.github.io/D/kl.html",
    "kind": "web",
}
SP_NONNEG = {
    "label": "StatProofBook — KL non-negativity",
    "href": "https://statproofbook.github.io/P/kl-nonneg.html",
    "kind": "web",
}
SP_NONSYM = {
    "label": "StatProofBook — KL non-symmetry",
    "href": "https://statproofbook.github.io/P/kl-nonsymm.html",
    "kind": "web",
}
SP_ENT = {
    "label": "StatProofBook — KL vs entropy",
    "href": "https://statproofbook.github.io/P/kl-ent.html",
    "kind": "web",
}
MACKAY = {
    "label": "MacKay ITILA (PDF)",
    "href": "https://www.inference.org.uk/itprnn/book.pdf",
    "kind": "web",
}
KL1951 = {
    "label": "Kullback & Leibler 1951 (JSTOR)",
    "href": "https://www.jstor.org/stable/2236703",
    "kind": "web",
}
V_3B1B = {
    "label": "3Blue1Brown — But what is cross-entropy?",
    "href": "https://www.youtube.com/watch?v=GlYgs6v2YfU",
    "kind": "video",
}

PMF_SVG = """
<figure class="figure media">
<svg viewBox="0 0 420 220" width="100%" role="img" aria-label="Bar chart of Binomial(2,1/2) versus Uniform on 0,1,2">
  <rect x="0" y="0" width="420" height="220" fill="#f7f4ef"/>
  <text x="210" y="22" text-anchor="middle" font-family="Georgia, serif" font-size="14">Two pmfs on {0,1,2}</text>
  <!-- axes -->
  <line x1="50" y1="180" x2="390" y2="180" stroke="#333" stroke-width="1.5"/>
  <line x1="50" y1="180" x2="50" y2="40" stroke="#333" stroke-width="1.5"/>
  <!-- P = Bin(2,1/2): 1/4, 1/2, 1/4  scale: 1.0 -> 120px -->
  <rect x="70" y="150" width="28" height="30" fill="#2a6f97" opacity="0.9"/>
  <rect x="180" y="120" width="28" height="60" fill="#2a6f97" opacity="0.9"/>
  <rect x="290" y="150" width="28" height="30" fill="#2a6f97" opacity="0.9"/>
  <!-- Q = Uniform: 1/3 each ~40px -->
  <rect x="102" y="140" width="28" height="40" fill="#c45c26" opacity="0.85"/>
  <rect x="212" y="140" width="28" height="40" fill="#c45c26" opacity="0.85"/>
  <rect x="322" y="140" width="28" height="40" fill="#c45c26" opacity="0.85"/>
  <text x="84" y="198" text-anchor="middle" font-size="12" font-family="sans-serif">0</text>
  <text x="194" y="198" text-anchor="middle" font-size="12" font-family="sans-serif">1</text>
  <text x="304" y="198" text-anchor="middle" font-size="12" font-family="sans-serif">2</text>
  <text x="84" y="145" text-anchor="middle" font-size="10" fill="#2a6f97">1/4</text>
  <text x="194" y="115" text-anchor="middle" font-size="10" fill="#2a6f97">1/2</text>
  <text x="304" y="145" text-anchor="middle" font-size="10" fill="#2a6f97">1/4</text>
  <text x="116" y="135" text-anchor="middle" font-size="10" fill="#c45c26">1/3</text>
  <text x="226" y="135" text-anchor="middle" font-size="10" fill="#c45c26">1/3</text>
  <text x="336" y="135" text-anchor="middle" font-size="10" fill="#c45c26">1/3</text>
  <rect x="50" y="55" width="12" height="12" fill="#2a6f97"/>
  <text x="68" y="65" font-size="12" font-family="sans-serif">P = Bin(2, 1/2)</text>
  <rect x="200" y="55" width="12" height="12" fill="#c45c26"/>
  <text x="218" y="65" font-size="12" font-family="sans-serif">Q = Uniform{0,1,2}</text>
</svg>
<div class="cap">StatProofBook non-symmetry example: same support, different heights — KL(P||Q) averages log(p/q) under P, so the tall middle bar of P is weighted more than under Q.</div>
</figure>
"""

PLAYGROUND = """<pre class="playground">import math

# StatProofBook example: P = Bin(2, 1/2), Q = Uniform on {0,1,2}
p = [1 / 4, 1 / 2, 1 / 4]
q = [1 / 3, 1 / 3, 1 / 3]

def kl(a, b):
    # Discrete KL(a || b) in nats. Skip 0 * log(...) terms.
    total = 0.0
    for ai, bi in zip(a, b):
        if ai == 0:
            continue  # 0 log 0 convention -&gt; contribute 0
        if bi == 0:
            return float("inf")  # support mismatch
        total += ai * math.log(ai / bi)
    return total

print("KL(P||Q) =", round(kl(p, q), 4), "nats")
print("KL(Q||P) =", round(kl(q, p), 4), "nats")
print("check: 0.5*log(9/8) =", round(0.5 * math.log(9 / 8), 4))
print("check: (1/3)*log(32/27) =", round((1 / 3) * math.log(32 / 27), 4))
</pre>"""

QUIZ = [
    {
        "q": "For discrete distributions on the same finite alphabet, KL(P||Q) equals which expression?",
        "choices": [
            "H(P) − H(P,Q)",
            "H(P,Q) − H(P)",
            "H(Q) − H(P)",
            "∑_x log(p(x)/q(x))",
        ],
        "answer": "H(P,Q) − H(P)",
        "why": "Cross-entropy H(P,Q)=E_P[-log q] and entropy H(P)=E_P[-log p], so their difference is E_P[log(p/q)] = KL(P||Q).",
    },
    {
        "q": "In the Bin(2,1/2) vs Uniform{0,1,2} example (natural log), which statement is true?",
        "choices": [
            "KL(P||Q) = KL(Q||P) ≈ 0.057",
            "KL(P||Q) ≈ 0.0589 and KL(Q||P) ≈ 0.0566, so they differ",
            "Both KLs are exactly 0 because supports match",
            "KL(P||Q) is infinite because P has a peak at 1",
        ],
        "answer": "KL(P||Q) ≈ 0.0589 and KL(Q||P) ≈ 0.0566, so they differ",
        "why": "Working the sums gives (1/2)log(9/8)≈0.0589 versus (1/3)log(32/27)≈0.0566. Matching supports only makes KL finite, not zero or symmetric.",
    },
    {
        "q": "Why can KL(q_φ(z|x) || p(z)) become +∞ in a badly chosen VAE pair?",
        "choices": [
            "Because KL is always infinite for continuous latents",
            "Because the ELBO subtracts KL, so infinity is the training goal",
            "If q puts positive mass where p is zero (support mismatch), log(q/p) blows up under the q-average",
            "Only if the encoder mean μ is nonzero",
        ],
        "answer": "If q puts positive mass where p is zero (support mismatch), log(q/p) blows up under the q-average",
        "why": "KL averages log(q/p) under q. Wherever q>0 and p=0 the ratio is undefined/infinite. Full-support Gaussians avoid this; truncated or discrete mismatches may not.",
    },
    {
        "q": "Using natural log, KL is measured in nats. How do you convert to bits?",
        "choices": [
            "Multiply by log(2)",
            "Divide by ln(2) (i.e. change-of-base)",
            "Add log(2)",
            "You cannot convert; bits and nats are unrelated",
        ],
        "answer": "Divide by ln(2) (i.e. change-of-base)",
        "why": "log_2(u) = ln(u)/ln(2), so every log in the KL sum/integral scales by 1/ln(2). Course homework usually stays in nats.",
    },
]


def build() -> dict[str, Any]:
    return {
        "id": "05-kl",
        "title": "KL divergence",
        "slides": [
            # --- 1 Orient ---
            _slide(
                "What is this asking? (orient)",
                "".join(
                    [
                        _box(
                            "think",
                            "What is this asking?",
                            _p(
                                "In generative models we constantly compare two distributions: a model density "
                                "we can sample or evaluate, and a target we care about (data, a prior, a posterior). "
                                "I want a single number that says “how different is using <em>this</em> density when "
                                "reality is <em>that</em> one?” — not a vague distance, but a directed cost with a "
                                "clear probabilistic reading."
                            )
                            + _p(
                                "That number is the <strong>Kullback–Leibler divergence</strong> (KL). This module "
                                "builds it slowly: first the hop-1/2 language (expectation, log-mass, support, "
                                "entropy), then the definition, a full numeric example, why it is nonnegative, "
                                "why it is not symmetric, and how the diagonal-Gaussian formula used in VAEs falls out."
                            ),
                        ),
                        _box(
                            "prereq",
                            "Two-hop map (why these first)",
                            _p(
                                "<strong>Hop 0:</strong> KL itself. <strong>Hop 1:</strong> expectation under a "
                                "distribution; log-density / probability mass; support / absolute continuity; "
                                "cross-entropy and Shannon entropy. <strong>Hop 2:</strong> sum/integral as "
                                "expectation; bits vs nats; a local derivation of Jensen for concave log; "
                                "the 0 log 0 convention. You need hop 1–2 because the KL formula is literally "
                                "“average a log-ratio under one measure,” and every failure mode (∞, units, "
                                "asymmetry) lives in those ingredients."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary (preview)",
                            _p(
                                "We will define each term on first use in the next slides. Preview: a "
                                "<em>probability mass function</em> (pmf) assigns probabilities to discrete outcomes; "
                                "a <em>density</em> does the continuous analogue; an <em>expectation</em> is a "
                                "weighted average under a chosen distribution."
                            ),
                        ),
                    ]
                ),
                sources=[L2, SP_KL, MACKAY, GUIDE],
            ),
            # --- 2 History ---
            _slide(
                "History: Kullback &amp; Leibler (1951)",
                "".join(
                    [
                        _box(
                            "think",
                            "Where did this idea show up?",
                            _p(
                                "Before jumping into formulas, it helps to know that KL was not invented for "
                                "neural nets. Solomon Kullback and Richard Leibler (1951), in “On information and "
                                "sufficiency,” introduced what they called <em>discrimination information</em>: a "
                                "way to measure how much one probability law distinguishes itself from another for "
                                "the purpose of statistical inference and sufficiency."
                            )
                            + _p(
                                "The same quantity is also called <em>relative entropy</em> (MacKay’s preferred "
                                "name in <cite>Information Theory, Inference, and Learning Algorithms</cite>). "
                                "In modern ML it reappears as a training penalty: push an approximate posterior "
                                "toward a prior (VAEs), or measure how a fitted density wastes bits relative to "
                                "the true one (compression / density estimation)."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: ELBO (before we need it)",
                            _p(
                                "The <strong>ELBO</strong> (evidence lower bound) is a lower bound on "
                                "\\(\\log p_\\theta(x)\\) used to train latent-variable models such as VAEs. "
                                "One common writing is "
                                "\\(\\mathrm{ELBO}=\\mathbb{E}_{q_\\phi(z\\mid x)}[\\log p_\\theta(x\\mid z)]"
                                "-\\mathrm{KL}(q_\\phi(z\\mid x)\\| p(z))\\): a reconstruction-style term minus a "
                                "KL that keeps the encoder close to the prior. We only need the name now so that "
                                "“ELBO uses directed KL” is not a mysterious acronym later; the derivation lives "
                                "in Lecture 4 / HW2."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why the history matters for reading formulas",
                            _p(
                                "<em>Why</em> keep the directed notation KL(P‖Q) instead of a symmetric “distance”? "
                                "Because the 1951 motivation was asymmetric by design: one distribution is the "
                                "“true” sampling law, the other is a hypothesis or code. That same asymmetry is "
                                "exactly what the KL term inside the VAE ELBO inherits: we average under "
                                "\\(q_\\phi\\), with the prior in the denominator."
                            ),
                        ),
                        _box(
                            "result",
                            "Takeaway",
                            _p(
                                "KL = relative entropy = discrimination information. Inventors: Kullback &amp; "
                                "Leibler (1951). Course use: Lecture 2 foundations → Lecture 4 ELBO regularizer."
                            ),
                        ),
                    ]
                ),
                sources=[KL1951, MACKAY, L2, L4],
            ),
            # --- 3 Hop1 expectation ---
            _slide(
                "Hop 1: expectation under a distribution",
                "".join(
                    [
                        _box(
                            "think",
                            "Orient — why pause on averages?",
                            _p(
                                "Every KL formula you will write is an average of a log-ratio. If the word "
                                "“expectation” is still a little fuzzy, the later algebra will feel like symbol "
                                "pushing. So we slow down here: what is being averaged, under which weights, and "
                                "what happens when those weights change."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: expectation",
                            _p(
                                "The <strong>expectation</strong> of a function \\(f\\) under a discrete distribution "
                                "with pmf \\(p\\) is \\(\\mathbb{E}_{x\\sim p}[f(x)]=\\sum_x p(x)\\,f(x)\\). "
                                "Continuously, replace the sum by \\(\\int p(x)f(x)\\,dx\\) when a density exists. "
                                "It is just a weighted average: weights are the probabilities (or density mass). "
                                "Nothing mysterious is being “taken” — you multiply each outcome’s value by how "
                                "often that outcome occurs under the chosen law, then add."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up (toy numbers)",
                            _p(
                                "Let outcomes be \\(\\{0,1\\}\\) with \\(p(0)=0.2\\), \\(p(1)=0.8\\), and "
                                "\\(f(x)=x^2\\). Then \\(\\mathbb{E}_p[f]=0.2\\cdot 0+0.8\\cdot 1=0.8\\). "
                                "If instead I average under \\(q\\) with \\(q(0)=q(1)=1/2\\), I get "
                                "\\(0.5\\cdot 0+0.5\\cdot 1=0.5\\). <em>Same function, different average</em> — "
                                "because the weights changed. Write both sums out loud once: “two-tenths of zero "
                                "plus eight-tenths of one” versus “half of zero plus half of one.” That verbal "
                                "habit is exactly how you should expand a KL sum later."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why KL needs this",
                            _p(
                                "KL is not “add up log ratios with equal weights.” It is "
                                "\\(\\mathbb{E}_{x\\sim P}[\\log(p(x)/q(x))]\\): the average is taken under "
                                "<em>one</em> of the two distributions. Mixing up which measure you average under "
                                "swaps KL(P‖Q) for something else (and is a common homework slip). You need this "
                                "hop because the directed story — “truth is \\(P\\), code is \\(Q\\)” — lives "
                                "entirely in the choice of weights."
                            ),
                        ),
                        _box(
                            "whatif",
                            "Corner / what if",
                            _p(
                                "What if \\(f\\) is infinite on a set of positive probability? Then the expectation "
                                "can be \\(+\\infty\\). That is exactly how support mismatches make KL infinite "
                                "later: the log-ratio plays the role of \\(f\\). What if some outcomes have "
                                "\\(p(x)=0\\)? They contribute nothing to an expectation under \\(p\\), even if "
                                "\\(f\\) is huge there — that is the seed of the 0 log 0 convention."
                            ),
                        ),
                    ]
                ),
                sources=[L2, MACKAY, GUIDE],
            ),
            # --- 4 Hop2 integral as expectation ---
            _slide(
                "Hop 2: sum / integral as expectation",
                "".join(
                    [
                        _box(
                            "think",
                            "Why this hop exists",
                            _p(
                                "You need this because textbooks write KL both as "
                                "\\(\\sum p\\log(p/q)\\) and as \\(\\mathbb{E}_p[\\log(p/q)]\\). Those are not two "
                                "definitions — they are the same object once you remember that a sum against "
                                "\\(p(x)\\) <em>is</em> an expectation. Hop 2 is the translation dictionary "
                                "between “summation notation” and “expectation notation,” so you stop wondering "
                                "which one is official."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: indicator and rewriting sums",
                            _p(
                                "An <strong>indicator</strong> \\(\\mathbf{1}_A(x)\\) is 1 when \\(x\\in A\\) and 0 "
                                "otherwise. Probabilities themselves are expectations of indicators: "
                                "\\(\\Pr(X\\in A)=\\mathbb{E}[\\mathbf{1}_A(X)]\\). More generally, any "
                                "\\(\\sum_x p(x)g(x)\\) is already \\(\\mathbb{E}_p[g]\\) — there is nothing extra "
                                "to “apply.” Continuously, \\(\\int p(x)g(x)\\,dx\\) is the same rewrite with an "
                                "integral sign. If a proof swaps freely between \\(\\sum\\) and \\(\\mathbb{E}\\), "
                                "they are using exactly this dictionary."
                            ),
                        ),
                        _p(
                            "So the discrete KL line \\(\\sum_x p(x)\\log\\frac{p(x)}{q(x)}\\) is literally "
                            "the definition of \\(\\mathbb{E}_{x\\sim p}\\big[\\log\\frac{p(x)}{q(x)}\\big]\\). "
                            "In the continuous case the same story holds with integrals: "
                            "\\(\\int p(x)\\log\\frac{p(x)}{q(x)}\\,dx=\\mathbb{E}_{x\\sim p}\\big[\\log\\frac{p(x)}{q(x)}\\big]\\), "
                            "provided the integral exists. <em>Why</em> bother saying both? Because VAE notes "
                            "almost always write the expectation form, while discrete homework examples expand "
                            "the sum term-by-term — same object, different clothes."
                        ),
                        _box(
                            "example",
                            "Tiny rewrite worked out",
                            _p(
                                "Take three outcomes with weights \\((1/3,1/3,1/3)\\) and "
                                "\\(g(x)=\\log(3p(x))\\). The sum "
                                "\\(\\sum_{x=0}^2 \\tfrac13 g(x)\\) is already "
                                "\\(\\mathbb{E}_{x\\sim U}[g(X)]\\). No new operator appeared — we just named "
                                "the weighted average. If tomorrow’s slide writes "
                                "\\(\\mathbb{E}_U[\\log(3p(X))]\\), you should be able to expand it back into "
                                "three explicit terms without hesitation."
                            ),
                        ),
                        _box(
                            "practice",
                            "Practice",
                            _p(
                                "Rewrite \\(\\sum_{x=0}^2 \\tfrac13 \\log(3p(x))\\) as an expectation under the "
                                "uniform distribution on \\(\\{0,1,2\\}\\). (Answer shape: "
                                "\\(\\mathbb{E}_{x\\sim U}[\\log(3p(x))]\\).) Then expand it again as three "
                                "terms to check you can go both directions."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if the density is only a density w.r.t. another measure?",
                            _p(
                                "Advanced note (optional): absolute continuity talks about when a density "
                                "exists relative to a base measure. For this course, “both Gaussians on "
                                "\\(\\mathbb{R}^d\\)” is enough; we return to support carefully two slides down. "
                                "The takeaway for now: if someone writes an integral KL, they are still just "
                                "averaging a log-ratio under \\(p\\)."
                            ),
                        ),
                    ]
                ),
                sources=[SP_KL, MACKAY, L2],
            ),
            # --- 5 Hop1 log-density + Hop2 bits/nats ---
            _slide(
                "Hop 1–2: log-mass, log-density, bits vs nats",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: pmf, density, log-probability",
                            _p(
                                "A <strong>probability mass function</strong> \\(p(x)\\) for a discrete variable "
                                "satisfies \\(p(x)\\ge 0\\) and \\(\\sum_x p(x)=1\\). A <strong>probability density "
                                "function</strong> \\(p(x)\\) for a continuous variable satisfies \\(p(x)\\ge 0\\) "
                                "and \\(\\int p(x)\\,dx=1\\); probabilities of intervals are integrals of \\(p\\). "
                                "The <strong>log-probability</strong> (log-mass or log-density) is simply "
                                "\\(\\log p(x)\\) — useful because products become sums and because information "
                                "content is defined with a log."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up",
                            _p(
                                "Bernoulli(\\(\\theta\\)): \\(\\log p(1)=\\log\\theta\\), \\(\\log p(0)=\\log(1-\\theta)\\). "
                                "If \\(\\theta=0.9\\), then \\(\\log p(1)\\approx -0.105\\) nats (natural log), "
                                "while \\(\\log p(0)\\approx -2.30\\) nats — rare events contribute large "
                                "negative log-prob, i.e. large surprise."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: nats vs bits (change of base)",
                            _p(
                                "If \\(\\log\\) is the natural logarithm \\(\\ln\\), information quantities are in "
                                "<strong>nats</strong>. If \\(\\log_2\\) is used, they are in <strong>bits</strong>. "
                                "Change of base: \\(\\log_2 u=\\ln u/\\ln 2\\), so "
                                "\\(\\mathrm{KL}_{\\mathrm{bits}}=\\mathrm{KL}_{\\mathrm{nats}}/\\ln 2\\). "
                                "Course homework uses nats unless told otherwise."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why logs appear inside KL",
                            _p(
                                "<em>Why</em> \\(\\log(p/q)\\) rather than \\(p-q\\)? Because probabilities multiply "
                                "along independent coordinates, and the log turns that into an additive cost — "
                                "matching the coding / surprise interpretation (MacKay; 3Blue1Brown’s "
                                "cross-entropy story)."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if someone mixes bases mid-derivation?",
                            _p(
                                "Then numerical constants (like the \\(\\tfrac12\\) in Gaussian KL) still match only "
                                "if every log uses the same base. Mixing \\(\\log_2\\) in one term and \\(\\ln\\) in "
                                "another silently breaks the algebra."
                            ),
                        ),
                    ]
                ),
                sources=[MACKAY, SP_KL, L2, V_3B1B],
                videos=[V_3B1B],
            ),
            # --- 6 Support + 0 log 0 ---
            _slide(
                "Hop 1–2: support, absolute continuity, 0 log 0",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: support",
                            _p(
                                "The <strong>support</strong> of a discrete distribution is the set of outcomes "
                                "with positive probability, \\(\\{x:p(x)&gt;0\\}\\). For a continuous density, "
                                "informally it is where the density is positive (more rigorously: the smallest "
                                "closed set of probability 1)."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: absolute continuity (course-level)",
                            _p(
                                "We say \\(P\\) is <strong>absolutely continuous</strong> w.r.t. \\(Q\\) (written "
                                "\\(P\\ll Q\\)) when every set that \\(Q\\) calls null is also null under \\(P\\). "
                                "Practically for KL: if \\(P\\) puts mass where \\(Q\\) has zero mass/density, "
                                "the ratio \\(p/q\\) is undefined or infinite and KL(P‖Q) is taken to be "
                                "\\(+\\infty\\)."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: 0 log 0 convention",
                            _p(
                                "By convention (StatProofBook / MacKay), terms of the form "
                                "\\(0\\cdot\\log 0\\) in the KL sum are treated as \\(0\\). Intuition: "
                                "\\(\\lim_{t\\downarrow 0}t\\log t=0\\), so empty outcomes contribute nothing. "
                                "But \\(p&gt;0\\) with \\(q=0\\) is <em>not</em> covered by that convention — "
                                "that case yields \\(+\\infty\\)."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up",
                            _p(
                                "Let \\(P\\) put mass \\((1/2,1/2)\\) on \\(\\{0,1\\}\\) and \\(Q\\) put mass 1 on "
                                "\\(\\{0\\}\\). Then KL(P‖Q)=\\(+\\infty\\) because at \\(x=1\\) we have "
                                "\\(p=1/2\\), \\(q=0\\). Meanwhile KL(Q‖P) is finite: only the \\(x=0\\) term "
                                "appears under \\(Q\\)."
                            ),
                        ),
                        _box(
                            "watch",
                            "VAE corner",
                            _p(
                                "This is why encoder and prior families are usually chosen with matching "
                                "full support on \\(\\mathbb{R}^d\\) (diagonal Gaussians vs standard normal). "
                                "A discrete latent with a continuous prior can make the KL term infinite or force "
                                "a different divergence."
                            ),
                        ),
                    ]
                ),
                sources=[SP_KL, MACKAY, L4],
            ),
            # --- 7 Cross-entropy & entropy ---
            _slide(
                "Hop 1: Shannon entropy and cross-entropy",
                "".join(
                    [
                        _box(
                            "def",
                            "Glossary: Shannon entropy",
                            _p(
                                "The <strong>Shannon entropy</strong> of a discrete distribution \\(P\\) is "
                                "\\(H(P)=\\mathbb{E}_{x\\sim P}[-\\log p(x)]=-\\sum_x p(x)\\log p(x)\\). "
                                "It is the average surprise of samples from \\(P\\) when you already know \\(P\\)."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: cross-entropy",
                            _p(
                                "The <strong>cross-entropy</strong> of \\(Q\\) relative to samples from \\(P\\) is "
                                "\\(H(P,Q)=\\mathbb{E}_{x\\sim P}[-\\log q(x)]=-\\sum_x p(x)\\log q(x)\\). "
                                "It is the average surprise if the true sampler is \\(P\\) but you score events "
                                "with \\(Q\\)’s log-probabilities (as if you designed a code for \\(Q\\))."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up",
                            _p(
                                "Fair coin \\(P\\): \\(H(P)=-2\\cdot(\\tfrac12\\log\\tfrac12)=\\log 2\\) "
                                "(1 bit if \\(\\log_2\\), or \\(\\ln 2\\) nats). If \\(Q\\) is Bern(0.9), "
                                "cross-entropy \\(H(P,Q)=-\\tfrac12\\log 0.9-\\tfrac12\\log 0.1\\) is larger than "
                                "\\(H(P)\\) — you waste surprise by using the wrong code."
                            ),
                        ),
                        _p(
                            "Algebraic bridge (no new assumptions): "
                            "\\["
                            "\\mathrm{KL}(P\\|Q)"
                            "=\\mathbb{E}_P[\\log p-\\log q]"
                            "=\\mathbb{E}_P[-\\log q]-\\mathbb{E}_P[-\\log p]"
                            "=H(P,Q)-H(P)."
                            "\\]"
                            "So KL is exactly “extra average surprise from using \\(Q\\) instead of the true \\(P\\).” "
                            "That is the compression reading: wasted nats (or bits)."
                        ),
                        _box(
                            "intuition",
                            "Why this helps",
                            _p(
                                "<em>Why</em> teach entropy before finishing KL? Because once you see "
                                "KL = cross-entropy − entropy, asymmetry is obvious (swap \\(P\\) and \\(Q\\) and "
                                "both terms change), and the 3Blue1Brown video’s language matches the algebra."
                            ),
                        ),
                    ]
                ),
                sources=[SP_ENT, MACKAY, V_3B1B, L2],
                videos=[V_3B1B],
            ),
            # --- 8 Warm-up Bernoullis ---
            _slide(
                "Warm-up: two Bernoullis (feel the asymmetry)",
                "".join(
                    [
                        _box(
                            "think",
                            "Orient",
                            _p(
                                "Before the “official” definition slide, compute a tiny KL by hand so the "
                                "expectation-of-log-ratio story is numeric, not abstract."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up — term-by-term arithmetic",
                            _p(
                                "Let \\(p=\\mathrm{Bern}(0.5)\\) and \\(q=\\mathrm{Bern}(0.9)\\). Outcomes are "
                                "\\(\\{0,1\\}\\) with \\(p(1)=0.5\\), \\(q(1)=0.9\\) (and complements on 0). "
                                "Using natural log (nats), expand each sum carefully — do not jump to a "
                                "calculator until the algebra is written."
                            )
                            + _p(
                                "KL(p‖q), under the fair coin. At \\(x=1\\): weight \\(0.5\\), ratio "
                                "\\(0.5/0.9=5/9\\), contribution \\(0.5\\ln(5/9)\\). With "
                                "\\(\\ln(5/9)\\approx -0.588\\), that piece is ≈ \\(-0.294\\). "
                                "At \\(x=0\\): weight \\(0.5\\), ratio \\(0.5/0.1=5\\), contribution "
                                "\\(0.5\\ln 5\\). With \\(\\ln 5\\approx 1.609\\), that piece is ≈ \\(0.805\\). "
                                "Add: \\(-0.294+0.805\\approx 0.511\\) nats."
                            )
                            + "\\["
                            "\\begin{aligned}"
                            "\\mathrm{KL}(p\\|q)"
                            "&=0.5\\ln\\frac{0.5}{0.9}+0.5\\ln\\frac{0.5}{0.1}"
                            "=0.5\\ln\\frac{5}{9}+0.5\\ln 5"
                            "\\approx 0.511\\ \\mathrm{nats},\\\\"
                            "\\mathrm{KL}(q\\|p)"
                            "&=0.9\\ln\\frac{0.9}{0.5}+0.1\\ln\\frac{0.1}{0.5}"
                            "=0.9\\ln 1.8+0.1\\ln 0.2"
                            "\\approx 0.368\\ \\mathrm{nats}."
                            "\\end{aligned}"
                            "\\]"
                            + _p(
                                "Reverse direction under \\(q\\): "
                                "\\(0.9\\ln(0.9/0.5)=0.9\\ln 1.8\\approx 0.9\\times 0.588\\approx 0.529\\), "
                                "and \\(0.1\\ln(0.1/0.5)=0.1\\ln 0.2\\approx 0.1\\times(-1.609)\\approx -0.161\\). "
                                "Sum ≈ \\(0.368\\) nats. Same pair, different order, different numbers — "
                                "already not a metric."
                            )
                            + _p(
                                "<em>Why</em> a blog post might quote ~0.74: that is roughly "
                                "\\(0.511/\\ln 2\\), i.e. the first KL converted to <em>bits</em>, not "
                                "\\(\\mathrm{KL}(q\\|p)\\) in nats. Units matter. "
                                "<em>Why</em> \\(\\mathrm{KL}(p\\|q)\\) is larger here: under fair "
                                "\\(p\\), half the weight sits on the rare-under-\\(q\\) outcome "
                                "\\(x=0\\) where \\(q(0)=0.1\\), so \\(\\log(p/q)\\) spikes; under "
                                "\\(q\\), that outcome only gets weight 0.1."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why the order matters in VAEs",
                            _p(
                                "<em>Why:</em> the ELBO (evidence lower bound, defined on the history slide) "
                                "uses \\(\\mathrm{KL}(q_\\phi(z\\mid x)\\| p(z))\\). "
                                "You average under the encoder \\(q_\\phi\\) (the distribution you actually sample "
                                "latents from). The prior sits in the denominator of the log-ratio. "
                                "Swapping to \\(\\mathrm{KL}(p\\| q)\\) would be a different variational "
                                "story — not what the usual ELBO derivation produces."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if p=q? What if θ→0?",
                            _p(
                                "If \\(p=q\\), every log-ratio is \\(\\log 1=0\\), so both KL directions are 0. "
                                "That sanity check must survive every closed-form specialization later "
                                "(diagonal Gaussian vs \\(\\mathcal{N}(0,I)\\) included). "
                                "What if we keep \\(p=\\mathrm{Bern}(1/2)\\) but send "
                                "\\(q=\\mathrm{Bern}(\\theta)\\) with \\(\\theta\\to 0\\)? Then the \\(x=1\\) "
                                "term of KL(p‖q) contains \\(\\ln(0.5/\\theta)\\to+\\infty\\), so KL blows up: "
                                "a fair coin cannot be scored by a code that almost never allows heads."
                            ),
                        ),
                        _box(
                            "practice",
                            "Hand check",
                            _p(
                                "Recompute \\(\\mathrm{KL}(p\\|q)\\) with \\(\\log_2\\) instead of "
                                "\\(\\ln\\). You should get about \\(0.511/\\ln 2\\approx 0.74\\) bits. "
                                "Same asymmetry still holds after the unit change."
                            ),
                        ),
                    ]
                ),
                sources=[L2, SP_KL, GUIDE],
            ),
            # --- 9 KL definition ---
            _slide(
                "Hop 0: KL as expected log-ratio",
                "".join(
                    [
                        _box(
                            "think",
                            "Putting the hops together",
                            _p(
                                "We now have: an expectation under a chosen measure; a log of a probability "
                                "mass/density; and a warning about support. KL is simply those pieces glued together. "
                                "Nothing in the definition is a new operation — it is a named packaging of hop-1 ideas."
                            ),
                        ),
                        _box(
                            "def",
                            "Definition (discrete and continuous)",
                            _p(
                                "Following the Book of Statistical Proofs / MacKay: for discrete \\(P,Q\\) with "
                                "masses \\(p,q\\),"
                            )
                            + "\\["
                            "\\mathrm{KL}(P\\|Q)=\\sum_{x}p(x)\\log\\frac{p(x)}{q(x)}"
                            "=\\mathbb{E}_{x\\sim P}\\Big[\\log\\frac{p(x)}{q(x)}\\Big],"
                            "\\]"
                            + _p(
                                "and for continuous densities,"
                            )
                            + "\\["
                            "\\mathrm{KL}(P\\|Q)=\\int p(x)\\log\\frac{p(x)}{q(x)}\\,dx,"
                            "\\]"
                            + _p(
                                "with the 0 log 0 convention, and \\(+\\infty\\) if \\(P\\not\\ll Q\\). "
                                "Some authors write \\(D_{\\mathrm{KL}}(P\\|Q)\\) or call it relative entropy; "
                                "same object."
                            ),
                        ),
                        _box(
                            "example",
                            "Sanity check before properties",
                            _p(
                                "If \\(P=Q\\), every ratio is 1, every log is 0, so KL=0. If you accidentally "
                                "average under \\(Q\\) while writing \\(\\log(p/q)\\), you are no longer computing "
                                "KL(P‖Q) — that slip swaps the story (and often the homework points)."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Reading the formula",
                            _p(
                                "Average under \\(P\\): “if truth is \\(P\\), how costly is pretending the law is "
                                "\\(Q\\)?” Expanding gives cross-entropy minus entropy: "
                                "\\(H(P,Q)-H(P)\\). <em>Why</em> that expansion? "
                                "\\(\\log(p/q)=\\log p-\\log q\\), and expectation is linear."
                            ),
                        ),
                        _box(
                            "result",
                            "Takeaway",
                            _p(
                                "KL is an expectation of a log-density ratio, directed from the sampling "
                                "distribution in the first argument toward the reference in the second."
                            ),
                        ),
                    ]
                ),
                sources=[SP_KL, MACKAY, L2, GUIDE],
            ),
            # --- 10 Numeric Binomial vs Uniform + SVG ---
            _slide(
                "Numerical example: Bin(2,½) vs Uniform{0,1,2}",
                "".join(
                    [
                        _box(
                            "think",
                            "What we will compute",
                            _p(
                                "StatProofBook’s non-symmetry page uses a concrete pair on "
                                "\\(\\{0,1,2\\}\\). We work every arithmetic step — no skipping to the decimal."
                            ),
                        ),
                        PMF_SVG,
                        _box(
                            "example",
                            "Masses, then each log term in words",
                            _p(
                                "Let \\(P=\\mathrm{Bin}(2,1/2)\\), so "
                                "\\(p(0)=1/4\\), \\(p(1)=1/2\\), \\(p(2)=1/4\\). "
                                "Let \\(Q\\) be uniform on \\(\\{0,1,2\\}\\), so \\(q(x)=1/3\\) for each \\(x\\). "
                                "Before compacting the algebra, narrate every contribution under \\(P\\):"
                            )
                            + _p(
                                "At \\(x=0\\): weight \\(1/4\\), ratio \\((1/4)/(1/3)=3/4\\), so the term is "
                                "\\(\\tfrac14\\log(3/4)\\). Because \\(3/4&lt;1\\), this log is negative — "
                                "\\(P\\) puts less mass here than \\(Q\\), so the log-ratio pulls the sum down."
                            )
                            + _p(
                                "At \\(x=1\\): weight \\(1/2\\), ratio \\((1/2)/(1/3)=3/2\\), so the term is "
                                "\\(\\tfrac12\\log(3/2)\\). Now \\(3/2&gt;1\\), so the log is positive and — "
                                "because half of \\(P\\)’s mass sits here — this is the dominant push upward "
                                "(look at the tall blue bar in the SVG)."
                            )
                            + _p(
                                "At \\(x=2\\): same as \\(x=0\\) by symmetry of Bin(2,½): another "
                                "\\(\\tfrac14\\log(3/4)\\). Only after writing those three sentences do we "
                                "compact: the two end terms share a log, so "
                                "\\(\\tfrac14+\\tfrac14=\\tfrac12\\) multiplies \\(\\log(3/4)\\)."
                            ),
                        ),
                        _p(
                            "Compact form of the same sum:"
                            "\\["
                            "\\begin{aligned}"
                            "\\mathrm{KL}(P\\|Q)"
                            "&=\\tfrac14\\log\\frac{1/4}{1/3}"
                            "+\\tfrac12\\log\\frac{1/2}{1/3}"
                            "+\\tfrac14\\log\\frac{1/4}{1/3}\\\\"
                            "&=\\tfrac14\\log\\tfrac34"
                            "+\\tfrac12\\log\\tfrac32"
                            "+\\tfrac14\\log\\tfrac34"
                            "=\\tfrac12\\log\\tfrac34+\\tfrac12\\log\\tfrac32\\\\"
                            "&=\\tfrac12\\log\\Big(\\tfrac34\\cdot\\tfrac32\\Big)"
                            "=\\tfrac12\\log\\tfrac98"
                            "\\approx 0.0589\\ \\mathrm{nats}."
                            "\\end{aligned}"
                            "\\]"
                        ),
                        _box(
                            "intuition",
                            "Why the middle term dominates the story",
                            _p(
                                "<em>Why</em> combine the two \\(\\log(3/4)\\) ends? They are equal, so "
                                "\\(\\tfrac14+\\tfrac14=\\tfrac12\\). Then "
                                "\\(\\tfrac12(\\log a+\\log b)=\\tfrac12\\log(ab)\\) is just log rules — "
                                "not a new theorem. The middle outcome \\(x=1\\) carries half of "
                                "\\(P\\)’s mass and a ratio \\((1/2)/(1/3)=3/2&gt;1\\), so it pushes "
                                "KL upward; the ends have ratio \\(3/4&lt;1\\) and pull the other way, "
                                "but after combining they leave the neat \\(\\tfrac12\\log(9/8)\\)."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if Q put almost no mass on x=1?",
                            _p(
                                "Then \\(q(1)\\to 0\\) while \\(p(1)=1/2&gt;0\\), and "
                                "\\(\\mathrm{KL}(P\\|Q)\\to+\\infty\\) — support / absolute-continuity "
                                "failure from the earlier hop. Our uniform \\(Q\\) is safely full-support "
                                "on \\(\\{0,1,2\\}\\), so both directions stay finite (and unequal)."
                            ),
                        ),
                        _box(
                            "practice",
                            "Before flipping the order",
                            _p(
                                "Without a calculator: argue that \\(\\tfrac12\\log(9/8)&gt;0\\) because "
                                "\\(9/8&gt;1\\). So even this tiny mismatch costs a positive number of "
                                "nats — matching the nonnegativity claim we prove after the playground."
                            ),
                        ),
                    ]
                ),
                sources=[SP_NONSYM, SP_KL, L2],
            ),
            # --- 11 Flip order ---
            _slide(
                "Same pair, flipped order (non-symmetry)",
                "".join(
                    [
                        _box(
                            "example",
                            "Compute KL(Q‖P)",
                            _p(
                                "Average under \\(Q\\) now (each weight \\(1/3\\)):"
                            )
                            + "\\["
                            "\\begin{aligned}"
                            "\\mathrm{KL}(Q\\|P)"
                            "&=\\tfrac13\\log\\frac{1/3}{1/4}"
                            "+\\tfrac13\\log\\frac{1/3}{1/2}"
                            "+\\tfrac13\\log\\frac{1/3}{1/4}\\\\"
                            "&=\\tfrac13\\log\\tfrac43"
                            "+\\tfrac13\\log\\tfrac23"
                            "+\\tfrac13\\log\\tfrac43"
                            "=\\tfrac13\\log\\Big(\\tfrac43\\cdot\\tfrac23\\cdot\\tfrac43\\Big)\\\\"
                            "&=\\tfrac13\\log\\tfrac{32}{27}"
                            "\\approx 0.0566\\ \\mathrm{nats}."
                            "\\end{aligned}"
                            "\\]"
                        ),
                        _box(
                            "result",
                            "Compare",
                            _p(
                                "So \\(\\mathrm{KL}(P\\|Q)\\approx 0.0589\\) while "
                                "\\(\\mathrm{KL}(Q\\|P)\\approx 0.0566\\). Same pair, different order, "
                                "different number — therefore KL is <strong>not symmetric</strong>, and cannot "
                                "be a metric (metrics need symmetry)."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why the two numbers differ (story)",
                            _p(
                                "Under \\(P\\), half the weight sits on \\(x=1\\) where \\(p/q=(1/2)/(1/3)=3/2&gt;1\\), "
                                "so that term is a positive contribution. Under \\(Q\\), the same outcome only "
                                "gets weight \\(1/3\\), and the ends (where \\(q/p&gt;1\\) or \\(&lt;1\\)) rebalance "
                                "differently. Asymmetry is not a bug — it is “which law am I sampling from?”"
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if I want a symmetric divergence?",
                            _p(
                                "One cheap symmetrization is to add both directions: "
                                "\\(\\mathrm{KL}(P\\|Q)+\\mathrm{KL}(Q\\|P)\\) (sometimes called Jeffreys "
                                "divergence — just “KL both ways,” not a new primitive). Other families exist "
                                "too: <em>f</em>-divergences replace the log-ratio by a convex function "
                                "\\(f\\) of the density ratio; Wasserstein distances compare distributions by "
                                "the cost of transporting mass geographically. Those solve different geometric "
                                "problems; VAEs stick with directed KL because the ELBO derivation produces "
                                "exactly the order \\(\\mathrm{KL}(q\\|p)\\)."
                            ),
                        ),
                        _box(
                            "practice",
                            "Practice",
                            _p(
                                "Without a calculator: convince yourself "
                                "\\(\\tfrac12\\log(9/8)&gt;\\tfrac13\\log(32/27)\\) by comparing suitable powers, "
                                "or recompute both decimals with the runnable Python cell on the next slide."
                            ),
                        ),
                    ]
                ),
                sources=[SP_NONSYM, MACKAY, L2],
            ),
            # --- 12 Playground ---
            _slide(
                "Playground: discrete KL in Python",
                "".join(
                    [
                        _box(
                            "think",
                            "Verify the arithmetic yourself",
                            _p(
                                "The platform loads a Pyodide playground (CoursePlayground). Run the snippet "
                                "to reproduce StatProofBook’s Binomial-vs-Uniform decimals, then edit the "
                                "masses — e.g. set \\(p=q\\) and confirm both KLs hit 0, or zero out a "
                                "coordinate of \\(q\\) and watch \\(+\\infty\\). This cell is the numeric "
                                "checksum for the last two slides, not a replacement for the hand algebra."
                            ),
                        ),
                        PLAYGROUND,
                        _box(
                            "whatif",
                            "What if a coordinate of q is 0 but p is not?",
                            _p(
                                "The function returns \\(\\infty\\) — matching the support rule. What if "
                                "\\(p_i=0\\) and \\(q_i&gt;0\\)? We skip the term (0 log 0 convention), which "
                                "is correct for KL(P‖Q): outcomes with zero P-mass do not contribute to an "
                                "expectation under P. Try both failure modes in the cell so the "
                                "asymmetry of “which coordinate is zero” becomes muscle memory."
                            ),
                        ),
                        _box(
                            "practice",
                            "Try this",
                            _p(
                                "Change to the Bernoulli warm-up: \\(p=[0.5,0.5]\\), \\(q=[0.1,0.9]\\) "
                                "(wait — that \\(q\\) was \\(\\mathrm{Bern}(0.9)\\), so use "
                                "\\(q=[0.1,0.9]\\) for outcomes \\((0,1)\\)). Print both directions and "
                                "compare with your hand calculation (~0.511 vs ~0.368 nats)."
                            ),
                        ),
                    ]
                ),
                sources=[SP_NONSYM, SP_KL, GUIDE],
            ),
            # --- 13 Nonnegativity with local Jensen ---
            _slide(
                "Nonnegativity: derive from concave log (local Jensen)",
                "".join(
                    [
                        _box(
                            "think",
                            "What we must show",
                            _p(
                                "Claim: if KL(P‖Q) is defined and finite, then it is \\(\\ge 0\\), with equality "
                                "iff \\(p=q\\) almost everywhere. We will <em>not</em> say “by Gibbs / by Jensen” "
                                "as a black box — we derive the needed inequality from concavity of \\(\\log\\)."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: concave function + Jensen (local)",
                            _p(
                                "A twice-differentiable \\(f\\) is <strong>concave</strong> on an interval if "
                                "\\(f''\\le 0\\) there. For \\(f(u)=\\log u\\) (natural log) on \\((0,\\infty)\\), "
                                "\\(f'(u)=1/u\\) and \\(f''(u)=-1/u^2&lt;0\\), so log is strictly concave."
                            )
                            + _p(
                                "<strong>Jensen’s inequality for a concave \\(f\\)</strong> (discrete form we need): "
                                "if \\(w_i\\ge 0\\), \\(\\sum_i w_i=1\\), and \\(u_i&gt;0\\), then "
                                "\\(f(\\sum_i w_i u_i)\\ge \\sum_i w_i f(u_i)\\). "
                                "<em>Why?</em> Concavity means the graph lies above chords; a weighted average of "
                                "outputs is ≤ the function of the averaged inputs for concave \\(f\\) — wait, "
                                "careful with direction: for concave \\(f\\), "
                                "\\(\\sum w_i f(u_i)\\le f(\\sum w_i u_i)\\). Yes: average of logs ≤ log of average."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up for Jensen on log",
                            _p(
                                "Take \\(u\\in\\{1,e\\}\\) equally likely. Left: "
                                "\\(\\tfrac12\\log 1+\\tfrac12\\log e=\\tfrac12\\). Right: "
                                "\\(\\log(\\tfrac12(1+e))&gt;\\tfrac12\\). So "
                                "\\(\\mathbb{E}[\\log U]\\le\\log\\mathbb{E}[U]\\)."
                            ),
                        ),
                        _p(
                            "Apply this to KL. Write "
                            "\\(-\\mathrm{KL}(P\\|Q)=\\mathbb{E}_P[\\log(q/p)]\\). "
                            "Set weights \\(w\\) from \\(P\\) and points \\(u=q/p\\) (on the support of \\(P\\)). "
                            "Then"
                            "\\["
                            "\\mathbb{E}_P\\Big[\\log\\frac{q}{p}\\Big]"
                            "\\le\\log\\mathbb{E}_P\\Big[\\frac{q}{p}\\Big]"
                            "=\\log\\sum_x p(x)\\cdot\\frac{q(x)}{p(x)}"
                            "=\\log\\sum_x q(x)"
                            "=\\log 1=0,"
                            "\\]"
                            "where the sum of \\(q\\) over the support of \\(P\\) equals 1 when "
                            "\\(P\\ll Q\\) and both are probabilities on the same alphabet (all mass of "
                            "\\(Q\\) is accounted for). Therefore "
                            "\\(-\\mathrm{KL}\\le 0\\), i.e. \\(\\mathrm{KL}\\ge 0\\)."
                        ),
                        _box(
                            "intuition",
                            "Why equality holds only when p=q",
                            _p(
                                "Strict concavity of log forces equality in Jensen only when \\(q/p\\) is "
                                "constant P-almost surely. Combined with both summing to 1, that constant must "
                                "be 1, hence \\(p=q\\)."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if supports disagree?",
                            _p(
                                "Then either KL is already \\(+\\infty\\) (still “nonnegative”) or the step "
                                "\\(\\sum p\\cdot(q/p)=\\sum q=1\\) fails because you cannot cancel on zeros. "
                                "The finite case is the one that needs Jensen."
                            ),
                        ),
                    ]
                ),
                sources=[SP_NONNEG, MACKAY, L2, GUIDE],
            ),
            # --- 14 Video ---
            _slide(
                "Video: cross-entropy, wasted bits, and KL (3Blue1Brown)",
                "".join(
                    [
                        _box(
                            "think",
                            "Compression intuition",
                            _p(
                                "Grant Sanderson’s “But what is cross-entropy?” builds information content, "
                                "entropy, cross-entropy, then KL as the gap — literally the wasted nats/bits "
                                "when coding for the wrong distribution. Start at the KL segment (~31:35). "
                                "Watch with our algebra open: every time the video says “extra bits from "
                                "using the wrong code,” translate to "
                                "\\(H(P,Q)-H(P)=\\mathrm{KL}(P\\|Q)\\)."
                            ),
                        ),
                        """<figure class="media">
<iframe width="100%" height="360" src="https://www.youtube.com/embed/GlYgs6v2YfU?start=1895" title="3Blue1Brown: cross-entropy and KL" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>
<div class="cap">Embed starts at t=1895s (KL / relative entropy stretch). Full video: youtube.com/watch?v=GlYgs6v2YfU</div>
</figure>""",
                        _box(
                            "intuition",
                            "Bridge back to our algebra",
                            _p(
                                "When the video says “cross-entropy minus entropy,” that is exactly "
                                "\\(H(P,Q)-H(P)=\\mathrm{KL}(P\\|Q)\\) from earlier. Asymmetry in the video is "
                                "the same phenomenon as our Binomial-vs-Uniform decimals."
                            ),
                        ),
                        _box(
                            "further",
                            "Further study",
                            _p(
                                "Optional prequel: 3Blue1Brown “How to invent entropy” "
                                "(<a href=\"https://www.youtube.com/watch?v=l6DKRf-fAAM\">l6DKRf-fAAM</a>) for "
                                "hop-1 background on \\(-\\log p\\)."
                            ),
                        ),
                    ]
                ),
                sources=[V_3B1B, SP_ENT, MACKAY],
                videos=[V_3B1B],
            ),
            # --- 15 Applications ---
            _slide(
                "Applications: VAEs, density estimation, compression",
                "".join(
                    [
                        _box(
                            "think",
                            "Where KL shows up outside the definition page",
                            _p(
                                "Three pictures, same object."
                            ),
                        ),
                        _box(
                            "result",
                            "VAEs (course path)",
                            _p(
                                "Lecture 4 writes an ELBO containing "
                                "\\(\\mathrm{KL}(q_\\phi(z\\mid x)\\| p(z))\\). Interpreting: the encoder "
                                "distribution should not wander arbitrarily far from the prior in the "
                                "KL sense, or the bound / objective pays a penalty. Homework then needs the "
                                "diagonal-Gaussian closed form so this term is analytic."
                            ),
                        ),
                        _box(
                            "result",
                            "Density estimation",
                            _p(
                                "If \\(P\\) is data-generating and \\(Q_\\theta\\) is a model, minimizing "
                                "\\(\\mathrm{KL}(P\\|Q_\\theta)\\) (when feasible) pushes the model toward the "
                                "data law in the “cover the data samples” direction — related to maximum "
                                "likelihood: minimizing cross-entropy of the model under data equals maximizing "
                                "likelihood up to the constant \\(H(P)\\)."
                            ),
                        ),
                        _box(
                            "result",
                            "Compression / wasted bits",
                            _p(
                                "A code optimized for \\(Q\\) used on symbols from \\(P\\) has average length "
                                "near \\(H(P,Q)\\). The excess over the ideal \\(H(P)\\) is KL(P‖Q) "
                                "(in bits if you used \\(\\log_2\\)). That is MacKay’s relative-entropy story "
                                "and 3Blue1Brown’s “wasted bits.”"
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if we minimized KL(Q‖P) instead?",
                            _p(
                                "That reverse KL behaves differently (mode-seeking vs mass-covering intuitions "
                                "in approximate inference). Reverse KL(Q‖P) heavily penalizes putting Q-mass "
                                "where P is tiny, so optimizers often concentrate on a single mode of P. "
                                "Forward KL(P‖Q) (as in MLE when P is data) insists on covering all of P’s "
                                "support, sometimes smearing Q across modes. VAEs’ variational derivation "
                                "produces KL(q‖p), not the reverse — swapping them is not a free cosmetic "
                                "change, and Path B’s algebra would not rearrange the same way."
                            ),
                        ),
                        _box(
                            "practice",
                            "Name the direction",
                            _p(
                                "In a VAE ELBO written as reconstruction minus "
                                "\\(\\mathrm{KL}(q_\\phi(z\\mid x)\\| p(z))\\), which distribution is the "
                                "sampling law inside the expectation? (Answer: \\(q_\\phi\\) — first KL "
                                "argument.) Saying this aloud prevents the Bernoulli warm-up’s order mix-up."
                            ),
                        ),
                    ]
                ),
                sources=[L4, L2, MACKAY, V_3B1B, GUIDE],
            ),
            # --- 16 Diagonal Gaussian ---
            _slide(
                "Diagonal Gaussian KL (the VAE closed form)",
                "".join(
                    [
                        _box(
                            "think",
                            "Orient",
                            _p(
                                "VAEs typically take "
                                "\\(q_\\phi(z\\mid x)=\\mathcal{N}(\\mu,\\mathrm{diag}(\\sigma^2))\\) and "
                                "\\(p(z)=\\mathcal{N}(0,I)\\). We need a closed form for "
                                "\\(\\mathrm{KL}(q\\|p)\\) so the penalty term is not itself a "
                                "<strong>Monte Carlo</strong> guess — that phrase means approximating an "
                                "expectation by averaging random samples. Fine for reconstruction expectations "
                                "without a closed form; wasteful here if the KL is analytic. "
                                "This is hop 0 applied to a hop-1 Gaussian family — every step expands "
                                "\\(\\mathbb{E}_q[\\log q-\\log p]\\) using Gaussian moments you can derive "
                                "from the definition of mean and variance."
                            ),
                        ),
                        _box(
                            "example",
                            "1-D warm-up — expand every expectation",
                            _p(
                                "Let \\(q=\\mathcal{N}(\\mu,\\sigma^2)\\), \\(p=\\mathcal{N}(0,1)\\). "
                                "Log-densities (nats):"
                            )
                            + "\\["
                            "\\log q(z)=-\\tfrac12\\log(2\\pi\\sigma^2)-\\frac{(z-\\mu)^2}{2\\sigma^2},"
                            "\\quad"
                            "\\log p(z)=-\\tfrac12\\log(2\\pi)-\\frac{z^2}{2}."
                            "\\]"
                            + _p(
                                "KL is \\(\\mathbb{E}_q[\\log q-\\log p]\\). Subtract term by term. "
                                "Normalizers: "
                                "\\(-\\tfrac12\\log(2\\pi\\sigma^2)+\\tfrac12\\log(2\\pi)"
                                "=-\\tfrac12\\log\\sigma^2\\). "
                                "<em>Why</em> the bare \\(\\log(2\\pi)\\) cancels: both densities share it; "
                                "only \\(q\\)’s extra \\(\\sigma^2\\) inside the log survives."
                            )
                            + _p(
                                "Quadratics: "
                                "\\(\\mathbb{E}_q\\big[-(z-\\mu)^2/(2\\sigma^2)+z^2/2\\big]\\). "
                                "Use \\(\\mathbb{E}_q[(z-\\mu)^2]=\\sigma^2\\) (definition of variance), so the "
                                "first piece becomes \\(-\\tfrac12\\). Use "
                                "\\(\\mathbb{E}_q[z^2]=\\mathrm{Var}_q(z)+(\\mathbb{E}_q z)^2"
                                "=\\sigma^2+\\mu^2\\), so the second piece becomes "
                                "\\(\\tfrac12(\\sigma^2+\\mu^2)\\). Those two moment identities are the only "
                                "expectations we need — nothing was waved through."
                            )
                            + _p(
                                "Collect: "
                                "\\(-\\tfrac12\\log\\sigma^2-\\tfrac12+\\tfrac12\\sigma^2+\\tfrac12\\mu^2"
                                "=\\tfrac12(\\mu^2+\\sigma^2-1-\\log\\sigma^2)\\)."
                            )
                            + "\\["
                            "\\mathrm{KL}(q\\|p)=\\tfrac12\\big(\\mu^2+\\sigma^2-1-\\log\\sigma^2\\big)."
                            "\\]"
                        ),
                        _box(
                            "intuition",
                            "Why each piece",
                            _p(
                                "<em>Why</em> \\(\\mu^2\\)? Prior wants mass near 0; shifting the mean costs. "
                                "<em>Why</em> \\(\\sigma^2-1-\\log\\sigma^2\\)? A variance bowl minimized at "
                                "\\(\\sigma=1\\) (match the prior scale) — check the derivative w.r.t. "
                                "\\(\\sigma^2\\) if you want: "
                                "\\(\\partial_{\\sigma^2}(\\sigma^2-\\log\\sigma^2)=1-1/\\sigma^2\\), zero at "
                                "\\(\\sigma^2=1\\). Factor \\(\\tfrac12\\) comes from the Gaussian "
                                "normalizing constants / quadratic coefficients."
                            ),
                        ),
                        _box(
                            "result",
                            "Diagonal \\(d\\)-D vs standard normal",
                            "\\["
                            "\\mathrm{KL}(q\\|\\mathcal{N}(0,I))"
                            "=\\frac12\\sum_{j=1}^d"
                            "\\big(\\mu_j^2+\\sigma_j^2-1-\\log\\sigma_j^2\\big)."
                            "\\]"
                            + _p(
                                "Independence across coordinates makes the joint KL a sum of 1-D KLs "
                                "(expectations multiply for product measures — or expand the joint log as a sum). "
                                "Homework often asks the more general diagonal–diagonal case before "
                                "specializing \\(\\mu_p=0\\), \\(\\sigma_p=1\\)."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if \\(\\sigma\\to 0\\)?",
                            _p(
                                "Then \\(-\\log\\sigma^2\\to +\\infty\\): a spike cannot look like a wide prior, "
                                "so KL blows up. That matches the support/geometry intuition. "
                                "What if \\(\\sigma\\to\\infty\\)? Then \\(\\sigma^2-\\log\\sigma^2\\to\\infty\\) "
                                "as well — a too-wide encoder is also expensive against a unit prior. "
                                "Sanity check the matching case: \\(\\mu=0\\), \\(\\sigma=1\\) plugs in to "
                                "\\(\\tfrac12(0+1-1-\\log 1)=0\\)."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, L4, HW2, MACKAY],
            ),
            # --- 17 Practice + HW ---
            _slide(
                "Practice + sample from homework",
                "".join(
                    [
                        _box(
                            "think",
                            "What is this asking?",
                            _p(
                                "Before the micro-quiz, lock in the VAE-facing algebra with one numeric drill "
                                "and one homework-shaped prompt. Slow down: name which closed form you are using "
                                "and which coordinate contributes what."
                            ),
                        ),
                        _box(
                            "practice",
                            "Textbook-style practice",
                            _p(
                                "Let \\(q=\\mathcal{N}(0,\\mathrm{diag}(1,e))\\) and "
                                "\\(p=\\mathcal{N}(0,I_2)\\). Compute \\(\\mathrm{KL}(q\\|p)\\) in nats. "
                                "Warm-up thought: if both variances were 1 and means 0, the answer must be 0 — "
                                "use that as a checksum on your formula."
                            ),
                        ),
                        _box(
                            "hwsol",
                            "Worked hint",
                            _p(
                                "Coord 1: \\(\\mu=0,\\sigma^2=1\\) contributes "
                                "\\(\\tfrac12(0+1-1-\\log 1)=0\\). "
                                "Coord 2: \\(\\sigma^2=e\\), so "
                                "\\(\\tfrac12(0+e-1-\\log e)=\\tfrac12(e-1-1)=\\tfrac12(e-2)\\). "
                                "Total \\(\\tfrac12(e-2)\\). <em>Why</em> \\(\\log e=1\\)? Change-of-base / "
                                "definition of natural log — here \\(\\log\\) is \\(\\ln\\)."
                            ),
                        ),
                        _box(
                            "hwq",
                            "Sample from HW2 §1.3 (paraphrase)",
                            _p(
                                "Derive \\(\\mathrm{KL}(q\\|p)\\) for diagonal Gaussians with means "
                                "\\(\\mu_q,\\mu_p\\) and variances \\(\\sigma_q^2,\\sigma_p^2\\) (per coordinate), "
                                "then specialize to \\(p=\\mathcal{N}(0,I)\\). Full walkthrough: "
                                "<a href=\"../../hw2/theory-solutions.html#p1-3\">HW2 theory solutions</a>."
                            ),
                        ),
                        _box(
                            "whatif",
                            "Corner check",
                            _p(
                                "What if \\(\\sigma_p\\) also varies (diagonal–diagonal, not standard prior)? "
                                "You pick up extra terms from \\(\\log\\sigma_p^2\\) and "
                                "\\((\\mu_q-\\mu_p)^2/\\sigma_p^2\\) — that is the general HW2 formula before "
                                "specializing \\(\\mu_p=0\\), \\(\\sigma_p=1\\)."
                            ),
                        ),
                        _box(
                            "result",
                            "Course bridge / further",
                            _p(
                                "Lecture 2 introduced divergences; Lecture 4 spends the KL coin in the ELBO; "
                                "HW1/HW2 drill the Gaussian algebra. Next module typically pairs Gaussians with "
                                "<strong>Monte Carlo</strong> estimates (approximate an expectation by averaging "
                                "random samples) of the reconstruction term, often via "
                                "<strong>reparameterization</strong>: rewrite "
                                "\\(z=\\mu+\\sigma\\odot\\varepsilon\\) with \\(\\varepsilon\\sim\\mathcal{N}(0,I)\\) "
                                "so gradients can flow through the sampling step. That machinery is for "
                                "expectations without a closed form — unlike the analytic KL we just derived."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, HW2, HW1, L4, L2],
            ),
            # --- 18 Micro-quiz ---
            _slide(
                "Micro-quiz",
                "".join(
                    [
                        _box(
                            "think",
                            "Check yourself",
                            _p(
                                "Pause before clicking. If Binomial-versus-Uniform decimals blur, reopen "
                                "the asymmetric warm-up. If Gaussian KL feels magical, re-derive the "
                                "diagonal closed form once with completion of squares — the quiz assumes "
                                "you can restate identities, not re-memorize stickers."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up before you click",
                            _p(
                                "Quick mental check: \\(\\mathrm{KL}(P\\|Q)=\\mathbb{E}_P[\\log(p/q)]=H(P,Q)-H(P)\\). "
                                "Jensen on concave log proves nonnegativity. Swapping arguments changes the "
                                "answer — compute both directions on the three-point uniform mismatch if "
                                "needed. Bits conversion divides by \\(\\ln 2\\). Support mismatch can send "
                                "KL to \\(+\infty\\) even when means look close."
                            ),
                        ),
                        _box(
                            "watch",
                            "What breaks if…",
                            _p(
                                "One item targets variational support failure: positive \\(q\\) mass where "
                                "\\(p=0\\) makes \\(\\log(q/p)\\) undefined under the \\(q\\)-average. "
                                "Full-support Gaussians dodge this in homework, but discrete or truncated "
                                "families may not."
                            ),
                        ),
                        _box(
                            "practice",
                            "Quiz mindset",
                            _p(
                                "Four items: algebra identity, numeric non-symmetry, support failure, "
                                "nats-to-bits. Read each choice as an equation to check, not as vibes. "
                                "Click for feedback from the CoursePlayground quiz renderer."
                            ),
                        ),
                        _box(
                            "think",
                            "Module spine (restated)",
                            _p(
                                "KL is an expectation of a log-ratio under the first argument; equals "
                                "cross-entropy minus entropy; nonnegative by concave-log Jensen; asymmetric; "
                                "can be infinite on support mismatch; for diagonal Gaussian versus "
                                "\\(\\mathcal{N}(0,I)\\) collapses to "
                                "\\(\\tfrac12\\sum(\\mu^2+\\sigma^2-1-\\log\\sigma^2)\\)."
                            ),
                        ),
                        '<div data-quiz="'
                        + (
                            # Escape for double-quoted HTML attribute: &quot; for "
                            # We'll use json in attribute with HTML entities
                            __import__("html").escape(
                                __import__("json").dumps(QUIZ, ensure_ascii=True),
                                quote=True,
                            )
                        )
                        + '"></div>',
                        _box(
                            "result",
                            "Module takeaway",
                            _p(
                                "KL(P‖Q)=E_P[log(p/q)]=H(P,Q)−H(P)≥0, asymmetric, can be infinite on "
                                "support mismatch, and for diagonal Gaussian vs N(0,I) collapses to "
                                "½∑(μ²+σ²−1−log σ²). That is the entire toolkit this course keeps reusing."
                            ),
                        ),
                    ]
                ),
                sources=[SP_NONSYM, SP_ENT, SP_NONNEG, MACKAY, L2],
                quiz=QUIZ,
            ),
        ],
    }


if __name__ == "__main__":
    import json
    from pathlib import Path

    out = Path(__file__).resolve().parents[1] / "decks" / "05-kl.json"
    deck = build()
    out.write_text(json.dumps(deck, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(deck['slides'])} slides)")

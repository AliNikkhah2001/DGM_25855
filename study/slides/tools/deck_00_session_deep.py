#!/usr/bin/env python3
"""Canonical deep-teaching deck for 00-session (how this session works).

Meta / orientation module — still meets deep-teaching length (≥12 slides),
quiz host density (≥120 prose), glossary, hop orientation, and warm-up.
Loaded by build_decks.deck_session(). Sources: pipeline/DGM_25855/00-session/research.json.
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


L0 = {
    "label": "Lecture 0 Logistics (local)",
    "href": "../../lectures/DGM_Presentation-0_Logistics.pdf",
    "kind": "local",
}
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
MAP = {"label": "HW2 study map", "href": "../", "kind": "local"}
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
CS236 = {
    "label": "Stanford CS236 Deep Generative Models",
    "href": "https://deepgenerativemodels.github.io/",
    "kind": "web",
}
V_CS236 = {
    "label": "Stanford CS236 Deep Generative Models",
    "href": "https://deepgenerativemodels.github.io/",
}

MAP_SVG = """<figure class="figure"><svg viewBox="0 0 520 200" xmlns="http://www.w3.org/2000/svg">
  <rect x="10" y="20" width="90" height="40" rx="6" fill="#e7f0f7" stroke="#1f4e79" stroke-width="1.5"/>
  <text x="55" y="45" text-anchor="middle" font-size="11">01–03 foundations</text>
  <rect x="120" y="20" width="100" height="40" rx="6" fill="#e5f4ef" stroke="#1d6a5a" stroke-width="1.5"/>
  <text x="170" y="45" text-anchor="middle" font-size="11">04–06 prob / KL / MC</text>
  <rect x="250" y="20" width="90" height="40" rx="6" fill="#f6ebe7" stroke="#8d3b2e" stroke-width="1.5"/>
  <text x="295" y="45" text-anchor="middle" font-size="11">07 VAE</text>
  <rect x="360" y="20" width="70" height="40" rx="6" fill="#f6ebe7" stroke="#8d3b2e" stroke-width="1.5"/>
  <text x="395" y="45" text-anchor="middle" font-size="11">08 hier</text>
  <rect x="450" y="20" width="60" height="40" rx="6" fill="#efe8f4" stroke="#5a3d6e" stroke-width="1.5"/>
  <text x="480" y="45" text-anchor="middle" font-size="11">09 flows</text>
  <line x1="100" y1="40" x2="120" y2="40" stroke="#334" stroke-width="2"/>
  <line x1="220" y1="40" x2="250" y2="40" stroke="#334" stroke-width="2"/>
  <line x1="340" y1="40" x2="360" y2="40" stroke="#334" stroke-width="2"/>
  <line x1="430" y1="40" x2="450" y2="40" stroke="#334" stroke-width="2"/>
  <rect x="180" y="110" width="160" height="50" rx="6" fill="#fff8e8" stroke="#a67c00" stroke-width="1.5"/>
  <text x="260" y="140" text-anchor="middle" font-size="12">10 homework bridge</text>
  <line x1="295" y1="60" x2="260" y2="110" stroke="#a67c00" stroke-width="1.5" stroke-dasharray="4 3"/>
  <text x="260" y="185" text-anchor="middle" font-size="11" fill="#555">Bottom-up: foundations → generative models → HW map</text>
</svg><div class="cap">Module dependency sketch. Skip arrows at your peril: variational lower-bound lines assume Jensen/KL; flows assume Jacobians.</div></figure>"""
PLAYGROUND = """<pre class="playground"># Tiny self-check: map three HW2 phrases to module ids.
# Edit the right-hand strings, then run. Correct answers print True.

mapping = {
    "conditional ELBO with label u": "07-vae",
    "fine-code KL inside E_q(z2|x)": "08-hierarchical",
    "affine coupling log-det": "09-flows",
}

your_guess = {
    "conditional ELBO with label u": "07-vae",       # try changing this
    "fine-code KL inside E_q(z2|x)": "08-hierarchical",
    "affine coupling log-det": "09-flows",
}

for phrase, truth in mapping.items():
    ok = your_guess.get(phrase) == truth
    print(phrase, "→", your_guess.get(phrase), "| correct?", ok)
</pre>"""

QUIZ = [
    {
        "q": "What is the recommended order for a new topic in this session?",
        "choices": [
            "Read the burgundy takeaway box, then skim formulas",
            "Orient → tiny numeric warm-up → steps with why → corner case → practice → HW sample",
            "Open the coding notebook first, then reverse-engineer the math",
            "Memorize theorem names from Tomczak without local derivations",
        ],
        "answer": "Orient → tiny numeric warm-up → steps with why → corner case → practice → HW sample",
        "why": "Every deck is built as a student walkthrough cluster. Takeaways are checkpoints, not substitutes for warm-ups and why-asides.",
    },
    {
        "q": "You are stuck on HW2 §1.3 (diagonal Gaussian KL). Which three modules should you reopen first?",
        "choices": [
            "00-session, 08-hierarchical, 09-flows",
            "04-probability (expectations), 05-kl, 06-gaussian-mc — then consume the closed form in 07-vae",
            "Only 09-flows, because Gaussians appear in Glow",
            "Only Lecture 5 PDFs",
        ],
        "answer": "04-probability (expectations), 05-kl, 06-gaussian-mc — then consume the closed form in 07-vae",
        "why": "The closed-form KL is probability + KL algebra + Gaussian moments. The VAE module uses the result; it does not re-derive the integral.",
    },
    {
        "q": "Keyboard: which key opens the table of contents in this slide platform?",
        "choices": ["T", "Q", "Esc", "Enter"],
        "answer": "T",
        "why": "T = TOC, S = sources, F = fullscreen. Arrow keys / Space / Next–Prev move slides.",
    },
    {
        "q": "What fails if you skip Jensen warm-ups before the ELBO module?",
        "choices": [
            "Nothing — ELBO formulas are self-contained stickers",
            "Inequality direction and equality case (constant RV) stay fuzzy; HW2 asks for both",
            "Only the flow Jacobian proofs fail",
            "Only the coding notebooks break",
        ],
        "answer": "Inequality direction and equality case (constant RV) stay fuzzy; HW2 asks for both",
        "why": "ELBO Path A is literally Jensen on log. Without a 1-D check, “by Jensen” becomes a black box — forbidden by the course walkthrough standard.",
    },
]


def build() -> dict[str, Any]:
    return {
        "id": "00-session",
        "title": "How this session works",
        "slides": [
            _slide(
                "What is this asking? (orient)",
                "".join(
                    [
                        _box(
                            "think",
                            "What is this asking?",
                            _p(
                                "This is not a math module. It asks: how do you use the interactive "
                                "DGM session so that Homework 1 and Homework 2 stop feeling like "
                                "disconnected theorem dumps? The goal is a <strong>bottom-up path</strong> "
                                "from calculus and linear algebra up through variational bounds and "
                                "invertible flows — written like study notes from a Master’s student "
                                "who is a bit behind, not like a cheat sheet."
                            )
                            + _p(
                                "So what is being asked of <em>you</em>? Not to memorize every identity "
                                "on day one, but to rebuild each move (chain rule → concave-log "
                                "inequality → divergence → variational bound → change of variables) "
                                "until you can explain the tiny numeric example aloud. This meta-deck "
                                "shows the navigation, the module map, the acronyms you will meet, "
                                "and the study loop that the later decks assume."
                            ),
                        ),
                        _box(
                            "prereq",
                            "Two-hop map (even for a meta module)",
                            _p(
                                "<strong>Hop 0:</strong> how to navigate slides; walkthrough structure; "
                                "module → homework map. "
                                "<strong>Hop 1:</strong> where lectures/guide/HW walkthroughs live; "
                                "prerequisite checklist from Lecture 0. "
                                "<strong>Hop 2:</strong> HW1 vs HW2 topic split; why foundations "
                                "precede generative-model decks. You need hop 2 because jumping to "
                                "coding first hides the algebra that HW theory grades."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary (platform words)",
                            _p(
                                "A <dfn>module</dfn> is one interactive deck (e.g. 05-kl). A "
                                "<dfn>walkthrough cluster</dfn> is the fixed slide pattern: orient → "
                                "warm-up → steps+why → corner → practice → HW sample. The "
                                "<dfn>homework bridge</dfn> (module 10) maps each HW part onto those "
                                "clusters without pasting full solutions. Forward math acronyms "
                                "(ELBO, Jensen, KL, …) get one-sentence glosses on the next slide "
                                "before they appear in the map."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, MAP, L0],
            ),
            _slide(
                "Forward glossary: acronyms you will meet",
                "".join(
                    [
                        _box(
                            "def",
                            "One-sentence glosses (read once, reuse everywhere)",
                            _p(
                                "<dfn>Jensen’s inequality</dfn> (for concave \\(\\log\\)): "
                                "\\(\\log\\mathbb{E}[Y]\\ge\\mathbb{E}[\\log Y]\\), with equality when "
                                "\\(Y\\) is almost-surely constant — the inequality that turns an "
                                "intractable log-marginal into a tractable lower bound. "
                                "<dfn>KL</dfn> (Kullback–Leibler divergence) "
                                "\\(D_{\\mathrm{KL}}(q\\|p)=\\mathbb{E}_q[\\log(q/p)]\\) measures how "
                                "one density differs from another; it is nonnegative and asymmetric. "
                                "<dfn>ELBO</dfn> (Evidence Lower BOund) is a lower bound on "
                                "\\(\\log p(x)\\) obtained from Jensen or from rewriting "
                                "\\(\\log p(x)-D_{\\mathrm{KL}}(q\\|p(\\cdot\\mid x))\\). "
                                "<dfn>VAE</dfn> (Variational Autoencoder) is a latent-variable model "
                                "trained by maximizing an ELBO with an encoder network approximating "
                                "the posterior."
                            )
                            + _p(
                                "<dfn>Monte Carlo</dfn> (MC) means replacing an expectation by an "
                                "average of random samples. <dfn>MADE</dfn> (Masked Autoencoder for "
                                "Distribution Estimation) is an autoregressive net whose masks "
                                "enforce a valid factorization — reused later as a flow conditioner. "
                                "<dfn>RealNVP</dfn> (Real-valued Non-Volume Preserving) is a "
                                "normalizing-flow architecture built from affine coupling layers with "
                                "triangular Jacobians. <dfn>Glow</dfn> extends that family with "
                                "invertible \\(1\\times 1\\) convolutions (learned channel mixes) "
                                "whose log-determinants need linear-algebra facts times spatial size."
                            ),
                        ),
                        _box(
                            "example",
                            "Tiny numeric check that the glosses are usable",
                            _p(
                                "Two-point toy: let \\(Y\\) be 1 or 9 each with probability \\(1/2\\). "
                                "Then \\(\\mathbb{E}[Y]=5\\) so \\(\\log\\mathbb{E}[Y]=\\log 5\\approx 1.61\\), "
                                "while \\(\\mathbb{E}[\\log Y]=(\\log 1+\\log 9)/2\\approx 1.10\\). "
                                "The gap is Jensen for concave log — exactly the move that produces "
                                "an ELBO when \\(Y=p(x,z)/q(z\\mid x)\\). If that paragraph is fuzzy, "
                                "reopen modules 03 and 05 before any VAE slide."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why gloss acronyms in a meta deck?",
                            _p(
                                "<em>Why:</em> later modules teach each idea in depth, but the session "
                                "map and HW bridge keep dropping the acronyms as routing keywords. "
                                "A one-liner here stops “ELBO / KL / Glow” from becoming unexplained "
                                "bold stickers when you are only trying to learn where to click."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, L2, L4, L5],
            ),
            _slide(
                "Warm-up: how a slide cluster is built",
                "".join(
                    [
                        _box(
                            "example",
                            "Warm-up pattern (every topic deck)",
                            _p(
                                "Pick any later module and you should see the same six roles. "
                                "<strong>1. Ask / orient</strong> — restate the goal in plain language. "
                                "<strong>2. Tiny example</strong> — numbers or 1-D / 2-D before symbols. "
                                "<strong>3. Steps + <em>why</em></strong> — derive; justify non-obvious "
                                "lines in italic asides. <strong>4. Corner / what-if</strong> — broken "
                                "assumptions, ε→0, support mismatch. <strong>5. Practice</strong> — one "
                                "short check. <strong>6. HW sample</strong> — short prompt + link to "
                                "the walkthrough (not the full solution pasted here)."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why this voice",
                            _p(
                                "<em>Why:</em> jumping to the final boxed identity feels productive and "
                                "then fails on homework. Warm-ups catch the algebra traps before they "
                                "show up in HW2. The course AGENTS / student-walkthrough standard "
                                "forbids “by Theorem …” without a local derivation in the same section."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if a slide only has a definition?",
                            _p(
                                "Treat that as a bug in the deck, not as success. Deep-teaching modules "
                                "expand definition-only stubs into hop clusters, quizzes, and "
                                "playgrounds. If you find a thin slide mid-course, reopen the matching "
                                "guide chapter instead of memorizing the sticker."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE],
            ),
            _slide(
                "How to navigate the platform",
                "".join(
                    [
                        _box(
                            "prereq",
                            "Controls (hop 1: where things live)",
                            _p(
                                "Use <strong>Next / Prev</strong>, arrow keys, or Space to move. "
                                "<strong>T</strong> opens the table of contents; <strong>S</strong> "
                                "opens sources; <strong>F</strong> fullscreen. Teal / navy / plum "
                                "chips under a slide open papers, local PDFs, and videos. Modules "
                                "are ordered bottom-up: finish prerequisites before VAE and flow modules."
                            )
                            + _p(
                                "Local PDFs live under <code>lectures/</code>. Detailed homework "
                                "answers live in "
                                "<a href=\"../../hw1/theory-solutions.html\">HW1 walkthrough</a> and "
                                "<a href=\"../../hw2/theory-solutions.html\">HW2 walkthrough</a>. "
                                "The HTML theory guide is linked as “Theory guide” on many slides. "
                                "Open papers are mirrored under <code>study/slides/sources/papers/</code> "
                                "— books (Tomczak, Murphy, Bishop) are linked externally; this platform "
                                "does not redistribute copyrighted books."
                            ),
                        ),
                        _box(
                            "watch",
                            "Trap: skimming only result boxes",
                            _p(
                                "The burgundy “takeaway” boxes are checkpoints, not substitutes for "
                                "the warm-up and <em>why</em> slides. If you only read takeaways, HW "
                                "proofs will feel sudden. Same trap: opening a coding notebook before "
                                "the matching theory cluster — library calls hide the algebra."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary: sources vs videos chips",
                            _p(
                                "<dfn>Sources</dfn> chips point at course PDFs, papers, StatProofBook "
                                "pages, and guide HTML. <dfn>Videos</dfn> chips point at playlists "
                                "(3Blue1Brown, MIT probability, CS236 hub). Both are optional depth, "
                                "not required to finish a first pass — but they are the citations "
                                "behind the derivations."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, L2, HW1, HW2],
            ),
            _slide(
                "Hop 1: prerequisites from Lecture 0",
                "".join(
                    [
                        _box(
                            "think",
                            "What L0 assumes you already know",
                            _p(
                                "Lecture 0 (Logistics) slide 5 lists prerequisites and says the course "
                                "is <em>not</em> an introduction to probability or deep learning. Slide "
                                "12 names the books: Tomczak <cite>Deep Generative Modeling</cite>, "
                                "Murphy <cite>PML: Advanced Topics</cite>, Bishop "
                                "<cite>Deep Learning: Foundations and Concepts</cite>, plus CS236 / "
                                "Berkeley CS294-style online courses."
                            ),
                        ),
                        _box(
                            "example",
                            "Concrete checklist (from the study map)",
                            _p(
                                "You should be able to: (1) write joint / conditional / marginal "
                                "densities and use Bayes + the chain rule; (2) take expectations of "
                                "functions and apply Jensen for concave \\(\\log\\); (3) know KL is "
                                "nonnegative, zero iff densities agree a.e., and asymmetric; "
                                "(4) replace an expectation by a Monte Carlo average; (5) recall that "
                                "an affine image of a Gaussian is Gaussian "
                                "(\\(z=\\mu+\\sigma\\varepsilon\\)); (6) compute "
                                "\\(\\det\\) of a triangular matrix and use \\(\\det(AB)=\\det(A)\\det(B)\\)."
                            ),
                        ),
                        _box(
                            "intuition",
                            "You need this because…",
                            _p(
                                "Modules 01–06 exist to rebuild those skills in walkthrough voice "
                                "before Lecture 4/5 identities appear. If a prerequisite line is "
                                "rusty, jump to that foundation deck — do not wait until the ELBO "
                                "slide to discover you forgot Jensen’s equality case."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if I am weak on deep learning engineering?",
                            _p(
                                "The coding notebooks scaffold PyTorch around TODOs. Theory still "
                                "comes first: you can write the ELBO split without training a net. "
                                "Engineering gaps hurt simulation points, not the written proofs — "
                                "but leaving theory for last usually costs both."
                            ),
                        ),
                    ]
                ),
                sources=[L0, MAP, GUIDE, CS236],
                videos=[V_CS236],
            ),
            _slide(
                "Hop 0: map of modules",
                "".join(
                    [
                        MAP_SVG,
                        _box(
                            "result",
                            "Five bands",
                            _p(
                                "<strong>Foundations:</strong> 01 calculus, 02 linear algebra, "
                                "03 convexity. <strong>Probability &amp; information:</strong> "
                                "04 densities/Bayes, 05 KL, 06 Gaussians &amp; Monte Carlo. "
                                "<strong>Generative models:</strong> 07 VAE/ELBO/reparam, "
                                "08 hierarchical VAEs, 09 normalizing flows (RealNVP / Glow ideas). "
                                "<strong>Homework bridge:</strong> 10 maps HW1/HW2 parts onto "
                                "those clusters. The dashed arrow into 10 means every earlier "
                                "band can be an entry point when a homework line feels sudden."
                            ),
                        ),
                        _box(
                            "intuition",
                            "How this showed up in the course",
                            _p(
                                "Lecture 2 builds densities and KL; Lecture 4 turns them into ELBO "
                                "and reparameterization; Lecture 5 replaces the ELBO with exact "
                                "likelihood under invertible maps. Homework rearranges these blocks "
                                "rather than inventing new ones. CS236 is the external parallel "
                                "curriculum named on L0 — useful when a local slide is dense, not a "
                                "substitute for attempting the HW warm-up first."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, L2, L4, L5, CS236],
                videos=[V_CS236],
            ),
            _slide(
                "Hop 2: HW1 vs HW2 topics",
                "".join(
                    [
                        _box(
                            "think",
                            "Why split the two homeworks in your head",
                            _p(
                                "HW1 drills the foundation tools: Gaussian KL algebra, Monte Carlo / "
                                "importance sampling, MADE / autoregression, information measures. "
                                "HW2 <em>reuses</em> those tools inside conditional-VAE ELBO proofs, "
                                "hierarchical latents, flow priors, coupling, dequantization, and "
                                "Glow’s \\(1\\times 1\\) convolution. If you treat HW2 as brand-new "
                                "math, you will re-derive HW1 under time pressure."
                            ),
                        ),
                        _box(
                            "example",
                            "Numeric warm-up: one phrase → one module",
                            _p(
                                "Phrase: “diagonal Gaussian KL for \\(q=\\mathcal N(\\mu,\\mathrm{diag}"
                                "(\\sigma^2))\\) against \\(\\mathcal N(0,I)\\).” Modules: 05-kl "
                                "(definition + nonnegativity), 06-gaussian-mc (moments / closed form), "
                                "then 07-vae consumes the formula in the regularization term. "
                                "Phrase: “fine-code KL inside "
                                "\\(\\mathbb{E}_{q(z_2\\mid x)}[\\cdot]\\).” Module: 08-hierarchical. "
                                "Phrase: “triangular Jacobian of an affine coupling.” Module: 09-flows "
                                "(+ 02-linear-algebra for "
                                "\\(\\det\\) facts)."
                            ),
                        ),
                        _box(
                            "practice",
                            "Practice before the playground",
                            _p(
                                "Without looking ahead: name which module owns (a) Jensen for log, "
                                "(b) reparameterization \\(z=\\mu+\\sigma\\varepsilon\\), "
                                "(c) Glow log-det with an \\(HW\\) factor. Then check module 10’s "
                                "tables — or run the playground two slides ahead."
                            ),
                        ),
                    ]
                ),
                sources=[MAP, HW1, HW2, GUIDE],
            ),
            _slide(
                "Worked study loop: HW2 §1.1 in ~25 minutes",
                "".join(
                    [
                        _box(
                            "example",
                            "Concrete timing walkthrough (not a solution dump)",
                            _p(
                                "Minute 0–3: name the modules aloud — 03/05 for Jensen, 05 for KL "
                                "identity, 07 for the conditional write-up with label \\(u\\). "
                                "Minute 3–8: rebuild the two-point Jensen numeric check from the "
                                "glossary slide on paper (no PDF open). Minute 8–18: attempt Path A "
                                "(Jensen on \\(\\log\\mathbb{E}_q[p/q]\\)) and Path B "
                                "(\\(\\log p(x)-D_{\\mathrm{KL}}\\)) with every density conditioned "
                                "on \\(u\\). Minute 18–22: only if stuck, open the matching 07-vae "
                                "cluster — still not the full HW walkthrough. Minute 22–25: compare "
                                "your equality case (constant RV / matching posterior) to what HW2 "
                                "asks, then decide whether the walkthrough HTML is needed."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why time-box the first attempt",
                            _p(
                                "<em>Why:</em> without a clock, “I’ll just peek at the solution” "
                                "happens at minute two. A 25-minute loop forces the warm-up and the "
                                "two proof paths into working memory the same way the phrase→module "
                                "playground forces routing. If you finish early, spend the leftover "
                                "minutes on the equality-case what-if, not on polishing LaTeX."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if 25 minutes is not enough?",
                            _p(
                                "Stop writing the full proof and diagnose which hop failed. Fuzzy "
                                "inequality direction → stay in 03/05. Fuzzy "
                                "\\(D_{\\mathrm{KL}}(q\\|p)=\\mathbb{E}_q[\\log q-\\log p]\\) algebra → "
                                "05. Fuzzy “put \\(u\\) in every factor” → 07’s conditional slides. "
                                "Do not open Glow papers for §1.1 — wrong band."
                            ),
                        ),
                        _box(
                            "hwq",
                            "Sample checkpoint before solutions",
                            _p(
                                "Can you state, in one sentence each, (i) what the ELBO lower-bounds, "
                                "(ii) when equality holds for Jensen’s path, and (iii) which three "
                                "module ids you would reopen if the conditional prior "
                                "\\(p(z\\mid u)\\) notation feels sudden? If any sentence stalls, "
                                "rerun this loop before "
                                "<a href=\"../../hw2/theory-solutions.html#p1-1\">HW2 §1.1</a>."
                            ),
                        ),
                    ]
                ),
                sources=[MAP, HW2, GUIDE, L4],
            ),
            _slide(
                "Playground: map phrases to modules",
                "".join(
                    [
                        _box(
                            "think",
                            "Interactive check",
                            _p(
                                "The snippet below is a tiny self-test of the same routing skill as "
                                "the 25-minute loop. Change <code>your_guess</code> deliberately to a "
                                "wrong module id and re-run — you should see "
                                "<code>correct? False</code>. Then restore the right ids for "
                                "conditional ELBO, hierarchical fine-code KL, and affine-coupling "
                                "log-det. Naming the cluster before opening solutions is exactly what "
                                "the homework bridge grades."
                            ),
                        ),
                        PLAYGROUND,
                        _box(
                            "intuition",
                            "Why a playground in a meta deck?",
                            _p(
                                "<em>Why:</em> orientation without a check becomes a read-only tour. "
                                "A three-line mapping forces the dependency graph into working "
                                "memory the same way a numeric Jensen check forces inequality "
                                "direction into working memory in module 03/05. If all three print "
                                "True on the first try, invent a fourth phrase from HW2 §5 "
                                "(Glow / invertible \\(1\\times 1\\)) and decide whether it belongs "
                                "in 09 alone or 09+02."
                            ),
                        ),
                    ]
                ),
                sources=[MAP, GUIDE],
            ),
            _slide(
                "Corner cases: how studying goes wrong",
                "".join(
                    [
                        _box(
                            "whatif",
                            "What if I skip foundations?",
                            _p(
                                "Then every ELBO line looks like “by Jensen.” Without a 1-D Jensen "
                                "check, the inequality direction and the equality case (constant "
                                "random variable) stay fuzzy — and HW2 asks for both. Same story "
                                "for triangular determinants before coupling Jacobians."
                            ),
                        ),
                        _box(
                            "watch",
                            "What if I open coding first?",
                            _p(
                                "Notebooks hide the algebra behind library calls. Do the matching "
                                "theory slide cluster first, then the coding notebook feels like "
                                "applying a tool you already understand. Part I of the flow notebook "
                                "is long experimentally; the <em>idea</em> is still RealNVP coupling "
                                "from the flows deck."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if I only memorize the final ELBO split?",
                            _p(
                                "HW2 asks for two proofs and the equality case. Memorizing "
                                "\\(\\mathcal L=\\mathbb{E}[\\log p(x\\mid z)]-\\mathrm{KL}\\) without "
                                "Jensen/KL paths fails the write-up. Module 07 rebuilds both Path A "
                                "and Path B on purpose."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, HW2],
            ),
            _slide(
                "Practice, HW sample, further",
                "".join(
                    [
                        _box(
                            "practice",
                            "Practice",
                            _p(
                                "Without looking ahead: name the three calculus skills this course "
                                "leans on most, and one place each shows up in a VAE or a flow. "
                                "Hint shape: chain rule; concavity of log; gradients of scalars."
                            ),
                        ),
                        _box(
                            "hwsol",
                            "Short hint (not a full solution)",
                            _p(
                                "Chain rule → reparameterization / backprop through "
                                "\\(z=\\mu+\\sigma\\varepsilon\\). Concavity of \\(\\log\\) → Jensen → "
                                "ELBO / dequantization bounds. Gradients of scalars → Gaussian "
                                "log-likelihood / KL derivatives."
                            ),
                        ),
                        _box(
                            "hwq",
                            "Sample energy from the homeworks",
                            _p(
                                "Before opening solutions: pick HW2 §1.1 and name which modules you "
                                "will reopen (hint: calculus/Jensen, probability, KL, VAE). Then use "
                                "<a href=\"../../hw2/theory-solutions.html#p1-1\">HW2 §1.1 walkthrough</a> "
                                "only after a first attempt."
                            ),
                        ),
                        _box(
                            "result",
                            "Takeaway",
                            _p(
                                "Treat every module as a walkthrough cluster, not a definition dump. "
                                "When stuck on homework, jump to the matching module and rebuild the "
                                "tiny example first. Next: module 01 calculus — or skip ahead only if "
                                "the prerequisite checklist above already feels automatic."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, MAP, HW1, HW2],
                videos=[V_CS236],
            ),
            _slide(
                "Micro-quiz",
                "".join(
                    [
                        _box(
                            "think",
                            "Pre-quiz checklist (write before clicking)",
                            _p(
                                "Close the TOC and, on paper, write: (1) the six walkthrough roles "
                                "in order — orient, warm-up, steps+why, corner, practice, HW sample; "
                                "(2) the keyboard key that opens the table of contents, plus what "
                                "S and F do; (3) three module ids for a diagonal-Gaussian KL homework "
                                "line (probability / KL / Gaussians-MC, with VAE only as consumer); "
                                "(4) one sentence stating what fails if you skip Jensen warm-ups "
                                "before the ELBO module — inequality direction and the constant-RV "
                                "equality case. If any of those four stalls, skim the glossary and "
                                "navigation slides once more before you touch the quiz widget."
                            ),
                        ),
                        _box(
                            "example",
                            "Quick self-score rubric",
                            _p(
                                "Give yourself one point per item above. Score 4/4 → use the quiz as "
                                "confirmation. Score 2–3 → guess after a 60-second reread of the "
                                "module-map SVG caption. Score 0–1 → do not click yet; reopen the "
                                "forward-glossary slide and the 25-minute §1.1 loop instead. The quiz "
                                "is feedback, not a substitute for that paper checklist."
                            ),
                        ),
                        f'<div data-quiz="{json.dumps(QUIZ)}"></div>',
                        _box(
                            "result",
                            "After the quiz — remediation routes",
                            _p(
                                "Missed walkthrough order → reread the warm-up cluster slide; the "
                                "burgundy takeaway boxes are checkpoints, not the whole method. "
                                "Missed TOC key → spend thirty seconds pressing T / S / F on this "
                                "deck until muscle memory sticks. Missed the KL module trio → reopen "
                                "hop 2’s phrase→module examples, then the playground. Missed the "
                                "Jensen-skip failure mode → redo the two-point numeric check on the "
                                "glossary slide. If navigation is clear but the HW map is fuzzy, "
                                "skim module 10 next. If prerequisites feel shaky, start at 01–06 "
                                "in order. If you are ready for generative models, 07 → 08 → 09 is "
                                "the spine of HW2."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, MAP, L0],
                quiz=QUIZ,
            ),
        ],
    }


if __name__ == "__main__":
    deck = build()
    print(f"{deck['id']}: {len(deck['slides'])} slides")

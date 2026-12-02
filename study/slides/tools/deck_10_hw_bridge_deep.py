#!/usr/bin/env python3
"""Canonical deep-teaching deck for 10-hw-bridge (Homework bridge).

Organizational module with explicit HW→module tables, study loop, quiz, and
hop reminders. Loaded by build_decks.deck_hw_bridge().
Sources: pipeline/DGM_25855/10-hw-bridge/research.json.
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
HW2_PDF = {
    "label": "HW2 theory PDF",
    "href": "../../hw2/theory/DGM-HW2.pdf",
    "kind": "local",
}
TOMCZAK = {
    "label": "Tomczak intro_dgm (book repo)",
    "href": "https://github.com/jmtomczak/intro_dgm",
    "kind": "web",
}
CS236 = {
    "label": "Stanford CS236",
    "href": "https://deepgenerativemodels.github.io/",
    "kind": "web",
}
SOURCES_IDX = {
    "label": "Slides sources index.json",
    "href": "./sources/index.json",
    "kind": "local",
}
V_CS236 = {
    "label": "Stanford CS236 Deep Generative Models",
    "href": "https://deepgenerativemodels.github.io/",
}
V_3B1B_LA = {
    "label": "3Blue1Brown — Essence of linear algebra",
    "href": "https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab",
}
V_MIT_PROB = {
    "label": "MIT RES.6-012 Probability",
    "href": "https://www.youtube.com/playlist?list=PLUl4u3cNGP60hI9OQeCQ5N3TIhngZKv7s",
}

DEP_SVG = """<figure class="figure"><svg viewBox="0 0 540 220" xmlns="http://www.w3.org/2000/svg">
  <rect x="20" y="20" width="70" height="36" rx="5" fill="#e7f0f7" stroke="#1f4e79"/>
  <text x="55" y="42" text-anchor="middle" font-size="11">01–03</text>
  <rect x="110" y="20" width="70" height="36" rx="5" fill="#e5f4ef" stroke="#1d6a5a"/>
  <text x="145" y="42" text-anchor="middle" font-size="11">04–06</text>
  <rect x="200" y="20" width="70" height="36" rx="5" fill="#f6ebe7" stroke="#8d3b2e"/>
  <text x="235" y="42" text-anchor="middle" font-size="11">07 VAE</text>
  <rect x="290" y="20" width="70" height="36" rx="5" fill="#f6ebe7" stroke="#8d3b2e"/>
  <text x="325" y="42" text-anchor="middle" font-size="11">08 hier</text>
  <rect x="380" y="20" width="70" height="36" rx="5" fill="#efe8f4" stroke="#5a3d6e"/>
  <text x="415" y="42" text-anchor="middle" font-size="11">09 flows</text>
  <rect x="470" y="20" width="50" height="36" rx="5" fill="#efe8f4" stroke="#5a3d6e"/>
  <text x="495" y="42" text-anchor="middle" font-size="11">+02</text>
  <line x1="90" y1="38" x2="110" y2="38" stroke="#334" stroke-width="1.5"/>
  <line x1="180" y1="38" x2="200" y2="38" stroke="#334" stroke-width="1.5"/>
  <line x1="270" y1="38" x2="290" y2="38" stroke="#334" stroke-width="1.5"/>
  <line x1="360" y1="38" x2="380" y2="38" stroke="#334" stroke-width="1.5"/>
  <rect x="40" y="100" width="100" height="40" rx="5" fill="#fff8e8" stroke="#a67c00"/>
  <text x="90" y="124" text-anchor="middle" font-size="12">HW2 P1 CVAE</text>
  <rect x="160" y="100" width="100" height="40" rx="5" fill="#fff8e8" stroke="#a67c00"/>
  <text x="210" y="124" text-anchor="middle" font-size="12">HW2 P2 hier</text>
  <rect x="280" y="100" width="110" height="40" rx="5" fill="#fff8e8" stroke="#a67c00"/>
  <text x="335" y="124" text-anchor="middle" font-size="12">HW2 P3–P5 flows</text>
  <rect x="410" y="100" width="100" height="40" rx="5" fill="#fff8e8" stroke="#a67c00"/>
  <text x="460" y="124" text-anchor="middle" font-size="12">HW1 refresh</text>
  <line x1="235" y1="56" x2="90" y2="100" stroke="#a67c00" stroke-width="1.2" stroke-dasharray="3 2"/>
  <line x1="325" y1="56" x2="210" y2="100" stroke="#a67c00" stroke-width="1.2" stroke-dasharray="3 2"/>
  <line x1="415" y1="56" x2="335" y2="100" stroke="#a67c00" stroke-width="1.2" stroke-dasharray="3 2"/>
  <line x1="145" y1="56" x2="460" y2="100" stroke="#a67c00" stroke-width="1.2" stroke-dasharray="3 2"/>
  <text x="270" y="180" text-anchor="middle" font-size="11" fill="#555">Dashed: which homework block consumes which module band</text>
  <text x="270" y="200" text-anchor="middle" font-size="11" fill="#555">P5 also needs 02-linear-algebra (triangular / LU det facts)</text>
</svg><div class="cap">Explicit dependency sketch demanded by the research pack: P1→07, P2→08, P3–P5→09 (+02 for Glow).</div></figure>"""

PLAYGROUND = """<pre class="playground"># Study-loop checklist as executable booleans.
# Set each to True only when you honestly finished that step for ONE HW2 part.

checklist = {
    "named_modules_before_opening_solutions": False,
    "rebuilt_tiny_numeric_warm_up": False,
    "wrote_proof_sketch_on_paper": False,
    "checked_matching_slide_cluster": False,
    "only_then_opened_walkthrough_HTML": False,
    "coding_notebook_after_theory": False,
}

ready = all(checklist.values())
print("Ready to claim this HW part is done?", ready)
print("Unchecked steps:")
for k, v in checklist.items():
    if not v:
        print(" -", k)

# Example: force a passing checklist for the demo, then flip back.
demo = {k: True for k in checklist}
print("Demo all-True →", all(demo.values()))
</pre>"""

QUIZ = [
    {
        "q": "HW2 problem 2 (hierarchical ELBO) maps primarily to which module?",
        "choices": [
            "09-flows",
            "08-hierarchical (with 07-vae as the single-layer template)",
            "02-linear-algebra only",
            "00-session only",
        ],
        "answer": "08-hierarchical (with 07-vae as the single-layer template)",
        "why": "Problem 2 is the hierarchical ELBO and comparison. Module 07 supplies the single-latent identity you expand; 08 is the dedicated cluster.",
    },
    {
        "q": "HW2 problem 5 (Glow 1×1 convolution) needs which extra foundation beyond 09-flows?",
        "choices": [
            "03-convexity only",
            "02-linear-algebra (det(AB), triangular/LU log-det, HW factor)",
            "08-hierarchical only",
            "No foundations — Glow is pure engineering",
        ],
        "answer": "02-linear-algebra (det(AB), triangular/LU log-det, HW factor)",
        "why": "Lecture 5 stops at fixed permutations inside RealNVP; Glow’s invertible 1×1 conv is a learned channel mix whose log-det uses linear-algebra facts times spatial size HW.",
    },
    {
        "q": "Recommended study loop order for a theory part is…",
        "choices": [
            "Open solutions → skim takeaways → code",
            "Name modules → tiny warm-up → attempt proof → matching slides → walkthrough if stuck → code last",
            "Code first → reverse-engineer formulas from Tensor shapes",
            "Only watch CS236 videos",
        ],
        "answer": "Name modules → tiny warm-up → attempt proof → matching slides → walkthrough if stuck → code last",
        "why": "The bridge module exists to stop “open solutions first.” Coding after theory keeps library calls from hiding algebra.",
    },
    {
        "q": "HW2 §1.3 (diagonal Gaussian KL) reuses which HW1 skill most directly?",
        "choices": [
            "MADE mask construction",
            "Gaussian KL algebra / affine Gaussian images from HW1 problem 1",
            "Glow LU parameterization",
            "Dequantization bounds",
        ],
        "answer": "Gaussian KL algebra / affine Gaussian images from HW1 problem 1",
        "why": "HW2 asks you to redo the integral for diagonal covariances; HW1’s Gaussian KL is the template. Modules 05–06 rebuild it; 07 consumes the closed form.",
    },
]


def build() -> dict[str, Any]:
    return {
        "id": "10-hw-bridge",
        "title": "Homework bridge",
        "slides": [
            _slide(
                "What is this asking? (orient)",
                "".join(
                    [
                        _box(
                            "think",
                            "What is this asking?",
                            _p(
                                "This module does <strong>not</strong> introduce new math. It maps "
                                "each Homework 1 / Homework 2 theory part onto the slide clusters you "
                                "already walked (or should walk), and it spells out a study loop that "
                                "avoids “open solutions first.” If a homework step feels sudden, the "
                                "matching walkthrough cluster is missing — not a new invention."
                            )
                            + _p(
                                "Research for this deck asked for an explicit table: HW2 P1→07-vae, "
                                "P2→08-hierarchical, P3–P5→09-flows (+02-linear-algebra for Glow). "
                                "That table is the hop-0 core idea."
                            ),
                        ),
                        _box(
                            "prereq",
                            "Two-hop map",
                            _p(
                                "<strong>Hop 0:</strong> HW2 problem map; HW1 reminders; study loop. "
                                "<strong>Hop 1:</strong> module dependencies; where walkthrough "
                                "HTML/PDF live; lecture slide ranges from the study map. "
                                "<strong>Hop 2:</strong> short refresher hooks into ELBO, hierarchical "
                                "ELBO, Gaussian KL, change of variables / coupling — taught in depth "
                                "in modules 05–09; here we only name <em>why</em> you reopen them."
                            ),
                        ),
                        _box(
                            "def",
                            "Glossary (platform + routing acronyms)",
                            _p(
                                "A <dfn>homework bridge</dfn> is an index from problem numbers to "
                                "teaching modules. A <dfn>study loop</dfn> is the ordered checklist: "
                                "name modules → warm-up → attempt → slides → walkthrough → code. "
                                "<dfn>Walkthrough HTML</dfn> means the detailed student-theory pages "
                                "under <code>hw1/</code> and <code>hw2/</code>, not these slides’ "
                                "short HW samples."
                            )
                            + _p(
                                "<dfn>CVAE</dfn> (Conditional VAE) is a VAE whose prior / encoder / "
                                "decoder all condition on a label or side information \\(u\\). "
                                "<dfn>Posterior collapse</dfn> is the failure mode where the approximate "
                                "posterior matches the prior so tightly that the latent is ignored by "
                                "the decoder. <dfn>Dequantization</dfn> turns discrete pixel masses into "
                                "a continuous density model (often by adding noise) so a flow’s "
                                "\\(\\log p\\) is well-defined. <dfn>Flow++</dfn> is a flow paper / "
                                "model family that popularized variational dequantization. "
                                "<dfn>MAF</dfn> (Masked Autoregressive Flow) stacks MADE-style "
                                "conditioners into an invertible autoregressive flow. "
                                "<dfn>RealNVP</dfn> builds flows from affine coupling layers with "
                                "triangular Jacobians. <dfn>Glow</dfn> adds invertible "
                                "\\(1\\times 1\\) convolutions as learned channel permutations. "
                                "<dfn>LU</dfn> (lower–upper) factorization writes an invertible matrix "
                                "as \\(W=PLU\\) so \\(\\log|\\det W|\\) is a cheap sum of log diagonal "
                                "entries — the parameterization Glow uses for those convolutions."
                            ),
                        ),
                    ]
                ),
                sources=[GUIDE, MAP, HW1, HW2, HW2_PDF],
            ),
            _slide(
                "Warm-up: pick one problem, name three modules",
                "".join(
                    [
                        _box(
                            "example",
                            "Warm-up",
                            _p(
                                "Take HW2 §1.3 (diagonal Gaussian KL). Before opening anything: which "
                                "modules? Probability (expectations / integrals), KL (definition + "
                                "nonnegativity), Gaussians &amp; Monte Carlo (moments / closed form). "
                                "The VAE module only <em>consumes</em> the closed form inside the "
                                "regularization term — it should not be your first reread if the "
                                "integral itself is the stuck point. Write the three module ids on "
                                "paper before you open any PDF."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Why this exercise",
                            _p(
                                "<em>Why:</em> homework feels hard when it looks like one giant "
                                "theorem. Naming modules turns it into three short walkthroughs. "
                                "Do the same for §4.1 (coupling): 09-flows + 02-linear-algebra "
                                "(triangular Jacobian), not “the whole Lecture 5 PDF at once.” "
                                "The skill this bridge grades is routing, not memorizing final boxes."
                            ),
                        ),
                        _box(
                            "practice",
                            "Your turn (30 seconds)",
                            _p(
                                "Name three modules for HW2 §2.1 (hierarchical ELBO) and one module "
                                "for HW2 §5.1 (Glow invertibility / Jacobian). Check yourself against "
                                "the diagram on the next slides. If you named only “Lecture 4” for "
                                "problem 2, you skipped the dedicated hierarchical cluster."
                            ),
                        ),
                    ]
                ),
                sources=[MAP, HW2, GUIDE],
            ),
            _slide(
                "Hop 1: dependency diagram",
                "".join(
                    [
                        DEP_SVG,
                        _box(
                            "result",
                            "Read the dashed arrows",
                            _p(
                                "P1 (CVAE) sits on 07-vae, which itself sits on 04–06. P2 sits on "
                                "08-hierarchical (plus the single-layer identity from 07). P3–P5 sit "
                                "on 09-flows; P5 also pulls 02 for determinant algebra. HW1 refresh "
                                "arrows mostly into 04–06 (and MADE → flow notebook AR pieces)."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Course bridge",
                            _p(
                                "The study map’s “order of work” table says the same thing in prose: "
                                "probability → unconditional VAE → conditional ELBO → two latents → "
                                "change of variables → coupling / dequantization / Glow. These slides "
                                "are that table made clickable."
                            ),
                        ),
                    ]
                ),
                sources=[MAP, GUIDE, L4, L5],
            ),
            _slide(
                "HW2 theory → modules (explicit table)",
                "".join(
                    [
                        _box(
                            "result",
                            "Authoritative map (research pack)",
                            _p(
                                "<strong>P1 Conditional VAEs (1.1–1.4)</strong> → "
                                "<code>07-vae</code> (+ <code>04-probability</code>, "
                                "<code>05-kl</code>, <code>06-gaussian-mc</code> for Jensen / KL / "
                                "Gaussian KL / reparam). "
                                "<strong>P2 Hierarchical VAEs (2.1–2.2)</strong> → "
                                "<code>08-hierarchical</code> (+ 07 as the single-layer template). "
                                "<strong>P3 Flow-based priors (3.1–3.2)</strong> → "
                                "<code>09-flows</code> + <code>07-vae</code> (ELBO with a flow prior). "
                                "<strong>P4 Normalizing flows (4.1–4.4)</strong> → "
                                "<code>09-flows</code> (+ density vs mass from 04 for dequantization). "
                                "<strong>P5 Glow 1×1 (5.1–5.2)</strong> → "
                                "<code>09-flows</code> + <code>02-linear-algebra</code>. "
                                "Commit this five-row table before the per-problem hooks below."
                            ),
                        ),
                        _box(
                            "example",
                            "Where the worked proofs live",
                            _p(
                                "<a href=\"../../hw2/theory-solutions.html\">HW2 theory walkthrough</a> · "
                                "<a href=\"../guide/?guide=hw1-hw2\">HTML theory guide</a> · "
                                "Lecture PDFs under <code>lectures/</code> · problem statements in "
                                "<a href=\"../../hw2/theory/DGM-HW2.pdf\">DGM-HW2.pdf</a>. "
                                "These bridge slides intentionally give short samples and hints — "
                                "full solutions stay in the walkthrough so you can attempt first. "
                                "If you catch yourself pasting a final box into a draft answer, stop "
                                "and rebuild the warm-up instead."
                            ),
                        ),
                        _box(
                            "watch",
                            "Gaps the lectures do not fully cover",
                            _p(
                                "Study map callouts: conditional ELBO (write \\(u\\) into every "
                                "density); two-layer hierarchical ELBO (Tomczak §5.5.2); variational "
                                "dequantization (Flow++ / Tomczak §4.1.3.3); Glow 1×1 (Kingma &amp; "
                                "Dhariwal). Modules 07–09 exist partly to fill those gaps in "
                                "walkthrough voice — use them before hunting random blog posts."
                            ),
                        ),
                    ]
                ),
                sources=[HW2_PDF, HW2, MAP, GUIDE, TOMCZAK],
            ),
            _slide(
                "Hop 2 hook: HW2 P1 (CVAE) → what to reopen",
                "".join(
                    [
                        _box(
                            "think",
                            "Problem 1 in one paragraph",
                            _p(
                                "1.1 repeats Jensen and KL-identity proofs with a condition "
                                "\\(u\\) in every density. 1.2 splits reconstruction vs KL against "
                                "the conditional prior \\(p(z\\mid u)\\) and discusses posterior "
                                "collapse. 1.3 is diagonal Gaussian KL. 1.4 is reparameterization "
                                "\\(z=\\mu+\\sigma\\odot\\varepsilon\\). None of that is new "
                                "once modules 05–07 are solid — it is the same algebra with an "
                                "extra letter \\(u\\)."
                            ),
                        ),
                        _box(
                            "example",
                            "Numeric warm-up before 1.1",
                            _p(
                                "If you cannot yet show "
                                "\\(\\log\\mathbb{E}_q[p/q]\\ge\\mathbb{E}_q[\\log(p/q)]\\) on a "
                                "two-point discrete toy, reopen 03/05 Jensen slides before touching "
                                "the conditional write-up. If the Gaussian KL integral is fuzzy, "
                                "reopen 06 — not the CVAE paper — first."
                            ),
                        ),
                        _box(
                            "hwq",
                            "Sample from HW2 §1.2 (paraphrase)",
                            _p(
                                "Explain why matching \\(q(z\\mid x,u)\\) to the prior "
                                "\\(p(z\\mid u)\\) can still leave a Jensen gap, and when that gap "
                                "vanishes only if the decoder ignores \\(z\\). Attempt, then "
                                "<a href=\"../../hw2/theory-solutions.html\">HW2 walkthrough</a>."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Lecture ranges (study map)",
                            _p(
                                "Lecture 4 slides ~30–40 (Jensen/ELBO), ~56–64 (reparam), ~77–84 "
                                "(reconstruction−KL). Optional paper: Sohn et al., CVAE, NeurIPS 2015."
                            ),
                        ),
                    ]
                ),
                sources=[L4, HW2, GUIDE, MAP],
            ),
            _slide(
                "Hop 2 hook: HW2 P2 (hierarchical) → 08",
                "".join(
                    [
                        _box(
                            "think",
                            "Problem 2 in one paragraph",
                            _p(
                                "2.1: apply ELBO–KL to the pair \\((z_1,z_2)\\), substitute "
                                "factorizations, get the three-term hierarchical ELBO, explain the "
                                "outer expectation on the fine KL. 2.2: prove "
                                "\\(\\mathcal L_H=\\mathcal L_M-\\mathbb{E}[\\mathrm{KL}(q(z_2\\mid z_1,x)"
                                "\\| p(z_2\\mid z_1))]\\), hence \\(\\mathcal L_H\\le\\mathcal L_M\\), "
                                "plus the variational representation of an intractable "
                                "\\(\\log p(z_1)\\). Both parts reuse the single-layer identity from "
                                "module 07; the new work is the factorization bookkeeping."
                            ),
                        ),
                        _box(
                            "example",
                            "Tiny check before writing",
                            _p(
                                "On paper: if fine KL is a function of random \\(z_2\\), why is "
                                "evaluating it at \\(\\mathbb{E}[z_2]\\) illegal? (KL nonlinearity / "
                                "tower property — module 08 hop-2 slides.) If that sentence is hard, "
                                "you are not ready to write 2.1 yet. A second check: can you state "
                                "whether adding a latent automatically raises the ELBO? (No — "
                                "\\(\\mathcal L_H\\le\\mathcal L_M\\) for fixed marginal "
                                "\\(q(z_1\\mid x)\\).)"
                            ),
                        ),
                        _box(
                            "result",
                            "Primary module",
                            _p(
                                "Open <strong>08-hierarchical</strong> end-to-end, including the "
                                "discrete playground and the comparison slide. Outside reading named "
                                "on the study map: Tomczak §5.5.2.1; Murphy chapter on VAEs / "
                                "hierarchical latents. Do not start diffusion lectures for this "
                                "problem — different hierarchical story."
                            ),
                        ),
                    ]
                ),
                sources=[HW2, GUIDE, TOMCZAK, MAP],
            ),
            _slide(
                "Hop 2 hook: HW2 P3–P5 (flows) → 09 (+02)",
                "".join(
                    [
                        _box(
                            "think",
                            "Problems 3–5 in one paragraph",
                            _p(
                                "P3 puts a normalizing flow in the VAE prior and asks how the ELBO "
                                "changes, plus equivalence pitfalls. P4 is affine coupling (inverse + "
                                "log-det), then dequantization from continuous densities to discrete "
                                "pixels (uniform vs variational / Flow++). P5 is Glow’s invertible "
                                "\\(1\\times 1\\) convolution: invertibility, Jacobian, LU "
                                "parameterization, and the spatial factor \\(HW\\) in the log-det."
                            ),
                        ),
                        _box(
                            "example",
                            "Warm-up map for §4.1",
                            _p(
                                "Write a 2-D coupling by hand: "
                                "\\(y_1=x_1\\), "
                                "\\(y_2=x_2\\odot\\exp(s(x_1))+t(x_1)\\). "
                                "Jacobian is triangular; log-det is "
                                "\\(\\sum s(x_1)\\); inverse undoes scale-and-shift. "
                                "If that paragraph is not automatic, stay in 09-flows before the "
                                "Glow LU algebra."
                            ),
                        ),
                        _box(
                            "watch",
                            "Dequantization is not “add noise and forget”",
                            _p(
                                "Discrete pixels do not have densities on \\(\\mathbb{R}^d\\). "
                                "Dequantization builds a continuous surrogate and bounds or "
                                "estimates a discrete likelihood — module 09 + probability "
                                "mass-vs-density reminders. Flow++ is the paper trail for "
                                "variational dequantization."
                            ),
                        ),
                        _box(
                            "intuition",
                            "Lecture ranges",
                            _p(
                                "Lecture 5 slides ~3–34 change of variables; ~52–64 RealNVP; "
                                "Glow is outside L5’s main path — use the local Glow PDF under "
                                "<code>sources/papers/</code> plus 02-linear-algebra."
                            ),
                        ),
                    ]
                ),
                sources=[L5, HW2, GUIDE, MAP, SOURCES_IDX],
            ),
            _slide(
                "HW1 reminders still in play",
                "".join(
                    [
                        _box(
                            "think",
                            "What HW2 silently assumes from HW1",
                            _p(
                                "Gaussian KL algebra (HW1 problem 1) → reused in VAE regularization "
                                "and HW2 §1.3. Monte Carlo / importance sampling (HW1 problem 2) → "
                                "reconstruction estimates, dequantization expectations. MADE masks / "
                                "autoregression (HW1 problems 3–4) → MAF in the flow notebook. "
                                "Information measures / Bernoulli KL → intuition for asymmetric "
                                "divergences when reading KL slides. If HW2 feels like brand-new "
                                "math, you are probably re-deriving HW1 under time pressure."
                            ),
                        ),
                        _box(
                            "example",
                            "Numeric bridge: affine Gaussian",
                            _p(
                                "If \\(\\varepsilon\\sim\\mathcal N(0,1)\\) and "
                                "\\(z=2+3\\varepsilon\\), then \\(z\\sim\\mathcal N(2,9)\\). "
                                "That one-line fact is reparameterization in 1-D and the reason "
                                "encoders can output \\((\\mu,\\sigma)\\). Re-derive it once from "
                                "change of variables (module 06) if it feels like a sticker — then "
                                "HW2 §1.4 is mostly notation."
                            ),
                        ),
                        _box(
                            "hwq",
                            "Sample from HW1 (paraphrase)",
                            _p(
                                "Affine image of a Gaussian stays Gaussian — same fact as "
                                "reparameterization. Open "
                                "<a href=\"../../hw1/theory-solutions.html\">HW1 walkthrough</a> "
                                "problem 1 after trying a 1-D case. Then return to HW2 §1.3 and "
                                "check that the diagonal integral is the same template."
                            ),
                        ),
                    ]
                ),
                sources=[HW1, GUIDE, L2, MAP],
            ),
            _slide(
                "Corner cases: studying traps",
                "".join(
                    [
                        _box(
                            "whatif",
                            "What if I only memorize the final ELBO split?",
                            _p(
                                "HW2 asks for two proofs and the equality case. Memorizing "
                                "\\(\\mathcal L=\\mathbb{E}[\\log p(x\\mid z)]-\\mathrm{KL}\\) without "
                                "Jensen/KL paths fails the write-up. Same trap for hierarchical: "
                                "memorizing three terms without the outer-expectation reason fails 2.1."
                            ),
                        ),
                        _box(
                            "watch",
                            "Pasting vs linking",
                            _p(
                                "These slides intentionally give short HW samples and hints. Full "
                                "solutions stay in the walkthrough HTML/PDF so you can attempt first. "
                                "Copying a final box into your submission without the derivation is "
                                "the opposite of the course’s student-walkthrough standard."
                            ),
                        ),
                        _box(
                            "whatif",
                            "What if I start the flow notebook before change-of-variables?",
                            _p(
                                "Study map warning: do not start the flow notebook before the "
                                "change-of-variables lecture/cluster, and do not start problem 2 "
                                "before the ELBO identity in problem 1 is comfortable. Part I of the "
                                "flow notebook is long experimentally; the idea is still coupling."
                            ),
                        ),
                    ]
                ),
                sources=[MAP, HW2, GUIDE],
            ),
            _slide(
                "Playground: study-loop checklist",
                "".join(
                    [
                        _box(
                            "practice",
                            "Executable honesty check",
                            _p(
                                "Pick one HW2 subsection (e.g. §4.1). Flip each boolean to "
                                "<code>True</code> only when that step is honestly done. The "
                                "snippet prints remaining gaps. This is deliberately meta — the "
                                "failure mode this module fights is skipping the checklist."
                            ),
                        ),
                        PLAYGROUND,
                        _box(
                            "hwsol",
                            "Hint for §4.1 specifically",
                            _p(
                                "Triangular Jacobian; \\(s,t\\) nets absent from det; inverse undoes "
                                "scale-and-shift; what-if \\(s\\to-\\infty\\) collapses volume."
                            ),
                        ),
                    ]
                ),
                sources=[MAP, GUIDE],
            ),
            _slide(
                "Suggested study loop + further",
                "".join(
                    [
                        _box(
                            "result",
                            "Ordered loop",
                            _p(
                                "1. Optional intuition video for the module. "
                                "2. Work the slides until you can explain each box aloud without "
                                "looking. "
                                "3. Skim the linked paper section (ELBO / RealNVP / Flow++ / Glow / "
                                "Ladder). "
                                "4. Attempt the matching HW proof on paper; use the theory "
                                "walkthrough only when stuck. "
                                "5. Only then open the coding notebooks. "
                                "Skipping to step 5 first is the most common way to lose both theory "
                                "and simulation points."
                            ),
                        ),
                        _box(
                            "sources",
                            "Keep going",
                            _p(
                                "Theory guide chapters with hwq/hwsol boxes; Lecture PDFs 2, 4, 5 for "
                                "the course’s original slide language; CS236 for a second voice; "
                                "Tomczak book repo (not redistributed here); "
                                "sources/index.json for the curated paper/video list. After HW2: "
                                "Lectures 6–8 (GANs, EBMs, diffusion) use different tools — new "
                                "modules later; do not pull those into problem 2."
                            ),
                        ),
                        _box(
                            "result",
                            "Module takeaway",
                            _p(
                                "Homework is rearrangement of modules 01–09. Explicit map: "
                                "P1→07, P2→08, P3–P5→09 (+02 for Glow). If a step feels sudden, "
                                "rebuild the tiny example in the matching cluster before rereading "
                                "the solution HTML. This bridge is done when you can route any HW2 "
                                "subsection to a cluster without opening solutions first."
                            ),
                        ),
                    ]
                ),
                sources=[MAP, GUIDE, HW1, HW2, TOMCZAK, CS236, SOURCES_IDX],
                videos=[V_CS236, V_3B1B_LA, V_MIT_PROB],
            ),
            _slide(
                "Micro-quiz",
                "".join(
                    [
                        _box(
                            "think",
                            "Pre-quiz routing recitation (paper first)",
                            _p(
                                "Before any click, write four lines: (1) the authoritative map "
                                "P1→07-vae (CVAE / conditional ELBO), P2→08-hierarchical, "
                                "P3–P5→09-flows with P5 also pulling 02-linear-algebra for Glow’s "
                                "invertible \\(1\\times 1\\) and LU log-det; (2) the extra foundation "
                                "beyond 09 for problem 5 — triangular / LU determinant facts and the "
                                "spatial \\(HW\\) factor; (3) the study-loop order — name modules → "
                                "tiny warm-up → attempt proof → matching slides → walkthrough if "
                                "stuck → coding last; (4) which HW1 skill HW2 §1.3 reuses most "
                                "directly (Gaussian KL / affine Gaussian images). If a line stalls, "
                                "reread the glossary box on the orient slide and the explicit table "
                                "slide before you open the quiz widget."
                            ),
                        ),
                        _box(
                            "example",
                            "Self-score before the widget",
                            _p(
                                "One point per line above. 4/4 → treat the quiz as confirmation. "
                                "2–3 → peek at the dependency SVG caption for thirty seconds, then "
                                "answer. 0–1 → do not click yet; rerun the warm-up “name three "
                                "modules” exercise for §1.3 and §5.1. The quiz JSON alone is feedback "
                                "on routing, not a substitute for that paper recitation."
                            ),
                        ),
                        f'<div data-quiz="{json.dumps(QUIZ)}"></div>',
                        _box(
                            "result",
                            "After the quiz — remediation routes",
                            _p(
                                "Missed P2→08 → reopen the hierarchical hook slide and the comparison "
                                "\\(\\mathcal L_H\\le\\mathcal L_M\\) one-liner; do not jump to flows. "
                                "Missed Glow+02 → reread the LU / \\(1\\times 1\\) gloss and the "
                                "P3–P5 hook’s lecture-range note. Missed study-loop order → flip the "
                                "playground checklist booleans honestly for one subsection. Missed "
                                "HW1 Gaussian-KL reuse → reopen HW1 problem 1’s 1-D affine-Gaussian "
                                "fact, then return to §1.3. If the map is solid, finish the thin "
                                "modules you named in the warm-up (their micro-quizzes). The bridge "
                                "itself is done when you can route any HW2 subsection to a cluster "
                                "without opening solutions first."
                            ),
                        ),
                    ]
                ),
                sources=[MAP, HW2, GUIDE],
                quiz=QUIZ,
            ),
        ],
    }


if __name__ == "__main__":
    deck = build()
    print(f"{deck['id']}: {len(deck['slides'])} slides")

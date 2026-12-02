#!/usr/bin/env python3
"""Generate interactive slide decks for the DGM teaching session.

Student-walkthrough standard (AGENTS.md / courses/_shared/student-walkthrough):
  orient → warm-up → derivation + *why* → course bridge → corner/what-if
  → practice → HW sample → further study.

Edit this file, then run:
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
HW1 = {"label": "HW1 theory walkthrough", "href": "../../hw1/theory-solutions.html", "kind": "local"}
HW2 = {"label": "HW2 theory walkthrough", "href": "../../hw2/theory-solutions.html", "kind": "local"}

V_3B1B_CALC = {"label": "3Blue1Brown — Essence of calculus", "href": "https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr"}
V_3B1B_LA = {"label": "3Blue1Brown — Essence of linear algebra", "href": "https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab"}
V_MIT_PROB = {"label": "MIT RES.6-012 Probability", "href": "https://www.youtube.com/playlist?list=PLUl4u3cNGP60hI9OQeCQ5N3TIhngZKv7s"}
V_CS236 = {"label": "Stanford CS236 Deep Generative Models", "href": "https://deepgenerativemodels.github.io/"}


# ---------------------------------------------------------------------------
# 00 · Session
# ---------------------------------------------------------------------------


def deck_session() -> dict:
    """Deep-teaching meta module — canonical source: tools/deck_00_session_deep.py."""
    from deck_00_session_deep import build as build_deep

    return build_deep()


# ---------------------------------------------------------------------------
# 01 · Calculus
# ---------------------------------------------------------------------------


def deck_calculus() -> dict:
    """Deep-teaching module — canonical source: tools/deck_01_calculus_deep.py."""
    from deck_01_calculus_deep import build as build_deep

    return build_deep()



def deck_linalg() -> dict:
    """Deep-teaching module — canonical source: tools/deck_02_linear_algebra_deep.py."""
    from deck_02_linear_algebra_deep import build as build_deep

    return build_deep()



def deck_convex() -> dict:
    """Deep-teaching module — canonical source: tools/deck_03_convexity_deep.py."""
    from deck_03_convexity_deep import build as build_deep

    return build_deep()



def deck_probability() -> dict:
    """Deep-teaching module — canonical source: tools/deck_04_probability_deep.py."""
    from deck_04_probability_deep import build as build_deep

    return build_deep()



def deck_info() -> dict:
    """Deep-teaching KL module — canonical source: tools/deck_05_kl_deep.py."""
    from deck_05_kl_deep import build as build_kl_deep

    return build_kl_deep()


# ---------------------------------------------------------------------------
# 06 · Gaussians & Monte Carlo
# ---------------------------------------------------------------------------


def deck_gaussian_mc() -> dict:
    """Deep-teaching module — canonical source: tools/deck_06_gaussian_mc_deep.py."""
    from deck_06_gaussian_mc_deep import build as build_deep

    return build_deep()



def deck_vae() -> dict:
    """Deep-teaching VAE module — canonical source: tools/deck_07_vae_deep.py."""
    from deck_07_vae_deep import build as build_vae_deep

    return build_vae_deep()


# ---------------------------------------------------------------------------
# 08 · Hierarchical
# ---------------------------------------------------------------------------


def deck_hier() -> dict:
    """Deep-teaching hierarchical VAE module — canonical source: tools/deck_08_hierarchical_deep.py."""
    from deck_08_hierarchical_deep import build as build_deep

    return build_deep()


# ---------------------------------------------------------------------------
# 09 · Flows
# ---------------------------------------------------------------------------


def deck_flows() -> dict:
    """Deep-teaching flows module — canonical source: tools/deck_09_flows_deep.py."""
    from deck_09_flows_deep import build as build_flows_deep

    return build_flows_deep()



def deck_hw_bridge() -> dict:
    """Deep-teaching homework bridge — canonical source: tools/deck_10_hw_bridge_deep.py."""
    from deck_10_hw_bridge_deep import build as build_deep

    return build_deep()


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
        "summary": "Bottom-up student-walkthrough slides from calculus to VAEs and flows for Homeworks 1–2.",
        "modules": catalog_modules,
    }
    (ROOT / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print("catalog.json updated")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Canonical deep-teaching deck for 06-gaussian-mc (Gaussians & Monte Carlo).

Loaded by build_decks.py. Edit deep_data/06-gaussian-mc.json (or this loader), then run build_decks.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build() -> dict[str, Any]:
    path = Path(__file__).resolve().parent / "deep_data" / "06-gaussian-mc.json"
    deck = json.loads(path.read_text(encoding="utf-8"))
    assert deck.get("id") == "06-gaussian-mc", deck.get("id")
    assert len(deck.get("slides", [])) >= 12, len(deck.get("slides", []))
    return deck


if __name__ == "__main__":
    d = build()
    print(f"06-gaussian-mc: {len(d['slides'])} slides")

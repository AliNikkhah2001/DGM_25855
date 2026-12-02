#!/usr/bin/env python3
"""Canonical deep-teaching deck for 03-convexity (Convexity & optimization intuition).

Loaded by build_decks.py. Edit deep_data/03-convexity.json (or this loader), then run build_decks.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build() -> dict[str, Any]:
    path = Path(__file__).resolve().parent / "deep_data" / "03-convexity.json"
    deck = json.loads(path.read_text(encoding="utf-8"))
    assert deck.get("id") == "03-convexity", deck.get("id")
    assert len(deck.get("slides", [])) >= 12, len(deck.get("slides", []))
    return deck


if __name__ == "__main__":
    d = build()
    print(f"03-convexity: {len(d['slides'])} slides")

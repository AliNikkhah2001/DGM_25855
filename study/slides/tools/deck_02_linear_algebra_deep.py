#!/usr/bin/env python3
"""Canonical deep-teaching deck for 02-linear-algebra (Linear algebra for flows).

Loaded by build_decks.py. Edit deep_data/02-linear-algebra.json (or this loader), then run build_decks.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build() -> dict[str, Any]:
    path = Path(__file__).resolve().parent / "deep_data" / "02-linear-algebra.json"
    deck = json.loads(path.read_text(encoding="utf-8"))
    assert deck.get("id") == "02-linear-algebra", deck.get("id")
    assert len(deck.get("slides", [])) >= 12, len(deck.get("slides", []))
    return deck


if __name__ == "__main__":
    d = build()
    print(f"02-linear-algebra: {len(d['slides'])} slides")

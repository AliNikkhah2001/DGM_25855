#!/usr/bin/env python3
"""Download open-access papers into study/slides/sources/papers/."""

from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "sources" / "papers"

PAPERS = {
    "kingma-welling-aevb.pdf": "https://arxiv.org/pdf/1312.6114.pdf",
    "kingma-welling-vae-tutorial.pdf": "https://arxiv.org/pdf/1906.02691.pdf",
    "realnvp.pdf": "https://arxiv.org/pdf/1605.08803.pdf",
    "glow.pdf": "https://arxiv.org/pdf/1807.03039.pdf",
    "flowpp.pdf": "https://arxiv.org/pdf/1902.00275.pdf",
    "maf.pdf": "https://arxiv.org/pdf/1705.07057.pdf",
    "nice.pdf": "https://arxiv.org/pdf/1410.8516.pdf",
}


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, url in PAPERS.items():
        dest = ROOT / name
        if dest.exists() and dest.stat().st_size > 50_000:
            print(f"skip {name} ({dest.stat().st_size} bytes)")
            continue
        print(f"fetch {name} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "dgm-slides-fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        dest.write_bytes(data)
        print(f"  wrote {dest} ({len(data)} bytes)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Combined atomic W0.1 (Preflight Smoke) + W1.1 (Corpus Builder) burst for T4 HIGH_RAM."""
from __future__ import annotations

import sys
from pathlib import Path

for p in ["/content/redraft-phase2", "/content/redraft-phase2/experiments/phase2"]:
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

import w0_preflight_smoke
import w1_build_corpora


def main():
    print("=== RUNNING W0.1 PREFLIGHT SMOKE ===")
    w0_preflight_smoke.main()
    print("=== W0.1 PASSED; RUNNING W1.1 CORPUS BUILDER ===")
    w1_build_corpora.main()
    print("=== W0.1 + W1.1 COMPLETE ===")


if __name__ == "__main__":
    main()

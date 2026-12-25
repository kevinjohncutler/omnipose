"""arch_suite/history.py -- validation history of selected runs, side by side.

    python scripts/arch_suite/history.py rods3d__unet__e4000__b2__s0 rods3d__lite16x2__e4000__b2__s0__he
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "outputs" / "arch_suite" / "runs"


def main():
    for name in sys.argv[1:]:
        r = json.load(open(OUT / name / "result.json"))
        print(f"\n{name}  [{r.get('status')}]  train={r.get('train')}")
        print("| epoch | JI 0.8 | JI 0.9 | JI high | thr | flow deg | dist bias | loss | train min |")
        print("|---|---|---|---|---|---|---|---|---|")
        for v in r.get("val", []):
            g = lambda k, f="{:.3f}": "n/a" if v.get(k) is None else f.format(v[k])  # noqa: E731
            v.setdefault("ji90", v.get("ap90"))
            print(f"| {v.get('epoch')} | {g('ji80')} | {g('ji90')} | {g('ji_high')} | {g('mask_threshold', '{:g}')} | "
                  f"{g('flow_deg', '{:.1f}')} | {g('dist_bias', '{:+.2f}')} | {g('train_loss')} | {g('train_minutes', '{:.0f}')} |")


if __name__ == "__main__":
    main()

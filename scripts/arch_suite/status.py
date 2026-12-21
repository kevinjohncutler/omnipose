"""arch_suite/status.py -- one-screen status of queues and runs (no GPU needed)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "outputs" / "arch_suite"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def main():
    print("time", time.strftime("%Y-%m-%d %H:%M"))
    print("\n== queues (spec: rc)")
    for q in sorted((OUT / "queues").glob("*.json")):
        try:
            d = json.load(open(q))
        except Exception:  # noqa: BLE001
            continue
        runs = {r["spec"]: r.get("rc", "running") for r in d.get("runs", [])}
        pending = [s for s in d.get("specs", []) if s not in runs]
        bad = {s: rc for s, rc in runs.items() if rc not in (0, "running")}
        line = f"{d['queue']:10s} gpu{d['gpu']} done={d.get('done', False)} " \
               f"ok={sum(rc == 0 for rc in runs.values())} running={[s for s, rc in runs.items() if rc == 'running']} " \
               f"pending={pending}"
        if bad:
            line += f" FAILED={bad}"
        print(line)

    print("\n== runs not completed")
    for p in sorted((OUT / "runs").glob("*/result.json")):
        try:
            r = json.load(open(p))
        except Exception:  # noqa: BLE001
            print(p.parent.name, "unreadable")
            continue
        if r.get("status") == "completed":
            continue
        v = r.get("val") or [{}]
        last = v[-1]
        err = (r.get("error") or "").strip().splitlines()[-1][:150] if r.get("error") else ""
        print(f"{r.get('status'):9s} {p.parent.name:48s} host={r.get('host')} last_val_epoch={last.get('epoch')} "
              f"mAP={last.get('map')} {err}")

    print("\n== log tails with errors")
    for f in sorted((OUT / "logs").glob("*.log")):
        txt = ANSI.sub("", f.read_text(errors="replace"))
        if "Traceback" in txt:
            last = [ln for ln in txt.strip().splitlines() if ln.strip()][-1][:170]
            print(f"{f.name}: {last}")


if __name__ == "__main__":
    main()

"""Collect milestone-3 metrics (plastic vs static) for the README and the compare page.

Reads results/m3/{plastic,static}/metrics.json (written by nca/evaluate.py) and
writes web/data/m3_recovery.json: per wound type, the median relative-error
curve after wounding plus the success numbers, for both models.
"""

from __future__ import annotations

import json
from pathlib import Path

KINDS = ("circle", "half", "slash")


def main() -> None:
    res = {k: json.loads(Path(f"results/m3/{k}/metrics.json").read_text())
           for k in ("plastic", "static", "homeostatic") if Path(f"results/m3/{k}/metrics.json").exists()}
    out = {"note": "Median relative error (0 = perfect) of 64 creatures per wound type, measured offline with "
                   "nca/evaluate.py; lower and faster-falling is better.",
           "regen_steps": 300}
    for k, m in res.items():
        out[k] = {}
        for kind in KINDS:
            r = m["regeneration"][kind]
            out[k][kind] = {"curve": r["relative_error_curve_median"], "success_rate": r["success_rate"],
                            "n": r["n_valid_wounds"], "steps_to_90pct": r["steps_to_90pct_recovery_median"],
                            "shift_tolerant_success_rate": r["shift_tolerant_success_rate"]}
    Path("web/data").mkdir(parents=True, exist_ok=True)
    Path("web/data/m3_recovery.json").write_text(json.dumps(out))

    arms = list(res)
    print("| wound | seen in training? | " + " | ".join(f"{a}: healed (steps to 90%)" for a in arms) + " |")
    print("|---|---|" + "---|" * len(arms))
    for kind in KINDS:
        cells = [f"{out[a][kind]['success_rate']:.0%} (n={out[a][kind]['n']}; {out[a][kind]['steps_to_90pct']})"
                 for a in arms]
        print(f"| {kind} | {'yes' if kind == 'circle' else 'no'} | " + " | ".join(cells) + " |")
    for k, m in res.items():
        e = m["growth"]["relative_error_at_step"]
        print(k, "growth rel. error: " + ", ".join(f"{s}: {v['median']:.4f}" for s, v in e.items()),
              f"stable {m['growth']['stable_fraction']:.2f}")


if __name__ == "__main__":
    main()

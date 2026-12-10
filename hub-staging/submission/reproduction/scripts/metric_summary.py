"""Aggregate independent decoded-image estimates across training seeds."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t


def stats(values):
    x = list(values)
    n = len(x)
    if not n:
        return None
    avg = mean(x)
    if n == 1:
        return {"n": 1, "mean": avg, "sd": None, "t95_ci": None}
    sd = stdev(x)
    delta = float(t.ppf(0.975, n-1)) * sd / n**0.5
    return {"n": n, "mean": avg, "sd": sd, "t95_ci": [avg - delta, avg + delta]}


def aggregate(run_dirs, allow_smoke=False):
    rows, protocol = defaultdict(dict), {}
    key_fields = (
        "protocol", "n_reference", "n_generated", "reference_split", "reference_pixels_sha256",
        "extractor", "fid_settings", "mmd_settings", "pr_settings", "generated_selection",
        "generated_conditioning_histogram",
    )
    for path in run_dirs:
        path = Path(path)
        run = json.loads((path / "manifest.json").read_text())
        if run["status"] not in ("complete", "completed"):
            raise ValueError(f"run {path.name} is not complete")
        is_smoke = run["profile"] == "smoke"
        if is_smoke and not allow_smoke:
            raise ValueError("smoke runs cannot contribute to scientific evidence")
        seed = run["signature"]["seed"]
        for variant, run_data in run["variants"].items():
            for budget, point in run_data["points"].items():
                item = json.loads((path / point["metrics"]).read_text())
                key = (budget, variant)
                fingerprint = {"upstream": run["upstream"], "profile": run["profile"],
                               "provider": run["provider"], "gpu": run["environment"]["gpu"],
                               **{k: item[k] for k in key_fields}}
                if protocol.setdefault(budget, fingerprint) != fingerprint:
                    raise ValueError(f"inconsistent evaluation conditions for budget {budget}")
                if seed in rows[key]:
                    raise ValueError(f"duplicate training seed {seed} for {variant}/{budget}")
                rows[key][seed] = item["metrics"]
    output = {"note": "Training-seed variation only; paired deltas are learned minus matched. "
                      "t intervals are exploratory and unstable at small n; null at one seed.",
              "protocol": protocol, "estimates": {}, "paired_vs_matched": {}}
    for (budget, variant), per_seed in sorted(rows.items()):
        keys = list(next(iter(per_seed.values())))
        output["estimates"].setdefault(budget, {})[variant] = {
            "seeds": sorted(per_seed), "metrics": {k: stats(r[k] for r in per_seed.values()) for k in keys},
        }
        if variant == "matched":
            continue
        matched = rows.get((budget, "matched"), {})
        paired = sorted(matched.keys() & per_seed.keys())
        output["paired_vs_matched"].setdefault(budget, {})[variant] = {
            "seeds": paired, "metrics": {k: stats(per_seed[s][k] - matched[s][k] for s in paired)
                                        for k in keys},
        }
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--allow-smoke", action="store_true", help="test only; no scientific interpretation")
    args = cli.parse_args()
    report = aggregate(args.runs, args.allow_smoke)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

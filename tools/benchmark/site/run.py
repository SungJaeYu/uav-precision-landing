"""Reproduce the preregistered benchmark or write its example NPZ."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scenes import FAMILIES, INTRINSICS, OPTICS, render


def counts(rows):
    matches = sum(row["expected"] == row["predicted"] for row in rows)
    return {
        "correct": matches,
        "total": len(rows),
        "agreement_pct": round(100 * matches / len(rows), 2),
    }


def breakdown(rows, field):
    subsets = defaultdict(list)
    for row in rows:
        subsets[row[field]].append(row)
    return {key: counts(group) for key, group in subsets.items()}


def summarize(rows):
    families = breakdown(rows, "family")
    worst = min(group["agreement_pct"] for group in families.values())
    fan = Counter((row["expected"], row["predicted"]) for row in rows)
    classes = ("suitable", "unsuitable", "unknown")
    return {
        **counts(rows),
        "false_suitable_on_unsuitable": fan["unsuitable", "suitable"],
        "false_suitable_on_unknown": fan["unknown", "suitable"],
        "family": families,
        "optics": breakdown(rows, "optics"),
        "exposed_or_data_degraded": counts(
            [row for row in rows if row["family"] != "covered"]
        ),
        "mistaken_exposure_assertion": counts(
            [row for row in rows if row["family"] == "covered"]
        ),
        "worst_families": [
            family
            for family, group in families.items()
            if group["agreement_pct"] == worst
        ],
        "confusion_expected_rows_predicted_columns": {
            expected: {actual: fan[expected, actual] for actual in classes}
            for expected in classes
        },
    }


def evaluate(split):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from site_assessment import Intrinsics, Limits, assess

    rows = []
    rescues = regressions = 0
    base, count = (410000, 2) if split == "development" else (920000, 6)
    for family_index, (family, expected) in enumerate(FAMILIES.items()):
        for repeat, optics in enumerate(OPTICS[:count]):
            seed = base + family_index * 100 + repeat
            recording, click = render(family, seed, optics)
            hits = []
            for idx, mode in enumerate(("rgb", "rgb_depth")):
                result = assess(
                    recording["rgb_frames"],
                    recording["heights_m"],
                    Intrinsics(*INTRINSICS),
                    click,
                    limits=Limits(footprint_radius_m=0.5),
                    depth_m=recording["depth_m"] if idx else None,
                    surface_visible=True,
                ).to_dict()
                predicted = result["status"]
                if predicted not in ("suitable", "unsuitable", "unknown"):
                    raise ValueError(f"unexpected verdict {predicted!r}")
                rows.append(
                    {
                        "family": family,
                        "optics": optics,
                        "seed": seed,
                        "mode": mode,
                        "click_xy": list(click),
                        "expected": expected[idx],
                        "predicted": predicted,
                        "reasons": result.get("reasons", []),
                    }
                )
                hits.append(predicted == expected[idx])
            rescues += not hits[0] and hits[1]
            regressions += hits[0] and not hits[1]
    paired_new_resolutions = sum(
        rows[i]["predicted"] == "unknown"
        and rows[i + 1]["predicted"] != "unknown"
        and rows[i + 1]["predicted"] == rows[i + 1]["expected"]
        for i in range(0, len(rows), 2)
    )
    return {
        "split": split,
        "summary": summarize(rows),
        "modes": {
            mode: summarize([row for row in rows if row["mode"] == mode])
            for mode in ("rgb", "rgb_depth")
        },
        "depth_corrected_rgb_errors": rescues,
        "depth_introduced_errors": regressions,
        "depth_correctly_resolved_rgb_unknown": paired_new_resolutions,
        "trials": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--split", choices=("development", "final"))
    choice.add_argument("--example", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.example:
        recording, click = render("gentle", 410100, "clear")
        np.savez_compressed(args.example, **recording)
        print(f"{args.example} reference click {click}")
        return
    if not args.output:
        parser.error("--split requires --output")
    report = evaluate(args.split)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for mode, group in report["modes"].items():
        print(f"{mode} {group['correct']}/{group['total']} ({group['agreement_pct']}%)")


if __name__ == "__main__":
    main()

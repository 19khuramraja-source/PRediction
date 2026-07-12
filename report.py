"""Aggregate retrodict.py results (T15) into markdown + JSON.

Real footage and simulated footage are reported SEPARATELY and never
pooled — the headline number must be quotable on real footage alone.

  python report.py --results results/retrodict.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

REAL_SOURCES = ("cadp", "tudat-real")
SIM_SOURCES = ("tudat-sim",)


def _percentiles(values):
    if not values:
        return None
    arr = np.array(values, float)
    return {"median": round(float(np.percentile(arr, 50)), 2),
            "p25": round(float(np.percentile(arr, 25)), 2),
            "p75": round(float(np.percentile(arr, 75)), 2)}


def summarise(clips) -> dict:
    positives = [c for c in clips if c.get("positive")]
    scored = [c for c in positives if c.get("predicted") is not None]
    predicted = [c for c in scored if c["predicted"]]
    negatives = [c for c in clips if not c.get("positive", True)]
    false_alerts = [c for c in negatives if c.get("false_alert")]
    leads = [c["lead_time_s"] for c in predicted
             if c.get("lead_time_s") is not None]
    return {
        "n_clips": len(clips),
        "n_positive": len(positives),
        "n_scored": len(scored),
        "n_unscored_no_onset": len(positives) - len(scored),
        "recall": (round(len(predicted) / len(scored), 3)
                   if scored else None),
        "lead_time_s": _percentiles(leads),
        "n_negative": len(negatives),
        "false_alert_rate": (round(len(false_alerts) / len(negatives),
                                   3) if negatives else None),
        "by_subtype": dict(Counter(
            c.get("subtype") or "generic" for c in predicted)),
        "errors": sum(1 for c in clips if c.get("error")),
    }


def _row(name, s):
    lt = s["lead_time_s"] or {}
    fmt = (lambda v: "n/a" if v is None else v)
    return (f"| {name} | {s['n_scored']}/{s['n_positive']} | "
            f"{fmt(s['recall'])} | {fmt(lt.get('median'))} | "
            f"{fmt(lt.get('p25'))} | {fmt(lt.get('p75'))} | "
            f"{s['n_negative']} | {fmt(s['false_alert_rate'])} |")


def to_markdown(groups, params) -> str:
    lines = [
        "# Retrospective accident validation",
        "",
        f"Detector: `{params.get('detector')}` "
        f"(conf {params.get('conf')}, imgsz {params.get('imgsz')}), "
        f"geometry-free: {params.get('no_geometry')}",
        "",
        "Real and simulated footage are reported separately — the",
        "real-footage rows are the quotable ones. `scored` counts",
        "positive clips with an annotated onset.",
        "",
        "| source | scored/pos | recall | lead median (s) | p25 | p75 "
        "| negatives | false-alert rate |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, s in groups.items():
        lines.append(_row(name, s))
    lines += ["", "## Predicted-first subtypes (real footage)", ""]
    for sub, n in groups["REAL (all real sources)"][
            "by_subtype"].items():
        lines.append(f"- {sub}: {n}")
    if not groups["REAL (all real sources)"]["by_subtype"]:
        lines.append("- (none)")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/retrodict.json")
    ap.add_argument("--out-md", default="results/report.md")
    ap.add_argument("--out-json", default="results/report.json")
    args = ap.parse_args(argv)

    with open(args.results) as f:
        payload = json.load(f)
    clips = payload["clips"]

    groups = {}
    for source in sorted({c["source"] for c in clips}):
        groups[source] = summarise(
            [c for c in clips if c["source"] == source])
    groups["REAL (all real sources)"] = summarise(
        [c for c in clips if c["source"] in REAL_SOURCES])
    groups["SIM (never pooled with real)"] = summarise(
        [c for c in clips if c["source"] in SIM_SOURCES])

    md = to_markdown(groups, payload.get("params", {}))
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(md)
    with open(args.out_json, "w") as f:
        json.dump({"params": payload.get("params", {}),
                   "groups": groups}, f, indent=2)
    print(md)
    print(f"-> {args.out_md}  {args.out_json}")


if __name__ == "__main__":
    main()

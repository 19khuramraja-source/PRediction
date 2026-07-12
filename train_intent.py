"""Self-labelled intent model training (T5).

  python run.py --config configs/traffic_junction.yaml \
      --video test_clip.mp4 --events runs/traffic.jsonl
  python train_intent.py --events "runs/*.jsonl" --out models/intent_v2.pkl

Consumes core.track_state records (features from ff/features.py, the
same extractor used at inference). Self-labels:
  pedestrian: 1 if the track enters the road within --n-within-s
              seconds of the frame (pre-entry frames only)
  vehicle:    1 if the track eventually crossed the stop line,
              0 if it stopped short (pre-line frames only)
Trains one scikit-learn GBM per class (sklearn is an optional extra —
lazy import), saves a pickle plus a model card JSON alongside it, and
prints train/test AUC.
"""
import argparse
import glob
import hashlib
import json
import pickle
import time
from pathlib import Path

from ff.features import FEATURES


def parse_records(paths) -> dict:
    """(source_file, track_id) -> time-ordered core.track_state rows."""
    groups = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("topic") != "core.track_state":
                    continue
                groups.setdefault((path, rec["track"]), []).append(rec)
    for rows in groups.values():
        rows.sort(key=lambda r: r["t"])
    return groups


def build_datasets(groups, n_within_s=3.0):
    """-> {"pedestrian": (X, y, track_keys), "vehicle": (...)}"""
    ped_x, ped_y, ped_k = [], [], []
    veh_x, veh_y, veh_k = [], [], []
    for key, rows in groups.items():
        if len(rows) < 3:
            continue
        label = rows[0]["label"]
        if label == "person":
            for i, row in enumerate(rows):
                if row["in_road"]:
                    continue  # label only pre-entry frames
                entered = any(
                    r["in_road"] and r["t"] - row["t"] <= n_within_s
                    for r in rows[i + 1:])
                ped_x.append(row["features"])
                ped_y.append(1 if entered else 0)
                ped_k.append(key)
        else:
            crossed = any(r["past_line"] for r in rows)
            for row in rows:
                if row["past_line"]:
                    continue  # label only pre-line frames
                veh_x.append(row["features"])
                veh_y.append(1 if crossed else 0)
                veh_k.append(key)
    return {"pedestrian": (ped_x, ped_y, ped_k),
            "vehicle": (veh_x, veh_y, veh_k)}


def split_by_track(x, y, keys, test_frac=0.25):
    """Deterministic per-track split — no frame leakage across sets."""
    def is_test(key):
        digest = hashlib.md5(str(key).encode()).hexdigest()
        return int(digest, 16) % 100 < test_frac * 100

    tr, te = ([], [], []), ([], [], [])
    for xi, yi, ki in zip(x, y, keys):
        bucket = te if is_test(ki) else tr
        bucket[0].append(xi)
        bucket[1].append(yi)
        bucket[2].append(ki)
    return tr, te


def train_one(x, y, keys, test_frac=0.25):
    """-> (model | None, card dict). Lazy sklearn import."""
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    card = {"n_samples": len(y), "n_tracks": len(set(keys)),
            "n_positive": int(sum(y))}
    if len(set(y)) < 2:
        card["note"] = "single-class data; model not trained"
        return None, card
    (xtr, ytr, _), (xte, yte, _) = split_by_track(x, y, keys, test_frac)
    if len(set(ytr)) < 2:  # unlucky split: train on everything
        xtr, ytr, xte, yte = x, y, [], []
    model = GradientBoostingClassifier(random_state=0)
    model.fit(xtr, ytr)
    card["n_train"] = len(ytr)
    card["n_test"] = len(yte)
    card["auc_train"] = round(float(roc_auc_score(
        ytr, model.predict_proba(xtr)[:, 1])), 4)
    if yte and len(set(yte)) == 2:
        card["auc_test"] = round(float(roc_auc_score(
            yte, model.predict_proba(xte)[:, 1])), 4)
    else:
        card["auc_test"] = None
    return model, card


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", nargs="+", required=True,
                    help="JSONL run logs (globs ok)")
    ap.add_argument("--out", default="models/intent_v2.pkl")
    ap.add_argument("--n-within-s", type=float, default=3.0)
    ap.add_argument("--test-frac", type=float, default=0.25)
    args = ap.parse_args(argv)

    paths = sorted(p for pat in args.events for p in glob.glob(pat))
    if not paths:
        raise SystemExit("no run logs matched --events")
    groups = parse_records(paths)
    datasets = build_datasets(groups, args.n_within_s)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"features": FEATURES, "n_within_s": args.n_within_s}
    cards = {"features": FEATURES, "n_within_s": args.n_within_s,
             "runs": paths, "trained_at": time.strftime("%F %T"),
             "models": {}}
    for kind, (x, y, keys) in datasets.items():
        model, card = train_one(x, y, keys, args.test_frac)
        bundle[kind] = model
        cards["models"][kind] = card
        auc = card.get("auc_test")
        print(f"{kind:>10}: {card['n_samples']} samples / "
              f"{card['n_tracks']} tracks, "
              f"AUC train={card.get('auc_train', 'n/a')} "
              f"test={'n/a' if auc is None else auc}")

    with open(out, "wb") as f:
        pickle.dump(bundle, f)
    with open(out.with_suffix(".json"), "w") as f:
        json.dump(cards, f, indent=2)
    print(f"model -> {out}  card -> {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()

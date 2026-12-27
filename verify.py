"""Verify a complete OSF download and reproduce the principal table summaries."""
import csv, hashlib, json, argparse
from pathlib import Path
from statistics import mean
from collections import Counter


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify(root, load):
    for row in rows(root / "files.csv"):
        p = (root / row["file"]).resolve()
        check(
            root.resolve() in p.parents
            and hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"],
            row["file"],
        )
    entries = rows(root / "checkpoints.csv")
    expected = {
        f"{name}_{seed}"
        for name in ["dinov2", "clip", "mae", "vit", "convnext", "cornet"]
        for seed in range(5 if name in ("convnext", "cornet") else 10)
    }
    check(
        len(entries) == 50
        and {x["family"] + "_" + x["seed"] for x in entries} == expected,
        "Unexpected model list",
    )
    for row in entries:
        name = row["family"]
        p = root / row["file"]
        check(
            p == root / "weights" / name / ("seed_" + row["seed"] + ".pt"),
            "Unexpected filename",
        )
        check(
            p.stat().st_size == int(row["bytes"])
            and hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"],
            p,
        )
        if load:
            from model import load_memory
            from torch import nn

            load_memory(nn.Identity(), name, p)
    print("Verified 50 checkpoints and source tables.")
    folder = root / "Source_Data"
    data = rows(folder / "Fig2_Fig4_hits.csv")
    check(
        Counter(x["model"] for x in data) == Counter({k: 219 for k in expected}),
        "Image counts",
    )

    def pct(data, key):
        return round(100 * mean(float(x[key]) for x in data), 2)

    scores = [pct(data, k) for k in ("pre", "gray", "full", "shared_plus_global")]
    print("Pre, gray, full, shared + global (%)", scores)
    check(scores == [17.85, 56.26, 53.49, 52.24], "Recognition outcomes")
    gates = rows(folder / "Fig3_interventions.csv")
    print(
        "Matched, shuffled correspondence, shuffled weights (%)",
        [pct(gates, k) for k in ("check_match", "check_broken", "check_weight_only")],
    )
    data = rows(folder / "Fig4f_write.csv")
    print(
        "Foreground, random, background (%)",
        [
            pct([row for row in data if row["location"] == v], "accuracy")
            for v in ("FG", "Random", "BG")
        ],
    )
    cues = rows(folder / "Fig5_model_item.csv")
    print(
        "Cue accuracy (%)",
        {
            k: pct(cues, "hit_" + k)
            for k in ["gray", "fg_only", "silhouette", "bg_only", "text", "unrelated"]
        },
    )
    context = json.loads((folder / "Fig6_layout.json").read_text(encoding="utf8"))
    print(
        "Adjusted grouping effects",
        {k: context[k + "deltacontext"]["delta"] for k in ["V1", "LOC", "FG"]},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--load", action="store_true", help="Validate tensor names and shapes on CPU"
    )
    args = p.parse_args()
    verify(args.root, args.load)

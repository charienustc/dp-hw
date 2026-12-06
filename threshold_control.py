"""Isolate the effect of adjusting a decision threshold without any mixed-source training."""
import csv

import numpy as np

from adapt import MIX, validation_rank
from benchmark import read, save
from experiment import metrics
from resources import digest


def read_scores(name, model):
    with (MIX / (name + ".csv")).open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return (np.array([int(r["label"]) for r in rows]), np.array([float(r[model]) for r in rows]),
            np.array([r["novel_template"] == "1" for r in rows]))


def calibrate():
    reference = read(MIX / "selection.json")["reference"]
    a, sa, _ = read_scores("source_validation", reference)
    b, sb, _ = read_scores("extra_validation", reference)
    def at(t):
        return dict(threshold=t, source_val=metrics(a, sa, t), extra_val=metrics(b, sb, t))
    fixed = max((at(i/100) for i in range(5,96)), key=validation_rank)
    save(MIX / "threshold_lock.json", dict(reference=reference, choice=fixed,
         validation_sha256={n:digest(MIX / (n+".csv")) for n in ("source_validation","extra_validation")}))


def evaluate():
    fixed = read(MIX / "threshold_lock.json")
    reference = fixed["reference"]
    m = fixed["choice"]
    for subset in ("test", "fresh"):
        labels, scores, novel = read_scores(subset, reference)
        m[subset] = metrics(labels, scores, m["threshold"])
        if subset == "test":
            m["novel"] = metrics(labels[novel], scores[novel], m["threshold"])
    save(MIX / "threshold_control.json", fixed)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select","evaluate"))
    args = parser.parse_args()
    if args.stage == "select":
        calibrate()
    else:
        evaluate()

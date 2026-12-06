"""Measure an optional opt-out-footer policy with the final model and threshold fixed."""
import csv

import numpy as np
import torch

from adapt import MIX, partitions
from benchmark import read, save, source
from corpus import split_training
from experiment import metrics
from model import ART
from predict import load_predictor
from promotion import OFFER


def audit():
    lock = read(MIX / "selection.json")
    name = lock["selected"]
    threshold = lock["models"][name]["threshold"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predict = load_predictor(name, ART, device, block_promotions=True)
    train, _, _ = split_training(source("train"))
    result = {"model": name, "threshold": threshold, "footer_in_primary_training": {
        y:sum("退订" in r.text and r.label == y for r in train) for y in (0, 1)}}
    test = source("test")
    fresh = partitions(("test",))["test"]
    for part, rows in (("test", test), ("fresh", fresh)):
        with (MIX / (part+".csv")).open(encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        if [int(r["source_line"]) for r in records] != [r.line for r in rows]:
            raise ValueError("Score rows do not match the corpus")
        raw = np.array([float(r[name]) for r in records])
        optional = raw.copy()
        positive_markers = 0
        for i, row in enumerate(rows):
            if "退订" not in row.text:
                continue
            pred = predict(row.text)
            if "去退订提示分数" in pred:
                positive_markers += 1
                optional[i] = max(raw[i], pred["去退订提示分数"])
        labels = np.array([r.label for r in rows])
        result[part] = dict(eligible=positive_markers, default=metrics(labels, raw, threshold),
                            optional=metrics(labels, optional, threshold))
    stress = {0: [], 1: []}
    for row in fresh:
        if "退订" in row.text or not OFFER.search(row.text):
            continue
        base = predict(row.text)
        altered = predict(row.text+" 退订回T。")
        if "原文分数" not in altered:
            raise ValueError("Footer test did not reach the optional policy")
        stress[row.label].append((base["垃圾类分数"], altered["原文分数"], altered["垃圾类分数"]))
    for y, group in stress.items():
        values = np.asarray(group).reshape(-1, 3)
        key = "paired_suffix_on_fresh_spam" if y else "paired_suffix_on_fresh_ham"
        result[key] = dict(n=len(group), detected=dict(zip(("original","with_footer","optional"),
                              (values >= threshold).sum(axis=0).tolist())))
    save(MIX / "promotion.json", result)
    print(result)


if __name__ == "__main__":
    audit()

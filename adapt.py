"""Mixed-source training with reserved templates for fresh evaluation."""
import argparse
import csv
import hashlib
import heapq
import re

import joblib
import numpy as np
import torch
from sklearn.base import clone

from benchmark import (ART, OUT, SEEDS, BLEND_WEIGHTS, checkpoint_name, latency, paired_interval, read, save, source, write_scores)
from corpus import Row, split_training
from external import sample_external
from experiment import metrics
from model import encode, load_cnn, normalize, probabilities, template
from resources import EXTERNAL, EXTERNAL_SHA, digest
from transfer import fit, predict_texts

MIX = ART / "adaptation"
SIZES = {"train": 3000, "validation": 500, "test": 1000}
SALT = b"mixed-sms-v1:"
REDACTION = re.compile(r"<num>|x{2,}|\*{2,}", re.I)


def family(text):
    key = REDACTION.sub("占位符", template(text))
    return "".join(c for c in key if c.isalnum())


def prepare():
    original = source("train") + source("test")
    initial, _ = sample_external({r.group for r in original})
    blocked = {family(r.text) for r in original + initial}
    first, conflicts = {}, set()
    with EXTERNAL.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            label, sep, body = line.rstrip("\r\n").partition("\t")
            if not sep or label not in ("0", "1"):
                continue
            group = family(body)
            if not group or group in blocked:
                continue
            if group not in first:
                first[group] = (line_no, int(label))
            elif first[group][1] != int(label):
                conflicts.add(group)
    manifest = []
    for label in (0, 1):
        pool = (key for key, (_, y) in first.items() if y == label and key not in conflicts)
        def rank(key):
            return hashlib.sha256(SALT + key.encode()).digest()
        selected = heapq.nsmallest(sum(SIZES.values()), pool, key=rank)
        if len(selected) != sum(SIZES.values()):
            raise ValueError("Insufficient disjoint templates")
        offset = 0
        for part, n in SIZES.items():
            for key in selected[offset:offset + n]:
                manifest.append((part, first[key][0], label, hashlib.sha256(key.encode()).hexdigest()))
            offset += n
    MIX.mkdir(parents=True, exist_ok=True)
    with (MIX / "partitions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["partition", "source_line", "label", "family_sha256"])
        writer.writerows(sorted(manifest, key=lambda x: x[1]))


def partitions(parts):
    if digest(EXTERNAL) != EXTERNAL_SHA:
        raise ValueError("Wrong external corpus")
    with (MIX / "partitions.csv").open(encoding="utf-8") as stream:
        wanted = {int(r["source_line"]): r for r in csv.DictReader(stream) if r["partition"] in parts}
    result = {part: [] for part in parts}
    with EXTERNAL.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if number not in wanted:
                continue
            r = wanted[number]
            label, text = line.rstrip("\r\n").split("\t", 1)
            text = normalize(text)
            key = family(text)
            if label != r["label"] or hashlib.sha256(key.encode()).hexdigest() != r["family_sha256"]:
                raise ValueError("External sample differs from manifest")
            result[r["partition"]].append(Row(number, text, int(label), key))
    for part in parts:
        if len(result[part]) != 2 * SIZES[part]:
            raise ValueError("Incomplete external partition")
    return result


def train(device, seeds):
    rows, val, _ = split_training(source("train"))
    extra = partitions(("train", "validation"))
    rows.extend(extra["train"])
    # scikit-learn 的 clone 复制基线超参数，再用两份语料重新拟合。本项目在两份验证集上选择阈值和融合权重。
    # https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/base.py
    model = clone(joblib.load(ART / "tfidf.joblib")["model"])
    model.fit([r.text for r in rows], [r.label for r in rows])
    joblib.dump(model, MIX / "tfidf.joblib", compress=3)
    for seed in seeds:
        name = checkpoint_name(seed)
        fit(device, seed, OUT / name, MIX / name, rows, [val, extra["validation"]], 1e-5, 2)


def tag(name, seed):
    return name if seed == 42 else f"{name}_{seed}"


def mix_scores(rows, device, reference):
    texts = [r.text for r in rows]
    linear = joblib.load(MIX / "tfidf.joblib")
    scores = {"mixed_lr": linear.predict_proba(texts)[:, 1]}
    scores["tfidf"] = joblib.load(ART / "tfidf.joblib")["model"].predict_proba(texts)[:, 1]
    if reference in ("macbert", "blend"):
        source_bert = predict_texts(OUT / "macbert", texts, device)
        if reference == "blend":
            w = read(OUT / "selection.json")["models"]["blend"]["macbert_weight"]
            scores[reference] = w * source_bert.astype(np.float64) + (1-w) * scores["tfidf"]
        else:
            scores[reference] = source_bert
    elif reference != "tfidf":
        net, pack = load_cnn(ART / (reference + ".pt"), device)
        ids, lens = encode(texts, pack["vocab"], pack["width"])
        scores[reference] = probabilities(net, ids, lens, device)
    for seed in SEEDS:
        scores[tag("mixed_macbert", seed)] = predict_texts(MIX / checkpoint_name(seed), texts, device)
    return scores


def weighted(scores, w, seed):
    return w * scores[tag("mixed_macbert", seed)].astype(np.float64) + (1-w) * scores["mixed_lr"]


def hashes():
    files = [MIX / "tfidf.joblib", MIX / "partitions.csv", OUT / "selection.json"]
    for seed in SEEDS:
        files.extend(MIX / checkpoint_name(seed) / name for name in
                     ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"))
    return {p.relative_to(ART).as_posix(): digest(p) for p in files}


def validation_rank(row):
    a, b = row["source_val"], row["extra_val"]
    return min(a["f1"], b["f1"]), a["f1"] + b["f1"], -a["fp"] - b["fp"], -abs(row["threshold"] - .5)


def select(device):
    _, val, _ = split_training(source("train"))
    extra = partitions(("validation",))["validation"]
    rows = val + extra
    labels = np.array([r.label for r in rows])
    first = read(OUT / "selection.json")
    ref = first["selected"]
    scores = mix_scores(rows, device, ref)
    def assess(values, t):
        return dict(threshold=t, source_val=metrics(labels[:len(val)], values[:len(val)], t),
                    extra_val=metrics(labels[len(val):], values[len(val):], t))
    def tune(values):
        return max((assess(values, i / 100) for i in range(5, 96)), key=validation_rank)
    models = {name: assess(scores[name], first["models"][name]["threshold"]) for name in ("tfidf", ref)}
    models.update({name: tune(values) for name, values in scores.items() if name.startswith("mixed_")})
    grid = [dict(macbert_weight=w, **tune(weighted(scores, w, 42))) for w in BLEND_WEIGHTS]
    blend = max(grid, key=validation_rank)
    for seed in SEEDS:
        name = tag("mixed_blend", seed)
        scores[name] = weighted(scores, blend["macbert_weight"], seed)
        models[name] = dict(macbert_weight=blend["macbert_weight"], **tune(scores[name]))
    candidates = list(dict.fromkeys(("tfidf", ref, "mixed_lr", "mixed_macbert", "mixed_blend")))
    selected = max(candidates, key=lambda n: validation_rank(models[n]))
    write_scores(MIX / "source_validation.csv", val, {n: s[:len(val)] for n, s in scores.items()})
    write_scores(MIX / "extra_validation.csv", extra, {n: s[len(val):] for n, s in scores.items()})
    save(MIX / "selection.json", dict(selected=selected, reference=ref, models=models, grid=grid,
                                       checkpoints=hashes(), primary_checksums=first["checkpoints"]))
    print("Mixed validation:", selected, models[selected], flush=True)


def evaluate(device):
    lock = read(MIX / "selection.json")
    if lock["checkpoints"] != hashes() or any(digest(ART / p) != h for p, h in lock["primary_checksums"].items()):
        raise ValueError("A checkpoint or partition has changed since validation")
    models, selected, ref = lock["models"], lock["selected"], lock["reference"]
    train, val, _ = split_training(source("train"))
    known = {r.group for r in train + val}
    primary = source("test")
    unseen = np.array([r.group not in known for r in primary])
    fresh = partitions(("test",))["test"]
    output = dict(selected=selected, reference=ref, models=models, paired={}, grid=lock["grid"],
                  seeds=list(SEEDS), external_per_class=SIZES, manifest_hash=digest(MIX / "partitions.csv"),
                  histories={str(s):read(MIX / checkpoint_name(s) / "training.json") for s in SEEDS})
    for part, rows in (("test", primary), ("fresh", fresh)):
        values = mix_scores(rows, device, ref)
        labels = np.array([r.label for r in rows])
        for seed in SEEDS:
            key = tag("mixed_blend", seed)
            values[key] = weighted(values, models[key]["macbert_weight"], seed)
        masks = {part: np.ones(len(rows), dtype=bool)}
        if part == "test":
            masks.update(novel=unseen, seen=~unseen)
        for subset, mask in masks.items():
            for name, s in values.items():
                models[name][subset] = metrics(labels[mask], s[mask], models[name]["threshold"])
            output["paired"][subset] = paired_interval(rows, values, models, selected, mask, part=="fresh", ref)
        write_scores(MIX / (part+".csv"), rows, values, unseen if part=="test" else None)
    save(MIX / "results.json", output)
    for name in dict.fromkeys(("tfidf", ref, "mixed_lr", "mixed_macbert", "mixed_blend")):
        print(name, {s: round(models[name][s]["f1"], 4) for s in ("source_val","extra_val","test","novel","fresh")})

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "train", "select", "evaluate", "latency"))
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = cli.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "train":
        train(args.device, args.seeds)
    elif args.stage == "select":
        select(args.device)
    elif args.stage == "evaluate":
        evaluate(args.device)
    else:
        lock = read(MIX / "selection.json")
        latency(list(dict.fromkeys(("multi", "mixed_lr", lock["selected"]))), MIX)

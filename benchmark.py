"""Seed repetitions, validation-only selection and evaluation on two fixed corpora."""
import argparse
import csv
import json
import time

import joblib
import numpy as np
import torch

from corpus import SEED, load_file, split_training
from download import EXPECTED_SHA256
from experiment import metrics, threshold_on_validation, train_cnn
from external import sample_external
from model import ART, DATA, encode, load_cnn, probabilities
from resources import digest, EXTERNAL_SHA, EXTERNAL_REV
from transfer import checkpoint_name, predict_texts

OUT = ART / "optimization"
SEEDS = (42, 73, 101)
CNN = ("single", "multi")
BASE = ("tfidf", *CNN, "macbert")
BLEND_WEIGHTS = (.25, .50, .75)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def source(part):
    filename = "mudou_spam." + part
    rows, info = load_file(DATA / filename)
    if info["sha256"] != EXPECTED_SHA256[filename]:
        raise ValueError(f"Incorrect corpus: {filename}")
    return rows


def cnn_file(name, seed):
    return ART / (name + ".pt") if seed == SEED else OUT / f"{name}_{seed}.pt"


def repeat(device):
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, _ = split_training(source("train"))
    info = read(ART / "results.json")
    histories = {}
    for name in CNN:
        _, original = load_cnn(cnn_file(name, SEED))
        histories[name] = {str(SEED): info["models"][name]}
        for seed in SEEDS[1:]:
            result, _ = train_cnn(f"{name}_{seed}", original["kernels"], original["channels"],
                                  train, val, original["vocab"], original["width"],
                                  info["epoch_limit"], device, OUT, seed=seed)
            histories[name][str(seed)] = result
    save(OUT / "seeds.json", histories)


def model_scores(rows, device):
    texts = [r.text for r in rows]
    scores = {"tfidf": joblib.load(ART / "tfidf.joblib")["model"].predict_proba(texts)[:, 1]}
    for seed in SEEDS:
        key = checkpoint_name(seed)
        scores[key] = predict_texts(OUT / key, texts, device)
    for name in CNN:
        for seed in SEEDS:
            net, pack = load_cnn(cnn_file(name, seed), device)
            tokens, lengths = encode(texts, pack["vocab"], pack["width"])
            key = name if seed == SEED else f"{name}_{seed}"
            scores[key] = probabilities(net, tokens, lengths, device)
    return scores


def combine(scores, weight, seed=SEED):
    return weight * scores[checkpoint_name(seed)].astype(np.float64) + (1 - weight) * scores["tfidf"]


def write_scores(path, rows, scores, unseen=None):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_line", "label", "novel_template", *scores])
        for i, r in enumerate(rows):
            writer.writerow([r.line, r.label, int(unseen[i]) if unseen is not None else 1,
                             *(float(s[i]) for s in scores.values())])


def checkpoint_hashes():
    files = [ART / "tfidf.joblib"]
    for seed in SEEDS:
        files.extend(OUT / checkpoint_name(seed) / name for name in
                     ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"))
    files.extend(cnn_file(name, seed) for name in CNN for seed in SEEDS)
    return {path.relative_to(ART).as_posix(): digest(path) for path in files}


def select(device):
    _, val, _ = split_training(source("train"))
    labels = np.array([r.label for r in val])
    scores = model_scores(val, device)
    models = {}

    def calibrate(values):
        threshold = threshold_on_validation(labels, values)
        return dict(threshold=threshold, val=metrics(labels, values, threshold))

    for name, values in scores.items():
        models[name] = calibrate(values)
    grid = []
    for weight in BLEND_WEIGHTS:
        grid.append(dict(macbert_weight=weight, **calibrate(combine(scores, weight))))
    def rank(model):
        return model["val"]["f1"], -model["val"]["fp"]
    blend = max(grid, key=rank)
    models["blend"] = blend
    selected = max((*BASE, "blend"), key=lambda n: rank(models[n]))
    scores["blend"] = combine(scores, blend["macbert_weight"])
    for seed in SEEDS[1:]:
        name = f"blend_{seed}"
        scores[name] = combine(scores, blend["macbert_weight"], seed)
        models[name] = calibrate(scores[name])
    write_scores(OUT / "validation.csv", val, scores)
    save(OUT / "selection.json", dict(selected=selected, models=models, blend_grid=grid,
                                      checkpoints=checkpoint_hashes(), source_train=EXPECTED_SHA256["mudou_spam.train"]))
    print("Validation choice:", selected, models[selected], flush=True)


def paired_interval(rows, scores, models, selected, mask, balanced=False, reference="multi"):
    # Resample whole template clusters with replacement, preserving the pairing of model outputs.
    groups = {}
    strata = {}
    for i in np.flatnonzero(mask):
        r = rows[i]
        counts = groups.setdefault(r.group, np.zeros((2, 3), dtype=int))
        strata[r.group] = r.label
        for j, name in enumerate((selected, reference)):
            spam = scores[name][i] >= models[name]["threshold"]
            if spam and r.label:
                counts[j, 0] += 1
            elif spam:
                counts[j, 1] += 1
            elif r.label:
                counts[j, 2] += 1
    if balanced:
        buckets = [np.array([c for key, c in groups.items() if strata[key] == label]) for label in (0, 1)]
    else:
        buckets = [np.array(list(groups.values()))]
    # 抽样用 NumPy 2.0.2 的 Generator。这里按短信模板整组抽取，让两种模型始终在同一批样本上比较。
    # https://numpy.org/doc/2.0/reference/random/generator.html
    rng = np.random.default_rng(20261206)
    deltas = []
    for _ in range(5000):
        sums = sum(bucket[rng.integers(len(bucket), size=len(bucket))].sum(axis=0) for bucket in buckets)
        tp, fp, fn = sums.T
        denom = 2 * tp + fp + fn
        if np.all(denom):
            f = 2 * tp / denom
            deltas.append(f[0] - f[1])
    return dict(groups=len(groups), replicates=len(deltas), interval=np.quantile(deltas, [.025, .975]).tolist())


def evaluate(device):
    lock = read(OUT / "selection.json")
    if lock["checkpoints"] != checkpoint_hashes():
        raise ValueError("Weights changed after validation selection")
    models = lock["models"]
    original = source("train")
    train, val, _ = split_training(original)
    test = source("test")
    known = {r.group for r in train + val}
    unseen = np.array([r.group not in known for r in test])
    external, sampling = sample_external({r.group for r in original + test})
    if len({r.group for r in external}) != len(external):
        raise ValueError("Duplicated external templates")
    report = dict(selected=lock["selected"], seeds=list(SEEDS), models=models, blend_grid=lock["blend_grid"],
                  transfer=read(OUT / "macbert/training.json"), sampling=sampling, external_revision=EXTERNAL_REV,
                  external_sha256=EXTERNAL_SHA, paired={})
    seed_histories = read(OUT / "seeds.json")
    for name in CNN:
        for seed in SEEDS:
            key = name if seed == SEED else f"{name}_{seed}"
            models[key]["best_epoch"] = seed_histories[name][str(seed)]["best_epoch"]
    chosen = lock["selected"]
    report["transfer_runs"] = {str(s): read(OUT / checkpoint_name(s) / "training.json") for s in SEEDS}
    for corpus, rows in (("test", test), ("external", external)):
        scores = model_scores(rows, device)
        scores["blend"] = combine(scores, models["blend"]["macbert_weight"])
        for seed in SEEDS[1:]:
            scores[f"blend_{seed}"] = combine(scores, models["blend"]["macbert_weight"], seed)
        labels = np.array([r.label for r in rows])
        masks = {corpus: np.ones(len(rows), dtype=bool)}
        if corpus == "test":
            masks.update(novel=unseen, seen=~unseen)
        for split, mask in masks.items():
            for name, values in scores.items():
                models[name][split] = metrics(labels[mask], values[mask], models[name]["threshold"])
            report["paired"][split] = paired_interval(rows, scores, models, chosen, mask, split == "external")
        write_scores(OUT / (corpus + ".csv"), rows, scores, unseen if corpus == "test" else None)
    save(OUT / "benchmark.json", report)
    for n in (*BASE, "blend"):
        print(n, {s: round(models[n][s]["f1"], 4) for s in ("val", "test", "novel", "external")})


def latency(names=(*BASE, "blend"), out=OUT):
    """Measure CPU time for individual validation SMS with resident models."""
    from predict import load_predictor
    torch.set_num_threads(4)
    _, val, _ = split_training(source("train"))
    rng = np.random.default_rng(20261206)
    sample = rng.choice(len(val), 90, replace=False)
    models = {n: load_predictor(n, ART) for n in names}
    elapsed = {n: [] for n in models}
    for i, idx in enumerate(sample):
        for n in rng.permutation(list(models)):
            start = time.perf_counter_ns()
            models[n](val[idx].text)
            dt = (time.perf_counter_ns() - start) / 1e6
            if i >= 10:
                elapsed[n].append(dt)
    timing = {n: dict(median_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95))) for n, t in elapsed.items()}
    save(out / "latency.json", dict(cpu_threads=4, warmup=10, measured=80, batch=1, timing=timing))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("repeat", "select", "evaluate", "latency"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.stage == "latency":
        latency()
    else:
        dict(repeat=repeat, select=select, evaluate=evaluate)[args.stage](args.device)

"""Train on the source training partition, freeze selection, then evaluate the source test set."""
import argparse
import csv
import json
import os
import platform
import random
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import joblib
import numpy as np
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from corpus import REV, SEED, describe, load_file, split_training
from model import ART, DATA, TextCNN, encode, load_cnn, probabilities


def cpu_model():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def metrics(labels, scores, threshold):
    # 混淆矩阵调用 scikit-learn 1.6.1；以下指标以垃圾短信为正类，由矩阵中的四项计数计算。
    # https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/metrics/_classification.py
    tn, fp, fn, tp = map(int, confusion_matrix(labels, scores >= threshold, labels=[0, 1]).ravel())
    def ratio(a, b):
        return a / b if b else 0.0
    return dict(n=len(labels), tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=ratio(tp + tn, len(labels)), precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn),
                fpr=ratio(fp, tn + fp))


def threshold_on_validation(labels, scores):
    candidates = [i / 100 for i in range(5, 96)]
    def key(t):
        m = metrics(labels, scores, t)
        return m["f1"], -m["fp"], -abs(t - .5)
    return max(candidates, key=key)


def seed_run(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def train_cnn(name, kernels, channels, train, val, vocab, width, epochs, device, output, seed=SEED):
    seed_run(seed)
    X, lens = encode([r.text for r in train], vocab, width)
    y = torch.tensor([r.label for r in train], dtype=torch.float32)
    Xv, lv = encode([r.text for r in val], vocab, width)
    yv = np.array([r.label for r in val])
    loader = DataLoader(TensorDataset(X, lens, y), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    net = TextCNN(len(vocab) + 2, kernels, channels).to(device)
    # 参数更新调用 PyTorch 2.5.1 的 AdamW，训练循环、早停和验证阈值由本项目实现。
    # https://github.com/pytorch/pytorch/blob/v2.5.1/torch/optim/adamw.py
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    path = output / (name + ".pt")
    history = []
    best_epoch, best = 0, -1.0
    for epoch in range(1, epochs + 1):
        net.train()
        total_loss = 0.
        for tokens, lengths, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = net(tokens.to(device), lengths.to(device))
            loss = F.binary_cross_entropy_with_logits(logits, targets.to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(tokens)
        scores = probabilities(net, Xv, lv, device)
        current = metrics(yv, scores, .5)["f1"]
        history.append(dict(epoch=epoch, loss=total_loss / len(train), validation_f1=current))
        print(f"{name} {epoch:2d}  loss={total_loss / len(train):.4f}  val_F1={current:.4f}", flush=True)
        if current > best:
            best_epoch, best = epoch, current
            torch.save(dict(weights=net.state_dict(), vocab=vocab, width=width, kernels=kernels,
                            channels=channels), path)
        if epoch - best_epoch >= 4:
            break
    best_net, pack = load_cnn(path, device)
    val_scores = probabilities(best_net, Xv, lv, device)
    threshold = threshold_on_validation(yv, val_scores)
    pack.update(threshold=threshold)
    torch.save(pack, path)
    return dict(threshold=threshold, best_epoch=best_epoch, history=history,
                parameters=sum(p.numel() for p in net.parameters())), val_scores


def run(data, output, epochs, device):
    output.mkdir(parents=True, exist_ok=True)
    raw_train, train_file = load_file(data / "mudou_spam.train")
    train, val, cleaning = split_training(raw_train)
    train_texts = [r.text for r in train]
    val_texts = [r.text for r in val]
    yv = np.array([r.label for r in val])
    counts = Counter("".join(train_texts))
    vocab = {char: i + 2 for i, char in enumerate(sorted(c for c in counts if counts[c] >= 2))}
    p95 = float(np.percentile([len(t) for t in train_texts], 95))
    width = max(8, min(256, int(np.ceil(p95))))
    results = {}
    val_predictions = {}
    # 基线直接调用 scikit-learn 1.6.1 的 TF-IDF 和逻辑回归，字符 n-gram 范围和正则参数由本实验设置。
    # https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/feature_extraction/text.py
    # https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/linear_model/_logistic.py
    baseline = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2,
                                             sublinear_tf=True, lowercase=False),
                             LogisticRegression(C=4, max_iter=500, solver="liblinear", random_state=SEED))
    baseline.fit(train_texts, [r.label for r in train])
    val_predictions["tfidf"] = baseline.predict_proba(val_texts)[:, 1]
    threshold = threshold_on_validation(yv, val_predictions["tfidf"])
    joblib.dump(dict(model=baseline, threshold=threshold), output / "tfidf.joblib", compress=3)
    results["tfidf"] = dict(threshold=threshold, features=len(baseline[0].vocabulary_))
    for name, kernels, channels in [("multi", [2, 3, 5], 64), ("single", [3], 192)]:
        results[name], val_predictions[name] = train_cnn(
            name, kernels, channels, train, val, vocab, width, epochs, device, output)

    for name, scores in val_predictions.items():
        results[name]["val_default"] = metrics(yv, scores, .5)
        results[name]["val"] = metrics(yv, scores, results[name]["threshold"])
    selected = max(results, key=lambda n: (results[n]["val"]["f1"], -results[n]["val"]["fp"]))
    print("Validation selection:", selected, flush=True)

    test, test_file = load_file(data / "mudou_spam.test")
    known = {r.group for r in train + val}
    novel_mask = np.array([r.group not in known for r in test])
    test_texts = [r.text for r in test]
    yt = np.array([r.label for r in test])
    comparisons = {"tfidf": baseline.predict_proba(test_texts)[:, 1]}
    xt, lt = encode(test_texts, vocab, width)
    for name in ("multi", "single"):
        net, _ = load_cnn(output / (name + ".pt"), device)
        comparisons[name] = probabilities(net, xt, lt, device)
    for name, scores in comparisons.items():
        threshold = results[name]["threshold"]
        results[name]["test_default"] = metrics(yt, scores, .5)
        results[name]["test"] = metrics(yt, scores, threshold)
        results[name]["novel"] = metrics(yt[novel_mask], scores[novel_mask], threshold) if novel_mask.any() else None
    with (output / "test_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_line", "label", "novel_template", *comparisons])
        for i, row in enumerate(test):
            writer.writerow([row.line, row.label, int(novel_mask[i]), *(float(s[i]) for s in comparisons.values())])
    with (output / "training_split.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_line", "partition"])
        for split, rows in (("train", train), ("validation", val)):
            writer.writerows((r.line, split) for r in rows)
    info = dict(revision=REV, seed=SEED, training_file=train_file, testing_file=test_file,
                train_raw=describe(raw_train), cleaning=cleaning, train=describe(train), val=describe(val),
                test=describe(test), novel=describe([r for r in test if r.group not in known]),
                width=width, p95=p95, vocab=len(vocab), selected=selected, models=results,
                epoch_limit=epochs, software=dict(python=platform.python_version(), torch=str(torch.__version__),
                sklearn=sklearn.__version__, numpy=np.__version__, os=platform.platform(), cpu=cpu_model(),
                device=torch.cuda.get_device_name() if device == "cuda" else "CPU",
                cuda=torch.version.cuda if device == "cuda" else None))
    (output / "results.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({n: m["test"] for n, m in results.items()}, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--output", type=Path, default=ART)
    cli.add_argument("--epochs", type=int, default=24)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    if args.epochs < 1:
        cli.error("--epochs must be positive")
    run(args.data, args.output, args.epochs, args.device)

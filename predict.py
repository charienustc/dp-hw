"""Run one SMS through a trained local classifier."""
import argparse
import json
from pathlib import Path

import joblib

from promotion import promotion_body
from sms_text import ART, normalize


def load_predictor(name, directory, device="cpu", block_promotions=False):
    if name == "auto":
        choices = ("adaptation/selection.json", "optimization/selection.json", "results.json")
        path = next((directory / p for p in choices if (directory / p).is_file()), None)
        if path is None:
            raise ValueError("缺少模型选择记录，请先训练模型")
        name = json.loads(path.read_text(encoding="utf-8"))["selected"]
    mixed = name.startswith("mixed_")
    folder = directory / ("adaptation" if mixed else "optimization")
    path = folder / "selection.json"
    lock = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if name in ("macbert", "blend", "mixed_macbert", "mixed_blend"):
        if lock is None:
            raise ValueError("请先运行相应实验的 select 步骤，生成验证集阈值")
        from transfer import load_scorer
        pack = lock["models"][name]
        contextual = load_scorer(folder / "macbert", device)
        if name in ("blend", "mixed_blend"):
            # joblib 恢复训练好的 scikit-learn 管线；此处用验证集选出的权重融合其预测和 MacBERT 分数。
            # https://github.com/joblib/joblib/blob/1.5.3/joblib/numpy_pickle.py
            baseline = joblib.load(folder / "tfidf.joblib") if mixed else joblib.load(directory / "tfidf.joblib")["model"]
            weight = pack["macbert_weight"]
            def score_text(value):
                return weight * float(contextual([value])[0]) + (1-weight) * baseline.predict_proba([value])[0, 1]
        else:
            def score_text(value):
                return float(contextual([value])[0])
    elif name in ("tfidf", "mixed_lr"):
        if mixed and lock is None:
            raise ValueError("请先运行 adapt.py select")
        pack = {"model": joblib.load(folder / "tfidf.joblib")} if mixed else joblib.load(directory / "tfidf.joblib")
        def score_text(value):
            return pack["model"].predict_proba([value])[0, 1]
    elif name in ("single", "multi"):
        from model import encode, load_cnn, probabilities
        net, pack = load_cnn(directory / (name + ".pt"), device)
        def score_text(value):
            tokens, lengths = encode([value], pack["vocab"], pack["width"])
            return float(probabilities(net, tokens, lengths, device)[0])
    else:
        raise ValueError(f"未知模型 {name}")
    threshold = (lock["models"][name] if lock else pack)["threshold"]
    def predict(text):
        value = normalize(text)
        if not value:
            raise ValueError("请输入至少一个非空白字符")
        score = float(score_text(value))
        detail = {}
        if block_promotions:
            body = promotion_body(value)
            if body is not None:
                content_score = float(score_text(body))
                detail = dict(原文分数=round(score, 6), 去退订提示分数=round(content_score, 6))
                score = max(score, content_score)
        return dict(模型=name, 判断="垃圾短信" if score >= threshold else "正常短信",
                    垃圾类分数=round(score, 6), 判定阈值=threshold, **detail)
    return predict


def classify(text, name, directory, device="cpu", block_promotions=False):
    if not normalize(text):
        raise ValueError("请输入至少一个非空白字符")
    return load_predictor(name, directory, device, block_promotions)(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--model", choices=["auto", "multi", "single", "tfidf", "macbert", "blend",
                                           "mixed_lr", "mixed_macbert", "mixed_blend"], default="auto")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--artifacts", type=Path, default=ART)
    parser.add_argument("--block-promotions", action="store_true", help="对带退订提示的明确营销短信另评正文")
    args = parser.parse_args()
    try:
        device = args.device
        if device is None:
            device = "cpu"
            if args.model not in ("tfidf", "mixed_lr"):
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
        print(json.dumps(classify(args.text, args.model, args.artifacts, device, args.block_promotions),
                         ensure_ascii=False, indent=2))
    except ValueError as error:
        parser.error(str(error))

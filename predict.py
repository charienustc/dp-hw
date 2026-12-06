"""Run one SMS through a trained local classifier."""
import argparse
import json
from pathlib import Path

import joblib

from model import ART, encode, load_cnn, normalize, probabilities


def classify(text, name, directory):
    value = normalize(text)
    if not value:
        raise ValueError("请输入至少一个非空白字符")
    if name == "auto":
        info = json.loads((directory / "results.json").read_text(encoding="utf-8"))
        name = info["selected"]
    if name == "tfidf":
        pack = joblib.load(directory / "tfidf.joblib")
        score = float(pack["model"].predict_proba([value])[0, 1])
    else:
        net, pack = load_cnn(directory / (name + ".pt"))
        tokens, lengths = encode([value], pack["vocab"], pack["width"])
        score = float(probabilities(net, tokens, lengths, "cpu")[0])
    threshold = pack["threshold"]
    return dict(模型=name, 判断="垃圾短信" if score >= threshold else "正常短信",
                垃圾类分数=round(score, 6), 判定阈值=threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--model", choices=["auto", "multi", "single", "tfidf"], default="auto")
    parser.add_argument("--artifacts", type=Path, default=ART)
    args = parser.parse_args()
    try:
        print(json.dumps(classify(args.text, args.model, args.artifacts), ensure_ascii=False, indent=2))
    except ValueError as error:
        parser.error(str(error))

"""Build a standalone, editable Chinese LaTeX report from a completed SMS experiment."""
import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from corpus import load_file
from download import EXPECTED_SHA256
from model import ART, DATA, ROOT

NAMES = {"tfidf": "TF-IDF + LR", "multi": "多尺度 TextCNN", "single": "单尺度 TextCNN"}


def latex(value):
    escapes = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
               "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(escapes.get(c, c) for c in str(value))


def row(values):
    return " & ".join(map(str, values)) + r"\\"


def pct(value):
    return f"{100 * value:.2f}"


def coordinates(history, key):
    scale = 100 if key == "validation_f1" else 1
    return " ".join(f"({h['epoch']},{scale*h[key]:.6f})" for h in history)


def prediction_details(artifacts, data, info):
    records, source = load_file(data / "mudou_spam.test")
    if source["sha256"] != info["testing_file"]["sha256"]:
        raise ValueError("Test corpus hash differs from the experiment")
    with (artifacts / "test_predictions.csv").open(encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    if len(predictions) != len(records):
        raise ValueError("The number of predictions differs from the number of test messages")
    models = info["models"]
    comparisons = Counter()
    examples = {}
    # The descriptions below are paraphrases of two manually reviewed source lines.
    reviewed = {96: "一条带业务人员署名的周末问候被误拦。短信措辞适合群发，人工标签为正常",
                211: "一条乘车信息被漏过。开头提醒乘客等候司机，后半段才出现优惠券与免单推广"}
    for pred, record in zip(predictions, records):
        if int(pred["source_line"]) != record.line or int(pred["label"]) != record.label:
            raise ValueError("Test rows and predictions do not align")
        multi = float(pred["multi"]) >= models["multi"]["threshold"]
        base = float(pred["tfidf"]) >= models["tfidf"]["threshold"]
        comparisons[multi == record.label, base == record.label] += 1
        if multi != record.label:
            if source["sha256"] == EXPECTED_SHA256["mudou_spam.test"] and record.line in reviewed:
                examples[record.label] = f"{reviewed[record.line]}（第 {record.line} 行，垃圾类分数 {float(pred['multi']):.3f}）。"
            elif record.label not in examples:
                kind = "垃圾短信被放行" if record.label else "正常短信被误拦"
                examples[record.label] = f"测试文件第 {record.line} 行的{kind}，模型分数为 {float(pred['multi']):.3f}。"
    return comparisons, "".join(examples[k] for k in sorted(examples)) or "本次测试没有判错的样本。"


def report_values(args, info):
    models = info["models"]
    multi, single, base = (models[n] for n in ("multi", "single", "tfidf"))
    t, novel, default = multi["test"], multi["novel"], multi["test_default"]
    software = info["software"]
    paired, errors = prediction_details(args.artifacts, args.data, info)
    i = multi["best_epoch"] - 1
    hm = multi["history"]
    hardware = software.get("cpu", "CPU") + "；" + software["device"]
    if software.get("cuda"):
        hardware += "；CUDA " + software["cuda"]
    identity = f"姓名：{latex(args.name or '（待填）')}\\qquad 学号：{latex(args.student or '（待填）')}"
    repo = "待填写本作业的 Git 仓库地址"
    if args.repo:
        url = urlsplit(args.repo)
        if url.scheme not in ("https", "http") or not url.netloc or re.search(r"[{}\s\\%#]", args.repo):
            raise ValueError("请输入标准 HTTP(S) 代码仓库地址")
        repo = r"\url{" + args.repo + "}"
    splits = []
    for key, title in (("train_raw", "原训练文件（有效行）"), ("train", "训练集"),
                       ("val", "验证集"), ("test", "完整测试集"), ("novel", "其中：未见模板")):
        splits.append(row([title] + [info[key][k] for k in ("n", "ham", "spam", "groups")]))
    scores = []
    for key in NAMES:
        m = models[key]
        scores.append(row([NAMES[key], f"{m['threshold']:.2f}", pct(m["val"]["f1"])]
                          + [pct(m["test"][k]) for k in ("accuracy", "precision", "recall", "f1")]
                          + [pct(m["novel"]["f1"]) if m["novel"] else "—"]))
    keys = ("tn", "fp", "fn", "tp")
    new_counts = {k: novel[k] if novel else 0 for k in keys}
    known = {k: t[k] - new_counts[k] for k in keys}
    breakdown = []
    for title, m in (("已见模板", known), ("未见模板", new_counts), ("合计", t)):
        ham = m["tn"] + m["fp"]
        spam = m["tp"] + m["fn"]
        breakdown.append(row([title] + [m[k] for k in keys]
                             + [pct(m["fp"]/ham) + r"\%" if ham else "—",
                                pct(m["fn"]/spam) + r"\%" if spam else "—"]))
    threshold_text = (
        f"将多尺度模型的阈值从 0.50 调至 {multi['threshold']:.2f} 时，验证 F1 从 "
        f"{pct(multi['val_default']['f1'])}\\% 变为 {pct(multi['val']['f1'])}\\%。"
        f"同样的调整在测试集上使误拦从 {default['fp']} 条变为 {t['fp']} 条，"
        f"漏检从 {default['fn']} 条变为 {t['fn']} 条，F1 从 {pct(default['f1'])}\\% 变为 {pct(t['f1'])}\\%。"
        "选阈值时使用的是验证集，因此即使默认阈值在测试集上的表现不同，表中的评估仍沿用验证集选定值。")
    values = dict(
        IDENTITY=identity, REPO=repo, DATE=date.today().isoformat(), NTEST=t["n"], NNOVEL=info["novel"]["n"],
        FULLF=pct(t["f1"]), NOVELF=pct(novel["f1"]) if novel else "—", BASEF=pct(base["test"]["f1"]),
        BASENEW=pct(base["novel"]["f1"]) if base["novel"] else "—", TRAINLINES=info["training_file"]["lines"],
        TRAINBAD=len(info["training_file"]["skipped_lines"]), TESTLINES=info["testing_file"]["lines"],
        TESTBAD=len(info["testing_file"]["skipped_lines"]), SPLITS="\n".join(splits),
        CONFLICTS=info["cleaning"]["conflict_groups"], CONFLICTROWS=info["cleaning"]["conflict_rows"],
        DUP=info["cleaning"]["duplicates"], NSEEN=t["n"] - info["novel"]["n"], FEATURES=base["features"],
        VOCAB=info["vocab"], WIDTH=info["width"], MPARAM=f"{multi['parameters']:,}",
        SPARAM=f"{single['parameters']:,}", HARDWARE=latex(hardware), PY=latex(software["python"]),
        TORCH=latex(software["torch"]), SK=latex(software["sklearn"]), EPOCHS=info["epoch_limit"],
        MEB=multi["best_epoch"], SEB=single["best_epoch"], BESTM=pct(hm[i]["validation_f1"]),
        LOSSBEST=f"{hm[i]['loss']:.3f}", LOSSEND=f"{hm[-1]['loss']:.3f}", FEND=pct(hm[-1]["validation_f1"]),
        SCORES="\n".join(scores), DELTAALL=f"{100*(t['f1']-single['test']['f1']):+.2f}",
        DELTANEW=f"{100*(novel['f1']-single['novel']['f1']):+.2f}" if novel else "—",
        SELECTED=NAMES[info["selected"]], BOTHWRONG=paired[False, False], ONLYMULTI=paired[True, False],
        ONLYBASE=paired[False, True], NEWSHARE=pct(info["novel"]["n"]/t["n"]), ERRTOTAL=t["fp"]+t["fn"],
        ERRNEW=new_counts["fp"]+new_counts["fn"], GROUPS="\n".join(breakdown),
        THRESHOLDTEXT=threshold_text, ERRORS=errors)
    for prefix, model in (("MULTI", multi), ("SINGLE", single)):
        history = model["history"]
        values[prefix + "LOSS"] = coordinates(history, "loss")
        values[prefix + "F"] = coordinates(history, "validation_f1")
        values[prefix + "BEST"] = coordinates([history[model["best_epoch"] - 1]], "validation_f1")
    return values


def build(args):
    info = json.loads((args.artifacts / "results.json").read_text(encoding="utf-8"))
    values = report_values(args, info)
    template_name = "report_template.tex"
    if (args.artifacts / "adaptation" / "selection.json").exists():
        from report_results import enhanced
        values.update(enhanced(args.artifacts, info))
        template_name = "report_enhanced.tex"
    template = (ROOT / template_name).read_text(encoding="utf-8")
    source = re.sub(r"@@([A-Z]+)@@", lambda m: str(values[m[1]]), template)
    if args.student and args.name and not re.search(r'[<>:"/\\|?*\x00-\x1f]', args.student + args.name):
        basename = f"{args.student}+{args.name}+垃圾短信识别"
    else:
        basename = "垃圾短信识别"
    target = args.output or ROOT / "report" / (basename + ".pdf")
    if target.suffix.lower() != ".pdf":
        raise ValueError("输出文件须使用 .pdf 扩展名")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        tex = folder / "report.tex"
        tex.write_text(source, encoding="utf-8")
        for _ in range(2):
            run = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
                                 cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if run.returncode:
                raise RuntimeError(run.stdout.decode("utf-8", errors="replace")[-3500:])
        shutil.copyfile(folder / "report.pdf", target)
        shutil.copyfile(tex, target.with_suffix(".tex"))
    print(target)
    print(target.with_suffix(".tex"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, default=ART)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--student", default="")
    p.add_argument("--name", default="")
    p.add_argument("--repo", default="")
    p.add_argument("--output", type=Path)
    build(p.parse_args())

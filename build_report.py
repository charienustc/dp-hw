"""Render a Chinese report from the actual experiment artifacts using XeLaTeX."""
import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from corpus import load_file
from download import EXPECTED_SHA256
from model import ART, DATA, ROOT

NAMES = {"tfidf": "TF-IDF + LR", "multi": "多尺度 TextCNN", "single": "单尺度 TextCNN"}


def latex(value):
    escapes = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
               "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(escapes.get(c, c) for c in str(value))


def pct(x):
    return f"{100*x:.2f}"


def row(values):
    return " & ".join(map(str, values)) + r"\\"


def draw_charts(models, folder):
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 2.45), layout="constrained")
    for name, color in (("multi", "#11736d"), ("single", "#a95c33")):
        data = models[name]["history"]
        for ax, key, title in zip(axes, ("loss", "validation_f1"), ("Training loss", "Validation spam F1")):
            xs, ys = [r["epoch"] for r in data], [r[key] for r in data]
            ax.plot(xs, ys, label=name, color=color, linewidth=1.6)
            idx = models[name]["best_epoch"] - 1
            ax.scatter(xs[idx], ys[idx], s=20, color=color, zorder=3)
            ax.set(xlabel="Epoch", ylabel=title)
            ax.grid(axis="y", alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_ylim(top=1.015)
    fig.savefig(folder / "curves.pdf")
    plt.close(fig)
    m = models["multi"]["test"]
    cells = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(3.9, 2.55), layout="constrained")
    ax.imshow(cells, cmap="GnBu", vmin=0, vmax=max(1, cells.max()))
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Spam"],
           yticklabels=["Normal", "Spam"], xlabel="Predicted", ylabel="Actual")
    for (i, j), n in np.ndenumerate(cells):
        ax.text(j, i, str(n), ha="center", va="center", fontsize=14,
                color="white" if n > .65 * cells.max() else "#193643")
    fig.savefig(folder / "confusion.pdf")
    plt.close(fig)


def error_examples(art, data, info):
    records, source = load_file(data / "mudou_spam.test")
    if source["sha256"] != info["testing_file"]["sha256"]:
        raise ValueError("Test file hash differs from the evaluated file")
    by_id = {r.line: r for r in records}
    threshold = info["models"]["multi"]["threshold"]
    with (art / "test_predictions.csv").open(encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    # Describe only the presence of fixed public categories, never print SMS bodies.
    keywords = ("优惠", "会员", "贷款", "办理", "发票", "免费", "活动", "回复", "领取", "银行",
                "通知", "验证码", "账户", "快递", "积分", "话费", "充值", "退订", "朋友", "您好")
    observations = []
    for label, term in ((0, "误拦"), (1, "漏检")):
        errors = [p for p in predictions if int(p["label"]) == label
                  and (float(p["multi"]) >= threshold) != bool(label)]
        if not errors:
            observations.append(f"本测试集没有出现{term}。")
            continue
        # Fixed rule: first source-order error in this class containing an interpretable term.
        case = next((p for p in errors if any(k in by_id[int(p["source_line"])].text for k in keywords)), errors[0])
        record = by_id[int(case["source_line"])]
        terms = [k for k in keywords if k in record.text][:3]
        detail = "，含有" + "、".join("“" + k + "”" for k in terms) if terms else ""
        observations.append(f"{term}例（测试文件第 {record.line} 行）共 {len(record.text)} 字符{detail}，"
                            f"垃圾类分数为 {float(case['multi']):.3f}，与阈值 {threshold:.2f} 比较后判错。")
        if source["sha256"] == EXPECTED_SHA256["mudou_spam.test"]:
            interpretation = {
                96: "原文是一则带业务人员署名的周末问候，标签为正常。群发式措辞也会出现在正常往来中。",
                211: "短信开头提示乘客等候司机，后半段才出现领券和免单推广。服务通知与营销内容可以出现在同一条短信中。",
            }.get(record.line)
            if interpretation:
                observations.append(interpretation)
    return " ".join(observations)


def build(args):
    info = json.loads((args.artifacts / "results.json").read_text(encoding="utf-8"))
    ms = info["models"]
    a, b, c = ms["tfidf"], ms["multi"], ms["single"]
    t, base_t = b["test"], b["test_default"]
    new = b["novel"]
    hardware = info["software"]
    # The generating machine may differ from the machine that trained the weights.
    hw = hardware.get("cpu", "见运行记录") + "；" + hardware["device"]
    if hardware.get("cuda"):
        hw += "；CUDA " + hardware["cuda"]
    selected = NAMES[info["selected"]]
    splits = []
    for partition, title in [("train_raw","原训练文件（有效行）"),("train","训练"),("val","验证"),
                             ("test","原测试集（有效行）"),("novel","测试集中的未见模板")]:
        part = info[partition]
        splits.append(row([title]+[part[k] for k in ("n","ham","spam","groups")]))
    scores = []
    for k, m in ms.items():
        scores.append(row([NAMES[k], f"{m['threshold']:.2f}", pct(m["val"]["f1"])]
                          + [pct(m["test"][j]) for j in ("accuracy","precision","recall","f1")]
                          + [pct(m["novel"]["f1"]) if m["novel"] else "—"]))
    threshold_rows = []
    for title, thresh, val, test in [("默认", .5, b["val_default"], base_t),
                                     ("验证集选择", b["threshold"], b["val"], t)]:
        threshold_rows.append(row([title, f"{thresh:.2f}", pct(val["f1"]), test["fp"], test["fn"], pct(test["f1"])]))
    difference = lambda left, right: f"{100*(left-right):+.2f}"
    comparison = (f"在完整测试集上，多尺度相对传统基线的垃圾类 F1 差为 {difference(t['f1'],a['test']['f1'])} 个百分点，"
                  f"相对单尺度的差为 {difference(t['f1'],c['test']['f1'])} 个百分点。")
    if new:
        comparison += (f"在未见模板子集上，多尺度与传统基线的差为 "
                       f"{difference(new['f1'],a['novel']['f1'])} 个百分点。"
                       f"多尺度在完整测试集上的 {t['fp']+t['fn']} 次错误中，有 {new['fp']+new['fn']} 次出现在未见模板子集。")
    if args.repo:
        url = urlsplit(args.repo)
        if url.scheme not in ("https", "http") or not url.netloc or re.search(r"[{}\s\\%#]", args.repo):
            raise ValueError("请输入标准 HTTP(S) 代码仓库地址")
        repo = r"\url{" + args.repo + "}"
    else:
        repo = "待填写本作业的 Git 仓库地址"
    ident = "学号 " + (latex(args.student) if args.student else "（待填）") + r"\quad 姓名 " + (latex(args.name) if args.name else "（待填）")
    values = dict(
        IDENTITY=ident, REPO=repo, DATE=date.today().strftime("%Y-%m-%d"),
        HEADLINE=f"多尺度模型在 {t['n']} 条测试短信上的垃圾类 F1 为 {pct(t['f1'])}％，误拦 {t['fp']} 条，漏检 {t['fn']} 条。",
        LABELS="两份文件使用标签 1 表示垃圾短信、0 表示正常短信。",
        TRAINLINES=info["training_file"]["lines"], TRAINBAD=len(info["training_file"]["skipped_lines"]),
        TESTLINES=info["testing_file"]["lines"], TESTBAD=len(info["testing_file"]["skipped_lines"]),
        SPLITS="\n".join(splits), CONFLICTGROUPS=info["cleaning"]["conflict_groups"],
        CONFLICTROWS=info["cleaning"]["conflict_rows"], DUP=info["cleaning"]["duplicates"],
        SEEN=t["n"]-info["novel"]["n"], NOVEL=info["novel"]["n"], FEATURES=a["features"], VOCAB=info["vocab"],
        WIDTH=info["width"], MPARAM=f"{b['parameters']:,}", SPARAM=f"{c['parameters']:,}",
        HARDWARE=latex(hw), PY=latex(hardware["python"]), TORCH=latex(hardware["torch"]), SK=latex(hardware["sklearn"]),
        EPOCHS=info["epoch_limit"], MEB=b["best_epoch"], SEB=c["best_epoch"], SCORES="\n".join(scores),
        COMPARE=comparison, THRESHOLDS="\n".join(threshold_rows),
        TRADEOFF=(f"调整阈值后，本次测试的误拦数变化为 {t['fp']-base_t['fp']:+d} 条，漏检数变化为 "
                  f"{t['fn']-base_t['fn']:+d} 条。使用验证阈值时，每 1000 条正常短信误拦 {1000*t['fpr']:.1f} 条，"
                  f"每 100 条垃圾短信漏检 {100*(1-t['recall']):.1f} 条。"),
        ERRORS=error_examples(args.artifacts,args.data,info), SELECTED=selected)
    template = (ROOT / "report_template.tex").read_text(encoding="utf-8")
    source = re.sub(r"@@([A-Z]+)@@",lambda m:str(values[m[1]]),template)
    if args.student and args.name and not re.search(r'[<>:"/\\|?*\x00-\x1f]', args.student + args.name):
        default_name = args.student + "+" + args.name + "+垃圾短信识别.pdf"
    else:
        default_name = "垃圾短信识别.pdf"
    target = args.output or ROOT / "report" / default_name
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        draw_charts(ms, folder)
        (folder / "report.tex").write_text(source, encoding="utf-8")
        for _ in range(2):
            run = subprocess.run(["xelatex","-interaction=nonstopmode","-halt-on-error","report.tex"], cwd=folder,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if run.returncode:
                raise RuntimeError(run.stdout.decode("utf-8", errors="replace")[-3000:])
        shutil.copyfile(folder / "report.pdf", target)
    print(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, default=ART)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--student", default="")
    p.add_argument("--name", default="")
    p.add_argument("--repo", default="")
    p.add_argument("--output", type=Path)
    build(p.parse_args())

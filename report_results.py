"""Render measured quantities and verify the score tables used in the final LaTeX report."""
import csv
import json
import re
from statistics import mean, stdev

import numpy as np

from experiment import metrics

NAMES = {"tfidf": "字符逻辑回归", "single": "单尺度卷积", "multi": "多尺度卷积", "macbert": "MacBERT",
         "blend": "融合模型", "mixed_lr": "逻辑回归", "mixed_macbert": "MacBERT", "mixed_blend": "融合模型"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x):
    return f"{100*x:.2f}"


def rows_to_tex(rows):
    return "\n".join(" & ".join(map(str, r)) + r"\\" for r in rows)


def verify(path, models, subsets):
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len({r["source_line"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate source row in {path}")
    y = np.array([int(r["label"]) for r in rows])
    novel = np.array([r["novel_template"] == "1" for r in rows])
    for name, m in models.items():
        s = np.array([float(r[name]) for r in rows])
        for split in subsets:
            mask = novel if split == "novel" else ~novel if split == "seen" else np.ones(len(y), dtype=bool)
            actual = metrics(y[mask], s[mask], m["threshold"])
            if actual != m[split]:
                raise ValueError(f"{path}: {name}/{split} metrics differ")
    return rows


def interval(values):
    return f"[{100*values[0]:+.2f}, {100*values[1]:+.2f}]"


def device_section(final, models):
    from build_report import latex
    from model import ROOT
    from resources import digest

    path = final / "device_cost.json"
    if not path.exists():
        return ""
    cost = read(path)
    if cost["selection_sha256"] != digest(final / "selection.json"):
        raise ValueError("CPU benchmark belongs to a different model selection")
    linear, blend = (cost["models"][key] for key in ("mixed_lr", "mixed_blend"))
    rows = []
    for name, model in (("逻辑回归", linear), ("融合模型", blend)):
        for count in ("1", "4"):
            budget = model["budgets"][count]
            rows.append([name, count, f"{budget['p50_ms']:.2f}", f"{budget['p95_ms']:.2f}",
                         f"{budget['rss_bytes']/2**20:.1f}", f"{budget['peak_bytes']/2**20:.1f}"])
    a, b = (models[key]["fresh"] for key in ("mixed_lr", "mixed_blend"))
    values = dict(DEVICECPU=latex(cost["cpu"]), DEVICEROWS=rows_to_tex(rows), DEVICEROUNDS=cost["rounds"],
                  DEVICEWARM=cost["warmup"], DEVICEN=cost["samples"], DEVICEDELTA=pct(b["f1"]-a["f1"]),
                  LRFP=a["fp"], LRFN=a["fn"], BLENDFP=b["fp"], BLENDFN=b["fn"])
    for prefix, model in (("LR", linear), ("BLEND", blend)):
        values[prefix + "DISK"] = f"{model['bytes']/2**20:.2f}"
        values[prefix + "RSS"] = f"{model['budgets']['1']['rss_bytes']/2**20:.1f}"
        values[prefix + "START"] = f"{model['budgets']['1']['first_ms']/1000:.2f}"
    section = (ROOT / "report_device.tex").read_text(encoding="utf-8")
    return re.sub(r"@@([A-Z]+)@@", lambda m: str(values[m[1]]), section)


def enhanced(artifacts, info):
    first = artifacts / "optimization"
    final = artifacts / "adaptation"
    old = read(first / "benchmark.json")
    new = read(final / "results.json")
    previous, chosen = old["selected"], new["selected"]
    om, nm = old["models"], new["models"]
    verify(first / "validation.csv", om, ["val"])
    predictions = verify(first / "test.csv", om, ["test", "novel", "seen"])
    verify(first / "external.csv", om, ["external"])
    verify(final / "source_validation.csv", nm, ["source_val"])
    verify(final / "extra_validation.csv", nm, ["extra_val"])
    verify(final / "test.csv", nm, ["test", "novel", "seen"])
    fresh_rows = verify(final / "fresh.csv", nm, ["fresh"])
    control = read(final / "threshold_control.json")["choice"]
    for name, subsets in (("test", ["test", "novel"]), ("fresh", ["fresh"]),
                          ("source_validation", ["source_val"]), ("extra_validation", ["extra_val"])):
        verify(final / (name + ".csv"), {previous: control}, subsets)
    a, b = om[previous], nm[chosen]
    before, after = nm[previous]["fresh"], b["fresh"]
    latency = read(final / "latency.json")["timing"]
    policy = read(final / "promotion.json")
    probe = policy["paired_suffix_on_fresh_spam"]
    footer_counts = policy["footer_in_primary_training"]
    def per_seed(models, name, split):
        return [models.get(name if s == 42 else f"{name}_{s}", models[name])[split]["f1"] for s in old["seeds"]]
    def spread(values):
        return f"{pct(mean(values))} $\\pm$ {pct(stdev(values))}"
    seeds = [[NAMES[k], *(spread(per_seed(om, k, s)) for s in ("val", "test", "novel", "external"))]
             for k in ("single", "multi", "macbert", "blend")]
    scores = []
    for k in ("tfidf", "single", "multi", "macbert", "blend"):
        m = om[k]
        scores.append([NAMES[k], f"{m['threshold']:.2f}", pct(m["val"]["f1"]),
                       *(pct(m["test"][s]) for s in ("accuracy", "precision", "recall", "f1")),
                       pct(m["novel"]["f1"]), pct(m["external"]["f1"])])
    errors = []
    for k, title in (("seen","原测试·已见"), ("novel","原测试·未见"), ("external","首批跨库测试")):
        m = a[k]
        errors.append([title, *(m[s] for s in ("tn","fp","fn","tp")), pct(m["fpr"]) + r"\%",
                       pct(1-m["recall"]) + r"\%"])
    mixed = []
    for k in dict.fromkeys(("tfidf", previous, "mixed_lr", "mixed_macbert", "mixed_blend")):
        m = nm[k]
        name = ("混合 · " if k.startswith("mixed_") else "主语料 · ") + NAMES[k]
        mixed.append([name, *(pct(m[s]["f1"]) for s in ("source_val","extra_val","test","novel","fresh")),
                      m["fresh"]["fp"], m["fresh"]["fn"]])
    mixed.insert(2, ["主语料 · 仅调阈值", *(pct(control[s]["f1"]) for s in
                 ("source_val", "extra_val", "test", "novel", "fresh")), control["fresh"]["fp"], control["fresh"]["fn"]])
    # Paraphrases from a manual reading of these two pinned source rows.
    snippets = {221:"施工路段的安全提醒附有公司客服电话，被误判为垃圾",
                211:"乘车通知开头提醒等候司机，文末附带领券免单广告，被判为正常"}
    examples = []
    for r in predictions:
        number = int(r["source_line"])
        if number in snippets and (float(r[previous]) >= a["threshold"]) != bool(int(r["label"])):
            examples.append(f"{snippets[number]}（垃圾类分数 {float(r[previous]):.2f}）")
    example = "。".join(examples) + "。" if examples else "完整的带标签分数可由实验脚本重建。"
    descriptions = {14581:"一条只写楼盘名称和“一手楼”的广告被放行",
                    405822:"一条含联系方式的开锁服务介绍被拦下，原数据却标为正常"}
    final_cases = [descriptions[int(r["source_line"])] for r in fresh_rows if int(r["source_line"]) in descriptions
                   and (float(r[chosen]) >= b["threshold"]) != bool(int(r["label"]))]
    history = old["transfer"]["history"]
    stability = per_seed(nm, chosen, "fresh")
    ext_lr, other = om["tfidf"]["external"], a["external"]
    main = om["multi"]["novel"]
    final_lr = nm["mixed_lr"]["fresh"]["f1"]
    cost = (f"混合训练的逻辑回归在该留测集的 F1 为 {pct(final_lr)}\\%，可作为计算资源受限时的对照。")
    return dict(SELECTED=NAMES[previous], FINALNAME=NAMES[chosen], OLDCNN=pct(main["f1"]),
                FULL=pct(a["test"]["f1"]), NOVEL=pct(a["novel"]["f1"]), EXTFP=other["fp"], EXTFN=other["fn"],
                EXTTP=other["tp"], EXTLRFP=ext_lr["fp"], PERCLASS=other["tn"]+other["fp"],
                NTRAIN=info["train"]["n"], NVAL=info["val"]["n"], GRID="、".join(pct(g["val"]["f1"])+r"\%" for g in old["blend_grid"]),
                THRESH=f"{a['threshold']:.2f}", WEIGHT=f"{om['blend']['macbert_weight']:.2f}",
                SEEDROWS=rows_to_tex(seeds), SCORES=rows_to_tex(scores), ERRORROWS=rows_to_tex(errors),
                BERTF=" ".join(f"({h['epoch']},{100*h['validation_f1']:.6f})" for h in history),
                OLDFP=main["fp"], OLDFN=main["fn"], NEWFP=a["novel"]["fp"], NEWFN=a["novel"]["fn"],
                DELTA=pct(a["novel"]["f1"]-main["f1"]), INTERVAL=interval(old["paired"]["novel"]["interval"]),
                EXAMPLES=example, FINALTHRESH=f"{b['threshold']:.2f}", MIXROWS=rows_to_tex(mixed),
                FRESHOLDFP=before["fp"], FRESHOLDFN=before["fn"], FRESHFP=after["fp"], FRESHFN=after["fn"],
                FRESHP=pct(after["precision"]), FRESHR=pct(after["recall"]), FRESHF=pct(after["f1"]),
                FRESHDELTA=pct(after["f1"]-before["f1"]), FRESHCI=interval(new["paired"]["fresh"]["interval"]),
                WIDTHDIFF=pct(abs(mean(per_seed(om, "multi", "novel"))-mean(per_seed(om, "single", "novel")))),
                MIXNOVEL=pct(b["novel"]["f1"]), MIXFULL=pct(b["test"]["f1"]),
                MIXMEAN=pct(mean(stability)), MIXSD=pct(stdev(stability)),
                MIXSEEDS=r"\%、".join(pct(f) for f in stability),
                FINALCASES="。".join(final_cases) + "。" if final_cases else "",
                CONTROLF=pct(control["fresh"]["f1"]), CONTROLT=f"{control['threshold']:.2f}",
                FINALRULE=(f"（MacBERT 权重 {b['macbert_weight']:.2f}）" if "macbert_weight" in b else ""),
                CNNMS=f"{latency['multi']['median_ms']:.2f}",
                LRMS=f"{latency['mixed_lr']['median_ms']:.2f}", FINALMS=f"{latency[chosen]['median_ms']:.2f}",
                COSTNOTE=cost, DEVICESECTION=device_section(final, nm),
                FOOTHAM=footer_counts["0"], FOOTALL=sum(footer_counts.values()),
                PROBEN=probe["n"], PROBEORIG=probe["detected"]["original"],
                PROBEADD=probe["detected"]["with_footer"], PROBEFIX=probe["detected"]["optional"],
                NATURALTEST=policy["test"]["eligible"], NATURALFRESH=policy["fresh"]["eligible"])


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from model import ART
    cli = argparse.ArgumentParser(description="Export aggregate data without message text or source row identifiers")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    base = read(ART / "results.json")
    enhanced(ART, base)
    record = {"primary_revision": base["revision"], "primary_sha256": {
                  key: base[key]["sha256"] for key in ("training_file", "testing_file")},
              "hardware": base["software"], "train": base["train"], "val": base["val"],
              "test": base["test"], "novel": base["novel"],
              "single_source": read(ART / "optimization/benchmark.json"),
              "mixed_source": read(ART / "adaptation/results.json"),
              "threshold_control": read(ART / "adaptation/threshold_control.json"),
              "promotion_policy": read(ART / "adaptation/promotion.json"),
              "latency": read(ART / "adaptation/latency.json")}
    device_cost = ART / "adaptation/device_cost.json"
    if device_cost.exists():
        record["device_cost"] = read(device_cost)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

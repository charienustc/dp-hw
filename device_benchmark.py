"""Compare the deployed classifiers under constrained CPU affinity, one SMS at a time."""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import sysconfig
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import psutil

from sms_text import ART

SEED = 20261206
WARMUP, MEASURED, ROUNDS = 10, 80, 3
MODELS = ("mixed_lr", "mixed_blend")


def worker(name, threads):
    # psutil supplies process affinity and RSS. On Windows peak_wset is the working-set high water mark.
    # https://psutil.readthedocs.io/stable/#psutil.Process.memory_info
    proc = psutil.Process()
    logical = sorted(proc.cpu_affinity())[:threads]
    if len(logical) != threads:
        raise ValueError(f"This run needs {threads} available logical CPUs")
    proc.cpu_affinity(logical)
    messages = json.load(sys.stdin)
    start = perf_counter_ns()
    if name == "mixed_blend":
        import torch
        # CPU operator and inter-op pool controls follow the PyTorch API.
        # https://docs.pytorch.org/docs/stable/generated/torch.set_num_threads.html
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
    from predict import load_predictor
    predict = load_predictor(name, ART, device="cpu")
    predict(messages[0])
    first_ms = (perf_counter_ns() - start) / 1e6
    for text in messages[1:WARMUP]:
        predict(text)
    elapsed, decisions = [], []
    for text in messages[WARMUP:]:
        start = perf_counter_ns()
        result = predict(text)
        elapsed.append((perf_counter_ns() - start) / 1e6)
        decisions.append(result["判断"] == "垃圾短信")
    memory = proc.memory_info()
    if sys.platform == "win32":
        peak = memory.peak_wset
    else:  # Linux reports ru_maxrss in KiB.
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return dict(affinity=logical, first_ms=first_ms, rss_bytes=memory.rss, peak_bytes=peak,
                times=elapsed, decisions=decisions)


def run(output):
    import numpy as np
    from benchmark import read, save, source
    from corpus import split_training
    from experiment import cpu_model
    from resources import digest

    _, val, _ = split_training(source("train"))
    indices = np.random.default_rng(SEED).choice(len(val), WARMUP + MEASURED, replace=False)
    sample = [val[i] for i in indices]
    payload = json.dumps([r.text for r in sample], ensure_ascii=True)
    stage = ART / "adaptation"
    lock = read(stage / "selection.json")
    with (stage / "source_validation.csv").open(encoding="utf-8", newline="") as file:
        reference = {int(row["source_line"]): row for row in csv.DictReader(file)}
    budgets = (1, 4)
    arch = platform.machine() or os.environ.get("PROCESSOR_ARCHITECTURE") or sysconfig.get_platform()
    report = dict(cpu=cpu_model(), os=platform.platform(), arch=arch,
                  python=platform.python_version(), ram_bytes=psutil.virtual_memory().total,
                  warmup=WARMUP, samples=MEASURED, rounds=ROUNDS, batch=1, seed=SEED,
                  selection_sha256=digest(stage / "selection.json"),
                  sample_sha256=sha256(payload.encode("ascii")).hexdigest(), models={})
    for name in MODELS:
        files = [stage / "tfidf.joblib", stage / "selection.json"]
        if name == "mixed_blend":
            files += [stage / "macbert" / f for f in ("model.safetensors", "config.json", "vocab.txt",
                                                       "tokenizer.json", "special_tokens_map.json", "tokenizer_config.json")]
        sizes = {p.relative_to(ART).as_posix(): p.stat().st_size for p in files}
        for p in files:
            checkpoint = lock["checkpoints"].get(p.relative_to(ART).as_posix())
            if checkpoint and digest(p) != checkpoint:
                raise ValueError(f"Checkpoint changed: {p.name}")
        report["models"][name] = dict(files=sizes, bytes=sum(sizes.values()), budgets={})
    configs = [(name, count) for count in budgets for name in MODELS]
    samples = {c: [] for c in configs}
    for i in range(ROUNDS):
        for name, count in (configs if i % 2 == 0 else reversed(configs)):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false")
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                        "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[key] = str(count)
            cmd = [sys.executable, "-X", "utf8", __file__, "--worker", name, "--threads", str(count)]
            response = subprocess.run(cmd, env=env, input=payload, encoding="utf-8",
                                      stdout=subprocess.PIPE, check=True)
            one = json.loads(response.stdout)
            expected = [float(reference[r.line][name]) >= lock["models"][name]["threshold"]
                        for r in sample[WARMUP:]]
            if one.pop("decisions") != expected:
                raise ValueError(f"Decisions differ from the validation predictions for {name}")
            samples[name, count].append(one)
            print(f"Round {i+1}/{ROUNDS}, {name}, {count} CPU(s) completed.", flush=True)
    for (name, count), runs in samples.items():
        elapsed = [t for one in runs for t in one["times"]]
        info = dict(affinity=runs[0]["affinity"], p50_ms=median(elapsed),
                    p95_ms=float(np.percentile(elapsed, 95)),
                    first_ms=median(r["first_ms"] for r in runs),
                    rss_bytes=median(r["rss_bytes"] for r in runs),
                    peak_bytes=max(r["peak_bytes"] for r in runs))
        info["runs"] = [dict(p50_ms=median(r["times"]), p95_ms=float(np.percentile(r["times"], 95)),
                             first_ms=r["first_ms"], rss_bytes=r["rss_bytes"], peak_bytes=r["peak_bytes"])
                        for r in runs]
        report["models"][name]["budgets"][str(count)] = info
    output.parent.mkdir(exist_ok=True, parents=True)
    save(output, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ART / "adaptation" / "device_cost.json")
    cli.add_argument("--worker", choices=MODELS, help=argparse.SUPPRESS)
    cli.add_argument("--threads", type=int, choices=(1, 4), help=argparse.SUPPRESS)
    args = cli.parse_args()
    if sys.platform not in ("win32", "linux"):
        cli.error("CPU affinity and peak RSS collection currently support Windows and Linux")
    if args.worker:
        print(json.dumps(worker(args.worker, args.threads)))
    else:
        run(args.output)

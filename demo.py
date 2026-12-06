"""Serve the local SMS model comparison. Run with python demo.py."""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

import torch

from model import ART
from predict import load_predictor


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "demo_web"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/demo.css": ("demo.css", "text/css"),
    "/demo.js": ("demo.js", "text/javascript"),
}
MAX_CHARS = 2000


def report_rows():
    data = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    models = data["mixed_source"]["models"]
    choices = [
        ("单语料训练", models["blend"]),
        ("单语料训练，仅调阈值", data["threshold_control"]["choice"]),
        ("混合训练", models["mixed_blend"]),
    ]
    rows = []
    for name, choice in choices:
        metrics = choice["fresh"]
        rows.append({"name": name, "f1": metrics["f1"], "fp": metrics["fp"], "fn": metrics["fn"]})
    counts = choices[-1][1]["fresh"]
    report = {"normal": counts["tn"] + counts["fp"], "spam": counts["tp"] + counts["fn"], "rows": rows}
    if "device_cost" in data:
        costs = data["device_cost"]
        report["cpu"] = costs["cpu"]
        report["costs"] = []
        for key, label in (("mixed_lr", "逻辑回归"), ("mixed_blend", "融合模型")):
            model = costs["models"][key]
            one = model["budgets"]["1"]
            report["costs"].append(dict(name=label, f1=models[key]["fresh"]["f1"], size=model["bytes"]/2**20,
                                        p50=one["p50_ms"], p95=one["p95_ms"], rss=one["rss_bytes"]/2**20))
    return report


def make_handler(predictors, report):
    inference_lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_body(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            try:
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                # Editing the text cancels the previous browser request.
                self.close_connection = True

        def send_json(self, status, value):
            self.send_body(status, "application/json", json.dumps(value, ensure_ascii=False).encode("utf-8"))

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/report":
                self.send_json(200, report)
            elif path in ASSETS:
                file_name, content_type = ASSETS[path]
                self.send_body(200, content_type, (WEB / file_name).read_bytes())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/api/predict":
                self.send_error(404)
                return
            if self.headers.get_content_type() != "application/json":
                self.send_json(415, {"error": "请求须使用 JSON 格式。"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            # JSON may encode a Unicode character as a pair of six-byte escapes.
            if not 0 < length <= MAX_CHARS * 12 + 512:
                self.send_json(413 if length > 0 else 400, {"error": "请求长度无效。"})
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, RecursionError):
                self.send_json(400, {"error": "无法读取请求内容。"})
                return
            text = payload.get("text") if isinstance(payload, dict) else None
            if not isinstance(text, str) or not text.strip() or len(text) > MAX_CHARS:
                self.send_json(400, {"error": f"请输入 1 至 {MAX_CHARS} 个字符。"})
                return
            try:
                # Both phases reuse the project's predict.py, including the validation thresholds.
                # Model and tokenizer attributions are documented next to their calls in transfer.py.
                with inference_lock:
                    results = {name: predict(text) for name, predict in predictors.items()}
            except ValueError:
                self.send_json(400, {"error": "这条短信包含无法处理的字符或只有空白。"})
                return
            except Exception as exc:
                print(f"模型推理失败 ({type(exc).__name__})", file=sys.stderr, flush=True)
                self.send_json(500, {"error": "模型推理失败，请重新检测或查看服务终端。"})
                return
            self.send_json(200, results)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--artifacts", type=Path, default=ART)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(4)
    elif not torch.cuda.is_available():
        parser.exit(1, "CUDA 不可用，请使用 --device cpu。\n")
    try:
        predictors = {name: load_predictor(name, args.artifacts, args.device)
                      for name in ("blend", "mixed_blend")}
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"无法加载两阶段模型，请检查 --artifacts 或按 README 复现实验。\n{exc}\n")
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(predictors, report_rows())) as server:
        print(f"短信识别系统已启动：http://127.0.0.1:{server.server_port}  （按 Ctrl+C 停止）", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

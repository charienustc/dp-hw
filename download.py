"""Fetch only the two source data files from the cited Git revision."""
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

# 原始训练集和测试集来自 shaonianruntu/Spam-Message-Classification，fetch 负责本地下载和哈希校验。
# https://github.com/shaonianruntu/Spam-Message-Classification/tree/cf1352b79498505fcbe05384a208e34866d095c0
REVISION = "cf1352b79498505fcbe05384a208e34866d095c0"
BASE = "https://raw.githubusercontent.com/shaonianruntu/Spam-Message-Classification"
DATA = Path(__file__).resolve().parent / "data"
EXPECTED_SHA256 = {
    "mudou_spam.train": "ac2062da8f38cb3efb71c1073888e6a9dcfa0d50ec211c2f40d5b288792823a3",
    "mudou_spam.test": "c38ce77511f793426a25e2c2755582afb7754f5f384e22ed9b541ac6e1b3ff41",
}


def fetch(name):
    dest = DATA / name
    if dest.exists():
        content = dest.read_bytes()
    else:
        with urlopen(f"{BASE}/{REVISION}/{name}", timeout=90) as response:
            content = response.read()
    checksum = hashlib.sha256(content).hexdigest()
    if checksum != EXPECTED_SHA256[name]:
        raise ValueError(f"{name}: SHA-256 differs from the pinned revision")
    if not dest.exists():
        with tempfile.NamedTemporaryFile(dir=DATA, delete=False) as tmp:
            tmp.write(content)
        os.replace(tmp.name, dest)
    print(name, len(content), checksum)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for part in ("train", "test"):
        fetch("mudou_spam." + part)

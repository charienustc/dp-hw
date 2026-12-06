"""Download pinned upstream weights and the external evaluation corpus. Sources are in README."""
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from model import ART, DATA

# HFL 发布的预训练权重、模型配置和中文词表，对应下方 WEIGHTS 的三个文件。
# https://huggingface.co/hfl/chinese-macbert-base/tree/a986e004d2a7f2a1c2f5a3edef4e20604a974ed1
REVISION = "a986e004d2a7f2a1c2f5a3edef4e20604a974ed1"
# 第二份短信语料取自 hrwhisper/SpamMessage 的 data/带标签短信.txt。
# https://github.com/hrwhisper/SpamMessage/blob/754d3a74c626770a8812b62563ae457832242ea1/data/带标签短信.txt
EXTERNAL_REV = "754d3a74c626770a8812b62563ae457832242ea1"
EXTERNAL = DATA / "external" / "source.txt"
PRETRAINED = ART / "pretrained"
EXTERNAL_SHA = "e3c011b3a262e836a163651a6b134b8f2ed175043afaf4ec5edb0655a4d27b56"
WEIGHTS = {
    "config.json": "648c8a2b51c12551f94bae19a66c21a59c9bd8aa0ebb99f2a0af7236cdb99daa",
    "vocab.txt": "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c",
    "pytorch_model.bin": "db0506d985574b80c33eec1cf13bd4c130585568753175871095ca13dbad9e23",
}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            sha.update(block)
    return sha.hexdigest()


def fetch(url, path, expected):
    if path.is_file() and digest(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with urlopen(url, timeout=120) as source, pending.open("wb") as dest:
            shutil.copyfileobj(source, dest, 2**20)
        if digest(pending) != expected:
            raise ValueError(f"Upstream checksum mismatch: {path.name}")
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


if __name__ == "__main__":
    for filename, checksum in WEIGHTS.items():
        fetch(f"https://huggingface.co/hfl/chinese-macbert-base/resolve/{REVISION}/{filename}?download=true",
              PRETRAINED / filename, checksum)
    fetch(f"https://raw.githubusercontent.com/hrwhisper/SpamMessage/{EXTERNAL_REV}/data/"
          + quote("带标签短信.txt"), EXTERNAL, EXTERNAL_SHA)

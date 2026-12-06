"""Build a reproducible, balanced, template-disjoint evaluation sample from hrwhisper/SpamMessage."""
from collections import Counter
from hashlib import sha256

from corpus import Row
from model import normalize, template
from resources import EXTERNAL, EXTERNAL_SHA, digest

PER_CLASS = 1000
SALT = b"sms-external-v1:"


def sample_external(excluded):
    # 短信及标签来自 hrwhisper/SpamMessage；模板排重、冲突排除和按类哈希抽样由本项目实现。
    # https://github.com/hrwhisper/SpamMessage/blob/754d3a74c626770a8812b62563ae457832242ea1/data/带标签短信.txt
    if digest(EXTERNAL) != EXTERNAL_SHA:
        raise ValueError("External dataset checksum mismatch; run resources.py")
    chosen = {}
    conflicts = set()
    stats = Counter()
    with EXTERNAL.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            label, sep, body = line.rstrip("\r\n").partition("\t")
            text = normalize(body)
            if not sep or label not in ("0", "1") or not text:
                continue
            key = template(text)
            stats["valid_rows"] += 1
            if key in excluded:
                stats["overlap_rows"] += 1
                continue
            if key in chosen:
                if chosen[key].label != int(label):
                    conflicts.add(key)
            else:
                chosen[key] = Row(number, text, int(label), key)
    rows = []
    for label in (0, 1):
        pool = (r for key, r in chosen.items() if key not in conflicts and r.label == label)
        ranked = sorted(pool, key=lambda r: sha256(SALT + r.group.encode("utf-8")).digest())
        stats[f"eligible_{label}"] = len(ranked)
        if len(ranked) < PER_CLASS:
            raise ValueError(f"Insufficient eligible templates for label {label}")
        rows.extend(ranked[:PER_CLASS])
    stats["conflict_templates"] = len(conflicts)
    return sorted(rows, key=lambda r: r.line), dict(stats)

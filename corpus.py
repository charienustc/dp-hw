"""Dataset adapter. File layout and label encodings were checked against
https://github.com/shaonianruntu/Spam-Message-Classification/tree/cf1352b79498505fcbe05384a208e34866d095c0
in sklearn调包实现垃圾短信分类.py. This project's parser uses the raw SMS column.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from model import normalize, template

SEED = 42
REV = "cf1352b79498505fcbe05384a208e34866d095c0"


@dataclass(frozen=True)
class Row:
    line: int
    text: str
    label: int
    group: str


def load_file(path):
    # 字段与标签含义参考 shaonianruntu 的读取示例（固定版本）：
    # https://github.com/shaonianruntu/Spam-Message-Classification/blob/cf1352b79498505fcbe05384a208e34866d095c0/sklearn调包实现垃圾短信分类.py
    # 本项目从原始正文列构造 Row，自行处理无效记录、规范化和模板键。
    raw = path.read_bytes()
    rows = []
    skipped = []
    raw_labels = Counter()
    lines = raw.decode("utf-8-sig").splitlines()
    for number, line in enumerate(lines, 1):
        fields = line.split("\t")
        if len(fields) != 3 or fields[0] not in {"1", "0", "-1"} or not normalize(fields[1]):
            skipped.append(number)
            continue
        raw_labels[fields[0]] += 1
        text = normalize(fields[1])
        rows.append(Row(number, text, int(fields[0] == "1"), template(text)))
    if {r.label for r in rows} != {0, 1}:
        raise ValueError(f"{path}: expected Chinese SMS with both source labels; check input format")
    return rows, dict(lines=len(lines), skipped_lines=skipped, raw_labels=dict(raw_labels),
                      sha256=sha256(raw).hexdigest())


def split_training(rows):
    # Remove contradictory templates first; keep one copy per normalized message.
    label_sets = defaultdict(set)
    for row in rows:
        label_sets[row.group].add(row.label)
    conflicts = {key for key, labels in label_sets.items() if len(labels) > 1}
    seen = set()
    clean = []
    for row in rows:
        if row.group not in conflicts and row.text not in seen:
            clean.append(row)
            seen.add(row.text)
    labels = [r.label for r in clean]
    groups = [r.group for r in clean]
    # 分层分组算法调用 scikit-learn 1.6.1 的 StratifiedGroupKFold；分组键和验证折由本实验指定。
    # https://github.com/scikit-learn/scikit-learn/blob/1.6.1/sklearn/model_selection/_split.py
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(splitter.split(np.zeros(len(clean)), labels, groups))
    train, val = ([clean[i] for i in idx] for idx in (train_idx, val_idx))
    assert set(r.group for r in train).isdisjoint(r.group for r in val)
    if any(len({r.label for r in part}) < 2 for part in (train, val)):
        raise ValueError("Both labels are required in training and validation")
    conflict_rows = sum(r.group in conflicts for r in rows)
    return train, val, dict(conflict_groups=len(conflicts), conflict_rows=conflict_rows,
                            duplicates=len(rows) - conflict_rows - len(clean))


def describe(rows):
    return dict(n=len(rows), ham=sum(r.label == 0 for r in rows),
                spam=sum(r.label for r in rows), groups=len({r.group for r in rows}))

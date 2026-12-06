"""Fine-tune HFL's Chinese MacBERT with the Transformers API. See README for provenance."""
import argparse
import json
import math
import time

import numpy as np
import torch
from transformers import BertForSequenceClassification, BertTokenizerFast, get_linear_schedule_with_warmup

from corpus import SEED, load_file, split_training
from experiment import metrics, seed_run
from model import ART, DATA
from resources import PRETRAINED, REVISION, WEIGHTS, digest

MAX_TOKENS = 160
BATCH = 24
EPOCHS = 3
LR = 2e-5


def tokens_for(tokenizer, texts):
    return tokenizer(texts, truncation=True, max_length=MAX_TOKENS, return_token_type_ids=False)["input_ids"]


def batch_inputs(ids, indices, device):
    length = 8 * math.ceil(max(len(ids[i]) for i in indices) / 8)
    values = torch.zeros((len(indices), length), dtype=torch.long)
    for j, i in enumerate(indices):
        values[j, :len(ids[i])] = torch.as_tensor(ids[i])
    values = values.to(device)
    return dict(input_ids=values, attention_mask=values.ne(0))


@torch.inference_mode()
def scores_for(model, ids, device):
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    scores = np.empty(len(ids), dtype=np.float32)
    model.eval()
    for start in range(0, len(order), BATCH):
        idx = order[start:start + BATCH]
        logits = model(**batch_inputs(ids, idx, device)).logits
        scores[idx] = logits.float().softmax(dim=1)[:, 1].cpu().numpy()
    return scores


def load_scorer(directory, device):
    tokenizer = BertTokenizerFast.from_pretrained(directory, local_files_only=True)
    model = BertForSequenceClassification.from_pretrained(directory, local_files_only=True).to(device)
    def predict(texts):
        return scores_for(model, tokens_for(tokenizer, texts), device)
    return predict


def predict_texts(directory, texts, device):
    return load_scorer(directory, device)(texts)


def checkpoint_name(seed):
    return "macbert" if seed == SEED else f"macbert_{seed}"


def train(device, seed=SEED):
    # 首轮微调从 HFL 发布的 MacBERT-base 权重和词表开始；原方法见 Cui 等（2020）。
    # 权重：https://huggingface.co/hfl/chinese-macbert-base/tree/a986e004d2a7f2a1c2f5a3edef4e20604a974ed1
    # 论文：https://aclanthology.org/2020.findings-emnlp.58/
    for name, expected in WEIGHTS.items():
        if digest(PRETRAINED / name) != expected:
            raise ValueError(f"Verify {name} with resources.py")
    train_rows, val, _ = split_training(load_file(DATA / "mudou_spam.train")[0])
    fit(device, seed, PRETRAINED, ART / "optimization" / checkpoint_name(seed), train_rows, [val], LR, EPOCHS)


def fit(device, seed, initial, out, train_rows, validation_sets, lr, epochs):
    seed_run(seed)
    # 分词器、BERT 编码器和二分类头调用 Hugging Face Transformers 4.45.2。
    # https://github.com/huggingface/transformers/tree/v4.45.2/src/transformers/models/bert
    # 首次加载时分类头随机初始化；混合训练时从本项目上一阶段的检查点恢复。
    tokenizer = BertTokenizerFast(vocab_file=str(initial / "vocab.txt"), do_lower_case=True)
    model = BertForSequenceClassification.from_pretrained(initial, local_files_only=True).to(device)
    train_ids = tokens_for(tokenizer, [r.text for r in train_rows])
    validation = [(tokens_for(tokenizer, [r.text for r in rows]), np.array([r.label for r in rows]))
                  for rows in validation_sets]
    targets = torch.tensor([r.label for r in train_rows], dtype=torch.long, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    steps = math.ceil(len(train_rows) / BATCH) * epochs
    # 线性预热与衰减调用 Transformers 的调度器；长度分桶、训练循环和验证选轮由本项目实现。
    # https://github.com/huggingface/transformers/blob/v4.45.2/src/transformers/optimization.py
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(.1 * steps), steps)
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    history = []
    best = -1.
    best_epoch = 0
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = rng.permutation(len(train_ids))
        batches = []
        # Sort short random blocks by length to reduce padding, then shuffle the batches.
        for pos in range(0, len(shuffled), BATCH * 10):
            block = sorted(shuffled[pos:pos + BATCH * 10], key=lambda i: len(train_ids[i]))
            batches.extend(block[k:k + BATCH] for k in range(0, len(block), BATCH))
        rng.shuffle(batches)
        total = 0.
        for step, idx in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16):
                loss = model(**batch_inputs(train_ids, idx, device), labels=targets[idx]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)
            if step % 100 == 0:
                print(f"epoch {epoch} step {step}/{len(batches)} elapsed {time.monotonic()-start:.0f}s", flush=True)
        by_domain = [metrics(labels, scores_for(model, ids, device), .5)["f1"] for ids, labels in validation]
        current = min(by_domain)
        history.append(dict(epoch=epoch, loss=total / len(train_ids), validation_f1=current, by_domain=by_domain))
        print(history[-1], flush=True)
        if current > best:
            best, best_epoch = current, epoch
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
    record = dict(revision=REVISION, max_tokens=MAX_TOKENS, batch=BATCH, lr=lr, epochs=epochs,
                  seed=seed, bf16=bf16, best_epoch=best_epoch, history=history,
                  parameters=sum(p.numel() for p in model.parameters()), elapsed_seconds=time.monotonic()-start)
    (out / "training.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=[SEED])
    args = parser.parse_args()
    for seed in args.seeds:
        train(args.device, seed)

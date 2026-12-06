"""Character-level TextCNN and shared preprocessing for Chinese SMS.
Architecture reference: Yoon Kim, EMNLP 2014, https://aclanthology.org/D14-1181/
Implemented here with character embeddings and masked variable-length max pooling.
"""
import re
import unicodedata
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
DATA = ROOT / "data"
URL_PATTERN = re.compile(r"(?:https?://|www\.)[a-z0-9./?=&%_:+#~-]+", re.I)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def template(text):
    text = URL_PATTERN.sub("<url>", normalize(text))
    return re.sub(r"\d+", "<num>", re.sub(r"\s+", "", text))


def encode(texts, vocab, width):
    tokens = torch.zeros(len(texts), width, dtype=torch.long)
    lengths = []
    for i, text in enumerate(texts):
        ids = [vocab.get(c, 1) for c in text[:width]]
        lengths.append(len(ids))
        tokens[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return tokens, torch.tensor(lengths, dtype=torch.long)


# 模型结构参考 Kim（EMNLP 2014）的并行卷积与全局最大池化：https://aclanthology.org/D14-1181/
# 本项目用 PyTorch 的 Embedding、Conv1d 和 Linear 搭建字符级网络，在 forward 中屏蔽填充窗口。
# 卷积层实现：https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/modules/conv.py
class TextCNN(nn.Module):
    def __init__(self, vocab_size, kernels, channels):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(64, channels, k) for k in kernels)
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(channels * len(kernels), 1)

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens).transpose(1, 2)
        branches = []
        for conv in self.convs:
            activation = F.relu(conv(embedded))
            # Keep one zero-padded window for messages shorter than this kernel.
            valid = (lengths - conv.kernel_size[0] + 1).clamp_min(1)
            positions = torch.arange(activation.size(2), device=tokens.device)
            mask = positions[None, :] >= valid[:, None]
            branches.append(activation.masked_fill(mask[:, None, :], -1.0).amax(dim=2))
        return self.output(self.dropout(torch.cat(branches, dim=1))).squeeze(1)


def load_cnn(path, device="cpu"):
    pack = torch.load(path, map_location=device, weights_only=True)
    net = TextCNN(len(pack["vocab"]) + 2, pack["kernels"], pack["channels"]).to(device)
    net.load_state_dict(pack["weights"])
    return net.eval(), pack


@torch.inference_mode()
def probabilities(net, tokens, lengths, device):
    net.eval()
    parts = []
    for start in range(0, len(tokens), 256):
        sl = slice(start, start + 256)
        parts.append(torch.sigmoid(net(tokens[sl].to(device), lengths[sl].to(device))).cpu())
    return torch.cat(parts).numpy()

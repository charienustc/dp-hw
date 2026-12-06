# 中文垃圾短信识别

输入一条中文短信，Demo 会并排显示两种模型的判断和垃圾短信分数，方便比较加入第二份训练语料前后的变化。

## 运行 Demo

在仓库根目录使用 Python 3.9。首次克隆时，安装依赖后按下方步骤训练模型。已有模型可放入 `artifacts/`，或在启动时用 `--artifacts` 指定目录。

```bash
python -m pip install -r requirements.txt
python demo.py
```

在浏览器打开 `http://127.0.0.1:8765`，输入短信或点选样例即可检测。

<details>
<summary>首次克隆时训练模型</summary>

```bash
python download.py
python experiment.py
python resources.py
python transfer.py --seeds 42 73 101
python benchmark.py repeat
python benchmark.py select
python adapt.py prepare
python adapt.py train
python adapt.py select
```

</details>

## 实验结果

在第二份语料中按模板留出正常、垃圾短信各 1000 条。在这批短信上，MacBERT 与逻辑回归融合模型的垃圾类 F1 从单语料训练的 72.65% 提升到混合训练的 98.74%，误拦从 597 条降至 4 条，漏检从 89 条降至 21 条。[完整实验结果](results/summary.json)

## 数据与模型来源

- 主语料和字段说明来自 [shaonianruntu/Spam-Message-Classification](https://github.com/shaonianruntu/Spam-Message-Classification/tree/cf1352b79498505fcbe05384a208e34866d095c0)，第二份语料来自 [hrwhisper/SpamMessage](https://github.com/hrwhisper/SpamMessage/tree/754d3a74c626770a8812b62563ae457832242ea1)。
- 字符级 TextCNN 参考 [Kim（2014）](https://aclanthology.org/D14-1181/)。MacBERT 采用 [Cui 等（2020）](https://aclanthology.org/2020.findings-emnlp.58/) 的方法和 [HFL 的预训练权重与词表](https://huggingface.co/hfl/chinese-macbert-base/tree/a986e004d2a7f2a1c2f5a3edef4e20604a974ed1)。

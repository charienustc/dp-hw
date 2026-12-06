# 中文垃圾短信识别

《深度学习实践》基础题 2。输入一条中文短信，输出正常或垃圾、垃圾类分数和使用的阈值。三个比较对象分别是字符 TF-IDF 加逻辑回归、多尺度字符级 TextCNN 和单尺度 TextCNN。

## 复现实验

从本目录运行。训练环境为 Python 3.9、PyTorch 2.5.1、scikit-learn 1.6.1，其余版本见 `requirements.txt`。训练程序会自动使用可用的 CUDA，也支持 `--device cpu`。报告使用 XeLaTeX 和支持中文的 TeX Live。

```powershell
python -m pip install -r requirements.txt
python download.py
python experiment.py
python predict.py "今天下午三点在会议室集合。"
python predict.py "会员专享优惠券限时领取，回复退订。" --model multi
python build_report.py
```

如果本地已有课程用数据，将原始文件 `mudou_spam.train` 和 `mudou_spam.test` 放入 `data/`。下载程序会验证新下载或本地已有文件的 SHA-256 与固定 Git 提交一致。实验记录保存实际使用的两个文件的 SHA-256 及被跳过的行号。

`predict.py` 默认使用验证集 F1 最高的模型，相同时优先选误拦较少的模型。可显式指定 `--model multi`、`single` 或 `tfidf`。单条分数未经外部数据校准。已有训练结果时可直接推理。

## 实验方法

- `corpus.py` 从 UTF-8 制表符文件读取**原短信列**。标签 1 作为正类，-1 或 0 映射为负类。原文做 NFKC 规范化，去除冗余空白并统一大小写。样本标识保留原文件行号。
- 模板键对网址、数字串和空白做归一化。在原训练文件中排除同键异标签的组，再按规范化正文去重。按模板键做七折分层分组，取第一折验证。测试集保留源文件顺序，同时评估训练和验证中都未见过模板键的子集。
- `experiment.py` 仅用训练集拟合 TF-IDF、字符词表、输入长度。两种 CNN 在相同划分上训练；多尺度用 2、3、5 三种卷积核，各 64 通道，单尺度用宽度 3、192 通道，对齐池化输出宽度。阈值网格、早停规则、随机种子和优化器写在脚本中。
- 验证集锁定模型和阈值后读取测试集。按垃圾短信正类计算精确率、召回率与 F1，同时计算准确率、正常短信误拦率与混淆矩阵。
- `artifacts/results.json` 保存训练曲线、阈值、环境和结果。`training_split.csv` 保存划分行号，`test_predictions.csv` 保存源行号、真实标签、未见模板标志和三个分数，可独立复算。对应的 `.pt` 和 `.joblib` 是训练后的模型。

## 生成提交版报告

`build_report.py` 根据实际实验产物绘制训练曲线和混淆矩阵，并读取错例行号与词语生成脱敏分析。默认输出 `report/垃圾短信识别.pdf`。报告正文模板在 `report_template.tex`。填写自己的学号、姓名和本项目的代码仓库后，程序会按课程要求命名 PDF。命令中的三项均需替换为实际值。

```powershell
python build_report.py --student "学号" --name "姓名" --repo "https://github.com/你的账号/你的作业仓库"
```

## 外部来源和实现范围

| 来源 | 使用内容 | 本项目的实现 |
|---|---|---|
| [shaonianruntu/Spam-Message-Classification，固定版本](https://github.com/shaonianruntu/Spam-Message-Classification/tree/cf1352b79498505fcbe05384a208e34866d095c0) | 两个语料文件；该版本 `sklearn调包实现垃圾短信分类.py` 的读取说明用于核对字段布局和原始标签值 | 根据原始正文编写读取、冲突检查、模板分组、建模和评估；未复制或改写仓库的训练程序 |
| [Yoon Kim, Convolutional Neural Networks for Sentence Classification, EMNLP 2014](https://aclanthology.org/D14-1181/) | 多尺度卷积和全局最大池化的架构思路 | 用 PyTorch 编写字符级网络、屏蔽填充窗口、等宽消融、早停与阈值选择 |
| [scikit-learn](https://scikit-learn.org/stable/) 与 [PyTorch](https://pytorch.org/) | 分别调用 TF-IDF、逻辑回归、分组评估，以及张量、卷积与优化器 API | 本项目组织实验和推理流程，库的例程与 API 实现归各自作者 |
| [Matplotlib](https://matplotlib.org/) | 绘图 API | 根据实际训练记录和测试计数生成图表 |

复核数据和预测时，以本次运行的文件哈希、划分表和结果文件为准。语料原始文件不随项目代码分发。

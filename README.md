# 中文垃圾短信识别

输入中文短信，输出正常或垃圾、垃圾类分数和使用的阈值。实验比较字符 TF-IDF 加逻辑回归、单尺度和多尺度 TextCNN、MacBERT 微调，以及线性模型与 MacBERT 的加权融合。第二阶段检验引入另一份中文语料后，能否同时减少跨库误拦并保持原语料表现。

## 实测结果

两份验证集选出的默认模型是混合训练的 MacBERT 与逻辑回归融合，前者权重 0.75，分类阈值 0.64。下表使用相同的原测试集和第二份语料的新留测集，后者含 1000 条正常和 1000 条垃圾短信。F1 均以垃圾类为正类。

| 方案（种子 42） | 原测试 F1 | 原测试未见模板 F1 | 新留测 F1 | 新留测误拦 / 漏检 |
|---|---:|---:|---:|---:|
| 只用主语料训练的融合模型 | 98.59% | 96.56% | 72.65% | 597 / 89 |
| 保留其权重，用两份验证集重选阈值 | 98.00% | 95.14% | 76.74% | 134 / 294 |
| 两份语料训练的逻辑回归 | 96.99% | 93.31% | 97.79% | 17 / 27 |
| 两份语料训练的 MacBERT | 98.41% | 96.07% | 98.59% | 4 / 24 |
| 两份语料训练的融合模型 | 98.41% | 96.07% | 98.74% | 4 / 21 |

最终模型的三个种子在新留测集上的 F1 分别为 98.74%、98.54%、98.80%。这批短信与补充训练样本来自同一公开库，已按简化模板隔离。原测试数据在早期实验中已分析，表中的新留测结果用于检验优化效果。

## 本地交互演示

在实验环境中从本目录启动系统，然后用浏览器打开终端显示的本机地址（默认 `http://127.0.0.1:8765`）。

```powershell
python demo.py
```

输入中文短信后点击“检测短信”，或点击样例直接运行。页面并排显示单语料和混合训练两个融合模型的实际预测、垃圾类分数和各自的验证阈值。下方的测试集对照读取仓库中的实验汇总。短信在本机内存中处理。

演示复用本项目的 `predict.py`，默认使用 CPU，可用 `--device cuda` 或 `--port 8766` 更改运行方式。需要已有的 `artifacts` 训练产物，包括两阶段的选择记录、MacBERT 检查点及逻辑回归模型。从 Git 新克隆时，请先按下节完成相应训练与模型选择，或通过 `--artifacts 路径` 指向已有实验产物。网页和本地服务由本项目编写。

## 复现实验

从本目录运行。训练环境为 Python 3.9、PyTorch 2.5.1、scikit-learn 1.6.1，其余版本见 `requirements.txt`。训练程序会自动使用可用的 CUDA，也支持 `--device cpu`。报告使用 XeLaTeX 和支持中文的 TeX Live。

```powershell
python -m pip install -r requirements.txt
python download.py
python experiment.py
python resources.py
python transfer.py --seeds 42 73 101
python benchmark.py repeat
python benchmark.py select
python benchmark.py evaluate
python benchmark.py latency
python adapt.py prepare
python adapt.py train
python adapt.py select
python threshold_control.py select
python adapt.py evaluate
python threshold_control.py evaluate
python adapt.py latency
python device_benchmark.py
python promotion_audit.py
python report_results.py results/summary.json
python predict.py "今天下午三点在会议室集合。"
python predict.py "限时促销，立即领取专属优惠券，回复退订。" --block-promotions
```

如果本地已有课程用数据，将原始文件 `mudou_spam.train` 和 `mudou_spam.test` 放入 `data/`。下载程序会验证新下载或本地已有文件的 SHA-256 与固定 Git 提交一致。实验记录保存实际使用的两个文件的 SHA-256 及被跳过的行号。

`predict.py` 自动读取已完成阶段的验证选择记录。可用 `--model tfidf|single|multi|macbert|blend|mixed_lr|mixed_macbert|mixed_blend` 指定模型，`--device cpu` 可在 CPU 推理。应用中可调用 `predict.load_predictor` 保留模型后处理多条短信。分数是分类分数。

`--block-promotions` 可用于希望同时拦截明确促销广告的场景。对含促销措辞且末尾有常见退订提示的短信，模型同时给原文和删去提示的正文打分，取较高值；输出保留两个分数。主训练集含“退订”的 227 条中有 210 条标为正常。对新留测集中 114 条带促销措辞的垃圾短信做配对检查，原文拦下 113 条，追加“退订回T”后拦下 91 条，启用该设置后拦下 113 条。这项诊断使用人工追加的后缀，原测试和新留测中自然满足触发条件的分别只有 3 条和 0 条。

## 实验方法

- `corpus.py` 从 UTF-8 制表符文件读取**原短信列**。标签 1 作为正类，-1 或 0 映射为负类。原文做 NFKC 规范化，去除冗余空白并统一大小写。样本标识保留原文件行号。
- 模板键对网址、数字串和空白做归一化。在原训练文件中排除同键异标签的组，再按规范化正文去重。按模板键做七折分层分组，取第一折验证。测试集保留源文件顺序，同时评估训练和验证中都未见过模板键的子集。
- `experiment.py` 仅用训练集拟合 TF-IDF、字符词表、输入长度。两种 CNN 在相同划分上训练；多尺度用 2、3、5 三种卷积核，各 64 通道，单尺度用宽度 3、192 通道，对齐池化输出宽度。阈值网格、早停规则、随机种子和优化器写在脚本中。
- 验证集锁定模型和阈值后读取测试集。按垃圾短信正类计算精确率、召回率与 F1，同时计算准确率、正常短信误拦率与混淆矩阵。
- `artifacts/results.json` 保存训练曲线、阈值、环境和结果。`training_split.csv` 保存划分行号，`test_predictions.csv` 保存源行号、真实标签、未见模板标志和三个分数，可独立复算。对应的 `.pt` 和 `.joblib` 是训练后的模型。
- `transfer.py` 用固定版本中文 MacBERT 在主语料上训练。三个训练种子均为 42、73、101，划分保持固定。主方案使用预定的种子 42，其余种子测量稳定性。`benchmark.py select` 仅使用验证集，对融合的 MacBERT 权重比较 0.25、0.50、0.75，阈值在 0.05 至 0.95 搜索。
- `benchmark.py evaluate` 校验权重哈希，在原测试集、原测试集未见模板和首批跨库样本上评测。首批样本由 `external.py` 排除与整个主语料同键的短信，然后按模板哈希稳定排序，每类取 1000 条。
- `adapt.py prepare` 在排除全部主语料和首批跨库测试简化模板后，固定第二阶段的三个互斥分区。每类再取 3000 条训练、500 条验证、1000 条重新留测。简化模板统一数字、重复的 x 或星号并移除标点。逻辑回归重新拟合，MacBERT 从对应种子的原检查点继续混合训练两轮。模型和阈值优先最大化两份验证集 F1 的较低值，其次比较两值之和、误拦数。
- 两阶段各自保存验证锁定文件、逐条预测和汇总指标。配对区间按模板重采样 5000 次，平衡的跨库样本按类别分层。CPU 计时含文本编码和分类，模型常驻内存、批量 1、四线程，10 条预热后在共同的 80 条短信上记录中位数与 P95。原文和本地模型保存在 Git 忽略目录。

## 受限 CPU 性能测试

`device_benchmark.py` 在 Windows 或 Linux 上为每种配置串行启动 3 个独立进程。使用 CPU 亲和性将每个进程限制在 1 或 4 个逻辑 CPU，限制算子线程，逐条处理相同的 10 条预热短信和 80 条验证短信。计时包含规范化、编码和分类，并校验每条实测预测与保存的验证结果一致。首次响应从加载推理依赖开始计时，包含模型加载和第一条预测。操作系统可以复用磁盘缓存。

单条耗时汇总 3 轮的 240 次观测，常驻内存取各轮推理结束时的进程工作集中位数，峰值取各轮全生命周期最高值。内存包含 Python 和实际加载的依赖，模型文件大小包含阈值配置、权重与模型所需的词表。逻辑回归的单模型推理入口按需加载依赖，可直接用 `python predict.py "明天下午开会" --model mixed_lr --device cpu` 运行。

各轮耗时、峰值和机器信息保存在 `artifacts/adaptation/device_cost.json`，可用 `python report_results.py results/summary.json` 导出供演示使用。报告与网页标出了笔记本平台，手机端耗时和能耗需另做真机测试。

## 生成提交版报告

`build_report.py` 在完整实验结束后从逐条预测复算指标，再生成同名的 `.tex` 源稿和 `.pdf` 报告，默认放在 `report/`。完整版模板为 `report_enhanced.tex`；只有最初三组模型时仍支持原模板 `report_template.tex`。源稿内嵌结构图、曲线、表格和参考文献，可单独用 XeLaTeX 连续编译两次。

```powershell
python build_report.py --student "学号" --name "姓名" --repo "https://github.com/你的账号/你的作业仓库"
```

## 外部来源和实现范围

| 来源 | 使用内容 | 本项目的实现 |
|---|---|---|
| [shaonianruntu/Spam-Message-Classification，固定版本](https://github.com/shaonianruntu/Spam-Message-Classification/tree/cf1352b79498505fcbe05384a208e34866d095c0) | 两个语料文件；该版本 `sklearn调包实现垃圾短信分类.py` 的读取说明用于核对字段布局和原始标签值 | 根据原始正文编写读取、冲突检查、模板分组、建模和评估；未复制或改写仓库的训练程序 |
| [Yoon Kim, Convolutional Neural Networks for Sentence Classification, EMNLP 2014](https://aclanthology.org/D14-1181/) | 多尺度卷积和全局最大池化的架构思路 | 用 PyTorch 编写字符级网络、屏蔽填充窗口、等宽消融、早停与阈值选择 |
| [scikit-learn](https://scikit-learn.org/stable/) 与 [PyTorch](https://pytorch.org/) | 分别调用 TF-IDF、逻辑回归、分组评估，以及张量、卷积与优化器 API | 本项目组织实验和推理流程，库的例程与 API 实现归各自作者 |
| [Cui 等，Revisiting Pre-Trained Models for Chinese Natural Language Processing](https://aclanthology.org/2020.findings-emnlp.58/) 与 [HFL 权重及词表](https://huggingface.co/hfl/chinese-macbert-base/tree/a986e004d2a7f2a1c2f5a3edef4e20604a974ed1) | MacBERT 方法、公开中文预训练权重及词表，固定 revision `a986e00` | 新建二分类头，编写长度分桶、两阶段微调、选轮次和融合；权重校验值在 `resources.py` |
| [Hugging Face Transformers v4.45.2](https://github.com/huggingface/transformers/tree/v4.45.2) | 调用 BertTokenizerFast、BertForSequenceClassification 和学习率调度器 | 使用库提供的编码器、分词器及分类层实现，自行组织训练和推理 |
| [hrwhisper/SpamMessage](https://github.com/hrwhisper/SpamMessage/tree/754d3a74c626770a8812b62563ae457832242ea1) | 固定版本的带标签短信及标签约定 | 按模板抽样、去除跨库重合、保留新测试集；没有使用该仓库的分类器、分词程序或训练权重 |
| [PGFPlots](https://ctan.org/pkg/pgfplots) 与 [TikZ](https://ctan.org/pkg/pgf) | LaTeX 绘图包 | 用实测数据绘制曲线和表格，并绘制模型结构示意图 |

仓库内的 `results/summary.json` 提供本次两阶段的混淆矩阵、阈值、三个种子的指标、区间估计、模型修订号与运行环境；无需训练即可查阅。运行 `report_results.py` 会先从逐条预测复算，再导出当前实验汇总。原始短信、逐条预测和权重保存在本地。

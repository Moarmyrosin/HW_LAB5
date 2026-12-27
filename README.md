# 实验五 · 多模态情感分析

给定同一条社交媒体帖子的文字与图片，预测 `positive`、`neutral` 或 `negative`。实验固定 Twitter-RoBERTa 和 CLIP 两个编码器，用加权核岭回归比较单模态、早期融合、后期融合与图文交互。

最终配置由训练子集内部的四折交叉验证选出，在 800 条独立验证样本中答对 592 条，**准确率 74.00%，Macro-F1 64.98%**。测试集没有公开标签。[511 条测试预测](results/test_with_label.txt) 由全部 4,000 条有标签记录重训后生成。

## 环境与安装

实测环境为 Windows、Python 3.13.2、PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、Transformers 4.52.4、RTX 4060 Laptop GPU（8 GB）。依赖版本见 [requirements.txt](requirements.txt)。在 PowerShell 中执行以下命令。已经拿到源码时，从项目根目录的创建环境步骤开始。

```powershell
git clone https://github.com/Moarmyrosin/HW_LAB5.git
cd HW_LAB5
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

无 NVIDIA 显卡时，Windows 或 Linux 可将 PyTorch 安装源末尾的 `cu118` 改为 `cpu`。其他平台参见 [PyTorch 2.7.1 安装说明](https://pytorch.org/get-started/previous-versions/#v271)。Linux 下激活虚拟环境用 `source .venv/bin/activate`。测试包含合成数据和已发布结果校验，不下载模型，也不需要课程数据。

## 数据准备

从课程渠道取得 `project5.zip`。在仓库根目录解压后确认下列层级。原始数据、模型权重、缓存和署名报告均保留在本地。

```text
project5/project5/
├── data/
│   ├── <guid>.txt
│   └── <guid>.jpg
├── train.txt
└── test_without_label.txt
```

两份清单的表头均为 `guid,tag`。测试行标签应为 `null`。程序只使用清单列出的 GUID，每个 GUID 都应有一对同名文件。若只解压出一层目录，在下面三个数据命令中分别加上 `--data project5`。

## 复现实验

在项目根目录依次运行。完整运行会重新生成 `results/` 下的同名结果。想与仓库结果比较时，可在最后一条命令中加上 `--output work/recheck`。

```powershell
python -m lab5.data
python -m lab5.encode
python -m lab5.run
```

1. **检查数据。** 核对清单、编码、重复组和各类别数量。默认种子为 42。清洗后文本相同或图像字节相同的记录通过并查集归组。分层分组五折的第一折作为外层验证集，训练和验证分别有 3,200 和 800 条记录。
2. **提取特征。** 首次运行需要连接 Hugging Face，两个权重合计约 1.1 GB。程序下载到 `work/models/` 并检查 SHA-256。默认优先使用 CUDA，批大小为 32。显存不足可加 `--batch-size 8`，CPU 可加 `--device cpu`。特征缓存在 `work/features.npz`，同一批数据重跑训练可跳过此步骤。更改数据顺序、内容、模型或特征处理逻辑后应重新编码。
3. **调参和评测。** 在训练子集内部做四折交叉验证，按合并折外预测的 Macro-F1 选模，平分时比较准确率。外层评测包含相同超参数与各自调参两组对照。最后在全部标注记录上重训，按测试清单原顺序输出预测。

已备好特征时，`python -m lab5.run` 无需访问网络。自定义特征路径使用 `python -m lab5.encode --output work/custom.npz` 和 `python -m lab5.run --features work/custom.npz`。不同硬件、浮点库或批大小可能导致少量边界预测变化。

## 方法和对照

- 文本尝试 UTF-8 和 GB18030 两种解码，规范用户提及与网址，保留话题词。文本核由 Twitter-RoBERTa 倒数第二层的掩码均值、原分类头概率和词级 TF-IDF 构成。TF-IDF 词表、中心化均值与类别频数只用当前训练折计算。
- 图像使用 CLIP ViT-B/32 的中心裁剪和等比补边两种视图。分别归一化投影，再相加、中心化和归一化。消融时仅用文字核或图像核重新训练分类器。
- 以 `T`、`I` 表示两个模态的相似度矩阵，最终核为 `(1-rho) * (s*T + (1-s)*I) + rho * (T ⊙ I)`，其中 ⊙ 表示逐元素乘法。后期融合单独训练两个分类器，按相同比例加权预测分数。
- 第一轮在 7 个模型上比较正则化系数 `0.1 / 1 / 10` 和逆频率权重指数 `0 / 0.5 / 1`。第二轮固定初始交互模型选出的两个参数（均为 1），搜索 20 组 `s` 和 `rho`。最优组合为 `s=0.45`、`rho=0.50`，训练子集折外 Macro-F1 为 67.95%。

### 外层验证结果

下表固定正则化系数和权重指数为 1，所有方法使用相同的 800 条验证记录。各类别 F1 和混淆矩阵见 [metrics.json](results/metrics.json) 中的 `validation.matched`。

| 方法 | 准确率 | Macro-F1 | 中性 F1 |
| --- | ---: | ---: | ---: |
| 纯文本 | 65.25% | 56.83% | 33.16% |
| 纯图像 | 66.13% | 58.65% | 39.04% |
| 早期融合，仅中心裁剪 | 72.50% | 64.39% | 44.00% |
| 早期融合，双视图 | 72.75% | 64.43% | 43.88% |
| 后期融合 | 72.25% | 64.98% | 48.35% |
| 初始交互 | 73.75% | 64.84% | 44.07% |
| 最终交互 | **74.00%** | **64.98%** | 43.68% |

单独调参后，图像分支的 Macro-F1 提升到 62.49%，详见 `validation.individually_tuned`。最终交互模型与后期融合的 Macro-F1 四舍五入后相同。前者整体多答对 14 条，后者在中性类上多答对 6 条。对验证集的重复组进行 2,000 次配对重采样后，两者差异的 95% 区间跨过零。

![最终模型相对同参数对照的 Macro-F1 百分点差值与区间](report/intervals.png)

## 文件结构

```text
lab5/
  data.py             清单校验、清洗、分组与划分
  encode.py           固定版本的编码器、双视图和特征指纹
  fusion.py           相似度、加权核岭回归和两轮搜索
  run.py              验证、消融、配对重采样、重训和导出
tests/                数据、缓存、模型、评测与结果一致性测试
results/
  cv.csv              7 种模型的 63 组四折结果
  weights.csv         20 组交互权重实验
  metrics.json        数据统计、最优参数、验证指标与预测分布
  test_with_label.txt 511 条预测，保留原表头与 GUID 顺序
report/
  main.tex            匿名实验报告源码
  figures.py          读取实验结果生成图表
  weights.png         交互权重搜索图
  intervals.png       配对重采样区间图
requirements.txt      Python 依赖
```

### 重新生成匿名报告

已提交的图表可以直接用于编译。更新结果后，先从根目录运行 `python report/figures.py`。安装 Tectonic 后运行 `tectonic report/main.tex`，首次编译需要下载中文排版宏包。未提供本地 `report/identity.tex` 时默认使用匿名信息，署名文件与 PDF 均由 Git 忽略。

## 论文、模型和代码来源

- Loureiro 等，[TimeLMs: Diachronic Language Models from Twitter](https://arxiv.org/abs/2202.03829)。文本编码器采用 [Cardiff NLP 的英文推文情感模型](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest/tree/3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7)，保留预训练头的三类输出。
- Radford 等，[Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)。图像编码器采用 [CLIP ViT-B/32 固定版本](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268)，原始实现见 [openai/CLIP](https://github.com/openai/CLIP)。
- 通过 [Hugging Face Transformers](https://github.com/huggingface/transformers) 加载模型和处理输入。分组划分、TF-IDF 和分类指标使用 [scikit-learn](https://github.com/scikit-learn/scikit-learn)。配对去重、核融合、调参、误差分析与结果导出由本项目实现。

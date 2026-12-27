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

从课程渠道取得 `project5.zip`，在仓库根目录解压。程序会依次检查 `project5/` 和 `project5/project5/`，优先使用第一个同时包含下列三项的目录。原始数据、模型权重、缓存和署名报告均保留在本地。

```text
project5/
├── data/
│   ├── <guid>.txt
│   └── <guid>.jpg
├── train.txt
└── test_without_label.txt
```

两份清单的表头均为 `guid,tag`。测试行标签应为 `null`。程序只使用清单列出的 GUID，每个 GUID 都应有一对同名文件。数据放在其他位置时，为每条数据命令传入相同的 `--data "D:\datasets\project5"`。

## 复现实验

在项目根目录依次运行。完整运行会重新生成 `results/` 下的同名结果。想与仓库结果比较时，请为 `lab5.run` 和 `lab5.study` 同时加上 `--output work/recheck`。

```powershell
python -m lab5.data
python -m lab5.encode
python -m lab5.run
python -m lab5.study
```

1. **检查数据。** 核对清单、编码、重复组和各类别数量。默认种子为 42。清洗后文本相同或图像字节相同的记录通过并查集归组。分层分组五折的第一折作为外层验证集，训练和验证分别有 3,200 和 800 条记录。
2. **提取特征。** 首次运行需要连接 Hugging Face，两个权重合计约 1.1 GB。程序下载到 `work/models/` 并检查 SHA-256。默认优先使用 CUDA，批大小为 32。显存不足可加 `--batch-size 8`，CPU 可加 `--device cpu`。特征缓存在 `work/features.npz`，同一批数据重跑训练可跳过此步骤。更改数据顺序、内容、模型或特征处理逻辑后应重新编码。
3. **调参和评测。** 在训练子集内部做四折交叉验证，按合并折外预测的 Macro-F1 选模，平分时比较准确率。外层评测包含相同超参数与各自调参两组对照。最后在全部标注记录上重训，按测试清单原顺序输出预测。
4. **运行补充实验。** `lab5.study` 读取上一步的 `metrics.json` 和 `cv.csv`，核对数据划分后重跑控制变量和中性类别实验。它只生成分析结果，保留原测试预测。

已备好特征时，训练和补充实验均可离线运行。自定义特征路径可用 `python -m lab5.encode --output work/custom.npz`，随后给 `lab5.run` 和 `lab5.study` 都传入 `--features work/custom.npz`。不同硬件、浮点库或批大小可能导致少量边界预测变化。

### 无法访问 Hugging Face 时如何复现

在能联网且已安装依赖的电脑上，运行 `python -m lab5.encode --prepare-only` 预先下载两个固定版本的模型。此步不需要课程数据。将整个 `work/models` 拷贝到离线电脑同一位置，也可用 `--model-dir` 指向同时包含 `clip/` 和 `twitter/` 的文件夹。不要把模型加入 Git 或课程提交包。

| 子目录 | 需要的文件 |
| --- | --- |
| `clip/` | `pytorch_model.bin`、`config.json`、`preprocessor_config.json` |
| `twitter/` | `pytorch_model.bin`、`config.json`、`merges.txt`、`vocab.json`、`special_tokens_map.json` |

也可以从文末两个固定版本的模型页面手动下载上表文件。离线电脑安装依赖并解压课程数据后运行以下命令。

```powershell
python -m lab5.encode --offline --prepare-only
python -m lab5.data
python -m lab5.encode --offline
python -m lab5.run
python -m lab5.study
```

`--offline` 禁用模型下载。缺少配置或分词文件时，错误信息会给出文件名。检查点 SHA-256 不符时，请重新获取固定版本的权重。只在显存不足时缩小批大小，如 `python -m lab5.encode --offline --batch-size 8`。

若目标电脑也无法安装 Python 包，在同系统、同 Python 版本的联网电脑上先准备依赖包。下例与上述 CUDA 11.8 环境对应。将生成的 `work/wheels` 一并拷贝到离线电脑。

```powershell
python -m pip download --no-deps torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118 -d work/wheels
python -m pip download -r requirements.txt --find-links work/wheels -d work/wheels
```

离线安装命令为 `python -m pip install --no-index --find-links work/wheels -r requirements.txt`。只用 CPU 时，将下载命令中的 `cu118` 换为 `cpu`。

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

## 补充实验

这些实验由首次验证中发现的错误启发，沿用同一验证集。每个方案的参数只用训练子集内的折外预测确定。验证结果用于分析，提交文件仍使用原交互模型。下面的差值区间均按 745 个验证组做 2,000 次配对重采样，单位为百分点。

### 固定图文比例后，交互项有什么作用

令 `s=0.45`，保持编码器、划分、正则化和样本权重不变。去掉交互项时答对 577 条，交互权重为 0.25 时答对 585 条，增加到 0.50 后答对 592 条。与去掉交互项相比，最终模型纠正 34 条、新增 19 条错误，Macro-F1 增加 0.61 个百分点，95% 区间为 [−1.82, 3.11]。固定交互权重为 0.50，文本比例从 0.65 改为 0.45 后，两组都答对 592 条。

[六组结果](results/controls.csv)还包含同文本比例的后期融合和单独调参的图像模型。文件中的 `delta` 为原交互模型减去各对照的 Macro-F1，`fixed` 和 `broken` 统计由对照切换到原交互模型后的改对、改错条数。数值支持探索交互项，区间仍跨过零。

### 中性类别判定

先判断是否中性，其余样本用原交互模型区分正负。将中性分数减去积极和消极中较高的分数，记为中性分差。第一轮混合原交互模型与后期融合的中性分差并调整门槛。第二轮按冻结文本模型的中性概率逐条调整门槛。均使用训练子集的四折折外预测，要求准确率相对原模型最多下降 1 个百分点，优先最大化中性 F1，同分时依次比较 Macro-F1 和准确率。

| 方案 | 训练折外中性 F1 | 验证中性 F1 | 验证准确率 | 验证 Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| 原交互模型 | 46.95% | 43.68% | 74.00% | 64.98% |
| 统一调门槛 | 47.24% | 43.53% | 74.25% | 65.07% |
| 后期融合判中性 | 39.83% | 48.35% | 73.88% | 66.32% |
| 文本调门槛 | 47.38% | 42.17% | 74.00% | 64.48% |

第一轮 45 组搜索选出的参数为后期融合权重 0、分差偏移 −0.02，与统一调门槛相同。[中性实验结果](results/neutral.json)中的 `calibrated` 和 `offset_only` 因而重合。固定让后期融合判中性，验证集找回 9 条中性样本、丢失 3 条，中性 F1 提高 4.67 个百分点，95% 区间为 [−1.92, 11.37]。该方案在训练折外的准确率下降 2 个百分点，未满足选模条件。

第二轮 54 组搜索选中分差偏移 `-0.04 + 0.10 * (p_neutral - 0.5)`。验证时误报减少 5 条、中性命中减少 3 条。[复查记录](results/context.json)列出训练子集的概率分组统计与报告讨论的三个样本。两轮搜索各自包含统一调门槛的 9 组基线。中性实验中的差值均为改进方案减去原交互模型。

![中性 F1 变化，菱形表示训练折外结果，圆点表示验证结果](report/neutral.png)

## 文件结构

```text
lab5/
  data.py             清单校验、清洗、分组与划分
  encode.py           固定版本的编码器、双视图和特征指纹
  fusion.py           相似度、加权核岭回归和两轮搜索
  run.py              验证、消融、配对重采样、重训和导出
  study.py            固定权重对照、中性实验入口与案例复查
  neutral.py          中性分差、分组折外预测与门槛搜索
tests/                数据、缓存、模型、评测与结果一致性测试
results/
  cv.csv              7 种模型的 63 组四折结果
  weights.csv         20 组交互权重实验
  metrics.json        数据统计、最优参数、验证指标与预测分布
  test_with_label.txt 511 条预测，保留原表头与 GUID 顺序
  controls.csv        6 组固定权重及补充对照
  neutral_cv.csv      45 组中性门槛与融合分差搜索
  neutral.json        中性类命中变化、误报、混淆矩阵及重采样区间
  context_cv.csv      54 组文本信号与门槛搜索
  context.json        文本信号分组、验证指标与案例复查
report/
  main.tex            匿名实验报告源码
  figures.py          读取实验结果生成图表
  weights.png         交互权重搜索图
  intervals.png       配对重采样区间图
  neutral.png         中性 F1 折外与验证变化对照
requirements.txt      Python 依赖
```

### 重新生成匿名报告

已提交的图表可以直接用于编译。更新结果后，先从根目录运行 `python report/figures.py`。安装 Tectonic 后运行 `tectonic report/main.tex`，首次编译需要下载中文排版宏包。未提供本地 `report/identity.tex` 时默认使用匿名信息，署名文件与 PDF 均由 Git 忽略。

## 论文、模型和代码来源

- Loureiro 等，[TimeLMs: Diachronic Language Models from Twitter](https://arxiv.org/abs/2202.03829)。文本编码器采用 [Cardiff NLP 的英文推文情感模型](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest/tree/3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7)，保留预训练头的三类输出。
- Radford 等，[Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)。图像编码器采用 [CLIP ViT-B/32 固定版本](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268)，原始实现见 [openai/CLIP](https://github.com/openai/CLIP)。
- 通过 [Hugging Face Transformers](https://github.com/huggingface/transformers) 加载模型和处理输入。分组划分、TF-IDF 和分类指标使用 [scikit-learn](https://github.com/scikit-learn/scikit-learn)。配对去重、核融合、调参、误差分析与结果导出由本项目实现。

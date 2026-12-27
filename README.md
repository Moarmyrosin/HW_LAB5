# 实验五 · 多模态情感分析

给定同一条英文社交媒体帖子的文字与图片，预测 `positive`、`neutral` 或 `negative`。训练清单包含 4,000 条标注记录，待预测清单包含 511 条记录。

## 准备课程数据

在仓库根目录解压课程提供的 `project5.zip`，确认以下文件位于同一数据目录。原始数据、模型权重、缓存和带个人信息的报告均保留在本地。

```text
project5/project5/
├── data/
│   ├── <guid>.txt
│   └── <guid>.jpg
├── train.txt
└── test_without_label.txt
```

实验按清单中的 GUID 配对。测试集只用于最终预测，提交结果保留原表头和行序。

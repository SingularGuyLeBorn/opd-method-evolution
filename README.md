# OPD 方法的演进

> **Operator-based Progressive Distillation** — 基于算子的渐进式蒸馏方法

## 概述

OPD (Operator-based Progressive Distillation) 是一种将算子理论融入知识蒸馏的统一框架。该方法通过引入算子范数约束和信息瓶颈理论，在教师-学生模型的蒸馏过程中保持关键表征结构，从而在模型压缩的同时保留高性能。

## 核心思想

- **算子分解**：将教师模型的关键特征变换分解为一系列基算子
- **渐进式蒸馏**：分阶段从浅层到深层逐步传递知识
- **范数正则化**：利用算子范数约束蒸馏损失，防止信息丢失

## 快速开始

```python
from opd import OP Distiller

distiller = OP Distiller(
    teacher=teacher_model,
    student=student_model,
    temperature=4.0,
    alpha=0.7,
    operator_norm=2  # Frobenius norm
)

distiller.fit(train_loader, epochs=50, stage="progressive")
```

## 目录结构

```
opd-method-evolution/
├── README.md
├── opd/
│   ├── __init__.py
│   ├── distiller.py      # 核心蒸馏器
│   ├── operators.py      # 算子定义与计算
│   └── losses.py         # 损失函数
├── examples/
│   └── mnist_demo.py     # MNIST 示例
└── tests/
    └── test_distiller.py
```

## 参考文献

- Hinton et al., "Distilling the Knowledge in a Neural Network", 2015
- Tishby et al., "The Information Bottleneck Method", 1999
- OPD: Operator-based Progressive Distillation Framework, 2024

## License

MIT

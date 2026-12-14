# Chapter 2 — Working with Text Data

## 1. 本章目标

理解 GPT 如何将原始文本转换为模型可以处理的张量。

完整流程：

Raw Text → Tokenization → Token IDs → Dataset → DataLoader → Token Embedding + Position Embedding

## 2. Tokenization

### 2.1 Tokenizer 的作用

Tokenizer 将文本转换为整数 Token ID。

模型不直接处理字符串，而是通过 Token ID 查询 Embedding 矩阵。

### 2.2 BPE（Byte Pair Encoding）

BPE 通过反复合并高频相邻符号构建子词词表。

主要特点：

- 可以利用子词组合表示未见过的单词。
- 相比纯字符级分词，通常能够减少序列长度。
- 相比纯单词级分词，具有更好的词汇覆盖能力。
- 标点、空格等也可能成为 Token 的一部分。

GPT-2 使用 Byte-level BPE，能够通过字节序列表示任意文本，不依赖于为每个未知单词添加 `<|unk|>`。

### 2.3 Token ID 与 Embedding

Token ID 是固定的整数索引，不是模型参数。

Token Embedding 权重矩阵：

E_token ∈ R^(V × d)

其中：
- V：词表大小
- d：Embedding 维度

每个 Token ID 对应权重矩阵中的一行。

## 3. GPTDatasetV1

### 3.1 滑动窗口

假设 Token 序列为：

[10, 20, 30, 40, 50, 60, 70, 80]

窗口长度 T=3，Stride=2。

得到：

| 输入 X | 目标 Y |
|---|---|
| [10,20,30] | [20,30,40] |
| [30,40,50] | [40,50,60] |
| [50,60,70] | [60,70,80] |

目标序列相对于输入序列向右移动一个 Token。

### 3.2 样本数量公式

对于文本 Token 总数 N、窗口长度 T、Stride S：

N_samples = floor((N-T-1)/S)+1

例如 N=5145、T=4、S=1：

N_samples = 5141

### 3.3 Dataset 的三个核心方法

- `__init__()`：编码文本并构建输入与目标样本。
- `__len__()`：返回训练样本数量。
- `__getitem__()`：返回指定索引的 (X,Y)。

Dataset 返回单个样本时，形状为 (T,)。

## 4. DataLoader

DataLoader 负责从 Dataset 中取样并组织 Batch。

核心参数：

| 参数 | 作用 |
|---|---|
| batch_size | 每个 Batch 包含的样本数量 |
| shuffle | 打乱 Dataset 中的样本索引 |
| drop_last | 是否丢弃不足一个完整 Batch 的剩余样本 |
| num_workers | 数据加载子进程数量 |

### 4.1 三个概念

- Sample：一条训练样本。
- Batch Size：每个 Batch 包含多少条样本。
- Epoch：完整遍历一次训练数据集。

每个 Epoch 的 Batch 数量：

drop_last=True：floor(N_samples / B)

drop_last=False：ceil(N_samples / B)

假设 199 条样本，Batch Size=8：

- drop_last=True：24 个 Batch，丢弃 7 条。
- drop_last=False：25 个 Batch，最后一个 Batch 有 7 条。

每个 Batch 更新一次参数时：

总更新次数 = Epoch 数量 × 每个 Epoch 的 Batch 数量。

### 4.2 Shuffle

`shuffle=True` 会在组成 Batch 之前打乱样本索引。

它不会改变单条训练样本内部的 Token 顺序，也不会破坏输入与目标之间的对应关系。

## 5. Token Embedding

Token Embedding 是一个可训练的查表矩阵：

E_token ∈ R^(V × d)

对于 Token ID x：

h = E_token[x,:]

等价于 One-hot 向量与 Embedding 矩阵相乘，但实际使用索引查表更加高效。

### 参数共享与梯度累积

相同 Token ID 对应相同的 Embedding 权重行。

如果同一个 Token 在不同位置出现多次，它们共享同一个参数。

反向传播时：

∂L/∂E_i = Σ_j ∂L/∂H_j

其中求和针对所有引用该 Embedding 的位置。

`loss.backward()` 计算并累积梯度，不直接更新权重。参数更新由优化器执行。

## 6. Position Embedding

Token Embedding 只提供 Token 身份信息，不包含其在序列中的位置信息。

因此 GPT-2 使用可学习的绝对位置嵌入。

E_pos ∈ R^(T_max × d)

其中 T_max 为最大上下文长度。

位置 t 对应：

E_pos[t,:]

最终输入表示：

H_(b,t) = E_token[X_(b,t)] + E_pos[t]

注意是逐元素相加，而不是拼接。

### Broadcasting

Token Embedding 输出：

(B,T,d)

Position Embedding 输出：

(T,d)

两者相加时，Position Embedding 沿 Batch 维度广播。

最终结果：

(B,T,d)

相同 Token 出现在不同位置时，加入位置嵌入后通常会得到不同的表示。

## 7. 本章实际实验配置与结果

实验环境：

- Windows Laptop
- NVIDIA RTX 4070 Laptop GPU，8 GB
- Python 3.11.18
- PyTorch 2.7.0+cu126
- CUDA Runtime 12.6
- Conda 环境：llm-scratch

说明：已验证 CUDA 可用，但本章 Embedding 示例没有显式将模型和数据移动到 CUDA，因此不能将这些实验结果视为 GPU 训练结果。

### 7.1 原始文本

- 文件：the-verdict.txt
- 字符数量：20,479
- GPT-2 Tokenizer 编码后：5,145 个 Token

### 7.2 Dataset 实验

窗口长度 T=4，Stride=1：

- 训练样本：5,141
- 单条输入形状：(4,)
- 单条目标形状：(4,)
- 数据类型：torch.int64

### 7.3 DataLoader 实验

窗口长度 T=4，Stride=4，Batch Size=8：

- Dataset 样本数量：1,286
- Batch 数量：160
- 实际使用样本：1,280
- 丢弃样本：6
- Inputs：(8,4)
- Targets：(8,4)

### 7.4 Embedding 实验

配置：

- V=50,257
- d=256
- T_max=4
- B=8
- T=4

Token Embedding：

- 权重矩阵：(50,257,256)
- 参数量：12,865,792

Position Embedding：

- 权重矩阵：(4,256)
- 参数量：1,024

最终 Input Embedding：

- Token Embedding 输出：(8,4,256)
- Position Embedding 输出：(4,256)
- 相加结果：(8,4,256)

总参数量：

12,866,816

实验验证：

`Embedding calculation correct: True`

## 8. 重要概念总结

1. Token ID 是数据索引，Embedding 权重才是可训练参数。
2. BPE 合并规则属于 Tokenizer，不参与 GPT 的反向传播。
3. Stride 改变训练样本数量，但不改变 Embedding 权重矩阵维度。
4. Batch Size 决定每次处理多少条样本。
5. 相同 Token ID 共享 Embedding 参数。
6. 重复 Token 的梯度贡献会累加。
7. Position Embedding 为 Token 提供位置信息。
8. 当前序列长度 T 与最大上下文长度 T_max 不相同。
9. GPT 可以并行计算各位置，但必须通过 Causal Mask 防止读取未来 Token。

## 9. 后续学习计划

Chapter 3 — Coding Attention Mechanisms

重点学习：

- Self-Attention
- Query、Key、Value
- Scaled Dot-Product Attention
- Causal Attention Mask
- Multi-Head Attention

目标：从基础矩阵运算出发，实现 GPT 的注意力机制。
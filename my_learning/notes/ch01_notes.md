# Chapter 1 — Understanding Large Language Models

## 1. 本章目标

理解大型语言模型（LLM）的基本原理，掌握 GPT 的自回归生成机制、概率建模、训练目标以及 Transformer 的整体结构。

本章主要回答：

1. GPT 如何预测下一个 Token？
2. 为什么预测下一个 Token 能够产生复杂的语言能力？
3. 模型如何通过训练学习 Token 之间的关系？
4. Embedding 如何将离散 Token 转换成连续向量？

## 2. Large Language Models

### 2.1 语言模型的基本任务

语言模型的任务是根据已有上下文预测下一个 Token 的条件概率分布。

给定上下文：

The cat sat on the

模型预测下一个 Token 的概率：

P(x_t | x_1, ..., x_(t-1))

模型输出的是整个词表上的概率分布，而不是直接输出一个确定答案。

### 2.2 自回归生成

GPT 使用自回归（Autoregressive）生成方式：

1. 输入已有 Token。
2. 预测下一个 Token 的概率分布。
3. 根据生成策略选择一个 Token。
4. 将新 Token 加入上下文。
5. 重复预测，直到满足停止条件。

生成过程：

P(x_1, x_2, ..., x_T)
= ∏ P(x_t | x_1, ..., x_(t-1))

### 2.3 为什么 Next-Token Prediction 能产生复杂能力？

GPT 并不是通过单独的数学、编程或翻译任务进行预先编程，而是在大量文本中学习语言、知识、模式和上下文之间的统计关系。

在训练过程中，模型需要学习：

- 语言结构与语法关系。
- 数学符号与运算模式。
- 代码语法与程序结构。
- 不同语言之间的对应关系。
- 长距离上下文依赖。

这些能力来自模型对大量数据中复杂结构的学习，而不是简单地从词表中选择一个公式。

## 3. 概率与语言模型训练

### 3.1 联合概率

根据概率链式法则：

P(x_1,...,x_T)
= P(x_1)P(x_2|x_1)...P(x_T|x_1,...,x_(T-1))

联合概率通常是多个小于 1 的条件概率相乘，因此长序列的联合概率容易变得非常小。

### 3.2 对数概率

利用对数将乘法转换为加法：

log P(x_1,...,x_T)
= Σ log P(x_t|x_<t)

这样可以避免直接计算极小概率乘积带来的数值问题。

### 3.3 Maximum Likelihood Estimation

最大似然估计（MLE）的目标是让训练数据在模型下具有尽可能大的概率。

最大化：

L = Σ log P(x_t|x_<t)

等价于最小化负对数似然（NLL）：

NLL = -Σ log P(x_t|x_<t)

平均每个 Token 的损失：

L = -(1/T) Σ log P(x_t|x_<t)

### 3.4 Cross Entropy

对于真实 Token 的 One-hot 标签 y 和预测概率 p：

L = -Σ y_i log(p_i)

因为真实标签只有正确 Token 的位置为 1，因此：

L = -log(p_correct)

正确 Token 的预测概率越高，交叉熵损失越低。

### 3.5 为什么不能直接用 Accuracy 训练？

Accuracy 只反映预测是否正确，不反映预测概率的质量。

例如：

- 模型 A：正确 Token 概率为 0.51。
- 模型 B：正确 Token 概率为 0.99。

两个模型都预测正确，Accuracy 相同，但模型 B 的概率预测明显更好。

交叉熵能够提供连续、可微的优化目标，因此适合梯度下降训练。

## 4. Logits 与 Softmax

### 4.1 Logits

模型最后一层输出的是 Logits，即未经归一化的实数分数。

假设词表大小为 V：

Logits ∈ R^V

Logits 本身不是概率，可以为正数或负数。

### 4.2 Softmax

将 Logits 转换为概率分布：

p_i = exp(z_i) / Σ exp(z_j)

Softmax 的特点：

- 每个概率均非负。
- 所有 Token 的概率之和为 1。
- Logit 较大的 Token 通常获得较高概率。

### 4.3 Softmax 与交叉熵的梯度

对于 Softmax 与交叉熵组合：

∂L/∂z_i = p_i - y_i

其中：
- p_i：模型预测概率。
- y_i：真实标签。

对于正确 Token，梯度为 p_i - 1；对于其他 Token，梯度为 p_i。

梯度之和为零：

Σ(p_i-y_i)=Σp_i-Σy_i=1-1=0

这与 Softmax 输出概率总和为 1 的约束相对应。

## 5. One-hot 与 Embedding

### 5.1 One-hot 编码

假设词表大小为 4：

Token ID = 2

对应 One-hot：

[0, 0, 1, 0]

One-hot 通过位置表示 Token 身份，但本身没有体现 Token 之间的语义相似性。

### 5.2 Embedding

Embedding 使用可训练矩阵，将 Token ID 映射到连续向量空间。

E ∈ R^(V × d)

对于 Token ID i：

h = E[i,:]

Embedding 通过训练逐渐学习适合语言建模任务的向量表示。

### 5.3 Embedding 实验

实验参数：

- V = 4
- d = 2
- B = 2
- T = 3

Token Embedding：

E_token ∈ R^(4 × 2)

Position Embedding：

E_pos ∈ R^(4 × 2)

输入：

X ∈ R^(2 × 3)

经过 Token Embedding：

H_token ∈ R^(2 × 3 × 2)

加入 Position Embedding：

H = H_token + H_pos

最终：

H ∈ R^(2 × 3 × 2)

参数量：

Token Embedding：4 × 2 = 8

Position Embedding：4 × 2 = 8

总参数量：16

### 5.4 Embedding 的梯度更新

Embedding 是可训练参数。

反向传播时，同一个 Token ID 在多个位置出现，其梯度贡献会累加。

梯度计算：

∂L/∂E_i = Σ_j ∂L/∂H_j

其中 j 表示所有引用该 Embedding 的位置。

## 6. Transformer 整体架构

GPT 属于 Decoder-only Transformer。

整体数据流：

Token IDs
→ Token Embedding
→ Position Embedding
→ Transformer Blocks
→ Linear Output Layer
→ Logits
→ Softmax
→ Next-Token Probability

Transformer 的核心是 Attention，它允许每个 Token 根据上下文动态聚合其他 Token 的信息。

后续第三章将重点实现 Attention Mechanisms。

## 7. 本章核心结论

1. GPT 是自回归语言模型，通过预测下一个 Token 学习语言。
2. 联合概率可以通过条件概率的链式法则分解。
3. 负对数似然将最大似然估计转换为最小化损失的问题。
4. Cross Entropy 衡量真实 Token 与预测概率分布之间的差异。
5. Logits 经过 Softmax 转换为概率分布。
6. Embedding 将离散 Token ID 映射到连续向量空间。
7. Position Embedding 为 Token 提供位置信息。
8. Transformer Attention 负责建模上下文之间的信息关系。

## 8. 后续学习计划

Chapter 2：Working with Text Data

已完成文本 Tokenization、BPE、Dataset、DataLoader、Token Embedding 和 Position Embedding。

Chapter 3：Coding Attention Mechanisms

重点学习 Query、Key、Value、Scaled Dot-Product Attention、Causal Mask 和 Multi-Head Attention。
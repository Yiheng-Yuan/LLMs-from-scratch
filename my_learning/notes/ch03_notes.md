# Chapter 3：Attention Mechanisms 学习笔记

## 1. 本章主线

\[
X`\rightarrow `{=tex}Q,K,V`\rightarrow `{=tex}QK\^T`\rightarrow`{=tex}
`\frac{QK^T}{\sqrt{d_k}}`{=tex}`\rightarrow`{=tex}
`\text{Causal Mask}`{=tex}`\rightarrow`{=tex}`\text{Softmax}`{=tex}`\rightarrow`{=tex}
`\text{Dropout}`{=tex}`\rightarrow `{=tex}AV \]

本章从简单 Self-Attention 逐步实现可训练
Self-Attention、因果注意力、Dropout 和 Multi-Head Attention。

## 2. 输入表示与 Q/K/V

输入 (X) 表示进入 Attention 模块的 Token 表示。若有 Batch：

\[
X`\in`{=tex}`\mathbb `{=tex}R\^{B`\times `{=tex}T`\times `{=tex}d\_{`\mathrm{in}`{=tex}}}
\]

Q、K、V 由三套可训练投影矩阵产生：

\[ Q=XW_Q,`\quad `{=tex}K=XW_K,`\quad `{=tex}V=XW_V \]

-   Query：当前 Token 用于发起匹配的查询表示。
-   Key：每个 Token 提供给 Query 比较的匹配特征。
-   Value：每个 Token 真正提供、供其他位置加权聚合的信息。

同一序列中的所有 Token 共享同一套
(W_Q,W_K,W_V)，但不同投影矩阵彼此独立。

Attention Scores 与上下文表示：

\[
S=QK\^T,`\quad `{=tex}A=`\operatorname{softmax}`{=tex}(S),`\quad `{=tex}Z=AV
\]

简单版本 (XX\^T) 是对称的；可训练版本 (QK\^T) 一般不对称，因为 (W_Q) 与
(W_K) 不同。

## 3. nn.Parameter 与 nn.Linear

手动参数可以计算 (y=xW)，其中 (W) 形状为
((d\_{`\mathrm{in}`{=tex}},d\_{`\mathrm{out}`{=tex}}))。

`nn.Linear(d_in,d_out)` 计算 (y=xW\^T+b)，内部权重形状为
((d\_{`\mathrm{out}`{=tex}},d\_{`\mathrm{in}`{=tex}}))。

关闭 Bias，并将 `linear.weight.T` 复制给手动 Parameter
后，两种实现可以得到相同输出。Exercise 3.1
实测：`Outputs identical: True`。

## 4. 为什么除以 (`\sqrt{d_k}`{=tex})？

Scaled Dot-Product Attention：

\[
A=`\operatorname{softmax}`{=tex}`\left`{=tex}(`\frac{QK^T}{\sqrt{d_k}}`{=tex}`\right`{=tex})
\]

(`\operatorname{Var}`{=tex}(X)) 是
Variance（方差），衡量随机变量围绕均值的波动程度：

\[ `\operatorname{Var}`{=tex}(X)=E\[(X-E\[X\])\^2\] \]

标准差是方差的平方根，表示与原变量相同量纲的典型波动尺度。

点积展开为：

\[ q`\cdot `{=tex}k=`\sum`{=tex}\_{i=1}\^{d_k}q_i k_i \]

在用于推导的简化假设下，令 q、k 各维度相互独立、均值为 0、方差为
1，则每个乘积项 (q_i k_i) 的均值为 0、方差为
1。不同维度的乘积项相互独立，因此：

\[ `\boxed{\operatorname{Var}(q\cdot k)=d_k}`{=tex} \]

所以点积的标准差为 (`\sqrt{d_k}`{=tex})。缩放后：

\[
`\operatorname{Var}`{=tex}`\left`{=tex}(`\frac{q\cdot k}{\sqrt{d_k}}`{=tex}`\right`{=tex})
=`\frac{d_k}{d_k}`{=tex}=1 \]

这是在上述独立性与方差假设下的推导，实际训练中的分布不一定严格满足这些假设。

Softmax：

\[
`\operatorname{softmax}`{=tex}(s_i)=`\frac{e^{s_i}}{\sum_j e^{s_j}}`{=tex}
\]

输入分数差距过大时，指数运算会放大差异，使概率过度集中，Softmax
在饱和区域的梯度容易变小。

示例 A：

\[
`\operatorname{softmax}`{=tex}(\[1,2,3\])`\approx[0.090,0.245,0.665]`{=tex}\]

示例 B：

\[
`\operatorname{softmax}`{=tex}(\[8,16,24\])`\approx[0.0000001,0.000335,0.999665]`{=tex}\]

若 (d_k=64)，则 (`\sqrt{d_k}`{=tex}=8)，示例 B 缩放后为：

\[ \[8,16,24\]/8=\[1,2,3\] \]

Softmax 又变为较平缓的分布。这里的分数只是说明 Softmax
对尺度敏感的示例，并不意味着维度增加后必然得到这些分数。

**核心：** 点积维度增加会扩大典型波动尺度；过大的分数尺度可能让 Softmax
过度集中；除以 (`\sqrt{d_k}`{=tex}) 用于控制分数尺度、帮助稳定训练。

## 5. Causal Mask

自回归模型在位置 t 预测下一个 Token 时，只能使用当前位置及之前的
Token，不能读取未来 Token。

将未来位置的 Score 设置为负无穷：

\[ S\_{ij}\^{`\mathrm{masked}`{=tex}}=
```{=tex}
\begin{cases}
S_{ij},&j\le i\\
-\infty,&j>i
\end{cases}
```
\]

再执行 Softmax。因为 (e\^{-`\infty`{=tex}}=0)，未来位置权重自然为 0。

Mask 必须在 Softmax 前应用。如果 Softmax
后才把未来位置置零，每行权重和可能不再为 1。例如 (\[0.2,0.3,0.1,0.4\])
屏蔽后两项会变成 (\[0.2,0.3,0,0\])，总和只有 0.5。

本章因果测试：修改最后一个
Token，不改变此前位置的输出，但会改变最后一个位置自己的输出。

## 6. Dropout

Dropout rate 为 (p) 时，Inverted Dropout：

\[ `\tilde{x}`{=tex}=
```{=tex}
\begin{cases}
0,&\text{概率 }p\\
x/(1-p),&\text{概率 }1-p
\end{cases}
```
\]

所以 (E\[`\tilde{x}`{=tex}\]=x)。例如 (p=0.5)，保留元素乘以
2，丢弃元素变成 0。

Attention Dropout 作用于 Softmax 后的权重。每次采样后的行和不保证等于
1；保持的是元素期望，而非每次采样的归一化分布。训练时启用，推理时通过
`eval()` 关闭。

Causal Mask 是固定的因果访问约束；Dropout
是训练阶段随机失活，二者目的不同。

## 7. Multi-Head Attention

多个 Head 使用不同的可训练 Q/K/V
投影，可以学习不同的表示和注意力模式。Head 可能互补、相关或冗余。标准
Multi-Head Attention 不强制不同 Head
的特征子空间正交；参数独立不等于正交。

### Wrapper 版本

Wrapper 中 `d_out` 表示每个 Head 的输出维度：

\[
d\_{`\mathrm{total}`{=tex}}=h`\times `{=tex}d\_{`\mathrm{out,per-head}`{=tex}}
\]

两个 Head、每个 Head 2 维，拼接后总维度为 4。

### 高效版本

高效 `MultiHeadAttention` 中 `d_out` 表示所有 Head 合并后的总维度：

\[ d\_{`\mathrm{head}`{=tex}}=`\frac{d_{\mathrm{out}}}{h}`{=tex} \]

例如 (d\_{`\mathrm{out}`{=tex}}=4,h=2,d\_{`\mathrm{head}`{=tex}}=2)。

维度变化：

\[ (B,T,3)`\rightarrow`{=tex}(B,T,4) \]

\[ (B,T,4)`\xrightarrow{\mathrm{view}}`{=tex}(B,T,2,2) \]

\[ (B,T,2,2)`\xrightarrow{\mathrm{transpose}}`{=tex}(B,2,T,2) \]

各 Head 独立计算 Attention 后：

\[ (B,2,T,2)`\rightarrow`{=tex}(B,T,2,2)`\rightarrow`{=tex}(B,T,4) \]

最后经过输出投影 (W_O)，维度仍为 ((B,T,4))，但不同 Head
的特征可以线性组合。`view` 只是重新组织张量形状；`out_proj`
才是可训练的线性变换。

## 8. GPT-2 Small 配置与参数量

\[
d\_{`\mathrm{in}`{=tex}}=768,`\quad `{=tex}d\_{`\mathrm{out}`{=tex}}=768,`\quad `{=tex}h=12
\]

\[ d\_{`\mathrm{head}`{=tex}}=768/12=64 \]

本章实现中 Q/K/V 无 Bias，输出投影有 Bias：

\[ P\_{QKV}=3`\times768`{=tex}`\times768`{=tex}=1,769,472 \]

\[ P_O=768`\times768`{=tex}+768=590,592 \]

\[ `\boxed{P_{\mathrm{total}}=2,360,064}`{=tex} \]

这是一个 Multi-Head Attention 模块的可训练参数量，不是整个 GPT-2
的参数量。固定总输出维度时，增加 Head 数量不会自动增加 QKV
投影矩阵的总参数量。

## 9. 习题与实验验收

  实验                                     已验证结果
  ---------------------------------------- -----------------------------------------
  Exercise 3.1：SelfAttention v1/v2 等价   `Outputs identical: True`
  CausalAttention                          输入 `(2,6,3)`，输出 `(2,6,2)`
  因果行为测试                             过去位置不变，最后位置改变
  Wrapper                                  输出 `(2,6,4)`
  高效 MultiHeadAttention                  输出 `(2,6,4)`
  Exercise 3.2                             输出 `(2,6,2)`
  Exercise 3.3                             Head dimension `64`；参数量 `2,360,064`

## 10. 本章总结

1.  Q、K、V 将输入投影到不同表示空间。
2.  (QK\^T) 计算 Query 与 Key 的匹配分数。
3.  除以 (`\sqrt{d_k}`{=tex}) 控制点积尺度，避免 Softmax 过度集中。
4.  Causal Mask 禁止读取未来 Token。
5.  Dropout 降低训练阶段过拟合风险。
6.  Multi-Head Attention 让多个 Head 并行学习注意力表示。
7.  拼接 Head 输出，再用输出投影进行融合。

下一章：Implementing a GPT Model from Scratch。

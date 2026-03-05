# 04 Zero-DCE++ 网络架构详解

本讲深入分析 Zero-DCE++ 的完整网络结构，包括 7 层卷积的连接方式、skip connection 的设计，以及核心的亮度增强公式。

---

## 1. 核心思想：曲线估计

Zero-DCE++ **不直接生成增强图像**，而是为输入图像的每个像素估计一组**亮度调整曲线参数**。

```
传统方法：  输入图像 ──→ CNN ──→ 增强图像（直接输出像素值）
Zero-DCE++：输入图像 ──→ CNN ──→ 曲线参数图 ──→ 用公式计算增强图像
```

这个设计有两个好处：
- CNN 只需学习"调多亮"（简单任务），不需要学习"生成什么纹理"（困难任务）
- 增强公式保证输出在 [0,1] 范围内，不会产生过曝或欠曝

---

## 2. 网络结构总览

### 2.1 层定义

来自 `model.py` 第 44-50 行：

```python
number_f = 32  # 中间特征通道数

self.e_conv1 = CSDN_Tem(3, number_f)          # 3  → 32
self.e_conv2 = CSDN_Tem(number_f, number_f)   # 32 → 32
self.e_conv3 = CSDN_Tem(number_f, number_f)   # 32 → 32
self.e_conv4 = CSDN_Tem(number_f, number_f)   # 32 → 32
self.e_conv5 = CSDN_Tem(number_f*2, number_f) # 64 → 32  (cat了x3和x4)
self.e_conv6 = CSDN_Tem(number_f*2, number_f) # 64 → 32  (cat了x2和x5)
self.e_conv7 = CSDN_Tem(number_f*2, 3)        # 64 → 3   (cat了x1和x6)
```

### 2.2 前向传播流程图

```
输入图像 x [B, 3, H, W]
    │
    ▼
e_conv1 + ReLU ──→ x1 [B, 32, H, W]  ─────────────────────────┐
    │                                                            │
    ▼                                                            │
e_conv2 + ReLU ──→ x2 [B, 32, H, W]  ──────────────┐           │
    │                                                 │           │
    ▼                                                 │           │
e_conv3 + ReLU ──→ x3 [B, 32, H, W]  ───┐           │           │
    │                                     │           │           │
    ▼                                     │           │           │
e_conv4 + ReLU ──→ x4 [B, 32, H, W]     │           │           │
    │                                     │           │           │
    ▼                                     ▼           │           │
         cat(x3, x4) [B, 64, H, W]                   │           │
              │                                       │           │
              ▼                                       │           │
    e_conv5 + ReLU ──→ x5 [B, 32, H, W]             │           │
              │                                       ▼           │
              ▼                                                   │
         cat(x2, x5) [B, 64, H, W]                               │
              │                                                   │
              ▼                                                   │
    e_conv6 + ReLU ──→ x6 [B, 32, H, W]                         │
              │                                                   ▼
              ▼
         cat(x1, x6) [B, 64, H, W]
              │
              ▼
    e_conv7 + tanh ──→ x_r [B, 3, H, W]   ← 曲线参数图（值域 -1 到 1）
              │
              ▼
       enhance(x, x_r) ──→ 增强图像 [B, 3, H, W]
```

### 2.3 对应代码

```python
# 来自 model.py 第 65-83 行
def forward(self, x):
    if self.scale_factor == 1:
        x_down = x
    else:
        x_down = F.interpolate(x, scale_factor=1/self.scale_factor, mode='bilinear')

    # 编码阶段：逐层提取特征
    x1 = self.relu(self.e_conv1(x_down))   # 3  → 32
    x2 = self.relu(self.e_conv2(x1))       # 32 → 32
    x3 = self.relu(self.e_conv3(x2))       # 32 → 32
    x4 = self.relu(self.e_conv4(x3))       # 32 → 32

    # 解码阶段：通过 skip connection 融合多尺度特征
    x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))  # cat→64 → 32
    x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))  # cat→64 → 32
    x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1))) # cat→64 → 3

    # 用曲线参数增强原图
    if self.scale_factor != 1:
        x_r = self.upsample(x_r)
    enhance_image = self.enhance(x, x_r)
    return enhance_image, x_r
```

---

## 3. Skip Connection 的设计

### 3.1 为什么需要 Skip Connection

如果没有 skip connection，信息只能从 conv1 → conv7 单向流动。经过 7 层卷积后，浅层的**细粒度空间信息**（边缘、纹理）会逐渐丢失。

Skip connection 让深层可以直接访问浅层的特征：

```
x5 = conv5(cat(x3, x4))   ← conv5 同时看到 conv3 和 conv4 的特征
x6 = conv6(cat(x2, x5))   ← conv6 同时看到 conv2（浅层）和 x5（深层）的特征
x_r = conv7(cat(x1, x6))  ← conv7 同时看到 conv1（最浅层）和 x6 的特征
```

### 3.2 对称结构

连接模式是对称的，类似 U-Net 的编码器-解码器结构（但没有下采样/上采样）：

```
conv1 ─────────────────────────── conv7  (x1 + x6)
  │                                 ↑
conv2 ──────────────── conv6        │    (x2 + x5)
  │                      ↑         │
conv3 ────── conv5       │         │    (x3 + x4)
  │            ↑         │         │
conv4 ─────────┘         │         │
                         │         │
               x5 ───────┘         │
                                   │
                         x6 ───────┘
```

---

## 4. 曲线参数图 x_r

### 4.1 含义

`x_r` 是一个形状为 `[B, 3, H, W]` 的张量，经过 `tanh` 激活后值域为 **(-1, 1)**。

- 3 个通道分别对应 R、G、B 三个颜色通道的曲线参数
- 每个像素位置有独立的参数值，实现**逐像素自适应**增强
- 正值 → 提亮，负值 → 压暗

### 4.2 为什么用 tanh 而不是 sigmoid

- `tanh` 的值域是 (-1, 1)，允许双向调节（既能提亮也能压暗）
- `sigmoid` 的值域是 (0, 1)，只能单向调节
- 夜间图像中可能有局部已经足够亮的区域（如路灯、车灯），需要被压暗以避免过曝

---

## 5. 增强公式推导

### 5.1 基础公式

每一步增强的公式是：

\[
x_{n+1} = x_n + \alpha \cdot (x_n^2 - x_n)
\]

其中 $\alpha$ 是曲线参数（`x_r` 中的值），$x_n$ 是当前像素值（0 到 1 之间）。

### 5.2 数学直觉

把公式改写一下：

\[
x_{n+1} = x_n + \alpha \cdot x_n \cdot (x_n - 1)
\]

注意 $x_n \in [0, 1]$，所以 $x_n - 1 \leq 0$，因此 $x_n(x_n - 1) \leq 0$。

- 当 $\alpha > 0$ 时：$\alpha \cdot x_n(x_n - 1) < 0$，但原公式是 $\alpha(x_n^2 - x_n)$，即减去一个正数... 
  
让我们用具体数字理解：

**暗像素** $x = 0.2$，$\alpha = 0.5$：

\[
x' = 0.2 + 0.5 \times (0.04 - 0.2) = 0.2 + 0.5 \times (-0.16) = 0.2 - 0.08 = 0.12
\]

等等，这更暗了？让我们看看 $\alpha = -0.5$：

\[
x' = 0.2 + (-0.5) \times (0.04 - 0.2) = 0.2 - 0.5 \times (-0.16) = 0.2 + 0.08 = 0.28
\]

**原来是 $\alpha < 0$ 时提亮！** 因为 $x^2 - x < 0$（在 0 到 1 之间），负负得正。

### 5.3 增强效果总结

| $\alpha$ 的符号 | $x^2 - x$ 的符号 | 乘积的符号 | 效果 |
|----------|------------|----------|------|
| $\alpha > 0$ | 负（因为 $x < 1$） | 负 | **变暗** |
| $\alpha < 0$ | 负 | 正 | **变亮** |
| $\alpha = 0$ | - | 0 | 不变 |

### 5.4 非线性特性

增强量与像素值本身有关：$|x^2 - x|$ 在 $x = 0.5$ 时最大（= 0.25），在 $x = 0$ 和 $x = 1$ 时为 0。

这意味着：
- **极暗和极亮的像素调整幅度小**（保护已有的黑色和白色区域）
- **中间亮度的像素调整幅度大**（主要调节中间调）

这天然避免了过曝和欠曝。

### 5.5 迭代 8 次

代码中连续应用了 8 次增强公式：

```python
# 来自 model.py 第 52-63 行
def enhance(self, x, x_r):
    x = x + x_r * (torch.pow(x, 2) - x)       # 第 1 次
    x = x + x_r * (torch.pow(x, 2) - x)       # 第 2 次
    x = x + x_r * (torch.pow(x, 2) - x)       # 第 3 次
    enhance_image_1 = x + x_r * (torch.pow(x, 2) - x)  # 第 4 次
    x = enhance_image_1 + x_r * (torch.pow(enhance_image_1, 2) - enhance_image_1)  # 第 5 次
    x = x + x_r * (torch.pow(x, 2) - x)       # 第 6 次
    x = x + x_r * (torch.pow(x, 2) - x)       # 第 7 次
    enhance_image = x + x_r * (torch.pow(x, 2) - x)  # 第 8 次
    return enhance_image
```

为什么要 8 次？
- 单次调整幅度有限（受 $\alpha \in (-1,1)$ 和 $|x^2-x| \leq 0.25$ 约束）
- 多次迭代可以实现更大范围的亮度调整
- 论文实验表明 8 次是效果和计算量的最佳平衡点

---

## 6. scale_factor 参数

```python
if self.scale_factor == 1:
    x_down = x                    # 直接用原分辨率
else:
    x_down = F.interpolate(x, scale_factor=1/self.scale_factor, mode='bilinear')
```

当 `scale_factor > 1` 时，CNN 在降低分辨率的图像上计算曲线参数，然后上采样回原始分辨率再应用增强。这是一种**计算-质量权衡**：

| scale_factor | CNN 处理分辨率 | 计算量 | 效果 |
|-------------|--------------|--------|------|
| 1 | 原始分辨率 | 最大 | 最好 |
| 2 | 1/2 分辨率 | 1/4 | 略降 |
| 4 | 1/4 分辨率 | 1/16 | 可接受 |
| 12 | 1/12 分辨率 | 1/144 | 用于快速推理 |

本项目训练和推理都使用 `scale_factor=1`（全分辨率），因为 10K 参数的计算量已经足够小。

---

## 7. 参数量精确计算

```
e_conv1: CSDN_Tem(3, 32)   = 3×9 + 3×32        = 27 + 96     = 123
e_conv2: CSDN_Tem(32, 32)  = 32×9 + 32×32      = 288 + 1024  = 1,312
e_conv3: CSDN_Tem(32, 32)  = 同上                             = 1,312
e_conv4: CSDN_Tem(32, 32)  = 同上                             = 1,312
e_conv5: CSDN_Tem(64, 32)  = 64×9 + 64×32      = 576 + 2048  = 2,624
e_conv6: CSDN_Tem(64, 32)  = 同上                             = 2,624
e_conv7: CSDN_Tem(64, 3)   = 64×9 + 64×3       = 576 + 192   = 768
──────────────────────────────────────────────────────────────
总计（不含 bias）:                                             10,075
加上每层 bias（conv1~7 各有 depth 和 point 两层的 bias）:      ≈ 10,561
```

**10,561 个参数，模型文件仅 50KB。**

---

## 8. 本讲小结

| 要点 | 说明 |
|------|------|
| 网络结构 | 7 层 CSDN_Tem + 对称 skip connection |
| 输出 | 3 通道曲线参数图 x_r，值域 (-1, 1) |
| 增强公式 | $x' = x + \alpha(x^2 - x)$，迭代 8 次 |
| $\alpha < 0$ 提亮 | 因为 $x^2 - x < 0$，负负得正 |
| 参数总量 | 10,561 个 |

> **下一讲**：[05_自监督损失函数详解](./05_自监督损失函数详解.md) —— 没有标签也能训练的秘密

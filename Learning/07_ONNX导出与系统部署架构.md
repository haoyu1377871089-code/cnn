# 07 ONNX 导出与系统部署架构

本讲是全流程的最后一环：如何将训练好的 PyTorch 模型导出为 ONNX 格式，以及如何在 FMQL30TAI 芯片上构建完整的异构计算系统。

---

## 1. 什么是 ONNX

### 1.1 背景

不同的深度学习框架（PyTorch、TensorFlow、MXNet）各有自己的模型格式。而硬件厂商的推理引擎（如 Icraft、TensorRT、OpenVINO）通常只支持特定格式。

**ONNX（Open Neural Network Exchange）** 是一个开放的模型交换格式，充当了框架和硬件之间的"通用语言"：

```
PyTorch (.pth) ──→ ONNX (.onnx) ──→ Icraft (NPU 格式)
TensorFlow (.pb) ──→ ONNX (.onnx) ──→ TensorRT (GPU 格式)
                                  ──→ OpenVINO (Intel 格式)
```

### 1.2 ONNX 文件的内容

一个 ONNX 文件包含：
- **计算图**：每个算子（Conv、ReLU、Add 等）及其连接关系
- **权重数据**：每个算子的参数值（卷积核权重、偏置等）
- **元信息**：输入/输出名称、形状、数据类型

---

## 2. PyTorch 导出 ONNX

### 2.1 导出代码

```python
# 来自 train_fast.py 第 142-158 行
def export_onnx(ckpt_path, output_path, img_size=256, scale_factor=1):
    # 1. 加载训练好的模型
    net = model.enhance_net_nopool(scale_factor)
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    net.eval()           # 切换到推理模式（关闭 dropout 等）

    # 2. 创建一个虚拟输入（形状必须与实际推理输入一致）
    x = torch.randn(1, 3, img_size, img_size)

    # 3. 导出
    torch.onnx.export(
        net, x, output_path,
        input_names=["input"],
        output_names=["enhanced", "curve_params"],
        opset_version=11,
        dynamic_axes={
            "input":        {2: "height", 3: "width"},
            "enhanced":     {2: "height", 3: "width"},
            "curve_params": {2: "height", 3: "width"}
        },
    )
```

### 2.2 参数逐项解释

| 参数 | 值 | 含义 |
|------|-----|------|
| `net` | 训练好的模型 | 要导出的 PyTorch 模型（必须是 `eval()` 模式） |
| `x` | `torch.randn(1,3,256,256)` | 虚拟输入，用于**追踪**模型的计算图。PyTorch 会用这个输入跑一遍前向传播，记录所有操作 |
| `output_path` | `"zero_dce_pp.onnx"` | 输出文件路径 |
| `input_names` | `["input"]` | 为输入节点命名，方便推理时引用 |
| `output_names` | `["enhanced", "curve_params"]` | 为输出节点命名。模型有两个输出：增强图像和曲线参数 |
| `opset_version` | `11` | ONNX 算子集版本。版本越高支持的算子越多，但硬件可能不支持最新版本 |
| `dynamic_axes` | `{2: "height", 3: "width"}` | **关键**：声明第 2 和第 3 维（H 和 W）是动态的 |

### 2.3 dynamic_axes 详解

如果不设置 `dynamic_axes`，ONNX 模型会将输入形状固定为 `[1, 3, 256, 256]`，只能处理 256x256 的图像。

设置后，H 和 W 变成动态维度，模型可以接受**任意分辨率**的输入：

```
不设置 dynamic_axes: 固定输入 [1, 3, 256, 256] — 只能处理 256x256
设置 dynamic_axes:   动态输入 [1, 3, H, W]     — 可处理任意 HxW
```

这对部署很重要——NPU 上可能需要处理不同分辨率的摄像头输入。

### 2.4 导出原理：Tracing

`torch.onnx.export` 的工作方式是 **Tracing（追踪）**：

1. 将虚拟输入 `x` 送入模型
2. 记录前向传播过程中经过的每一个操作（Conv2d、ReLU、add、mul 等）
3. 将这些操作构建成一张静态计算图
4. 将计算图和权重一起序列化为 ONNX 文件

注意：Tracing 不能处理**数据依赖的控制流**（如 `if x.mean() > 0.5:`），但 Zero-DCE++ 中没有这种结构，所以没问题。

---

## 3. 导出产物

| 文件 | 大小 | 说明 |
|------|------|------|
| `zero_dce_pp.onnx` | **56 KB** | 包含计算图和所有权重 |

56 KB 的模型文件包含了：
- 10,561 个 float32 参数 = 10,561 × 4 bytes = ~41 KB
- 计算图结构 ≈ ~15 KB

作为对比：一张 JPEG 照片通常就有 50-500 KB。这个模型比一张照片还小。

---

## 4. ONNX 到 NPU 的部署路径

### 4.1 Icraft 工具链

Icraft 是复旦微电子为 FMQL30TAI 芯片提供的 AI 部署工具链，负责：

```
ONNX 模型 (.onnx)
      │
      ▼
┌─────────────────────┐
│  Icraft 编译器       │
│                     │
│  1. 图优化           │  ← 算子融合、常量折叠、死代码消除
│  2. 量化             │  ← FP32 → INT8，减少计算量和内存
│  3. 算子映射         │  ← 将 ONNX 算子映射到 NPU 指令
│  4. 内存分配         │  ← 为 NPU 的片上内存安排 tensor 存放位置
│  5. 指令生成         │  ← 生成 NPU 可执行的二进制指令
│                     │
└─────────────────────┘
      │
      ▼
NPU 可执行格式
      │
      ▼
在 30TAI 芯片上运行
```

### 4.2 INT8 量化

量化是将模型从 FP32（32位浮点）转为 INT8（8位整数）：

| 数据类型 | 位宽 | 范围 | 计算速度 |
|----------|------|------|---------|
| FP32 | 32 bit | ±3.4×10^38 | 基准 |
| INT8 | 8 bit | -128 ~ 127 | **4x 加速** |

量化的效果：
- 模型大小减小 4x（41 KB → ~10 KB）
- 推理速度提升 ~4x（NPU 的 8TOPS 算力针对 INT8 优化）
- 精度损失：通常 < 1% PSNR 下降

Zero-DCE++ 的 10K 参数全是卷积和逐元素操作，量化友好度高。

### 4.3 部署目录结构

参照官方 ModelZoo 的标准结构：

```
zero_dce_pp/
├── 1_script/           # 模型导出脚本
│   └── export.py       # PyTorch → ONNX
├── 2_compile/          # Icraft 编译配置
│   └── config/
│       └── BY/         # BUYI 后端配置
│           └── cfg.toml
├── 3_deploy/           # 上板运行
│   └── modelzoo/
│       └── zero_dce_pp/
│           ├── cfg/    # 运行配置 yaml
│           └── io/     # 输入输出数据
└── model/
    └── zero_dce_pp.onnx
```

---

## 5. 系统架构设计

### 5.1 异构计算分工

```
┌─────────────────────────────────────────────────────────────┐
│                    FMQL30TAI 芯片                            │
│                                                              │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────┐   │
│  │  FPGA    │    │    NPU       │    │      CPU         │   │
│  │  (PL)    │───>│  (ZG330)     │───>│     (PS)         │   │
│  │          │    │              │    │                   │   │
│  │ 图像预处理│    │ Zero-DCE++  │    │ 系统调度          │   │
│  │ - 缩放   │    │ INT8 推理    │    │ 视频 I/O          │   │
│  │ - 格式转换│    │ 8TOPS 算力   │    │ 结果显示          │   │
│  │ - 归一化  │    │             │    │ 后处理            │   │
│  └──────────┘    └──────────────┘    └──────────────────┘   │
│       ↑                                       │              │
│       │              AXI 总线                  │              │
│       └───────────────────────────────────────┘              │
│                         │                                    │
│                    ┌────┴────┐                               │
│                    │  DDR    │                               │
│                    │  内存   │                               │
│                    └─────────┘                               │
└─────────────────────────────────────────────────────────────┘
        ↑                                       │
    摄像头输入                              HDMI/屏幕输出
```

### 5.2 各单元职责

**FPGA (PL) — 图像预处理**

| 操作 | 说明 |
|------|------|
| 分辨率缩放 | 摄像头原始分辨率 → 模型输入分辨率（如 256x256） |
| 格式转换 | BGR → RGB（摄像头通常输出 BGR） |
| 归一化 | 像素值 [0, 255] → [0.0, 1.0]（或 INT8 量化值） |

用 FPGA 做这些操作的优势：硬件并行处理每个像素，延迟极低（<1ms），不占用 CPU 资源。

**NPU (ZG330) — AI 推理**

| 操作 | 说明 |
|------|------|
| Zero-DCE++ 前向推理 | 输入低光照图像 → 输出增强图像 |
| 量化精度 | INT8（8TOPS）或 BF16（4TFLOPS） |
| 预估延迟 | < 5 ms（256x256 @ INT8） |

**CPU (PS) — 系统调度**

| 操作 | 说明 |
|------|------|
| 视频捕获控制 | 控制摄像头采集 |
| 结果后处理 | 将 NPU 输出转回图像格式 |
| 显示输出 | 通过 HDMI 输出增强结果 |
| 系统调度 | 协调 FPGA、NPU、DDR 的数据流 |

### 5.3 数据流时序

```
时间 ──→

摄像头:  [采集帧1]─────[采集帧2]─────[采集帧3]─────
              │              │              │
FPGA:    ░░░[预处理1]░░░[预处理2]░░░[预处理3]░░░
                 │              │              │
NPU:     ░░░░░░[推理1]░░░░░[推理2]░░░░░[推理3]░░
                    │              │              │
CPU:     ░░░░░░░░░[显示1]░░░░░[显示2]░░░░░[显示3]

单帧总延迟: FPGA(<1ms) + NPU(<5ms) + CPU(<5ms) ≈ 10ms
```

通过**流水线并行**，三个单元可以同时处理不同帧：
- FPGA 预处理第 3 帧
- NPU 推理第 2 帧
- CPU 显示第 1 帧

吞吐量由最慢的环节决定（NPU ~5ms），因此系统帧率可达 **200 FPS**，远超实时需求。

---

## 6. 性能预期汇总

| 指标 | 数值 |
|------|------|
| 模型参数量 | 10,561 (10K) |
| 模型文件大小 (ONNX) | 56 KB |
| 量化后大小 (INT8) | ~14 KB |
| NPU 推理延迟 (256x256) | < 5 ms |
| 系统总延迟 | < 15 ms |
| 系统帧率 | 60+ FPS |

---

## 7. 速度基准测试

训练完成后自动运行的 benchmark 代码：

```python
# 来自 train_fast.py 第 118-139 行
def benchmark(ckpt_path, scale_factor=1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = model.enhance_net_nopool(scale_factor).to(device)
    net.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    net.eval()

    for W, H in [(256, 256), (512, 512), (640, 480)]:
        x = torch.randn(1, 3, H, W, device=device)
        with torch.no_grad():
            # 预热：前 5 次不计时（GPU 有 JIT 编译和缓存预热）
            for _ in range(5):
                net(x)
            if device.type == "cuda":
                torch.cuda.synchronize()       # 等待 GPU 完成所有操作

            # 正式测速：取 50 次的平均值
            t0 = time.time()
            N = 50
            for _ in range(N):
                net(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.time() - t0) / N * 1000

        print(f"  {W}x{H}: {ms:.1f} ms ({1000/ms:.0f} FPS)")
```

关键细节：
- `torch.no_grad()`：关闭梯度计算，减少内存和计算开销
- `torch.cuda.synchronize()`：GPU 操作是异步的，必须同步后才能准确计时
- 预热 5 次：排除 CUDA 首次运行的 JIT 编译开销

实测结果（RTX 3060 Laptop）：

```
256x256:  2.8 ms  (356 FPS)
512x512: 10.3 ms  (97 FPS)
640x480:  ~8 ms  (~125 FPS)
```

---

## 8. 完整流程回顾

从第 1 讲到第 7 讲，我们走过了完整的链路：

```
[01] 问题分析 → 旧方案失败，需要自监督轻量模型
         │
[02] 模型选型 → Zero-DCE++：10K 参数、自监督、NPU 友好
         │
[03] 核心技术 → 深度可分离卷积：参数压缩 7x
         │
[04] 网络架构 → 7 层 CSDN_Tem + skip connection + 曲线增强公式
         │
[05] 损失函数 → 4 个自监督损失：曝光、颜色、空间、平滑
         │
[06] 训练实践 → RAM 预缓存 + 256x256 + batch16 + 200 epoch → best.pth
         │
[07] 导出部署 → PyTorch → ONNX → Icraft → NPU (INT8) → 实时推理
```

---

## 9. 本讲小结

| 要点 | 说明 |
|------|------|
| ONNX | 跨框架模型交换的通用格式 |
| 导出方式 | `torch.onnx.export` + Tracing |
| dynamic_axes | 支持动态分辨率输入 |
| 部署路径 | ONNX → Icraft → INT8 量化 → NPU |
| 系统架构 | FPGA(预处理) + NPU(推理) + CPU(调度) |
| 性能预期 | 单帧 < 15ms，60+ FPS |

> **全部讲义完成。** 如需深入某个主题，可以回到对应讲义查阅。

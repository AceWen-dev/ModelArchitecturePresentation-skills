# ModelArchitecturePresentation-skills

一套面向深度学习科研人员与研究生的 **AI Agent Skills** 工具包：基于“**深度神经网络本质是张量空间上的分层复合函数**”这一第一性原理，将复杂的 PyTorch 模型代码自动拆解为**带精确维度追踪的形式化数学公式**，并通过代码驱动的正交矢量布局引擎直接渲染**顶会论文级（NeurIPS / ICLR / CVPR 风格）多尺度架构图（SVG / PDF / PNG / LaTeX TikZ）**以及**可点击交互式架构探索器（HTML）**。

---

## 核心能力与 Skill 组成

本仓库包含 3 个既可独立调用、也可串联协同的标准 Agent Skills（通过 [`.agents/skills.json`](./.agents/skills.json) 自动发现）：

| Skill 名称 | 目录路径 | 核心职责 |
| :--- | :--- | :--- |
| **`pytorch-to-math`** | [`skills/pytorch-to-math/`](./skills/pytorch-to-math/) | **代码 → 形式化数学描述**：结合静态 AST 解析与 PyTorch 动态 Forward Hook 素数维度探针（零显存开销、零维度幻觉），提取复合函数总览、符号维度表、三级模块公式与算法伪代码。 |
| **`paper-arch-figure`** | [`skills/paper-arch-figure/`](./skills/paper-arch-figure/) | **代码/公式想法 → 顶刊级三层无边框莫兰迪架构图**：内置精确莫兰迪三层配色（Tier-1 淡底宏观区 → Tier-2 纯白卡片 → Tier-3 无边框叶节点 + 柔和阴影）、0 交叉/0 斜线正交布线、无白边 3D 堆叠特征切片、Base64 真实计算缩略图嵌入、矢量尖帽数学排版与 5 步闭环 SOP；采用 **`Python SVG → 固定 @page HTML → Headless Chrome 真矢量 PDF → pdftoppm 220 DPI PNG`** 渲染管线。 |
| **`interactive-arch-explorer`** | [`skills/interactive-arch-explorer/`](./skills/interactive-arch-explorer/) | **交互式模型阅读工作台**：将多尺度架构图、每个模块的张量维度变换、数学公式、参数量表达式与对应 PyTorch `forward()` 代码片段打包为单文件交互式 `.html`。 |

---

## 快速体验与内置基准测试（Transformer & Mamba）

仓库在 [`examples/`](./examples/) 下内置了两个经典的现代序列模型完整测试样板：

1. **现代 Decoder Transformer（LLaMA-3 / Qwen 风格：RMSNorm + RoPE + GQA + SwiGLU）**
   - PyTorch 源码：[`examples/transformer/llama_transformer.py`](./examples/transformer/llama_transformer.py)
   - 形式化数学规约：[`examples/transformer/transformer_formal_math.md`](./examples/transformer/transformer_formal_math.md)
   - 多尺度架构 IR：[`examples/transformer/transformer.arch.json`](./examples/transformer/transformer.arch.json)
   - 论文级输出图：`examples/transformer/figures/transformer_arch.{svg,pdf,png,tex}`

2. **Mamba（Selective State Space Model / S6：双分支门控 + 因果深度卷积 + 输入依赖离散化扫描）**
   - PyTorch 源码：[`examples/mamba/mamba_ssm.py`](./examples/mamba/mamba_ssm.py)
   - 形式化数学规约：[`examples/mamba/mamba_formal_math.md`](./examples/mamba/mamba_formal_math.md)
   - 多尺度架构 IR：[`examples/mamba/mamba.arch.json`](./examples/mamba/mamba.arch.json)
   - 论文级输出图：`examples/mamba/figures/mamba_arch.{svg,pdf,png,tex}`

---

## 命令行工具直接运行示例

### 1. 追踪 PyTorch 模型结构与真实张量形状变化
```bash
python3 skills/pytorch-to-math/scripts/trace_pytorch.py examples/mamba/mamba_ssm.py \
  --class-name MambaLM \
  --init-kwargs '{"vocab_size": 1009, "dim": 64, "n_layers": 2, "d_state": 13, "d_conv": 4, "expand": 2, "dt_rank": 5}' \
  --inputs 'int:[2,11]:1009' \
  --symbols '{"2":"B", "11":"L", "64":"D", "128":"E", "256":"2E", "31":"R+2N", "5":"R", "13":"N", "14":"L+k-1", "1009":"V"}'
```

### 2. 校验 `ArchIR` 并生成三层无边框莫兰迪矢量图（SVG → Chrome PDF → pdftoppm PNG）
```bash
# 结构、对比度与学术命名边界校验
python3 skills/paper-arch-figure/scripts/validate_arch_ir.py examples/transformer/transformer.arch.json

# 渲染 SVG → Headless Chrome 真矢量 PDF → pdftoppm 220 DPI 预览 PNG
python3 skills/paper-arch-figure/scripts/render_paper_figure.py examples/transformer/transformer.arch.json \
  -o examples/transformer/figures/transformer_arch.svg --pdf --png --dpi 220
```

### 3. 构建交互式架构与公式对照 HTML
```bash
python3 skills/interactive-arch-explorer/scripts/build_explorer_html.py \
  examples/transformer/transformer.arch.json examples/mamba/mamba.arch.json \
  --sources examples/transformer/llama_transformer.py examples/mamba/mamba_ssm.py \
  -o examples/explorer/transformer_vs_mamba_explorer.html
```

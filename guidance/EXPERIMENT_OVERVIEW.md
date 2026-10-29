# 扩散模型测试时引导实验指南 (Test-Time Guidance of Diffusion Models)

本文档记录当前在云端 GPU (NVIDIA H100) 上运行的 4 组核心对照实验配置及实验结果解读方法。

---

## 1. 实验核心任务与目标

- **基础生成模型**：Stable Diffusion v1.5 (DDIM 采样器，50 步，CFG = 7.5)
- **引导目标奖励**：亮度控制（Luminance Reward，目标亮度 $y^* = 0.8$）
- **测试样本**：
  - 4 个提示词（Prompt）：`a photo of a horse`、`a photo of a cat`、`a photo of a dog`、`a photo of a car`
  - 每个提示词跑 4 个随机种子（Seeds: `0, 1, 2, 3`）
  - **每组实验生成 16 张完整高分辨率图**

---

## 2. 四组对比实验配置

| 序号 | 方法 (Method) | 核心原理 | 引导强度 ($\beta$) | 期望现象 / 核心结论 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **`none`** (无引导基线) | 标准 DDIM 采样，不加任何引导 | $\beta = 0$ | **对比基准**：展现 SD1.5 默认生成质量与自然亮度（通常偏暗或中性）。 |
| **2** | **`tweedie`** (精确 Tweedie) | 计算真实解析梯度 $\nabla_{x_t} r(\hat{x}_0)$，包含 U-Net 雅可比回传 | $\beta = 200$ | **核心算法**：平滑将图像推向高亮度目标，同时保持物体真实感与结构完整。 |
| **3** | **`tweedie_nounet`** (无 U-Net Tweedie) | 忽略 U-Net 的梯度链，将 $\hat{x}_0$ 视作简单代数近似 | $\beta = 20$ | **反面教材**：证明忽略网络梯度会导致严重的**“步长过冲”**与画面失真伪影。 |
| **4** | **`lidar`** (前瞻样本加权引导) | Lookahead 样本引导基准，利用一次性预生成的前瞻样本进行贝叶斯高斯核重加权 | $\beta = 200$ ($N=32$) | **SOTA 对比**：对比前瞻样本重加权非求导方法与 Tweedie 解析梯度的效果与算力开销。 |

---

## 3. 结果目录结构

实验跑完后，数据保存在 `outputs/`（并已同步到 GitHub `results` 分支）：

```text
outputs/
├── none_lum_b0_eta0/               # 实验 1 结果目录
├── tweedie_lum_b200_eta0/          # 实验 2 结果目录
├── tweedie_nounet_lum_b20_eta0/    # 实验 3 结果目录
├── lidar_lum_b200_eta0/            # 实验 4 结果目录
└── summary.csv                     # 4 个方法的自动汇总对比表
```

---

## 4. 输出结果怎么读？

每个实验目录下有四类核心文件：

### ① 最终生成图 (`.png`)
- 命名：`[prompt_slug]_s[seed].png`（如 `a_photo_of_a_horse_s0.png`）
- **怎么看**：直接肉眼对比 4 种方法生成的图像。
  - `none`：自然默认状态；
  - `tweedie`：画面明亮自然，主体未崩坏；
  - `tweedie_nounet`：画面过曝、边缘失真或出现诡异伪影。

### ② 采样演化胶片图 (`_traj.png`)
- 命名：`[prompt_slug]_s[seed]_traj.png`
- **怎么看**：这是一张**横向长条拼接图**，记录了采样每 5 步时预测的 $\hat{x}_0$。
  - 从左往右看可以看到图像如何从最初的噪声一步步演变成清晰物体的全过程；
  - 能清晰展示 `tweedie_nounet` 是在哪一步发生过冲突变的。

### ③ 逐条数据记录 (`results.jsonl`)
包含每张图的真实数值记录：
- `reward`：亮度得分（越接近 0.8 越好）；
- `time_s`：单张生成耗时（秒）；
- `nfe`：U-Net 调用次数（量化计算成本）。

### ④ 汇总评测表 (`summary.csv`)
通过运行 `eval.py` 生成的统计表格，包含：
- **Reward (mean ± std)**：亮度达标率与稳定性；
- **CLIP Score**：图文一致性（检测引导是否破坏了 Prompt 原意）；
- **HPSv2**：人类美学质量打分；
- **NFE / Time**：算力开销对比。

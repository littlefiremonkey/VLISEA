# VLISEA：SAR 多视图三维重建 / VLISEA: SAR Multi-view 3D Reconstruction

> **项目名称 / Project name**：VLISEA
> **功能描述 / Description**：SAR多视图三维重建 / SAR Multi-view 3D Reconstruction

## 典型输入与重建结果 / Representative Inputs & 3D Reconstruction Results

![典型输入图像与三维重建结果 / Representative input views and 3D reconstruction results](deep_vlisea/results/showcase.png)

**中文**：上排为三组典型输入图像（SAR-CAD 渲染的 Lamborghini、FEKO 仿真的 Burke、MSTAR 实测 T72），下排为对应的 VLISEA 三维重建点云（颜色表示重建能量）。单数据集完整三联图见 [Lamborghini](deep_vlisea/results/recon_sarcad_lamborghini.png)、[FEKO Burke](deep_vlisea/results/recon_feko_burke.png)、[MSTAR T72](deep_vlisea/results/recon_mstar_t72.png)，全部 8 组结果见 [overview_all.png](deep_vlisea/results/overview_all.png)。

**English**: Top row: three representative input views (SAR-CAD rendered Lamborghini, FEKO simulated Burke, and real MSTAR T72). Bottom row: the corresponding VLISEA 3D reconstruction point clouds (color indicates reconstruction energy). Full three-panel figures: [Lamborghini](deep_vlisea/results/recon_sarcad_lamborghini.png), [FEKO Burke](deep_vlisea/results/recon_feko_burke.png), and [MSTAR T72](deep_vlisea/results/recon_mstar_t72.png); all 8 datasets: [overview_all.png](deep_vlisea/results/overview_all.png).

### 全部 8 组数据集重建总览 / Overview of All 8 Datasets

![8 组数据集重建总览 / Overview of all 8 datasets](deep_vlisea/results/overview_all.png)

**中文**：上图展示 `imgs/renders` 全部 8 组数据集的 VLISEA 三维重建点云总览（SAR-CAD 渲染 4 组、FEKO/RaySAR 仿真 3 组、MSTAR 实测 1 组）。

**English**: The figure above shows the VLISEA 3D reconstruction overview for all 8 datasets under `imgs/renders` (4 SAR-CAD renders, 3 FEKO/RaySAR simulations, and 1 MSTAR real dataset).

**中文简介**：VLISEA 是一个面向 SAR 多视图三维重建的研究与工程平台，基于多视角 SAR 图像的能量掩膜累积与剥离实现目标三维重建。项目包含当前主方法 VLISEA（training-free 物理核心 + 在线八叉树细化）、原始对比方法 ISEA（MATLAB 体素划分与 PSO 精化实现）、MATLAB 统一可视化 GUI，以及本地全数据集评估脚本。

**English**: VLISEA is a research and engineering platform for **SAR multi-view 3D reconstruction**. It reconstructs 3D target points by accumulating and peeling energy masks across multi-view SAR images. The repository includes the main method **VLISEA** (training-free physics core with online octree refinement), the original baseline **ISEA** (MATLAB voxel-partition and PSO-refined implementations), a unified MATLAB GUI, and a local full-dataset evaluation script.

项目组成 / Project components:

- **VLISEA（主方法 / Main method）**：training-free 物理核心 + 在线八叉树细化（Python，`deep_vlisea/`）。
  Training-free physics core with online octree refinement (Python, `deep_vlisea/`).
- **ISEA（原始对比方法 / Original baseline）**：MATLAB 实现，包含体素划分版本 `vlisea_reconstruct.m` 与 PSO 精化版本 `pso_vlisea.m`。
  MATLAB implementations, including the voxel-partition version `vlisea_reconstruct.m` and the PSO-refined version `pso_vlisea.m`.
- **MATLAB 统一可视化 GUI / Unified MATLAB GUI**：`pso_vlisea_gui.m`，可切换 VLISEA 与 ISEA，支持仿真/真实数据、剩余能量/掩膜查看、STL 叠加对比。
  `pso_vlisea_gui.m` switches between VLISEA and ISEA, supports simulated/real data, residual energy/mask inspection, and STL overlay comparison.
- **本地全数据集评估脚本 / Local full-dataset evaluation script**：`deep_vlisea/eval_imgs.py`，对 `imgs/renders` 下全部数据重新重建并生成点云、指标与图像。
  Reconstructs all datasets under `imgs/renders` and generates point clouds, metrics, and figures.

> 引用方式与参考文献链接见 [REFERENCES.md](REFERENCES.md)；仓库引用元数据见 [CITATION.cff](CITATION.cff)。
> For citation formats and reference links, see [REFERENCES.md](REFERENCES.md); repository citation metadata is in [CITATION.cff](CITATION.cff).

---

## 1. 方法原理 / Method Principle

### 1.1 SAR 成像几何与 IPP 斜距投影 / SAR Imaging Geometry and IPP Slant-Range Projection

**中文**：设目标世界坐标为 `P_w = [x, y, z]^T`，成像参数为入射角 `θ`、斜视角 `φ`、航迹角 `α`、平台高度 `H`、距离/方位分辨率 `ρr / ρa`、采样点数 `Nr / Na`。IPP 投影模型（源自 SAR-GS [2]）为：

**English**: Let the target world coordinate be `P_w = [x, y, z]^T`, with incidence angle `θ`, squint angle `φ`, track angle `α`, platform altitude `H`, range/azimuth resolutions `ρr / ρa`, and sample counts `Nr / Na`. The IPP projection model (from SAR-GS [2]) is:

```
β        = arcsin(sinθ · cosφ)                       有效入射角 / effective incidence angle
Rc       = H / cosβ                                  参考斜距 / reference slant range
P_radar  = [H·tanβ·sinα, -H·tanβ·cosα, H]^T          雷达位置 / radar position
R        = [[cosα, sinα, 0],
            [cosβ·sinα, -cosβ·cosα, -sinβ],
            [-sinβ·sinα, sinβ·cosα, -cosβ]]
M        = [R | -R·P_radar]                          (3×4) 仿射矩阵 / affine matrix
P_r      = M · [P_w; 1] = [Xr, Yr, Zr]^T             雷达坐标系坐标 / radar-frame coordinates
r        = sqrt(Yr² + Zr²) / ρr + Nr/2 - Rc/ρr       距离向像素（1-based）/ range pixel
c        = Xr / ρa + Na/2                            方位向像素（1-based）/ azimuth pixel
```

MATLAB 实现 / MATLAB implementation：[sar_world_to_pixel.m](sar_world_to_pixel.m)。Python 实现 / Python implementation：[geometry.py](deep_vlisea/dvl/geometry.py)（`Camera`、`project_points_np`、`project_points_shared`、可微 `sample_single_map` / differentiable sampling）。图像内部统一采用 MATLAB 约定 `[Na, Nr]`（行 = 方位向 `c`，列 = 距离向 `r`）。
Images internally follow the MATLAB convention `[Na, Nr]` (rows = azimuth `c`, columns = range `r`).

### 1.2 能量掩膜与体素能量模型 / Energy Mask and Voxel Energy Model

**中文**：对每个视角图像归一化后生成能量掩膜 `mask_k = (img_k > τ)`，定义三维点/体素 `P` 的多视角能量：

**English**: After normalizing each view image, an energy mask `mask_k = (img_k > τ)` is generated. The multi-view energy of a 3D point/voxel `P` is defined as:

```
E(P) = Σ_k  mask_k(proj_k(P)) · img_k(proj_k(P))
```

**中文**：物理含义：真实目标表面点在各视角的投影都应落在高能量像素上；选中一个三维点/体素后，将其在各视角的投影覆盖区域从掩膜中擦除（能量剥离），再继续搜索剩余能量最大值，直至剩余能量低于初始总能量的指定比例。这样无需特征点提取与匹配，即可从多视角 SAR 图像中恢复三维散射点分布。

**English**: Physical intuition: a true target surface point should project onto high-energy pixels in every view. After a 3D point/voxel is selected, its projected footprint is erased from the masks in all views (energy peeling), and the search continues for the maximum residual energy until the residual energy falls below a specified ratio of the initial total energy. This recovers the 3D scattering-point distribution from multi-view SAR images without feature extraction or matching.

### 1.3 三种实现 / Three Implementations

| 方法 / Method | 核心流程 / Core Procedure | 代码 / Code |
| --- | --- | --- |
| **ISEA（体素划分实现）/ ISEA (voxel-partition)** | **中文**：Phase A 粗体素网格 → 逐轮 8 等分细化，任一视角命中即保留（OR）；Phase B 反复统计各视角投票 `vote ≥ ceil(V/2)` 的体素，取能量最大者加入结果并擦除其投影掩膜（AND）。<br>**English**: Phase A refines a coarse voxel grid by 8-way splitting and keeps a voxel if any view hits it (OR). Phase B repeatedly selects voxels with `vote ≥ ceil(V/2)` and maximum energy, appends them to the result, and erases their projected masks (AND). | [vlisea_reconstruct.m](vlisea_reconstruct.m) |
| **ISEA（PSO 精化实现，原始对比方法）/ ISEA (PSO-refined, original baseline)** | **中文**：粗网格预计算各视角投影与能量，并维护"像素 → 网格点"反向索引以增量更新；每轮取能量最高的若干网格点作为 PSO 粒子初值，以 `E(P)` 为适应度精化，得到全局最优位置后擦除其投影掩膜，循环至剩余能量低于阈值。<br>**English**: A coarse grid precomputes per-view projections and energies, with a pixel-to-grid reverse index for incremental updates. Each round initializes PSO particles from the highest-energy grid points, refines them with `E(P)` as fitness, and erases the projected mask of the global best until residual energy drops below the threshold. | [pso_vlisea.m](pso_vlisea.m) |
| **VLISEA（主方法）/ VLISEA (main method)** | **中文**：① 域无关预处理：中值背景扣除 + 99.9 分位归一化 + MAD 自适应阈值；② 自动场景范围：粗网格反投影能量筛选活跃体素并收紧边界；③ 粗网格能量剥离：候选点投影到各视角最近像素，CSR 反向索引增量维护候选能量，逐点 argmax + 立方体 footprint 擦除；④ 在线八叉树细化：每选中一个粗网格点，在其粗体素内基于当前剩余掩膜做 N 轮 2×2×2 细分，仅当子体素能量提升超过 `octree_min_gain` 才移动。<br>**English**: (1) Domain-agnostic preprocessing: median background subtraction + 99.9-percentile normalization + MAD adaptive threshold; (2) automatic scene bounds: coarse-grid backprojection energy selects active voxels and tightens bounds; (3) coarse-grid energy peeling: candidates project to nearest pixels per view, CSR reverse indexing updates candidate energies incrementally, argmax selection with cubic footprint erasure; (4) online octree refinement: for each selected coarse point, perform N rounds of 2×2×2 subdivision inside its coarse voxel on the current residual masks, accepting a child only if its energy gain exceeds `octree_min_gain`. | [isea_core.py](deep_vlisea/dvl/isea_core.py)、[gui_bridge.py](deep_vlisea/gui_bridge.py) |

**中文**：三种方法共享同一套投影几何与能量剥离思想，对应主论文 [1] 的体素化最大序列图像能量累积框架；ISEA 的 PSO 精化实现额外使用粒子群优化 [4]；VLISEA 为面向真实数据的无训练工程实现（自适应预处理、自动范围、八叉树细化）。

**English**: All three methods share the same projection geometry and energy-peeling idea, corresponding to the voxel-based maximum sequence image energy accumulation framework in the primary paper [1]. The PSO-refined ISEA implementation additionally uses particle swarm optimization [4]. VLISEA is a training-free engineering implementation for real data (adaptive preprocessing, automatic bounds, and octree refinement).

---

## 2. 目录结构 / Repository Structure

```
.
├── README.md                    # 项目说明（中英文）/ Project description (bilingual)
├── REFERENCES.md                # 参考文献链接与引用格式 / References and citation formats
├── CITATION.cff                 # GitHub 引用元数据 / GitHub citation metadata
├── LICENSE                      # MIT 许可证 / MIT license
├── requirements.txt             # Python 依赖 / Python dependencies
├── .gitignore
│
├── sar_world_to_pixel.m         # IPP 斜距投影 / IPP slant-range projection
├── load_sar_images.m            # SAR 图像加载与参数解析 / SAR image loading and parsing
├── vlisea_reconstruct.m         # ISEA 体素划分重建（MATLAB）/ ISEA voxel-partition reconstruction
├── pso_vlisea.m                 # ISEA PSO 精化重建（MATLAB）/ ISEA PSO-refined reconstruction
├── pso_vlisea_gui.m             # MATLAB 统一可视化平台 / Unified MATLAB GUI
│
├── imgs/renders/                # 输入数据（8 组多视角 SAR 图像）/ Input data (8 multi-view sets)
│   ├── SAR-CAD_lamborgini/      # SAR-CAD 渲染，31 视角，0.03 m
│   ├── SAR-CAD_T72/             # SAR-CAD 渲染，44 视角，0.05 m
│   ├── SAR-CAD_Burke/           # SAR-CAD 渲染，24 视角，0.05 m
│   ├── SAR-CAD_摩托车/           # SAR-CAD 渲染，28 视角，0.02 m
│   ├── FEKO_Burke/              # FEKO 仿真，24 视角，0.10 m
│   ├── FEKO_Ticon/              # FEKO 仿真，24 视角，0.10 m
│   ├── RaySAR_T72/              # RaySAR 仿真，24 视角，0.20 m
│   └── Mstar_T72/               # MSTAR 实测，45 视角，0.30 m
│
├── deep_vlisea/                 # VLISEA Python 核心与评估 / VLISEA Python core and evaluation
│   ├── dvl/
│   │   ├── geometry.py          # 相机模型、投影、可微采样 / Camera, projection, differentiable sampling
│   │   ├── isea_core.py         # 预处理/自动范围/能量剥离/八叉树 / Preprocess, bounds, peeling, octree
│   │   ├── real_data.py         # 真实数据加载 / Real data loading
│   │   ├── eval_utils.py        # 数据集配置、参考点云、指标 / Dataset config, references, metrics
│   │   └── plot_utils.py        # 3D 等比例坐标与点云保存 / Equal-aspect 3D axes and point-cloud saving
│   ├── gui_bridge.py            # MATLAB GUI ↔ Python 桥接 / MATLAB GUI ↔ Python bridge
│   ├── eval_imgs.py             # 本地 imgs 全数据集评估 / Local imgs full-dataset evaluation
│   ├── eval_generalization.py   # 跨来源泛化评估（外部路径）/ Cross-source evaluation (external paths)
│   └── results/                 # 重新运行生成的结果 / Generated results
│
├── Result_Saved/                # MATLAB 结果保存目录（当前为空）/ MATLAB result directory (empty)
└── VLISEA_old/                  # 早期版本历史代码 / Legacy early-version code
```

---

## 3. 环境与安装 / Environment and Installation

### 3.1 MATLAB 端 / MATLAB

**中文**：MATLAB R2023b 或更高版本（GUI 使用 `uifigure` / `uigridlayout`）；无需额外工具箱（STL 读取使用 MATLAB 自带 `stlread`）。

**English**: MATLAB R2023b or later (the GUI uses `uifigure` / `uigridlayout`); no extra toolboxes are required (`stlread` is built in).

### 3.2 Python 端 / Python

```bash
pip install -r requirements.txt
```

**中文**：开发环境为 Python 3.13、PyTorch 2.7.1+cu126、NumPy 2.4.6、SciPy 1.17.1、Matplotlib，支持 CUDA GPU 加速，无 GPU 时自动回退 CPU。

**English**: Developed with Python 3.13, PyTorch 2.7.1+cu126, NumPy 2.4.6, SciPy 1.17.1, and Matplotlib. CUDA GPUs are supported, with automatic fallback to CPU.

**中文**：MATLAB GUI 调用 Python 时按以下顺序查找解释器：① 环境变量 `VLISEA_PYTHON`（推荐显式设置）；② `E:\users\anaconda\envs\msplat\python.exe`（开发机默认）；③ 系统 `python`。

**English**: When the MATLAB GUI invokes Python, it searches for the interpreter in this order: (1) environment variable `VLISEA_PYTHON` (recommended); (2) `E:\users\anaconda\envs\msplat\python.exe` (developer machine default); (3) system `python`.

### 3.3 评估参考数据（可选）/ Reference Data for Evaluation (Optional)

**中文**：`eval_imgs.py` 的指标计算需要外部参考几何：CAD 表面采样来自 `SAR-CAD` 工程（默认 `C:\Users\刘\Desktop\SAR-CAD`，可用环境变量 `VLISEA_SARCAD_ROOT` 覆盖）；SAR-GS 高斯真值点云来自 `sar_gs_261208\data`（默认见 `dvl/eval_utils.py`，可用 `VLISEA_SARGS_DATA` 覆盖）。若仅运行重建、不做参考指标评测，可不配置这些路径；`eval_imgs.py` 会自动跳过缺失的数据目录，MSTAR 实测数据无三维参考时只报告重建统计量。

**English**: Metric computation in `eval_imgs.py` requires external reference geometry: CAD surface samples come from the `SAR-CAD` project (default `C:\Users\刘\Desktop\SAR-CAD`, overridable via `VLISEA_SARCAD_ROOT`); SAR-GS Gaussian ground-truth point clouds come from `sar_gs_261208\data` (default in `dvl/eval_utils.py`, overridable via `VLISEA_SARGS_DATA`). If you only run reconstruction without reference metrics, these paths are optional; `eval_imgs.py` skips missing dataset folders and reports reconstruction statistics only for the MSTAR real data (no 3D reference).

---

## 4. 快速开始 / Quick Start

### 4.1 MATLAB 统一 GUI / Unified MATLAB GUI

```matlab
cd('项目根目录 / project root');
pso_vlisea_gui
```

**中文**：

- **仿真实验**：选择点阵样式、视角数、入射角/航迹角、高度、分辨率与图像尺寸，点击"运行重建"。
- **真实数据**：选择 `imgs/renders/<数据集>` 文件夹，自动解析文件名参数并估计搜索范围，可手动修改范围与参数。
- **重建方法**：`VLISEA（物理核心+八叉树）`（调用 Python 桥接）或 `ISEA（原始对比方法）`（MATLAB）。
- 重建后可在"3D 点云"与"视角对比（剩余能量）"页查看结果，并导入 STL 模型进行位姿对比。

**English**:

- **Simulation**: choose the point pattern, number of views, incidence/track angles, altitude, resolution, and image size, then click "Run Reconstruction".
- **Real data**: select an `imgs/renders/<dataset>` folder; imaging parameters are parsed from filenames and search bounds are estimated automatically, with manual overrides allowed.
- **Method**: `VLISEA (physics core + octree)` (via Python bridge) or `ISEA (original baseline)` (MATLAB).
- After reconstruction, inspect results in the "3D Point Cloud" and "View Comparison (Residual Energy)" tabs, and load an STL model for pose comparison.

### 4.2 Python 命令行（单数据集）/ Python CLI (Single Dataset)

**中文**：`gui_bridge.py` 接收 MATLAB 风格的 `.mat` 输入（`images_stack`、`inc`、`trk`、`az`、`alt`、`rr`、`ar`、`azimuth_samples`、`range_samples`）。

**English**: `gui_bridge.py` accepts MATLAB-style `.mat` inputs (`images_stack`, `inc`, `trk`, `az`, `alt`, `rr`, `ar`, `azimuth_samples`, `range_samples`).

```bash
# 估计场景范围 / Estimate scene bounds
python deep_vlisea/gui_bridge.py input.mat bounds.mat --action bounds

# 重建（VLISEA 物理核心 + 1 轮八叉树细化）/ Reconstruct (VLISEA physics core + 1 octree level)
python deep_vlisea/gui_bridge.py input.mat output.mat --action reconstruct \
  --threshold_ratio 0.05 --stop_energy_ratio 0.05 --energy_floor_ratio 0.10 \
  --min_voxel_size 0.2 --max_points 6000 --octree_levels 1
```

### 4.3 全数据集评估与结果生成 / Full-Dataset Evaluation

```bash
python deep_vlisea/eval_imgs.py --out_dir deep_vlisea/results --device cuda
```

**中文**：脚本会遍历 `imgs/renders` 下全部数据集，输出：`pts_<dataset>.mat`（重建点云 `pts` 与能量 `eng`，可在 MATLAB 中加载）、`recon_<dataset>.png`（单数据集三联图：能量着色点云 / 参考叠加 / 输入视角示例）、`overview_all.png`（8 个数据集总览）、`bars_cad.png` 与 `bars_sargs.png`（两类参考数据集的指标柱状图）、`metrics.csv` 与 `metrics.json`（完整指标与参数记录）。

**English**: The script traverses all datasets under `imgs/renders` and outputs: `pts_<dataset>.mat` (reconstructed points `pts` and energies `eng`, loadable in MATLAB), `recon_<dataset>.png` (three-panel figure: energy-colored point cloud / reference overlay / sample input view), `overview_all.png` (overview of all 8 datasets), `bars_cad.png` and `bars_sargs.png` (metric bar charts for the two reference groups), and `metrics.csv` / `metrics.json` (complete metrics and parameters).

---

## 5. 输入数据格式 / Input Data Format

**中文**：`imgs/renders/<数据集>/` 下为同一目标的多视角 SAR 图像，文件名包含成像参数，支持两种格式（`load_sar_images.m` 与 `dvl/real_data.py` 解析规则一致）：

1. **SAR-CAD renders 格式**：`<prefix>_inc{θ}_trk{α}_az{φ}_{W}x{H}_{res}m_cos{p}.png`。其中 `W=Nr`、`H=Na`、`res` 同时作为距离/方位分辨率，高度默认 `10000 m`；文件名中 `n` 前缀表示负数（如 `n30 = -30`）。PNG 原始形状为 `[Nr, Na]`，读取时转置为 `[Na, Nr]`，并扣除固定地面背景。
2. **Legacy 格式**：`inc_{θ}-track_{α}-height_{H}-squint_{φ}-rr_{ρr}-ar_{ρa}.png`，用于 `Mstar_T72` 等旧数据，读取时扣除中位数背景。

**English**: Each `imgs/renders/<dataset>/` folder contains multi-view SAR images of one target, with imaging parameters encoded in filenames. Two formats are supported (identical parsing rules in `load_sar_images.m` and `dvl/real_data.py`):

1. **SAR-CAD renders format**: `<prefix>_inc{θ}_trk{α}_az{φ}_{W}x{H}_{res}m_cos{p}.png`, where `W=Nr`, `H=Na`, `res` serves as both range and azimuth resolution, and altitude defaults to `10000 m`. An `n` prefix denotes a negative value (e.g., `n30 = -30`). The raw PNG shape is `[Nr, Na]`; it is transposed to `[Na, Nr]` on loading, with a fixed ground background removed.
2. **Legacy format**: `inc_{θ}-track_{α}-height_{H}-squint_{φ}-rr_{ρr}-ar_{ρa}.png`, used by legacy data such as `Mstar_T72`; the median background is removed on loading.

---

## 6. 结果 / Results

**中文**：以下为 `eval_imgs.py` 在 `imgs/renders` 全部 8 个数据集上的最新运行结果（RTX 4060 Laptop GPU，`octree_levels=1`，`stop_energy_ratio=0.05`，`energy_floor_ratio=0.10`，`max_points=6000`）。

**English**: Latest results of `eval_imgs.py` on all 8 datasets under `imgs/renders` (RTX 4060 Laptop GPU, `octree_levels=1`, `stop_energy_ratio=0.05`, `energy_floor_ratio=0.10`, `max_points=6000`).

| 数据集 Dataset | 来源 Source | 视角 Views | 图像/分辨率 Image/Res | 点数 Points | 耗时(s) Time | 残余能量 Residual | Chamfer(m)↓ | Coverage@0.20↑ | Quality↑ | bbox IoU |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SAR-CAD Lamborghini | CAD 参考 / CAD ref | 31 | 256×256 / 0.03 m | 4665 | 7.46 | 0.051 | 0.210 | 0.905 | 0.627 | 0.733 |
| SAR-CAD T72 | CAD 参考 / CAD ref | 44 | 300×300 / 0.05 m | 2476 | 6.75 | 0.076 | 0.246 | 0.809 | 0.660 | 0.836 |
| SAR-CAD Burke | CAD 参考 / CAD ref | 24 | 300×300 / 0.05 m | 2027 | 3.05 | 0.071 | 0.248 | 0.841 | 0.608 | 0.849 |
| SAR-CAD Motorcycle | CAD 参考 / CAD ref | 28 | 500×500 / 0.02 m | 1193 | 1.71 | 0.085 | 0.109 | 1.000 | 0.863 | 0.642 |
| FEKO Burke | SAR-GS 真值 / SAR-GS GT | 24 | 301×301 / 0.10 m | 1869 | 2.70 | 0.227 | 0.208 | 0.606 | 0.815 | — |
| FEKO Ticon | SAR-GS 真值 / SAR-GS GT | 24 | 301×301 / 0.10 m | 1909 | 2.62 | 0.225 | 0.199 | 0.578 | 0.800 | — |
| RaySAR T72 | SAR-GS 真值 / SAR-GS GT | 24 | 124×124 / 0.20 m | 384 | 0.90 | 0.074 | 0.210 | 0.292 | 0.611 | — |
| MSTAR T72 (real) | 实测，无 3D 参考 / Real, no 3D ref | 45 | 128×128 / 0.30 m | 402 | 2.03 | 0.518 | — | — | — | — |

**中文说明**：

- CAD 参考组 `Quality` = `Inlier@0.10`（重建点到 CAD 表面距离 ≤ 0.10 m 的比例），`Chamfer` = `recon2cad_mean + cad2recon_mean`，`Coverage@0.20` = CAD 被重建点覆盖（≤ 0.20 m）的比例。
- SAR-GS 真值组 `Quality` = `F1@0.25`，`Chamfer` = `Chamfer-L1`，`Coverage@0.20` = 参考点被重建点覆盖（≤ 0.20 m）的比例。
- 耗时 = 自动范围估计 + 物理重建（GPU）；残余能量比 = 剩余掩膜能量 / 初始掩膜能量。
- MSTAR 实测数据无三维真值，仅报告重建统计量。

**English notes**:

- For CAD references, `Quality` = `Inlier@0.10` (fraction of reconstructed points within 0.10 m of the CAD surface), `Chamfer` = `recon2cad_mean + cad2recon_mean`, and `Coverage@0.20` = fraction of CAD surface covered by reconstructed points (≤ 0.20 m).
- For SAR-GS ground truth, `Quality` = `F1@0.25`, `Chamfer` = `Chamfer-L1`, and `Coverage@0.20` = fraction of reference points covered by reconstructed points (≤ 0.20 m).
- Time = automatic bounds estimation + physics reconstruction (GPU); residual energy ratio = residual mask energy / initial mask energy.
- MSTAR real data has no 3D ground truth, so only reconstruction statistics are reported.

结果文件 / Result files:

- 总览图 / Overview: [overview_all.png](deep_vlisea/results/overview_all.png)

  ![8 组数据集重建总览 / Overview of all 8 datasets](deep_vlisea/results/overview_all.png)

- 指标柱状图 / Metric bars: [bars_cad.png](deep_vlisea/results/bars_cad.png)、[bars_sargs.png](deep_vlisea/results/bars_sargs.png)
- 指标表 / Metric tables: [metrics.csv](deep_vlisea/results/metrics.csv)、[metrics.json](deep_vlisea/results/metrics.json)
- 单数据集图 / Per-dataset figures: `deep_vlisea/results/recon_*.png`
- 点云 / Point clouds: `deep_vlisea/results/pts_*.mat`

---

## 7. 参考文献与引用方式 / References and Citation

**中文**：完整引用格式、BibTeX 与代码对应位置见 [REFERENCES.md](REFERENCES.md)。核心引用如下：

**English**: Full citation formats, BibTeX entries, and code mappings are provided in [REFERENCES.md](REFERENCES.md). Key references:

1. **主方法论文 / Primary method paper（优先引用 / preferred citation）**
   Y. Liu, X. Leng, X. Xu, J. Li, and K. Ji, "3-D Reconstruction of Ship Targets With Complex Motion by Single-Channel Synthetic Aperture Radar," *IEEE Transactions on Geoscience and Remote Sensing*, vol. 64, Art. no. 5207416, 2026.
   链接 / Link: <https://doi.org/10.1109/TGRS.2026.3691997>
2. **SAR-GS（IPP 投影模型与渲染数据 / IPP projection model and rendered data）**
   A. Li, Z. Lei, J. Wei, and F. Xu, "SAR-GS: Gaussian Splatting based SAR Images Rendering and Target Reconstruction," *arXiv:2506.21633*, 2025.
   链接 / Link: <https://arxiv.org/abs/2506.21633>
3. **MSTAR 数据集 / MSTAR dataset**
   T. D. Ross, S. W. Worrell, V. J. Velten, J. C. Mossing, and M. L. Bryant, "Standard SAR ATR evaluation experiments using the MSTAR public release data set," *Proc. SPIE*, vol. 3370, pp. 566–573, 1998.
   链接 / Link: <https://doi.org/10.1117/12.321859>
4. **粒子群优化 / Particle swarm optimization**
   J. Kennedy and R. Eberhart, "Particle swarm optimization," *Proc. IEEE ICNN*, vol. 4, pp. 1942–1948, 1995.
   链接 / Link: <https://doi.org/10.1109/ICNN.1995.488968>

**中文引用方式**：若在论文中引用本工作，请使用 [1] 的 IEEE 或 BibTeX 格式（见 [REFERENCES.md](REFERENCES.md)）；GitHub 仓库页面的 "Cite this repository" 会读取 [CITATION.cff](CITATION.cff) 自动生成引用。若使用 IPP 投影实现或 FEKO/RaySAR 真值数据，请同时引用 [2]；使用 MSTAR 数据请引用 [3]；使用 ISEA 的 PSO 精化实现请引用 [4]。

**English citation guidance**: When citing this work in a paper, use the IEEE or BibTeX format of [1] (see [REFERENCES.md](REFERENCES.md)). GitHub's "Cite this repository" reads [CITATION.cff](CITATION.cff) to generate citations automatically. Cite [2] as well if you use the IPP projection implementation or FEKO/RaySAR ground-truth data; cite [3] for MSTAR data; and cite [4] if you use the PSO-refined ISEA implementation.

> **中文**：参考论文 PDF 仅保留在本地，不随仓库分发（`.gitignore` 已忽略 `*.pdf`）。
> **English**: The reference paper PDF is kept locally only and is not redistributed with the repository (`*.pdf` is ignored by `.gitignore`).

---

## 8. 许可证 / License

**中文**：本项目采用 [MIT License](LICENSE)。

**English**: This project is licensed under the [MIT License](LICENSE).

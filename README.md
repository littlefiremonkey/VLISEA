# VLISEA：多视角 SAR 目标三维重建统一平台

基于多视角 SAR 图像的能量掩膜累积与剥离（Voxel-based Maximum Sequence Image Energy Accumulation, VLISEA / ISEA）实现目标三维重建。项目包含：

- **原始 VLISEA 体素重建**（MATLAB，`vlisea_reconstruct.m`）
- **PSO-VLISEA**（MATLAB，粗网格初筛 + 粒子群精化 + 掩膜剥离，`pso_vlisea.m`）
- **最新 training-free 物理核心**（Python，自适应预处理 + 自动场景范围 + 粗网格能量剥离 + 在线八叉树细化，`deep_vlisea/`）
- **MATLAB 统一可视化 GUI**（`pso_vlisea_gui.m`，可切换最新物理核心与原始 PSO-VLISEA，支持仿真/真实数据、剩余能量/掩膜查看、STL 叠加对比）
- **本地全数据集评估脚本**（`deep_vlisea/eval_imgs.py`，对 `imgs/renders` 下全部数据重新重建并生成点云、指标与图像）

> 引用方式与参考文献链接见 [REFERENCES.md](REFERENCES.md)；仓库引用元数据见 [CITATION.cff](CITATION.cff)。

---

## 1. 方法原理

### 1.1 SAR 成像几何与 IPP 斜距投影

设目标世界坐标为 `P_w = [x, y, z]^T`，成像参数为入射角 `θ`、斜视角 `φ`、航迹角 `α`、平台高度 `H`、距离/方位分辨率 `ρr / ρa`、采样点数 `Nr / Na`。IPP 投影模型（源自 SAR-GS [2]）为：

```
β        = arcsin(sinθ · cosφ)                       有效入射角
Rc       = H / cosβ                                  参考斜距
P_radar  = [H·tanβ·sinα, -H·tanβ·cosα, H]^T          雷达位置
R        = [[cosα, sinα, 0],
            [cosβ·sinα, -cosβ·cosα, -sinβ],
            [-sinβ·sinα, sinβ·cosα, -cosβ]]
M        = [R | -R·P_radar]                          (3×4) 仿射矩阵
P_r      = M · [P_w; 1] = [Xr, Yr, Zr]^T             雷达坐标系坐标
r        = sqrt(Yr² + Zr²) / ρr + Nr/2 - Rc/ρr       距离向像素（1-based）
c        = Xr / ρa + Na/2                            方位向像素（1-based）
```

MATLAB 实现：[sar_world_to_pixel.m](sar_world_to_pixel.m)；Python 实现：[geometry.py](deep_vlisea/dvl/geometry.py)（`Camera`、`project_points_np`、`project_points_shared`、可微 `sample_single_map`）。图像内部统一采用 MATLAB 约定 `[Na, Nr]`（行 = 方位向 `c`，列 = 距离向 `r`）。

### 1.2 能量掩膜与体素能量模型

对每个视角图像归一化后生成能量掩膜 `mask_k = (img_k > τ)`，定义三维点/体素 `P` 的多视角能量：

```
E(P) = Σ_k  mask_k(proj_k(P)) · img_k(proj_k(P))
```

物理含义：真实目标表面点在各视角的投影都应落在高能量像素上；选中一个三维点/体素后，将其在各视角的投影覆盖区域从掩膜中擦除（能量剥离），再继续搜索剩余能量最大值，直至剩余能量低于初始总能量的指定比例。这样无需特征点提取与匹配，即可从多视角 SAR 图像中恢复三维散射点分布。

### 1.3 三种实现

| 方法 | 核心流程 | 代码 |
| --- | --- | --- |
| **VLISEA 体素重建** | Phase A：粗体素网格 → 逐轮 8 等分细化，任一视角命中即保留（OR）；Phase B：反复统计各视角投票 `vote ≥ ceil(V/2)` 的体素，取能量最大者加入结果并擦除其投影掩膜（AND） | [vlisea_reconstruct.m](vlisea_reconstruct.m) |
| **PSO-VLISEA** | 粗网格预计算各视角投影与能量，并维护"像素 → 网格点"反向索引以增量更新；每轮取能量最高的若干网格点作为 PSO 粒子初值，以 `E(P)` 为适应度精化，得到全局最优位置后擦除其投影掩膜，循环至剩余能量低于阈值 | [pso_vlisea.m](pso_vlisea.m) |
| **Training-free 物理核心（当前主方法）** | ① 域无关预处理：中值背景扣除 + 99.9 分位归一化 + MAD 自适应阈值；② 自动场景范围：粗网格反投影能量筛选活跃体素并收紧边界；③ 粗网格能量剥离：候选点投影到各视角最近像素，CSR 反向索引增量维护候选能量，逐点 argmax + 立方体 footprint 擦除；④ 在线八叉树细化：每选中一个粗网格点，在其粗体素内基于当前剩余掩膜做 N 轮 2×2×2 细分，仅当子体素能量提升超过 `octree_min_gain` 才移动 | [isea_core.py](deep_vlisea/dvl/isea_core.py)、[gui_bridge.py](deep_vlisea/gui_bridge.py) |

三种方法共享同一套投影几何与能量剥离思想，对应主论文 [1] 的体素化最大序列图像能量累积框架；PSO-VLISEA 额外使用粒子群优化 [4]，Python 物理核心为面向真实数据的无训练工程实现（自适应预处理、自动范围、八叉树细化）。

---

## 2. 目录结构

```
.
├── README.md                    # 项目说明（原理、结构、运行方式、结果）
├── REFERENCES.md                # 参考文献链接与引用格式（IEEE/GB-T/BibTeX）
├── CITATION.cff                 # GitHub 引用元数据
├── LICENSE                      # MIT 许可证
├── requirements.txt             # Python 依赖
├── .gitignore
│
├── sar_world_to_pixel.m         # IPP 斜距投影（世界坐标 → 像素坐标）
├── load_sar_images.m            # 从文件夹加载 SAR 图像并解析文件名参数
├── vlisea_reconstruct.m         # 原始 VLISEA 体素重建（MATLAB）
├── pso_vlisea.m                 # PSO-VLISEA 重建（MATLAB）
├── pso_vlisea_gui.m             # MATLAB 统一可视化平台
│
├── imgs/renders/                # 输入数据（8 组多视角 SAR 渲染/实测图像）
│   ├── SAR-CAD_lamborgini/      # SAR-CAD 渲染，31 视角，0.03 m
│   ├── SAR-CAD_T72/             # SAR-CAD 渲染，44 视角，0.05 m
│   ├── SAR-CAD_Burke/           # SAR-CAD 渲染，24 视角，0.05 m
│   ├── SAR-CAD_摩托车/           # SAR-CAD 渲染，28 视角，0.02 m
│   ├── FEKO_Burke/              # FEKO 仿真，24 视角，0.10 m
│   ├── FEKO_Ticon/              # FEKO 仿真，24 视角，0.10 m
│   ├── RaySAR_T72/              # RaySAR 仿真，24 视角，0.20 m
│   └── Mstar_T72/               # MSTAR 实测，45 视角，0.30 m
│
├── deep_vlisea/                 # Python 物理核心与评估
│   ├── dvl/
│   │   ├── geometry.py          # 相机模型、投影、可微采样
│   │   ├── isea_core.py         # 预处理 / 自动范围 / 能量剥离 / 八叉树细化
│   │   ├── real_data.py         # 真实数据加载（SAR-CAD renders / legacy）
│   │   ├── eval_utils.py        # 数据集配置、参考点云、评测指标
│   │   └── plot_utils.py        # 3D 等比例坐标与点云保存
│   ├── gui_bridge.py            # MATLAB GUI ↔ Python 桥接入口
│   ├── eval_imgs.py             # 本地 imgs 全数据集评估脚本
│   ├── eval_generalization.py   # 跨来源泛化评估脚本（外部 SAR-CAD/SAR-GS 路径）
│   └── results/                 # 重新运行生成的结果（点云/指标/图像）
│
├── Result_Saved/                # MATLAB 结果保存目录（当前为空）
└── VLISEA_old/                  # 早期 VLISEA 版本（历史代码，含旧实验路径）
```

---

## 3. 环境与安装

### 3.1 MATLAB 端

- MATLAB R2023b 或更高版本（GUI 使用 `uifigure` / `uigridlayout`）。
- 无需额外工具箱（STL 读取使用 MATLAB 自带 `stlread`）。

### 3.2 Python 端

```bash
pip install -r requirements.txt
```

开发环境：Python 3.13、PyTorch 2.7.1+cu126、NumPy 2.4.6、SciPy 1.17.1、Matplotlib。支持 CUDA GPU 加速，无 GPU 时自动回退 CPU。

MATLAB GUI 调用 Python 时按以下顺序查找解释器：

1. 环境变量 `VLISEA_PYTHON`（推荐显式设置）；
2. `E:\users\anaconda\envs\msplat\python.exe`（开发机默认）；
3. 系统 `python`。

### 3.3 评估所需的参考数据（可选）

`eval_imgs.py` 的指标计算需要外部参考几何：

- CAD 表面采样：`SAR-CAD` 工程（默认 `C:\Users\刘\Desktop\SAR-CAD`，可用环境变量 `VLISEA_SARCAD_ROOT` 覆盖）；
- SAR-GS 高斯真值点云：`sar_gs_261208\data`（默认见 `dvl/eval_utils.py`，可用 `VLISEA_SARGS_DATA` 覆盖）。

若仅运行重建、不做参考指标评测，可不配置这些路径；`eval_imgs.py` 会自动跳过缺失的数据目录，MSTAR 实测数据无三维参考时只报告重建统计量。

---

## 4. 快速开始

### 4.1 MATLAB 统一 GUI

```matlab
cd('项目根目录');
pso_vlisea_gui
```

- **仿真实验**：选择点阵样式、视角数、入射角/航迹角、高度、分辨率与图像尺寸，点击"运行重建"。
- **真实数据**：选择 `imgs/renders/<数据集>` 文件夹，自动解析文件名参数并估计搜索范围，可手动修改范围与参数。
- **重建方法**：`最新版（物理核心+八叉树）`（调用 Python 桥接）或 `原始 PSO-VLISEA`（MATLAB）。
- 重建后可在"3D 点云"与"视角对比（剩余能量）"页查看结果，并导入 STL 模型进行位姿对比。

### 4.2 Python 命令行（单数据集）

`gui_bridge.py` 接收 MATLAB 风格的 `.mat` 输入（`images_stack`、`inc`、`trk`、`az`、`alt`、`rr`、`ar`、`azimuth_samples`、`range_samples`）：

```bash
# 估计场景范围
python deep_vlisea/gui_bridge.py input.mat bounds.mat --action bounds

# 重建（物理核心 + 1 轮八叉树细化）
python deep_vlisea/gui_bridge.py input.mat output.mat --action reconstruct \
  --threshold_ratio 0.05 --stop_energy_ratio 0.05 --energy_floor_ratio 0.10 \
  --min_voxel_size 0.2 --max_points 6000 --octree_levels 1
```

### 4.3 全数据集评估与结果生成

```bash
python deep_vlisea/eval_imgs.py --out_dir deep_vlisea/results --device cuda
```

脚本会遍历 `imgs/renders` 下全部数据集，输出：

- `pts_<dataset>.mat`：重建点云 `pts` 与能量 `eng`（可直接在 MATLAB 中加载）；
- `recon_<dataset>.png`：单数据集三联图（能量着色点云 / 参考叠加 / 输入视角示例）；
- `overview_all.png`：8 个数据集总览；
- `bars_cad.png`、`bars_sargs.png`：两类参考数据集的指标柱状图；
- `metrics.csv`、`metrics.json`：完整指标与参数记录。

---

## 5. 输入数据格式

`imgs/renders/<数据集>/` 下为同一目标的多视角 SAR 图像，文件名包含成像参数，支持两种格式（`load_sar_images.m` 与 `dvl/real_data.py` 解析规则一致）：

1. **SAR-CAD renders 格式**：
   `<prefix>_inc{θ}_trk{α}_az{φ}_{W}x{H}_{res}m_cos{p}.png`
   其中 `W=Nr`、`H=Na`、`res` 同时作为距离/方位分辨率，高度默认 `10000 m`；文件名中 `n` 前缀表示负数（如 `n30 = -30`）。PNG 原始形状为 `[Nr, Na]`，读取时转置为 `[Na, Nr]`，并扣除固定地面背景。
2. **Legacy 格式**：
   `inc_{θ}-track_{α}-height_{H}-squint_{φ}-rr_{ρr}-ar_{ρa}.png`
   用于 `Mstar_T72` 等旧数据，读取时扣除中位数背景。

---

## 6. 重新运行结果（`deep_vlisea/results`）

以下为 `eval_imgs.py` 在 `imgs/renders` 全部 8 个数据集上的最新运行结果（RTX 4060 Laptop GPU，`octree_levels=1`，`stop_energy_ratio=0.05`，`energy_floor_ratio=0.10`，`max_points=6000`）。

| 数据集 | 来源类型 | 视角 | 图像/分辨率 | 点数 | 耗时(s) | 残余能量比 | Chamfer(m)↓ | Coverage@0.20↑ | Quality↑ | bbox IoU |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SAR-CAD Lamborghini | CAD 参考 | 31 | 256×256 / 0.03 m | 4665 | 9.64 | 0.051 | 0.210 | 0.905 | 0.627 | 0.733 |
| SAR-CAD T72 | CAD 参考 | 44 | 300×300 / 0.05 m | 2476 | 8.04 | 0.076 | 0.246 | 0.809 | 0.660 | 0.836 |
| SAR-CAD Burke | CAD 参考 | 24 | 300×300 / 0.05 m | 2027 | 3.87 | 0.071 | 0.248 | 0.841 | 0.608 | 0.849 |
| SAR-CAD Motorcycle | CAD 参考 | 28 | 500×500 / 0.02 m | 1193 | 2.37 | 0.085 | 0.109 | 1.000 | 0.863 | 0.642 |
| FEKO Burke | SAR-GS 真值 | 24 | 301×301 / 0.10 m | 1869 | 3.90 | 0.227 | 0.208 | 0.606 | 0.815 | — |
| FEKO Ticon | SAR-GS 真值 | 24 | 301×301 / 0.10 m | 1909 | 3.63 | 0.225 | 0.199 | 0.578 | 0.800 | — |
| RaySAR T72 | SAR-GS 真值 | 24 | 124×124 / 0.20 m | 384 | 1.05 | 0.074 | 0.210 | 0.292 | 0.611 | — |
| MSTAR T72 (real) | 实测，无 3D 参考 | 45 | 128×128 / 0.30 m | 402 | 2.80 | 0.518 | — | — | — | — |

说明：

- CAD 参考组 `Quality` = `Inlier@0.10`（重建点到 CAD 表面距离 ≤ 0.10 m 的比例），`Chamfer` = `recon2cad_mean + cad2recon_mean`；`Coverage@0.20` = CAD 被重建点覆盖（≤ 0.20 m）的比例。
- SAR-GS 真值组 `Quality` = `F1@0.25`，`Chamfer` = `Chamfer-L1`，`Coverage@0.20` = 参考点被重建点覆盖（≤ 0.20 m）的比例。
- 耗时 = 自动范围估计 + 物理重建（GPU）；残余能量比 = 剩余掩膜能量 / 初始掩膜能量。
- MSTAR 实测数据无三维真值，仅报告重建统计量。

结果文件：

- 总览图：[overview_all.png](deep_vlisea/results/overview_all.png)
- 指标柱状图：[bars_cad.png](deep_vlisea/results/bars_cad.png)、[bars_sargs.png](deep_vlisea/results/bars_sargs.png)
- 指标表：[metrics.csv](deep_vlisea/results/metrics.csv)、[metrics.json](deep_vlisea/results/metrics.json)
- 单数据集图：`deep_vlisea/results/recon_*.png`；点云：`deep_vlisea/results/pts_*.mat`

---

## 7. 参考文献与引用方式

完整引用格式、BibTeX 与代码对应位置见 [REFERENCES.md](REFERENCES.md)。核心引用如下：

1. **主方法论文（优先引用）**
   Y. Liu, X. Leng, X. Xu, J. Li, and K. Ji, "3-D Reconstruction of Ship Targets With Complex Motion by Single-Channel Synthetic Aperture Radar," *IEEE Transactions on Geoscience and Remote Sensing*, vol. 64, Art. no. 5207416, 2026.
   链接：<https://doi.org/10.1109/TGRS.2026.3691997>
2. **SAR-GS（IPP 投影模型与渲染数据）**
   A. Li, Z. Lei, J. Wei, and F. Xu, "SAR-GS: Gaussian Splatting based SAR Images Rendering and Target Reconstruction," *arXiv:2506.21633*, 2025.
   链接：<https://arxiv.org/abs/2506.21633>
3. **MSTAR 数据集**
   T. D. Ross, S. W. Worrell, V. J. Velten, J. C. Mossing, and M. L. Bryant, "Standard SAR ATR evaluation experiments using the MSTAR public release data set," *Proc. SPIE*, vol. 3370, pp. 566–573, 1998.
   链接：<https://doi.org/10.1117/12.321859>
4. **粒子群优化**
   J. Kennedy and R. Eberhart, "Particle swarm optimization," *Proc. IEEE ICNN*, vol. 4, pp. 1942–1948, 1995.
   链接：<https://doi.org/10.1109/ICNN.1995.488968>

**引用方式**：若在论文中引用本工作，请使用 [1] 的 IEEE 或 BibTeX 格式（见 [REFERENCES.md](REFERENCES.md)）；GitHub 仓库页面的 "Cite this repository" 会读取 [CITATION.cff](CITATION.cff) 自动生成引用。若使用 IPP 投影实现或 FEKO/RaySAR 真值数据，请同时引用 [2]；使用 MSTAR 数据请引用 [3]；使用 PSO-VLISEA 请引用 [4]。

> 参考论文 PDF 仅保留在本地，不随仓库分发（`.gitignore` 已忽略 `*.pdf`）。

---

## 8. 许可证

本项目采用 [MIT License](LICENSE)。

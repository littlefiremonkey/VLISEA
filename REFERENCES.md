# 参考文献与引用方式 / References and Citation

**中文**：本文件列出项目所用理论方法、投影几何、数据集与优化算法的出处，并给出**引用链接、引用格式（IEEE / GB/T 7714 / BibTeX）以及在本项目中的对应位置**。仓库不随附论文 PDF（版权原因，`.gitignore` 已忽略 `*.pdf`），请通过下方 DOI / arXiv 链接获取原文。若在论文、报告或衍生工作中使用本仓库代码或方法，请优先引用文献 [1]。

**English**: This document lists the sources of the theoretical methods, projection geometry, datasets, and optimization algorithms used in this project, together with **citation links, citation formats (IEEE / GB/T 7714 / BibTeX), and their locations in this repository**. The repository does not redistribute paper PDFs for copyright reasons (`*.pdf` is ignored by `.gitignore`); please use the DOI / arXiv links below. If you use this repository's code or methods in a paper, report, or derivative work, please cite reference [1] first.

---

## [1] 主方法论文 / Primary Method Paper（VLISEA / ISEA 框架 / VLISEA / ISEA framework）

- **标题 / Title**：3-D Reconstruction of Ship Targets With Complex Motion by Single-Channel Synthetic Aperture Radar
- **作者 / Authors**：Yifan Liu, Xiangguang Leng, Xinqi Xu, Jindeng Li, Kefeng Ji
- **期刊 / Journal**：IEEE Transactions on Geoscience and Remote Sensing, vol. 64, Art. no. 5207416, 2026
- **DOI**：10.1109/TGRS.2026.3691997
- **链接 / Link**：<https://doi.org/10.1109/TGRS.2026.3691997>

**IEEE 格式 / IEEE format**

> Y. Liu, X. Leng, X. Xu, J. Li, and K. Ji, "3-D Reconstruction of Ship Targets With Complex Motion by Single-Channel Synthetic Aperture Radar," *IEEE Trans. Geosci. Remote Sens.*, vol. 64, Art. no. 5207416, 2026, doi: 10.1109/TGRS.2026.3691997.

**GB/T 7714 格式 / GB/T 7714 format**

> LIU Y, LENG X, XU X, et al. 3-D reconstruction of ship targets with complex motion by single-channel synthetic aperture radar[J]. IEEE Transactions on Geoscience and Remote Sensing, 2026, 64: 5207416. DOI: 10.1109/TGRS.2026.3691997.

**BibTeX**

```bibtex
@article{liu2026vlisea,
  author  = {Liu, Yifan and Leng, Xiangguang and Xu, Xinqi and Li, Jindeng and Ji, Kefeng},
  title   = {3-D Reconstruction of Ship Targets With Complex Motion by Single-Channel Synthetic Aperture Radar},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  volume  = {64},
  pages   = {5207416},
  doi     = {10.1109/TGRS.2026.3691997}
}
```

**中文使用说明与对应代码**：

- 方法原理：基于多视角 SAR 图像的能量掩膜与体素化最大序列图像能量累积，通过体素空间搜索与能量掩膜剥离实现无特征点匹配的三维重建。
- 对应实现：
  - `vlisea_reconstruct.m`：ISEA 体素划分实现（Phase A 体素细化 OR 逻辑 + Phase B 体素选择 AND 投票与掩膜擦除）。
  - `pso_vlisea.m`：ISEA 的 PSO 精化实现（粗网格初筛 + PSO 精化 + 掩膜剥离，原始对比方法）。
  - `deep_vlisea/dvl/isea_core.py`：VLISEA 主方法的 training-free 物理核心（自适应预处理、自动场景范围、能量剥离、在线八叉树细化）。
  - `pso_vlisea_gui.m`：MATLAB 统一可视化平台（集成 VLISEA 与 ISEA 两种方法）。
- 论文中引用建议：在方法章节介绍体素能量累积模型、投影几何、迭代能量剥离与三维重建流程时引用 [1]。

**English usage notes and code mapping**:

- Principle: voxel-based maximum sequence image energy accumulation over multi-view SAR energy masks, enabling 3D reconstruction without feature-point matching via voxel-space search and energy-mask peeling.
- Implementations:
  - `vlisea_reconstruct.m`: ISEA voxel-partition implementation (Phase A voxel refinement with OR logic + Phase B voxel selection with AND voting and mask erasure).
  - `pso_vlisea.m`: ISEA PSO-refined implementation (coarse-grid screening + PSO refinement + mask peeling; the original baseline method).
  - `deep_vlisea/dvl/isea_core.py`: training-free physics core of the main VLISEA method (adaptive preprocessing, automatic scene bounds, energy peeling, and online octree refinement).
  - `pso_vlisea_gui.m`: unified MATLAB visualization GUI integrating both VLISEA and ISEA.
- Citation suggestion: cite [1] when describing the voxel energy accumulation model, projection geometry, iterative energy peeling, and 3D reconstruction pipeline in the method section.

---

## [2] SAR-GS（IPP 斜距投影模型与 SAR 可微渲染 / IPP Slant-Range Projection and Differentiable SAR Rendering）

- **标题 / Title**：SAR-GS: Gaussian Splatting based SAR Images Rendering and Target Reconstruction
- **作者 / Authors**：Aobo Li, Zhengxin Lei, Jiangtao Wei, Feng Xu
- **出处 / Venue**：arXiv preprint arXiv:2506.21633, 2025
- **链接 / Link**：<https://arxiv.org/abs/2506.21633>
- **DOI**：10.48550/arXiv.2506.21633

**IEEE 格式 / IEEE format**

> A. Li, Z. Lei, J. Wei, and F. Xu, "SAR-GS: Gaussian Splatting based SAR Images Rendering and Target Reconstruction," *arXiv preprint arXiv:2506.21633*, 2025, doi: 10.48550/arXiv.2506.21633.

**GB/T 7714 格式 / GB/T 7714 format**

> LI A, LEI Z, WEI J, et al. SAR-GS: Gaussian splatting based SAR images rendering and target reconstruction[EB/OL]. arXiv:2506.21633, 2025. https://arxiv.org/abs/2506.21633.

**BibTeX**

```bibtex
@misc{li2025sargs,
  author        = {Li, Aobo and Lei, Zhengxin and Wei, Jiangtao and Xu, Feng},
  title         = {SAR-GS: Gaussian Splatting based SAR Images Rendering and Target Reconstruction},
  year          = {2025},
  eprint        = {2506.21633},
  archivePrefix = {arXiv},
  primaryClass  = {cs.GR},
  doi           = {10.48550/arXiv.2506.21633},
  url           = {https://arxiv.org/abs/2506.21633}
}
```

**中文使用说明与对应代码**：

- 投影模型：`sar_world_to_pixel.m` 与 `deep_vlisea/dvl/geometry.py` 中的 IPP 斜距投影公式源自 SAR-GS 的渲染器实现：`β = arcsin(sinθ·cosφ)`，`Rc = H/cosβ`，`P_radar = [H·tanβ·sinα, -H·tanβ·cosα, H]^T`，`M = [R | -R·P_radar]`。
- 数据来源：`imgs/renders/FEKO_Burke`、`FEKO_Ticon`、`RaySAR_T72` 为与 SAR-GS 同类的多视角 SAR 渲染数据；其评测参考点云（`*_gaussian_positions.mat`）来自 SAR-GS 配套数据。
- 论文中引用建议：在介绍 SAR 成像几何、IPP 投影或使用对应渲染数据/真值点云时引用 [2]。

**English usage notes and code mapping**:

- Projection model: the IPP slant-range projection formulas in `sar_world_to_pixel.m` and `deep_vlisea/dvl/geometry.py` originate from the SAR-GS renderer: `β = arcsin(sinθ·cosφ)`, `Rc = H/cosβ`, `P_radar = [H·tanβ·sinα, -H·tanβ·cosα, H]^T`, `M = [R | -R·P_radar]`.
- Data: `imgs/renders/FEKO_Burke`, `FEKO_Ticon`, and `RaySAR_T72` are multi-view SAR rendered datasets of the same kind as SAR-GS; their evaluation reference point clouds (`*_gaussian_positions.mat`) come from the SAR-GS companion data.
- Citation suggestion: cite [2] when describing SAR imaging geometry, IPP projection, or using the corresponding rendered data / ground-truth point clouds.

---

## [3] MSTAR 公开数据集 / MSTAR Public Release Dataset

- **标题 / Title**：Standard SAR ATR Evaluation Experiments Using the MSTAR Public Release Data Set
- **作者 / Authors**：Timothy D. Ross, Stephen W. Worrell, Vincent J. Velten, John C. Mossing, Michael L. Bryant
- **出处 / Venue**：Proc. SPIE 3370, Algorithms for Synthetic Aperture Radar Imagery V, 1998, pp. 566–573
- **DOI**：10.1117/12.321859
- **链接 / Link**：<https://doi.org/10.1117/12.321859>

**IEEE 格式 / IEEE format**

> T. D. Ross, S. W. Worrell, V. J. Velten, J. C. Mossing, and M. L. Bryant, "Standard SAR ATR evaluation experiments using the MSTAR public release data set," in *Proc. SPIE*, vol. 3370, 1998, pp. 566–573, doi: 10.1117/12.321859.

**GB/T 7714 格式 / GB/T 7714 format**

> ROSS T D, WORRELL S W, VELTEN V J, et al. Standard SAR ATR evaluation experiments using the MSTAR public release data set[C]//Algorithms for Synthetic Aperture Radar Imagery V. SPIE, 1998, 3370: 566-573. DOI: 10.1117/12.321859.

**BibTeX**

```bibtex
@inproceedings{ross1998mstar,
  author    = {Ross, Timothy D. and Worrell, Stephen W. and Velten, Vincent J. and Mossing, John C. and Bryant, Michael L.},
  title     = {Standard SAR ATR evaluation experiments using the MSTAR public release data set},
  booktitle = {Algorithms for Synthetic Aperture Radar Imagery V},
  series    = {Proc. SPIE},
  volume    = {3370},
  year      = {1998},
  pages     = {566--573},
  doi       = {10.1117/12.321859}
}
```

**中文使用说明与对应代码**：

- 数据集：`imgs/renders/Mstar_T72` 为 MSTAR 实测 T72 目标的多视角切片（旧文件名格式 `inc_...-track_...-height_...-squint_...-rr_...-ar_...png`）。
- 对应代码：`load_sar_images.m` 的旧格式解析分支、`deep_vlisea/dvl/real_data.py` 的 `_LEGACY_RE` 分支。
- 论文中引用建议：在使用 MSTAR 实测数据或报告其实测重建结果时引用 [3]。

**English usage notes and code mapping**:

- Dataset: `imgs/renders/Mstar_T72` contains multi-view slices of the MSTAR real T72 target (legacy filename format `inc_...-track_...-height_...-squint_...-rr_...-ar_...png`).
- Code: legacy-format parsing branch in `load_sar_images.m` and the `_LEGACY_RE` branch in `deep_vlisea/dvl/real_data.py`.
- Citation suggestion: cite [3] when using MSTAR real data or reporting reconstruction results on it.

---

## [4] 粒子群优化 / Particle Swarm Optimization (PSO)

- **标题 / Title**：Particle Swarm Optimization
- **作者 / Authors**：James Kennedy, Russell Eberhart
- **出处 / Venue**：Proceedings of ICNN'95 - International Conference on Neural Networks, 1995, vol. 4, pp. 1942–1948
- **DOI**：10.1109/ICNN.1995.488968
- **链接 / Link**：<https://doi.org/10.1109/ICNN.1995.488968>

**IEEE 格式 / IEEE format**

> J. Kennedy and R. Eberhart, "Particle swarm optimization," in *Proc. IEEE Int. Conf. Neural Netw. (ICNN)*, 1995, vol. 4, pp. 1942–1948, doi: 10.1109/ICNN.1995.488968.

**GB/T 7714 格式 / GB/T 7714 format**

> KENNEDY J, EBERHART R. Particle swarm optimization[C]//Proceedings of ICNN'95 - International Conference on Neural Networks. IEEE, 1995, 4: 1942-1948. DOI: 10.1109/ICNN.1995.488968.

**BibTeX**

```bibtex
@inproceedings{kennedy1995pso,
  author    = {Kennedy, James and Eberhart, Russell},
  title     = {Particle swarm optimization},
  booktitle = {Proceedings of ICNN'95 - International Conference on Neural Networks},
  volume    = {4},
  year      = {1995},
  pages     = {1942--1948},
  doi       = {10.1109/ICNN.1995.488968}
}
```

**中文使用说明与对应代码**：

- `pso_vlisea.m`（ISEA 的 PSO 精化实现）使用带惯性权重线性衰减的 PSO 对粗网格候选位置做局部精化，适应度函数为多视角掩膜处图像能量累加和。
- 论文中引用建议：在介绍 ISEA 的 PSO 精化步骤时引用 [4]。

**English usage notes and code mapping**:

- `pso_vlisea.m` (the PSO-refined ISEA implementation) uses PSO with linearly decaying inertia weight to locally refine coarse-grid candidates, with the multi-view masked image energy sum as the fitness function.
- Citation suggestion: cite [4] when describing the PSO refinement step of ISEA.

---

## 数据来源补充说明 / Data Source Notes

| 目录 / Directory | 数据来源 / Source | 参考几何 / Reference Geometry |
| --- | --- | --- |
| `imgs/renders/SAR-CAD_lamborgini`、`SAR-CAD_T72`、`SAR-CAD_Burke`、`SAR-CAD_摩托车` | SAR-CAD 渲染管线（配套工程）/ SAR-CAD rendering pipeline (companion project) | 对应 CAD 模型表面采样点云（评测用）/ CAD surface sample point clouds (for evaluation) |
| `imgs/renders/FEKO_Burke`、`FEKO_Ticon`、`RaySAR_T72` | FEKO / RaySAR 电磁仿真多视角渲染 / FEKO / RaySAR electromagnetic simulation renders | SAR-GS 配套高斯真值点云 [2] / SAR-GS Gaussian ground-truth point clouds [2] |
| `imgs/renders/Mstar_T72` | MSTAR 公开实测数据 [3] / MSTAR public real data [3] | 无三维参考，仅报告重建统计量 / No 3D reference; reconstruction statistics only |

> **中文**：SAR-CAD 渲染数据与渲染管线为本地配套工程，当前仓库仅包含 `imgs/renders` 下的示例数据；如后续公开数据/代码链接，请在此补充。
> **English**: The SAR-CAD rendered data and rendering pipeline belong to a local companion project; this repository only includes the sample data under `imgs/renders`. If public data/code links become available, please add them here.

---

## 代码中的引用标注约定 / Citation Annotation Convention in Code

**中文**：核心源码文件头部已标注对应参考文献与链接，格式示例如下。

**English**: Core source files have reference annotations and links in their headers, as shown below.

```matlab
% 参考文献 / References:
%   [1] Y. Liu, X. Leng, X. Xu, J. Li, K. Ji, "3-D Reconstruction of Ship Targets
%       With Complex Motion by Single-Channel Synthetic Aperture Radar,"
%       IEEE TGRS, vol. 64, Art. no. 5207416, 2026.
%       https://doi.org/10.1109/TGRS.2026.3691997
```

```python
# 参考文献 / References:
#   [1] Y. Liu et al., "3-D Reconstruction of Ship Targets With Complex Motion
#       by Single-Channel Synthetic Aperture Radar," IEEE TGRS, 2026.
#       https://doi.org/10.1109/TGRS.2026.3691997
```

**中文**：若使用 GitHub 的 "Cite this repository"，`CITATION.cff` 会默认导出主论文 [1]。

**English**: GitHub's "Cite this repository" reads `CITATION.cff` and exports the primary paper [1] by default.

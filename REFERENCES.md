# 参考文献与引用方式 / References and Citation

**中文**：本项目的引用信息仅保留主方法论文 [1]。该论文对应本地参考文件 `3-D_Reconstruction_of_Ship_Targets_With_Complex_Motion_by_Single-Channel_Synthetic_Aperture_Radar .pdf`（仅本地保留，不随仓库分发，`.gitignore` 已忽略 `*.pdf`）。若在论文、报告或衍生工作中使用本仓库代码或方法，请引用文献 [1]。

**English**: The citation information of this project retains only the primary method paper [1], which corresponds to the local reference file `3-D_Reconstruction_of_Ship_Targets_With_Complex_Motion_by_Single-Channel_Synthetic_Aperture_Radar .pdf` (kept locally only and not redistributed with the repository; `*.pdf` is ignored by `.gitignore`). If you use this repository's code or methods in a paper, report, or derivative work, please cite reference [1].

---

## [1] 主方法论文 / Primary Method Paper（VLISEA / ISEA 框架 / VLISEA / ISEA framework）

- **标题 / Title**：3-D Reconstruction of Ship Targets With Complex Motion by Single-Channel Synthetic Aperture Radar
- **作者 / Authors**：Yifan Liu, Xiangguang Leng, Xinqi Xu, Jindeng Li, Kefeng Ji
- **期刊 / Journal**：IEEE Transactions on Geoscience and Remote Sensing, vol. 64, Art. no. 5207416, 2026
- **DOI**：10.1109/TGRS.2026.3691997
- **链接 / Link**：<https://doi.org/10.1109/TGRS.2026.3691997>
- **本地文件 / Local file**：`3-D_Reconstruction_of_Ship_Targets_With_Complex_Motion_by_Single-Channel_Synthetic_Aperture_Radar .pdf`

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

## 数据来源说明 / Data Source Notes

| 目录 / Directory | 数据来源 / Source | 参考几何 / Reference Geometry |
| --- | --- | --- |
| `imgs/renders/SAR-CAD_lamborgini`、`SAR-CAD_T72`、`SAR-CAD_Burke`、`SAR-CAD_摩托车` | SAR-CAD 渲染管线（配套工程）/ SAR-CAD rendering pipeline (companion project) | 对应 CAD 模型表面采样点云（评测用）/ CAD surface sample point clouds (for evaluation) |
| `imgs/renders/FEKO_Burke`、`FEKO_Ticon`、`RaySAR_T72` | FEKO / RaySAR 电磁仿真多视角渲染 / FEKO / RaySAR electromagnetic simulation renders | 配套高斯真值点云（评测用）/ Companion Gaussian ground-truth point clouds (for evaluation) |
| `imgs/renders/Mstar_T72` | MSTAR 公开实测数据 / MSTAR public real data | 无三维参考，仅报告重建统计量 / No 3D reference; reconstruction statistics only |

> **中文**：SAR-CAD 渲染数据与渲染管线为本地配套工程，当前仓库仅包含 `imgs/renders` 下的示例数据。
> **English**: The SAR-CAD rendered data and rendering pipeline belong to a local companion project; this repository only includes the sample data under `imgs/renders`.

---

## 代码中的引用标注约定 / Citation Annotation Convention in Code

**中文**：核心源码文件头部仅标注主方法论文 [1] 及其链接。

**English**: Core source file headers annotate only the primary method paper [1] and its link.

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

**中文**：若使用 GitHub 的 "Cite this repository"，`CITATION.cff` 会导出主方法论文 [1]。

**English**: GitHub's "Cite this repository" reads `CITATION.cff` and exports the primary method paper [1].

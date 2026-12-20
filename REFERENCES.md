# 参考文献与引用方式

本文件列出项目所用理论方法、投影几何、数据集与优化算法的出处，并给出**引用链接、引用格式（IEEE / GB/T 7714 / BibTeX）以及在本项目中的对应位置**。

> 说明：仓库不随附论文 PDF（版权原因，`.gitignore` 已忽略 `*.pdf`）。请通过下方 DOI / arXiv 链接获取原文。若在论文、报告或衍生工作中使用本仓库代码或方法，请优先引用文献 [1]。

---

## [1] 主方法论文（VLISEA / 体素化最大序列图像能量累积）

- **标题**：3-D Reconstruction of Ship Targets With Complex Motion by Single-Channel Synthetic Aperture Radar
- **作者**：Yifan Liu, Xiangguang Leng, Xinqi Xu, Jindeng Li, Kefeng Ji
- **期刊**：IEEE Transactions on Geoscience and Remote Sensing, vol. 64, Art. no. 5207416, 2026
- **DOI**：10.1109/TGRS.2026.3691997
- **链接**：<https://doi.org/10.1109/TGRS.2026.3691997>

**IEEE 格式**

> Y. Liu, X. Leng, X. Xu, J. Li, and K. Ji, "3-D Reconstruction of Ship Targets With Complex Motion by Single-Channel Synthetic Aperture Radar," *IEEE Trans. Geosci. Remote Sens.*, vol. 64, Art. no. 5207416, 2026, doi: 10.1109/TGRS.2026.3691997.

**GB/T 7714 格式**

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

**在本项目中的使用方式与对应代码**

- 方法原理：基于多视角 SAR 图像的能量掩膜与体素化最大序列图像能量累积（VOXEL-ISEA），通过体素空间搜索与能量掩膜剥离实现无特征点匹配的三维重建。
- 对应实现：
  - `vlisea_reconstruct.m`：体素细化（Phase A，OR 逻辑）+ 体素选择（Phase B，AND 投票与掩膜擦除）。
  - `pso_vlisea.m`：粗网格初筛 + PSO 精化 + 掩膜剥离的 PSO-VLISEA 实现。
  - `deep_vlisea/dvl/isea_core.py`：training-free 物理核心（自适应预处理、自动场景范围、能量剥离、在线八叉树细化）。
  - `pso_vlisea_gui.m`：MATLAB 统一可视化平台（集成上述两种方法）。
- 论文中引用建议：在方法章节介绍体素能量累积模型、投影几何、迭代能量剥离与三维重建流程时引用 [1]。

---

## [2] SAR-GS（IPP 斜距投影模型与 SAR 可微渲染）

- **标题**：SAR-GS: Gaussian Splatting based SAR Images Rendering and Target Reconstruction
- **作者**：Aobo Li, Zhengxin Lei, Jiangtao Wei, Feng Xu
- **出处**：arXiv preprint arXiv:2506.21633, 2025
- **链接**：<https://arxiv.org/abs/2506.21633>
- **DOI**：10.48550/arXiv.2506.21633

**IEEE 格式**

> A. Li, Z. Lei, J. Wei, and F. Xu, "SAR-GS: Gaussian Splatting based SAR Images Rendering and Target Reconstruction," *arXiv preprint arXiv:2506.21633*, 2025, doi: 10.48550/arXiv.2506.21633.

**GB/T 7714 格式**

> LI A, LEI Z, WEI J, et al. SAR-GS: Gaussian splatting based SAR images rendering and target reconstruction[EB/OL]. arXiv:2506.21633, 2025. https://arxiv.org/abs/2506.21633.

**BibTeX**

```bibtex
@misc{li2025sargs,
  author       = {Li, Aobo and Lei, Zhengxin and Wei, Jiangtao and Xu, Feng},
  title        = {SAR-GS: Gaussian Splatting based SAR Images Rendering and Target Reconstruction},
  year         = {2025},
  eprint       = {2506.21633},
  archivePrefix = {arXiv},
  primaryClass = {cs.GR},
  doi          = {10.48550/arXiv.2506.21633},
  url          = {https://arxiv.org/abs/2506.21633}
}
```

**在本项目中的使用方式与对应代码**

- 投影模型：`sar_world_to_pixel.m` 与 `deep_vlisea/dvl/geometry.py` 中的 IPP（Image Formation / Imaging Plane Projection）斜距投影公式源自 SAR-GS 的渲染器实现：
  `β = arcsin(sinθ·cosφ)`，`Rc = H/cosβ`，`P_radar = [H·tanβ·sinα, -H·tanβ·cosα, H]^T`，`M = [R | -R·P_radar]`。
- 数据来源：`imgs/renders/FEKO_Burke`、`FEKO_Ticon`、`RaySAR_T72` 为与 SAR-GS 同类的多视角 SAR 渲染数据；`FEKO_*`、`RaySAR_*` 的评测参考点云（`*_gaussian_positions.mat`）来自 SAR-GS 配套数据。
- 论文中引用建议：在介绍 SAR 成像几何、IPP 投影或使用对应渲染数据/真值点云时引用 [2]。

---

## [3] MSTAR 公开数据集

- **标题**：Standard SAR ATR Evaluation Experiments Using the MSTAR Public Release Data Set
- **作者**：Timothy D. Ross, Stephen W. Worrell, Vincent J. Velten, John C. Mossing, Michael L. Bryant
- **出处**：Proc. SPIE 3370, Algorithms for Synthetic Aperture Radar Imagery V, 1998, pp. 566–573
- **DOI**：10.1117/12.321859
- **链接**：<https://doi.org/10.1117/12.321859>

**IEEE 格式**

> T. D. Ross, S. W. Worrell, V. J. Velten, J. C. Mossing, and M. L. Bryant, "Standard SAR ATR evaluation experiments using the MSTAR public release data set," in *Proc. SPIE*, vol. 3370, 1998, pp. 566–573, doi: 10.1117/12.321859.

**GB/T 7714 格式**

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

**在本项目中的使用方式与对应代码**

- 数据集：`imgs/renders/Mstar_T72` 为 MSTAR 实测 T72 目标的多视角切片（旧文件名格式 `inc_...-track_...-height_...-squint_...-rr_...-ar_...png`）。
- 对应代码：`load_sar_images.m` 的旧格式解析分支、`deep_vlisea/dvl/real_data.py` 的 `_LEGACY_RE` 分支。
- 论文中引用建议：在使用 MSTAR 实测数据或报告其实测重建结果时引用 [3]。

---

## [4] 粒子群优化（PSO）

- **标题**：Particle Swarm Optimization
- **作者**：James Kennedy, Russell Eberhart
- **出处**：Proceedings of ICNN'95 - International Conference on Neural Networks, 1995, vol. 4, pp. 1942–1948
- **DOI**：10.1109/ICNN.1995.488968
- **链接**：<https://doi.org/10.1109/ICNN.1995.488968>

**IEEE 格式**

> J. Kennedy and R. Eberhart, "Particle swarm optimization," in *Proc. IEEE Int. Conf. Neural Netw. (ICNN)*, 1995, vol. 4, pp. 1942–1948, doi: 10.1109/ICNN.1995.488968.

**GB/T 7714 格式**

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

**在本项目中的使用方式与对应代码**

- `pso_vlisea.m` 使用带惯性权重线性衰减的 PSO 对粗网格候选位置做局部精化，适应度函数为多视角掩膜处图像能量累加和。
- 论文中引用建议：在介绍 PSO-VLISEA 的智能优化精化步骤时引用 [4]。

---

## 数据来源补充说明

| 目录 | 数据来源 | 参考几何 |
| --- | --- | --- |
| `imgs/renders/SAR-CAD_lamborgini`、`SAR-CAD_T72`、`SAR-CAD_Burke`、`SAR-CAD_摩托车` | SAR-CAD 渲染管线（配套工程） | 对应 CAD 模型表面采样点云（评测用） |
| `imgs/renders/FEKO_Burke`、`FEKO_Ticon`、`RaySAR_T72` | FEKO / RaySAR 电磁仿真多视角渲染 | SAR-GS 配套高斯真值点云 [2] |
| `imgs/renders/Mstar_T72` | MSTAR 公开实测数据 [3] | 无三维参考，仅报告重建统计量 |

> SAR-CAD 渲染数据与渲染管线为本地配套工程，当前仓库仅包含 `imgs/renders` 下的示例数据；如后续公开数据/代码链接，请在此补充。

---

## 代码中的引用标注约定

核心源码文件头部已标注对应参考文献与链接，格式示例：

```matlab
% 参考文献:
%   [1] Y. Liu, X. Leng, X. Xu, J. Li, K. Ji, "3-D Reconstruction of Ship Targets
%       With Complex Motion by Single-Channel Synthetic Aperture Radar,"
%       IEEE TGRS, vol. 64, Art. no. 5207416, 2026.
%       https://doi.org/10.1109/TGRS.2026.3691997
```

```python
# 参考文献:
#   [1] Y. Liu et al., "3-D Reconstruction of Ship Targets With Complex Motion
#       by Single-Channel Synthetic Aperture Radar," IEEE TGRS, 2026.
#       https://doi.org/10.1109/TGRS.2026.3691997
```

若使用 GitHub 的 "Cite this repository"，`CITATION.cff` 会默认导出主论文 [1]。

function [r, c] = sar_world_to_pixel(x, y, z, params)
%SAR_WORLD_TO_PIXEL  SAR世界坐标 → 图像像素坐标 (完全向量化版本)
%SAR world coordinates → image pixel coordinates (fully vectorized)
%
%  参考文献 / References:
%    [1] Y. Liu, X. Leng, X. Xu, J. Li, K. Ji, "3-D Reconstruction of Ship Targets
%        With Complex Motion by Single-Channel Synthetic Aperture Radar,"
%        IEEE Trans. Geosci. Remote Sens., vol. 64, Art. no. 5207416, 2026.
%        https://doi.org/10.1109/TGRS.2026.3691997
%    IPP 斜距投影模型实现参考 SAR-GS 渲染器的公开公式。
%    引用格式见项目根目录 REFERENCES.md（IEEE / GB/T 7714 / BibTeX）。
%   支持两种调用方式:
%      [r, c] = sar_world_to_pixel(x, y, z, params)   — 分别传入坐标分量
%      [r, c] = sar_world_to_pixel(pts, [], [], params) — 传入 [N,3] 矩阵
%        其中 pts(:,1)=x, pts(:,2)=y, pts(:,3)=z
%
%   输入:
%       x, y, z  — 目标世界坐标 (标量 或 等长列向量)
%                  或 x 为 [N,3] 矩阵 (此时 y/z 传空数组 [])
%       params   — 结构体，包含以下字段:
%           .incidence_angle   — 入射角 θ (度)
%           .azimuth_angle     — 斜视角 φ (度)
%           .track_angle       — 航迹角/偏航角 α (度)
%           .altitude          — 雷达飞行高度 H (米)
%           .range_resolution  — 距离向分辨率 ρr (米/像素)
%           .azimuth_resolution — 方位向分辨率 ρa (米/像素)
%           .range_samples     — 距离向采样点数 Nr
%           .azimuth_samples   — 方位向采样点数 Na
%   输出:
%       r — [N,1] 距离向像素坐标 (行)
%       c — [N,1] 方位向像素坐标 (列)
%
%   投影链:
%       ① β = arcsin(sinθ·cosφ)
%       ② Rc = H/cosβ
%       ③ P_radar = [H·tanβ·sinα, -H·tanβ·cosα, H]'
%       ④ 旋转矩阵 R (3×3)
%          仿射矩阵 M_affine = [R, -R·P_radar]  (3×4)
%       ⑤ P_r = M_affine · [P_w; 1]   (3×N 雷达坐标)
%       ⑥ Rmin = √(Yr²+Zr²)
%          r = Rmin/ρr + Nr/2 - Rc/ρr
%          c = Xr/ρa  + Na/2
%
%   项目代码来源:
%       renderer/sar_renderer.py, cuda_rasterizer/auxiliary.cuh

    % ════════════════════════════════════════════════
    %  0. 解析输入 (支持 [N,3] 矩阵模式)
    % ════════════════════════════════════════════════
    if nargin == 2 && isstruct(y)
        % 调用: sar_world_to_pixel(pts, params)
        params = y;
        pts = x;
        x = pts(:,1); y = pts(:,2); z = pts(:,3);
    elseif nargin >= 3 && isstruct(z)
        % 调用: sar_world_to_pixel(pts, [], [], params)
        params = z;
        pts = x;
        x = pts(:,1); y = pts(:,2); z = pts(:,3);
    elseif nargin >= 3 && (isempty(y) || isempty(z))
        % 调用: sar_world_to_pixel(pts, [], [], params) 但 z 是 []
        if size(x, 2) == 3
            pts = x;
            x = pts(:,1); y = pts(:,2); z = pts(:,3);
        end
    end

    % 统一为列向量
    x = x(:);
    y = y(:);
    z = z(:);
    N = numel(x);

    % ════════════════════════════════════════════════
    %  1. 预计算: 雷达几何参数 (与点数量无关)
    % ════════════════════════════════════════════════

    % 角度 → 弧度
    theta_rad = deg2rad(params.incidence_angle);
    phi_rad   = deg2rad(params.azimuth_angle);
    alpha_rad = deg2rad(params.track_angle);

    % Step 1 — 有效入射角 β
    sin_beta = sin(theta_rad) * cos(phi_rad);
    sin_beta = max(min(sin_beta, 1), -1);
    beta_rad = asin(sin_beta);

    % Step 2 — 参考斜距 Rc
    Rc = params.altitude / cos(beta_rad);

    % Step 3 — 雷达位置
    tan_beta = tan(beta_rad);
    P_radar = [params.altitude * tan_beta * sin(alpha_rad);
               -params.altitude * tan_beta * cos(alpha_rad);
               params.altitude];

    % Step 4 — 旋转矩阵 R_w→r (3×3)
    ca = cos(alpha_rad);
    sa = sin(alpha_rad);
    cb = cos(beta_rad);
    sb = sin(beta_rad);

    R = [ca,             sa,             0;
         cb*sa,         -cb*ca,         -sb;
        -sb*sa,          sb*ca,         -cb];

    % 仿射矩阵 M_affine = [R | -R·P_radar]  (3×4)
    M_affine = [R, -R * P_radar];

    % IPP 投影常数
    r_offset = params.range_samples / 2 - Rc / params.range_resolution;
    c_offset = params.azimuth_samples / 2;
    eps_val = 1e-6;

    % ════════════════════════════════════════════════
    %  2. 向量化投影: 世界→雷达→IPP (全矩阵运算)
    % ════════════════════════════════════════════════

    % Step 5 — P_r = M_affine · [x y z 1]'   (3×N)
    P_r = M_affine * [x'; y'; z'; ones(1, N)];

    Xr = P_r(1, :)';
    Yr = P_r(2, :)';
    Zr = P_r(3, :)';

    % Step 6 — IPP 斜距投影 (全元素级运算)
    Rmin = sqrt(Yr.^2 + Zr.^2 + eps_val^2);
    r = Rmin / params.range_resolution + r_offset;
    c = Xr  / params.azimuth_resolution + c_offset;
end

function [points_final, points_energy] = vlisea_reconstruct(images, params_b, opts)
%VLISEA_RECONSTRUCT  ISEA（原始对比方法）——基于空间体素划分的多视角SAR三维重建
%ISEA (original baseline) — multi-view SAR 3D reconstruction via spatial voxel partition
%  注：函数名 vlisea_reconstruct 保留以兼容旧调用 / Function name kept for backward compatibility.
%
%  参考文献 / References:
%    [1] Y. Liu, X. Leng, X. Xu, J. Li, K. Ji, "3-D Reconstruction of Ship Targets
%        With Complex Motion by Single-Channel Synthetic Aperture Radar,"
%        IEEE Trans. Geosci. Remote Sens., vol. 64, Art. no. 5207416, 2026.
%        https://doi.org/10.1109/TGRS.2026.3691997
%    [2] A. Li, Z. Lei, J. Wei, F. Xu, "SAR-GS: Gaussian Splatting based SAR
%        Images Rendering and Target Reconstruction," arXiv:2506.21633, 2025.
%        https://arxiv.org/abs/2506.21633
%    引用格式见项目根目录 REFERENCES.md（IEEE / GB/T 7714 / BibTeX）。
%
%  中文：通过空间体素划分方法，在多视角SAR图像中搜索有能量存在的体素单元，
%  逐步细化体素尺寸，剔除空体素，实现目标三维重建。
%  English: Searches for energy-bearing voxels across multi-view SAR images via
%  spatial voxel partitioning, progressively refines voxel sizes, and removes
%  empty voxels to reconstruct the 3D target.
%
%  投影方式使用 sar_world_to_pixel（源自 SAR-GS 项目的 IPP 斜距投影模型）。
%  Projection uses sar_world_to_pixel (IPP slant-range model from SAR-GS).
%
%  支持两种调用方式:
%     方式A — 自动加载: vlisea_reconstruct(image_folder, opts)
%         image_folder: 图像文件夹路径，自动从文件名解析成像参数
%     方式B — 直接传入: vlisea_reconstruct(images, params_list, opts)
%         images:       {n×1} 元胞数组，每个元素为 [Na×Nr] 幅度图像矩阵
%         params_list:  {n×1} 元胞数组，每个元素为成像参数结构体
%
%  成像参数结构体 (params_list{k}) 字段:
%       .incidence_angle    — 入射角 θ (度)
%       .azimuth_angle      — 斜视角 φ (度)
%       .track_angle        — 航迹角/偏航角 α (度)
%       .altitude           — 雷达飞行高度 H (米)
%       .range_resolution   — 距离向分辨率 ρr (米/像素)
%       .azimuth_resolution — 方位向分辨率 ρa (米/像素)
%       .range_samples      — 距离向采样点数 Nr
%       .azimuth_samples    — 方位向采样点数 Na
%
%  opts 可选参数结构体:
%       .voxel_range       — [3×2] 体素搜索范围 [x.min x.max; y.min y.max; z.min z.max]
%                            默认 [-100 100; -100 100; 0 50]
%       .init_voxel_size   — [1×3] 初始体素尺寸 [dx dy dz]，默认 [3 3 3]
%       .min_voxel_size    — [1×3] 最小体素尺寸，默认 [0.1 0.1 0.1]
%       .max_refine_level  — 最大细化轮数，默认 3
%       .max_outer_loops   — 最大外循环次数（掩膜删除轮次），默认 50
%       .energy_bar_ratio  — 能量阈值比例 (0~1)，默认 0.08
%       .votes_threshold   — 投票阈值，默认 ceil(n_views/2)
%       .num_delete        — 每轮选中的最大体素数，默认 1
%       .verbose           — 是否显示详细信息，默认 true
%
%  输出:
%      points_final  — [M×3] 重构的三维点坐标 (世界坐标系)
%      points_energy — [M×1] 对应的能量值

    % ═══════════════════════════════════════════════════
    %  0. 解析输入
    % ═══════════════════════════════════════════════════
    if nargin < 2
        error('至少需要2个输入参数');
    end

    % 判断调用方式
    if ischar(images) || isstring(images)
        % 方式A: 传入文件夹路径
        image_folder = char(images);
        if nargin >= 2 && isstruct(params_b)
            opts = params_b;
        else
            opts = struct();
        end
        [images, params_list] = load_sar_images(image_folder);
    elseif iscell(images) && nargin >= 2 && iscell(params_b)
        % 方式B: 直接传入图像和参数
        params_list = params_b;
        if nargin < 3
            opts = struct();
        end
        % 此时 opts 为第三个输入参数（若传入），否则为 struct()
    else
        error('输入格式错误。请检查: vlisea_reconstruct(images, params_list, opts)');
    end

    % ═══════════════════════════════════════════════════
    %  1. 参数默认值
    % ═══════════════════════════════════════════════════
    n_views = numel(images);

    % 默认参数
    def_opts.voxel_range       = [-100 100; -100 100; 0 50];
    def_opts.init_voxel_size   = [3, 3, 3];
    def_opts.min_voxel_size    = [0.1, 0.1, 0.1];
    def_opts.max_refine_level  = 3;
    def_opts.max_outer_loops   = 50;
    def_opts.energy_bar_ratio  = 0.08;
    def_opts.votes_threshold   = max(ceil(n_views / 2), 1);
    def_opts.num_delete        = 1;
    def_opts.verbose           = true;

    % 合并用户传入的参数
    if ~exist('opts', 'var') || isempty(opts)
        opts = struct();
    end
    fields = fieldnames(def_opts);
    for i = 1:numel(fields)
        if ~isfield(opts, fields{i})
            opts.(fields{i}) = def_opts.(fields{i});
        end
    end

    voxel_range      = opts.voxel_range;
    init_voxel_size  = opts.init_voxel_size;
    min_voxel_size   = opts.min_voxel_size;
    max_refine_level = opts.max_refine_level;
    max_outer_loops  = opts.max_outer_loops;
    energy_bar_ratio = opts.energy_bar_ratio;
    votes_threshold  = opts.votes_threshold;
    num_delete       = opts.num_delete;
    verbose          = opts.verbose;

    if verbose
        fprintf('========================================\n');
        fprintf('ISEA（原始对比方法 / original baseline）三维重建 / 3D Reconstruction\n');
        fprintf('========================================\n');
        fprintf('视角数:         %d\n', n_views);
        fprintf('体素范围:       [%.0f, %.0f] x [%.0f, %.0f] x [%.0f, %.0f]\n', ...
            voxel_range(1,1), voxel_range(1,2), ...
            voxel_range(2,1), voxel_range(2,2), ...
            voxel_range(3,1), voxel_range(3,2));
        fprintf('初始体素尺寸:   [%.1f, %.1f, %.1f]\n', init_voxel_size);
        fprintf('最小体素尺寸:   [%.2f, %.2f, %.2f]\n', min_voxel_size);
        fprintf('细化轮数:       %d\n', max_refine_level);
        fprintf('投票阈值:       %d\n', votes_threshold);
        fprintf('能量阈值比例:   %.2f\n', energy_bar_ratio);
        fprintf('每轮删除体素数: %d\n', num_delete);
        fprintf('========================================\n\n');
    end

    % ═══════════════════════════════════════════════════
    %  2. 图像归一化 & 能量掩膜初始化
    % ═══════════════════════════════════════════════════
    img_norm = cell(n_views, 1);
    mask     = cell(n_views, 1);

    for k = 1:n_views
        img = double(abs(images{k}));
        maxval = max(img(:));
        if maxval > 0
            img_norm{k} = img / maxval;
        else
            img_norm{k} = img;
        end
        energy_bar = energy_bar_ratio;
        mask{k} = double(img_norm{k} > energy_bar);
    end

    n_total_mask_pixels = 0;
    for k = 1:n_views
        n_total_mask_pixels = n_total_mask_pixels + sum(mask{k}(:));
    end
    if verbose
        fprintf('初始掩膜总像素数: %d\n\n', n_total_mask_pixels);
    end

    % ═══════════════════════════════════════════════════
    %  3. 预设偏移量
    % ═══════════════════════════════════════════════════
    % 体素细化偏移: 子体素中心相对于父体素中心的偏移系数
    [dx, dy, dz] = ndgrid([-0.25, 0.25], [-0.25, 0.25], [-0.25, 0.25]);
    refine_offsets = [dx(:), dy(:), dz(:)];  % [8×3]

    % 掩膜删除偏移: 体素角点相对于体素中心的偏移系数
    [dx, dy, dz] = ndgrid([-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]);
    corner_offsets = [dx(:), dy(:), dz(:)];  % [8×3]

    % ═══════════════════════════════════════════════════
    %  4. 预计算各视角投影仿射矩阵 (加速批量投影)
    % ═══════════════════════════════════════════════════
    M_views = cell(n_views, 1);
    r_offsets = zeros(n_views, 1);
    c_offsets = zeros(n_views, 1);
    rho_r = zeros(n_views, 1);
    rho_a = zeros(n_views, 1);
    eps_val = 1e-6;

    for k = 1:n_views
        p = params_list{k};
        M_views{k} = compute_affine_matrix(p);
        rho_r(k) = p.range_resolution;
        rho_a(k) = p.azimuth_resolution;
        Rc = p.altitude / cos(asin(max(min(sin(deg2rad(p.incidence_angle)) * cos(deg2rad(p.azimuth_angle)), 1), -1)));
        r_offsets(k) = p.range_samples / 2 - Rc / p.range_resolution;
        c_offsets(k) = p.azimuth_samples / 2;
    end

    % ═══════════════════════════════════════════════════
    %  5. Phase A — 体素细化 (OR逻辑: 任一视角有能量即保留)
    % ═══════════════════════════════════════════════════

    % ── 5a. 初始化体素网格 ──
    [xv, yv, zv] = ndgrid(...
        voxel_range(1,1):init_voxel_size(1):voxel_range(1,2), ...
        voxel_range(2,1):init_voxel_size(2):voxel_range(2,2), ...
        voxel_range(3,1):init_voxel_size(3):voxel_range(3,2));
    voxels = [xv(:), yv(:), zv(:)];          % [M₀×3]
    voxel_sizes = repmat(init_voxel_size, size(voxels, 1), 1);

    if verbose
        fprintf('Phase A — 体素细化 (OR逻辑)\n');
    end

    for refine = 1:max_refine_level
        M = size(voxels, 1);
        any_hit = false(M, 1);  % OR逻辑: 任一视角命中即保留

        for k = 1:n_views
            P_r = M_views{k} * [voxels'; ones(1, M)];
            Xr = P_r(1, :)'; Yr = P_r(2, :)'; Zr = P_r(3, :)';
            Rmin = sqrt(Yr.^2 + Zr.^2 + eps_val^2);

            r_idx = round(Rmin / rho_r(k) + r_offsets(k));
            c_idx = round(Xr  / rho_a(k) + c_offsets(k));

            [Na_k, Nr_k] = size(img_norm{k});
            r_idx = max(1, min(r_idx, Nr_k));
            c_idx = max(1, min(c_idx, Na_k));

            idx_linear = sub2ind([Na_k, Nr_k], c_idx, r_idx);
            mask_val = mask{k}(idx_linear);
            energy_val = img_norm{k}(idx_linear) .* mask_val;

            any_hit = any_hit | (energy_val > 0);  % OR合并
        end

        valid = any_hit;
        voxels      = voxels(valid, :);
        voxel_sizes = voxel_sizes(valid, :);
        M_new = size(voxels, 1);

        if verbose
            fprintf('  细化 %d/%d: %d → %d 体素\n', refine, max_refine_level, M, M_new);
        end

        if M_new == 0
            if verbose
                fprintf('  无有效体素，终止重建\n');
            end
            points_final  = [];
            points_energy = [];
            return;
        end

        % 细化: 将每个体素8等分
        if refine < max_refine_level
            can_refine = any(voxel_sizes > min_voxel_size, 2);
            if any(can_refine)
                max_sub = M_new * 8;
                new_voxels      = zeros(max_sub, 3);
                new_voxel_sizes = zeros(max_sub, 3);
                cnt = 0;
                for vi = 1:M_new
                    if any(voxel_sizes(vi, :) > min_voxel_size)
                        ctr = voxels(vi, :);
                        sz  = voxel_sizes(vi, :) / 2;
                        sub = ctr + refine_offsets .* sz;
                        new_voxels(cnt+1:cnt+8, :) = sub;
                        new_voxel_sizes(cnt+1:cnt+8, :) = repmat(sz, 8, 1);
                        cnt = cnt + 8;
                    else
                        cnt = cnt + 1;
                        new_voxels(cnt, :) = voxels(vi, :);
                        new_voxel_sizes(cnt, :) = voxel_sizes(vi, :);
                    end
                end
                voxels      = new_voxels(1:cnt, :);
                voxel_sizes = new_voxel_sizes(1:cnt, :);
            end
        end
    end

    % ═══════════════════════════════════════════════════
    %  6. Phase B — 体素选择 (AND逻辑: 反复提取+擦除)
    % ═══════════════════════════════════════════════════
    points_final  = [];
    points_energy = [];

    if verbose
        fprintf('\nPhase B — 体素选择 (AND逻辑, 共 %d 个候选体素)\n', size(voxels, 1));
    end

    for select_iter = 1:max_outer_loops
        % ── 6a. 重新计算所有体素的投票和能量（掩膜可能已更新） ──
        M = size(voxels, 1);
        vote_sum   = zeros(M, 1);
        energy_sum = zeros(M, 1);

        for k = 1:n_views
            P_r = M_views{k} * [voxels'; ones(1, M)];
            Xr = P_r(1, :)'; Yr = P_r(2, :)'; Zr = P_r(3, :)';
            Rmin = sqrt(Yr.^2 + Zr.^2 + eps_val^2);

            r_idx = round(Rmin / rho_r(k) + r_offsets(k));
            c_idx = round(Xr  / rho_a(k) + c_offsets(k));

            [Na_k, Nr_k] = size(img_norm{k});
            r_idx = max(1, min(r_idx, Nr_k));
            c_idx = max(1, min(c_idx, Na_k));

            idx_linear = sub2ind([Na_k, Nr_k], c_idx, r_idx);
            mask_val = mask{k}(idx_linear);
            energy_val = img_norm{k}(idx_linear) .* mask_val;

            vote_sum   = vote_sum   + double(energy_val > 0);
            energy_sum = energy_sum + double(energy_val);
        end

        % ── 6b. 找出满足投票阈值且能量最大的 num_delete 个体素 ──
        qualified = find(vote_sum >= votes_threshold);
        if isempty(qualified)
            if verbose
                fprintf('  选择 %d: 无体素满足投票要求(%d), 终止\n', ...
                    select_iter, votes_threshold);
            end
            break;
        end

        [sorted_energy, sort_idx] = sort(energy_sum(qualified), 'descend');
        n_pick = min(num_delete, length(sorted_energy));

        pick_idx = qualified(sort_idx(1:n_pick));
        top_voxels = voxels(pick_idx, :);
        top_sizes  = voxel_sizes(pick_idx, :);
        top_energy = energy_sum(pick_idx);

        points_final  = [points_final;  top_voxels];
        points_energy = [points_energy; top_energy];

        if verbose
            fprintf('  选择 %d: 选中 %d 个体素 (能量 %.4f~%.4f, 累计 %d)\n', ...
                select_iter, n_pick, min(top_energy), max(top_energy), size(points_final,1));
        end

        % ── 6c. 擦除选中体素的掩膜投影区域 ──
        for i = 1:n_pick
            ctr = top_voxels(i, :);
            sz  = top_sizes(i, :);
            corners = ctr + corner_offsets .* sz;

            for k = 1:n_views
                P_r_c = M_views{k} * [corners'; ones(1, 8)];
                Xr_c = P_r_c(1, :)'; Yr_c = P_r_c(2, :)'; Zr_c = P_r_c(3, :)';
                Rmin_c = sqrt(Yr_c.^2 + Zr_c.^2 + eps_val^2);

                r_c = round(Rmin_c / rho_r(k) + r_offsets(k));
                c_c = round(Xr_c  / rho_a(k) + c_offsets(k));

                [Na_k, Nr_k] = size(img_norm{k});
                r_min = max(1, min(r_c));
                r_max = min(Nr_k, max(r_c));
                c_min = max(1, min(c_c));
                c_max = min(Na_k, max(c_c));

                mask{k}(c_min:c_max, r_min:r_max) = 0;
            end
        end

        % ── 6d. 检查掩膜是否已空 ──
        remaining = 0;
        for k = 1:n_views
            remaining = remaining + sum(mask{k}(:));
        end
        if verbose && mod(select_iter, 10) == 0
            fprintf('  剩余掩膜像素: %d\n', remaining);
        end
        if remaining == 0
            if verbose
                fprintf('  掩膜已完全删除，重建完成。\n');
            end
            break;
        end
    end

    if verbose
        fprintf('\n========================================\n');
        fprintf('重建完成。共 %d 个三维点\n', size(points_final, 1));
        fprintf('========================================\n');
    end
end


% ════════════════════════════════════════════════════════════════
%  辅助函数1: 计算仿射矩阵 M_affine = [R | -R·P_radar]
% ════════════════════════════════════════════════════════════════
function M = compute_affine_matrix(params)
    theta_rad = deg2rad(params.incidence_angle);
    phi_rad   = deg2rad(params.azimuth_angle);
    alpha_rad = deg2rad(params.track_angle);

    sin_beta = sin(theta_rad) * cos(phi_rad);
    sin_beta = max(min(sin_beta, 1), -1);
    beta_rad = asin(sin_beta);
    tan_beta = tan(beta_rad);

    P_radar = [params.altitude * tan_beta * sin(alpha_rad);
               -params.altitude * tan_beta * cos(alpha_rad);
               params.altitude];

    ca = cos(alpha_rad); sa = sin(alpha_rad);
    cb = cos(beta_rad);  sb = sin(beta_rad);

    R = [ca,      sa,      0;
         cb*sa,  -cb*ca,  -sb;
        -sb*sa,   sb*ca,  -cb];

    M = [R, -R * P_radar];  % [3×4]
end




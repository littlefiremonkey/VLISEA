function [points_final, points_energy, exit_info, final_masks] = pso_vlisea(images, params_b, opts)
%PSO_VLISEA  ISEA（原始对比方法）——基于粒子群优化(PSO)的多视角SAR三维重建
%ISEA (original baseline) — multi-view SAR 3D reconstruction based on PSO
%  注：函数名 pso_vlisea 保留以兼容旧调用 / Function name kept for backward compatibility.
%
%  参考文献 / References:
%    [1] Y. Liu, X. Leng, X. Xu, J. Li, K. Ji, "3-D Reconstruction of Ship Targets
%        With Complex Motion by Single-Channel Synthetic Aperture Radar,"
%        IEEE Trans. Geosci. Remote Sens., vol. 64, Art. no. 5207416, 2026.
%        https://doi.org/10.1109/TGRS.2026.3691997
%    [4] J. Kennedy, R. Eberhart, "Particle Swarm Optimization,"
%        Proc. IEEE ICNN, vol. 4, pp. 1942-1948, 1995.
%        https://doi.org/10.1109/ICNN.1995.488968
%    引用格式见项目根目录 REFERENCES.md（IEEE / GB/T 7714 / BibTeX）。
%
%  中文：不预先划分体素空间，而是用"粗网格初筛 + PSO 精化"直接搜索多视角
%  掩膜累加能量最大的三维坐标；擦除该位置的能量掩膜后反复执行，
%  直到剩余能量低于初始总能量的指定比例。
%  English: Instead of pre-partitioning the voxel space, it searches for the
%  3D coordinates maximizing the multi-view masked energy via "coarse-grid
%  screening + PSO refinement", erases the energy mask at that location, and
%  repeats until the residual energy falls below a specified ratio.
%
%  适应性函数: f(x,y,z) = Σ_k mask_k(proj_k(x,y,z)) × img_k(proj_k(x,y,z))
%  即: 所有视角下掩膜处图像能量的累加和 (无投票限制)
%
%  所有粒子的投影评估均为向量化批量运算。
%
%  支持两种调用方式:
%     方式A: pso_vlisea(image_folder, opts)
%     方式B: pso_vlisea(images, params_list, opts)
%
%  opts 参数:
%       .voxel_range       — [3×2] 搜索范围，默认 [-20 20; -20 20; 0 15]
%       .min_voxel_size    — [1×3] 掩膜擦除体素尺寸，默认 [0.2 0.2 0.2]
%       .energy_bar_ratio  — 能量阈值比例，默认 0.1
%       .stop_energy_ratio — 终止能量比例，默认 0.05 (剩余<5%停止)
%       .max_outer_loops   — 最大搜索轮次，默认 500
%       .pso_n_particles   — PSO粒子数，默认 80
%       .pso_max_iter      — PSO最大迭代步数，默认 100
%       .verbose           — 是否显示日志，默认 true
%
%  输出:
%      points_final  — [M×3] 检测到的三维点坐标
%      points_energy — [M×1] 对应能量值
%      exit_info     — 终止原因结构体

    % ═══════════════════════════════════════════════════
    %  0. 解析输入
    % ═══════════════════════════════════════════════════
    if nargin < 2
        error('至少需要2个输入参数');
    end

    if ischar(images) || isstring(images)
        image_folder = char(images);
        if nargin >= 2 && isstruct(params_b)
            opts = params_b;
        else
            opts = struct();
        end
        [images, params_list] = load_sar_images(image_folder);
    elseif iscell(images) && nargin >= 2 && iscell(params_b)
        params_list = params_b;
        if nargin < 3 || isempty(params_b)
            opts = struct();
        end
    else
        error('输入格式错误');
    end

    % ═══════════════════════════════════════════════════
    %  1. 默认参数
    % ═══════════════════════════════════════════════════
    n_views = numel(images);

    def_opts.voxel_range       = [-20 20; -20 20; 0 15];
    def_opts.min_voxel_size    = [0.2, 0.2, 0.2];
    def_opts.energy_bar_ratio  = 0.1;
    def_opts.stop_energy_ratio = 0.05;
    def_opts.max_outer_loops   = 500;
    def_opts.pso_n_particles   = 80;
    def_opts.pso_max_iter      = 100;
    def_opts.verbose           = true;

    if ~exist('opts', 'var') || isempty(opts)
        opts = struct();
    end
    fnames = fieldnames(def_opts);
    for i = 1:numel(fnames)
        if ~isfield(opts, fnames{i})
            opts.(fnames{i}) = def_opts.(fnames{i});
        end
    end

    voxel_range       = opts.voxel_range;
    min_voxel_size    = opts.min_voxel_size;
    energy_bar_ratio  = opts.energy_bar_ratio;
    stop_energy_ratio = opts.stop_energy_ratio;
    max_outer_loops   = opts.max_outer_loops;
    n_particles       = opts.pso_n_particles;
    pso_max_iter      = opts.pso_max_iter;
    verbose           = opts.verbose;

    % ═══════════════════════════════════════════════════
    %  2. 图像归一化 & 能量掩膜
    % ═══════════════════════════════════════════════════
    img_norm = cell(n_views, 1);
    mask     = cell(n_views, 1);

    for k = 1:n_views
        img = double(abs(images{k}));
        mx = max(img(:));
        if mx > 0, img_norm{k} = img / mx; else, img_norm{k} = img; end
        mask{k} = double(img_norm{k} > energy_bar_ratio);
    end

    % 初始总能量
    initial_total_energy = 0;
    for k = 1:n_views
        initial_total_energy = initial_total_energy + sum(img_norm{k}(mask{k} > 0));
    end
    energy_stop = stop_energy_ratio * initial_total_energy;

    if verbose
        fprintf('========================================\n');
        fprintf('ISEA（原始对比方法 / original baseline）三维重建 / 3D Reconstruction\n');
        fprintf('========================================\n');
        fprintf('视角数:           %d\n', n_views);
        fprintf('搜索范围:         [%.1f,%.1f]×[%.1f,%.1f]×[%.1f,%.1f]\n', ...
            voxel_range(1,:), voxel_range(2,:), voxel_range(3,:));
        fprintf('掩膜擦除尺寸:     [%.2f,%.2f,%.2f]\n', min_voxel_size);
        fprintf('终止能量比例:     %.0f%%\n', stop_energy_ratio*100);
        fprintf('PSO粒子数:        %d\n', n_particles);
        fprintf('PSO迭代步数:      %d\n', pso_max_iter);
        fprintf('初始总能量:       %.2f (终止 < %.2f)\n', initial_total_energy, energy_stop);
        fprintf('========================================\n\n');
    end

    % ═══════════════════════════════════════════════════
    %  3. 预计算仿射矩阵
    % ═══════════════════════════════════════════════════
    M_views = cell(n_views, 1);
    r_off   = zeros(n_views, 1);
    c_off   = zeros(n_views, 1);
    rho_r   = zeros(n_views, 1);
    rho_a   = zeros(n_views, 1);
    eps_val = 1e-6;

    for k = 1:n_views
        p = params_list{k};
        M_views{k} = compute_affine_matrix(p);
        rho_r(k) = p.range_resolution;
        rho_a(k) = p.azimuth_resolution;
        beta = asin(max(min(sin(deg2rad(p.incidence_angle)) * cos(deg2rad(p.azimuth_angle)), 1), -1));
        Rc = p.altitude / cos(beta);
        r_off(k) = p.range_samples / 2 - Rc / p.range_resolution;
        c_off(k) = p.azimuth_samples / 2;
    end

    % 角点偏移
    [dx, dy, dz] = ndgrid([-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]);
    corner_off = [dx(:), dy(:), dz(:)];

    % 搜索范围向量
    range_min = voxel_range(:, 1)';
    range_max = voxel_range(:, 2)';
    range_span = range_max - range_min;

    % ═══════════════════════════════════════════════════
    %  4. PSO + 粗网格混合搜索参数
    % ═══════════════════════════════════════════════════
    % 先用粗网格确定候选区域, 再用 PSO 精化
    % 粗网格步长 = min_voxel_size × 3 (覆盖约 1 万候选点)
    search_step = max(min_voxel_size) * 3;
    % 若搜索步长跨度过大, 限制为搜索范围 5%
    search_step = min(search_step, max(range_span) * 0.05);

    % 粗网格位置固定，其各视角投影索引/图像值只与几何有关，预计算以加速外循环
    [gx, gy, gz] = ndgrid(...
        range_min(1):search_step:range_max(1), ...
        range_min(2):search_step:range_max(2), ...
        range_min(3):search_step:range_max(3));
    grid_pts = [gx(:), gy(:), gz(:)];  % [G×3]
    G = size(grid_pts, 1);
    grid_lidx = cell(n_views, 1);
    grid_vals = cell(n_views, 1);
    grid_ones = ones(1, G);
    for k = 1:n_views
        P_r = M_views{k} * [grid_pts'; grid_ones];
        Xr = P_r(1, :)'; Yr = P_r(2, :)'; Zr = P_r(3, :)';
        Rmin = sqrt(Yr.^2 + Zr.^2 + eps_val^2);
        r_idx = round(Rmin / rho_r(k) + r_off(k));
        c_idx = round(Xr / rho_a(k) + c_off(k));
        [Na_k, Nr_k] = size(img_norm{k});
        r_idx = max(1, min(r_idx, Nr_k));
        c_idx = max(1, min(c_idx, Na_k));
        idx_lin = sub2ind([Na_k, Nr_k], c_idx, r_idx);
        grid_lidx{k} = uint32(idx_lin);
        grid_vals{k} = img_norm{k}(idx_lin);
    end
    remaining_energy = initial_total_energy;

    % PSO 评估加速：合并各视角仿射矩阵并拼接图像/掩膜为一维向量，跨视角向量化索引
    M_cat = zeros(4, 3 * n_views);
    Na_row = zeros(1, n_views);
    Nr_row = zeros(1, n_views);
    offsets = zeros(1, n_views);
    img_parts = cell(n_views, 1);
    mask_parts = cell(n_views, 1);
    for k = 1:n_views
        M_cat(:, 3*k-2:3*k) = M_views{k}.';
        [Na_k, Nr_k] = size(img_norm{k});
        Na_row(k) = Na_k;
        Nr_row(k) = Nr_k;
        img_parts{k} = img_norm{k}(:);
        mask_parts{k} = mask{k}(:);
        if k > 1
            offsets(k) = sum(Na_row(1:k-1) .* Nr_row(1:k-1));
        end
    end
    img_flat = vertcat(img_parts{:});
    mask_flat = vertcat(mask_parts{:});
    rho_r_row = rho_r.';  rho_a_row = rho_a.';
    r_off_row = r_off.';  c_off_row = c_off.';

    % 粗网格能量的初始值 + 像素->网格点反向映射（擦除掩膜时增量更新 g_energy）
    g_energy = zeros(G, 1);
    grid_ptr = cell(n_views, 1);
    grid_order = cell(n_views, 1);
    for k = 1:n_views
        g_energy = g_energy + grid_vals{k} .* ...
            mask_flat(offsets(k) + double(grid_lidx{k}));
        idx_k = double(grid_lidx{k});
        num_pix = Na_row(k) * Nr_row(k);
        [s_idx, ord] = sort(idx_k);
        counts = accumarray(s_idx, 1, [num_pix, 1]);
        grid_ptr{k} = uint32([0; cumsum(counts)]);
        grid_order{k} = uint32(ord);
    end

    % PSO 参数
    w_start = 0.9;  w_end = 0.4;  % 惯性权重衰减
    c1 = 1.5;  c2 = 1.5;
    v_max = range_span * 0.15;     % 最大速度

    % ═══════════════════════════════════════════════════
    %  5. 主循环
    % ═══════════════════════════════════════════════════
    points_final  = zeros(max_outer_loops, 3);
    points_energy = zeros(max_outer_loops, 1);
    n_detected = 0;

    for outer = 1:max_outer_loops
        % ── 5a. 检查剩余能量（增量维护） ──
        if remaining_energy < energy_stop
            if verbose
                fprintf('外循环 %d: 剩余能量 %.2f < 终止阈值 %.2f (%.0f%%), 停止\n', ...
                    outer, remaining_energy, energy_stop, remaining_energy/initial_total_energy*100);
            end
            break;
        end

        % ── 5b. 粗网格能量（已随掩膜擦除增量更新，无需重复全网格投影） ──

        % 取能量最高的 n_particles 个网格点作为 PSO 初始位置
        [~, sort_i] = sort(g_energy, 'descend');
        n_init = min(n_particles, numel(sort_i));
        init_pos = grid_pts(sort_i(1:n_init), :);

        % 补充随机粒子到 n_particles 个
        if n_init < n_particles
            n_rand = n_particles - n_init;
            rand_pos = rand(n_rand, 3) .* range_span + range_min;
            init_pos = [init_pos; rand_pos];
        end

        % ── 5c. PSO 局部精化 ──
        pos = init_pos;
        vel = (rand(n_particles, 3) * 2 - 1) .* v_max * 0.3;  % 小初始速度

        pbest_pos = pos;
        pbest_fit = zeros(n_particles, 1);
        gbest_pos = pos(1, :);
        gbest_fit = 0;

        for pso_iter = 1:pso_max_iter
            % 评估所有粒子（跨视角向量化：一次计算全部视角能量并累加）
            hom = [pos, ones(n_particles, 1)];  % [B×4]
            Rall = reshape(hom * M_cat, n_particles, 3, n_views);
            Xr_all = reshape(Rall(:, 1, :), n_particles, n_views);
            Yr_all = reshape(Rall(:, 2, :), n_particles, n_views);
            Zr_all = reshape(Rall(:, 3, :), n_particles, n_views);
            Rmin_all = sqrt(Yr_all.^2 + Zr_all.^2 + eps_val^2);
            r_all = round(Rmin_all ./ rho_r_row + r_off_row);
            c_all = round(Xr_all ./ rho_a_row + c_off_row);
            r_all = max(1, min(r_all, Nr_row));
            c_all = max(1, min(c_all, Na_row));
            idx_all = c_all + (r_all - 1) .* Na_row + offsets;
            energy = sum(img_flat(idx_all) .* mask_flat(idx_all), 2);
            fitness = energy;

            improve = fitness > pbest_fit;
            if any(improve)
                pbest_pos(improve, :) = pos(improve, :);
                pbest_fit(improve)    = fitness(improve);
            end
            [best_f, best_i] = max(pbest_fit);
            if best_f > gbest_fit
                gbest_fit = best_f;
                gbest_pos = pbest_pos(best_i, :);
            end
            if gbest_fit <= 0 || pso_iter == pso_max_iter
                break;
            end

            w = w_start - (w_start - w_end) * pso_iter / pso_max_iter;
            r1 = rand(n_particles, 3);  r2 = rand(n_particles, 3);
            vel = w * vel + c1*r1.*(pbest_pos-pos) + c2*r2.*(gbest_pos-pos);
            vel = max(-v_max, min(v_max, vel));
            pos = pos + vel;
            % 边界反射
            for d = 1:3
                below = pos(:,d) < range_min(d);
                if any(below); pos(below,d) = 2*range_min(d)-pos(below,d); vel(below,d) = -vel(below,d); end
                above = pos(:,d) > range_max(d);
                if any(above); pos(above,d) = 2*range_max(d)-pos(above,d); vel(above,d) = -vel(above,d); end
            end
            pos = max(range_min, min(range_max, pos));
        end

        if gbest_fit <= 0
            if verbose
                fprintf('外循环 %d: PSO 未找到有效位置\n', outer);
            end
            break;
        end

        % ── 5c. 记录结果 ──
        n_detected = n_detected + 1;
        points_final(n_detected, :)  = gbest_pos;
        points_energy(n_detected)    = gbest_fit;

        if verbose
            fprintf('外循环 %3d: PSO %3d步, 位置(%.2f,%.2f,%.2f) 能量=%.4f 剩余=%.1f(%.1f%%)\n', ...
                outer, pso_max_iter, gbest_pos(1), gbest_pos(2), gbest_pos(3), ...
                gbest_fit, remaining_energy, remaining_energy/initial_total_energy*100);
        end

        % ── 5d. 擦除掩膜 ──
        corners = gbest_pos + corner_off .* min_voxel_size;
        for k = 1:n_views
            P_r_c = M_views{k} * [corners'; ones(1, 8)];
            Xr_c = P_r_c(1, :)'; Yr_c = P_r_c(2, :)'; Zr_c = P_r_c(3, :)';
            Rmin_c = sqrt(Yr_c.^2 + Zr_c.^2 + eps_val^2);
            r_c = round(Rmin_c / rho_r(k) + r_off(k));
            c_c = round(Xr_c  / rho_a(k) + c_off(k));
            [Na_k, Nr_k] = size(img_norm{k});
            r_min = max(1, min(r_c)); r_max = min(Nr_k, max(r_c));
            c_min = max(1, min(c_c)); c_max = min(Na_k, max(c_c));
            region_mask = mask{k}(c_min:c_max, r_min:r_max);
            if any(region_mask(:))
                remaining_energy = remaining_energy - ...
                    sum(img_norm{k}(c_min:c_max, r_min:r_max) .* region_mask, 'all');
                mask{k}(c_min:c_max, r_min:r_max) = 0;
                row_idx = (c_min:c_max)';
                col_idx = r_min:r_max;
                local_map = row_idx + (col_idx - 1) * Na_k;
                pix_local = local_map(region_mask > 0);
                flat_idx = offsets(k) + pix_local;
                mask_flat(flat_idx) = 0;
                % 增量更新粗网格能量：扣除投影落在这些被擦除像素上的网格点贡献
                ptr_k = grid_ptr{k};
                ord_k = grid_order{k};
                vals_k = grid_vals{k};
                for pj = 1:numel(pix_local)
                    p = pix_local(pj);
                    a = double(ptr_k(p)) + 1;
                    b = double(ptr_k(p + 1));
                    if b >= a
                        gi = double(ord_k(a:b));
                        g_energy(gi) = g_energy(gi) - vals_k(gi);
                    end
                end
            end
        end
    end

    % 截断多余预分配
    points_final  = points_final(1:n_detected, :);
    points_energy = points_energy(1:n_detected);

    % 终止原因
    exit_info = struct();
    exit_info.outer_iters = outer;
    exit_info.n_points    = n_detected;
    exit_info.remaining_energy = remaining_energy;
    exit_info.initial_energy   = initial_total_energy;

    final_masks = mask;

    if verbose
        fprintf('\n========================================\n');
        fprintf('重建完成。');
        if remaining_energy < energy_stop
            fprintf(' 剩余能量低于终止阈值。\n');
        else
            fprintf(' 达到最大外循环数 %d。\n', max_outer_loops);
        end
        fprintf('检测到 %d 个三维点, 耗时 %.2fs\n', n_detected);
        fprintf('========================================\n\n');
    end
end


% ════════════════════════════════════════════════════════════════
%  辅助函数: 仿射矩阵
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
    R = [ca, sa, 0; cb*sa, -cb*ca, -sb; -sb*sa, sb*ca, -cb];
    M = [R, -R * P_radar];
end

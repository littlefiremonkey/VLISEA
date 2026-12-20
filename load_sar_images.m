function [images, params_list] = load_sar_images(folder_path, opts)
%LOAD_SAR_IMAGES  从文件夹加载SAR图像并解析文件名中的成像参数
%Load SAR images from a folder and parse imaging parameters from filenames
%
%  参考文献 / References:
%    [1] Y. Liu, X. Leng, X. Xu, J. Li, K. Ji, "3-D Reconstruction of Ship Targets
%        With Complex Motion by Single-Channel Synthetic Aperture Radar,"
%        IEEE Trans. Geosci. Remote Sens., vol. 64, Art. no. 5207416, 2026.
%        https://doi.org/10.1109/TGRS.2026.3691997
%    旧格式（Mstar_T72 等）来自 MSTAR 公开实测数据。
%    引用格式见项目根目录 REFERENCES.md（IEEE / GB/T 7714 / BibTeX）。
%   输入:
%       folder_path — 图像文件夹路径
%       opts        — 可选结构体:
%           .default_altitude   — SAR-CAD renders 缺少高度字段时的平台高度（默认 10000 m）
%           .remove_background  — 是否对 SAR-CAD renders 估计并扣除固定地面背景（默认 true）
%   输出:
%       images      — {n×1} 元胞数组，每个元素为 [Na×Nr] 幅度图像矩阵
%       params_list — {n×1} 元胞数组，每个元素为成像参数结构体
%
%   支持两种文件名格式:
%   1) 旧格式: inc_{θ}-track_{α}-height_{H}-squint_{φ}-rr_{ρr}-ar_{ρa}.png
%   2) SAR-CAD renders: <prefix>_inc{θ}_trk{α}_az{φ}_{W}x{H}_{res}m_cos{p}.png
%      其中 W=Nr（距离向采样数）、H=Na（方位向采样数）、res 同时作为距离/方位分辨率。
%   文件名中的 n 前缀表示负数, 如 n30 = -30

    if nargin < 2 || isempty(opts)
        opts = struct();
    end
    if ~isfield(opts, 'default_altitude'),  opts.default_altitude = 10000; end
    if ~isfield(opts, 'remove_background'), opts.remove_background = true;  end

    ext_list = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'};

    file_list = [];
    for e = 1:numel(ext_list)
        files = dir(fullfile(folder_path, ['*', ext_list{e}]));
        file_list = [file_list; files]; %#ok<AGROW>
    end

    if isempty(file_list)
        error('文件夹中未找到图像文件: %s', folder_path);
    end

    [~, sort_idx] = sort({file_list.name});
    file_list = file_list(sort_idx);

    n_files = numel(file_list);
    images      = cell(n_files, 1);
    params_list = cell(n_files, 1);

    legacy_pattern = 'inc_([n\d.]+)-track_([n\d.]+)-height_(\d+)-squint_([n\d.]+)-rr_([\d.]+)-ar_([\d.]+)\.';
    render_pattern = '_inc([n\d.]+)_trk([n\d.]+)_az([n\d.]+)_(\d+)x(\d+)_([\d.]+)m_cos[\d.]+\.';

    % 解析带符号数值
    parse_signed = @(s) str2double(regexprep(s, '^n', '-'));

    n_loaded = 0;
    for i = 1:n_files
        fname = file_list(i).name;
        fpath = fullfile(folder_path, fname);

        t_legacy = regexp(fname, legacy_pattern, 'tokens', 'once');
        t_render = regexp(fname, render_pattern, 'tokens', 'once');
        if isempty(t_legacy) && isempty(t_render)
            warning('无法解析文件名(跳过): %s', fname);
            continue;
        end

        img = imread(fpath);
        if size(img, 3) > 1
            img = rgb2gray(img);
        end
        img = double(img);

        is_render = ~isempty(t_render);
        if is_render
            source_format = 'sar_cad_renders';
            t = t_render;
            incidence = parse_signed(t{1});
            track     = parse_signed(t{2});
            squint    = parse_signed(t{3});
            rr = str2double(t{6});
            ar = rr;
            height = opts.default_altitude;

            % SAR-CAD renderer 输出 PNG 形状为 [Nr(行) × Na(列)]；
            % ISEA 约定 images 为 [Na × Nr]（行=方位向 c，列=距离向 r），故转置。
            img = img.';
            [Na, Nr] = size(img);

            % 扣除 SAR-CAD renders 的固定地面背景，避免默认能量阈值把地面当目标
            if opts.remove_background
                bg_vals = img(:);
                [u, ~, idx] = unique(bg_vals);
                bg = u(mode(idx));
                if bg > 0
                    img = max(img - bg, 0);
                end
            end
        else
            source_format = 'legacy';
            t = t_legacy;
            incidence = str2double(t{1});
            track     = parse_signed(t{2});
            height    = str2double(t{3});
            squint    = parse_signed(t{4});
            rr        = str2double(t{5});
            ar        = str2double(t{6});
            [Na, Nr] = size(img);
            % 旧格式（如 Mstar_T72）可能含低电平杂波/噪声背景，用中位数扣除
            if opts.remove_background
                bg = median(img(:));
                if bg > 0
                    img = max(img - bg, 0);
                end
            end
        end

        n_loaded = n_loaded + 1;
        images{n_loaded} = img;
        params_list{n_loaded} = struct(...
            'incidence_angle',    incidence, ...
            'azimuth_angle',      squint, ...
            'track_angle',        track, ...
            'altitude',           height, ...
            'range_resolution',   rr, ...
            'azimuth_resolution', ar, ...
            'range_samples',      Nr, ...
            'azimuth_samples',    Na, ...
            'source_format',      source_format);
    end

    images      = images(1:n_loaded);
    params_list = params_list(1:n_loaded);

    fprintf('  加载 %d/%d 个视角图像\n', n_loaded, n_files);
end

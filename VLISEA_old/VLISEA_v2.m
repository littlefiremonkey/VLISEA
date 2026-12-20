function    [points_final,points_energy]=VLISEA_v2(sub_aperture_images,rou_rk,rou_ak)
% addpath(genpath('C:\Users\LIU\Desktop\IET_3D\'));
% 步骤1：参数初始化和设置
% load('(5&-3&4)ship_temp1&points.mat');

n_plane = size(rou_rk,1);
%图像幅度归一化
for i=1:n_plane
    temp1(i,:,:)  = abs(sub_aperture_images{i});
    temp=abs(sub_aperture_images{i});
    maxval = max(temp(:));
    if maxval > 0
        temp1(i,:,:) = temp1(i,:,:) / maxval;
    end
end

na = size(temp1,2);
nr = size(temp1,3);
% roua=0.312; 
% roua=0.336;
roua=0.17423126;
rour=0.3122838;
%roua=1/4/2.4; rour=1;
% roua=0.040160; rour=0.249825;%分辨率（QL-1）

energy_bar_ratio = 0.08;%能量提取阈值
% 掩膜初始化
mask = cell(1, n_plane);
for k = 1:n_plane
    temp_img = squeeze(temp1(k,:,:));
    maxval = max(temp_img(:));
    energy_bar = energy_bar_ratio * maxval;
    mask{k} = double(temp_img > energy_bar);
end

disp(num2str(size(mask)))
for j=1:6
    figure()
    imshow(mask{j});
    daspect([roua rour 1])
end

%
voxel_range     = [-100 100; -100 100; 0 50];
init_voxel_size = [1  , 1  ,  1]*3;
min_voxel_size  = [0.1, 0.1, 0.1];

%----------参数调整----------------
max_refine_level = 3;%细化轮数
num_delete = 1; % 每轮选中的体素数
% VOTES = max(n_plane/2,1);
VOTES = 3;
%----------------------------------

disp("ok4")

points_final  = [];
points_energy = [];

[dx_refine,dy_refine,dz_refine] = ndgrid([-0.25 0.25],[-0.25 0.25],[-0.25 0.25]);
refine_corner_offsets = [dx_refine(:), dy_refine(:), dz_refine(:)];

[dx_mask,dy_mask,dz_mask] = ndgrid([-0.5 0.5],[-0.5 0.5],[-0.5 0.5]);
mask_corner_offsets = [dx_mask(:), dy_mask(:), dz_mask(:)];

neighbor_offsets = [];
for dx = -1:1
    for dy = -1:1
        for dz = -1:1
            neighbor_offsets = [neighbor_offsets; dx, dy, dz];
        end
    end
end

iter = 0;
tic;
while true
    iter = iter + 1;
    disp(['iter' num2str(iter) ]);
    %步骤2：体素细化，得到所有含能量的体素单元集合
    [xv, yv, zv] = ndgrid(voxel_range(1,1):init_voxel_size(1):voxel_range(1,2), ...
                          voxel_range(2,1):init_voxel_size(2):voxel_range(2,2), ...
                          voxel_range(3,1):init_voxel_size(3):voxel_range(3,2));
    voxel_list = [xv(:), yv(:), zv(:)];
    voxel_size = repmat(init_voxel_size, size(voxel_list,1), 1);
    voxel_keys_sorted = sortrows(round(voxel_list, 8), 1:3);
    for refine_level = 1:max_refine_level
        % disp(['refine_level' num2str(refine_level) ]);
        M = size(voxel_list,1);
        vote_mask = zeros(M,1);
        energy_mask = zeros(M,1);
        x_proj = voxel_list * rou_ak';
        y_proj = voxel_list * rou_rk';
        x_idx = round(-x_proj / roua + (na-1)/2 -0);
        y_idx = round(y_proj / rour + (nr)/2);
        x_idx = min(max(x_idx,1),na);
        y_idx = min(max(y_idx,1),nr);
        for k = 1:n_plane
            
            temp_img = squeeze(temp1(k,:,:));
            mask_img = mask{k};
            ind = sub2ind([na nr], x_idx(:,k), y_idx(:,k));
            mask_val = mask_img(ind);
            energy_val = temp_img(ind) .* mask_val;
            vote_mask = vote_mask + (energy_val > 0);
            energy_mask = energy_mask + energy_val;
        end
        valid_idx = find(vote_mask >= VOTES);%找到大于VOTE阈值的体素索引
        voxel_list = voxel_list(valid_idx, :);
        voxel_size = voxel_size(valid_idx,:);
        energy_mask = energy_mask(valid_idx);
        if refine_level < max_refine_level && any(any(voxel_size > min_voxel_size,2))
            M_new = size(voxel_list,1);
            max_sub_voxels = M_new * 8;
            new_voxel_list = zeros(max_sub_voxels, 3);
            new_voxel_size = zeros(max_sub_voxels, 3);
            cnt = 0;
            for vi = 1:M_new
                if any(voxel_size(vi,:) > min_voxel_size)
                    c = voxel_list(vi,:);
                    sz = voxel_size(vi,:) / 2;
                    sub_voxels = c + refine_corner_offsets .* sz;
                    new_voxel_list(cnt+1:cnt+8,:) = sub_voxels;
                    new_voxel_size(cnt+1:cnt+8,:) = repmat(sz,8,1);
                    cnt = cnt + 8;
                else
                    cnt = cnt + 1;
                    new_voxel_list(cnt,:) = voxel_list(vi,:);
                    new_voxel_size(cnt,:) = voxel_size(vi,:);
                end
            end
            voxel_list = new_voxel_list(1:cnt,:);
            voxel_size = new_voxel_size(1:cnt,:);
            voxel_keys_sorted = sortrows(round(voxel_list, 8), 1:3);
        end
    end
    if isempty(voxel_list)
        disp('无有效体素，终止迭代');
        break;
    end
    % 步骤3：找到能量最大num_delete个体素，记录并删除掩膜
    [sorted_energy, idx] = sort(energy_mask, 'descend');
    num_this_round = min(num_delete, length(idx));
    if num_this_round == 0
        break;
    end
    top_idx = idx(1:num_this_round);
    top_voxels = voxel_list(top_idx, :);
    top_voxel_sizes = voxel_size(top_idx,:);
    top_energies = energy_mask(top_idx);
    points_final = [points_final; top_voxels];
    points_energy = [points_energy; top_energies];
    % 删除掩膜（仅对属于voxel_list的邻域体素进行投影删除）
    for i = 1:num_this_round
        center = top_voxels(i,:);
        sz = top_voxel_sizes(i,:);
        neighbor_centers = bsxfun(@plus, center, neighbor_offsets .* sz);
        neighbor_keys = round(neighbor_centers, 8);
        [~, key_idx] = ismember(neighbor_keys, voxel_keys_sorted, 'rows');
        valid_mask = key_idx > 0;
        valid_neighbors = neighbor_centers(valid_mask,:);
        num_valid = size(valid_neighbors,1);
        if num_valid == 0
            continue;
        end
        all_corners = zeros(num_valid * 8, 3);
        for nidx = 1:num_valid
            nb_center = valid_neighbors(nidx,:);
            nb_sz = sz;
            corners = nb_center + mask_corner_offsets .* nb_sz;
            all_corners((nidx-1)*8+1:nidx*8,:) = corners;
        end
        for k = 1:n_plane
            x_proj_corners = all_corners * rou_ak(k,:)';
            y_proj_corners = all_corners * rou_rk(k,:)';
            x_idx_corners = round(-x_proj_corners / roua + (na-1)/2);
            y_idx_corners = round(y_proj_corners / rour + (nr)/2);
            x_idx_reshaped = reshape(x_idx_corners, num_valid, 8);
            y_idx_reshaped = reshape(y_idx_corners, num_valid, 8);
            x_mins_per_neighbor = max(1, min(x_idx_reshaped, [], 2));
            x_maxs_per_neighbor = min(na, max(x_idx_reshaped, [], 2));
            y_mins_per_neighbor = max(1, min(y_idx_reshaped, [], 2));
            y_maxs_per_neighbor = min(nr, max(y_idx_reshaped, [], 2));
            for corner_idx = 1:size(all_corners,1)
                nidx = ceil(corner_idx / 8);
                x_min = x_mins_per_neighbor(nidx);
                x_max = x_maxs_per_neighbor(nidx);
                y_min = y_mins_per_neighbor(nidx);
                y_max = y_maxs_per_neighbor(nidx);
                mask{k}(x_min:x_max, y_min:y_max) = 0;
            end
        end
    end
    % 步骤4：用更新后的掩膜对体素集合重新赋能量（下一轮while自动实现）
    % 步骤5由while终止条件实现
end
toc;


% ===================== RMSE分析 =====================
% if exist('points_rcs','var') && ~isempty(points_rcs) && ~isempty(points_final)
%     % 只取前三列坐标
%     gt_points = points_rcs(:,1:3);
%     recon_points = points_final(:,1:3);
%     % 计算每个重构点到所有真值点的距离，取最小值
%     dists = zeros(size(recon_points,1),1);
%     for i = 1:size(recon_points,1)
%         diff = gt_points - recon_points(i,:);
%         dist_vec = sqrt(sum(diff.^2,2));
%         dists(i) = min(dist_vec);
%     end
%     rmse = sqrt(mean(dists.^2));
%     disp(['RMSE（重构点到真值点最近距离的均方根）: ', num2str(rmse)]);
% else
%     disp('未找到真值点云points_rcs或重构点云points_final，无法计算RMSE。');
% end
% ===================== RMSE分析 END =====================
% 输出能量统计
%disp('重构点能量值：');
% total_energy=sum(points_energy);
% disp(['TOTAL_ENERGY: ' num2str(total_energy)]);
% disp(['POINTS_NUMBER: ' num2str(size(points_final,1))]);
% disp(['AVERAGE_ENERGY: ' num2str(total_energy/size(points_final,1))]);
end

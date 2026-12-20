%%  加载数据
% % clc
% % clear
% addpath(genpath('F:\Glo_Estim_Rot&3D\实验3：（实测）复杂运动舰船_旋转估计&VLISEA（展开ing）\3、VLISEA重建\'))
% addpath(genpath('C:\Users\LIU\Desktop\Glo_Estim_Rot&3D\实验3：（实测）复杂运动舰船_旋转估计&VLISEA（未完成）\'))
% %Sar_rcmc :复值SAR图像；
% % load('E:\数据\Sar数据\高分3号mat数据\高分数据ship1.mat');
% %%% s=imread('E:\数据\实验用切片\复杂运动\subset_8_of_bc1-sp1-slc-vv-20210710t151439-001447-0005a7-01.tif');
% % close all
% %原始数据加载
% % s=imread('E:\数据\实验用切片\复杂运动\subset_6_of_bc1-sp1-slc-vv-20210710t151439-001447-0005a7-01.tif');
% % s=imread('E:\数据\实验用切片\复杂运动\subset_7_of_bc1-sp1-slc-vv-20210710t151439-001447-0005a7-01.tif');
% % s=imread('E:\数据\实验用切片\复杂运动\subset_9_of_bc1-sp1-slc-vv-20210710t151439-001447-0005a7-01.tif');
% s=imread('F:\数据\实验用切片\复杂运动\subset_10_of_bc1-sp1-slc-vv-20210710t151439-001447-0005a7-01.tif');
% ship=double(s);
% Sar_rcmc=ship(:,:,1)+1i*ship(:,:,2);
% figure
% imagesc(abs(Sar_rcmc))
% colormap("hot")
% 
% %有效数据加载
% % load("apeter_ship06.mat")
% % az_spectrum=apeter;
% az_spectrum = fftshift(fft(Sar_rcmc),1);  % 方位频谱数据

%% 多视角子孔径图像获取（分割）


addpath(genpath('F:\Glo_Estim_Rot&3D\实验3：（实测）复杂运动舰船_旋转估计&VLISEA（展开ing）\3、VLISEA重建\'))
addpath(genpath('C:\Users\LIU\Desktop\Glo_Estim_Rot&3D\实验3：（实测）复杂运动舰船_旋转估计&VLISEA（未完成）\'))
% az_spectrum = fftshift(fft(ship2),1); 
az_spectrum = fft(ship2); 
figure
imagesc(abs(az_spectrum))
roua=0.17423126; rour=0.3122838;%分辨率（可通过加载输入）
% roua=0.040160; rour=0.249825;%分辨率（QL-1）
% N_az 方位向点数, N_rg 距离向点数
[N_az,N_rg]=size(az_spectrum);


% 2. 设置子孔径分割相关参数
w    = 0.2;         % 子孔径宽度为原始频谱的10%
step = 0.1;      % 步进为原始频谱的5%
start_ratio=0.00;  % 总频谱起始位置
end_ratio  =1;    % 总频谱结束位置

% 3. 调用函数进行分割
[sub_aperture_images, center_ratios] = split_azimuth_spectrum_partial(az_spectrum, w, step, start_ratio, end_ratio);
% 4. 访问结果
num_subs = length(sub_aperture_images);
fprintf('\n共生成 %d 个子孔径图像\n', num_subs);

% 检查子孔径图像

for num=1:size(sub_aperture_images,2)
    temp=abs(sub_aperture_images{num});
    % imagesc(abs(sub_aperture_images{num}))
    % colormap("hot")
    % grid on; 
    figure();
    imshow(5*(temp)/max(temp(:))) ;
    daspect([roua rour 1]);
    
    %按分辨率调整视图

    % figure
    % imagesc(abs(temp))
    % figure
    % imagesc(abs((ifft(temp))))
    % temp=(sub_aperture_images{num});
    % temp=Unlinear_refocus(ifft(temp),260,430,3);
    % temp0=abs(temp);
    % figure();
    % imshow(5*(temp0)/max(temp0(:))) ;
    % daspect([roua rour 1]);%按分辨率调整视图
end
% close all

%% 投影矩阵参数计算  R(t)、R_sub(t)、Los(t)、Los_sub(t)
% eta=10.3923; %后续通过加载输入
% close all;
eta0=eta;
tt0=center_ratios*eta0;

dt_fai=deg2rad(0.0);
% ps 3.1
% （根据子孔径中心位置和孔径时间）
% 计算子孔径中心时刻的旋转矩阵R(3*3*k)和时间导数矩阵R_sub(3*3*k)


% Ay=0.003;    Ty=8;  Py=-0.25*pi;
% Ap=0.005;    Tp=8;  Pp=-0.125*pi;
% Ar=0.000;    Tr=2.8;  Pr=-0.5*pi;

% Ay=0.0028;    Ty=3.11;  Py=0.2*pi;
% Ap=0.0100;    Tp=7.56;  Pp=0.2*pi;
% Ar=0.0000;    Tr=2.8;  Pr=-0.5*pi;



result_best=[rot_best(1),rot_best(2),rot_best(3),...
             rot_best(4),rot_best(5),rot_best(6),...
             rot_best(7),rot_best(8),rot_best(9)];

Ay=result_best(1);   Ty=result_best(2);   Py=result_best(3);
Ap=result_best(4);    Tp=result_best(5);  Pp=result_best(6);
Ar=result_best(7);    Tr=result_best(8);  Pr=result_best(9);



[R_tot,R_sub]=get_Rt_Rsub(Ay,Ty,Py,Ap,Tp,Pp,Ar,Tr,Pr,tt0,dt_fai);

% ps 3.2
% 计算视线角及其变化率
%平台参数
num_plane=num_subs;
% fai  = deg2rad(0);                           %平台中心方位角
% theta= deg2rad(30);                          %平台俯仰角  
% fai  = deg2rad(-29.2);                           %平台中心方位角
% theta= deg2rad(31.6);                          %平台俯仰角 
fai  = deg2rad(28.8760);                           %平台中心方位角
theta= deg2rad(26.5390);                          %平台俯仰角 

delt_fai=dt_fai;                             %平台方位角（速度）变化率   
delt_theta=deg2rad(0);                       %平台俯仰角（速度）变化率

[LOS, LOS_sub] = get_LOS_LOS_sub(fai, theta, delt_fai, delt_theta,tt0);

% ps 3.3
% 计算（各子孔径中心时刻的）投影矩阵
lambda=0.0556; %载波波长
% lambda=0.017952/1;
[rou_ak , rou_rk]=get_IPVS(R_tot, R_sub,LOS, LOS_sub,lambda);



% tt1=(center_ratios-1)*eta;
% [R_tot,R_sub]=get_Rt_Rsub(Ay,Ty,Py,Ap,Tp,Pp,Ar,Tr,Pr,tt1,dt_fai);
% [LOS, LOS_sub] = get_LOS_LOS_sub(fai, theta, delt_fai, delt_theta,tt1);
% [rou_ak , ~]=get_IPVS(R_tot, R_sub,LOS, LOS_sub,lambda);

% 反投影回各平面进行验证
% if exist('target','var')
%     target_points=target;
% else
%     target_points=[10  0  10;  0  15  0;  15   15 0;  -10 0  0;10  0   0;  0  0 -20;  -15 -15 0;]*5;
% end


[na,nr]=size(sub_aperture_images{1});
% close all
% for num=1:num_plane
%     figure();
%     imagesc(abs(sub_aperture_images{num}))
%     % ylim([5700 6600]) ; xlim([960  1060]) ;
%     ylim([5400 6800]) ; xlim([970  1060]) ;
%     colormap('hot');
%     grid on; 
%     hold on;
% 
%         [f_dopplor_k,range_k,x, y] = ptop(target_points, na, nr, rou_rk(num,:), rou_ak(num,:), roua, rour);
%         xi = (x); yi = (y);
%         coords(:,:,num)=[yi'; xi'];
%         plot(yi, xi, 'bo', 'MarkerSize', 2, 'LineWidth', 1.5);
%         grid on; 
% 
% end



%%

% close all;
gpuCount = gpuDeviceCount;
% gpuCount=0;
addpath('F:\Glo_Estim_Rot&3D\实验3：（实测）复杂运动舰船_旋转估计&VLISEA（展开ing）\3、VLISEA重建\');
% 选择运行版本
if gpuCount > 0
    fprintf('使用 GPU 加速版本 (VLISEA_v3)\n');
    energy_bar_ratio=0.07;
    % [points_final,points_energy]=VLISEA_v2(sub_aperture_images,rou_rk,rou_ak);
    [points_final,points_energy]=VLISEA_v3(sub_aperture_images,rou_rk,rou_ak,roua,rour,energy_bar_ratio);
else
    fprintf('使用 CPU 版本 (VLISEA_v2)\n');
    [points_final,points_energy]=VLISEA_v2(sub_aperture_images,rou_rk,rou_ak);
    % [points_final,points_energy]=VLISEA(sub_aperture_images,rou_rk,rou_ak);
end

% close all

% 步骤6：输出所有记录的体素坐标和能量
figure;
scatter3(points_final(:,1), points_final(:,2), points_final(:,3), 30, points_energy, 'filled', 'DisplayName', 'Result of VOXEL-ISEA');
axis equal;
hold on;
if exist('target_points','var')
    scatter3(target_points(:,1), target_points(:,2), target_points(:,3), 30, 'ko', 'DisplayName', 'Ground truth','LineWidth',0.03); 
end
colormap('autumn');
colorbar;
hold on;
xlabel('X(m)'); ylabel('Y(m)'); zlabel('Z(m)');
axis equal;
title('Results of VLISEA');
view(3);



%
%绘制pcshow格式点云
% figure()
% pcshow(points_final,'MarkerSize', 100), colormap('jet');


% 绘制重建点云在各子孔径视角投影结果
% for num=1:num_plane
%     figure('Color', 'black');
%     [f_dopplor_k,range_k,x, y] = ptop(points_final, na, nr, rou_rk(num,:), rou_ak(num,:), roua, rour);
%     imagesc(abs(sub_aperture_images{num}));
%     hold on;
%     xii = (x); yii = (y);
%     plot(yii, xii, 'wo', 'MarkerSize', 2, 'LineWidth', 1.5);
%     ax = gca;
%     ax.Color = 'black'; % 设置坐标轴背景为黑色
%     ax.XColor = 'white'; % 设置x轴颜色（包括刻度、标签）为白色
%     ax.YColor = 'white'; % 设置y轴颜色为白色
%     % ylim([0 size(temp,1)]) ; xlim([0 size(temp,2)]) ;
%     daspect([roua rour 1]);%按分辨率调整视图
%     % ylim([5400 6800]) ; xlim([970  1060]) ;
%     grid on; 
% end
for num=1:num_plane
    figure('Color', 'black');
    imagesc(abs(sub_aperture_images{num}))
    grid on; 
    hold on;
    [f_dopplor_k,range_k,x, y] = ptop(points_final, na, nr, rou_rk(num,:), rou_ak(num,:), roua, rour);
    xi = (x); yi = (y);
    % coords(:,:,num)=[yi'; xi'];
    plot(yi, xi, 'ro', 'MarkerSize', 2, 'LineWidth', 1.5);
    grid on; 
    ax = gca;
    ax.Color = 'black'; % 设置坐标轴背景为黑色
    ax.XColor = 'white'; % 设置x轴颜色（包括刻度、标签）为白色
    ax.YColor = 'white'; % 设置y轴颜色为白色
    % daspect([roua rour 1]);%按分辨率调整视图
    grid on;
end

%%
addpath('F:\Glo_Estim_Rot&3D\点云转换gif图像\点云先验约束');
figure
filteredCloud = filterPointCloudWithConstraints(points_final, 0, 0.5);

% pcshow(filteredCloud,'MarkerSize', 300), colormap('jet');
scatter3(filteredCloud(:,1),filteredCloud(:,2),filteredCloud(:,3),30,filteredCloud(:,3),"filled");axis equal;

%%
clear('coords')
% close all;
for num=1:num_plane
   figure('Color', 'black');
     % figure
    % imagesc(abs(sub_aperture_images{num}))
    % % ylim([5700 6600]) ; xlim([960  1060]) ;
    xlim([00 600]) ; ylim([200  1000]) ;
    % colormap('hot');
    grid on; 
    hold on;
        [f_dopplor_k,range_k,x, y] = ptop(filteredCloud, na, nr, rou_rk(num,:), rou_ak(num,:), roua, rour);
        xi = (x); yi = (y);
        coords(:,:,num)=[yi'; xi'];
        plot(yi, xi, 'wo', 'MarkerSize', 2, 'LineWidth', 1.5);
        grid on; 
    ax = gca;
    ax.Color = 'black'; % 设置坐标轴背景为黑色
    ax.XColor = 'white'; % 设置x轴颜色（包括刻度、标签）为白色
    ax.YColor = 'white'; % 设置y轴颜色为白色
    view(0,-90);
end
function [rou_ak , rou_rk]=get_IPVS(R_total, R_sub,LOS, LOS_sub,lambda)
%% -----------------------------------------------------------%
%计算成像平面的投影向量
%输入:  num_plane 个平面对应时刻的:
%   R_total      : 3×3×n 组合旋转矩阵
%   R_sub        : 3×3×n 计算得到的R_sub矩阵
%   LOS          : 视线角矩阵 (n×3)
%   LOS_sub      : 视线角变化率矩阵 (n×3)
%   lambda       : 波长 (float)
%-----------------------------------------------------------%

%投影向量包括：平台的作用  和  目标的作用两部分
%rou_a(t) = rouas(t) + rou_al(t)
%rou_r(t) = rours(t) + rou_rl(t)
% 合并处理：
%rou_ak=2/lambda*[LOS_sub(t)*R_total(t)]
%rou_rk=-1*[LOS(t)*R_total(t)]

n=size(LOS,1); %有多少个要计算的（子孔径中心）时刻

for i=1:n
    %距离向投影向量
    rou_rk(i,:)=-1*LOS(i,:)*R_total(:,:,i);
    %方位向投影向量
    % rou_ak(i,:)=2/lambda*((LOS_sub(i,:)*R_total(:,:,i)+LOS(i,:)*R_sub(:,:,i)))+[0 1 0]*3/5;
    rou_ak(i,:)=2/lambda*((LOS_sub(i,:)*R_total(:,:,i)+LOS(i,:)*R_sub(:,:,i)))+[0 1 0];
    % rou_ak(i,:)=2/lambda*((LOS_sub(i,:)*R_total(:,:,i)+LOS(i,:)*R_sub(:,:,i)));


end

end


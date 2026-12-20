function [LOS, LOS_sub] = get_LOS_LOS_sub(Phi0, theta0, delt_Phi, delt_theta,tt0)
% 计算SAR雷达平台的视线角及其变化率（向量化实现）
% 输入:
%   Phi0        : 初始方位角 (弧度)
%   theta0      : 初始俯视角 (弧度)
%   t           : 时间向量 (1×n)
%   delt_Phi    : 方位角间隔向量 (1×n)
%   delt_theta  : 俯视角间隔向量 (1×n)

% 输出:
%   LOS         : 视线角矩阵 (n×3)
%   LOS_sub     : 视线角变化率矩阵 (n×3)
%----------------------------------------------------------------

% 计算每个时刻的方位角和俯视角
Phi   = Phi0    + delt_Phi   * tt0;
theta = theta0  + delt_theta * tt0;

% 计算视线角LOS (n×3)
% 使用三角函数的元素级运算
st = sin(theta);
ct = cos(theta);
sp = sin(Phi);
cp = cos(Phi);
d_th  = delt_theta;%入射角关于时间的导数
d_p   = delt_Phi;  %方位角关于时间的导数


% 调试
% disp(['Size st =' num2str(size(st))])
% disp(['Size ct =' num2str(size(ct))])
% disp(['Size sp =' num2str(size(sp))])
% disp(['Size cp =' num2str(size(cp))])

LOS = [st .* cp;    % x分量
       st .* sp;    % y分量
       ct]' ;       % z分量 (转置为n×3)
% ----------------------------------------------------------------
% 计算LOS_sub (n×3)
comp1 = ct.*cp*d_th-st.*sp*d_p;
comp2 = ct.*sp*d_th+st.*cp*d_p;
comp3 = -st*d_th;

% 组合结果
LOS_sub = [comp1; comp2; comp3]';


LOS = -[ st .* cp;    % x分量
        st .* sp;     % y分量
        -ct]' ;       % z分量 (转置为n×3)
comp1 = ct.*cp*d_th-st.*sp*d_p;
comp2 = ct.*sp*d_th+st.*cp*d_p;
comp3 = st*d_th;
% 组合结果
LOS_sub = -[comp1; comp2; comp3]';

end
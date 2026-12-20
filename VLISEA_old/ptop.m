function [ f_dopplor_k,range_k,x, y] = ptop(P, na, nr, rou_rk, rou_ak, roua, rour)
    % P: 三维点
    % rou_ak/rou_rk: 当前平面的投影向量（1*3）
    % roua/rour: 分辨率
    f_dopplor_k =  P * rou_ak' ; % 第i个平面的方位向投影
    range_k     =  P * rou_rk'  ; % 第i个平面的距离向投影
    % 将物理量转为图像坐标（以图像中心为零点）
    x = -f_dopplor_k / roua + (na-1)/2;
    y = range_k     / rour + (nr)/2;
end
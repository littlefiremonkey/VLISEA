%%子孔径中心时刻的旋转矩阵和旋转矩阵导数计算
function  [R_tot,dR_dt]=get_Rt_Rsub(Ay,Ty,Py,Ap,Tp,Pp,Ar,Tr,Pr,tt0,delt_fai)
% 偏航旋转的幅度、周期、相位Ay,Ty,Py
% 俯仰旋转的幅度、周期、相位Ap,Tp,Pp
% 横滚旋转的幅度、周期、相位Ar,Tr,Pr
% tt0      : 子孔径中心时刻序列；

%定义采样时刻向量（只采序列子孔径的中心时刻即可）
ta=tt0;
Na=length(ta);

max_yaw  =(Ay);    omiga_yaw  =Ty; phi_yaw=Py;
max_pitch=(Ap);  omiga_pitch=Tp; phi_pitch=Pp;
max_roll =(Ar);   omiga_roll =Tr; phi_roll=Pr;



% 计算各时刻的旋转角度（正弦分布）
yaw   = max_yaw   * sin(2*pi/omiga_yaw   * ta + phi_yaw) + delt_fai * ta;
pitch = max_pitch * sin(2*pi/omiga_pitch * ta + phi_pitch);
roll  = max_roll  * sin(2*pi/omiga_roll  * ta + phi_roll);
% 计算角度对时间的导数
dyaw_dt   =  max_yaw * (2*pi/omiga_yaw)   * cos(2*pi*ta/omiga_yaw   + phi_yaw) + delt_fai;
dpitch_dt =max_pitch * (2*pi/omiga_pitch) * cos(2*pi*ta/omiga_pitch + phi_pitch);
droll_dt  = max_roll * (2*pi/omiga_roll)  * cos(2*pi*ta/omiga_roll  + phi_roll);


figure;
plot(yaw/pi*180,'LineWidth',1); hold on;          %偏航角度变化曲线
plot(roll/pi*180,'LineWidth',1); hold on;         %横滚角度变化曲线
plot(pitch/pi*180,'LineWidth',1);                  %俯仰角度变化曲线
xlabel('Time (s)');ylabel('Degree (°)')
title('三维旋转角度变化');
legend('Yaw','Roll','Pitch')

% 初始化输出矩阵
R_tot = zeros(3, 3, Na);
dR_dt = zeros(3, 3, Na);

for t = 1:Na
    % 构建旋转矩阵
    cy = cos(yaw(t));    sy = sin(yaw(t));
    cp = cos(pitch(t));  sp = sin(pitch(t));
    cr = cos(roll(t));   sr = sin(roll(t));

    R_x(:,:,t) = [1,   0,    0;
                  0,  cr,  -sr;
                  0,  sr,   cr;];
    R_y(:,:,t) = [cp,   0,    sp;
                  0,    1,     0;
                  -sp,  0,   cp;];
    R_z(:,:,t) = [cy,   -sy,    0;
                  sy,   cy,     0;
                  0,     0,     1;];
    % 绕Z-Y-X顺序的旋转矩阵
    R_tot(:,:,t) = R_z(:,:,t)*R_y(:,:,t)*R_x(:,:,t);

    %-----------------------------------------------------------------
    % 提取当前时刻的角度导数
    % cdy=cos(yaw(t));  sdy=sin(yaw(t)); 
    % cdp=cos(pitch(t)); sdp=sin(pitch(t)); 
    % cdr=cos(roll(t));  sdr=sin(roll(t));
    dR_r(:,:,t) = [0,  cr*sp*cy+sr*sy,   -sr*sp*cy+cr*sy;
                   0,  cr*sp*sy-sr*sy,   -sr*sp*sy-cr*cy;
                   0,      cr*cp,             -sr*cp;    ];
    dR_p(:,:,t) = [-sp*cy,    sr*cp*cy,    cr*cp*cy;
                   -sp*sy,    sr*cp*sy,    cr*cp*sy;
                   -cp,        -sr*sp,     -cr*sp;  ];
    dR_y(:,:,t) = [-cp*sy,   -sr*sp*sy-cr*cy,   -cr*sp*sy+sp*cy;
                    cp*cy,   sr*sp*cy-cr*sy,    cr*sp*cy+sr*sy ;
                     0,           0,                   0;       ];
    % 计算旋转矩阵的导数
    dR_dt(:,:,t) =   droll_dt(t).*dR_r(:,:,t)  + dpitch_dt(t).*dR_p(:,:,t)  +  dyaw_dt(t).*dR_y(:,:,t);
end
end
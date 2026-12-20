function pso_vlisea_gui()
%PSO_VLISEA_GUI  VLISEA 统一三维重建可视化平台 / Unified visualization platform for VLISEA
%  SAR多视图三维重建 / SAR Multi-view 3D Reconstruction
%
%  参考文献 / References:
%    [1] Y. Liu, X. Leng, X. Xu, J. Li, K. Ji, "3-D Reconstruction of Ship Targets
%        With Complex Motion by Single-Channel Synthetic Aperture Radar,"
%        IEEE Trans. Geosci. Remote Sens., vol. 64, Art. no. 5207416, 2026.
%        https://doi.org/10.1109/TGRS.2026.3691997
%    引用格式见项目根目录 REFERENCES.md（IEEE / GB/T 7714 / BibTeX）。
%  支持两种方法 / Two methods are supported:
%    1) VLISEA（主方法 / Main method）：training-free 物理核心 + 由粗到细八叉树细化（Python）
%       training-free physics core + coarse-to-fine octree refinement (Python)
%    2) ISEA（原始对比方法 / Original baseline）：基于粒子群优化 PSO 的 MATLAB 实现
%       PSO-based MATLAB implementation (original baseline)
%  支持真实数据 / 仿真数据；加载数据后自动估计搜索范围，可手动修改；
%  重建完成后可在“视角对比”查看各视角原始图像、剩余能量与剩余掩膜。
%  Supports real/simulated data; search bounds are estimated automatically after
%  loading and can be edited manually; after reconstruction, the "View Comparison"
%  tab shows each view's original image, residual energy, and residual mask.
%  注：函数名 pso_vlisea_gui 保留以兼容旧调用 / Function name kept for compatibility.

    G = struct();
    G.images={}; G.params_list={}; G.pts=[]; G.eng=[]; G.masks={};
    G.initial_masks={}; G.res_ratio=[]; G.target_pts=[]; G.n_views=0;
    G.mode='sim'; G.running=false; G.method='latest';
    G.stl_faces=[]; G.stl_verts=[]; G.stl_patch=[]; G.stl_verts0=[];

    % ════════════════════════════════════════════
    %  主窗口
    % ════════════════════════════════════════════
    fig = uifigure('Name','VLISEA  SAR多视图三维重建 / SAR Multi-view 3D Reconstruction', ...
        'Position',[40,20,1210,820], 'Resize','off', ...
        'Color',[0.94,0.95,0.97]);

    top = uipanel(fig, 'Position',[0,775,1210,45], ...
        'BackgroundColor',[0.18,0.30,0.50], 'BorderType','none');
    uilabel(top, 'Text','VLISEA  SAR多视图三维重建 / SAR Multi-view 3D Reconstruction  (VLISEA / ISEA)', ...
        'Position',[18,5,1120,34], 'FontSize',16, 'FontWeight','bold', ...
        'FontColor',[1,1,1]);

    % ════════════════════════════════════════════
    %  左侧面板
    % ════════════════════════════════════════════
    left = uipanel(fig, 'Position',[8,8,345,760], ...
        'BackgroundColor',[1,1,1], 'BorderType','none');

    % ---- 模式切换 ----
    mode_p = uipanel(left, 'Position',[6,716,333,38], ...
        'BorderType','none', 'BackgroundColor',[1,1,1]);
    mode_g = uigridlayout(mode_p, [1,2], 'Padding',[0,0,0,0], ...
        'ColumnWidth',{'1x','1x'});
    btn_sim = uibutton(mode_g, 'Text','  仿真实验 / Sim', 'FontSize',12, ...
        'FontWeight','bold', 'BackgroundColor',[0.20,0.40,0.65], 'FontColor',[1,1,1]);
    btn_real= uibutton(mode_g, 'Text','  真实数据 / Real', 'FontSize',12, ...
        'FontWeight','bold', 'BackgroundColor',[0.55,0.55,0.60], 'FontColor',[1,1,1]);

    % ---- 仿真参数 ----
    sim_p = uipanel(left, 'Title','仿真参数 / Simulation', ...
        'FontSize',11, 'FontWeight','bold', ...
        'BackgroundColor',[1,1,1], 'BorderType','line', ...
        'HighlightColor',[0.30,0.50,0.70], ...
        'Scrollable','on', 'AutoResizeChildren','off');
    sim_box = uipanel(sim_p, 'BorderType','none', 'BackgroundColor',[1,1,1], ...
        'Units','pixels', 'Position',[1, 1, 320, 240]);
    sim_l = uigridlayout(sim_box, [7,2], 'Padding',[8,2,8,2], ...
        'ColumnWidth',{90,'1x'}, 'RowHeight',repmat({26},1,7));

    add_lbl(sim_l,1,'点阵样式');
    dd_style = uidropdown(sim_l, 'Items', ...
        {'立方体框架','十字架','L形','随机点','自定义'}, ...
        'Value','立方体框架', 'FontSize',10);
    add_lbl(sim_l,2,'点数');       fld_npt=uieditfield(sim_l,'numeric','Value',8,    'Limits',[1,10000],'FontSize',10);
    add_lbl(sim_l,3,'视角数');     fld_nvw=uieditfield(sim_l,'numeric','Value',8,    'Limits',[1,64],   'FontSize',10);
    add_lbl(sim_l,4,'入射角(°)');  fld_inc=uieditfield(sim_l,'text',   'Value','60, 75','FontSize',10);
    add_lbl(sim_l,5,'航迹角(°)');  fld_trk=uieditfield(sim_l,'text',   'Value','0:45:315','FontSize',10);
    add_lbl(sim_l,6,'高度(m)');    fld_alt=uieditfield(sim_l,'numeric','Value',10000,'FontSize',10);
    add_lbl(sim_l,7,'分辨率/像素'); fld_res=uieditfield(sim_l,'numeric','Value',0.2, 'FontSize',10);
    fld_sz = uieditfield(sim_l,'text','Value','124×124','FontSize',10);

    % ---- 重建参数（含方法选择、范围、两种方法参数） ----
    rec_p = uipanel(left, 'Title','重建参数 / Reconstruction', ...
        'FontSize',11, 'FontWeight','bold', ...
        'BackgroundColor',[1,1,1], 'BorderType','line', ...
        'HighlightColor',[0.30,0.50,0.70], ...
        'Scrollable','on', 'AutoResizeChildren','off');
    rec_box = uipanel(rec_p, 'BorderType','none', 'BackgroundColor',[1,1,1], ...
        'Units','pixels', 'Position',[1, 1, 320, 360]);
    rec_l = uigridlayout(rec_box, [12,2], 'Padding',[8,2,8,2], ...
        'ColumnWidth',{120,'1x'}, 'RowHeight',repmat({26},1,12));

    add_lbl(rec_l,1,'重建方法');
    dd_method = uidropdown(rec_l, 'Items', ...
        {'VLISEA（物理核心+八叉树）','ISEA（原始对比方法）'}, ...
        'Value','VLISEA（物理核心+八叉树）', 'FontSize',10);

    add_lbl(rec_l,2,'X范围(m)'); fld_rx=uieditfield(rec_l,'text','Value','-7.4~7.4','FontSize',10);
    add_lbl(rec_l,3,'Y范围(m)'); fld_ry=uieditfield(rec_l,'text','Value','-7.4~7.4','FontSize',10);
    add_lbl(rec_l,4,'Z范围(m)'); fld_rz=uieditfield(rec_l,'text','Value','0~12','FontSize',10);
    add_lbl(rec_l,5,'掩膜/体素(m)'); fld_vsz=uieditfield(rec_l,'numeric','Value',0.2,'Limits',[0.005,2],'FontSize',10);
    add_lbl(rec_l,6,'能量阈值');  fld_ebr=uieditfield(rec_l,'numeric','Value',0.05,'Limits',[0.001,0.5],'FontSize',10);
    add_lbl(rec_l,7,'终止比例');  fld_ser=uieditfield(rec_l,'numeric','Value',0.05,'Limits',[0.0001,0.5],'FontSize',10);
    add_lbl(rec_l,8,'八叉树轮数'); fld_oct=uieditfield(rec_l,'numeric','Value',1,'Limits',[0,4],'FontSize',10);
    add_lbl(rec_l,9,'最大点数');  fld_mpt=uieditfield(rec_l,'numeric','Value',6000,'Limits',[100,500000],'FontSize',10);
    add_lbl(rec_l,10,'PSO粒子数'); fld_nps=uieditfield(rec_l,'numeric','Value',80,'Limits',[10,500],'FontSize',10);
    add_lbl(rec_l,11,'PSO迭代数'); fld_ips=uieditfield(rec_l,'numeric','Value',60,'Limits',[5,500],'FontSize',10);
    add_lbl(rec_l,12,'最大外循环'); fld_mlp=uieditfield(rec_l,'numeric','Value',1000,'Limits',[10,10000],'FontSize',10);

    % ---- 按钮 ----
    btn_box = uipanel(left, 'BorderType','none', 'BackgroundColor',[1,1,1], ...
        'Position',[6,56,333,66]);
    btn_g = uigridlayout(btn_box, [2,2], 'RowHeight',{30,30}, ...
        'Padding',[0,0,0,0], 'ColumnWidth',{'1x','1x'});
    btn_run = uibutton(btn_g, 'Text','运行重建 / Run', 'FontSize',12, ...
        'FontWeight','bold', 'BackgroundColor',[0.16,0.62,0.28], 'FontColor',[1,1,1]);
    btn_save= uibutton(btn_g, 'Text','保存结果 / Save', 'FontSize',12, ...
        'FontWeight','bold', 'BackgroundColor',[0.32,0.42,0.62], 'FontColor',[1,1,1], ...
        'Enable','off');
    btn_stl = uibutton(btn_g, 'Text','导入STL / Load', 'FontSize',12, ...
        'FontWeight','bold', 'BackgroundColor',[0.55,0.35,0.65], 'FontColor',[1,1,1], ...
        'Enable','off');
    btn_stl_clr = uibutton(btn_g, 'Text','清除STL / Clear', 'FontSize',12, ...
        'FontWeight','bold', 'BackgroundColor',[0.45,0.45,0.50], 'FontColor',[1,1,1], ...
        'Enable','off');

    % ---- STL位姿变换面板 ----
    xform_p = uipanel(left, 'Title','STL 位姿变换 / Pose', ...
        'FontSize',10, 'FontWeight','bold', ...
        'BackgroundColor',[1,1,1], 'BorderType','line', ...
        'HighlightColor',[0.55,0.35,0.65], 'Visible','off', ...
        'Position',[6, 6, 333, 106]);
    xf_g = uigridlayout(xform_p, [3, 6], 'Padding',[4,2,4,2], ...
        'RowHeight',{24, 24, 24}, ...
        'ColumnWidth',{48, 48, 48, 48, 48, 60});
    uilabel(xf_g,'Text','旋转(°)','FontSize',9,'FontWeight','bold','HorizontalAlignment','right');
    fld_rx_=uieditfield(xf_g,'numeric','Value',0,'FontSize',9);
    fld_ry_=uieditfield(xf_g,'numeric','Value',0,'FontSize',9);
    fld_rz_=uieditfield(xf_g,'numeric','Value',0,'FontSize',9);
    uilabel(xf_g,'Text','','FontSize',9);
    btn_xf_apply = uibutton(xf_g,'Text','应用','FontSize',10,'FontWeight','bold',...
        'BackgroundColor',[0.16,0.55,0.65],'FontColor',[1,1,1]);
    uilabel(xf_g,'Text','平移(m)','FontSize',9,'FontWeight','bold','HorizontalAlignment','right');
    fld_tx_=uieditfield(xf_g,'numeric','Value',0,'FontSize',9);
    fld_ty_=uieditfield(xf_g,'numeric','Value',0,'FontSize',9);
    fld_tz_=uieditfield(xf_g,'numeric','Value',0,'FontSize',9);
    uilabel(xf_g,'Text','','FontSize',9);
    btn_xf_reset = uibutton(xf_g,'Text','重置','FontSize',10,'FontWeight','bold',...
        'BackgroundColor',[0.50,0.45,0.45],'FontColor',[1,1,1]);
    uilabel(xf_g,'Text','缩放','FontSize',9,'FontWeight','bold','HorizontalAlignment','right');
    fld_scale=uieditfield(xf_g,'numeric','Value',1,'Limits',[0.01,100],'FontSize',9);
    uilabel(xf_g,'Text','(绕STL中心)','FontSize',8);
    uilabel(xf_g,'Text','','FontSize',9);
    uilabel(xf_g,'Text','','FontSize',9);

    st_lbl = uilabel(left, 'Text','就绪 / Ready', 'FontSize',9, ...
        'Position',[14,116,300,16], 'FontColor',[0.35,0.35,0.40]);

    sim_p.Position = [6, 500, 333, 210];
    rec_p.Position = [6, 142, 333, 348];

    % ════════════════════════════════════════════
    %  右侧面板
    % ════════════════════════════════════════════
    right = uipanel(fig, 'Position',[360,8,842,760], ...
        'BackgroundColor',[1,1,1], 'BorderType','line', ...
        'HighlightColor',[0.80,0.82,0.85]);

    tab_g = uitabgroup(right, 'Position',[4,78,834,678]);
    t3=uitab(tab_g,'Title','3D 点云 / 3D Point Cloud');
    tv=uitab(tab_g,'Title','视角对比（剩余能量）/ View Comparison');

    ax3 = uiaxes(t3, 'Position',[20,20,790,630], ...
        'Color',[0.97,0.97,0.98], 'FontSize',10, 'Box','on');
    grid(ax3,'on'); axis(ax3,'equal'); view(ax3,45,30);
    colormap(ax3,'jet');
    xlabel(ax3,'X (m)'); ylabel(ax3,'Y (m)'); zlabel(ax3,'Z (m)');

    % 视角对比：原图 / 剩余能量 / 剩余掩膜
    vg = uigridlayout(tv, [2,1], 'RowHeight',{28,'1x'}, 'Padding',[4,2,4,2]);
    view_dd = uidropdown(vg, 'Items',{'加载数据后可用 / Load data first'}, ...
        'Value','加载数据后可用 / Load data first', 'FontSize',10);
    vim_g = uigridlayout(vg, [1,3], 'Padding',[0,0,0,0], ...
        'ColumnWidth',{'1x','1x','1x'});
    ax_v = gobjects(1,3);
    for i=1:3
        ax_v(i) = uiaxes(vim_g, 'FontSize',9); colormap(ax_v(i),'hot'); axis(ax_v(i),'equal');
    end
    title(ax_v(1),'原始图像 / Original','FontWeight','bold');
    title(ax_v(2),'剩余能量 / Residual Energy','FontWeight','bold');
    title(ax_v(3),'剩余掩膜 / Residual Mask','FontWeight','bold');

    % 信息栏
    info_p = uipanel(right, 'Position',[4,4,834,68], ...
        'BackgroundColor',[0.96,0.97,0.98], 'BorderType','none');
    info_l = uigridlayout(info_p, [2,6], 'Padding',[10,4,10,4], ...
        'ColumnWidth',{'1x','1x','1x','1x','1x','1x'}, ...
        'RowHeight',{18,18});
    info_v = struct();
    names = {'点数 N','X范围(m)','Y范围(m)','Z范围(m)','能量 E','耗时 t'};
    for i=1:6
        uilabel(info_l,'Text',names{i},'FontSize',9,...
            'FontWeight','bold','FontColor',[0.30,0.33,0.40]);
        info_v.(sprintf('v%d',i))=uilabel(info_l,'Text','--','FontSize',9);
    end

    log_area = uitextarea(fig,'Position',[360,4,842,72], ...
        'FontName','Consolas','FontSize',9,'Editable','off',...
        'BackgroundColor',[0.06,0.06,0.10],'FontColor',[0.15,0.90,0.35],...
        'Value',{'[系统/System] 就绪 / Ready'});

    % ════════════════════════════════════════════
    %  回调
    % ════════════════════════════════════════════
    btn_sim.ButtonPushedFcn =@(~,~) sw('sim');
    btn_real.ButtonPushedFcn=@(~,~) sw('real');
    btn_run.ButtonPushedFcn =@(~,~) run_rec();
    btn_save.ButtonPushedFcn=@(~,~) save_r();
    btn_stl.ButtonPushedFcn    =@(~,~) load_stl();
    btn_stl_clr.ButtonPushedFcn=@(~,~) clear_stl();
    btn_xf_apply.ButtonPushedFcn =@(~,~) apply_xform();
    btn_xf_reset.ButtonPushedFcn =@(~,~) reset_xform();
    view_dd.ValueChangedFcn =@(~,~) show_vw();
    dd_method.ValueChangedFcn =@(~,~) method_changed();

    function method_changed()
        if contains(dd_method.Value,'VLISEA')
            G.method='latest';
            log('[方法/Method] VLISEA：物理核心 + 八叉树细化 / physics core + octree refinement');
        else
            G.method='pso';
            log('[方法/Method] ISEA：原始对比方法 / original baseline (PSO-refined)');
        end
    end

    function sw(m)
        G.mode=m;
        if strcmp(m,'sim')
            btn_sim.BackgroundColor=[0.20,0.40,0.65];
            btn_real.BackgroundColor=[0.55,0.55,0.60];
            sim_p.Visible='on';
            sim_p.Position=[6, 500, 333, 210];
            rec_p.Position=[6, 142, 333, 348];
            rec_box.Position=[1, 1, 320, 360];
            btn_box.Position=[6, 56, 333, 66];
            btn_stl.Enable='off'; btn_stl_clr.Enable='off';
            xform_p.Visible='off'; clear_stl();
            log('[模式/Mode] 仿真实验 / Simulation');
        else
            btn_sim.BackgroundColor=[0.55,0.55,0.60];
            btn_real.BackgroundColor=[0.20,0.40,0.65];
            sim_p.Visible='off';
            rec_p.Position=[6, 142, 333, 568];
            rec_box.Position=[1, 1, 320, 360];
            btn_box.Position=[6, 56, 333, 66];
            btn_stl.Enable='off'; btn_stl_clr.Enable='off';
            xform_p.Visible='off'; clear_stl();
            log('[模式/Mode] 真实数据 - 选择文件夹 / Real data - select folder');
            pick();
        end
    end

    function pick()
        render_root = fullfile(getenv('USERPROFILE'),'Desktop','SAR-CAD','renders');
        if ~isfolder(render_root), render_root = pwd; end
        folder=uigetdir(render_root,'选择SAR图像文件夹');
        if folder==0, return; end
        try
            [im,pm]=load_sar_images(folder);
            G.images=im; G.params_list=pm; G.n_views=length(im);
            items=cell(G.n_views,1);
            for i=1:G.n_views
                items{i}=sprintf('视角%d inc=%.0f° trk=%.0f°',i,pm{i}.incidence_angle,pm{i}.track_angle);
            end
            view_dd.Items=items; view_dd.Value=items{1};
            if isfield(pm{1},'source_format') && strcmp(pm{1}.source_format,'sar_cad_renders')
                fld_vsz.Value = 0.02;
                fld_mlp.Value = 6000;
                log(sprintf('[加载/Load] %d个视角 / views (SAR-CAD renders, 已扣除固定地面背景 / ground background removed): %s',G.n_views,folder));
            else
                log(sprintf('[加载/Load] %d个视角 / views: %s',G.n_views,folder));
            end
            apply_auto_bounds();
        catch ME
            uialert(fig,ME.message,'加载失败 / Load failed');
            log(sprintf('[错误/Error] %s',ME.message));
        end
    end

    % ---------------- 自适应场景范围 ----------------
    function in_mat = save_bridge_input()
        V = numel(G.images);
        [Na,Nr] = size(G.images{1});
        images_stack = zeros(Na, Nr, V);
        inc = zeros(V,1); trk = zeros(V,1); az = zeros(V,1); alt = zeros(V,1);
        rr = zeros(V,1); ar = zeros(V,1); na = zeros(V,1); nr = zeros(V,1);
        for k=1:V
            imk = double(G.images{k});
            if size(imk,1) ~= Na || size(imk,2) ~= Nr
                images_stack = [];
                break;
            end
            images_stack(:,:,k) = imk;
            p = G.params_list{k};
            inc(k)=p.incidence_angle; trk(k)=p.track_angle;
            if isfield(p,'azimuth_angle'), az(k)=p.azimuth_angle; else, az(k)=0; end
            alt(k)=p.altitude; rr(k)=p.range_resolution; ar(k)=p.azimuth_resolution;
            na(k)=p.azimuth_samples; nr(k)=p.range_samples;
        end
        if isempty(images_stack)
            error('各视角图像尺寸不一致，无法调用 VLISEA 重建 / Inconsistent image sizes across views; cannot run VLISEA reconstruction');
        end
        in_mat = [tempname, '.mat'];
        azimuth_samples = na; range_samples = nr;
        save(in_mat,'images_stack','inc','trk','az','alt','rr','ar', ...
            'azimuth_samples','range_samples');
    end

    function [pyexe, bridge] = bridge_paths()
        deep_root = fullfile(fileparts(mfilename('fullpath')),'deep_vlisea');
        bridge = fullfile(deep_root,'gui_bridge.py');
        pyexe = getenv('VLISEA_PYTHON');
        if isempty(pyexe)
            cand = 'E:\users\anaconda\envs\msplat\python.exe';
            if isfile(cand), pyexe = cand; else, pyexe = 'python'; end
        end
    end

    function apply_auto_bounds()
        if G.n_views==0, return; end
        st_lbl.Text='估计搜索范围 / Estimating bounds...'; drawnow;
        in_mat = []; out_mat = [tempname, '.mat'];
        try
            in_mat = save_bridge_input();
            [pyexe, bridge] = bridge_paths();
            cmd = sprintf('"%s" "%s" "%s" "%s" --action bounds', pyexe, bridge, in_mat, out_mat);
            [status, out] = system(cmd);
            if status ~= 0
                error('bridge failed: %s', out);
            end
            d = load(out_mat);
            fld_rx.Value = sprintf('%.2f~%.2f', d.x_range(1), d.x_range(2));
            fld_ry.Value = sprintf('%.2f~%.2f', d.y_range(1), d.y_range(2));
            fld_rz.Value = sprintf('%.2f~%.2f', d.z_range(1), d.z_range(2));
            log(sprintf('[自动范围/Auto bounds] X[%.2f,%.2f] Y[%.2f,%.2f] Z[%.2f,%.2f] (可手动修改 / editable)', ...
                d.x_range(1), d.x_range(2), d.y_range(1), d.y_range(2), d.z_range(1), d.z_range(2)));
        catch ME
            % 回退：按相机视场估计保守范围
            try
                p = G.params_list{1};
                hx = 0.5 * p.azimuth_samples * p.azimuth_resolution;
                hy = 0.5 * p.range_samples * p.range_resolution;
                hz = max(1.0, 0.5 * min(hx,hy));
                fld_rx.Value = sprintf('%.2f~%.2f', -hx, hx);
                fld_ry.Value = sprintf('%.2f~%.2f', -hy, hy);
                fld_rz.Value = sprintf('%.2f~%.2f', 0, hz);
                log(sprintf('[自动范围/Auto bounds] Python桥接失败 / bridge failed，已用相机视场回退 / fallback to camera FOV: %s', ME.message));
            catch ME2
                log(sprintf('[警告/Warning] 自动范围失败 / auto bounds failed: %s', ME2.message));
            end
        end
        if ~isempty(in_mat) && isfile(in_mat), delete(in_mat); end
        if isfile(out_mat), delete(out_mat); end
        st_lbl.Text='就绪 / Ready';
    end

    % ---------------- 重建 ----------------
    function run_rec()
        if G.running, return; end
        G.running=true; btn_run.Enable='off'; btn_save.Enable='off';
        btn_stl.Enable='off'; btn_stl_clr.Enable='off';
        cla(ax3); for ii=1:3, cla(ax_v(ii)); end
        G.pts=[]; G.eng=[]; G.masks={}; G.initial_masks={}; G.res_ratio=[];
        clear_stl();

        if strcmp(G.mode,'sim')
            log('[仿真/Simulation] 生成数据 / Generating data...');
            try
                G.target_pts=gen_tgt(dd_style.Value,fld_npt.Value);
                vp=parse_vp();
                [G.images,G.params_list]=syn_gen(G.target_pts,vp);
                G.n_views=length(G.images);
                items=cell(G.n_views,1);
                for i=1:G.n_views
                    items{i}=sprintf('视角%d inc=%.0f° trk=%.0f°',i,G.params_list{i}.incidence_angle,G.params_list{i}.track_angle);
                end
                view_dd.Items=items; view_dd.Value=items{1};
                log(sprintf('[仿真/Simulation] %d目标 / targets, %d视角 / views',size(G.target_pts,1),G.n_views));
                apply_auto_bounds();
            catch ME
                uialert(fig,ME.message,'失败 / Failed');
                log(sprintf('[错误/Error] %s',ME.message));
                G.running=false; btn_run.Enable='on'; return;
            end
        end

        if G.n_views==0
            uialert(fig,'请先加载数据 / Please load data first','无数据 / No data');
            G.running=false; btn_run.Enable='on'; return;
        end

        xr=parse_rng(fld_rx.Value,[-7.4,7.4]);
        yr=parse_rng(fld_ry.Value,[-7.4,7.4]);
        zr=parse_rng(fld_rz.Value,[0,12]);
        if isscalar(xr), xr=[-abs(xr),abs(xr)]; end
        if isscalar(yr), yr=[-abs(yr),abs(yr)]; end
        if isscalar(zr), zr=[0,abs(zr)]; end
        vs = max(0.005, fld_vsz.Value);
        eb = max(0.001, fld_ebr.Value);
        se = max(0.0001, fld_ser.Value);
        oct = max(0, round(fld_oct.Value));
        mpt = max(100, round(fld_mpt.Value));
        np = max(10, round(fld_nps.Value));
        ni = max(5, round(fld_ips.Value));
        ml = max(10, round(fld_mlp.Value));

        log(sprintf('[方法/Method] %s', dd_method.Value));
        log(sprintf('[参数/Params] 范围/range[%.2f,%.2f]×[%.2f,%.2f]×[%.2f,%.2f] 掩膜/voxel%.3fm 阈值/thr%.3f 终止/stop%.3f', ...
            xr(1),xr(2), yr(1),yr(2), zr(1),zr(2), vs, eb, se));
        st_lbl.Text='重建中 / Reconstructing...'; drawnow;

        try
            if strcmp(G.method,'pso')
                opts=struct('voxel_range',[xr;yr;zr],...
                    'min_voxel_size',[1,1,1]*vs,...
                    'energy_bar_ratio',eb,...
                    'stop_energy_ratio',se,...
                    'max_outer_loops',ml,...
                    'pso_n_particles',np,...
                    'pso_max_iter',ni,'verbose',false);
                log(sprintf('[参数/Params] PSO粒子/particles %d 迭代/iter %d 外循环/outer %d', np, ni, ml));
                t0=tic;
                [pts,eng,exit_info,msk]=pso_vlisea(G.images,G.params_list,opts);
                elapsed=toc(t0);
                G.pts=pts; G.eng=eng; G.masks=msk;
                G.initial_masks=build_init_masks(eb);
                G.res_ratio=view_ratios(G.initial_masks,G.masks);
                log(sprintf('[完成/Done] ISEA（原始对比方法 / original baseline）: %d点/points, %.2fs', size(pts,1), elapsed));
            else
                % VLISEA（主方法 / main method）：通过 Python 桥接调用 training-free 物理核心 + 八叉树细化
                in_mat = save_bridge_input();
                out_mat = [tempname, '.mat'];
                [pyexe, bridge] = bridge_paths();
                cmd = sprintf(['"%s" "%s" "%s" "%s" --action reconstruct' ...
                    ' --threshold_ratio %.6f --stop_energy_ratio %.6f' ...
                    ' --energy_floor_ratio 0.10 --min_voxel_size %.6f' ...
                    ' --max_points %d --octree_levels %d'], ...
                    pyexe, bridge, in_mat, out_mat, eb, se, vs, mpt, oct);
                [status, out] = system(cmd);
                if isfile(in_mat), delete(in_mat); end
                if status ~= 0
                    if isfile(out_mat), delete(out_mat); end
                    error('Python bridge failed: %s', out);
                end
                d = load(out_mat);
                if isfile(out_mat), delete(out_mat); end
                pts = double(d.pts); if isempty(pts), pts = zeros(0,3); end
                eng = double(d.eng(:));
                elapsed = double(d.elapsed_s);
                G.pts=pts; G.eng=eng;
                G.masks=unpack_masks(d.residual_masks, G.n_views);
                if isfield(d,'initial_masks')
                    G.initial_masks=unpack_masks(d.initial_masks, G.n_views);
                else
                    G.initial_masks=build_init_masks(eb);
                end
                if isfield(d,'residual_energy_per_view') && isfield(d,'initial_energy_per_view')
                    G.res_ratio = double(d.residual_energy_per_view(:)) ...
                        ./ max(double(d.initial_energy_per_view(:)), eps);
                else
                    G.res_ratio=view_ratios(G.initial_masks,G.masks);
                end
                log(sprintf('[完成/Done] VLISEA（物理核心+%d轮八叉树 / physics core + %d octree levels）: %d点/points, %.2fs, 总剩余能量/mean residual energy %.2f%%', ...
                    oct, oct, size(pts,1), elapsed, 100*mean(G.res_ratio)));
            end
            if ~isempty(G.pts)
                set(info_v.v1,'Text',sprintf('%d',size(G.pts,1)));
                set(info_v.v2,'Text',sprintf('[%.2f,%.2f]',min(G.pts(:,1)),max(G.pts(:,1))));
                set(info_v.v3,'Text',sprintf('[%.2f,%.2f]',min(G.pts(:,2)),max(G.pts(:,2))));
                set(info_v.v4,'Text',sprintf('[%.2f,%.2f]',min(G.pts(:,3)),max(G.pts(:,3))));
                set(info_v.v5,'Text',sprintf('[%.3f,%.3f]',min(G.eng),max(G.eng)));
                set(info_v.v6,'Text',sprintf('%.2fs',elapsed));
            end
            drw3d(); show_vw();
            btn_save.Enable='on';
            if strcmp(G.mode,'real')
                btn_stl.Enable='on';
            end
            st_lbl.Text=sprintf('完成 / Done: %d点/points, %.2fs',size(G.pts,1),elapsed);
        catch ME
            log(sprintf('[错误/Error] %s',ME.message));
            uialert(fig,ME.message,'重建失败 / Reconstruction failed');
            st_lbl.Text='重建失败 / Failed';
        end
        G.running=false; btn_run.Enable='on';
    end

    function ims = build_init_masks(eb)
        V=numel(G.images); ims=cell(V,1);
        for k=1:V
            img=abs(double(G.images{k}));
            mx=max(img(:)); if mx>0, img=img/mx; end
            ims{k}=double(img > eb);
        end
    end

    function r = view_ratios(init_masks,res_masks)
        V=numel(G.images); r=zeros(V,1);
        for k=1:V
            img=abs(double(G.images{k}));
            if k<=numel(init_masks) && k<=numel(res_masks)
                e0=sum(img(:).*double(init_masks{k}(:)));
                e1=sum(img(:).*double(res_masks{k}(:)));
                r(k)=e1/max(e0,eps);
            end
        end
    end

    function masks = unpack_masks(raw, V)
        masks=cell(V,1);
        for k=1:V
            if ndims(raw)==2
                masks{k}=double(raw);
            elseif size(raw,3)>=k
                masks{k}=double(raw(:,:,k));
            else
                masks{k}=[];
            end
        end
    end

    % ---------------- 绘图 ----------------
    function drw3d()
        cla(ax3);
        if isempty(G.pts), return; end
        scatter3(ax3,G.pts(:,1),G.pts(:,2),G.pts(:,3),30,G.eng,'filled');
        hold(ax3,'on');
        if strcmp(G.mode,'sim') && ~isempty(G.target_pts)
            plot3(ax3,G.target_pts(:,1),G.target_pts(:,2),G.target_pts(:,3),...
                'r^','MarkerSize',10,'LineWidth',1.5);
            legend(ax3,{'重建点','真值'},'Location','best');
        end
        if ~isempty(G.stl_faces)
            G.stl_patch = patch(ax3, 'Faces',G.stl_faces, 'Vertices',G.stl_verts, ...
                'FaceColor',[0.20,0.75,0.40], 'EdgeColor','none', ...
                'FaceAlpha',0.35, 'FaceLighting','gouraud', ...
                'AmbientStrength',0.5);
        end
        hold(ax3,'off');
        xlabel(ax3,'X (m)'); ylabel(ax3,'Y (m)'); zlabel(ax3,'Z (m)');
        title(ax3,sprintf('%s (%d 点)', dd_method.Value, size(G.pts,1)), ...
            'FontWeight','bold','FontSize',12);
        axis(ax3,'equal'); grid(ax3,'on'); colormap(ax3,'jet'); colorbar(ax3); view(ax3,45,30);
    end

    function show_vw()
        s=view_dd.Items; idx=find(strcmp(s,view_dd.Value),1);
        if isempty(idx)||idx>length(G.images), return; end
        img=double(G.images{idx});
        cla(ax_v(1)); imagesc(ax_v(1),img); colormap(ax_v(1),'hot');
        axis(ax_v(1),'equal','tight');
        title(ax_v(1),sprintf('原始图像 / Original 视角/View %d',idx),'FontWeight','bold');

        cla(ax_v(2)); cla(ax_v(3));
        if numel(G.masks)>=idx && ~isempty(G.masks{idx})
            msk=double(G.masks{idx});
            res_e=img.*msk;
            imagesc(ax_v(2),res_e); colormap(ax_v(2),'hot');
            axis(ax_v(2),'equal','tight');
            if numel(G.res_ratio)>=idx
                pct=100*G.res_ratio(idx);
            else
                pct=100*sum(res_e(:))/max(sum(img(:)),eps);
            end
            title(ax_v(2),sprintf('剩余能量 / Residual Energy 视角/View %d (%.2f%%)',idx,pct),'FontWeight','bold');
            imagesc(ax_v(3),msk); colormap(ax_v(3),'gray');
            axis(ax_v(3),'equal','tight');
            title(ax_v(3),sprintf('剩余掩膜 / Residual Mask (%.2f%%)',100*sum(msk(:))/numel(msk)),'FontWeight','bold');
        else
            title(ax_v(2),'剩余能量 / Residual Energy','FontWeight','bold');
            title(ax_v(3),'剩余掩膜 / Residual Mask','FontWeight','bold');
        end
    end

    function save_r()
        if isempty(G.pts), return; end
        [fn,p]=uiputfile('*.mat','保存结果 / Save results','vli_sea_results.mat');
        if fn==0, return; end
        pts=G.pts; eng=G.eng; masks=G.masks; pl=G.params_list; tp=G.target_pts;
        method=G.method; bound_ranges=[fld_rx.Value; fld_ry.Value; fld_rz.Value];
        save(fullfile(p,fn),'pts','eng','masks','pl','tp','method');
        log(sprintf('[保存/Save] %s',fn));
    end

    function log(msg)
        v=log_area.Value;
        if ischar(v), v={v}; end
        v{end+1}=sprintf('[%s] %s',datestr(now,'HH:MM:SS'),msg);
        if length(v)>500, v=v(end-499:end); end
        log_area.Value=v; drawnow;
    end

    % ---------------- STL ----------------
    function apply_xform()
        if isempty(G.stl_faces), return; end
        rx=deg2rad(fld_rx_.Value); ry=deg2rad(fld_ry_.Value); rz=deg2rad(fld_rz_.Value);
        dx=fld_tx_.Value; dy=fld_ty_.Value; dz=fld_tz_.Value;
        s=fld_scale.Value;
        verts=G.stl_verts;
        if abs(s-1) > 1e-6
            c=mean(verts,1); verts=(verts-c)*s+c;
        end
        Rz=[cos(rz),-sin(rz),0; sin(rz),cos(rz),0; 0,0,1];
        Ry=[cos(ry),0,sin(ry); 0,1,0; -sin(ry),0,cos(ry)];
        Rx=[1,0,0; 0,cos(rx),-sin(rx); 0,sin(rx),cos(rx)];
        R=Rz*Ry*Rx;
        verts=(R*verts')';
        verts(:,1)=verts(:,1)+dx; verts(:,2)=verts(:,2)+dy; verts(:,3)=verts(:,3)+dz;
        G.stl_verts=verts;
        if ~isempty(G.stl_patch)&&ishandle(G.stl_patch)
            set(G.stl_patch,'Vertices',verts);
        end
        fld_rx_.Value=0; fld_ry_.Value=0; fld_rz_.Value=0;
        fld_tx_.Value=0; fld_ty_.Value=0; fld_tz_.Value=0;
        fld_scale.Value=1;
        log(sprintf('[STL] 缩放/Scale×%.2f 旋转/Rot(%.1f,%.1f,%.1f)° 平移/Trans(%.2f,%.2f,%.2f)m',...
            s,rad2deg(rx),rad2deg(ry),rad2deg(rz),dx,dy,dz));
    end

    function reset_xform()
        if isempty(G.stl_faces), return; end
        G.stl_verts=G.stl_verts0;
        if ~isempty(G.stl_patch)&&ishandle(G.stl_patch)
            set(G.stl_patch,'Vertices',G.stl_verts0);
        end
        fld_rx_.Value=0; fld_ry_.Value=0; fld_rz_.Value=0;
        fld_tx_.Value=0; fld_ty_.Value=0; fld_tz_.Value=0;
        fld_scale.Value=1;
        log('[STL] 已重置到初始位置 / Reset to initial pose');
    end

    function clear_stl()
        if ~isempty(G.stl_patch) && ishandle(G.stl_patch)
            delete(G.stl_patch);
        end
        G.stl_patch=[]; G.stl_faces=[]; G.stl_verts=[]; G.stl_verts0=[];
        xform_p.Visible='off'; btn_stl_clr.Enable='off';
        log('[STL] 已清除 / Cleared');
    end

    function load_stl()
        [fn,p]=uigetfile('*.stl','选择STL模型文件 / Select STL model');
        if fn==0, return; end
        fpath=fullfile(p,fn);
        log(sprintf('[STL] 加载/Load: %s',fn));
        try
            [TR, fmt, ~, ~] = stlread(fpath);
            if isa(TR,'triangulation')
                faces=TR.ConnectivityList; verts=TR.Points;
            else
                faces=TR.faces; verts=TR.vertices;
            end
            log(sprintf('[STL] 格式/Format:%s, %d面片/faces, %d顶点/vertices',fmt,size(faces,1),size(verts,1)));
        catch ME
            uialert(fig,sprintf('STL读取失败 / STL read failed:\n%s',ME.message),'错误 / Error');
            log(sprintf('[STL] 失败/Failed: %s',ME.message)); return;
        end
        if ~isempty(G.pts) && size(verts,2)==3 && size(G.pts,2)==3
            vc=mean(verts,1); pc=mean(G.pts,1); verts=verts-vc+pc;
        end
        if ~isempty(G.stl_patch) && ishandle(G.stl_patch)
            delete(G.stl_patch);
        end
        G.stl_faces=faces; G.stl_verts=verts; G.stl_verts0=verts;
        xform_p.Visible='on';
        fld_rx_.Value=0; fld_ry_.Value=0; fld_rz_.Value=0;
        fld_tx_.Value=0; fld_ty_.Value=0; fld_tz_.Value=0;
        fld_scale.Value=1;
        hold(ax3,'on');
        G.stl_patch = patch(ax3, 'Faces',faces, 'Vertices',verts, ...
            'FaceColor',[0.20,0.75,0.40], 'EdgeColor','none', ...
            'FaceAlpha',0.35, 'FaceLighting','gouraud', 'AmbientStrength',0.5);
        hold(ax3,'off');
        btn_stl_clr.Enable='on';
        log('[STL] 已叠加到3D视图 / Overlaid on 3D view');
    end

    % ---------------- 工具函数 ----------------
    function add_lbl(lay,r,lbl)
        uilabel(lay,'Text',lbl,'FontSize',10);
    end

    function vp=parse_vp()
        inc_s=strtrim(fld_inc.Value); trk_s=strtrim(fld_trk.Value);
        if contains(inc_s,':'), inc_v=eval(inc_s); else, inc_v=str2double(strsplit(inc_s,',')); end
        if contains(trk_s,':'), trk_v=eval(trk_s); else, trk_v=str2double(strsplit(trk_s,',')); end
        alt=fld_alt.Value; rr=fld_res.Value; ar=rr;
        sz=strrep(fld_sz.Value,'×','x');
        tmp=str2double(strsplit(sz,'x')); if length(tmp)<2, tmp=[tmp,tmp]; end
        Na=round(tmp(1)); Nr=round(tmp(2));
        vp=cell(length(inc_v)*length(trk_v),1); kk=0;
        for ii=1:length(inc_v)
            for tt=1:length(trk_v)
                kk=kk+1;
                vp{kk}=struct('incidence_angle',inc_v(ii),'azimuth_angle',0,...
                    'track_angle',trk_v(tt),'altitude',alt,...
                    'range_resolution',rr,'azimuth_resolution',ar,...
                    'range_samples',Nr,'azimuth_samples',Na);
            end
        end
    end

    function v=parse_rng(s,def)
        if ~ischar(s) && ~isstring(s), s=num2str(s); end
        s=strtrim(string(s));
        if contains(s,'±')
            v=abs(str2double(strrep(char(s),'±','')));
            if isnan(v), v=abs(def(1)); end
            return;
        end
        if contains(s,'~')
            v=str2double(strsplit(char(s),'~'));
        elseif contains(s,',')
            v=str2double(strsplit(char(s),','));
        else
            v=str2double(s);
        end
        if any(isnan(v))||isempty(v), v=def; end
    end

    function pts=gen_tgt(sty,n)
        switch sty
            case '立方体框架'
                d=4; pts=[d,d,0;d,-d,0;-d,d,0;-d,-d,0;d,d,d;d,-d,d;-d,d,d;-d,-d,d];
                pts=pts+0.05*randn(size(pts));
            case '十字架'
                pts=[0,0,0;0,4,0;0,-4,0;4,0,0;-4,0,0;0,0,3;0,0,-3];
            case 'L形', pts=[0,0,0;0,4,0;0,8,0;4,0,0;8,0,0];
            case '随机点', pts=rand(n,3).*[12,12,6]-[6,6,0];
            otherwise, pts=[0,0,2];
        end
    end

    function [imgs,pars]=syn_gen(targets,vp)
        nv=length(vp); imgs=cell(nv,1); pars=vp;
        for k=1:nv
            p=vp{k}; Na=p.azimuth_samples; Nr=p.range_samples;
            img=zeros(Na,Nr);
            [r_pt,c_pt]=sar_world_to_pixel(targets,[],[],p);
            vld=r_pt>=1&r_pt<=Nr&c_pt>=1&c_pt<=Na;
            if any(vld)
                [az_g,rg_g]=meshgrid(1:Na,1:Nr);
                for i=find(vld)'
                    blob=exp(-((az_g-c_pt(i)).^2+(rg_g-r_pt(i)).^2)/6);
                    img=img+blob';
                end
            end
            img=img+0.01*max(img(:))*randn(size(img));
            imgs{k}=max(0,img);
        end
    end

    sw('sim');
    method_changed();
end

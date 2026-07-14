import time
from pathlib import Path

import mujoco
import mujoco.viewer
import cv2
import glfw
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

# ==================== 新增：引入外部算法库 ====================
import sys
# 请确保这里的路径与你的实际工程目录匹配
sys.path.append("D:\\Study\\visual servo\\visualservo_ws\\sense_ws")
sys.path.append(r"D:\Study\visual servo\visualservo_ws\weights")

from tracker_packer import InteractionPointTracker
from tool_packer import draw_mask_result
from loftr_matcher import LoFTRMatcher

# ==============================================================


class VisualServoController:
    def __init__(self, model, data, first_frames):
        self.m = model
        self.d = data
        
        self.lambda_img = 4.0
        self.damping_img = 1e-3
        self.lambda_joint = 0.01
        self.max_joint_speed = 4.0
        self.trackers = {}
        
        # 内部工具：转换坐标格式 (x, y, w, h) -> [x1, y1, x2, y2]
        def format_bbox(bbox_cv):
            x, y, w, h = bbox_cv
            return np.array([x, y, x + w, y + h], dtype=np.float32)

        from tool_packer import draw_mask_result, _ultralytics_mask_to_npbool
        # 这里需要用到 tracker_packer 里的提取函数
        from tracker_packer import _extract_points 

        # cam_names = ["eye_to_hand_high", "eye_to_hand_low"]
        cam_master="eye_to_hand_low"
        cam_slave="eye_to_hand_high"

        # 1. 拦截并初始化
        orig_init_by_ui = InteractionPointTracker.__init_by_ui__
        InteractionPointTracker.__init_by_ui__ = lambda self, frame, use_bbox=False: True
        try:
                print(f">>> 正在后台加载相机 [{cam_master}] 的 SAM 模型...")
                self.trackers[cam_master] = InteractionPointTracker(frame=first_frames[cam_master])
                print(f">>> 正在后台加载相机 [{cam_slave}] 的 SAM 模型...")
                self.trackers[cam_slave] = InteractionPointTracker(frame=first_frames[cam_slave])
        finally:
            InteractionPointTracker.__init_by_ui__ = orig_init_by_ui

        #框选主相机
        print(f"\n>>> [1/4] 请手动框选主相机 [{cam_master}] 的目标物体")
        img_master = first_frames[cam_master]
        tracker_master = self.trackers[cam_master]

        raw_bbox = cv2.selectROI(f"Select Object: {cam_master}", img_master, False)
        cv2.destroyWindow(f"Select Object: {cam_master}")
        formatted_bbox = format_bbox(raw_bbox)

        # 主相机 SAM 掩码生成
        _, mask_master = tracker_master.sam_detector.detect(img_master, formatted_bbox)
        tracker_master.bbox = formatted_bbox
        tracker_master.mask = mask_master

        # 主相机手动选点
        img_res = draw_mask_result(img_master, mask_master, formatted_bbox)
        print(f">>> [2/4] 请点击主相机 [{cam_master}] 的作业参考点")
        
        selected_pt = []
        def click_event(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN: selected_pt.append([x, y])
        
        win_name = f"Click Point: {cam_master}"
        cv2.namedWindow(win_name)
        cv2.setMouseCallback(win_name, click_event)
        while True:
            cv2.imshow(win_name, img_res)
            if len(selected_pt) > 0 or cv2.waitKey(1) == 27: break
        cv2.destroyWindow(win_name)
        
        tracker_master.anchor_point = np.array([selected_pt[0]], dtype=np.float32)

        # 2. 利用主相机的结果自动初始化从相机
        print(f"\n>>> [3/4] 正在使用 LoFTR 自动匹配从相机 [{cam_slave}] 的状态...")

        # 加载 LoFTR (注意修改权重路径)
        matcher = LoFTRMatcher(weight_path="D:\\Study\\visual servo\\visualservo_ws\\weights\\indoor_ds_new.ckpt")

        # 生成给 LoFTR 的掩码，强迫其只在目标物上找点
        mask_master_bool = _ultralytics_mask_to_npbool(mask_master)
        mask_for_loftr = (mask_master_bool * 255).astype(np.uint8)
        
        img_slave = first_frames[cam_slave]
        pts_m, pts_s, conf = matcher.match(img_master, img_slave, mask_a=mask_for_loftr)
        
        # --- 新增：核心风险控制，RANSAC 几何清洗 ---
        if len(pts_m) >= 8:
            print(f"  -> 原始匹配点数: {len(pts_m)}，正在进行 RANSAC 几何清洗...")
            # cv2.FM_RANSAC: 利用随机采样一致性剔除误匹配点
            # 3.0: 容忍的像素误差，超过3像素即判为误匹配
            F, inliers = cv2.findFundamentalMat(pts_m, pts_s, cv2.FM_RANSAC, 3.0, 0.99)
            if inliers is not None:
                inliers = inliers.flatten() == 1
                pts_m = pts_m[inliers]
                pts_s = pts_s[inliers]
            print(f"  -> 清洗后剩余点数: {len(pts_m)}")
        # -------------------------------------------

        if len(pts_m) < 5:
            raise Exception("LoFTR 匹配失败，提取的特征点太少，请检查画面或调低置信度！")

        # # --- 新增：可视化审计 (强迫你肉眼确认！) ---
        # debug_canvas = np.hstack((img_master, img_slave))
        # offset_x = img_master.shape[1]
        # for i in range(min(20, len(pts_m))): # 最多画20根线防止瞎眼
        #     pt1 = (int(pts_m[i][0]), int(pts_m[i][1]))
        #     pt2 = (int(pts_s[i][0]) + offset_x, int(pts_s[i][1]))
        #     cv2.line(debug_canvas, pt1, pt2, (0, 255, 0), 1)
        #     cv2.circle(debug_canvas, pt1, 4, (0, 0, 255), -1)
        #     cv2.circle(debug_canvas, pt2, 4, (255, 0, 0), -1)
        
        # cv2.imshow("LoFTR Matches", cv2.resize(debug_canvas, (1200, 450)))
        # print(">>> 审计停顿：请查看弹出的图像窗口，连线是否正确？按任意键继续...")
        # cv2.waitKey(0) 
        # cv2.destroyWindow(" LoFTR Matches")
        # # -------------------------------------------
        # 1. 推导从相机的 Target Point (最近邻算法)
        target_pt_m = tracker_master.anchor_point[0]
        distances = np.linalg.norm(pts_m - target_pt_m, axis=1)
        best_idx = np.argmin(distances)
        target_pt_s = pts_s[best_idx]
        
        #print("  -> 正在执行 BBox 抗噪生成逻辑...")
        
        # 防线一：统计学清洗 (抛弃边缘噪点)
        # 寻找点云的中位数中心（中位数对极端噪点完全免疫）
        center_x, center_y = np.median(pts_s[:, 0]), np.median(pts_s[:, 1])
        # 计算所有点到中心的距离
        dist_to_center = np.linalg.norm(pts_s - np.array([center_x, center_y]), axis=1)
        
        # 核心决策：强制砍掉距离中心最远的 20% 的点
        threshold_dist = np.percentile(dist_to_center, 80) 
        core_pts = pts_s[dist_to_center <= threshold_dist]
        
        if len(core_pts) < 2:
            core_pts = pts_s # 如果点实在太少，退回原始数据

        # 防线二：基于清洗后的“核心点云”计算边界
        margin = 25
        x_min = max(0, np.min(core_pts[:, 0]) - margin)
        y_min = max(0, np.min(core_pts[:, 1]) - margin)
        x_max = min(img_slave.shape[1], np.max(core_pts[:, 0]) + margin)
        y_max = min(img_slave.shape[0], np.max(core_pts[:, 1]) + margin)

        box_w = x_max - x_min
        box_h = y_max - y_min

        # 防线三：绝对物理极限兜底 (Fallback)
        # 如果算出来的框依然大得离谱（比如宽或高超过了画面的 1/3），说明匹配彻底失败
        if box_w > img_slave.shape[1] * 0.33 or box_h > img_slave.shape[0] * 0.33:
            print("[Warning] BBox 异常膨胀！触发 ESTJ 兜底机制：使用 Target Point 生成固定包围盒。")
            # 直接以目标点为中心，强行切出一个 100x100 的框
            fixed_half_size = 50 
            x_min = max(0, target_pt_s[0] - fixed_half_size)
            y_min = max(0, target_pt_s[1] - fixed_half_size)
            x_max = min(img_slave.shape[1], target_pt_s[0] + fixed_half_size)
            y_max = min(img_slave.shape[0], target_pt_s[1] + fixed_half_size)

        bbox_slave = np.array([x_min, y_min, x_max, y_max], dtype=np.float32)
        print(f"  -> 从相机最终 BBox: {bbox_slave.tolist()}")

        # 3. 赋值给从相机 Tracker 并调用 SAM
        print(f">>> [4/4] 正在利用推导出的 BBox 让从相机 SAM 生成掩码...")
        tracker_slave = self.trackers[cam_slave]
        _, mask_slave = tracker_slave.sam_detector.detect(img_slave, bbox_slave)
        
        tracker_slave.bbox = bbox_slave
        tracker_slave.mask = mask_slave
        tracker_slave.anchor_point = np.array([target_pt_s], dtype=np.float32)

        # ==========================================================
        # 阶段 C：光流追踪器初始化
        # ==========================================================
        for cam in [cam_master, cam_slave]:
            mask_b = _ultralytics_mask_to_npbool(self.trackers[cam].mask)
            initial_pts = _extract_points(first_frames[cam], mask_b)
            self.trackers[cam].prev_points = initial_pts
            self.trackers[cam].curr_points = initial_pts
            
            print("-" * 30)
            print(f"[{cam}] 最终初始化结果:")
            print(f"  - BBox: {self.trackers[cam].bbox.tolist()}")
            print(f"  - Anchor Point: {self.trackers[cam].anchor_point.flatten().tolist()}")
            
        # 卸载 LoFTR 释放显存 (可选项，如果显存紧张建议加上)
        del matcher
        import torch
        torch.cuda.empty_cache()

        print("\n>>> 系统初始化完成，进入高频视觉伺服闭环！ <<<")


        # # ==================== 顺序交互逻辑 ====================
        # for cam_name in cam_names:
        #     img = first_frames[cam_name]
        #     tracker = self.trackers[cam_name]
            
        #     # 步骤 A: 框选并转换格式
        #     print(f"\n>>> 请框选 [{cam_name}] 的目标物体")
        #     raw_bbox = cv2.selectROI(f"Select Object: {cam_name}", img, False)
        #     cv2.destroyWindow(f"Select Object: {cam_name}")
            
        #     # 关键：格式转换，确保 SAM 能读懂
        #     formatted_bbox = format_bbox(raw_bbox)
            
        #     # 步骤 B: SAM 检测
        #     _, mask = tracker.sam_detector.detect(img, formatted_bbox)
        #     tracker.bbox = formatted_bbox # 存储转换后的
        #     tracker.mask = mask
            
        #     # 步骤 C: 选点
        #     img_res = draw_mask_result(img, mask, formatted_bbox)
        #     print(f">>> 请点击 [{cam_name}] 的作业参考点")
            
        #     # 简单的选点逻辑封装
        #     selected_pt = []
        #     def click_event(event, x, y, flags, param):
        #         if event == cv2.EVENT_LBUTTONDOWN: selected_pt.append([x, y])
            
        #     win_name = f"Click Point: {cam_name}"
        #     cv2.namedWindow(win_name)
        #     cv2.setMouseCallback(win_name, click_event)
        #     while True:
        #         cv2.imshow(win_name, img_res)
        #         if len(selected_pt) > 0 or cv2.waitKey(1) == 27: break
        #     cv2.destroyWindow(win_name)
            
        #     tracker.anchor_point = np.array([selected_pt[0]], dtype=np.float32)

        #     #打印一下
        #     print("-" * 30)
        #     print(f"[{cam_name}] 初始化结果:")
        #     print(f"  - 目标框 BBox (x1, y1, x2, y2): {tracker.bbox.tolist()}")
        #     print(f"  - 目标点 Anchor Point (u, v): {tracker.anchor_point.flatten().tolist()}")
        #     print("-" * 30)
            
        #     # ==================== 重点：初始化特征点，防止首帧丢失 ====================
        #     mask_bool = _ultralytics_mask_to_npbool(mask)
        #     # 提前提取当前区域的角点作为光流的起始参考点
        #     initial_pts = _extract_points(img, mask_bool)
        #     tracker.prev_points = initial_pts
        #     tracker.curr_points = initial_pts
        #     # =========================================================================

        # print("\n>>> 初始化成功，所有坐标已对齐！ <<<")
        

    def get_camera_intrinsics(self, fovy, width, height):
        """根据 XML 中的 fovy 计算内参矩阵 K"""
        f = (height / 2) / np.tan(np.deg2rad(fovy) / 2)
        return np.array([
            [f, 0, width / 2],
            [0, f, height / 2],
            [0, 0, 1]
        ])

    def compute_interaction_matrix(self, u_norm, v_norm, Zc):
        """计算图像雅可比矩阵 L"""
        L = np.array([
            [-1/Zc,    0,  u_norm/Zc, u_norm*v_norm, -(1+u_norm**2),  v_norm],
            [    0, -1/Zc,  v_norm/Zc,  (1+v_norm**2), -u_norm*v_norm, -u_norm]
        ])
        return L

    def get_adjoint_matrix(self, cam_name):
        """计算从相机系到世界系的伴随变换矩阵"""
        cam_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        R_cam_mj = self.d.cam_xmat[cam_id].reshape(3, 3)
        t_cam = self.d.cam_xpos[cam_id]
        
        # 把 MuJoCo 坐标系 (Y上, Z后) 转为 OpenCV 坐标系 (Y下, Z前)
        R_mj2cv = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
        R_cam_cv = R_cam_mj @ R_mj2cv

        skew_t = np.array([
            [0, -t_cam[2], t_cam[1]],
            [t_cam[2], 0, -t_cam[0]],
            [-t_cam[1], t_cam[0], 0]
        ])
        
        Ad = np.zeros((6, 6))
        Ad[:3, :3] = R_cam_cv
        Ad[:3, 3:] = skew_t @ R_cam_cv
        Ad[3:, 3:] = R_cam_cv
        return Ad

    def solve_servo(self, frames):
        """双相机融合控制逻辑"""
        L_stacked = []
        e_stacked = []

        ee_site_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "end")
        p_ee_world = self.d.site_xpos[ee_site_id]

        target_cams = ["eye_to_hand_high", "eye_to_hand_low"]
        # target_cams = ["eye_to_hand_low"]

        
        for cam_name in target_cams:
            frame = frames[cam_name]
            cam_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            fovy = self.m.cam_fovy[cam_id]
            K = self.get_camera_intrinsics(fovy, frame.shape[1], frame.shape[0])
            
            # ==================== 修改：使用模型更新获取目标点 ====================
            tracker = self.trackers[cam_name]
            interaction_point, bbox, mask = tracker.update(frame)
            print(f"[{cam_name}] 目标点: {interaction_point}")
            
            # 使用 packer 里的原生函数把 mask 和追踪点画在画面上
            display_frame = draw_mask_result(frame, mask, bbox)
            if interaction_point is not None:
                tracker.draw_result(display_frame)
            
            # 将渲染好的画面写回字典，方便后续 hstack 显示
            frames[cam_name] = display_frame
            # ======================================================================

            # 如果成功追踪到了目标点
            if interaction_point is not None and len(interaction_point) > 0:
                # 提取目标像素坐标 (将二维数组压平为一维)
                target_uv_px = interaction_point.flatten()[:2]

                # 归一化相机坐标系下的目标点
                u_target = (target_uv_px[0] - K[0, 2]) / K[0, 0]
                v_target = (target_uv_px[1] - K[1, 2]) / K[1, 1]

                # 计算末端在 OpenCV 相机系下的坐标
                R_cam_mj = self.d.cam_xmat[cam_id].reshape(3, 3)
                R_mj2cv = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
                R_cam_cv = R_cam_mj @ R_mj2cv 
                t_cam = self.d.cam_xpos[cam_id]

                p_ee_cam = R_cam_cv.T @ (p_ee_world - t_cam) 
                
                Zc = p_ee_cam[2]

                print(f"[{cam_name}] 深度 Zc: {Zc}")

                if Zc > 0.01: 
                    u_ee = p_ee_cam[0] / Zc
                    v_ee = p_ee_cam[1] / Zc

                    # 末端(EE)的蓝色星星标记保留
                    u_star = int(K[0, 0] * u_ee + K[0, 2])
                    v_star = int(K[1, 1] * v_ee + K[1, 2])
                    cv2.drawMarker(frames[cam_name], (u_star, v_star), (255, 0, 0), cv2.MARKER_STAR, 18, 2)
                    cv2.putText(frames[cam_name], "EE", (u_star + 10, v_star - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

                    # 计算图像雅可比并转到世界系
                    L_c = self.compute_interaction_matrix(u_ee, v_ee, Zc)
                    Ad = self.get_adjoint_matrix(cam_name)
                    L_w = L_c @ np.linalg.inv(Ad) 
                    
                    L_stacked.append(L_w)
                    e_stacked.append(np.array([u_target - u_ee, v_target - v_ee]))
                else:
                    print(f"[{cam_name}] 警告：Zc <= 0.01，该相机数据被丢弃！")

        if len(L_stacked) == 0:
            return np.zeros(6)

        L_all = np.vstack(L_stacked)
        e_all = np.concatenate(e_stacked)
        print(f"像素误差 e_all: {e_all}")
        
        V_cart = -self.lambda_img * np.linalg.pinv(L_all, rcond=self.damping_img) @ e_all

        # ==================== 修复：动态获取雅可比列索引 ====================
        jac_p = np.zeros((3, self.m.nv))
        jac_r = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jac_p, jac_r, ee_site_id)
        J_full = np.vstack([jac_p, jac_r])
        
        # 明确指定我们要控制的关节名称
        joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        dof_indices = []
        for j_name in joint_names:
            j_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j_name)
            dof_adr = self.m.jnt_dofadr[j_id] # 获取该关节在速度向量(nv)中的真实位置
            dof_indices.append(dof_adr)
            
        J = J_full[:, dof_indices] # 这样取出来的 J 才绝对是这 6 个电机的！
        # ====================================================================
        
        dq = np.linalg.pinv(J, rcond=self.lambda_joint) @ V_cart
        dq = np.clip(dq, -self.max_joint_speed, self.max_joint_speed)
        return dq

class MujocoSim:
    def __init__(self, xml_path):
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)
        
        self.cam_width, self.cam_height = 1280, 720
        self.camera_names = ["eye_to_hand_high", "eye_to_hand_low"]
        self.ee_trajectory = [] 

        self._init_glfw()
        self.scn = mujoco.MjvScene(self.m, maxgeom=1000)
        self.ctx = mujoco.MjrContext(self.m, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        
        # ==================== 修改：在进主循环前获取初始帧 ====================
        # 先利用 glfw 抓取两个相机的初始画面，传给控制器去初始化 SAM 模型
        mujoco.mj_forward(self.m, self.d)  # 刷新一次物理状态，确保画面不为空
        first_frames = {name: self.get_camera_frame(name) for name in self.camera_names}
        self.controller = VisualServoController(self.m, self.d, first_frames)
        joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        current_qpos = []
        for j_name in joint_names:
            j_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j_name)
            qpos_adr = self.m.jnt_qposadr[j_id]
            current_qpos.append(self.d.qpos[qpos_adr])
        
        # 更新 6 个电机的 ctrl
        self.d.ctrl[:6] = np.array(current_qpos)
        # ======================================================================

    def _init_glfw(self):
        if not glfw.init(): raise Exception("GLFW Error")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        self.window = glfw.create_window(self.cam_width, self.cam_height, "Hidden", None, None)
        glfw.make_context_current(self.window)

    def get_camera_frame(self, cam_name):
        cam_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        self.cam.fixedcamid = cam_id
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewport = mujoco.MjrRect(0, 0, self.cam_width, self.cam_height)
        mujoco.mjv_updateScene(self.m, self.d, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        mujoco.mjr_render(viewport, self.scn, self.ctx)
        rgb = np.zeros((self.cam_height, self.cam_width, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(rgb, None, viewport, self.ctx)
        return cv2.cvtColor(np.flipud(rgb), cv2.COLOR_RGB2BGR)
    
    def plot_trajectory(self):
        # 保持不变...
        if len(self.ee_trajectory) == 0: return
        traj = np.array(self.ee_trajectory)
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label='EE Trajectory', color='blue')
        ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2], color='green', s=100, label='Start', marker='o')
        ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], color='red', s=100, label='End', marker='X')
        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.set_zlabel('Z Position (m)')
        ax.set_title('End-Effector 3D Trajectory')
        plt.legend()
        plt.show()

    def run(self):
        with mujoco.viewer.launch_passive(self.m, self.d) as viewer:
            while viewer.is_running():
                step_start = time.time()

                # 1. 采集图像
                frames = {name: self.get_camera_frame(name) for name in self.camera_names}

                # 2. 视觉伺服控制器计算关节速度 dq
                dq = 150*self.controller.solve_servo(frames) # 这里乘以一个增益让动作更明显，实际使用时可以调节这个增益
                print("计算出的关节速度 dq:", dq)

                # ==================== 修复：基于正确的关节位置进行累加 ====================
                joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
                current_qpos = []
                for j_name in joint_names:
                    j_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, j_name)
                    qpos_adr = self.m.jnt_qposadr[j_id]
                    current_qpos.append(self.d.qpos[qpos_adr])
                
                # 更新 6 个电机的 ctrl
                self.d.ctrl[:6] = np.array(current_qpos) + (dq * self.m.opt.timestep)
                # ========================================================================

                # 4. 仿真步进
                mujoco.mj_step(self.m, self.d)

                # 记录轨迹
                ee_site_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "end")
                current_ee_pos = np.copy(self.d.site_xpos[ee_site_id])
                self.ee_trajectory.append(current_ee_pos)

                # 5. 可视化
                combined_img = np.hstack([frames["eye_to_hand_high"], frames["eye_to_hand_low"]])
                cv2.imshow("High & Low Camera Servo", cv2.resize(combined_img, (1000, 375)))
                
                if cv2.waitKey(1) & 0xFF == ord('q'): break

                viewer.sync()

                # 频率控制
                elapsed = time.time() - step_start
                if elapsed < self.m.opt.timestep:
                    time.sleep(self.m.opt.timestep - elapsed)

        cv2.destroyAllWindows()
        glfw.terminate()
        self.plot_trajectory()

if __name__ == "__main__":
    XML_PATH = Path(__file__).with_name("scene.xml")
    sim = MujocoSim(XML_PATH)
    sim.run()

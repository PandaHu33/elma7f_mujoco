import time
from pathlib import Path

import mujoco
import mujoco.viewer
import cv2
import glfw
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

class VisualServoController:
    def __init__(self, model, data):
        self.m = model
        self.d = data
        
        # 视觉伺服参数 (根据 C++ 代码调优)
        self.lambda_img = 4.0       # 图像层增益 (C++ 为 0.6)
        self.damping_img = 1e-3     # 图像雅可比阻尼
        self.lambda_joint = 0.01    # 运动学雅可比阻尼 (C++ 为 0.01)
        self.max_joint_speed = 4.0  # rad/s 限幅
        
        # ArUco 配置 (对应 C++ DICT_4X4_50)
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)

    def get_camera_intrinsics(self, fovy, width, height):
        """根据 XML 中的 fovy 计算内参矩阵 K"""
        f = (height / 2) / np.tan(np.deg2rad(fovy) / 2)
        return np.array([
            [f, 0, width / 2],
            [0, f, height / 2],
            [0, 0, 1]
        ])

    def compute_interaction_matrix(self, u_norm, v_norm, Zc):
        """计算图像雅可比矩阵 L (对应 C++ computeInteractionTwist)"""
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

        # 构造反对称矩阵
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

        # 获取 link6 下定义的 site "end" 的位置作为末端 (EE)
        ee_site_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "end")
        p_ee_world = self.d.site_xpos[ee_site_id]

        # 遍历两个全局相机 (对应 C++ 中的 high 和 low)
        target_cams = ["eye_to_hand_high", "eye_to_hand_low"]
        
        for cam_name in target_cams:
            frame = frames[cam_name]
            cam_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            fovy = self.m.cam_fovy[cam_id]
            K = self.get_camera_intrinsics(fovy, frame.shape[1], frame.shape[0])
            
            # 检测 ArUco 
            corners, ids, _ = self.detector.detectMarkers(frame)
            
            if ids is not None and len(ids) > 0:
                # ==================== 新增可视化代码 ====================
                # 1. 绘制 ArUco 码的绿色边框和 ID
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                
                # 2. 计算目标点（ArUco 中心像素坐标）
                target_uv_px = np.mean(corners[0][0], axis=0)
                
                # 3. 在中心画一个红色的十字准星
                center_pt = (int(target_uv_px[0]), int(target_uv_px[1]))
                cv2.drawMarker(frame, center_pt, (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
                cv2.putText(frame, "Target", (center_pt[0] + 10, center_pt[1] - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                # ========================================================

                # 归一化相机坐标系下的目标点
                u_target = (target_uv_px[0] - K[0, 2]) / K[0, 0]
                v_target = (target_uv_px[1] - K[1, 2]) / K[1, 1]

                # 计算末端在 OpenCV 相机系下的坐标
                cam_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
                R_cam_mj = self.d.cam_xmat[cam_id].reshape(3, 3)#相机旋转矩阵
                R_mj2cv = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
                R_cam_cv = R_cam_mj @ R_mj2cv  # 得到世界到CV相机的旋转，mujoco和opencv Y和Z轴分别是相反的
                t_cam = self.d.cam_xpos[cam_id]#获取相机的世界位置

                p_ee_cam = R_cam_cv.T @ (p_ee_world - t_cam) # 相机坐标系下的末端位姿 3*1
                
                Zc = p_ee_cam[2]

                if Zc > 0.01: # 确保在相机前方
                    u_ee = p_ee_cam[0] / Zc
                    v_ee = p_ee_cam[1] / Zc

                    print(f"[{cam_name}] 发现目标!Zc={Zc:.2f}")

                    # ==================== 新增：蓝色星星标记末端(EE) ====================
                    # 将归一化坐标还原为像素坐标
                    u_star = int(K[0, 0] * u_ee + K[0, 2])
                    v_star = int(K[1, 1] * v_ee + K[1, 2])
                    
                    # 在画面上画一个蓝色的星星 (OpenCV 中 BGR 的 Blue 是 (255, 0, 0))
                    cv2.drawMarker(frame, (u_star, v_star), (255, 0, 0), cv2.MARKER_STAR, 18, 2)
                    cv2.putText(frame, "EE", (u_star + 10, v_star - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
                    # ===================================================================

                    # 计算图像雅可比并转到世界系
                    L_c = self.compute_interaction_matrix(u_ee, v_ee, Zc)
                    Ad = self.get_adjoint_matrix(cam_name)
                    # V_world = Ad * V_cam -> L_world = L_cam * Ad_inv
                    L_w = L_c @ np.linalg.inv(Ad) #世界坐标系下的雅可比矩阵等效表达式
                    
                    L_stacked.append(L_w)
                    # 误差 = 期望 - 当前
                    e_stacked.append(np.array([u_target - u_ee, v_target - v_ee]))

        if len(L_stacked) == 0:
            return np.zeros(6)

        # 堆叠所有相机的约束
        L_all = np.vstack(L_stacked)
        e_all = np.concatenate(e_stacked)
        
        # 1. 计算世界系下的末端期望速度 V_cartesian
        # 使用阻尼伪逆求解 V = -lambda * (L+ * e)
        V_cart = -self.lambda_img * np.linalg.pinv(L_all, rcond=self.damping_img) @ e_all

        # 2. 逆运动学求解关节速度 dq
        # 获取 site "end" 的几何雅可比 (6 x nv)
        jac_p = np.zeros((3, self.m.nv))
        jac_r = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jac_p, jac_r, ee_site_id)
        J_full = np.vstack([jac_p, jac_r])

        #只取前6列
        J=J_full[:,:6]
        
        # dq = J_inv * V_cart
        dq = np.linalg.pinv(J, rcond=self.lambda_joint) @ V_cart
        
        # 限幅处理
        dq = np.clip(dq, -self.max_joint_speed, self.max_joint_speed)
        return dq

class MujocoSim:
    def __init__(self, xml_path):
        self.m = mujoco.MjModel.from_xml_path(str(xml_path)) #model
        self.d = mujoco.MjData(self.m)
        
        # self.cam_width, self.cam_height = 640, 480
        self.cam_width, self.cam_height = 1280, 720

        # self.camera_names = ["eye_in_hand", "eye_to_hand_high", "eye_to_hand_low"]
        self.camera_names = ["eye_to_hand_high", "eye_to_hand_low"]

        self.ee_trajectory = []  # 用于记录末端轨迹


        
        self._init_glfw()
        self.scn = mujoco.MjvScene(self.m, maxgeom=1000)
        self.ctx = mujoco.MjrContext(self.m, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        
        self.controller = VisualServoController(self.m, self.d)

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
        """画出记录下来的机械臂末端3D轨迹"""
        if len(self.ee_trajectory) == 0:
            print("没有记录到任何轨迹数据！")
            return
            
        # 把列表转换成 N*3 的 Numpy 矩阵，方便切片提取 X、Y、Z
        traj = np.array(self.ee_trajectory)
        
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        
        # 提取 X、Y、Z 列的数据画线
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label='EE Trajectory', color='blue')
        
        # 把起点和终点特殊标记出来，方便看机器人的移动方向
        ax.scatter(traj[0, 0], traj[0, 1], traj[0, 2], color='green', s=100, label='Start', marker='o')
        ax.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], color='red', s=100, label='End', marker='X')

        ax.set_xlabel('X Position (m)')
        ax.set_ylabel('Y Position (m)')
        ax.set_zlabel('Z Position (m)')
        ax.set_title('End-Effector 3D Trajectory')
        plt.legend()
        plt.show()

    def run(self):
        # 将关节重置到 home 位置
        # mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        
        with mujoco.viewer.launch_passive(self.m, self.d) as viewer:
            while viewer.is_running():
                step_start = time.time()

                # 1. 采集图像
                frames = {name: self.get_camera_frame(name) for name in self.camera_names}

                # 2. 视觉伺服控制器计算关节速度 dq
                dq = self.controller.solve_servo(frames)

                # 3. 更新控制量 (针对 scene.xml 中的 position actuator 进行积分)
                # target_pos = current_pos + dq * dt
                self.d.ctrl[:6] += dq * self.m.opt.timestep

                # 4. 仿真步进
                mujoco.mj_step(self.m, self.d)

                # ===================== 【新增：记录轨迹】 =====================
                # 取出末端在世界系下的绝对坐标
                ee_site_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "end")
                # ！！！注意一定要用 np.copy ！！！
                # 因为 self.d.site_xpos 里的值是实时变的，如果不 copy，列表里的所有点都会变成最后一帧的位置
                current_ee_pos = np.copy(self.d.site_xpos[ee_site_id])
                self.ee_trajectory.append(current_ee_pos)
                # ============================================================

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

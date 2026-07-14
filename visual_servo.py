import time
from pathlib import Path

import mujoco
import mujoco.viewer
import cv2
import glfw
import numpy as np
import matplotlib.pyplot as plt

class VisualServoController:
    def __init__(self, model, data):
        self.m = model
        self.d = data

        # 点击式双目视觉伺服参数。像素雅可比直接由 MuJoCo 几何雅可比
        # 和相机投影模型计算，因此基础演示不依赖外部跟踪器或 ArUco。
        self.gain = 0.8
        self.damping = 1.0
        self.max_joint_speed = 0.6
        self.camera_names = ["eye_to_hand_high", "eye_to_hand_low"]
        self.joint_dof_indices = [
            model.jnt_dofadr[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")
            ]
            for i in range(1, 7)
        ]
        self.target_pixels = {name: None for name in self.camera_names}
        self.enabled = False
        self.converged = False
        self.last_error_by_camera = {}
        self.last_error_px = None

    def set_target_pixel(self, camera_name, pixel):
        self.target_pixels[camera_name] = np.asarray(pixel, dtype=float)
        self.enabled = False
        self.converged = False

    def clear_targets(self):
        self.target_pixels = {name: None for name in self.camera_names}
        self.enabled = False
        self.converged = False
        self.last_error_by_camera = {}
        self.last_error_px = None

    def targets_ready(self):
        return all(self.target_pixels[name] is not None for name in self.camera_names)

    def toggle(self):
        if not self.targets_ready():
            return False
        self.enabled = not self.enabled
        if self.enabled:
            self.converged = False
        return True

    def get_camera_intrinsics(self, fovy, width, height):
        """根据 XML 中的 fovy 计算内参矩阵 K"""
        f = (height / 2) / np.tan(np.deg2rad(fovy) / 2)
        return np.array([
            [f, 0, width / 2],
            [0, f, height / 2],
            [0, 0, 1]
        ])

    def solve_servo(self, frames):
        """根据两台相机中点击的目标像素计算关节速度。"""
        jacobians = []
        errors = []
        self.last_error_by_camera = {}

        ee_site_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "end")
        p_ee_world = self.d.site_xpos[ee_site_id]
        jac_p = np.zeros((3, self.m.nv))
        jac_r = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jac_p, jac_r, ee_site_id)

        for cam_name in self.camera_names:
            frame = frames[cam_name]
            target_uv_px = self.target_pixels[cam_name]
            cam_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            fovy = self.m.cam_fovy[cam_id]
            K = self.get_camera_intrinsics(fovy, frame.shape[1], frame.shape[0])

            if target_uv_px is not None:
                center_pt = (int(target_uv_px[0]), int(target_uv_px[1]))
                cv2.drawMarker(frame, center_pt, (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
                cv2.putText(frame, "TARGET", (center_pt[0] + 10, center_pt[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            R_cam_mj = self.d.cam_xmat[cam_id].reshape(3, 3)
            R_mj2cv = np.diag([1.0, -1.0, -1.0])
            R_cam_cv = R_cam_mj @ R_mj2cv
            p_ee_cam = R_cam_cv.T @ (p_ee_world - self.d.cam_xpos[cam_id])
            Xc, Yc, Zc = p_ee_cam
            if Zc <= 0.01:
                continue

            fx, fy = K[0, 0], K[1, 1]
            ee_uv_px = np.array([
                fx * Xc / Zc + K[0, 2],
                fy * Yc / Zc + K[1, 2],
            ])
            ee_pt = (int(ee_uv_px[0]), int(ee_uv_px[1]))
            cv2.drawMarker(frame, ee_pt, (255, 0, 0), cv2.MARKER_STAR, 18, 2)
            cv2.putText(frame, "EE", (ee_pt[0] + 10, ee_pt[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            if target_uv_px is None:
                continue

            projection_jacobian = np.array([
                [fx / Zc, 0.0, -fx * Xc / (Zc * Zc)],
                [0.0, fy / Zc, -fy * Yc / (Zc * Zc)],
            ])
            camera_position_jacobian = R_cam_cv.T @ jac_p[:, self.joint_dof_indices]
            jacobians.append(projection_jacobian @ camera_position_jacobian)
            pixel_error = target_uv_px - ee_uv_px
            errors.append(pixel_error)
            self.last_error_by_camera[cam_name] = float(np.linalg.norm(pixel_error))

        self.last_error_px = float(np.linalg.norm(np.concatenate(errors))) if errors else None
        if self.enabled and self.last_error_px is not None and self.last_error_px < 5.0:
            self.enabled = False
            self.converged = True
            print(f"[Converged] Combined pixel error: {self.last_error_px:.2f} px")
            return np.zeros(6)
        if not self.enabled or len(jacobians) != len(self.camera_names):
            return np.zeros(6)

        J_all = np.vstack(jacobians)
        error_all = np.concatenate(errors)
        normal_matrix = J_all.T @ J_all + self.damping * np.eye(6)
        dq = self.gain * np.linalg.solve(normal_matrix, J_all.T @ error_all)
        return np.clip(dq, -self.max_joint_speed, self.max_joint_speed)

class MujocoSim:
    WINDOW_NAME = "High & Low Camera Servo"

    def __init__(self, xml_path):
        self.m = mujoco.MjModel.from_xml_path(str(xml_path)) #model
        self.d = mujoco.MjData(self.m)
        self.initial_q = np.array(
            [0.0, 0.2 * np.pi, 0.3 * np.pi, 0.0, -0.35 * np.pi, 0.0],
            dtype=float,
        )
        joint_qpos_indices = [
            self.m.jnt_qposadr[
                mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")
            ]
            for i in range(1, 7)
        ]
        self.d.qpos[joint_qpos_indices] = self.initial_q
        self.d.ctrl[:6] = self.initial_q
        mujoco.mj_forward(self.m, self.d)
        
        # self.cam_width, self.cam_height = 640, 480
        self.cam_width, self.cam_height = 1280, 720

        # self.camera_names = ["eye_in_hand", "eye_to_hand_high", "eye_to_hand_low"]
        self.camera_names = ["eye_to_hand_high", "eye_to_hand_low"]
        self.display_camera_width = 640
        self.display_height = 360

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

    def _on_mouse(self, event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        camera_index = min(x // self.display_camera_width, len(self.camera_names) - 1)
        camera_name = self.camera_names[camera_index]
        local_x = x - camera_index * self.display_camera_width
        if not (0 <= local_x < self.display_camera_width and 0 <= y < self.display_height):
            return

        pixel = np.array([
            local_x * self.cam_width / self.display_camera_width,
            y * self.cam_height / self.display_height,
        ])
        self.controller.set_target_pixel(camera_name, pixel)
        print(f"[Target] {camera_name}: ({pixel[0]:.1f}, {pixel[1]:.1f}) px")
        if self.controller.targets_ready():
            print("[Ready] Both targets selected. Press SPACE to start visual servoing.")

    def _compose_display(self, frames):
        display_frames = [
            cv2.resize(frames[name], (self.display_camera_width, self.display_height))
            for name in self.camera_names
        ]
        combined = np.hstack(display_frames)

        if self.controller.converged:
            status = "CONVERGED (< 5 px) | R: select a new target | Q: quit"
            status_color = (80, 230, 80)
        elif self.controller.enabled:
            status = "RUNNING - SPACE: pause | R: reselect | Q: quit"
            status_color = (80, 230, 80)
        elif self.controller.targets_ready():
            status = "READY - press SPACE to start | R: reselect | Q: quit"
            status_color = (0, 220, 255)
        else:
            status = "CLICK the SAME target feature in LEFT and RIGHT views | Q: quit"
            status_color = (0, 220, 255)

        cv2.rectangle(combined, (0, 0), (combined.shape[1], 34), (15, 15, 15), -1)
        cv2.putText(combined, status, (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, status_color, 2, cv2.LINE_AA)
        cv2.putText(combined, "HIGH CAMERA", (12, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(combined, "LOW CAMERA", (self.display_camera_width + 12, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        if self.controller.last_error_px is not None:
            error_text = f"combined pixel error: {self.controller.last_error_px:.1f} px"
            cv2.rectangle(combined, (0, self.display_height - 31),
                          (360, self.display_height), (15, 15, 15), -1)
            cv2.putText(combined, error_text, (12, self.display_height - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        return combined
    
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
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)
        print("\nVisual-servo controls:")
        print("  1. Click the same physical feature in the LEFT and RIGHT camera views.")
        print("  2. Press SPACE to start or pause servoing.")
        print("  3. Press R to clear targets, or Q to quit.\n")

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

                if self.controller.enabled:
                    ee_site_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "end")
                    self.ee_trajectory.append(np.copy(self.d.site_xpos[ee_site_id]))

                # 5. 可视化
                cv2.imshow(self.WINDOW_NAME, self._compose_display(frames))
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('r'):
                    self.controller.clear_targets()
                    print("[Reset] Targets cleared. Click both camera views again.")
                elif key == ord(' '):
                    if self.controller.toggle():
                        print("[Control] RUNNING" if self.controller.enabled else "[Control] PAUSED")
                    else:
                        print("[Control] Select a target in both camera views first.")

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

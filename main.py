
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import cv2
import glfw
import numpy as np


class MujocoSim:
    def __init__(self, xml_path):
        # 加载模型和数据
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)

        # 渲染配置
        self.cam_width = 640
        self.cam_height = 480
        self.camera_names = ["eye_in_hand", "eye_to_hand_high", "eye_to_hand_low"]

        # 初始化离屏渲染环境
        self._init_glfw()
        self.scn = mujoco.MjvScene(self.m, maxgeom=1000)
        self.ctx = mujoco.MjrContext(self.m, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()

    def _init_glfw(self):
        if not glfw.init():
            raise Exception("Could not initialize GLFW")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        self.window = glfw.create_window(self.cam_width, self.cam_height, "Render Window", None, None)
        glfw.make_context_current(self.window)

    def get_camera_frame(self, cam_name):
        """获取指定相机的 RGB 图像"""
        cam_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id == -1:
            print(f"Warning: Camera {cam_name} not found!")
            return np.zeros((self.cam_height, self.cam_width, 3), dtype=np.uint8)

        # 设置当前相机
        self.cam.fixedcamid = cam_id
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED

        # 更新场景并渲染
        viewport = mujoco.MjrRect(0, 0, self.cam_width, self.cam_height)
        mujoco.mjv_updateScene(self.m, self.d, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        mujoco.mjr_render(viewport, self.scn, self.ctx)

        # 读取像素
        rgb = np.zeros((self.cam_height, self.cam_width, 3), dtype=np.uint8)
        depth = np.zeros((self.cam_height, self.cam_width), dtype=np.float32)
        mujoco.mjr_readPixels(rgb, depth, viewport, self.ctx)

        # 垂直翻转并转换颜色通道 (RGB -> BGR) 适配 OpenCV
        return cv2.cvtColor(np.flipud(rgb), cv2.COLOR_RGB2BGR)

    def get_combined_images(self):
        """并排获取所有相机的图像"""
        frames = []
        for name in self.camera_names:
            frame = self.get_camera_frame(name)
            # 在图像上标注相机名称
            cv2.putText(frame, name, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            frames.append(frame)

        # 水平拼接图像
        return np.hstack(frames)

    def run(self):
        with mujoco.viewer.launch_passive(self.m, self.d) as viewer:
            while viewer.is_running():
                step_start = time.time()

                # 物理仿真步进
                mujoco.mj_step(self.m, self.d)

                # 获取并显示并排图像
                combined_img = self.get_combined_images()

                # 调整窗口大小以便显示三个画面 (可选)
                display_img = cv2.resize(combined_img, (1280, 320))
                cv2.imshow("Multi-Camera View (Hand / High / Low)", display_img)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

                # 同步物理查看器
                with viewer.lock():
                    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(self.d.time % 2)
                viewer.sync()

                # 维持仿真频率
                elapsed = time.time() - step_start
                if elapsed < self.m.opt.timestep:
                    time.sleep(self.m.opt.timestep - elapsed)

        cv2.destroyAllWindows()
        glfw.terminate()


if __name__ == "__main__":
    XML_PATH = Path(__file__).with_name("scene.xml")
    sim = MujocoSim(XML_PATH)
    sim.run()

import argparse
import time
from pathlib import Path

import glfw
import mujoco
import mujoco.viewer
import numpy as np


JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
DEFAULT_Q = np.array([0.0, 0.2 * np.pi, 0.3 * np.pi, 0.0, -0.35 * np.pi, 0.0], dtype=float)


def rotation_matrix_to_euler_xyz(rot):
    sy = np.sqrt(rot[0, 0] * rot[0, 0] + rot[1, 0] * rot[1, 0])
    singular = sy < 1e-9
    if singular:
        x = np.arctan2(-rot[1, 2], rot[1, 1])
        y = np.arctan2(-rot[2, 0], sy)
        z = 0.0
    else:
        x = np.arctan2(rot[2, 1], rot[2, 2])
        y = np.arctan2(-rot[2, 0], sy)
        z = np.arctan2(rot[1, 0], rot[0, 0])
    return np.array([x, y, z], dtype=float)


class PregraspPoseFinder:
    def __init__(self, xml_path, site_name="end", initial_q=None, step=0.01):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.site_name = site_name
        self.step = float(step)
        self.selected_joint = 0
        self.paused = False

        self.joint_ids = [self._name_to_id(mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_NAMES]
        self.qpos_indices = [int(self.model.jnt_qposadr[joint_id]) for joint_id in self.joint_ids]
        self.site_id = self._name_to_id(mujoco.mjtObj.mjOBJ_SITE, site_name)

        q = DEFAULT_Q.copy() if initial_q is None else np.asarray(initial_q, dtype=float)
        self.set_q(q)
        self.print_help()
        self.print_pose("initial")

    def _name_to_id(self, obj_type, name):
        obj_id = mujoco.mj_name2id(self.model, obj_type, name)
        if obj_id < 0:
            raise RuntimeError(f"MuJoCo object not found: {name}")
        return int(obj_id)

    def current_q(self):
        return np.array([self.data.qpos[i] for i in self.qpos_indices], dtype=float)

    def joint_limits(self):
        lower = np.full(len(JOINT_NAMES), -np.inf, dtype=float)
        upper = np.full(len(JOINT_NAMES), np.inf, dtype=float)
        for i, joint_id in enumerate(self.joint_ids):
            if bool(self.model.jnt_limited[joint_id]):
                lower[i], upper[i] = self.model.jnt_range[joint_id]
        return lower, upper

    def clip_q(self, q):
        lower, upper = self.joint_limits()
        return np.clip(np.asarray(q, dtype=float), lower, upper)

    def set_q(self, q):
        q = self.clip_q(q)
        for qpos_index, value in zip(self.qpos_indices, q):
            self.data.qpos[qpos_index] = value
        if self.data.ctrl.size >= len(q):
            self.data.ctrl[: len(q)] = q
        mujoco.mj_forward(self.model, self.data)

    def nudge_selected_joint(self, direction):
        q = self.current_q()
        q[self.selected_joint] += direction * self.step
        self.set_q(q)
        self.print_pose(f"{JOINT_NAMES[self.selected_joint]} {'+' if direction > 0 else '-'}")

    def print_pose(self, label="pose"):
        q = self.current_q()
        pos = np.copy(self.data.site_xpos[self.site_id])
        rot = self.data.site_xmat[self.site_id].reshape(3, 3).copy()
        quat = np.zeros(4, dtype=float)
        mujoco.mju_mat2Quat(quat, rot.reshape(-1))
        euler = rotation_matrix_to_euler_xyz(rot)

        print(f"\n[{label}]")
        print("q_rad =", np.array2string(q, precision=6, separator=", "))
        print("q_deg =", np.array2string(np.rad2deg(q), precision=3, separator=", "))
        print("ee_pos_xyz =", np.array2string(pos, precision=6, separator=", "))
        print("ee_quat_wxyz =", np.array2string(quat, precision=6, separator=", "))
        print("ee_euler_xyz_rad =", np.array2string(euler, precision=6, separator=", "))
        print("ee_euler_xyz_deg =", np.array2string(np.rad2deg(euler), precision=3, separator=", "))

    def print_help(self):
        print(
            "\nManual pregrasp pose finder\n"
            "  1-6        select joint\n"
            "  Left / [   decrease selected joint\n"
            "  Right / ]  increase selected joint\n"
            "  - / =      decrease / increase step size\n"
            "  p / Space  print joint angles and end-effector pose\n"
            "  r          reset to initial pose\n"
            "  h          show this help\n"
            "  q / Esc    quit\n"
        )

    def key_callback(self, keycode):
        if glfw.KEY_1 <= keycode <= glfw.KEY_6:
            self.selected_joint = keycode - glfw.KEY_1
            print(f">>> selected {JOINT_NAMES[self.selected_joint]}; step={self.step:.5f} rad")
        elif keycode in (glfw.KEY_LEFT, glfw.KEY_LEFT_BRACKET):
            self.nudge_selected_joint(-1.0)
        elif keycode in (glfw.KEY_RIGHT, glfw.KEY_RIGHT_BRACKET):
            self.nudge_selected_joint(1.0)
        elif keycode in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            self.step = max(self.step * 0.5, 1e-5)
            print(f">>> step={self.step:.5f} rad")
        elif keycode in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            self.step = min(self.step * 2.0, 0.5)
            print(f">>> step={self.step:.5f} rad")
        elif keycode in (glfw.KEY_P, glfw.KEY_SPACE):
            self.print_pose("current")
        elif keycode == glfw.KEY_R:
            self.set_q(DEFAULT_Q)
            self.print_pose("reset")
        elif keycode == glfw.KEY_H:
            self.print_help()
        elif keycode in (glfw.KEY_Q, glfw.KEY_ESCAPE):
            self.paused = True

    def run(self):
        with mujoco.viewer.launch_passive(
            self.model,
            self.data,
            key_callback=self.key_callback,
        ) as viewer:
            while viewer.is_running() and not self.paused:
                if self.data.ctrl.size >= len(JOINT_NAMES):
                    self.data.ctrl[: len(JOINT_NAMES)] = self.current_q()
                mujoco.mj_step(self.model, self.data)
                viewer.sync()
                time.sleep(self.model.opt.timestep)
        self.print_pose("final")


def parse_args():
    parser = argparse.ArgumentParser(description="Manually adjust robot joints and print pregrasp pose.")
    parser.add_argument("--xml", type=Path, default=Path(__file__).with_name("scene.xml"))
    parser.add_argument("--site", default="end")
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--q", type=float, nargs=6, metavar=("J1", "J2", "J3", "J4", "J5", "J6"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    finder = PregraspPoseFinder(args.xml, site_name=args.site, initial_q=args.q, step=args.step)
    finder.run()

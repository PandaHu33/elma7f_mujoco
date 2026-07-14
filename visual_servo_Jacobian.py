import time
import sys
import csv
from pathlib import Path

import cv2
import glfw
import mujoco
import mujoco.viewer
import numpy as np

sys.path.append(r"D:\Study\visual servo\visualservo_ws\sense_ws")
sys.path.append(r"D:\Study\visual servo\visualservo_ws\weights")

from tracker_packer import InteractionPointTracker
from tool_packer import draw_mask_result


JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
TARGET_BODY_NAME = "tea_set"
EE_SITE_NAME = "end"
PREGRASP_HEIGHT = 0.10
PREGRASP_DURATION = 4.0
PREGRASP_SETTLE_TIME = 1.0
FORBIDDEN_ZONE_RADIUS = 0.08
PREGRASP_LOG_PATH = Path(__file__).with_name("results") / "pregrasp_planning_log.csv"
PLANNING_OBSTACLES = "table,target_object,forbidden_cylinder_above_target"
INITIAL_POSES = {
    "front": np.array([0.0, 0.2 * np.pi, 0.3 * np.pi, 0.0, -0.35 * np.pi, 0.0], dtype=float),
    "side": np.array([0.75, 0.15 * np.pi, 0.35 * np.pi, -0.45, -0.30 * np.pi, 0.25], dtype=float),
    "far_random": np.array([-1.05, 0.45, 1.25, 0.80, -1.10, -0.60], dtype=float),
}
INITIAL_POSE_NAME = "front"


def plan_joint_trajectory(q_init, q_goal, duration, dt):
    q_init = np.asarray(q_init, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)
    if q_init.shape != q_goal.shape:
        raise ValueError("q_init and q_goal must have the same shape.")
    if duration <= 0.0 or dt <= 0.0:
        raise ValueError("duration and dt must be positive.")

    num_steps = int(np.ceil(duration / dt))
    q_delta = q_goal - q_init
    q_cmd_list = []
    for t in np.linspace(0.0, duration, num_steps + 1):
        s = np.clip(t / duration, 0.0, 1.0)
        alpha = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        q_cmd_list.append(q_init + alpha * q_delta)
    return q_cmd_list


class VisualServoJacobianController:
    """Uncalibrated IBVS controller with an online image-joint Jacobian estimate."""

    def __init__(self, model, data, first_frames, get_frames):
        self.m = model
        self.d = data
        self.get_frames = get_frames

        self.camera_names = ["eye_to_hand_high", "eye_to_hand_low"]
        first_frame_shape = first_frames[self.camera_names[0]].shape
        self.cam_height = int(first_frame_shape[0])
        self.cam_width = int(first_frame_shape[1])
        self.joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        self.joint_ids = self._get_joint_ids()
        self.dof_indices = self._get_dof_indices()
        self.qpos_indices = self._get_qpos_indices()
        self.joint_lower, self.joint_upper = self._get_joint_limits()
        self.dof = len(self.joint_names)
        self.cmd_q = None
        self.ee_site_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "end")
        if self.ee_site_id < 0:
            raise RuntimeError("Site not found: end")

        self.control_gain = 0.03
        self.jacobian_update_gain = 0.2
        self.jacobian_update_rho = 1e-6
        self.jacobian_damping_mu = 1e-3
        self.min_jacobian_update_motion = 1e-10
        self.max_joint_speed = 0.8
        self.init_probe_step = 0.018
        self.init_settle_steps = 25

        self.target_trackers = {}
        self.tool_trackers = {}
        self.prev_tool_point = None
        self.prev_q = None
        self.J_img_q = None
        self.jacobian_initialized = False

        self._initialize_trackers(first_frames)
        self._initialize_estimated_jacobian()
        self.cmd_q = self._current_q().copy()

    def _get_joint_ids(self):
        ids = []
        for name in self.joint_names:
            joint_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise RuntimeError(f"Joint not found: {name}")
            ids.append(int(joint_id))
        return ids

    def _get_dof_indices(self):
        indices = []
        for joint_id in self.joint_ids:
            indices.append(int(self.m.jnt_dofadr[joint_id]))
        return indices

    def _get_qpos_indices(self):
        indices = []
        for joint_id in self.joint_ids:
            indices.append(int(self.m.jnt_qposadr[joint_id]))
        return indices

    def _get_joint_limits(self):
        lower = np.full(len(self.joint_ids), -np.inf, dtype=float)
        upper = np.full(len(self.joint_ids), np.inf, dtype=float)
        for i, joint_id in enumerate(self.joint_ids):
            if bool(self.m.jnt_limited[joint_id]):
                lower[i], upper[i] = self.m.jnt_range[joint_id]
        return lower, upper

    def _clip_to_joint_limits(self, q):
        return np.clip(np.asarray(q, dtype=float), self.joint_lower, self.joint_upper)

    def _current_q(self):
        return np.array([self.d.qpos[i] for i in self.qpos_indices], dtype=float)

    def _set_position_command(self, q):
        self.d.ctrl[: self.dof] = self._clip_to_joint_limits(q)

    def _camera_intrinsic_focal(self, camera_name):
        cam_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            raise RuntimeError(f"Camera not found: {camera_name}")
        fovy = self.m.cam_fovy[cam_id]
        return (self.cam_height / 2.0) / np.tan(np.deg2rad(fovy) / 2.0)

    @staticmethod
    def _format_bbox(bbox_cv):
        x, y, w, h = bbox_cv
        return np.array([x, y, x + w, y + h], dtype=np.float32)

    @staticmethod
    def _select_point(window_name, image):
        selected = []

        def click_event(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                selected.append([x, y])

        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, click_event)
        while True:
            cv2.imshow(window_name, image)
            key = cv2.waitKey(1) & 0xFF
            if selected:
                break
            if key == 27:
                cv2.destroyWindow(window_name)
                raise RuntimeError("Point selection cancelled.")
        cv2.destroyWindow(window_name)
        return np.array(selected[0], dtype=np.float32)

    def _make_tracker(self, frame, camera_name, role):
        """初始化一个交互点追踪器，用户通过界面选择初始 bbox 和特征点。"""
        print(f"\n>>> [{camera_name}] Select {role} bbox, then click its feature point.")

        original_init = InteractionPointTracker.__init_by_ui__
        InteractionPointTracker.__init_by_ui__ = lambda self, frame, use_bbox=False: True
        try:
            tracker = InteractionPointTracker(
                frame=frame,
                enable_timing=False,
                enable_superpoint_correction=True,
                enable_step5_thread=True,
            )
        finally:
            InteractionPointTracker.__init_by_ui__ = original_init

        bbox = cv2.selectROI(f"Select {role}: {camera_name}", frame, False)
        cv2.destroyWindow(f"Select {role}: {camera_name}")
        bbox = self._format_bbox(bbox)
        _, mask = tracker.sam_detector.detect(frame, bbox)
        if mask is None:
            raise RuntimeError(f"SAM failed to initialize {role} in {camera_name}.")

        tracker.bbox = bbox
        tracker.mask = mask
        point = self._select_point(
            
            f"Click {role} point: {camera_name}",
            draw_mask_result(frame, mask, bbox),
        )
        tracker.anchor_point = point.reshape(1, 2)
        return tracker
    
    def _initialize_trackers(self, first_frames):
        '''Initialize trackers for all cameras using the first frames.'''
        self._show_initial_site_projection(first_frames)
        for camera_name in self.camera_names:
            frame = first_frames[camera_name]
            self.target_trackers[camera_name] = self._make_tracker(frame, camera_name, "target")
            self.tool_trackers[camera_name] = self._make_tracker(frame, camera_name, "tool/EE")

        print("\n>>> Trackers initialized. The controller will now probe joints to estimate J_img_q.")

    def _update_trackers(self, frames, draw=True):
        """更新追踪器"""
        tool_points = []
        target_points = []
        output_frames = {}

        for camera_name in self.camera_names:
            frame = frames[camera_name]
            target_pt, target_bbox, target_mask = self.target_trackers[camera_name].update(frame)
            tool_pt, tool_bbox, tool_mask = self.tool_trackers[camera_name].update(frame)
            if target_pt is None or tool_pt is None:
                return None, None, frames

            target_pt = target_pt.reshape(-1)[:2].astype(float)
            tool_pt = tool_pt.reshape(-1)[:2].astype(float)
            target_points.extend(target_pt.tolist())
            tool_points.extend(tool_pt.tolist())


            if draw:
                display = draw_mask_result(frame, target_mask, target_bbox)
                display = draw_mask_result(display, tool_mask, tool_bbox)
                self._draw_point(display, target_pt, (0, 0, 255), "target")
                self._draw_point(display, tool_pt, (255, 0, 0), "tool")
                site_pt = self._site_projection_for_camera(camera_name)
                if np.all(np.isfinite(site_pt)):
                    self._draw_point(display, site_pt, (255, 0, 255), "site=end")
                cv2.line(
                    display,
                    tuple(np.round(tool_pt).astype(int)),
                    tuple(np.round(target_pt).astype(int)),
                    (0, 255, 255),
                    2,
                )
                output_frames[camera_name] = display
            else:
                output_frames[camera_name] = frame

        return np.array(tool_points), np.array(target_points), output_frames

    @staticmethod
    def _draw_point(frame, point, color, label):
        p = tuple(np.round(point).astype(int))
        cv2.drawMarker(frame, p, color, cv2.MARKER_CROSS, 22, 2)
        cv2.putText(frame, label, (p[0] + 10, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    def _site_projection_for_camera(self, camera_name):
        point_world = np.copy(self.d.site_xpos[self.ee_site_id])
        return self._project_world_point(point_world, camera_name)

    def _show_initial_site_projection(self, first_frames):
        projected_frames = []
        for camera_name in self.camera_names:
            frame = first_frames[camera_name].copy()
            site_pt = self._site_projection_for_camera(camera_name)
            if np.all(np.isfinite(site_pt)):
                self._draw_point(frame, site_pt, (255, 0, 255), "site=end")
                print(f">>> Initial site=end projection [{camera_name}]: {np.round(site_pt, 2).tolist()}")
            else:
                print(f">>> Initial site=end projection [{camera_name}]: outside/behind camera")
            projected_frames.append(frame)

        combined = np.hstack(projected_frames)
        cv2.imshow("Initial MuJoCo site=end projection", cv2.resize(combined, (1000, 375)))
        print(">>> MuJoCo site=end projection is shown in magenta. Press any key to continue selecting points.")
        cv2.waitKey(0)
        cv2.destroyWindow("Initial MuJoCo site=end projection")

    def _project_world_point(self, point_world, camera_name):
        cam_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        R_wc = self.d.cam_xmat[cam_id].reshape(3, 3)
        t_wc = self.d.cam_xpos[cam_id]
        point_cam = R_wc.T @ (np.asarray(point_world, dtype=float) - t_wc)

        depth = -point_cam[2]
        if depth <= 1e-9:
            return np.array([np.nan, np.nan], dtype=float)

        focal = self._camera_intrinsic_focal(camera_name)
        u = self.cam_width * 0.5 + focal * point_cam[0] / depth
        v = self.cam_height * 0.5 - focal * point_cam[1] / depth
        return np.array([u, v], dtype=float)

    def _step_to_command(self, q_cmd, steps=None):
        steps = self.init_settle_steps if steps is None else steps
        self._set_position_command(q_cmd)
        for _ in range(steps):
            mujoco.mj_step(self.m, self.d)

    def _initialize_estimated_jacobian(self):
        frames = self.get_frames()
        feature0, _, _ = self._update_trackers(frames, draw=False) #第一个返回值为tool点的像素坐标，第二个返回值为target点的像素坐标，第三个返回值为带有tracker绘制的图像帧字典
        if feature0 is None:
            raise RuntimeError("Cannot initialize Jacobian because tool tracking failed.")

        self.J_img_q = np.zeros((feature0.size, self.dof), dtype=float)#初始化雅可比 4*6 的零矩阵，行数等于图像特征的维度（两个相机的uv_tool），列数等于机器人关节的自由度（这里是6）
        # Keep this baseline fixed; every probing column is measured from feature0.
        q0 = self._current_q()
        feature0 = feature0.copy()
        returned_feature = feature0.copy()

        #逐个关节小幅震动
        for col in range(self.dof):
            q_cmd = q0.copy()
            q_cmd[col] += self.init_probe_step
            q_cmd = self._clip_to_joint_limits(q_cmd)
            self._step_to_command(q_cmd)

            frames = self.get_frames()
            feature_new, _, _ = self._update_trackers(frames, draw=False)
            if feature_new is None:
                raise RuntimeError(f"Tool tracking failed during joint-{col + 1} probing.")

            dq = self._current_q()[col] - q0[col]
            if abs(dq) > 1e-8:
                self.J_img_q[:, col] = (feature_new - feature0) / dq

            self._step_to_command(q0)
            frames = self.get_frames()
            returned_feature, _, _ = self._update_trackers(frames, draw=False)
            if returned_feature is None:
                raise RuntimeError(f"Tool tracking failed while returning to q0 after joint-{col + 1} probing.")

        self.prev_tool_point = returned_feature.copy()
        self.prev_q = self._current_q().copy()
        self.jacobian_initialized = True
        print(f">>> Initial uncalibrated image Jacobian estimated: {self.J_img_q.shape[0]}x{self.J_img_q.shape[1]}")

    def _update_estimated_jacobian(self, tool_point, q):
        if not self.jacobian_initialized or self.prev_tool_point is None or self.prev_q is None:
            return

        dx = tool_point - self.prev_tool_point
        dq = q - self.prev_q
        dq_norm2 = float(dq @ dq)
        if dq_norm2 < self.min_jacobian_update_motion:
            return

        residual = dx - self.J_img_q @ dq
        self.J_img_q += (
            self.jacobian_update_gain
            * np.outer(residual, dq)
            / (self.jacobian_update_rho + dq_norm2)
        )

    def solve_servo(self, frames):
        tool_point, target_point, display_frames = self._update_trackers(frames, draw=True)
        if tool_point is None:
            print("[Warning] Tracking failed; holding joints.")
            return np.zeros(self.dof), display_frames

        q = self._current_q()
        self._update_estimated_jacobian(tool_point, q)

        error = tool_point - target_point
        H = self.J_img_q @ self.J_img_q.T + self.jacobian_damping_mu * np.eye(self.J_img_q.shape[0])
        y = np.linalg.solve(H, error)
        dq = -self.control_gain * self.J_img_q.T @ y
        dq = np.clip(dq, -self.max_joint_speed, self.max_joint_speed)

        self.prev_tool_point = tool_point.copy()
        self.prev_q = q.copy()

        err_norm = np.linalg.norm(error)
        print(f"image_error={err_norm:.2f}px dq={np.round(dq, 4)}")
        return dq, display_frames


class MujocoSim:
    INITIAL_Q = INITIAL_POSES[INITIAL_POSE_NAME]

    def __init__(self, xml_path):
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)

        self.cam_width, self.cam_height = 1280, 720
        self.camera_names = ["eye_to_hand_high", "eye_to_hand_low"]

        self._init_glfw()
        self.scn = mujoco.MjvScene(self.m, maxgeom=1000)
        self.ctx = mujoco.MjrContext(self.m, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()

        self._set_initial_pose(self.INITIAL_Q)
        self._move_to_pregrasp()
        mujoco.mj_forward(self.m, self.d)
        first_frames = self.get_frames()
        self.controller = VisualServoJacobianController(self.m, self.d, first_frames, self.get_frames)
        self.d.ctrl[:6] = self.controller._current_q()

    def _joint_ids(self):
        ids = []
        for name in JOINT_NAMES:
            joint_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise RuntimeError(f"Joint not found: {name}")
            ids.append(int(joint_id))
        return ids

    def _dof_indices(self):
        return [int(self.m.jnt_dofadr[joint_id]) for joint_id in self._joint_ids()]

    def _qpos_indices(self):
        return [int(self.m.jnt_qposadr[joint_id]) for joint_id in self._joint_ids()]

    def _clip_initial_q(self, q):
        q = np.asarray(q, dtype=float).copy()
        for i, joint_id in enumerate(self._joint_ids()):
            if bool(self.m.jnt_limited[joint_id]):
                q[i] = np.clip(q[i], self.m.jnt_range[joint_id, 0], self.m.jnt_range[joint_id, 1])
        return q

    def _set_initial_pose(self, q):
        q = self._clip_initial_q(q)
        for i, joint_id in enumerate(self._joint_ids()):
            qpos_adr = int(self.m.jnt_qposadr[joint_id])
            self.d.qpos[qpos_adr] = q[i]
            if i < self.d.ctrl.size:
                self.d.ctrl[i] = q[i]
        mujoco.mj_forward(self.m, self.d)
        print(f">>> Initial pose q(rad): {np.round(q, 4)}")

    def _current_q(self):
        return np.array([self.d.qpos[i] for i in self._qpos_indices()], dtype=float)

    def _write_robot_qpos(self, q):
        q = self._clip_initial_q(q)
        for qpos_index, q_value in zip(self._qpos_indices(), q):
            self.d.qpos[qpos_index] = q_value
        if self.d.ctrl.size >= len(q):
            self.d.ctrl[: len(q)] = q
        mujoco.mj_forward(self.m, self.d)

    def _target_pregrasp_position(self):
        target_body_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, TARGET_BODY_NAME)
        if target_body_id < 0:
            raise RuntimeError(f"Target body not found: {TARGET_BODY_NAME}")
        return np.copy(self.d.xpos[target_body_id]) + np.array([0.0, 0.0, PREGRASP_HEIGHT], dtype=float)

    def _site_position(self):
        site_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
        if site_id < 0:
            raise RuntimeError(f"Site not found: {EE_SITE_NAME}")
        return np.copy(self.d.site_xpos[site_id])

    def _solve_pregrasp_ik(self, q_seed, target_pos, max_iters=250, tolerance=1e-4):
        site_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, EE_SITE_NAME)
        q = self._clip_initial_q(q_seed)
        dof_indices = self._dof_indices()
        jac_pos = np.zeros((3, self.m.nv), dtype=float)
        jac_rot = np.zeros((3, self.m.nv), dtype=float)
        damping = 1e-3

        for _ in range(max_iters):
            self._write_robot_qpos(q)
            error = target_pos - self._site_position()
            if np.linalg.norm(error) < tolerance:
                break

            mujoco.mj_jacSite(self.m, self.d, jac_pos, jac_rot, site_id)
            J = jac_pos[:, dof_indices]
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), error)
            q = self._clip_initial_q(q + np.clip(dq, -0.08, 0.08))

        self._write_robot_qpos(q)
        return q

    def _robot_geom_contact(self):
        for contact_index in range(self.d.ncon):
            contact = self.d.contact[contact_index]
            body1 = int(self.m.geom_bodyid[contact.geom1])
            body2 = int(self.m.geom_bodyid[contact.geom2])
            name1 = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, body1) or ""
            name2 = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, body2) or ""
            robot1 = name1 == "base_link" or name1.startswith("link")
            robot2 = name2 == "base_link" or name2.startswith("link")
            if robot1 != robot2:
                return True
        return False

    def _violates_forbidden_zone(self, pregrasp_pos):
        ee_pos = self._site_position()
        xy_error = np.linalg.norm(ee_pos[:2] - pregrasp_pos[:2])
        return bool(xy_error < FORBIDDEN_ZONE_RADIUS and ee_pos[2] < pregrasp_pos[2] - 0.005)

    def _execute_joint_trajectory(self, q_cmd_list, hold_time, pregrasp_pos):
        obstacle_free = True
        dt = self.m.opt.timestep
        hold_steps = max(1, int(round(hold_time / dt)))

        for q_cmd in q_cmd_list:
            self.d.ctrl[:6] = self._clip_initial_q(q_cmd)
            mujoco.mj_step(self.m, self.d)
            obstacle_free = (
                obstacle_free
                and not self._robot_geom_contact()
                and not self._violates_forbidden_zone(pregrasp_pos)
            )

        q_goal = self._clip_initial_q(q_cmd_list[-1])
        for _ in range(hold_steps):
            self.d.ctrl[:6] = q_goal
            mujoco.mj_step(self.m, self.d)
            obstacle_free = (
                obstacle_free
                and not self._robot_geom_contact()
                and not self._violates_forbidden_zone(pregrasp_pos)
            )

        return obstacle_free

    def _append_pregrasp_log(self, row):
        PREGRASP_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "timestamp",
            "planner",
            "initial_pose_name",
            "planning_success",
            "planning_time_s",
            "obstacle_free",
            "obstacles",
            "pregrasp_target_xyz",
            "pregrasp_q",
            "final_ee_xyz",
            "final_ee_error_m",
        ]
        write_header = not PREGRASP_LOG_PATH.exists()
        with PREGRASP_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _move_to_pregrasp(self):
        q_init = self._current_q()
        target_pos = self._target_pregrasp_position()
        start_time = time.time()
        q_pregrasp = self._solve_pregrasp_ik(q_init, target_pos)
        planning_time = time.time() - start_time
        ik_error = np.linalg.norm(self._site_position() - target_pos)
        planning_success = bool(ik_error < 0.02)

        self._write_robot_qpos(q_init)
        q_cmd_list = plan_joint_trajectory(q_init, q_pregrasp, PREGRASP_DURATION, self.m.opt.timestep)
        obstacle_free = self._execute_joint_trajectory(q_cmd_list, PREGRASP_SETTLE_TIME, target_pos)
        final_ee_pos = self._site_position()
        final_ee_error = float(np.linalg.norm(final_ee_pos - target_pos))

        self._append_pregrasp_log(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "planner": "mujoco_ik_quintic_placeholder_for_moveit",
                "initial_pose_name": INITIAL_POSE_NAME,
                "planning_success": planning_success,
                "planning_time_s": f"{planning_time:.6f}",
                "obstacle_free": obstacle_free,
                "obstacles": PLANNING_OBSTACLES,
                "pregrasp_target_xyz": np.array2string(target_pos, precision=6, separator=" "),
                "pregrasp_q": np.array2string(q_pregrasp, precision=6, separator=" "),
                "final_ee_xyz": np.array2string(final_ee_pos, precision=6, separator=" "),
                "final_ee_error_m": f"{final_ee_error:.6f}",
            }
        )

        print(
            f">>> Pregrasp planning success={planning_success} "
            f"time={planning_time:.3f}s obstacle_free={obstacle_free} "
            f"ee_error={final_ee_error:.4f}m"
        )

    def _init_glfw(self):
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed.")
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

    def get_frames(self):
        return {name: self.get_camera_frame(name) for name in self.camera_names}

    def run(self):
        try:
            with mujoco.viewer.launch_passive(self.m, self.d) as viewer:
                while viewer.is_running():
                    step_start = time.time()

                    frames = self.get_frames()
                    dq, display_frames = self.controller.solve_servo(frames)

                    dt = max(self.m.opt.timestep, time.time() - step_start)
                    self.controller.cmd_q = self.controller._clip_to_joint_limits(self.controller.cmd_q + dq * dt)
                    self.d.ctrl[:6] = self.controller.cmd_q

                    mujoco.mj_step(self.m, self.d)

                    combined_img = np.hstack([display_frames["eye_to_hand_high"], display_frames["eye_to_hand_low"]])
                    cv2.imshow("Uncalibrated Jacobian Visual Servo", cv2.resize(combined_img, (1000, 375)))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                    viewer.sync()
                    elapsed = time.time() - step_start
                    if elapsed < self.m.opt.timestep:
                        time.sleep(self.m.opt.timestep - elapsed)
        finally:
            cv2.destroyAllWindows()
            glfw.terminate()


if __name__ == "__main__":
    XML_PATH = Path(__file__).with_name("scene.xml")
    sim = MujocoSim(XML_PATH)
    sim.run()

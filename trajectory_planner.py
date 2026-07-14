import argparse
import time
from pathlib import Path

import numpy as np


JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
DEFAULT_Q_INIT = np.array([0.0, 0.2 * np.pi, 0.3 * np.pi, 0.0, -0.35 * np.pi, 0.0], dtype=float)


def plan_joint_trajectory(q_init, q_goal, duration, dt):
    q_init = np.asarray(q_init, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)

    if q_init.shape != q_goal.shape:
        raise ValueError("q_init and q_goal must have the same shape.")
    if duration <= 0.0:
        raise ValueError("duration must be positive.")
    if dt <= 0.0:
        raise ValueError("dt must be positive.")

    num_steps = int(np.ceil(duration / dt))
    t_list = np.linspace(0.0, duration, num_steps + 1)
    q_delta = q_goal - q_init
    q_cmd_list = []

    for t in t_list:
        s = np.clip(t / duration, 0.0, 1.0)
        alpha = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
        q_cmd_list.append(q_init + alpha * q_delta)

    return q_cmd_list


def name_to_id(model, obj_type, name):
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise RuntimeError(f"MuJoCo object not found: {name}")
    return int(obj_id)


def get_qpos_indices(model):
    joint_ids = [name_to_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_NAMES]
    return [int(model.jnt_qposadr[joint_id]) for joint_id in joint_ids]


def set_robot_qpos(model, data, q, qpos_indices):
    for qpos_index, q_value in zip(qpos_indices, q):
        data.qpos[qpos_index] = q_value
    if data.ctrl.size >= len(q):
        data.ctrl[: len(q)] = q
    mujoco.mj_forward(model, data)


def current_robot_q(data, qpos_indices):
    return np.array([data.qpos[i] for i in qpos_indices], dtype=float)


def print_result(q_init, q_goal, q_final, duration, dt):
    final_error = np.linalg.norm(q_final - q_goal, ord=np.inf)
    print("\nTrajectory finished")
    print("q_init =", np.array2string(q_init, precision=6, separator=", "))
    print("q_goal =", np.array2string(q_goal, precision=6, separator=", "))
    print("q_final =", np.array2string(q_final, precision=6, separator=", "))
    print(f"duration={duration:.3f}s dt={dt:.6f}s final_max_abs_error={final_error:.6f} rad")
    print("PASS" if final_error < 0.02 else "FAIL: final joint error >= 0.02 rad")


def run_trajectory(xml_path, q_init, q_pregrasp, duration, dt, hold_time):
    global mujoco
    import mujoco
    import mujoco.viewer

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    qpos_indices = get_qpos_indices(model)

    q_init = np.asarray(q_init, dtype=float)
    q_pregrasp = np.asarray(q_pregrasp, dtype=float)
    q_cmd_list = plan_joint_trajectory(q_init, q_pregrasp, duration, dt)
    steps_per_cmd = max(1, int(round(dt / model.opt.timestep)))
    hold_steps = max(1, int(round(hold_time / model.opt.timestep)))

    set_robot_qpos(model, data, q_init, qpos_indices)

    print(f">>> Planned {len(q_cmd_list)} command frames.")
    print(f">>> MuJoCo timestep={model.opt.timestep:.6f}s, steps_per_cmd={steps_per_cmd}")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        for q_cmd in q_cmd_list:
            for _ in range(steps_per_cmd):
                data.ctrl[:6] = q_cmd
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(model.opt.timestep)

        for _ in range(hold_steps):
            data.ctrl[:6] = q_pregrasp
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)

    q_final = current_robot_q(data, qpos_indices)
    print_result(q_init, q_pregrasp, q_final, duration, dt)
    return q_cmd_list


def parse_args():
    parser = argparse.ArgumentParser(description="Run a smooth joint-space pregrasp trajectory in MuJoCo.")
    parser.add_argument("--xml", type=Path, default=Path(__file__).with_name("scene.xml"))
    parser.add_argument("--q-init", type=float, nargs=6, default=DEFAULT_Q_INIT)
    parser.add_argument("--q-pregrasp", type=float, nargs=6, required=True)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--hold", type=float, default=1.0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_trajectory(
        xml_path=args.xml,
        q_init=args.q_init,
        q_pregrasp=args.q_pregrasp,
        duration=args.duration,
        dt=args.dt,
        hold_time=args.hold,
    )

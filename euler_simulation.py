# import numpy as np
# from scipy.spatial.transform import Rotation as R
#
# # 输入您的 4x4 变换矩阵
# T_base_cam = np.array([
#     [ 0.00871473, -0.75380738, -0.65703766,  0.5688063 ],
#     [ 0.99979638, -0.00539065,  0.01944557,  0.33785372],
#     [-0.01820007, -0.65707334,  0.75360692,  0.0099361 ],
#     [ 0.,          0.,          0.,          1.        ]
# ])
# # T_base_cam = np.array([[ 0.04152882, -0.9558492,  -0.29090835,  0.09631998],
# #  [ 0.91889068,  0.15086509, -0.36452659,  0.75268704],
# #  [ 0.39232037, -0.25217461, 0.88458617, -0.02095908],
# #  [ 0.,         0.,          0.,          1.        ]])
# # 提取旋转矩阵
# rot_mat = T_base_cam[:3, :3]
#
# # 在 MuJoCo 中，默认的欧拉角顺序是 'xyz' (内部旋转 / 动轴旋转)
# r = R.from_matrix(rot_mat)
#
# # 计算弧度 (Radian) 和角度 (Degree)
# euler_rad = r.as_euler('xyz', degrees=False)
# euler_deg = r.as_euler('xyz', degrees=True)
#
# print(f"pos=\"{T_base_cam[0,3]:.5f} {T_base_cam[1,3]:.5f} {T_base_cam[2,3]:.5f}\"")
# print(f"euler (弧度)=\"{euler_rad[0]:.5f} {euler_rad[1]:.5f} {euler_rad[2]:.5f}\"")
# print(f"euler (角度)=\"{euler_deg[0]:.5f} {euler_deg[1]:.5f} {euler_deg[2]:.5f}\"")

# import numpy as np
# import mujoco
#
# m = mujoco.MjModel.from_xml_path('D:\Study\\visual servo\elma7f\scene.xml')
# d = mujoco.MjData(m)
# mujoco.mj_forward(m, d)
# # 假设 m (MjModel) 和 d (MjData) 已经初始化，并且执行过 mj_step 或 mj_forward
# # mujoco.mj_forward(m, d) # 如果还没进行物理步进，可以先调用 forward 更新一次运动学状态
#
# def get_body_world_matrix(m, d, body_name):
#     """
#     获取指定 body 在世界坐标系下的 4x4 齐次变换矩阵
#     """
#     # 1. 获取 body 的 ID
#     body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
#     if body_id == -1:
#         raise ValueError(f"找不到名为 '{body_name}' 的 body")
#
#     # 2. 获取世界坐标系下的绝对位置 (形状为 3,)
#     pos = d.xpos[body_id]
#
#     # 3. 获取世界坐标系下的绝对旋转矩阵
#     # 注意：MuJoCo 的 xmat 是一个长度为 9 的一维数组，需要 reshape 成 3x3
#     rot_mat = d.xmat[body_id].reshape(3, 3)
#
#     # 4. 拼装成 4x4 齐次变换矩阵
#     T_world = np.eye(4)           # 创建一个 4x4 的单位矩阵
#     T_world[:3, :3] = rot_mat     # 把左上角的 3x3 替换为旋转矩阵
#     T_world[:3, 3] = pos          # 把右上角的 3x1 替换为平移向量
#
#     return T_world
#
# # 测试调用
# T_base_world = get_body_world_matrix(m, d, "base_link")
#
# print("基座在世界坐标系下的 4x4 位姿矩阵：\n", T_base_world)


# 基座在世界坐标系下的 4x4 位姿矩阵：
#  [[ 7.96326711e-04  0.00000000e+00  9.99999683e-01  0.00000000e+00]
#  [ 0.00000000e+00  1.00000000e+00  0.00000000e+00  0.00000000e+00]
#  [-9.99999683e-01  0.00000000e+00  7.96326711e-04  5.00000000e-01]
#  [ 0.00000000e+00  0.00000000e+00  0.00000000e+00  1.00000000e+00]]


# import numpy as np
# from scipy.spatial.transform import Rotation as R
#
# # 假设这是你通过真实手眼标定得到的 3x3 旋转矩阵
# # （如果是 OpenCV 的 rvec，可以用 cv2.Rodrigues(rvec)[0] 转成矩阵）
# #camera_high
# # R_calib = np.array([
# #     [0.00871473, -0.75380738, -0.65703766],
# #     [0.99979638, -0.00539065, 0.01944557],
# #     [-0.01820007, -0.65707334, 0.75360692]
# # ])
# #camera_low
# R_calib = np.array([
#     [0.04152882, -0.9558492, -0.29090835],
#     [0.91889068, 0.15086509, -0.36452659],
#     [0.39232037, -0.25217461, 0.88458617]
# ])
# R_x_180 = np.array([
#     [1, 0, 0],
#     [0, -1, 0],
#     [0, 0, -1]
# ])
# calibration_rot_matrix=np.dot(R_calib,R_x_180)
# # 1. 将旋转矩阵转换为 scipy 的 Rotation 对象
# rot = R.from_matrix(calibration_rot_matrix)
#
# # 2. 获取四元数
# # ⚠️ 极其重要的细节：scipy 输出的格式是 [x, y, z, w]
# quat_scipy = rot.as_quat()
#
# # 3. 转换为 MuJoCo 格式
# # ⚠️ MuJoCo 要求的格式是 [w, x, y, z]，也就是要把最后一个数挪到最前面！
# quat_mujoco = [quat_scipy[3], quat_scipy[0], quat_scipy[1], quat_scipy[2]]
#
# # 4. 打印出可以直接复制到 XML 里的字符串
# print(f'MuJoCo XML 代码: quat="{quat_mujoco[0]:.6f} {quat_mujoco[1]:.6f} {quat_mujoco[2]:.6f} {quat_mujoco[3]:.6f}"')

import cv2
import numpy as np

# 1. 选择你已知的 Aruco 字典类型
# 常见的类型有: cv2.aruco.DICT_4X4_50, cv2.aruco.DICT_5X5_100, cv2.aruco.DICT_6X6_250 等
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# 2. 设置你要生成的 ID 和图片的像素大小
marker_id = 6        # 替换为你需要的 ID 号
marker_size = 50     # 生成图片的边长（像素）

# 3. 生成 Aruco 码图片
marker_image = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_size)

# 4. 显示并保存图片
cv2.imwrite(f"aruco_marker_dict4x4_id{marker_id}.png", marker_image)
print(f"ID为 {marker_id} 的 Aruco 码已成功生成并保存！")
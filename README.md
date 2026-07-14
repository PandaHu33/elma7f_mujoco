# ELMA-7F 双目视觉伺服仿真工程

## 1. 项目概述

本工作空间用于在 MuJoCo 中验证 ELMA-7F 六关节机械臂的预抓取运动与双目视觉伺服。当前场景包含机械臂、茶具目标、两台固定相机、地面和位置执行器；代码覆盖了模型渲染、手动位姿搜索、关节空间轨迹规划、点击选点式标定视觉伺服，以及基于交互式跟踪器的无标定图像—关节雅可比视觉伺服。

`visual_servo.py` 是可独立运行的双相机视觉伺服演示。在左右画面中点击同一个茶具特征并按空格后，控制器根据 MuJoCo 末端几何雅可比和两台相机的像素投影雅可比，驱动末端投影趋近所选目标。

建议将机械臂初始位姿设定为大臂平行地面，小臂竖直向下开始视觉伺服。

当前最完整的实验入口是 `visual_servo_Jacobian.py`。它依次执行：

```text
加载 scene.xml
    ↓
设置初始关节位姿
    ↓
MuJoCo 位置 IK 求取目标上方 0.10 m 的预抓取位姿
    ↓
五次时间缩放轨迹移动到预抓取位姿，并记录规划结果
    ↓
在两台相机画面中交互选择目标与末端特征(弹出第一个相机画面后先框选后选点，之后第二个相机画面再框选并选点)
    ↓
逐关节小幅探测，初始化 4×6 图像—关节雅可比
    ↓
在线更新雅可比并闭环控制末端特征趋近目标特征
```



> 当前实现名义上称为 ELMA-7F，但模型和控制代码实际使用 `joint1`～`joint6` 共 6 个关节自由度。

## 2. 目录结构

```text
.
├── scene.xml                    # 主场景：物理参数、地面、执行器、接触排除、home 位姿
├── elma7f_mdh.xml               # 机械臂、茶具、双目相机和末端 site 的主体模型
├── redundancy.xml               # 早期/备用场景定义，当前主流程未使用
├── trajectory_planner.py        # 独立关节空间五次轨迹规划与执行测试
├── find_pregrasp_pose.py        # 手动调整关节并读取末端位姿
├── visual_servo_Jacobian.py     # 预抓取 + 无标定在线雅可比视觉伺服主实验
├── visual_servo.py              # 点击选点式双目 IBVS，可独立运行
├── visual_servo_track.py        # 基于 SAM/特征跟踪/LoFTR 的跟踪式 IBVS
├── main.py                      # MuJoCo 多相机渲染检查工具
├── euler_simulation.py          # 坐标变换实验草稿；当前有效代码生成 ArUco 图像
├── install/requirements.txt     # 跟踪相关的部分 Python 依赖，不是完整运行环境清单
├── meshes_modified/             # 机械臂 STL 网格
├── TEA_SET/                     # 茶具视觉网格、碰撞网格和纹理
├── aruco_images/                # 已生成的 ArUco 标记图像
├── christmas_tree/              # 备用物体素材，当前 XML 未引用
└── results/                     # 历史诊断图和预抓取规划 CSV 日志
```

## 3. 模型与坐标约定

### 3.1 主模型

- `scene.xml` 是所有主要脚本默认或硬编码使用的入口 XML，并通过 `<include>` 引入 `elma7f_mdh.xml`。
- 仿真步长为 `0.002 s`，重力为 `0 0 -9.81`，积分器为 `implicitfast`。
- 六个位置执行器依次对应 `joint1`～`joint6`，控制量 `data.ctrl[:6]` 表示关节目标位置，单位为弧度。
- `elma7f_mdh.xml` 中六个关节的范围均为 `[-3.14, 3.14] rad`。
- 机械臂基座 `base_link` 位于世界坐标 `[0, 0, 0.5]`，并带有额外旋转。
- 末端参考点是 `link6` 下的 site `end`，局部位置为 `[0, 0, 0.05] m`。
- 目标物体 body 名为 `tea_set`，初始位置为 `[0.65, -0.3, 0.002] m`，带自由关节 `tea_set_root`。

### 3.2 相机

主模型定义了两台固定 eye-to-hand 相机：

| 名称 | 用途 | 分辨率（脚本设置） | XML 垂直视场角 |
| --- | --- | ---: | ---: |
| `eye_to_hand_high` | 高视角观测 | 1280×720 | 40° |
| `eye_to_hand_low` | 低视角观测 | 1280×720 | 40° |

`main.py` 还会尝试显示 `eye_in_hand`，但当前 XML 中没有该相机，因此对应画面会回退为黑图并输出警告。

## 4. 主要脚本

### `visual_servo_Jacobian.py`

这是当前功能最完整的主实验：

1. 从 `front`、`side`、`far_random` 三组常量中选取初始关节位姿；当前使用 `front`。
2. 取茶具 body 原点上方 `0.10 m` 作为预抓取目标，仅对末端位置做阻尼最小二乘 IK，不约束末端姿态。
3. 使用五次时间缩放生成 4 秒关节轨迹，沿途检查机器人与非机器人几何体接触，以及目标上方自定义禁入圆柱区域。
4. 将规划时间、目标位姿、关节解、最终误差和无碰撞标志追加到 `results/pregrasp_planning_log.csv`。
5. 用户分别在两台相机中选择目标和工具/末端的包围框及特征点。
6. 对六个关节逐个施加 `0.018 rad` 探测，有限差分初始化双相机特征向量到关节位置的 `4×6` 雅可比矩阵。
7. 使用在线秩一更新修正雅可比，并通过阻尼最小二乘得到关节速度，最大速度为 `0.8 rad/s`。

运行时按 `q` 退出。该脚本依赖工作区之外的 `tracker_packer.py` 和 `tool_packer.py`，详见“已知限制”。

### `trajectory_planner.py`

独立验证关节空间预抓取轨迹。轨迹使用五次平滑函数

```text
alpha(s) = 10s³ - 15s⁴ + 6s⁵,  s ∈ [0, 1]
q(s) = q_init + alpha(s) · (q_goal - q_init)
```

该形式在起点和终点具有零速度、零加速度。脚本执行轨迹后比较最终关节位置，最大绝对误差小于 `0.02 rad` 时输出 `PASS`。

示例：

```powershell
python trajectory_planner.py `
  --q-pregrasp -0.30192 -0.089371 0.88795 -0.37043 -0.54761 0 `
  --duration 4.0 --dt 0.02 --hold 1.0
```

可选参数包括 `--xml`、`--q-init`、`--q-pregrasp`、`--duration`、`--dt` 和 `--hold`；其中 `--q-pregrasp` 必填。

### `find_pregrasp_pose.py`

用于在 MuJoCo 查看器中手动微调关节，并在终端读取关节角和末端位置、四元数、XYZ 欧拉角。

```powershell
python find_pregrasp_pose.py
python find_pregrasp_pose.py --step 0.005 --q 0 0.6283 0.9425 0 -1.0996 0
```

交互按键：

| 按键 | 功能 |
| --- | --- |
| `1`～`6` | 选择关节 |
| `←` / `[` | 减小所选关节角 |
| `→` / `]` | 增大所选关节角 |
| `-` / `=` | 缩小/增大调整步长 |
| `P` / 空格 | 打印当前位姿 |
| `R` | 恢复默认初始位姿 |
| `H` | 打印帮助 |
| `Q` / `Esc` | 退出 |

### 其他实验脚本

| 文件 | 作用与当前状态 |
| --- | --- |
| `main.py` | 同步显示 MuJoCo 查看器和多相机离屏图像；适合检查渲染，但 `eye_in_hand` 当前未定义。 |
| `visual_servo.py` | 在左右画面中点击同一个目标特征，按空格启动控制；利用相机投影雅可比和 MuJoCo 末端几何雅可比融合两台相机的像素误差。 |
| `visual_servo_track.py` | 用交互式目标跟踪替代 ArUco，并通过 LoFTR 在双目间匹配初始化点；依赖三个外部模块和模型权重。 |
| `euler_simulation.py` | 大部分内容是已注释的相机旋转/坐标变换实验；当前执行会在当前目录生成 ID 6、50×50 像素的 ArUco PNG。 |
| `redundancy.xml` | 早期备用场景，执行器段已注释，不是当前主场景。 |

## 5. 环境与运行

### Windows 双击启动

依赖已安装时，直接双击项目根目录下的 `run_visual_servo.bat` 即可启动基础双目视觉伺服，不需要在 PowerShell 中激活虚拟环境。若 `.venv` 不存在，脚本会自动创建虚拟环境并安装 `install/requirements.txt`。

启动后，在左右相机画面中分别点击同一个茶具特征（例如同一个绿色壶钮），红色十字表示目标像素，蓝色星号表示机械臂末端投影。两侧都选择完成后按空格启动或暂停控制；按 `r` 清除目标并重新选择，按 `q` 退出。窗口底部会显示双相机组合像素误差，正常情况下应随控制逐渐下降。

建议在 Windows PowerShell 中创建独立虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r install\requirements.txt
pip install mujoco glfw scipy matplotlib opencv-contrib-python
```

说明：

- `install/requirements.txt` 是部分依赖清单，当前没有声明 `mujoco`、`glfw`、`scipy` 和外部跟踪模块所需的完整深度学习环境。
- 使用 `cv2.aruco` 时建议安装 `opencv-contrib-python`。同一环境中避免同时保留不同构建版本的 `opencv-python` 与 `opencv-contrib-python`。
- `visual_servo_Jacobian.py` 和 `visual_servo_track.py` 还需要外部工作空间中的跟踪代码、模型权重及其依赖；仅安装本目录的 requirements 不能直接运行这两个脚本。
- 所有仿真/视觉脚本都需要可用的桌面图形环境，因为它们会创建 MuJoCo、GLFW 或 OpenCV 窗口。

基础检查建议按以下顺序进行：

```powershell
# 1. 手动检查模型、关节和末端位姿
python find_pregrasp_pose.py

# 2. 使用已知预抓取关节角验证轨迹执行
python trajectory_planner.py --q-pregrasp -0.30192 -0.089371 0.88795 -0.37043 -0.54761 0

# 3. 检查点击选点式双目视觉伺服
python visual_servo.py

# 4. 外部跟踪环境配置完成后运行无标定主实验
python visual_servo_Jacobian.py
```

## 6. 输出结果

`results/` 当前保存两类输出：

- `pregrasp_planning_log.csv`：预抓取 IK 与轨迹执行记录。字段包括初始位姿名称、规划成功、规划耗时、无碰撞标志、目标位置、关节解、最终末端位置和位置误差。
- 184 张历史 PNG：共 23 组实验，每组通常包含 8 类诊断图：
  - `diagnostics_overview`
  - `ee_trajectory`
  - `image_error_convergence`
  - `image_motion_prediction_error`
  - `joint_angle_changes`
  - `joint_column_relative_error`
  - `matrix_relative_error`
  - `tracker_site_error`

PNG 使用 `YYYYMMDD_HHMMSS_指标名.png` 命名。需要注意，当前版本代码中没有这些 PNG 的 `savefig` 生成逻辑，因此它们应视为历史实验产物；若要完全复现实验诊断图，需要补回数据记录与绘图导出代码。

## 7. 已知限制与维护建议

1. **外部跟踪路径仍需配置。** 仿真 XML 和预抓取日志已改为项目相对路径；`visual_servo_Jacobian.py` 与 `visual_servo_track.py` 仍通过 `sys.path` 引用工作区外的跟踪代码和权重，运行前需要按本机位置配置。
2. **外部模块不在仓库内。** `tracker_packer.py`、`tool_packer.py`、`loftr_matcher.py` 及 LoFTR 权重不属于当前工作空间，跟踪式脚本不能独立复现。
3. **跟踪依赖未完全锁定。** `install/requirements.txt` 已包含基础 MuJoCo、科学计算和 ArUco 依赖，但外部跟踪模块及其深度学习权重仍需单独配置。
4. **模型命名与自由度不一致。** 工程名是 ELMA-7F，但 XML 和代码只定义/控制六个关节，后续应确认是模型简化还是遗漏第七轴。
5. **预抓取规划是占位方案。** 日志中的 planner 名明确为 `mujoco_ik_quintic_placeholder_for_moveit`；当前只做位置 IK、关节插值和执行期碰撞检查，不是搜索式无碰撞规划，也没有 MoveIt 集成。
6. **禁入区检查是末端点规则。** 自定义圆柱规则只检查 `site=end`，不代表整条机械臂与圆柱体的几何碰撞检测。
7. **历史脚本存在重复实现。** 离屏渲染、关节索引、轨迹规划和路径配置在多个文件中重复，适合后续抽成公共模块。
8. **主循环没有自动收敛停止条件。** 视觉伺服通常持续运行到用户按 `q` 或关闭查看器；建议增加像素误差阈值、连续稳定帧数和最大运行时间。

## 8. 当前工作区核查状态

本文档基于 2026-07-14 的工作区代码整理。已完成 Python 语法编译检查，七个 `.py` 文件均可编译；`visual_servo_track.py` 的一个非 raw Windows 路径会触发 `invalid escape sequence` 警告。当前检查环境未安装 `mujoco`、`cv2` 和 `glfw`，因此没有执行图形仿真或端到端视觉伺服验证。

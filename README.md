# ELMA-7F MuJoCo 双目点击式视觉伺服

这是一个可以独立运行的 MuJoCo 双目视觉伺服最小示例。用户在两台固定相机中分别点击同一个茶具特征点，控制器根据双相机像素误差驱动机械臂末端靠近该目标，并在误差小于阈值后自动停止。

当前公开版本不依赖 SAM、LoFTR、YOLO、外部跟踪器或额外模型权重。项目名称沿用 ELMA-7F，但当前 XML 和控制器实际定义、控制的是 `joint1`～`joint6` 六个关节。

## 1. 当前版本包含什么

- 六关节机械臂和茶具 MuJoCo 模型。
- `eye_to_hand_high`、`eye_to_hand_low` 两台固定相机。
- 左右画面点击选点交互。
- 红色目标十字、蓝色末端星号和组合像素误差显示。
- 基于相机投影雅可比与 MuJoCo 末端几何雅可比的双目控制。
- 阻尼最小二乘关节速度求解、速度限幅和自动收敛判定。
- Windows 双击启动脚本。
- 退出后的末端三维运动轨迹图。

需要外部跟踪模块和权重的旧实验代码已移入本机 `ignore/`，该目录被 Git 忽略，不属于公开最小版本。

## 2. 目录结构

```text
.
├── run_visual_servo.bat         # Windows 推荐入口，双击运行
├── visual_servo.py              # 点击式双目视觉伺服主程序
├── scene.xml                    # 场景、地面、执行器和仿真参数
├── elma7f_mdh.xml               # 机械臂、茶具、相机和末端 site
├── install/
│   └── requirements.txt         # 最小 Python 依赖
├── meshes_modified/             # 机械臂 STL 网格
└── TEA_SET/                     # 茶具网格、碰撞网格和纹理
```

主场景入口是 `scene.xml`。机械臂末端参考点是 `link6` 下的 site `end`。两台相机的原始渲染分辨率均为 1280×720，交互窗口中各缩放为 640×360。

## 3. 系统要求

- Windows 10 或 Windows 11。
- 64 位 Python 3.10～3.12；当前实测环境为 Python 3.12。
- 可用的桌面图形环境和 OpenGL 驱动。
- 第一次安装依赖时需要访问 Python 包源。

目标电脑只需要预先安装 Python，不需要单独下载或安装 MuJoCo。启动脚本会通过 `pip` 把 MuJoCo Python 包及其运行依赖安装到项目自己的 `.venv`。

## 4. 推荐：双击启动

在资源管理器中双击：

```text
run_visual_servo.bat
```

启动脚本会直接调用 `.venv\Scripts\python.exe`，不需要执行 `Activate.ps1`，因此不受 PowerShell 脚本执行策略限制。

启动脚本每次都会实际检查 `mujoco`、`cv2`、`glfw`、`numpy` 和 `matplotlib` 是否能够导入，而不是只判断 `.venv` 文件夹是否存在。如果缺少任何依赖，脚本会自动安装。

如果项目中还没有 `.venv`，脚本会自动：

1. 创建项目虚拟环境；
2. 安装 `install\requirements.txt`；
3. 启动 `visual_servo.py`。

如果 `.venv` 是从另一台电脑复制来的且已经失效，启动脚本会将其重命名为 `.venv_invalid_随机编号`，再在当前电脑重建环境。虚拟环境包含本机 Python 的绝对路径，因此不应该在电脑之间复制。

启动失败时，批处理窗口会保留错误信息并等待按键，不会立即消失。

### 在一台全新的 Windows 电脑上部署

1. 从 [Python Windows 下载页](https://www.python.org/downloads/windows/) 安装 64 位 Python 3.12；安装时建议启用 `Add python.exe to PATH`。
2. 从 GitHub 克隆或下载项目源码。不要从其他电脑复制 `.venv`。
3. 双击 `run_visual_servo.bat`。
4. 第一次启动会下载约一百多 MB 的 Python 依赖，需要等待数分钟；终端出现 `[Ready] Python ... MuJoCo ...` 后会自动打开仿真。

只检查环境而不打开图形窗口，可以在 CMD 或 PowerShell 中运行：

```powershell
.\run_visual_servo.bat --check
```

## 5. 终端启动

不激活虚拟环境也可以完整运行：

```powershell
cd E:\elma7f_mujoco-main
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r install\requirements.txt
.\.venv\Scripts\python.exe visual_servo.py
```

如果 `.venv` 和依赖已经准备好，只需最后一条命令。

若确实需要在当前 PowerShell 中激活环境，可临时放宽当前进程的执行策略：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

关闭终端后，该临时策略自动失效。

## 6. 视觉伺服操作方法

启动后会出现两个窗口：

- `MuJoCo: ELMA7F_Scene`：观察机械臂的三维运动；
- `High & Low Camera Servo`：完成选点、启动控制并观察像素误差。

请在相机窗口中按以下顺序操作：

1. 在左侧 `HIGH CAMERA` 画面中选择一个清晰的茶具特征，例如高茶壶顶部的绿色壶钮。
2. 在右侧 `LOW CAMERA` 画面中点击同一个真实特征。
3. 每次点击后会出现红色 `TARGET` 十字；两侧都完成后，顶部状态变为 `READY`。
4. 保持相机窗口获得键盘焦点，按空格启动控制。
5. 顶部状态变为 `RUNNING`，蓝色 `EE` 星号开始向两侧的红色目标十字靠近。
6. 窗口底部的 `combined pixel error` 应总体下降。
7. 当组合误差小于 5 px 时，控制器自动停止并显示 `CONVERGED`。

必须在左右画面点击同一个物理特征，不能只选择两个画面中位置相近或外观相似的点。两次点击不一致时，双目约束相互矛盾，误差可能无法收敛。

### 快捷键

| 按键 | 功能 |
| --- | --- |
| `Space` | 启动或暂停视觉伺服 |
| `R` | 清除左右目标并重新选点 |
| `Q` | 退出仿真 |

按 `Q` 退出后，如果已经运行过控制，会弹出末端三维运动轨迹图。关闭轨迹图后程序完全结束。

## 7. 画面标记和预期效果

| 显示 | 含义 |
| --- | --- |
| 红色十字 `TARGET` | 用户在该相机中选择的目标像素 |
| 蓝色星号 `EE` | MuJoCo 末端 site `end` 在该相机中的投影 |
| `READY` | 两台相机均已完成目标选择，等待按空格 |
| `RUNNING` | 控制器正在更新六个关节的位置目标 |
| `CONVERGED` | 双相机组合像素误差已经小于 5 px |

正常运行时可以预期：

- 机械臂从弯曲的 `front` 初始位姿开始，避免零位姿奇异性；
- 两个相机画面中的蓝色星号同时向红色十字移动；
- 组合像素误差整体持续减小；
- MuJoCo 主窗口中的末端逐渐接近所选茶具特征对应的三维位置；
- 收敛后机械臂保持当前位置，不再继续积分关节命令。

当前自动闭环验证以茶具上方一点为目标，组合像素误差从 364.82 px 降至 4.79 px，下降约 98.7%，并触发 `CONVERGED`。

## 8. 控制原理

控制器首先把末端 site `end` 投影到两台相机，得到当前像素位置。对每台相机计算：

```text
像素误差 = 用户选择的目标像素 - 当前末端投影像素
```

MuJoCo 提供末端位置相对于六个机械臂关节的几何雅可比。控制器再通过相机外参与透视投影求得图像—关节雅可比，将两台相机的约束堆叠后使用阻尼最小二乘求解关节速度：

```text
dq = gain · (JᵀJ + damping·I)⁻¹ Jᵀe
```

关节速度被限制在 ±0.6 rad/s，并积分到 `scene.xml` 中六个位置执行器的控制目标。模型中茶具自由关节位于机械臂关节之前，因此程序按 `joint1`～`joint6` 的实际 DOF 地址提取雅可比列，而不是错误地直接取前六列。

## 9. 常见问题

### 机械臂完全不动

确认以下四点：

1. 左右画面都已经出现红色目标十字；
2. 顶部状态已经显示 `READY`；
3. 点击相机窗口使其获得键盘焦点；
4. 按空格后状态变为 `RUNNING`。

### 误差不下降或机械臂方向异常

按 `R` 重新选点，并确保两侧选择同一个真实特征。优先选择颜色和轮廓明显的特征，例如同一个绿色壶钮；不要分别选择两个不同杯子的边缘。

### 按键没有反应

快捷键由 `High & Low Camera Servo` 窗口接收。先点击该窗口，再按空格、`R` 或 `Q`。

### PowerShell 禁止运行 Activate.ps1

不需要激活环境，直接运行：

```powershell
.\.venv\Scripts\python.exe visual_servo.py
```

### 出现 GLFW 或 OpenGL 错误

确认程序运行在本地图形桌面中，并更新显卡驱动。部分无图形加速的远程桌面或虚拟机会无法创建 MuJoCo/OpenGL 窗口。

### 第一次双击启动时依赖安装失败

检查网络、代理和 Python 是否可用，然后在终端中手动执行安装命令，以保留完整错误信息：

```powershell
.\.venv\Scripts\python.exe -m pip install -r install\requirements.txt
```

### ModuleNotFoundError: No module named 'mujoco'

这通常表示 `.venv` 文件夹已经存在，但里面没有完成依赖安装，或者该虚拟环境来自另一台电脑。最新版 `run_visual_servo.bat` 会自动检测并安装缺少的包。

先更新到最新代码，然后运行环境检查：

```powershell
.\run_visual_servo.bat --check
```

正常结果应包含：

```text
[Ready] Python 3.12.x, MuJoCo 3.x.x, OpenCV 4.x.x
[Check] The Windows runtime environment is ready.
```

## 10. 当前限制

- 用户点击后保存的是固定目标像素；茶具在选点后如果明显移动，需要按 `R` 重新选择。
- 当前任务控制末端位置，不约束末端姿态或夹爪朝向。
- 当前控制器不是碰撞规避或搜索式运动规划器。
- 目标超出机械臂工作空间时无法保证收敛。
- 两台相机选点不对应同一物理特征时，最终误差可能保持较大。
- 项目名称包含 7F，但当前模型实际只有六个受控关节。

## 11. 本地归档目录

本机 `ignore/` 保存旧实验脚本、ArUco 素材、备用模型和历史结果，包括原先依赖 `tracker_packer.py`、`tool_packer.py`、`loftr_matcher.py` 与 LoFTR 权重的版本。该目录已加入 `.gitignore`，不会被提交或推送到公开仓库。需要恢复这些实验时，应先补齐外部源码和权重，再有选择地迁回正式目录。

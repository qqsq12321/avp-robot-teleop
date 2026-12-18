# AVP Robot Teleop

Vision Pro 实时输入或回放，遥操单臂或双臂 Piper＋夹爪 / Inspire。默认使用 Diff IK，可切换 sdbrain 完整位姿 IK。配置包含工具坐标、启动姿态及相应 IK 参数。

## 在工控机上安装

以下以工控机的 `~/zy/avp-robot-teleop` 和 `~/zy/sdbrain` 为例，路径按实际部署位置调整。

### 已有 AVP 环境，更新项目后重新安装

工控机使用 `anydex-piper` 运行 AVP 遥操。sdbrain 的 Quest 后端使用 `vt`（Python 3.9），桌面 GUI 默认使用 `aloha`（Python 3.8）。

```bash
cd ~/zy/avp-robot-teleop
conda activate anydex-piper
python -m pip install 'casadi>=3.6,<4'
python -m pip install -e . --no-deps
```

如果缺少其他依赖，可在 AVP 项目根目录执行 `conda env update -n anydex-piper -f environment.yml`。该命令可能调整 AVP 环境中的 Python 和依赖版本。

如果还没有 AVP 专用环境，可以新建。

```bash
conda env create -n anydex-piper -f environment.yml
conda activate anydex-piper
python -m pip install -e . --no-deps
```

验证命令入口和实机依赖，以下命令无需连接设备。

```bash
avp-robot-teleop --help
python -c 'import piper_sdk, avp_stream, pinocchio, serial, casadi'
```

### 从 sdbrain 启动 AVP 遥操

先在 `anydex-piper` 环境中导出 AVP 可执行文件的绝对路径。sdbrain 的启动脚本会自动激活 `aloha`，GUI 会通过该路径启动独立的 AVP 进程，因此只需要一个终端。

```bash
conda activate anydex-piper
export SDBRAIN_AVP_EXECUTABLE="$CONDA_PREFIX/bin/avp-robot-teleop"

cd ~/zy/sdbrain
COBOT_GUI_ENV=aloha \
COBOT_CAMERA_WS=/home/agilex/sdbrain/camera_ws \
bash data_collection_gui/start.sh
```

原版 sdbrain 的启动脚本也会自动激活 `aloha`。即使终端此前显示 `(vt)`，桌面 GUI 实际仍在 `aloha` 中运行。`vt` 继续供 Quest 后端使用。当前工控机的 `vt` 是 Python 3.9，而桌面 GUI 要求 Python 3.8，因此应使用上述 `COBOT_GUI_ENV=aloha`。如使用其他已配置好 ROS、OpenCV、PyQt5 依赖的 Python 3.8 GUI 环境，则填写相应环境名。

如果提示 `Camera workspace missing`，使用以下命令查找已编译工作区，并将 `COBOT_CAMERA_WS` 设置为去掉末尾 `/devel/setup.bash` 的路径。

```bash
find "$HOME" -path '*/camera_ws/devel/setup.bash' -type f 2>/dev/null
```

每次打开新终端启动 sdbrain 时，重新导出 `SDBRAIN_AVP_EXECUTABLE`。环境名、项目目录和相机工作区按工控机实际情况替换。

### GUI 遥操操作流程

1. 实机首次部署时，核对组合配置中的 CAN、TCP、坐标轴和标定确认；双臂参见[双臂实物遥操](#双臂实物遥操)。停止其他占用机械臂的控制会话。
2. 在遥操作页选择 Apple Vision Pro，选择单臂（左或右）或双臂，以及对应夹爪 / Inspire 组合。使用内置组合时，可将配置 YAML 留空。
3. 选择实机和实时 AVP，填写当前 Vision Pro IP；仿真可选择实时输入或回放。默认求解器为 `diffik`。
4. 如需数采，启动前填写记录目录。
5. 点击「启动会话」，等待机械臂和手部设备初始化完成，并收到有效的 AVP 跟踪。单臂实机可能按配置执行启动 MoveJ，双臂实机从实测姿态等待对齐。
6. 点击「对齐并跟随」开始遥操；需要暂时保持时点击「暂停」，结束时点击「停止会话」。

## 运行遥操

`piper_gripper` 使用二指开合优化器，`piper_inspire` 使用层级开合恢复优化器。两种组合默认都使用 Diff IK；可通过 `--ik sdbrain` 切换。

```bash
# 实时 AVP 是默认输入
avp-robot-teleop --profile piper_gripper --mujoco

# AVP 回放。--replay 可以传录制目录或单个 tracking.jsonl
avp-robot-teleop --profile piper_inspire --mujoco --input replay \
  --replay ~/code/AnyDexRetarget/example/data/arm_hand --auto-start
```

SSH 环境可加 `--headless`，并在命令前设置 `MUJOCO_GL=egl`。

`--input live` 选择实时输入，`--input demo` 选择合成输入。`--replay PATH` 和 `--demo` 也可以直接选择输入。命令行选择优先于 YAML 中的输入类型。

实机使用 `--real` 和实时 AVP，并在标定通过后设置 `runtime.calibration_verified: true`。启动 MoveJ 由组合引用的臂配置控制。终端输入 `s` 对齐、`p` 暂停、`q` 退出。回放可用 MuJoCo 或 dry-run。

实机 `--record-hardware PATH` 记录带单调时钟的反馈与成功下发的目标，供 sdbrain 与实物相机配对。Piper 关节用弧度、原生夹爪开口用米、RH56DFX 使用六路 `0–1000` 原始读数和下发值。

### sdbrain 完整位姿 IK

通过 `--ik sdbrain` 或组合配置的 `arm.ik: sdbrain` 选择完整位姿求解器，使用从 sdbrain 的 Piper URDF 提取的六轴运动学及关节限位，以 CasADi/IPOPT 求解位姿。保留 AVP 相对手腕映射及当前手型 TCP、手部重定向和总线配置。MuJoCo 与此选择使用相同的 URDF 法兰 FK。

在已有 AVP 环境中安装依赖和运行回放：

```bash
python -m pip install 'casadi>=3.6,<4'
avp-robot-teleop --ik sdbrain --profile piper_inspire --mujoco \
  --replay ~/code/AnyDexRetarget/example/data/arm_hand --auto-start
```

双臂可继续加 `--dual`，实机使用已标定的左右组合配置。从 sdbrain GUI 启动时默认使用 Diff IK，也可以通过自定义组合 YAML 选择 sdbrain 求解器。双臂共同使用所选的 IK 类型。

非线性目标为 `20*(||e_pos||² + ||0.1*e_rot||²) + 0.01*||q||²`，使用上次关节指令作为初值，最多 50 次 IPOPT 迭代，容差 1e-4。sdbrain IK 直接使用映射后的手腕目标。Diff IK 和法兰旋转模式使用映射目标的位置与朝向低通平滑。三种模式均取消软件线速度和角速度限制、加速度限制、每帧关节增量限制、TCP 工作空间/高度限制、关节反馈误差阈值以及额外 IK 耗时限制。Diff IK 保留阻尼最小二乘及原有位置/朝向权重，两个求解器均保留其关节边界、输入及硬件反馈有效性检查。驱动默认 `move_speed: 50`，与原版 sdbrain 默认值一致。IK 求解不成功时保留上次命令，下一帧继续尝试。

### 由 GUI 启动

`--control-pipe` 从标准输入读取 `s`（对齐）／`p`（暂停）／`q`（退出），每条命令以换行结束。标准输入关闭时退出。状态通过标准输出的 `AVP_EVENT ` 前缀 JSON 行返回。常规终端输入模式保留。`--describe-config` 可在打开设备前显示解析后的 CAN、手型和启动行为。

`--record-cameras` 的 `frames.jsonl` 同时记录相机快照的 `joint_names`、`state`、`action` 和 `following`。夹爪开口用米，手指和臂关节用弧度。双臂向量按左臂及左手、右臂及右手拼接，每个通道带侧别前缀。

## 双臂 MuJoCo 遥操

```bash
# 两条 Piper，左右各装一只原生夹爪
avp-robot-teleop --dual --profile piper_gripper --mujoco \
  --input replay --replay ~/code/AnyDexRetarget/example/data/arm_hand --auto-start

# 左右两侧 Inspire
avp-robot-teleop --dual --profile piper_inspire --mujoco
```

`--dual` 在同一个 MuJoCo 场景中加载两条 Piper。AVP 左右手分别控制同侧机械臂，两侧 IK 与手部重定向器各自维护对齐和跟随状态。实时输入启动后按 `s` 同时对齐，必须同时收到有效的左右手数据。任一侧跟踪失效或控制暂停时，两臂都保持，重新按 `s` 后继续。

两臂默认基座中心距为 `0.60 m`，可用 `--base-spacing-m` 调整。使用内置组合时，`--profile piper_inspire` 为两臂分别安装对应的左、右 Inspire，默认 `piper_gripper` 为双夹爪。仿真可用 `--left-profile` 选择不同的左手，也可以用 `--left-config PATH` 单独设置左臂的手型、平移比例和 TCP。右臂使用自定义 `--config` 时，左臂默认用夹爪配置。这段配置用于 MuJoCo 仿真。

使用 `--record-motion dual.jsonl` 时，每条记录带 `arm_side`。例如 `python tests/plot_wrist_motion.py dual.jsonl --arm-side left` 绘制左臂曲线。使用 `--record-cameras recordings/dual01` 时，退出后输出 `scene.mp4`、`left_wrist.mp4` 和 `right_wrist.mp4`，同步使用同一个仿真状态。左右腕部相机分别固定在对应 Piper 的第 6 轴末端连杆 `link6` 上，随腕部转动。

## 双臂实物遥操

`profiles/piper_gripper.yaml` 和 `profiles/piper_inspire.yaml` 已内置左右实机配置，分别在 `real_sides.left` 与 `real_sides.right` 下。直接选择双夹爪、双 Inspire 或两种混搭即可，GUI 左右 YAML 留空时自动选用对应侧的内置配置。

| 配置 | 左臂 | 右臂 |
| --- | --- | --- |
| 双夹爪 | `can_left` | `can_right` |
| 双 Inspire | `can_left`，示例串口 `/dev/ttyUSB1` | `can_right`，示例串口 `/dev/ttyUSB0` |

首次部署分别核对两个 CAN 接口实际映射、安装 TCP、坐标轴和保持行为。确认后在各侧独立设置 `real_sides.left.runtime.calibration_verified` 与 `real_sides.right.runtime.calibration_verified` 为 `true`。Inspire 串口示例需按实际 USB/RS485 映射调整，建议使用稳定的 `/dev/serial/by-id/...` 路径；可在对应侧覆盖 `hand.output.device`、`hand_id` 和 `channel_invert`。

```bash
# 双夹爪
avp-robot-teleop --dual --real --profile piper_gripper --avp-ip 192.168.5.26
# 双 Inspire
avp-robot-teleop --dual --real --profile piper_inspire --avp-ip 192.168.5.26
# 左夹爪 + 右 Inspire
avp-robot-teleop --dual --real --left-profile piper_gripper --profile piper_inspire
```

GUI 单臂实机选择左臂或右臂、组合 YAML 留空时，同样自动使用对应侧的内置配置。命令行指定侧别的方法如下（IP 根据现场填写）。

```bash
avp-robot-teleop --real --profile piper_gripper --arm-side left --avp-ip 192.168.5.26
avp-robot-teleop --real --profile piper_inspire --arm-side right --avp-ip 192.168.5.26
```

也可继续使用 `--config PATH` 和 `--left-config PATH` 指定任意侧的自定义配置。显式选择的自定义 YAML 使用顶层 `runtime.calibration_verified`、`transports` 和 `hand.output`；单臂实机未指定 `--arm-side` 时也使用顶层设置。单臂实机的自定义 YAML 中 `input.hand_side` 必须和所选侧别一致，且 CAN 和 Inspire 串口要对应实际侧别。

两条臂从各自的实测姿态等候对齐，收到双方有效跟踪和关节反馈后按 `s` 开始跟随。任一侧丢跟踪、丢反馈或控制报错会暂停两臂，`p` 暂停，`q` 退出。

排查抖动时，可在 sdbrain AVP 面板填写记录目录，或在命令行使用 `--record-motion PATH`。记录中的 `target_joints_rad` 是最近一次跟随目标（刚对齐时为对齐关节角），`last_sent_joints_rad` 是实机驱动最近实际下发的关节角，`actual_joints_rad` 是采样时的反馈，`joint_tracking_error_rad` 是跟随目标减去反馈。四个字段均按 J1–J6 排列，单位为弧度。`ik_target_tcp_pose` 为实际送入 IK 的平滑目标，`target_tcp_pose` 为原始映射目标。结合 `wrist_xyz_m`、`wrist_quat_xyzw` 和 `command_sent` 可检查输入变化、IK 目标变化与实机反馈振荡之间的关系。实机录制的 `hardware.jsonl` 也包含实际下发的动作及实测状态。

实物反馈保留原始实测角度，用于相对位姿对齐及运动日志。URDF/运动学关节边界用于 IK 求解及下发目标；对齐时将求解初值投影到关节边界内，暂停或退出时将保持目标投影到最近的合法关节位置。反馈超出模型边界时，仍可使用实测角度计算 FK 和记录日志。实际下发的目标越界时，故障会标出关节编号、目标角度及允许范围。

## 配置文件

配置位于 [avp_robot_teleop/resources/config](avp_robot_teleop/resources/config) 下。

| 目录 | 修改内容 |
| --- | --- |
| [arms/](avp_robot_teleop/resources/config/arms) | Piper 驱动、CAN 接口、启动姿态和驱动参数 |
| [hands/](avp_robot_teleop/resources/config/hands) | 手部 URDF 映射、重定向器和执行器输出配置 |
| [profiles/](avp_robot_teleop/resources/config/profiles) | 臂和手的组合、AVP IP、TCP 以及跟随参数 |

例如，修改 Inspire 的平移幅度时，打开 [profiles/piper_inspire.yaml](avp_robot_teleop/resources/config/profiles/piper_inspire.yaml)，编辑 `arm.mapping.position_scale`。Diff IK 的位置和朝向平滑时间常数分别为 `arm.smoothing.position_tau_s` 和 `arm.smoothing.rotation_tau_s`（秒），值越小跟随越快，设置为 0 可关闭对应平滑。夹爪默认 0.05 / 0.2，Inspire 默认 0.2 / 0.2。实物驱动速度参数位于 `arms/piper.yaml` 的 `transports.piper_bus.move_speed`。夹爪使用 [profiles/piper_gripper.yaml](avp_robot_teleop/resources/config/profiles/piper_gripper.yaml) 中的对应字段。默认组合之外的配置可通过 `--config PATH` 加载。组合可覆盖臂配置的字典字段，覆盖手部 `retarget_config` 时应提供完整配置。

## 录制与绘制手腕运动

在项目根目录运行。先用 `--record-motion` 生成运动日志，再用绘图脚本读取产生的 JSONL。

```bash
LOG="inspire_wrist_$(date +%Y%m%d_%H%M%S).jsonl"

avp-robot-teleop --profile piper_inspire --mujoco --input replay \
  --replay ~/code/AnyDexRetarget/example/data/arm_hand --auto-start \
  --record-motion "$LOG"

python tests/plot_wrist_motion.py "$LOG"
```

绘图需要 Matplotlib，环境中缺少时运行 `python -m pip install matplotlib`。PNG 默认保存在日志旁，可用 `--output-dir` 指定目录。

| 输出 | 图里画的是什么 |
| --- | --- |
| `*_wrist_absolute.png` | AVP 手腕和实际法兰的绝对 XYZ 坐标及到各自原点的距离，单位为米。 |
| `*_wrist_relative.png` | 以最近一次对齐为零点，叠加机器人基座轴下的 XYZ 位移和总位移，单位为厘米。 |
| `*_wrist_rotation.png` | 以最近一次对齐为零点，叠加机器人基座轴下的旋转向量分量和总转角，单位为度。 |

相对图里的蓝线是映射到基座轴的 AVP 输入，保留原始动作幅度。橙线来自实际关节反馈计算出的法兰。若要量化机械臂跟踪误差，可比较日志里的 `target_tcp_delta_m` 与 `actual_tcp_delta_m`，两者对应同一个 TCP。旋转图使用最短轴角旋转向量，日志同时保存原始手腕和实际法兰的 XYZW 四元数。

旧运动日志可以画平移图，法兰相对位移使用对齐段里第一个配对样本作为参考。旋转图需要用更新后的入口重新录制。

MuJoCo 中可同时加 `--record-cameras recordings/run01`。程序退出后生成场景和手背两路视频，两个视频的同一帧号来自同一仿真状态。

## 代码入口

`teleop/inputs.py` 统一实时和回放数据格式，`teleop/cartesian.py` 负责 TCP 映射，`teleop/controller.py` 管理跟随状态，`teleop/differential_ik.py` 负责求解。更换机械臂时，为驱动实现关节反馈、下发和保持接口，并提供关节范围与 FK 模型。优化器和模型资产来自 AnyDexRetarget，许可文件随源码和资产保留。

## 按 URDF 接入二到五指手

使用层级优化器时，可通过 `robot.fingers` 将 AVP 手指映射到 URDF 中实际存在的 link。每指填写 `mcp` 和 `tip`，可填写 `pip` 和 `dip`。关节限位和 `mimic` 耦合从 URDF 读取，手指长度从中立姿态的 FK 得到。语义名使用 `thumb`、`index`、`middle`、`ring`、`pinky`，其中 `thumb` 指参与捏合的对向手指。

手部重定向 YAML 示例中的 link 名需换成实际模型的名称。URDF 相对路径从此 YAML 所在目录解析。

```yaml
optimizer:
  type: HierarchicalApertureRecoveryOptimizer
robot:
  urdf_path: my_hand.urdf
  origin_link: palm
  fingers:
    thumb: {mcp: thumb_base, dip: thumb_distal, tip: thumb_tip}
    index: {mcp: index_base, dip: index_distal, tip: index_tip}
    ring: {mcp: ring_base, dip: ring_distal, tip: ring_tip}
retarget:
  flat_objective:
    contact_weight: 0
```

在自定义组合 YAML 中将手部配置内联到 `hand.retarget_config`，或让该字段指向独立的手部 YAML，再设置 `hand.output.type: retarget_only`，即可通过 `--config` 在 dry-run 验证。实机仍需对应硬件输出驱动，MuJoCo 仍需对应 MJCF 和执行器。Piper 平行夹爪使用原单执行器开合算法；可独立弯曲的二指手可用上述层级映射。

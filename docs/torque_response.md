# X2：PD 后的力矩 delay 与 lag

策略每 20 ms 更新位置目标，PD 每 1 ms 使用当前关节位置和速度计算力矩。
本实现按用户选定的等效方式，将实测命令到 HAL 力矩反馈的整体响应放在 PD 后。
训练和评估使用同一响应；动力学模型的惯性、摩擦和接触继续由 MuJoCo 计算。

## 方程与放置位置

关节 PD：`tau = kp * (q_target - q) - kd * qdot`。
当前策略的目标速度和前馈力矩均为零，与现有动作接口一致。
每个驱动通道使用本次拟合的完整传递函数：

```
u(t) = tau_motor(t - delay)
T * dz/dt = u - z
y = direct_gain * u + filtered_gain * z
```

纯延时通道的 `filtered_gain=0`；纯一阶通道的 `direct_gain=0`。
两个增益保留拟合值，所以稳态增益为两者之和。
头部沿用即时 PD，两个头部关节的参数为 delay=0、direct_gain=1、filtered_gain=0。

腰部使用安装 HAL 中的曲柄连杆几何。`J(q)` 将 pitch/roll 速度转换为两个电机的速度；
功率相等给出 `tau_joint = J(q).T @ tau_motor`。
PD 输出先通过 `solve(J(q).T, tau_joint)` 进入电机坐标，两个通道分别延时、滤波，
输出再通过当前位置的 `J(q).T` 回到关节坐标。缓冲区存电机力矩，随姿态变化更新映射。
解析 Jacobian 对连杆长度约束求导，与原 HAL 的 1e-5 rad 前向差分对应。

## 离散时间

PD 力矩在两个物理步之间保持常量。令 `delay = (k + f) * dt`，`0 <= f < 1`，
一个物理步内的延迟输入先保持旧样本 `f*dt`，再保持新样本 `(1-f)*dt`。
各区间长度为 h，滤波状态与力矩积分直接使用解析式：

```
z_next = u + (z - u) * exp(-h/T)
integral(z) = u*h + (z-u)*T*(1-exp(-h/T))
```

两个区间的力矩积分之和除以 dt，得到本物理步施加的平均力矩。
这保留小数延时和该步的力矩冲量，也保留直接通道与滤波通道的独立贡献。
MuJoCo 随后推进机械状态，位置误差在下一物理步重新进入 PD。
积分对保持输入精确；机械系统仍采用项目原有的 1 ms 数值积分。

MuJoCo 原生提供 delay/history 和 filterexact。本任务采用一个批量力矩环节，
以便同时处理电机坐标中的腰部耦合、混合响应和步内小数延时积分。
MuJoCo 的执行器采用 motor，负责将输出力矩施加到关节，并维持官方力矩范围。
PD 输出不预先限幅；延迟与两路响应加权相加后，由 MuJoCo motor 按原 XML 的力矩上限限制输出。
响应环节只使用拟合的 delay、filter、direct_gain、filtered_gain，不另加限幅或修改拟合增益。

## 状态与代码归属

- `mjlab_x2_ultra/torque_response.py`：PD、腰部映射、力矩历史、解析滤波和两种复位。
- `mjlab_x2_ultra_constants.py`：创建 motor 执行器，并从同目录的 JSON 配置加载标定参数。
- `env.py`：每个物理步计算力矩；普通复位与 CUDA 图中的掩码复位初始化响应状态。
- `robot.py`：声明力矩响应工厂，并启用 world model 已有的上一动作输入。

新一回合的历史与滤波状态初始化为起始姿态下 PD 力矩的稳态值；
只重置指定环境，其他环境保留全部历史。环形缓冲索引驻留 GPU，支持 CUDA 图重复执行。
物理仿真保存完整历史与滤波状态，world model 沿用上一动作作为历史特征的现有近似。
标定参数以固定值用于训练和评估，观测数据保持原来的读取位置。

## 参数与来源

参数文件：`src/blinkmimic2/mjlab_x2_ultra/torque_response.json`。
`drives` 按名字存储 `delay_ms`、`filter_ms`、`direct_gain`、`filtered_gain`；
腰部使用 `waist_motor_1`、`waist_motor_2`，其余身体通道使用关节名。
`waist` 存储安装 HAL 的七项几何量，单位均为 mm：球铰 x/y/z、电机中心 y/z、曲柄长度、连杆长度。
几何量在长度比中约去，Jacobian 的单位为 rad/rad。

本次 57 段独立实验的原始拟合结果：
`/home/liuminghao/artifacts/agibot-x2/sysid/delay-main-20261203/results.json`
SHA256：afdbad5ec298ae31fddad8d2ca3ba3a8617b2c0eda83a8715f425a7a2ebbffc7

几何来源：
`/home/liuminghao/assets/agibot-x2/hal_reverse/param/waist_solver.yaml`
对应已有辨识实现：
`/home/liuminghao/humanoid/agibot-x2-real-deployment/sysid/waist_transmission.py`
参数配置随代码版本管理；原始记录和拟合中间产物保存在数据与产物目录。

官方依据：

1. MuJoCo 驱动器状态方程和 force generation：
   https://mujoco.readthedocs.io/en/stable/computation/index.html#actuation-model
2. MuJoCo 3.16.0 的 filterexact、activation 与 force 计算：
   https://github.com/google-deepmind/mujoco/blob/a892750516336d8358949f4518fcc4fbbd85beae/src/engine/engine_forward.c#L430
3. MuJoCo history 的采样时间和缓冲区容量：
   https://mujoco.readthedocs.io/en/3.6.0/modeling.html#delays
4. mjlab 的显式 PD 方程及 motor 执行器路径：
   https://github.com/mujocolab/mjlab/blob/8bb2bc9e187797689ec82c78c35019afd2fd0376/src/mjlab/actuator/pd_actuator.py#L27
5. MuJoCo 社区关于多输入延时索引的已关闭问题；本实现的历史索引按通道显式定义：
   https://github.com/google-deepmind/mujoco/issues/3597

## 验证

验证环境：P/T A800，MuJoCo / MuJoCo-Warp 3.16.0，mjlab 1.6.0
（8bb2bc9e187797689ec82c78c35019afd2fd0376），PyTorch 2.14.1+cu130。

- 全通道延迟混合阶跃：150 个 1 ms 步，与解析积分对照，最大绝对力矩误差 2.96e-6 N·m。
- 腰部 500 个姿态：解析 Jacobian 与 HAL 前向差分的最大绝对元素差 1.90e-5；
  pitch 采样范围 [-0.29, 0.29] rad，roll 范围 [-0.5, 0.5] rad。
- 响应环节的 CUDA 图重复执行与掩码复位通过；局部复位保留其他环境历史。
- 完整 X2 MuJoCo-Warp 环境：4 个环境运行 10 个策略步，状态有限；部分环境复位隔离通过。
- 按 train.py 的 Torch/Warp 同流捕获方式执行完整物理步与复位，CUDA 图重放 10 次通过。

## 本次 PD 配置与随机化

实验设置读取 `src/blinkmimic2/mjlab_x2_ultra/pd_config.json`。
`kp_override` 按文件中的顺序匹配完整关节名，后面的规则覆盖前面的规则；Kd 从 `control.json` 读取。
`kp_scale_range` 和 `kd_scale_range` 分别设置每回合的 PD 倍率采样范围。

标称 Kp：四个踝关节 50，头部两个关节 100，其余身体关节 200；Kd 保持原值。
每个环境、每个关节在 episode reset 时独立均匀采样 Kp 倍率 [0.90, 1.10]、
Kd 倍率 [0.85, 1.15]，在 episode 内保持不变。倍率直接作用于上述 PD 方程，
并写入 world model/critic 的 xi；标准无随机化评估使用倍率 1。
普通 reset、掩码 reset 均先更新增益，再初始化延时历史与滤波状态。
头部仿真 Kp 范围为 90–110，没有按真机编码上限 102.4 截断；头部 delay/lag 未标定。

## 2026-12-04 实测频率复核

重新读取本次 delay 主实验的 left_arm_00、right_leg_00、waist_plan_00 三段原始解码记录。
频率按每段各话题的 (消息数-1)/(末消息时间戳-首消息时间戳) 计算，使用 stamp_ns。
来源目录：/home/liuminghao/datasets/agibot-x2/sysid/delay-main-20261203/converted/records/。
详细统计及各文件 SHA256：/home/liuminghao/artifacts/blinkmimic2/timing-20261204/measured_rates.json。

- 身体三组关节反馈：1000.055–1000.058 Hz，名义周期 1 ms。
- 头部关节反馈：333.352–333.353 Hz，名义周期 3 ms。
- 双 IMU 反馈：500.027–500.046 Hz，名义周期 2 ms。
- 标定命令发送目标为 500 Hz；上述记录实际消息频率为 459.345–471.197 Hz，存在调度迟到和跳周期。

保持 PHYSICS_DT=0.001 s，每步重算 PD 与 delay/lag；策略周期 CONTROL_DT=0.02 s，
DECIMATION=20。1 ms 与最快实测身体反馈周期相符，并可细分名义 2 ms 命令周期。
延时采用小数步处理，一阶 lag 采用解析积分，不将 3–10 ms 延时量化为 20 ms 策略步。
这里实测的是 HAL 消息频率，并非电机固件内部 PD/电流环频率；50 Hz 是训练策略频率。
当前模型保留固定拟合 delay/lag，不额外加入消息调度抖动或头部/IMU 的采样保持。

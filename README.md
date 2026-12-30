# 车辆纵横向联合控制 Vehicle Longitudinal and Lateral Control

## 一、项目概述 (Project Overview)
本项目用 Python 仿真车辆纵横向联合控制。默认运行 7 个工况，比较联合 LTV-MPC 与三种独立纵向控制器搭配横向 LQR 的闭环表现。各组使用同一套路径限速规则、执行器和轮胎模型。

[车辆动力学与联合控制数学推导（LaTeX 源码）](docs/joint_control.tex)

## 二、核心功能 (Key Features)
1. **多种控制器**  
   - 联合 LTV-MPC（JointLTVMPCController）
   - 自适应 PID（PIDControllerAdaptive）  
   - LQR（LQRController）  
   - 多目标 MPC（MPCControllerMultiObjective）  
   - ABS 防抱死制动（ABSController）  

2. **精确车辆与执行器模型**  
   - 带准静态纵向载荷转移、轴间力分配、Fiala 型侧向力及逐轴附着圆的动态单轨模型
   - 按轮胎阻尼尺度细分 RK4 积分步长，前轮转角后的车体力分解
   - 空气阻力 + 滚动阻力 + 坡度阻力模型  
   - 二阶执行器动力学模型 + 简化油门/制动模型  

3. **全面性能评估**  
   - 速度跟踪误差 (MSE)  
   - 最大超调量 (Overshoot)  
   - 轮胎纵向正功（J）
   - 纵向舒适性（Jerk RMS）  
   - 横向跟踪误差（RMS）  

4. **可视化支持**  
   - Matplotlib 绘制速度曲线、误差曲线、雷达图、热力图等  

5. **模块化与可扩展**  
   - 清晰的目录与模块划分  
   - 支持参数化配置与批量仿真  

## 三、目录结构 (Directory Structure)
```text
Vehicle-Longitudinal-Control/
├─ configs/                        # 参数与场景配置
│   ├─ vehicle_params.py           # 车辆物理与执行器参数
│   ├─ scenarios.py                # 工况函数与道路路径
│   └─ scenarios.json              # 工况配置（默认）
│
├─ models/                         # 车辆与执行器模型
│   ├─ vehicle.py                  # 纵向阻力模型
│   ├─ vehicle_dynamics.py         # 动态自行车模型
│   └─ actuator.py                 # 二阶执行器模型
│
├─ controllers/                    # 控制器实现
│   ├─ joint/                       # 力与转角联合 MPC
│   ├─ speed_planner.py             # 路径速度规划
│   ├─ longitudinal/               # 纵向控制器
│   │  ├─ pid_controller.py
│   │  ├─ lqr_controller.py
│   │  ├─ mpc_controller.py
│   │  └─ abs_controller.py
│   └─ lateral/                    # 横向控制器
│      ├─ pure_pursuit.py          # 低速纯追踪
│      └─ lqr_controller.py        # LQR 横向控制
│
├─ powertrain/                     # 可插拔动力系统
│   ├─ base.py
│   ├─ force_powertrain.py
│   └─ throttle_brake.py
│
├─ sim/                            # 仿真引擎
│   └─ simulator.py
│
├─ docs/
│   └─ joint_control.tex           # 动力学与控制推导
│
├─ utils/                          # 工具函数
│   ├─ metrics.py                  # MSE、超调、能耗计算
│   └─ plotting.py                 # 结果可视化函数
│
├─ Simulate_CLI.py                 # CLI 仿真入口
├─ requirements.txt                # Python 依赖
├─ LICENSE                         # 开源许可证
└─ README.md                       # 项目说明文档
````

## 四、安装与依赖 (Installation)

1. 克隆仓库：

   ```bash
   git clone https://github.com/Nishikori-Yui/Vehicle-Longitudinal-Control.git
   cd Vehicle-Longitudinal-Control
   ```
2. 创建并激活虚拟环境（以 `venv` 为例）：

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. 安装依赖：

   ```bash
   pip install -r requirements.txt
   ```

## 五、快速开始 (Quick Start)

1. **CLI 命令行仿真**

   ```bash
   python Simulate_CLI.py
   ```

   脚本将依次运行所有控制器，并在终端打印指标表。仿真不会在项目目录写入结果文件。

在项目根目录运行回归测试。编译推导文档需 Tectonic，首次使用时会下载宏包和字体。

```bash
python -m unittest discover -s tests -v
tectonic docs/joint_control.tex
```

## 六、参数配置 (Configuration)

* `configs/vehicle_params.py`：集中管理车辆质量、空气阻力系数、滚动阻力系数、执行器自然频率／阻尼比、最大驱动力／制动力、ABS 参数等参数变量；
* `configs/scenarios.py`：集中管理坡度、附着系数、目标速度等工况函数与道路路径构造。
* `configs/scenarios.json`：默认工况配置，可直接修改实现批量工况测试。
* 可在代码中使用 `VehicleParams(preset="mid_sedan")` 载入中型燃油轿车参数集。
* `Simulate_CLI.py` 中提供 `use_abs` 开关，用于验证 ABS 对制动通道的影响。
* 可通过脚本修改参数实现权重和限幅参数的动态调整。

### 联合控制器

`JointLTVMPCController` 使用 Frenet 状态 `[e_y, e_psi, v, r, u]` 和输入 `[F_c, delta]`。默认预测 12 步，每步 0.1 s。控制器批量计算各步雅可比矩阵，用加权隐式法离散化，递推消去车辆与执行器状态，交给 OSQP 求解含 24 个变量的二次规划。慢变加速度残差用于补偿模型偏差。优化同时处理指令幅值、变化率、轴向附着余量和首步横摆约束。

路径按弧长预先计算曲率限速、制动和加速包络。默认 `curve_grip=0.65`。半径 50 m、附着系数 0.9 的平路弯道，规划限速约为 16.94 m/s。JSON 中各场景可用独立的 `path` 覆盖默认道路，支持 `circle`、`straight`、`s_bend`。仿真接口支持通过 `initial_state` 设置初始速度和路径偏差。

仿真假设车辆前进、状态可测、路面附着与坡度已知。轮胎使用纵向力优先的附着圆近似，ABS 使用简化轮速模型。模型忽略悬架和左右轮载荷差。模型失配测试与误差定义见推导文档第 5 节。

## 七、指标定义

CLI 直接在终端打印速度跟踪、轮胎纵向正功、纵向 jerk、横向误差、控制耗时和求解回退次数。`RequestedRMSE` 按外部请求速度计算，`PlanRMSE` 按路径限速后的规划速度计算。`Energy` 表示轮胎纵向正功，单位为 J。程序不会保存 PNG、HTML、NPZ 或 CSV 结果文件。`.gitignore` 也会忽略常见仿真输出和 LaTeX 编译产物。

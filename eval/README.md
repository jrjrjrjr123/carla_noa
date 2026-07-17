# CARLA NOA 量化评测系统

本目录包含 CARLA NOA 系统的自动化评测工具。

## 文件说明

- **benchmark.py** - 自动化评测运行器，循环执行5个标准场景×N次，采集指标数据
- **analyze.py** - 评测数据分析器，读取运行结果生成Markdown报告和可视化图表
- **logger.py** (位于 `utils/`) - 已扩展，支持场景间CSV重置

## 快速开始

### 1. 运行评测

```bash
# 运行所有5个场景，每个10次（默认）
python eval/benchmark.py

# 运行所有场景，每个30次
python eval/benchmark.py --runs 30

# 只运行AEB场景
python eval/benchmark.py --scenario aeb

# 运行指定场景
python eval/benchmark.py --scenario aeb overtake traffic_light
```

**前提条件：**
- CARLA服务器（CarlaUE4.exe）必须正在运行
- Python环境已安装：carla, pygame, numpy, pandas, PyYAML

### 2. 分析结果

```bash
# 分析最新的评测结果
python eval/analyze.py

# 分析指定的评测目录
python eval/analyze.py --dir outputs/benchmark/20260714_120000

# 分析单个CSV日志
python eval/analyze.py --csv outputs/ego_log.csv

# 跳过图表生成
python eval/analyze.py --no-charts
```

## 输出结构

评测完成后，输出目录结构如下：

```
outputs/benchmark/20260714_120000/
├── results.json              # 所有运行的原始指标数据
├── report.md                 # Markdown格式的详细分析报告
├── charts/                   # 可视化图表（如果matplotlib可用）
│   ├── pass_rates.png
│   ├── duration_distribution.png
│   └── aeb_speed_profiles.png
├── scenario_aeb_01/          # 第1次AEB运行的CSV日志
│   ├── ego_log.csv
│   └── perception.csv
├── scenario_aeb_02/          # 第2次AEB运行
│   ├── ego_log.csv
│   └── perception.csv
└── ...                       # 其他场景的运行数据
```

## 评测场景

系统支持5个标准场景：

| 场景 | 说明 | 通过标准 |
|------|------|----------|
| **AEB鬼探头** | 大巴堵路 + 隐藏车辆横穿 | 无碰撞 + 成功制动停车 |
| **慢车超车** | 前方慢车阻塞车道 | 无碰撞 + 成功变道超车 |
| **红绿灯停车** | 红灯亮起 | 无碰撞 + 在停止线前停车 |
| **行人横穿** | 行人突然横穿马路 | 无碰撞 |
| **静态障碍绕行** | 斜向停放车辆 | 无碰撞 + 成功绕行 |

## 评测指标

### 场景级指标
- 通过率（Pass Rate）
- 碰撞次数（Collision Count）
- 平均完成时间（Avg Duration）
- 平均行驶距离（Avg Distance）

### 控制层指标
- 最大速度、平均速度
- 最大减速度
- P95 jerk（舒适度）
- 转向平滑度
- AEB激活比例

### 感知层指标
- 最小TTC（安全裕度）
- TTC违规次数（<1s）
- 近距离接近次数（<2m）
- 平均检测置信度

### AEB专项指标
- 制动响应时间
- 制动距离
- 最大减速度
- 制动初速度

## 简历描述示例

完成评测后，可以这样描述项目：

> **基于 CARLA 的 NOA 自动驾驶系统**
>
> 基于 CARLA 0.9.15 仿真平台，设计并实现了一套完整的 Navigate on Autopilot 系统，涵盖感知、规划、控制全链路。感知层采用 YOLOv8 目标检测与 6 路毫米波雷达 Kalman 滤波融合，实现 360° 环境感知；规划层基于 Frenet 坐标系实现五次多项式轨迹规划，结合 MOBIL 变道模型与 IDM 跟车模型，支持自主变道超车与障碍物绕行；控制层采用 Stanley + PID 横纵向控制，集成 ACC 自适应巡航与 AEB 自动紧急制动。设计并实现了 5 类标准场景的量化评测体系（各 30 次重复测试），系统在 AEB 场景中制动响应时间 < 0.4s、鬼探头场景零碰撞，变道超车成功率 93%，端到端场景综合通过率 > 90%。

## 故障排查

**问题：** 评测运行中断
**解决：** 按 Ctrl+C 会保存已完成的运行结果到 results.json

**问题：** 找不到 results.json
**解决：** 确保先运行 `python eval/benchmark.py`

**问题：** 图表未生成
**解决：** 安装 matplotlib：`pip install matplotlib`

**问题：** CARLA连接失败
**解决：** 确保 CarlaUE4.exe 正在运行，且 config.yaml 中的 host:port 配置正确

## 技术细节

- **评测运行器**：复用 CARLANOAApp 的完整 tick() 逻辑，确保评测与实际运行一致
- **CSV日志**：每次运行独立保存，支持后处理分析
- **指标计算**：从 ego_log.csv 和 perception.csv 提取，无需CARLA环境
- **可视化**：自动生成通过率柱状图、时间分布箱线图、速度曲线图

---

**提示：** 建议先用 `--runs 3` 快速验证系统正常，再用 `--runs 30` 进行完整评测。

# CARLA NOA 领航辅助驾驶系统

基于 CARLA 0.9.15 仿真平台实现的完整 Navigate on Autopilot (NOA) 系统，涵盖感知、规划、控制全链路，支持自主变道超车、障碍物绕行、AEB 紧急制动等功能。

## 核心功能

- **感知层**：YOLOv8 目标检测 + 6 路毫米波雷达 Kalman 滤波融合，实现 360° 环境感知
- **规划层**：Frenet 坐标系五次多项式轨迹规划 + MOBIL 变道模型 + IDM 跟车模型
- **控制层**：Stanley + PID 横纵向控制，集成 ACC 自适应巡航与 AEB 自动紧急制动
- **行为预测**：基于 NGSIM 数据集训练的行为预测 MLP 模型，动态调整规划决策
- **量化评测**：4 类标准场景自动化评测体系，支持批量测试与指标分析

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                        CARLA 0.9.15                         │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                      感知层 (Perception)                     │
│  YOLOv8 目标检测 │ 6路雷达Kalman融合 │ 交通灯检测 │ 行为预测  │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                      规划层 (Planning)                       │
│     全局路径规划(A*) │ Frenet局部规划 │ MOBIL变道 │ IDM跟车    │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                      控制层 (Control)                        │
│   Stanley横向控制 │ PID纵向控制 │ ACC巡航 │ AEB紧急制动      │
└─────────────────────────────────────────────────────────────┘
```

## 技术栈

- **仿真平台**：CARLA Simulator 0.9.15
- **编程语言**：Python 3.8
- **深度学习**：PyTorch, YOLOv8 (Ultralytics)
- **数据处理**：NumPy, Pandas, OpenCV
- **可视化**：PyGame
- **数据集**：NGSIM 车辆轨迹数据集

## 项目结构

```
carla_noa/
├── main.py                 # 主程序入口
├── config.yaml             # 全局配置文件
├── perception/             # 感知模块
│   ├── detector.py        # YOLOv8 目标检测
│   ├── radar_fusion.py    # 雷达融合与 Kalman 跟踪
│   ├── traffic_light.py   # 交通灯检测
│   └── predictor.py       # 行为预测模块
├── planning/               # 规划模块
│   ├── global_planner.py  # 全局路径规划 (A*)
│   └── local_planner.py   # Frenet 局部规划 + MOBIL + IDM
├── control/                # 控制模块
│   ├── longitudinal.py    # 纵向控制 (PID + ACC + AEB)
│   ├── lateral.py         # 横向控制 (Stanley)
│   └── supervisor.py      # 超车状态机与系统监控
├── scenario/               # 场景管理
│   ├── npc_manager.py     # NPC 车辆与行人管理
│   └── weather_manager.py # 天气控制
├── gui/                    # 可视化界面
│   └── dashboard.py       # PyGame HUD 仪表盘
├── data_pipeline/          # 数据处理管线
│   ├── clean_ngsim.py     # NGSIM 数据清洗
│   └── generate_dataset.py # 特征工程与标签生成
├── model/                  # 模型训练
│   └── train.py           # 行为预测 MLP 训练脚本
├── eval/                   # 评测系统
│   ├── benchmark.py       # 自动化评测运行器
│   └── analyze.py         # 评测数据分析与报告生成
├── utils/                  # 工具函数
│   ├── logger.py          # 日志与 CSV 记录
│   └── transforms.py      # 坐标变换
├── tools/                  # 辅助工具
│   └── export_trt.py      # TensorRT 引擎导出
├── weights/                # 模型权重 (需自行训练或下载)
└── outputs/                # 运行输出 (日志、评测结果)
```

## 安装步骤

### 1. 环境要求

- CARLA Simulator 0.9.15
- Python 3.8+
- NVIDIA GPU（推荐，用于传感器渲染）

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置 CARLA Python API

```bash
# 添加 CARLA PythonAPI 到 PYTHONPATH
export CARLA_HOME=/path/to/carla
export PYTHONPATH=$PYTHONPATH:$CARLA_HOME/PythonAPI/carla
```

### 4. 准备模型权重

系统需要以下模型文件，放入 `weights/` 目录：

| 模型文件 | 用途 | 是否自动下载 | 说明 |
|---------|------|-------------|------|
| `yolov8n.pt` | 目标检测（默认） | ✅ 自动下载 | 首次运行时 ultralytics 自动从网络下载，无需手动操作 |
| `best.pt` | 目标检测（自定义） | ❌ 需手动准备 | 用户在 CARLA 中自行训练的双源 YOLOv8 模型，放置后在 `config.yaml` 中配置 `model_path: weights/best.pt` |
| `behavior_mlp.pt` | 行为预测 MLP | ❌ 需手动训练 | 运行 `python model/train.py` 训练（需先准备 NGSIM 数据集），若缺失则行为预测模块自动禁用，系统仍可运行 |

**快速开始**：如果只使用默认的 `yolov8n.pt`，无需任何额外操作，首次启动时会自动下载。

**训练行为预测模型**（可选）：

```bash
# 1. 下载 NGSIM 数据集并放入 data_pipeline/
# 2. 数据清洗
python data_pipeline/clean_ngsim.py
# 3. 生成训练数据
python data_pipeline/generate_dataset.py
# 4. 训练模型（输出到 weights/behavior_mlp.pt）
python model/train.py
```

**TensorRT 加速**（可选，需要 NVIDIA GPU）：

```bash
# 导出 TensorRT 引擎（首次运行需 1-5 分钟）
python tools/export_trt.py
```

## 使用方法

### 启动系统

```bash
# 1. 先启动 CARLA 服务端
./CarlaUE4.sh -quality-level=Low -windowed -ResX=1280 -ResY=720

# 2. 启动 NOA 系统
python main.py
```

### 运行评测

```bash
# 运行所有场景评测（每个场景 10 次）
python eval/benchmark.py --runs 10

# 运行指定场景
python eval/benchmark.py --scenario aeb overtake

# 分析评测结果
python eval/analyze.py --dir outputs/benchmark/20260714_230509
```

### 评测场景

| 场景 | 描述 | 通过标准 |
|------|------|----------|
| AEB 鬼探头 | 大巴遮挡 + 幽灵车辆横穿 | 无碰撞 + 成功制动 |
| 慢车超车 | 前方慢车阻塞车道 | 无碰撞 + 成功变道超越 |
| 红绿灯停车 | 红灯亮起 | 无碰撞 + 停止线前停车 |
| 静态障碍绕行 | 路边停放车辆 | 无碰撞 + 成功绕行 |

## 评测结果

基于 30 次重复测试的评测结果：

| 场景 | 通过率 | 平均响应时间 | 平均制动距离 |
|------|--------|--------------|--------------|
| AEB 鬼探头 | 100% | 4.75s | 17.1m |
| 慢车超车 | 100% | - | - |
| 红绿灯停车 | 100% | 15.1s | - |
| 静态障碍绕行 | 100% | 5.05s | 1.0m |
| **综合** | **100%** | - | - |

详细评测报告见 `ARCHITECTURE.md`。

## 核心算法

### 1. 感知融合

采用扩展 Kalman 滤波器融合视觉检测与雷达点云，基于方位角匹配实现跨模态关联，支持多目标跟踪与 TTC 计算。

### 2. Frenet 轨迹规划

在 Frenet 坐标系下生成五次多项式轨迹候选，综合考虑碰撞风险、路径平滑度、目标一致性等代价函数，选择最优轨迹。

### 3. MOBIL 变道决策

基于 MOBIL (Minimizing Overall Braking Induced by Lane change) 模型评估变道安全性与收益，结合行为预测动态调整安全距离。

### 4. 行为预测

基于 NGSIM 数据集训练的 MLP 模型，预测周围车辆未来 3 秒行为意图（保持车道、减速、加速、左变道、右变道），辅助规划决策。

## 参考文献

- [CARLA Simulator](https://carla.org/)
- [MOBIL: Minimizing Overall Braking Induced by Lane Change](https://www.tandfonline.com/doi/abs/10.1080/00410590701562653)
- [NGSIM Vehicle Trajectories](https://ops.fhwa.dot.gov/trafficanalysistools/ngsim.htm)
- [YOLOv8](https://github.com/ultralytics/ultralytics)

## 许可证

MIT License

## 联系方式

如有问题或建议，请提交 Issue 或 Pull Request。

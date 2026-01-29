# RoboTwin 自用笔记（环境/流程提示）

> 论文：[RoboTwin 2.0 arXiv](https://arxiv.org/html/2506.18088v2) - A Scalable Data Generator and Benchmark with Strong Domain Randomization

## 核心理念（论文 vs 实践）

**论文定位**：可扩展的仿真双臂操作数据生成框架，带强domain randomization

**三大核心组件**（Sec 2）：
1. **MLLM-based Code Generation**（Sec 2.1）：
   - 自动任务代码合成（code agent + VLM observer）
   - Simulation-in-the-loop feedback（迭代refinement）
   - **实践**：当前用脚本策略采集，未使用MLLM生成
   
2. **Domain Randomization**（Sec 2.2，论文核心）：
   - **5轴随机化**：
     - Scene Clutter：分心物体（731 objects, 147 categories）
     - Background Textures：11,000 textures（Stable Diffusion生成）
     - Lighting Variation：颜色/类型/强度/位置
     - Tabletop Heights：工作台高度（uniform random）
     - Language Instructions：多样化指令模板
   - **实践**：当前未启用（数据收集阶段clean environment）
   
3. **Embodiment-Aware Adaptation**（Sec 2.3）：
   - 支持5种机器人平台（Franka/Piper/UR5/ARX-X5/Aloha）
   - Object affordance annotations（grasp points/axes）
   - Curobo motion planner（GPU-accelerated）
   - **实践**：仅用ARX-X5平台

**实践重点**：
- ✅ **已使用**：仿真环境、数据采集pipeline、loop_counter字段
- ⚠️ **未启用**：Domain randomization（训练时可考虑）
- ⚠️ **集成点**：IK backend for joint_action（DemoGen扩展）

## 运行环境（集群）
- **RoboTwin 代码库**：先 `conda activate RoboTwin`
- **注意**：在集群上跑命令时，尽量拆分步骤；若必须长命令，请在命令中加入中文注释与输出提示，便于沟通与追踪。

## 2026-01-30 快速同步（与 DemoGen 联动）
- DemoGen 已统一使用 `end_pose` 作为唯一轨迹语义；不再使用 state/action
- 右臂切片推断已改为基于 `end_pose`，避免切到左臂
- endpose 可视化已升级（重合点紫色、时间分层、旧点渐隐）


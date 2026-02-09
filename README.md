# <a href="https://demo-generation.github.io/">𝑫𝒆𝒎𝒐𝑮𝒆𝒏: Synthetic Demonstration Generation for Data-Efficient Visuomotor Policy Learning</a>

# <a href="https://demo-generation.github.io/"><strong>Project Page</strong></a> | <a href="https://arxiv.org/abs/2502.16932"><strong>arXiv</strong></a> | <a href="https://x.com/ZhengrongX/status/1899134914416800123"><strong>Twitter</strong></a> 


# <a href="https://demo-generation.github.io/">𝑫𝒆𝒎𝒐𝑮𝒆𝒏: Synthetic Demonstration Generation for Data-Efficient Visuomotor Policy Learning</a>

<a href="https://demo-generation.github.io/"><strong>Project Page</strong></a> | <a href="https://arxiv.org/abs/2502.16932"><strong>arXiv</strong></a> | <a href="https://x.com/ZhengrongX/status/1899134914416800123"><strong>Twitter</strong></a> 

**Robotics: Science and Systems (RSS) 2025**


# 🎯 Overview

<div align="center">
  <img src="pics/teaser.png" alt="teaser" width="100%">
</div>

𝑫𝒆𝒎𝒐𝑮𝒆𝒏 is a synthetic data generation approach designed for robotic manipulation. Given only one human demonstration collcted in the real world, 𝑫𝒆𝒎𝒐𝑮𝒆𝒏 could produce hundreds of spatially-augmented synthetic demonstrations in few seconds. These demos are proved to be effective for training visuomotor policies (e.g., [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy)) with strong O.O.D. generalization capabilities.

<br>
<div align="center">
  <img src="pics/method.png" alt="method" width="100%">
</div>
For action generation, 𝑫𝒆𝒎𝒐𝑮𝒆𝒏 adopts the idea of Task and Motion Planning (TAMP) and adapts the source actions according to novel object configurations. For visual observation generation, 𝑫𝒆𝒎𝒐𝑮𝒆𝒏 leverages 3D point clouds as the modality and rearranges the subjects in the scene via 3D editing.

# 🐣 Update
* **2025/04/02**, Officially released 𝑫𝒆𝒎𝒐𝑮𝒆𝒏.


# 🚀 Quick Try in 5 Minutes
## 1. Minimal Installation
#### 1.0. Create conda Env
```bash
conda remove -n demogen --all
conda create -n demogen python=3.8
conda activate demogen
```

#### 1.1. Install pip Packages 
```bash
pip3 install imageio imageio-ffmpeg termcolor hydra-core==1.2.0 matplotlib setuptools==59.5.0 pynput h5py scikit-video tqdm
```

#### 1.2. Install diffusion_policies
We only need the dataset loader in the diffusion_policies package.
```bash
cd diffusion_policies
pip install -e .
cd ..
```

## 1.3. Install 𝑫𝒆𝒎𝒐𝑮𝒆𝒏
```bash
pip install -e .
```

# 🛠️ Development & Troubleshooting
For details on recent bug fixes (e.g., Endpose mutation issues) and debugging tools (like `scripts/visualize/compare_endpose.py`), please refer to the [Development Log](docs/dev_log.md).

## 🔍 L2 验证可视化（逐条直方图）
用于对比合成数据与源数据在关节空间的差异分布（每帧 L2 误差）。

- 脚本：`scripts/visualize/plot_l2_per_episode.py`
- 输出：默认写入 `.../generated/<exp>/l2_plots/`
- 备注：可选 `--arm right|left|full` 控制绘制维度。

# 🏃 generation
Generate data using the provided script:
```bash
# source_name: The name of the source task (config file name)
# source_path: Path to the source .hdf5 file (optional override)
# other args...

## 2. Generate Synthetic Demos Using 𝑫𝒆𝒎𝒐𝑮𝒆𝒏
#### 2.1. The 𝑫𝒆𝒎𝒐𝑮𝒆𝒏 implementation
The 𝑫𝒆𝒎𝒐𝑮𝒆𝒏 procedure is implemented in `demo-generation/demogen.py`. To run the code, you need to specify a `.yaml` config file under the `demo-generation/config` folder, where we provide some examples for your reference. The outer entrance that combines the main code and configs is `scripts/core/gen_demo.py`.

**Note:** joint_action 仅支持 `none` / `ik` 后端，且**不再复用源数据中的 joint_action**。如需 joint-space 监督，请使用 `synth_joint_action_from_endpose: true` 通过 IK 合成。

**Note:** IK 相关参数（`ik_*`）必须在配置中显式给出，缺失会直接报错（不再 fallback）。

**Note:** IK 末端链路需与 endpose 语义一致（默认应为 `link6`）。若链未截断、落到 `camera_joint`，IK 会用错误末端对齐 endpose，导致关节解系统性偏差。当前已加入兜底：强制截断到 `ik_end_link_name`（支持 `link6 -> joint6` 映射）。

**Note:** 已引入共享基础配置 `_base_arx_x5.yaml`，任务配置通过 `defaults` 继承，减少重复参数。

**Note:** `strict_config: true` 会强制关键参数显式声明（如 `source_path` / `mask_camera` / `pcd_sampling` 等），避免隐式 fallback。

**Note:** 单臂可见另一臂点云的切分阈值已调整为 `arm_split_value: -0.2`（x=-0.2 平面），以减少运动段被切开的现象。

**Note:** motion-2 线性插值已改为真正线性平移（与源轨迹解耦），避免 33-35 帧回摆。

**Note:** 方案A（左右臂分配置）：右臂任务使用 `arm_split_value: -0.2`；左臂任务使用 `arm_split_value: 0.2` 且 `arm_split_left_is_less: false`。当前不做自动判断，需在任务配置中显式选择。

## 🧰 BBHL 一键式脚本（吹锤子任务）
脚本位置：`scripts_sh/bbhl_demogen.sh`：

```bash
# 仅指定合成数量（默认不渲染视频）
./scripts_sh/bbhl_demogen.sh 100

# 指定合成数量 + 是否渲染视频（true/false/1/0/yes/no）
./scripts_sh/bbhl_demogen.sh 100 true
```

**Note:** 生成目录（例如 `data/datasets/generated/beat_block_hammer_loop_1_test_100_episodes`）若已存在，会被覆盖清空后重写（`overwrite_episodes: true`）。

## 🧭 自动化管线扩展约定（多任务 / 多机械臂 / 多循环）
以下为**规划约定**（当前不实现，方便后续扩展）。要求“显式映射、不得推断”。

### 1) 任务级脚本入口（每个任务一个脚本）
每个任务提供一个脚本入口（如 `scripts_sh/bbhl_demogen.sh`），脚本内部固定任务名与默认配置，不从命令行传 `source_path`。

### 2) 机械臂型号（脚本第 3 参数）
任务脚本需支持第 3 个参数作为“配置文件名”，**显式**指定机械臂型号与 IK 参数组合：


### 3) 循环次数（脚本第 4 参数）
任务脚本需支持第 4 个参数作为“循环次数”，用于选择对应配置（例如 `loop1 / loop3 / loop5`），
并保持与 RoboTwin 的命名方式一致（**显式映射**，不做自动推断）。

### 4) 映射表（必须显式维护）
新增任务/机械臂/循环次数时，需要手动在**映射表**中补齐：


> 这意味着配置与源数据是一一对应的，不存在“自动猜测/回退”。

### 5) Debug 友好（建议约定）
建议每个任务脚本在运行前打印：


> 这些打印用于排查“脚本参数 vs 配置文件”的一致性问题。

#### 2.2. Inputs & Outputs
We prepare some `.hdf5` datasets consisting of 1~3 source demos under the folder `data/datasets/source`. By running the `scripts/core/gen_demo.py` script with proper config file, you can generate datasets of synthetic demos, which will be placed under the `data/datasets/generated` folder. To get a sense of what has been generated, you can check the rendered videos under the `data/videos` folder, when the `generation:render_video` flag is set to `True` in the config file.

**Note:** While the demo generation process is very fast, it takes ~10s to render the video for a single generated trajectory. So we recommend rendering videos only for debugging purpose.

#### 2.3. Demo Generation!
We provide some example generation commands in the `scripts_sh/run_gen_demo.sh` script, including four tasks: **Flower-Vase**, **Mug-Rack**, **Spatula-Egg**, and **Sauce-Spreading**. You can try running it and compare the results of synthetic and source demos in the `data/datasets/generated` and `data/videos` folders, where the filename of the videos indicate how the objects are transformed.
```bash
cd /path/to/DemoGen
bash scripts_sh/run_gen_demo.sh
```

#### 2.4. Quality Control & Automatic Resampling (NEW)
𝑫𝒆𝒎𝒐𝑮𝒆𝒏 now includes an automatic quality control system inspired by RoboTwin's data collection mechanism. When generating synthetic demos, the system:

1. **Validates** each generated episode immediately after saving
2. **Computes L2 error** between source and synthetic joint actions
3. **Automatically retries** episodes that exceed quality threshold
4. **Guarantees** 100% data quality without manual filtering

**Configuration** (in your task config yaml):
```yaml
ik_l2_threshold: 0.9  # Average L2 threshold for active arm (rad)
```

**How it works:**

**Benefits:**

**Example results** (20 episodes with threshold 0.9):

See `Note/copilot_prompt.md` Section 9-10 for implementation details.


# 🛠️ Run On Your Own Tasks
As long as your task requires to collect a handful of demonstrations to overcome the spatial generalization problem, 𝑫𝒆𝒎𝒐𝑮𝒆𝒏 could be your remedy for saving the repetitive human labor. As is proved by the experiments we have conducted in our paper, 𝑫𝒆𝒎𝒐𝑮𝒆𝒏 is generally effective for various types of tasks, even those involving contact-rich motion skills. To help you apply 𝑫𝒆𝒎𝒐𝑮𝒆𝒏 to your own task, we prepare a detailed guide under the `docs` folder. Check it out if you are interested!


# 🏷️ License
This repository is released under the MIT license. See [LICENSE](LICENSE) for additional details.

# 👍 Acknowledgement
Our code is generally built upon: [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy/tree/master), [Diffusion Policy](https://github.com/real-stanford/diffusion_policy), [UMI](https://github.com/real-stanford/universal_manipulation_interface), [MimicGen](https://github.com/NVlabs/mimicgen). We thank all these authors for their nicely open sourced code and their great contributions to the community.

Contact [Zhengrong Xue](https://steven-xzr.github.io/) if you have any questions or suggestions.

# 📝 Citation

If you find our work useful, please consider citing:
```
@article{xue2025demogen,
  title={DemoGen: Synthetic Demonstration Generation for Data-Efficient Visuomotor Policy Learning},
  author={Xue, Zhengrong and Deng, Shuying and Chen, Zhenyang and Wang, Yixuan and Yuan, Zhecheng and Xu, Huazhe},
  journal={arXiv preprint arXiv:2502.16932},
  year={2025}
}
```

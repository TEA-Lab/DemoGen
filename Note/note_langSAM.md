## Lang-SAM / lang-segment-anything 使用笔记

本文档记录在本工作区中集成并本地运行 `lang-segment-anything`（以下简称 lang-SAM）的步骤、遇到的问题、解决办法和后续建议，方便复现与维护。

目录
- 概要
- 路径与文件
- 已完成的步骤（快速记录）
- 如何用 CPU 运行（已验证的最小流程）
- 如何切回 GPU 的可选方案
- 常见问题与调试要点
- 建议的后续工作

---

概要
-----
我们把 `lang-segment-anything` 项目以 editable 模式安装到了 `demogen` 虚拟环境中，可以在本地（非 Docker）直接运行掩码生成脚本。由于本机系统的 NVIDIA 驱动/ CUDA 版本是 CUDA 13.0，而原来环境中安装的 PyTorch wheel 是 cu124（CUDA 12.4），导入时发生 runtime 链接错误（缺少 libnvJitLink.so.12 的符号）。为快速恢复可用性，临时采取了把 `demogen` 环境里的 PyTorch 替换为 CPU-only 版本的方案，从而在 CPU 上成功运行并生成掩码。

路径与文件（重要路径）
----------------------
- 项目（lang-SAM 源码）:
  - `/home/liaohaoran/code/DemoGen/data/sam_mask/lang-segment-anything`
- 可执行脚本（示例）:
  - `/home/liaohaoran/code/DemoGen/data/sam_mask/get_mask_bk.py`
- 演示用图片和输出：
  - 输入（示例）：`/home/liaohaoran/code/DemoGen/data/sam_mask/assets/source_0.jpg`
  - 输出（掩码）：`/home/liaohaoran/code/DemoGen/data/sam_mask/assets/outputs/basket_0.png`
- 可编辑安装（env）:
  - `demogen` Conda 环境（Python 在 `/home/liaohaoran/anaconda3/envs/demogen/bin/python`）

已完成的步骤（快速记录）
--------------------------
1. 检查并确认 `lang-segment-anything` 源码存在于上述路径。
2. 在 `demogen` 环境中安装非 torch 依赖（根据项目 `requirements.txt` 过滤 torch/torchvision）。
3. 以可编辑模式安装 lang-SAM：

```bash
/home/liaohaoran/anaconda3/envs/demogen/bin/pip install -e /home/liaohaoran/code/DemoGen/data/sam_mask/lang-segment-anything
```

4. 诊断导入错误：原先安装的 PyTorch 为 `2.4.1+cu124`，与系统 CUDA 13.0 不匹配，导入时报错（undefined symbol 来自 libnvJitLink.so.12）。
5. 为快速恢复，将 `demogen` 环境中的 PyTorch 卸载并安装 CPU-only 版本（演示命令）：

```bash
/home/liaohaoran/anaconda3/envs/demogen/bin/pip uninstall -y torch torchvision
/home/liaohaoran/anaconda3/envs/demogen/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
```

6. 在 `demogen` 环境中以 CPU 成功运行 `get_mask_bk.py`，生成掩码文件（见上面的输出路径）。第一次运行会从 HF/FB 等处下载模型权重并缓存，下载较大（数百 MB 至 1GB+）。

如何用 CPU 运行（最小示例）
---------------------------
在 `demogen` 虚拟环境中，从脚本目录运行：

```bash
conda activate demogen
cd /home/liaohaoran/code/DemoGen/data/sam_mask
/home/liaohaoran/anaconda3/envs/demogen/bin/python get_mask_bk.py
```

运行要点：
- 确保 `assets/source_0.jpg`（或你要用的图片）存在于脚本期望的相对路径，或者修改脚本以使用绝对路径。
- 首次运行会下载模型（会把权重缓存到用户缓存目录，例如 `~/.cache/torch/hub/checkpoints` 或项目指定路径），请耐心等待。

如何切回 GPU（可选，说明与建议）
---------------------------------
如果你需要在 GPU（系统为 CUDA 13.0）上运行以获得更高性能，可考虑以下方案：

方案 A（优先，若可用）：使用 conda 安装与 CUDA 13.0 匹配的 PyTorch（pytorch + pytorch-cuda=13.0）。示例命令：

```bash
/home/liaohaoran/anaconda3/bin/conda install -n demogen pytorch torchvision pytorch-cuda=13.0 -c pytorch -c nvidia -y
```

注意：在本次尝试中，conda 源未能找到 `pytorch-cuda=13.0` 包（channels 可能还未提供或需额外调整）。可以尝试添加/调整 channel 或使用 `mamba` 来提高成功率。

方案 B（替代）：使用 PyTorch nightly 或 pip 上的 cu130 预发布包（风险和不稳定性较高）：

```bash
pip install --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu130 torch torchvision --upgrade
```

方案 C（更复杂）：源码编译 PyTorch 或调整系统级 CUDA/驱动（需要管理员权限且耗时），不建议普通开发者优先使用。

常见问题与调试要点
-------------------
- 如果 import torch 时出现类似 “undefined symbol: __nvJitLinkComplete_12_4” 的错误，说明 wheel 所需的本地 NVIDIA 库与系统不匹配（wheel 为 cu124，但系统 CUDA 为 13.0）。解决办法：安装与系统一致的 PyTorch 或改用 CPU-only 版。
- 模型权重下载位置：第一次运行会从 FB 或 HF 下载模型权重，通常缓存到 `~/.cache/torch/hub/checkpoints` 或项目路径下的缓存目录。磁盘空间不足时会失败。
- 若你希望多个脚本共用缓存或自定义缓存位置，可以设置 `TORCH_HOME` 或在代码中指定 cache 路径。

建议的后续工作
-----------------
1. 如果只是调试或小规模运行，继续使用 CPU-only 方案；若需要高性能，按照上文的 GPU 方案 A/B 选择一个并由我来执行安装工作。
2. 改进脚本 `get_mask_bk.py`：
   - 添加 CLI 参数（输入图片路径、输出目录、使用 CPU/GPU 的切换选项）
   - 自动创建输出目录
   - 更友好的异常处理与日志

3. 把常用命令写入 `Note/` 下的脚本或 README（例如 `Note/run_lang_sam.sh`），便于团队成员复用。

与 DemoGen 管线集成（已落地）
-----------------------------
已新增脚本以支持自动化：

- `DemoGen/scripts/tools/langsam_mask.py`
- `DemoGen/scripts_sh/modules/langsam_mask.sh`

用法示例：

- 仅执行 LangSAM：
  - `bash scripts_sh/demogen.sh <demogen_task> <task_name> <task_config> <episode_idx> mask`
- 一键 all + 自动 mask：
  - `DEMOGEN_AUTO_MASK=1 bash scripts_sh/demogen.sh <demogen_task> <task_name> <task_config> <episode_idx> all`

提示：
- 在 `demo-generation/config/<task>.yaml` 中配置 `mask_prompts.object/target`，可直接控制 LangSAM 的文本提示词。

---

记录者: 自动化助手（在 demogen 环境中验证）
日期: 2026-01-31

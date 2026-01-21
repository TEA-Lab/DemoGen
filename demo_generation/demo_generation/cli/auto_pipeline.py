#!/usr/bin/env python3
"""Interactive pipeline helper (package version).

The historical entrypoint `DemoGen/demo_generation/auto_pipeline.py` forwards
to this module.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image


def _ansi(code: str) -> str:
    return f"\033[{code}m"


def _colorize(s: str, code: str) -> str:
    # Respect NO_COLOR and non-tty outputs
    try:
        import sys

        if (not sys.stderr.isatty()) or os.environ.get("NO_COLOR") is not None:
            return s
    except Exception:
        return s
    return f"{_ansi(code)}{s}{_ansi('0')}"


def info(msg: str):
    print(_colorize(f"[INFO] {msg}", "34"))


def warn(msg: str):
    print(_colorize(f"[WARN] {msg}", "33"))


def err(msg: str):
    print(_colorize(f"[ERROR] {msg}", "31"))


def _find_demogen_repo_root() -> Path:
    """Return the DemoGen repo root (folder that contains `data/` and `demo_generation/`)."""

    here = Path(__file__).resolve()
    # Expected layout:
    #   <repo_root>/demo_generation/demo_generation/cli/auto_pipeline.py
    # so repo root is parents[3]. Validate; otherwise, walk upwards.
    cand = here.parents[3]
    if (cand / "demo_generation").is_dir() and (cand / "data").is_dir():
        return cand

    for p in here.parents:
        if (p / "demo_generation").is_dir() and (p / "data").is_dir():
            return p

    return cand


DEMOGEN_REPO_ROOT = _find_demogen_repo_root()
DEMOGEN_PY_ROOT = DEMOGEN_REPO_ROOT / "demo_generation"
DEMOGEN_DATA_ROOT = DEMOGEN_REPO_ROOT / "data"


def save_rgb_frames_from_h5(
    h5_path: str,
    out_dir: str,
    camera_preference=("head_camera", "left_camera", "right_camera"),
):
    """从 HDF5 中寻找 RGB 帧并保存为 6 位零填充的 JPG 文件。"""

    os.makedirs(out_dir, exist_ok=True)
    saved: list[str] = []

    with h5py.File(h5_path, "r") as f:
        rgb_ds = None

        if "observation" in f:
            obs = f["observation"]
            for cam in camera_preference:
                if cam in obs and "rgb" in obs[cam]:
                    rgb_ds = obs[cam]["rgb"]
                    break
            if rgb_ds is None:
                for _name, item in obs.items():
                    if isinstance(item, h5py.Group) and "rgb" in item:
                        rgb_ds = item["rgb"]
                        break

        if rgb_ds is None:
            for candidate in ("rgb", "images", "frames"):
                if candidate in f:
                    rgb_ds = f[candidate]
                    break

        if rgb_ds is None:
            raise RuntimeError(
                "在 HDF5 中未找到 rgb 数据。期望路径示例：observation/<camera>/rgb 或 顶层 rgb。"
            )

        n = rgb_ds.shape[0]
        for i in range(n):
            v = rgb_ds[i]
            out_path = os.path.join(out_dir, f"{i:06d}.jpg")

            if isinstance(v, (bytes, bytearray, np.bytes_)) or (
                hasattr(v, "tobytes")
                and getattr(v, "dtype", None) is not None
                and v.dtype.kind == "S"
            ):
                try:
                    b = bytes(v)
                    arr = np.frombuffer(b, dtype=np.uint8)
                    cv_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if cv_img is None:
                        img = Image.open(io.BytesIO(b)).convert("RGB")
                        img.save(out_path, quality=95)
                    else:
                        Image.fromarray(cv_img).save(out_path, quality=95)
                except Exception:
                    arr = np.asarray(v)
                    Image.fromarray(arr).convert("RGB").save(out_path, quality=95)
            else:
                arr = np.asarray(v)
                if arr.dtype.kind == "S":
                    try:
                        b = arr.tobytes()
                        arr2 = np.frombuffer(b, dtype=np.uint8)
                        cv_img = cv2.imdecode(arr2, cv2.IMREAD_COLOR)
                        if cv_img is None:
                            Image.open(io.BytesIO(b)).convert("RGB").save(out_path, quality=95)
                        else:
                            Image.fromarray(cv_img).save(out_path, quality=95)
                    except Exception:
                        Image.fromarray(np.frombuffer(arr, dtype=np.uint8)).convert("RGB").save(
                            out_path, quality=95
                        )
                else:
                    if arr.ndim == 3:
                        Image.fromarray(arr.astype("uint8")).convert("RGB").save(out_path, quality=95)
                    else:
                        raise RuntimeError(
                            "无法识别的 rgb 帧格式（既不是编码 bytes 也不是 HxWxC 数组）"
                        )

            saved.append(out_path)

    return saved


def copy_first_frame_to_sam(saved_frames: list[str], h5_path: str) -> str:
    base = os.path.splitext(os.path.basename(h5_path))[0]
    dest_dir = str(DEMOGEN_DATA_ROOT / "sam_mask" / base / "0")
    os.makedirs(dest_dir, exist_ok=True)
    if not saved_frames:
        raise RuntimeError("没有可复制的帧，saved_frames 为空")
    shutil.copy2(saved_frames[0], os.path.join(dest_dir, os.path.basename(saved_frames[0])))
    return dest_dir


def write_looptimes_for_generated(gen_output_dir: str, out_loop_times_path: str) -> str:
    eps = sorted(
        [p for p in os.listdir(gen_output_dir) if p.startswith("episode") and p.endswith(".hdf5")]
    )
    loop_times: list[int] = []
    for ep in eps:
        p = os.path.join(gen_output_dir, ep)
        try:
            with h5py.File(p, "r") as f:
                if "loop_times" in f:
                    lt = f["loop_times"][:]
                    if np.isscalar(lt) or getattr(lt, "shape", ()) == ():
                        loop_times.append(int(lt))
                    else:
                        loop_times.append(int(lt[0]))
                elif "loop_times" in f.attrs:
                    loop_times.append(int(f.attrs["loop_times"]))
                else:
                    loop_times.append(1)
        except Exception:
            loop_times.append(1)
    with open(out_loop_times_path, "w") as fh:
        for lt in loop_times:
            fh.write(f"{lt} ")
    return out_loop_times_path


def main():
    info("交互式 DemoGen 开始...")

    def safe_input(prompt=""):
        while True:
            try:
                return input(prompt)
            except KeyboardInterrupt:
                print(
                    "\n输入被中断（Ctrl+C）。若在 1 秒内再次按 Ctrl+C，则退出程序；或等待继续并重新输入..."
                )
                try:
                    time.sleep(1)
                except KeyboardInterrupt:
                    print("\n检测到二次 Ctrl+C，退出程序")
                    raise
                continue
            except EOFError:
                print("\n检测到 EOF（Ctrl+D），视为空输入。")
                return ""

    h5_input = safe_input(
        "请复制粘贴一条源 HDF5 文件的绝对路径（输入 skip 表示已完成此步并跳过；留空则退出）："
    ).strip()
    if not h5_input:
        warn("已中止")
        return

    frames: list[str] = []
    frames_dir: str | None = None
    if h5_input.lower() == "skip":
        frames_dir = safe_input(
            "你选择跳过 HDF5 导出。如果你已有导出的帧，请输入帧目录绝对路径（输入 skip 则继续跳过帧相关步骤）："
        ).strip()
        if frames_dir and frames_dir.lower() != "skip":
            if not os.path.exists(frames_dir):
                err(f"指定的帧目录不存在： {frames_dir}")
                return
            frames = sorted(
                [
                    os.path.join(frames_dir, f)
                    for f in os.listdir(frames_dir)
                    if f.lower().endswith((".jpg", ".png", ".jpeg"))
                ]
            )
            if not frames:
                print("在指定目录未找到图片文件，继续但没有可用帧")
        else:
            frames = []

        default_src_dir = os.path.dirname(frames_dir) if frames_dir else os.getcwd()
        src_dir = (
            safe_input(f"请输入源数据根目录（用于写 loop_times，默认: {default_src_dir}）：").strip()
            or default_src_dir
        )
        h5_path = None
    else:
        h5_path = h5_input
        if not os.path.exists(h5_path):
            err(f"未找到文件： {h5_path}")
            return
        src_dir = os.path.dirname(h5_path)

    def _infer_task_and_idx(path: str):
        p0 = os.path.dirname(path)
        p1 = os.path.dirname(p0)
        p2 = os.path.dirname(p1)
        task_name = os.path.basename(p2) or os.path.basename(p1) or "unknown"
        base = os.path.splitext(os.path.basename(path))[0]
        m = re.search(r"episode(\d+)", base)
        if m:
            idx = int(m.group(1))
        else:
            m2 = re.search(r"(\d+)", base)
            idx = int(m2.group(1)) if m2 else 0
        return task_name, idx

    task_name, idx = _infer_task_and_idx(h5_path) if h5_path else ("unknown", 0)
    vis_out_dir = str(DEMOGEN_DATA_ROOT / "sam_mask" / task_name / str(idx) / "vis_all")

    info("正在将帧保存到可视化目录 (vis_all) 或使用已有帧...")
    if h5_path:
        try:
            frames = save_rgb_frames_from_h5(h5_path, vis_out_dir)
            info(f"逐帧rgb可视化已保存到： {vis_out_dir}")
        except Exception as e:
            err(f"提取帧失败： {e}")
            return
    else:
        if not frames:
            print("未使用 HDF5 也未提供帧目录，跳过与帧相关的步骤。")

    if frames:
        info(f"已保存/找到帧数量: {len(frames)}，首帧: {frames[0]}")

    sam_dest = None
    copy_prompt = safe_input(
        "准备复制首帧到 sam_mask 文件夹以便 get_mask.py 使用（按 Enter 执行；输入 skip 表示已完成并跳过此步）："
    ).strip()
    if copy_prompt.lower() == "skip":
        info("已跳过复制首帧步骤。")
    else:
        if frames:
            try:
                sam_dest = copy_first_frame_to_sam(frames, h5_path if h5_path else frames[0])
                info(f"首帧已复制到 {sam_dest}")
            except Exception as e:
                warn(f"复制首帧失败： {e}")
        else:
            provided = safe_input(
                "当前没有可用帧，若你已手动复制首帧请输入该文件所在目录（或输入 skip 继续跳过）："
            ).strip()
            if provided and provided.lower() != "skip":
                if os.path.exists(provided):
                    sam_dest = provided
                else:
                    err(f"指定路径不存在： {provided}")
                    sam_dest = None
            else:
                info("跳过复制首帧。")

    print("\n" + _colorize("下一步：准备 SAM 掩码（mask）", "1;34"))
    info(f"首帧已复制到： {sam_dest}")
    default_mask_dir = sam_dest
    mask_input = safe_input(
        f"请输入准备掩码的目录路径（默认: {default_mask_dir}；或输入 skip 表示掩码已准备好/跳过）："
    ).strip()
    if mask_input.lower() == "skip":
        mask_dir = None
        print("跳过掩码准备步骤。")
    else:
        mask_dir = mask_input or default_mask_dir
        if mask_dir is None:
            print("未指定掩码目录，继续但不会检测掩码文件。")
        else:
            if not os.path.exists(mask_dir):
                warn(f"指定的掩码目录不存在，已创建： {mask_dir}")
                os.makedirs(mask_dir, exist_ok=True)
                info(f"请在该目录放置掩码文件（例如 PNG/JPG），准备好后按回车继续。目录： {mask_dir}")
            safe_input()

    mask_files: list[str] = []
    try:
        if mask_dir:
            for fname in os.listdir(mask_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    mask_files.append(os.path.join(mask_dir, fname))
    except Exception:
        mask_files = []

    if mask_files:
        info(f"检测到 {len(mask_files)} 个掩码文件（示例: {mask_files[0]}）。")
    else:
        warn("未检测到掩码文件。请确认你已将掩码放在目录中。")

    cfg_input = safe_input("现在请为该源创建 demogen 配置并放置好，准备好后按回车继续（或输入 skip 表示已完成）：").strip()
    if cfg_input.lower() == "skip":
        print("跳过 demogen 配置准备步骤。")

    print("\n现在将优先推荐使用 `demo_generation/scripts_sh/demogen.sh` 来运行生成（更自动化/可批处理）。")
    print("提示：mask 步骤仍需你按当前流程手动准备（本脚本不会无脑自动化 LangSAM）。")
    print("如果你更倾向于直接提供完整命令，也可以直接输入（留空则使用交互式参数）。")
    direct_cmd = safe_input("若要直接提供完整命令请粘贴到此（输入 skip 跳过 gen_demo；留空使用交互式参数）：").strip()

    demo_dir = str(DEMOGEN_PY_ROOT)
    if direct_cmd.lower() == "skip":
        print("跳过 gen_demo 执行。")
    elif direct_cmd:
        full = f"bash -lc 'cd {demo_dir} && source ~/.bashrc >/dev/null 2>&1; {direct_cmd}'"
        print("正在运行（直接命令）：", full)
        subprocess.call(full, shell=True)
    else:
        default_task = task_name
        default_range = "test"
        default_mode = "random"
        default_n = "40"
        default_render = "True"

        task = safe_input(f"任务名 `task`（对应仓库中 config 名称，默认: {default_task}）：").strip() or default_task
        gen_range = safe_input(f"生成范围 `gen_range`（例如: test，默认: {default_range}）：").strip() or default_range
        gen_mode = safe_input(f"生成模式 `gen_mode`（例如: random 或 grid，默认: {default_mode}）：").strip() or default_mode
        n_gen_per_source = safe_input(f"每源生成数量 `n_gen_per_source`（整数，默认: {default_n}）：").strip() or default_n
        render_video = safe_input(f"是否渲染视频 `render_video`（True/False，默认: {default_render}）：").strip() or default_render

        pipeline_cmd = (
            f"bash scripts_sh/demogen.sh --demogen_task {task} "
            f"--task_name {task_name} --task_config loop1-8-all --episode_idx {idx} "
            f"--stage gen --range {gen_range} --mode {gen_mode} --n_gen {n_gen_per_source} --render_video {render_video}"
        )
        sh_cmd = f"sh gen_demo.sh {task} {gen_range} {gen_mode} {n_gen_per_source} {render_video}"

        if shutil.which("conda"):
            print("检测到 `conda` 可用，优先用 scripts_sh/demogen.sh 执行（更自动化）。")
            rc = subprocess.call(
                [
                    "conda",
                    "run",
                    "-n",
                    "demogen",
                    "--no-capture-output",
                    "bash",
                    "-lc",
                    pipeline_cmd,
                ]
            )
            if rc != 0:
                print(f"demogen.sh 返回非零退出码：{rc}，将回退到旧的 gen_demo.sh 方式。")
                rc = subprocess.call(
                    [
                        "conda",
                        "run",
                        "-n",
                        "demogen",
                        "--no-capture-output",
                        "bash",
                        "-lc",
                        sh_cmd,
                    ]
                )
        else:
            full = f"bash -lc 'cd {demo_dir} && source ~/.bashrc >/dev/null 2>&1; {pipeline_cmd}'"
            print("未在 PATH 中找到 `conda`，尝试直接运行 demogen.sh。将要执行：", full)
            rc = subprocess.call(full, shell=True)
            if rc != 0:
                full2 = (
                    f"bash -lc 'cd {demo_dir} && eval \"$(conda shell.bash hook)\" >/dev/null 2>&1 || true; "
                    f"source ~/.bashrc >/dev/null 2>&1; conda activate demogen >/dev/null 2>&1 && {sh_cmd}'"
                )
                print("demogen.sh 失败，回退尝试旧的 gen_demo.sh（需要 conda activate）。将要执行：", full2)
                rc = subprocess.call(full2, shell=True)

        if rc != 0:
            print(f"警告：gen_demo 执行返回非零退出码：{rc}。请在终端手动运行下面的命令以调试：")
            if shutil.which("conda"):
                print(f"conda run -n demogen bash -lc '{sh_cmd}'")
            else:
                print(f"cd {demo_dir} && eval \"$(conda shell.bash hook)\"; conda activate demogen; {sh_cmd}")

    gen_root = os.path.join(src_dir, "datasets", "generated")
    gen_dirs = []
    if os.path.exists(gen_root):
        gen_dirs = sorted([os.path.join(gen_root, d) for d in os.listdir(gen_root)], key=os.path.getmtime)

    if gen_dirs:
        last = gen_dirs[-1]
        if last.endswith("_episodes"):
            ep_dir = last
        else:
            cand = [os.path.join(last, f) for f in os.listdir(last) if f.endswith("_episodes")]
            ep_dir = cand[0] if cand else last
    else:
        ep_dir = os.path.join(src_dir, "datasets", "generated")

    do_loops = safe_input(
        f"是否尝试写入 loop_times.txt（会在 {src_dir} 下写入；输入 skip 跳过，按回车执行）："
    ).strip()
    if do_loops.lower() == "skip":
        print("跳过写入 loop_times.txt。")
    else:
        print("尝试根据以下生成的 episode 写入 loop_times.txt：", ep_dir)
        loop_times_path = os.path.join(src_dir, "loop_times.txt")
        try:
            write_looptimes_for_generated(ep_dir, loop_times_path)
            print("已写入 loop_times 到", loop_times_path)
        except Exception as e:
            print("写入 loop_times 失败：", e)

    do_desc = safe_input(
        "是否运行指令生成（会调用 description/gen_episode_instructions.sh）（输入 skip 跳过；输入 y 运行）？[y/N]："
    ).strip().lower()
    if do_desc == "skip" or do_desc == "n" or do_desc == "":
        print("跳过指令生成步骤。")
    elif do_desc == "y":
        _task_name = safe_input("输入 task_name（用于描述脚本）：").strip()
        task_config = safe_input("输入 task_config（用于描述脚本）：").strip()
        language_num = safe_input("输入 language_num（例如：1）：").strip() or "1"
        desc_dir = os.path.abspath(os.path.join(str(DEMOGEN_REPO_ROOT), "..", "RoboTwin", "description"))
        cmd = (
            f"bash -lc 'cd {desc_dir} && bash gen_episode_instructions.sh {_task_name} {task_config} {language_num}'"
        )
        print("正在运行：", cmd)
        subprocess.call(cmd, shell=True)

    print("管道执行完成。")


if __name__ == "__main__":
    main()

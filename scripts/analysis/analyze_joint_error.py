import h5py
import numpy as np
import matplotlib.pyplot as plt
import os

source_path = "/home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/data/episode0.hdf5"
# Verify which file to load, last run output episode10+
import glob
gen_files = sorted(glob.glob("/home/liaohaoran/code/DemoGen/data/datasets/generated/beat_block_hammer_loop_1_test_5_episodes/episode*.hdf5"))
# Need to sort numerically not lexicographically to get true last
import re
def tryint(s):
    try:
        return int(s)
    except:
        return s
def alphanum_key(s):
    """ Turn a string into a list of string and number chunks.
        "z23a" -> ["z", 23, "a"]
    """
    return [ tryint(c) for c in re.split('([0-9]+)', s) ]
gen_files.sort(key=alphanum_key)

print(f"Found {len(gen_files)} generated files. Last 5: {gen_files[-5:]}")
gen_path = "/home/liaohaoran/code/DemoGen/data/datasets/generated/beat_block_hammer_loop_1_test_5_episodes/episode0.hdf5" # Force Ep0
print(f"Analyzing: {gen_path}")

def print_structure(name, obj):
    print(name)

def get_joint_action(path):
    print(f"Opening {path}")
    with h5py.File(path, 'r') as f:
        print(f"Keys in root: {list(f.keys())}")
        
        # Check root 'joint_action'
        if 'joint_action' in f:
            obj = f['joint_action']
            if isinstance(obj, h5py.Group):
                print("joint_action is a Group")
                if 'vector' in obj:
                    print("Found vector in inside joint_action")
                    return obj['vector'][()]
                else:
                    print("No vector in joint_action group.")
            elif isinstance(obj, h5py.Dataset):
                print("joint_action is a Dataset")
                return obj[()]

        # Check 'observations'
        if 'observations' in f:
            obs = f['observations']
            if 'joint_action' in obs:
                 obj = obs['joint_action']
                 if isinstance(obj, h5py.Dataset):
                     print("Found joint_action (Dataset) in observations")
                     return obj[()]
                 elif isinstance(obj, h5py.Group) and 'vector' in obj:
                     print("Found vector in observations/joint_action")
                     return obj['vector'][()]
            
            if 'qpos' in obs:
                 print("Found qpos in observations")
                 return obs['qpos'][()]
        
        # Fallback qpos
        if 'qpos' in f:
            print("Found qpos at root")
            return f['qpos'][()]
            
        # Recursive search for 'joint_action' dataset if needed? No, too slow.
        # But maybe we can check for 'action'?
        if 'action' in f:
             print("Found action at root")
             return f['action'][()]

        raise KeyError(f"Could not find joint_action/qpos in {path}")

try:
    ja_src = get_joint_action(source_path)
    ja_gen = get_joint_action(gen_path)
    
    print(f"Source shape: {ja_src.shape}")
    print(f"Gen shape: {ja_gen.shape}")

    # Align lengths
    n = min(len(ja_src), len(ja_gen))
    ja_src = ja_src[:n]
    ja_gen = ja_gen[:n]
    
    print("Frame 50 Comparison:")
    if n > 50:
        print(f"Source: {ja_src[50]}")
        print(f"Gen:    {ja_gen[50]}")
        diff = ja_src[50] - ja_gen[50]
        print(f"Diff:   {diff}")
        print(f"L2[50]: {np.linalg.norm(diff)}")

    # Calculate L2 Norm per frame (Euclidean distance in joint space)
    # diff vector d_t
    # L2_t = ||d_t||_2
    l2_error = np.linalg.norm(ja_src - ja_gen, axis=1)
    mse_error = np.mean((ja_src - ja_gen)**2, axis=1)

    # Plot
    plt.figure(figsize=(12, 6))
    
    # "可视化直方图 横坐标为帧数" -> Bar chart with X=Frame
    frames = np.arange(n)
    plt.bar(frames, l2_error, label='L2 Norm of Error Vector', alpha=0.7)
    # plt.plot(frames, l2_error, color='red', marker='o', markersize=3, label='Trend')

    plt.title('Joint Action Error Analysis (Source vs Gen)')
    plt.xlabel('Frame Index')
    plt.ylabel('L2 Error (Vector Distance)')
    plt.legend()
    plt.grid(True, axis='y')
    
    output_png = 'joint_error_analysis.png'
    plt.savefig(output_png)
    print(f"Analysis saved to {output_png}")
    print(f"Average L2 Error over episode: {np.mean(l2_error)}")
    print(f"Max L2 Error: {np.max(l2_error)}")

except Exception as e:
    print(f"Error: {e}")

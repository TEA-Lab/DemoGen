import numpy as np
import ikpy.chain
import os

urdf_path = "/home/liaohaoran/code/RoboTwin/assets/embodiments/ARX-X5/X5A.urdf"
chain = ikpy.chain.Chain.from_urdf_file(urdf_path)

# Frame 50 joints (padded for 6DOF + base/dummy links if any)
# IKPy chain usually includes base link (index 0) and maybe end effector.
# Let's inspect chain links to know where to put joints.
print([l.name for l in chain.links])

# Input joints (from Source Frame 50)
q_src = np.array([0.3646946, 2.20526624, 1.94958353, -1.25056732, -0.04116691, 0.34383932])

# Construct full q vector (assuming 6 revolute joints match q_src)
# IKPy includes fixed joints in the q vector (as 0).
q_full = np.zeros(len(chain.links))
rev_indices = [i for i, l in enumerate(chain.links) if l.name.startswith("link") or "joint" in l.name] 
# Better: use joint_type
rev_indices = [i for i, l in enumerate(chain.links) if l.joint_type == 'revolute']
print(f"Revolute indices: {rev_indices}")

for i, val in zip(rev_indices, q_src):
    q_full[i] = val

fk_res = chain.forward_kinematics(q_full)
print("FK Result (4x4):")
print(fk_res)

# Source Endpose (World Frame)
pos_src_world = np.array([0.138991880, 0.0608656359, 0.870599216])
# Robot Base Frame
base_pose = np.array([0, -0.35, 0.784])
# Source Endpose (Base Frame)
pos_src_base = pos_src_world - base_pose # Roughly, ignoring rotation.
# Actually robot base has rotation [0.707, 0, 0, 0.707] (Quat) -> 90 deg around X.
# R_base = [[1,0,0],[0,0,-1],[0,1,0]] (if Rx(90))

# Quick transform check
import transforms3d as t3d
base_quat = [0.707, 0, 0, 0.707] # qw, qx, qy, qz
R_base = t3d.quaternions.quat2mat(base_quat) # w, x, y, z
T_base = np.eye(4)
T_base[:3, :3] = R_base
T_base[:3, 3] = base_pose

# Pos in Base = inv(T_base) * Pos_World
T_world = np.eye(4)
T_world[:3, 3] = pos_src_world
T_local = np.linalg.inv(T_base) @ T_world
pos_local = T_local[:3, 3]

print(f"Source Pos (World): {pos_src_world}")
print(f"Source Pos (Base Frame Expectation): {pos_local}")
print(f"FK Pos: {fk_res[:3, 3]}")
print(f"Diff: {np.linalg.norm(pos_local - fk_res[:3, 3])}")

import h5py
import numpy as np
import ikpy.chain
import transforms3d as t3d
import os

source_path = "/home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/data/episode0.hdf5"
urdf_path = "/home/liaohaoran/code/RoboTwin/assets/embodiments/ARX-X5/X5A.urdf"

# Robot Base from Config
# ik_robot_pose_right: [0.3, -0.35, 0.784, 0.707, 0, 0, 0.707]
base_pos = np.array([0.3, -0.35, 0.784])
base_quat = [0.707, 0, 0, 0.707] # qw, qx, qy, qz

# Offset/Bias from Config
gripper_bias = 0.12

def get_base_transform(pos, quat):
    # quat is [w, x, y, z]
    R = t3d.quaternions.quat2mat(quat)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pos
    return T

T_world_to_base = np.linalg.inv(get_base_transform(base_pos, base_quat))

print(f"Loading {source_path}")
with h5py.File(source_path, 'r') as f:
    # Right arm: indices 7:13 for joints (6 dof)
    # Right arm endpose: 7:10 (pos), 10:13 (rpy) ?
    # Need to check config assumptions.
    # Config: active_arm=right.
    if 'joint_action' in f:
        # Assuming joint_action/vector is [left(6), lgrip(1), right(6), rgrip(1)] = 14
        # or [right(6), rgrip(1)] = 7?
        # RoboTwin usually is 14.
        q_all = f['joint_action/vector'][50] # Frame 50

        print(f"Frame 50 Full Joint Vector: {q_all}")
        if len(q_all) >= 13:
            q_right = q_all[7:13]
        else:
            q_right = q_all[0:6]
    else:
        # qpos fallback
        q_all = f['qpos'][0]
        q_right = q_all[7:13] if len(q_all) >= 13 else q_all[:6]

    if 'endpose' in f:
        # endpose [left(7), right(7)] usually x,y,z, r,p,y, g? or x,y,z, qw,qx,qy,qz?
        # Config says rpy usually.
        # But RoboTwin hdf5 usually store x,y,z, r,p,y (euler).
        ep_all = f['endpose'][50]

        # Right is usually second half if bimanual
        if ep_all.shape[-1] >= 14:
            ep_right_pos = ep_all[7:10]
            ep_right_rot = ep_all[10:13] # rpy
        else:
            ep_right_pos = ep_all[0:3]
            ep_right_rot = ep_all[3:6]
            
print(f"Frame 0 Joint (Right): {q_right}")
print(f"Frame 0 Endpose World Pos: {ep_right_pos}")
print(f"Frame 0 Endpose World RPY: {ep_right_rot}")

# Compute FK
chain = ikpy.chain.Chain.from_urdf_file(urdf_path)
print("Chain links:", [l.name for l in chain.links])

# Find index of joint6 (which outputs link6)
joint6_idx = -1
for i, l in enumerate(chain.links):
    if 'joint6' in l.name:
        joint6_idx = i
        break

if joint6_idx != -1:
    # Truncate chain to include up to joint6
    # joint6 is at index 6 (0-based) usually.
    # We want links 0..6 inclusive.
    # slice is [0 : joint6_idx+1]
    new_links = chain.links[:joint6_idx+1]
    chain = ikpy.chain.Chain(links=new_links, active_links_mask=chain.active_links_mask[:joint6_idx+1], name="truncated_chain")
    print(f"Truncated chain to {chain.links[-1].name}")
else:
    print("Warning: joint6 not found, using full chain")

# Map q_right to chain
# Find revolute joints
rev_idxs = [i for i, l in enumerate(chain.links) if l.joint_type == 'revolute']
q_full = np.zeros(len(chain.links))
for i, val in zip(rev_idxs, q_right):
    q_full[i] = val

fk_matrix = chain.forward_kinematics(q_full)
# If link6 is not the last link, we might need to truncate or pick the transform of that link.
# ikpy forward_kinematics returns the transform of the END of the chain.
# If we want link6, we should create a subchain or just trust the chain ends at link6?
# Let's check if 'link6' is the last one in the printed list.

pos_fk_base = fk_matrix[:3, 3]
print(f"FK Pos (Chain Tip): {pos_fk_base}")

# Transform Target Endpose into Base Frame
pos_target_world_h = np.append(ep_right_pos, 1.0)
pos_target_base = (T_world_to_base @ pos_target_world_h)[:3]
print(f"Target TCP Pos (Base Frame): {pos_target_base}")

# Calculate Expected Wrist Pos from Target TCP
# We need rotation of TCP in Base Frame.
xyz_rpy = ep_right_rot # world rpy
R_end_world = t3d.euler.euler2mat(xyz_rpy[0], xyz_rpy[1], xyz_rpy[2])
R_base_to_world = t3d.quaternions.quat2mat(base_quat) # R_b
R_world_to_base = T_world_to_base[:3, :3] # R_b^T if purely rotation + translation
# Validate R_world_to_base
# R_end_base = R_world_to_base @ R_end_world
R_end_base = R_world_to_base @ R_end_world

# Apply bias backing off along local X
bias_vec = np.array([gripper_bias, 0, 0])
pos_wrist_target = pos_target_base - R_end_base @ bias_vec

print(f"Target Wrist Pos (Base Frame): {pos_wrist_target} (TCP - {gripper_bias}*X)")

diff = np.linalg.norm(pos_fk_base - pos_wrist_target)
print(f"Distance between FK(Tip) and Target(Wrist): {diff}")
if diff < 0.05:
    print("SUCCESS: Config robot_pose is consistent.")
else:
    print("FAILURE: Config robot_pose leads to mismatch.")

# Test Inverse Kinematics
print("\n--- Testing IK Solver ---")
# Use the computed Target Wrist Pose and Orientation from FK (since we know they are consistent)
# Even better, use the orientation from the Endpose transform to be strict.
# We have pos_wrist_target.
# We need R_wrist_target.
# R_end_base is the rotation of TCP in Base Frame.
# We know TCP = Wrist * Rot_offset(if any) + Trans_offset.
# If config assumes "ik_is_endpose: true", then ik_synth calculates pos_ee and R_ee.
# In ik_synth: R_ee = R_end_base (if no G/D matrices which we don't assume here or they are identity)
# Wait, ik_synth uses R_ee = R_end_base @ inv(R_gd).
# Default ik_global_trans_matrix_right is [[1,0,0],[0,-1,0],[0,0,-1]] in yaml ?
# Wait.
# yaml says: ik_global_trans_matrix_right: [[1, 0, 0], [0, -1, 0], [0, 0, -1]]
# This is a 180 rotation around X.
# This matrix G is applied in ik_synth.
# ik_synth logic:
# R_gd = G @ D (D is identity usually)
# R_ee = R_end_base @ inv(R_gd)
# This R_ee is what is passed to IK.
# Let's verify if my FK matches R_ee calculated this way.
# If FK rotation != R_ee, then IK will fail to match orientation.

# Load G from typical config
G = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
R_ee_target = R_end_base @ np.linalg.inv(G)

# Check orientation diff between FK and R_ee_target
R_fk = fk_matrix[:3, :3]
rot_diff = np.trace(R_fk.T @ R_ee_target)
# Trace is 2*cos(theta) + 1. If theta=0, Trace=3.
print(f"FK Rotation vs Target Rotation Trace: {rot_diff} (Expected 3.0)")

# Calculate Required G
# We want FK = R_end_base @ inv(G) => G = inv(FK) @ R_end_base
R_req = np.linalg.inv(R_fk) @ R_end_base
print("Calculated Required G (inv(FK) @ R_end_base):")
print(R_req)
# Round to nearest integer to guess the intended matrix
print("Rounded G:")
print(np.round(R_req))

# Run IK
# q_initial should be the q_full we verified.
q_sol = chain.inverse_kinematics(
    target_position=pos_wrist_target,
    target_orientation=R_ee_target,
    orientation_mode='all',
    initial_position=q_full
)

print(f"IK Solution: {q_sol}")
print(f"Source Joint: {q_full}")

ik_error = np.linalg.norm(q_sol - q_full)
print(f"IK Solution Error (Joint Space L2): {ik_error}")
if ik_error < 0.1:
    print("SUCCESS: IK can recover source joints.")
else:
    print("FAILURE: IK diverged from source joints.")


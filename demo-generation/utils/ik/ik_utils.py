"""IK helper utilities extracted from demogen.py for readability."""
from __future__ import annotations

import math
import numpy as np


def euler_xyz_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Compute rotation matrix from XYZ Euler angles.

    R = Rz(yaw) * Ry(pitch) * Rx(roll)
    """
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return (Rz @ Ry @ Rx)


def quat2mat(q: np.ndarray | list | tuple) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to 3x3 rotation matrix."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    x2, y2, z2 = x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z

    return np.array([
        [1.0 - 2.0 * (y2 + z2), 2.0 * (xy - wz),        2.0 * (xz + wy)],
        [2.0 * (xy + wz),        1.0 - 2.0 * (x2 + z2), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),        2.0 * (yz + wx),        1.0 - 2.0 * (x2 + y2)]
    ], dtype=np.float64)


def infer_urdf_base_elements_for_end_link(urdf_path: str, end_link_name: str) -> list:
    """Infer ikpy `base_elements` for a given end link name.

    ikpy expects `base_elements` to alternate when `base_element_type='link'`:
      [link0, joint0, link1, joint1, link2, ...]

    This parses the URDF tree and returns that alternating sequence from root
    to `end_link_name`.
    """
    import xml.etree.ElementTree as ET

    tree = ET.parse(urdf_path)
    root = tree.getroot()

    link_names = set()
    for ln in root.findall('link'):
        name = ln.get('name')
        if name:
            link_names.add(name)

    if end_link_name not in link_names:
        raise ValueError(f"end_link_name '{end_link_name}' not found in URDF links")

    children = set()
    parent_of = {}
    joint_between = {}
    for jn in root.findall('joint'):
        parent = jn.find('parent')
        child = jn.find('child')
        if parent is None or child is None:
            continue
        p = parent.get('link')
        c = child.get('link')
        if not p or not c:
            continue
        parent_of[c] = p
        children.add(c)
        jname = jn.get('name')
        if jname:
            joint_between[(p, c)] = jname

    roots = sorted(list(link_names - children))
    if not roots:
        raise RuntimeError('Cannot infer URDF root link (cycle?)')
    root_link = roots[0]

    link_path = [end_link_name]
    cur = end_link_name
    guard = 0
    while cur != root_link:
        guard += 1
        if guard > 256:
            raise RuntimeError('URDF link chain too long; possible cycle')
        if cur not in parent_of:
            raise RuntimeError(f"Cannot find parent for link '{cur}'. Not connected to root '{root_link}'.")
        cur = parent_of[cur]
        link_path.append(cur)

    link_path = list(reversed(link_path))

    base_elements = [link_path[0]]
    for i in range(len(link_path) - 1):
        p = link_path[i]
        c = link_path[i + 1]
        j = joint_between.get((p, c), None)
        if j is None:
            raise RuntimeError(f"Cannot find joint between links '{p}' -> '{c}'")
        base_elements.append(j)
        base_elements.append(c)

    return base_elements

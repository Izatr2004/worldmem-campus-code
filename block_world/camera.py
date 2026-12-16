"""Pinhole intrinsics and WorldMem camera orientation, without heavy imports (render workers load this)."""
import math

import numpy as np


def intrinsics(width, height, hfov):
    focal = (width / 2) / math.tan(math.radians(hfov) / 2)
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])


def world_from_camera(pose):
    """Rotation from OpenCV camera axes (x right, y down, z forward) to WorldMem world axes."""
    pitch, yaw = math.radians(pose[3]), math.radians(pose[4])
    forward = np.array([math.sin(yaw) * math.cos(pitch), -math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
    right = np.array([-math.cos(yaw), 0.0, math.sin(yaw)])  # +x is the yaw-0 camera's left
    return np.stack([right, np.cross(forward, right), forward], 1)

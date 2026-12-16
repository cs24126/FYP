"""Shared loader for the generated D435i eye-in-hand calibration file."""

import json
from pathlib import Path

import numpy as np


CALIBRATION_FILE = Path(__file__).with_name("camera_calibration.json")


def load_camera_calibration(path=None):
    """Load calibration JSON, returning None when no result file exists."""
    calibration_path = Path(path) if path is not None else CALIBRATION_FILE
    if not calibration_path.exists():
        return None
    with calibration_path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if data.get("schema_version") != 1:
        raise ValueError(f"Unsupported calibration schema in {calibration_path}")
    return data


def load_eye_in_hand_calibration(path=None, require_confirmed=True):
    """Return (R_TCP_CAM, T_TCP_CAM_mm, full_data) for a usable result."""
    data = load_camera_calibration(path)
    if data is None:
        return None

    hand_eye = data.get("eye_in_hand", {})
    if require_confirmed and not hand_eye.get("motion_confirmed", False):
        return None

    rotation = np.asarray(hand_eye.get("R_TCP_CAM"), dtype=float)
    translation = np.asarray(hand_eye.get("T_TCP_CAM_mm"), dtype=float).reshape(-1)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError("Calibration must contain a 3x3 R_TCP_CAM and 3-value T_TCP_CAM_mm")
    if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
        raise ValueError("Calibration transform contains non-finite values")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3):
        raise ValueError("R_TCP_CAM is not orthonormal; calibration file may be invalid")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-3):
        raise ValueError("R_TCP_CAM must be a proper rotation with determinant +1")
    return rotation, translation, data


def compare_color_intrinsics(calibration, intrinsics, width, height, tolerance_px=2.0):
    """Compare saved stream metadata with live RealSense intrinsics without overriding them."""
    camera = calibration.get("camera", {})
    saved = camera.get("color_intrinsics", {})
    if not saved:
        return False, "calibration file has no saved color intrinsics"
    if camera.get("color_resolution") != [int(width), int(height)]:
        return False, "active color resolution differs from the calibrated resolution"
    if str(saved.get("model", "")) != str(intrinsics.model):
        return False, "active color distortion model differs from the calibrated model"

    fields = ("fx", "fy", "ppx", "ppy")
    differences = {
        name: abs(float(saved[name]) - float(getattr(intrinsics, name)))
        for name in fields
        if name in saved
    }
    if len(differences) != len(fields):
        return False, "calibration file is missing one or more intrinsic values"
    if max(differences.values()) > tolerance_px:
        return False, "live color intrinsics differ from the calibration file"

    saved_coeffs = np.asarray(saved.get("coeffs", []), dtype=float)
    live_coeffs = np.asarray(intrinsics.coeffs, dtype=float).reshape(-1)
    if saved_coeffs.shape != live_coeffs.shape:
        return False, "active color distortion coefficients differ in length"
    if saved_coeffs.size and np.max(np.abs(saved_coeffs - live_coeffs)) > 1e-6:
        return False, "live color distortion coefficients differ from the calibration file"
    return True, "live color intrinsics match the calibration file"


def rpy_to_matrix(roll_deg, pitch_deg, yaw_deg):
    """Convert xArm roll/pitch/yaw in degrees to a rotation matrix."""
    roll = np.radians(roll_deg)
    pitch = np.radians(pitch_deg)
    yaw = np.radians(yaw_deg)

    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(roll), -np.sin(roll)],
        [0.0, np.sin(roll), np.cos(roll)],
    ])
    ry = np.array([
        [np.cos(pitch), 0.0, np.sin(pitch)],
        [0.0, 1.0, 0.0],
        [-np.sin(pitch), 0.0, np.cos(pitch)],
    ])
    rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0.0],
        [np.sin(yaw), np.cos(yaw), 0.0],
        [0.0, 0.0, 1.0],
    ])
    return rz @ ry @ rx

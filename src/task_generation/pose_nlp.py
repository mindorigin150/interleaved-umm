"""Camera pose to natural language description.

Adapted from objaverse_cond_gen_dataset.py (Bagel-Zebra project).
Uses viewer-local decomposition to describe relative camera motion
in perceptually meaningful directions (left/right, up/down, roll).

Works with CO3D/PyTorch3D convention: x_cam = R @ x_world + T.
Construct 4x4 pose as [[R, T], [0, 1]].
"""

import numpy as np


# ---------------------------------------------------------------------------
# Low-level geometry
# ---------------------------------------------------------------------------

def co3d_to_4x4(R, T):
    """Convert CO3D R (3x3) and T (3,) to a 4x4 world-to-camera pose matrix."""
    pose = np.eye(4)
    pose[:3, :3] = R
    pose[:3, 3] = T
    return pose


def _normalize_angle(deg):
    """Normalize angle to [-180, 180]."""
    return (deg + 180) % 360 - 180


def _image_axes(pose):
    """Return (right, up, forward) unit vectors of the image in world space.

    For CO3D convention (x_cam = R @ x_world + T):
      - image right  = camera X in world = R^T @ [1,0,0]
      - image up     = -camera Y in world = -(R^T @ [0,1,0])
        (camera Y points down in the image)
      - image forward = camera Z in world = R^T @ [0,0,1]
    """
    R = pose[:3, :3]
    img_right = R.T @ np.array([1.0, 0.0, 0.0])
    img_up = -(R.T @ np.array([0.0, 1.0, 0.0]))
    img_fwd = R.T @ np.array([0.0, 0.0, 1.0])
    return img_right, img_up, img_fwd


def _viewer_local_decompose(pose_ref, pose_tgt):
    """Decompose relative pose change into viewer-local (right, up, roll).

    All values are in degrees.  Positive *right* = rightward in the reference
    image, positive *up* = upward in the reference image, positive *roll* =
    clockwise tilt from reference to target.

    This function is coordinate-system agnostic — it only uses the relative
    relationship between the two poses.
    """
    pos_ref = np.linalg.inv(pose_ref)[:3, 3]
    pos_tgt = np.linalg.inv(pose_tgt)[:3, 3]
    dist = np.linalg.norm(pos_ref)

    ref_dir = pos_ref / max(dist, 1e-8)
    tgt_dir = pos_tgt / max(np.linalg.norm(pos_tgt), 1e-8)

    img_right, img_up, _ = _image_axes(pose_ref)

    # --- orbital motion (great-circle arc projected onto image axes) ---
    cos_a = np.clip(np.dot(ref_dir, tgt_dir), -1.0, 1.0)
    arc = np.rad2deg(np.arccos(cos_a))

    tang = tgt_dir - np.dot(tgt_dir, ref_dir) * ref_dir
    tn = np.linalg.norm(tang)
    if tn > 1e-6 and arc > 0.5:
        tang /= tn
        lr = np.dot(tang, img_right) * arc
        ud = np.dot(tang, img_up) * arc
    else:
        lr, ud = 0.0, 0.0

    # --- roll change (rotation of image vertical) ---
    _, tgt_up, tgt_fwd = _image_axes(pose_tgt)
    ref_up_proj = img_up - np.dot(img_up, tgt_fwd) * tgt_fwd
    tgt_up_proj = tgt_up - np.dot(tgt_up, tgt_fwd) * tgt_fwd
    n1, n2 = np.linalg.norm(ref_up_proj), np.linalg.norm(tgt_up_proj)
    if n1 > 1e-6 and n2 > 1e-6:
        cos_r = np.clip(np.dot(ref_up_proj / n1, tgt_up_proj / n2), -1.0, 1.0)
        d_roll = np.rad2deg(np.arccos(cos_r))
        if np.dot(np.cross(ref_up_proj, tgt_up_proj), tgt_fwd) < 0:
            d_roll = -d_roll
    else:
        d_roll = 0.0

    return lr, ud, d_roll


# ---------------------------------------------------------------------------
# Semantic labels
# ---------------------------------------------------------------------------

def _elevation_label(el_deg):
    """Map elevation to a coarse semantic label."""
    if el_deg > 60:
        return "from nearly the top"
    if el_deg > 30:
        return "from a high angle"
    if el_deg > 10:
        return "from slightly above"
    if el_deg > -10:
        return "at roughly eye level"
    if el_deg > -30:
        return "from slightly below"
    if el_deg > -60:
        return "from a low angle"
    return "from nearly the bottom"


def _horizontal_label(delta_az, ref_label="the current view"):
    """Map relative azimuth delta to a directional label."""
    a = abs(delta_az)
    side = "to the right" if delta_az >= 0 else "to the left"
    if a < 15:
        return f"from a similar horizontal angle as {ref_label}"
    if a < 60:
        return f"slightly {side} of {ref_label}"
    if a < 120:
        return f"{side} of {ref_label}"
    if a < 165:
        return f"far {side} of {ref_label}"
    return f"from the opposite side of {ref_label}"


def _spherical_from_basis(cam_pos, mean_center, basis):
    """Compute azimuth and elevation using PCA-derived ground plane.

    Args:
        cam_pos: camera position in world coordinates (3,)
        mean_center: scene center from PCA (3,)
        basis: [u, v, normal] where normal is ground-plane up (3x3)

    Returns:
        (azimuth_deg, elevation_deg)
    """
    rel = cam_pos - mean_center
    u_axis, v_axis, normal = basis[0], basis[1], basis[2]

    # Project onto ground plane
    proj_u = np.dot(rel, u_axis)
    proj_v = np.dot(rel, v_axis)
    height = np.dot(rel, normal)

    horiz_dist = np.sqrt(proj_u ** 2 + proj_v ** 2)
    elevation = np.rad2deg(np.arctan2(height, max(horiz_dist, 1e-8)))
    azimuth = np.rad2deg(np.arctan2(proj_v, proj_u))

    return azimuth, elevation


# ---------------------------------------------------------------------------
# Main interface
# ---------------------------------------------------------------------------

def pose_to_natural_text(R_ref, T_ref, R_tgt, T_tgt, mean_center, basis,
                         ref_label="the current view"):
    """Convert two CO3D camera poses to a natural language description.

    Uses viewer-local decomposition so that "left/right" and "up/down"
    match the visual directions in the reference image.

    Args:
        R_ref, T_ref: CO3D rotation (3x3) and translation (3,) of reference.
        R_tgt, T_tgt: CO3D rotation (3x3) and translation (3,) of target.
        mean_center: scene center from get_sequence_geometry_pca().
        basis: [u, v, normal] basis from get_sequence_geometry_pca().
        ref_label: how the reference is named in text.

    Returns:
        str: natural language description of the camera motion.
    """
    pose_ref = co3d_to_4x4(R_ref, T_ref)
    pose_tgt = co3d_to_4x4(R_tgt, T_tgt)

    # Absolute position labels (coarse semantic context)
    cam_ref = -R_ref.T @ T_ref
    cam_tgt = -R_tgt.T @ T_tgt
    az_ref, el_ref = _spherical_from_basis(cam_ref, mean_center, basis)
    az_tgt, el_tgt = _spherical_from_basis(cam_tgt, mean_center, basis)
    el_label = _elevation_label(el_tgt)
    h_label = _horizontal_label(_normalize_angle(az_tgt - az_ref), ref_label)

    # Viewer-local relative change
    lr, ud, d_roll = _viewer_local_decompose(pose_ref, pose_tgt)

    # Round to 5° for readability
    lr_r = round(abs(lr) / 5) * 5
    ud_r = round(abs(ud) / 5) * 5
    roll_r = round(abs(d_roll) / 5) * 5

    parts = []
    if lr_r >= 10:
        parts.append(f"about {lr_r}\u00b0 {'to the right' if lr >= 0 else 'to the left'}")
    if ud_r >= 10:
        parts.append(f"about {ud_r}\u00b0 {'upward' if ud >= 0 else 'downward'}")

    desc = f"Viewing the object {el_label}, {h_label}."
    if parts:
        desc += f" The camera orbits {' and '.join(parts)} from {ref_label}."
    if roll_r >= 10:
        direction = "clockwise" if d_roll >= 0 else "counterclockwise"
        desc += f" The view tilts about {roll_r}\u00b0 {direction}."

    return desc

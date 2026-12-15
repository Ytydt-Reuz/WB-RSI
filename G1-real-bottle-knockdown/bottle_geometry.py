"""Metric localization from a registered depth map and an upright bottle box."""
from __future__ import annotations
import numpy as np
from bottle_task import Measurement


def rays(uv, intrinsics, rotation):
    fx, fy, cx, cy = intrinsics
    xy = (np.asarray(uv, dtype=float) - [cx, cy]) / [fx, fy]
    return np.concatenate((xy, np.ones_like(xy[..., :1])), axis=-1) @ rotation.T


def locate_visible_body(bbox, score, depth, intrinsics, origin, rotation, frame, epoch):
    """Estimate the visible body of one upright cylinder on a flat support.

    The detector may lose the cap at the top of the frame. Both sides and
    the base must remain visible. The returned span ends at the last visible
    row. An absent cap is never extrapolated. Returns (measurement, reason).
    """
    a, b, c, d = map(float, bbox)
    h, w = depth.shape
    fx, fy, cx, cy = intrinsics
    if not (
        np.isfinite([a, b, c, d, score, fx, fy, cx, cy]).all()
        and min(fx, fy) > 0
        and np.isfinite(origin).all()
        and np.isfinite(rotation).all()
    ):
        return None, "invalid_geometry"
    width = c - a
    if width <= 0 or min(a, w - c, h - d) < 4:
        return None, "base_or_side_clipped"
    u = 0.5 * (a + c)
    clipped = b < 4
    top_row = max(b, 0.0)
    if d - top_row <= width * (1.5 if clipped else 1.0):
        return None, "insufficient_visible_body"
    # Two strips of the support adjacent to the foot. Avoid glass, bottle
    # contents and the support's vertical front face below the foot.
    yy, xx = np.mgrid[
        max(0, int(d - 0.32 * width)) : min(h, int(d + 0.12 * width) + 1),
        max(0, int(u - 1.5 * width)) : min(w, int(u + 1.5 * width) + 1),
    ]
    z = depth[yy, xx]
    keep = np.isfinite(z) & (z > 0) & (np.abs(xx - u) > 0.62 * width)
    if keep.sum() < 64:
        return None, "missing_support_depth"
    uv = np.column_stack((xx[keep], yy[keep]))
    points = origin + rays(uv, intrinsics, rotation) * z[keep, None]
    # Fit independent horizontal patches. A single wall edge, a hole in the
    # depth image or a step between two surfaces cannot establish the base.
    levels = []
    sides = []
    for side in (uv[:, 0] < u, uv[:, 0] > u):
        patch = points[side]
        if len(patch) < 32:
            return None, "one_sided_support"
        good = np.abs(patch[:, 2] - np.median(patch[:, 2])) < 0.012
        if good.sum() < 32 or good.mean() < 0.60:
            return None, "inconsistent_support"
        patch = patch[good]
        levels.append(float(np.median(patch[:, 2])))
        sides.append(patch)
    if abs(levels[0] - levels[1]) > 0.012:
        return None, "support_level_mismatch"
    base_z = float(np.median(np.concatenate([s[:, 2] for s in sides])))
    bottom, top = rays([[u, d], [u, top_row]], intrinsics, rotation)
    if bottom[2] >= -1e-6 or base_z >= origin[2]:
        return None, "base_ray_misses_support"
    t = (base_z - origin[2]) / bottom[2]
    base = origin + t * bottom
    # The lowermost silhouette point is on the near rim. Shift the
    # intersection away from the camera by the measured apparent radius.
    radius = 0.5 * width * t / fx
    length = np.linalg.norm(bottom[:2])
    if not 0.015 < radius < 0.065 or length < 1e-6:
        return None, "inconsistent_footprint"
    base[:2] += radius * bottom[:2] / length
    for patch in sides:
        local = patch[:, :2] - base[:2]
        local = local[np.linalg.norm(local, axis=1) < 3.0 * radius]
        if (
            len(local) < 24
            or np.linalg.svd(local - local.mean(0), compute_uv=False)[-1] / np.sqrt(len(local))
            < 0.003
        ):
            return None, "support_not_under_base"
    denom = float(top[:2] @ top[:2])
    if denom < 1e-8:
        return None, "invalid_top_ray"
    along = (base[:2] - origin[:2]) @ top[:2] / denom
    span = float(origin[2] + along * top[2] - base_z)
    if along <= 0 or not 0.09 < span < 0.40:
        return None, "inconsistent_visible_span"
    base[2] += 0.5 * span
    return (
        Measurement(
            int(frame),
            float(epoch),
            base,
            base_z,
            span,
            tuple(bbox),
            float(score),
            top_clipped=clipped,
        ),
        "visible_body" if clipped else "full_body",
    )


def locate_upright(bbox, score, depth, intrinsics, origin, rotation, frame, epoch):
    """Optical camera x-right y-down z-forward. World z is vertical.

    Fit the support height near the foot of the bottle. This avoids using a
    background return through the transparent middle of an empty bottle.
    """
    a, b, c, d = map(float, bbox)
    h, w = depth.shape
    width, height = c - a, d - b
    if min(a, b, w - c, h - d) < 4 or width <= 0 or height <= width:
        return None
    x = 0.5 * (a + c)
    bottom, top = rays([[x, d], [x, b]], intrinsics, rotation)
    # Include surface patches directly below and on both sides of the base.
    yy, xx = np.mgrid[
        max(0, int(d - 0.14 * width)) : min(h, int(d + 0.25 * width) + 1),
        max(0, int(x - 1.15 * width)) : min(w, int(x + 1.15 * width) + 1),
    ]
    z = depth[yy, xx]
    good = np.isfinite(z) & (z > 0) & ((yy > d + 1) | (np.abs(xx - x) > 0.57 * width))
    if good.sum() < 32 or abs(bottom[2]) < 1e-6:
        return None
    dirs = rays(np.column_stack((xx[good], yy[good])), intrinsics, rotation)
    points = origin + dirs * z[good, None]
    # Select a horizontal patch with returns on both sides of the bottom ray.
    levels = np.round(points[:, 2] / 0.01).astype(int)
    bins, counts = np.unique(levels, return_counts=True)
    for level in bins[np.argsort(-counts)[:5]]:
        use = np.abs(points[:, 2] - level * 0.01) < 0.012
        if use.sum() < 32:
            continue
        floor = np.median(points[use, 2])
        dist = (floor - origin[2]) / bottom[2]
        if not np.isfinite(dist) or dist <= 0:
            continue
        base = origin + bottom * dist
        radius = 0.5 * width * dist / intrinsics[0]
        local = points[use, :2] - base[:2]
        if not 0.015 < radius < 0.065 or (np.linalg.norm(local, axis=1) < radius * 2.6).sum() < 24:
            continue
        # The local surface spans a real patch, rather than a vertical depth edge.
        if np.linalg.svd(local - local.mean(0), compute_uv=False)[-1] / np.sqrt(len(local)) < 0.003:
            continue
        t = np.dot(base[:2] - origin[:2], top[:2]) / np.dot(top[:2], top[:2])
        size = float(origin[2] + top[2] * t - floor)
        if not (0.09 < size < 0.40):
            continue
        center = base.copy()
        center[2] += size * 0.5
        return Measurement(
            int(frame), float(epoch), center, float(floor), size, tuple(bbox), float(score)
        )
    return None


def observed_center(bbox, depth, intrinsics, origin, rotation):
    """Median 3D evidence for the post-action detector, including a lying bottle."""
    a, b, c, d = bbox
    mid = np.array([(a + c) / 2, (b + d) / 2])
    r = np.maximum(np.array([c - a, d - b]) * 0.26, 1)
    x0, y0 = np.maximum(0, (mid - r).astype(int))
    x1, y1 = (mid + r).astype(int)
    roi = depth[y0:y1, x0:x1]
    z = roi[(roi > 0) & np.isfinite(roi)]
    if len(z) < 20:
        return None
    return origin + rays(mid, intrinsics, rotation) * np.median(z)

"""Estimate the floor box center from measured RGB-D and a size prior."""
import numpy as np

NOMINAL_BOX_SIDE_M = .16


def measured_box_center(measured, *, nominal_size_xyz=None):
    if not measured.get('visible') or measured.get('source') != 'current_rgb_depth':
        raise ValueError('A currently RGB-D-visible box is required')
    bounds = np.asarray(measured['surface_bounds'])
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or measured.get('pixel_count', 0) < 64:
        raise ValueError('A valid measured box surface is required')
    # Axis-aligned cube prior: the visible far edge and top plane remain
    # measurable when the near part is clipped by the robot-camera image.
    # Nominal side uncertainty remains; no hidden object center is queried.
    size = np.asarray([NOMINAL_BOX_SIDE_M]*3 if nominal_size_xyz is None else nominal_size_xyz,dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError('A positive finite nominal depth/width/height prior is required')
    center = np.mean(bounds, axis=0)
    center[0] = bounds[1, 0] - size[0]/2
    center[2] = bounds[1, 2] - size[2]/2
    return center

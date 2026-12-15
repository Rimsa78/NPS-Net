"""Explicit surface metrics for the correction, in evaluation-frame pixels.

Boundary = foreground minus its 4-connected binary erosion, outside image background.
HD95 = max of the two directed 95th percentiles (linear quantile).
ASSD = mean of concatenated directed boundary distances (boundary-pixel weighting).
Both empty: 0; exactly one empty: image-diagonal penalty, reported with failure counts.
The finite empty penalty is an explicit study convention, not a geometric distance
between an empty and nonempty set. It prevents silently excluding failed predictions.
"""
from functools import lru_cache
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

METRIC_VERSION = 'surface_v2_max_directed_q95_4connected_empty_diagonal'


def surface_metrics(pred, target):
    pred, target = np.asarray(pred, bool), np.asarray(target, bool)
    if pred.shape != target.shape or pred.ndim != 2:
        raise ValueError('Expected two equal 2D masks')
    pe, te = not pred.any(), not target.any()
    if pe or te:
        value = 0.0 if pe and te else float(np.hypot(*(np.array(pred.shape) - 1)))
        return value, value
    # Cropping the joint foreground box plus a background pixel preserves distances.
    yy, xx = np.where(pred | target)
    sl = (slice(max(0, yy.min()-1), min(pred.shape[0], yy.max()+2)),
          slice(max(0, xx.min()-1), min(pred.shape[1], xx.max()+2)))
    p, t = pred[sl], target[sl]
    ps, ts = p ^ binary_erosion(p, border_value=0), t ^ binary_erosion(t, border_value=0)
    a, b = distance_transform_edt(~ts)[ps], distance_transform_edt(~ps)[ts]
    return float(max(np.percentile(a, 95), np.percentile(b, 95))), float((a.sum()+b.sum())/(a.size+b.size))


def hausdorff_95(pred, target):
    return surface_metrics(pred, target)[0]


def average_surface_distance(pred, target):
    return surface_metrics(pred, target)[1]


@lru_cache(maxsize=8)
def ray_indices(n_theta, image_size):
    # Same coordinate arithmetic/order as the inherited evaluator, vectorized.
    theta = np.linspace(0, 2*np.pi, n_theta, endpoint=False)
    rho = np.linspace(0, 1, 256)
    c, r = (image_size-1)/2.0, image_size/2.0
    px = c + (r*rho)[None, :] * np.cos(theta)[:, None]
    py = c + (r*rho)[None, :] * np.sin(theta)[:, None]
    return np.clip(np.round(py).astype(int), 0, image_size-1), np.clip(np.round(px).astype(int), 0, image_size-1), rho


def extract_radial_profile(mask_np, n_theta, image_size):
    py, px, rho = ray_indices(n_theta, image_size)
    return np.max(np.where(mask_np[py, px] > 0.5, rho[None, :], 0.0), axis=1).astype(np.float32)

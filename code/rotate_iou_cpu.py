"""rotate_iou_cpu.py - replaces pcdet/datasets/kitti/kitti_object_eval_python/rotate_iou.py in the Phase 4 copy of OpenPCDet.

Same function and box convention (x, y, dx, dy, angle; clockwise positive), computed on the CPU with numba, because the original
needs the CUDA compiler library of numba, which the server does not have. Exact polygon clipping.
"""
import math

import numba
import numpy as np


@numba.jit(nopython=True)
def corners(b, out):
    c, s = math.cos(b[4]), math.sin(b[4])
    x, y = b[2] / 2, b[3] / 2
    for i, (u, v) in enumerate(((-x, -y), (-x, y), (x, y), (x, -y))):
        out[i, 0], out[i, 1] = c * u + s * v + b[0], -s * u + c * v + b[1]


@numba.jit(nopython=True)
def clip_area(p, q):
    """area of the intersection of two rectangles with the same (clockwise) corner order; Sutherland-Hodgman"""
    a, b = np.empty((16, 2)), np.empty((16, 2))
    n = 4
    a[:4] = p
    for e in range(4):
        x1, y1, x2, y2 = q[e, 0], q[e, 1], q[(e + 1) % 4, 0], q[(e + 1) % 4, 1]
        m = 0
        for i in range(n):
            j = (i + 1) % n
            di = (x2 - x1) * (a[i, 1] - y1) - (y2 - y1) * (a[i, 0] - x1)
            dj = (x2 - x1) * (a[j, 1] - y1) - (y2 - y1) * (a[j, 0] - x1)
            if di <= 0:
                b[m] = a[i]
                m += 1
            if (di < 0 < dj) or (dj < 0 < di):
                t = di / (di - dj)
                b[m, 0], b[m, 1] = a[i, 0] + t * (a[j, 0] - a[i, 0]), a[i, 1] + t * (a[j, 1] - a[i, 1])
                m += 1
        n = m
        if n < 3:
            return 0.0
        a[:n] = b[:n]
    s = 0.0
    for i in range(n):
        j = (i + 1) % n
        s += a[i, 0] * a[j, 1] - a[j, 0] * a[i, 1]
    return abs(s) / 2


@numba.jit(nopython=True, parallel=True)
def _iou(A, B, criterion):
    out = np.zeros((len(A), len(B)), np.float32)
    cb = np.empty((len(B), 4, 2))
    for k in range(len(B)):
        corners(B[k], cb[k])
    for i in numba.prange(len(A)):
        ca = np.empty((4, 2))
        corners(A[i], ca)
        ra = math.hypot(A[i, 2], A[i, 3]) / 2
        for k in range(len(B)):
            if math.hypot(A[i, 0] - B[k, 0], A[i, 1] - B[k, 1]) >= ra + math.hypot(B[k, 2], B[k, 3]) / 2:
                continue
            s = clip_area(ca, cb[k])
            if s <= 0:
                continue
            a1, a2 = A[i, 2] * A[i, 3], B[k, 2] * B[k, 3]
            out[i, k] = s / (a1 + a2 - s) if criterion == -1 else s / a1 if criterion == 0 else s / a2 if criterion == 1 else s
    return out


def rotate_iou_gpu_eval(boxes, query_boxes, criterion=-1, device_id=0):
    if len(boxes) == 0 or len(query_boxes) == 0:
        return np.zeros((len(boxes), len(query_boxes)), np.float32)
    return _iou(np.ascontiguousarray(boxes, np.float64), np.ascontiguousarray(query_boxes, np.float64), criterion)

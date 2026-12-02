"""Fast vectorized Green-Lagrangian strain computation (Ncorr local plane-fit).

For every valid grid point a plane ``f = a0 + fx*dx + fy*dy`` is fitted by
ordinary least squares to the valid neighbours inside a circular disk of radius
``radius`` (grid steps). All windowed sums needed by the normal equations are
obtained by FFT cross-correlation of the ROI mask / fields with disk-weighted
moment kernels, so the whole map is processed without Python loops.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve


def disk_offsets(radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dx, dy, disk) grids of size (2r+1, 2r+1); disk is a 0/1 indicator."""
    r = int(np.floor(radius))
    ax = np.arange(-r, r + 1, dtype=float)
    dx, dy = np.meshgrid(ax, ax)
    disk = (dx ** 2 + dy ** 2 <= radius ** 2).astype(float)
    return dx, dy, disk


def _corr(f: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """'same'-size cross-correlation: out[c] = sum_k kernel[k] * f[c + k]."""
    return fftconvolve(f, kernel[::-1, ::-1], mode="same")


def local_plane_fit(field: np.ndarray, roi: np.ndarray, radius: int,
                    min_points: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit local planes to ``field`` inside ``roi``.

    Returns (f0, fx, fy): value and gradient per grid step (index units) at every
    grid point; NaN where the point is outside the ROI or the fit is singular.
    """
    roi = np.asarray(roi, dtype=bool)
    shape = field.shape
    out_nan = np.full(shape, np.nan)
    dx, dy, disk = disk_offsets(radius)
    m = roi.astype(float)
    # Remove the mean so FFT round-off is relative to the field variation.
    ref = float(np.mean(field[roi])) if roi.any() else 0.0
    f = np.where(roi, field - ref, 0.0)

    kx, ky = disk * dx, disk * dy
    kxx, kxy, kyy = kx * dx, kx * dy, ky * dy

    s0 = _corr(m, disk)
    sx, sy = _corr(m, kx), _corr(m, ky)
    sxx, sxy, syy = _corr(m, kxx), _corr(m, kxy), _corr(m, kyy)
    t0, tx, ty = _corr(f, disk), _corr(f, kx), _corr(f, ky)

    idx = np.nonzero(roi)
    A = np.empty((idx[0].size, 3, 3))
    A[:, 0, 0] = s0[idx]
    A[:, 0, 1] = A[:, 1, 0] = sx[idx]
    A[:, 0, 2] = A[:, 2, 0] = sy[idx]
    A[:, 1, 1] = sxx[idx]
    A[:, 1, 2] = A[:, 2, 1] = sxy[idx]
    A[:, 2, 2] = syy[idx]
    b = np.stack([t0[idx], tx[idx], ty[idx]], axis=1)

    # Well-conditioned points only: enough neighbours and non-degenerate geometry.
    det = np.linalg.det(A)
    scale = np.maximum(A[:, 0, 0], 1.0) * np.maximum(A[:, 1, 1] + A[:, 2, 2], 1.0) ** 2
    ok = (A[:, 0, 0] >= min_points - 0.5) & (det > 1e-9 * scale)
    sol = np.full((idx[0].size, 3), np.nan)
    if ok.any():
        sol[ok] = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]

    f0, fx, fy = out_nan.copy(), out_nan.copy(), out_nan.copy()
    f0[idx] = sol[:, 0] + ref
    fx[idx] = sol[:, 1]
    fy[idx] = sol[:, 2]
    return f0, fx, fy


def compute_strains(U: np.ndarray, V: np.ndarray, roi: np.ndarray, radius: int,
                    grid_step: float) -> dict[str, np.ndarray]:
    """Green-Lagrangian strains from (U, V) via local plane fits.

    ``U``/``V`` are in physical units, ``grid_step`` is the grid spacing in the
    same units, so the returned strains are dimensionless. Output arrays are NaN
    outside the ROI (and where the plane fit is degenerate).
    """
    radius = max(int(radius), 1)
    roi = np.asarray(roi, dtype=bool) & np.isfinite(U) & np.isfinite(V)
    _, ux, uy = local_plane_fit(U, roi, radius)
    _, vx, vy = local_plane_fit(V, roi, radius)
    ux, uy, vx, vy = (g / grid_step for g in (ux, uy, vx, vy))
    exx = ux + 0.5 * (ux ** 2 + vx ** 2)
    eyy = vy + 0.5 * (uy ** 2 + vy ** 2)
    exy = 0.5 * (uy + vx + ux * uy + vx * vy)
    return {"exx": exx, "eyy": eyy, "exy": exy}

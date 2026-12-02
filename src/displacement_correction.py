"""ROI-masked smoothing and far-field camera-motion compensation of (U, V)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter


class CorrectionError(Exception):
    """Raised when the correction cannot be computed (e.g. empty far-field band)."""


def smooth_masked(arr: np.ndarray, roi: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing by normalized convolution; points outside ROI get weight 0.

    Returns NaN outside the ROI. ``sigma`` is in grid steps; 0 returns the input.
    """
    roi = np.asarray(roi, dtype=bool) & np.isfinite(arr)
    if sigma <= 0:
        return np.where(roi, arr, np.nan)
    w = roi.astype(float)
    num = gaussian_filter(np.where(roi, arr, 0.0), sigma, mode="constant", truncate=4.0)
    den = gaussian_filter(w, sigma, mode="constant", truncate=4.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return np.where(roi & (den > 1e-12), out, np.nan)


def far_field_bands(roi: np.ndarray, p_top: float, p_bot: float
                    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int], tuple[float, float]]:
    """Masks of the top/bottom bands of the ROI bounding box.

    Returns (top_mask, bot_mask, (row_min, row_max), (top_edge_row, bot_edge_row))
    where the edge rows are the (float) row coordinates of the dashed boundary lines.
    """
    rows = np.nonzero(roi.any(axis=1))[0]
    if rows.size == 0:
        raise CorrectionError("The ROI is empty.")
    r0, r1 = int(rows.min()), int(rows.max())
    height = r1 - r0 + 1
    top_edge = r0 - 0.5 + height * p_top / 100.0
    bot_edge = r1 + 0.5 - height * p_bot / 100.0
    rr = np.arange(roi.shape[0], dtype=float)[:, None]
    top = roi & (rr < top_edge)
    bot = roi & (rr > bot_edge)
    return top, bot, (r0, r1), (top_edge, bot_edge)


@dataclass
class CameraFit:
    eps0: float = 0.0
    u0: float = 0.0
    v0: float = 0.0
    theta: float = 0.0      # rad
    c0: float = 0.0
    c0x: float = 0.0        # known-load mode: separate scale on U
    c0y: float = 0.0        # known-load mode: separate scale on V
    known_load: bool = False
    eps_theo: float = float("nan")
    cx: float = 0.0
    cy: float = 0.0
    n_points: int = 0
    rms_residual: float = 0.0
    enabled: dict[str, bool] = field(default_factory=dict)

    @property
    def theta_deg(self) -> float:
        return float(np.degrees(self.theta))


@dataclass
class CorrectionResult:
    U_smooth: np.ndarray
    V_smooth: np.ndarray
    U_clean: np.ndarray
    V_clean: np.ndarray
    U_cam: np.ndarray
    V_cam: np.ndarray
    fit: CameraFit
    top_edge: float
    bot_edge: float


def centered_coords(roi: np.ndarray, grid_step: float) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates relative to the ROI centroid, scaled by ``grid_step``."""
    rr, cc = np.nonzero(roi)
    y0, x0 = rr.mean(), cc.mean()
    yy, xx = np.indices(roi.shape, dtype=float)
    return (xx - x0) * grid_step, (yy - y0) * grid_step


def camera_fields(fit: CameraFit, xc: np.ndarray, yc: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Parasitic displacement fields for the *enabled* terms stored in ``fit``."""
    en = fit.enabled
    shift = en.get("shift_rot", True)
    zscale = en.get("zscale", True)
    tilt = en.get("tilt", True)
    u = np.zeros_like(xc)
    v = np.zeros_like(xc)
    if shift:
        u = u + fit.u0 - fit.theta * yc
        v = v + fit.v0 + fit.theta * xc
    if zscale:
        u = u + (fit.c0x if fit.known_load else fit.c0) * xc
        v = v + (fit.c0y if fit.known_load else fit.c0) * yc
    if tilt:
        u = u + fit.cx * xc ** 2 + fit.cy * xc * yc
        v = v + fit.cx * xc * yc + fit.cy * yc ** 2
    return u, v


def fit_camera_motion(U: np.ndarray, V: np.ndarray, roi: np.ndarray, grid_step: float,
                      nu: float, p_top: float, p_bot: float,
                      shift_rot: bool = True, zscale: bool = True, tilt: bool = True,
                      eps_theo: float | None = None
                      ) -> tuple[CameraFit, float, float]:
    """Stacked least-squares fit of eps0 and the enabled parasitic terms in the bands.

    Model (x, y centered, scaled by grid_step):
        U = -nu*eps0*x + [u0 - theta*y] + [c0*x] + [cx*x^2 + cy*x*y]
        V =     eps0*y + [v0 + theta*x] + [c0*y] + [cx*x*y + cy*y^2]
    Only the enabled bracketed groups enter the fit (disabled groups are zero).

    Known-load mode (``eps_theo`` given): eps0 = eps_theo is fixed, U_mech/V_mech are
    subtracted from the data, and c0 splits into c0x (on U) and c0y (on V).
    """
    top, bot, _, (top_edge, bot_edge) = far_field_bands(roi, p_top, p_bot)
    bands = (top | bot) & np.isfinite(U) & np.isfinite(V)
    n = int(bands.sum())
    if n < 10:
        raise CorrectionError(
            f"Far-field bands contain only {n} valid points; increase the band percentages.")
    xc, yc = centered_coords(roi, grid_step)
    x, y = xc[bands], yc[bands]
    zero, one = np.zeros_like(x), np.ones_like(x)

    known = eps_theo is not None
    names, cols_u, cols_v = [], [], []
    if not known:
        names, cols_u, cols_v = ["eps0"], [-nu * x], [y]
    if shift_rot:
        names += ["u0", "v0", "theta"]
        cols_u += [one, zero, -y]
        cols_v += [zero, one, x]
    if zscale and known:
        names += ["c0x", "c0y"]
        cols_u += [x, zero]
        cols_v += [zero, y]
    elif zscale:
        names += ["c0"]
        cols_u += [x]
        cols_v += [y]
    if tilt:
        names += ["cx", "cy"]
        cols_u += [x ** 2, x * y]
        cols_v += [x * y, y ** 2]

    b = np.concatenate([U[bands], V[bands]])
    if known:
        b = b - np.concatenate([-nu * eps_theo * x, eps_theo * y])
    if names:
        A = np.column_stack([np.concatenate([cu, cv]) for cu, cv in zip(cols_u, cols_v)])
        # Column scaling (x^2 columns are many orders larger than the constant ones).
        scale = np.linalg.norm(A, axis=0)
        scale[scale == 0] = 1.0
        sol, *_ = np.linalg.lstsq(A / scale, b, rcond=None)
        sol = sol / scale
        rms = float(np.sqrt(np.mean((A @ sol - b) ** 2)))
    else:
        sol, rms = np.zeros(0), float(np.sqrt(np.mean(b ** 2)))
    p = dict(zip(names, sol))

    fit = CameraFit(
        eps0=eps_theo if known else p["eps0"], u0=p.get("u0", 0.0), v0=p.get("v0", 0.0),
        theta=p.get("theta", 0.0), c0=p.get("c0", 0.0), c0x=p.get("c0x", 0.0),
        c0y=p.get("c0y", 0.0), known_load=known,
        eps_theo=eps_theo if known else float("nan"), cx=p.get("cx", 0.0),
        cy=p.get("cy", 0.0), n_points=n, rms_residual=rms,
        enabled={"shift_rot": shift_rot, "zscale": zscale, "tilt": tilt},
    )
    return fit, top_edge, bot_edge


def correct_displacements(U: np.ndarray, V: np.ndarray, roi: np.ndarray, grid_step: float,
                          sigma: float = 1.5, nu: float = 0.30, p_top: float = 15.0,
                          p_bot: float = 15.0, shift_rot: bool = True, zscale: bool = True,
                          tilt: bool = True, eps_theo: float | None = None
                          ) -> CorrectionResult:
    """Smooth U, V inside the ROI, fit far-field camera motion, subtract it."""
    roi = np.asarray(roi, dtype=bool) & np.isfinite(U) & np.isfinite(V)
    Us = smooth_masked(U, roi, sigma)
    Vs = smooth_masked(V, roi, sigma)
    fit, top_edge, bot_edge = fit_camera_motion(
        Us, Vs, roi, grid_step, nu, p_top, p_bot, shift_rot, zscale, tilt, eps_theo)
    xc, yc = centered_coords(roi, grid_step)
    Uc, Vc = camera_fields(fit, xc, yc)
    Uc = np.where(roi, Uc, np.nan)
    Vc = np.where(roi, Vc, np.nan)
    return CorrectionResult(Us, Vs, Us - Uc, Vs - Vc, Uc, Vc, fit, top_edge, bot_edge)

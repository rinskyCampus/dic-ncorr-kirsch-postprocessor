"""Stage 2 processing pipeline: smoothing -> camera compensation -> strains; export."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .displacement_correction import (
    CorrectionResult, correct_displacements, far_field_bands,
)
from .mat_loader import NcorrData, NcorrFrame
from .strain_calc import compute_strains


@dataclass
class Params:
    sigma: float = 1.5
    nu: float = 0.33
    p_top: float = 15.0
    p_bot: float = 15.0
    strain_radius: int = 15
    shift_rot: bool = True
    zscale: bool = True
    tilt: bool = True
    known_load: bool = True
    force_N: float = 8000.0
    E_GPa: float = 68.9
    width_mm: float = 48.0
    thickness_mm: float = 4.0

    @property
    def eps_theo(self) -> float:
        return self.force_N / (self.E_GPa * 1000.0 * self.width_mm * self.thickness_mm)


@dataclass
class Processed:
    params: Params
    roi: np.ndarray
    correction: CorrectionResult
    exx: np.ndarray
    eyy: np.ndarray
    exy: np.ndarray

    @property
    def U(self) -> np.ndarray:
        return self.correction.U_clean

    @property
    def V(self) -> np.ndarray:
        return self.correction.V_clean


def correct_frame(data: NcorrData, frame: NcorrFrame, params: Params) -> CorrectionResult:
    """Smoothing + camera-motion compensation (independent of the strain radius)."""
    return correct_displacements(
        frame.U, frame.V, frame.roi, data.grid_step, sigma=params.sigma, nu=params.nu,
        p_top=params.p_top, p_bot=params.p_bot, shift_rot=params.shift_rot,
        zscale=params.zscale, tilt=params.tilt,
        eps_theo=params.eps_theo if params.known_load else None)


def process_frame(data: NcorrData, frame: NcorrFrame, params: Params) -> Processed:
    step = data.grid_step
    corr = correct_frame(data, frame, params)
    s = compute_strains(corr.U_clean, corr.V_clean, frame.roi, params.strain_radius, step)
    return Processed(params, frame.roi, corr, s["exx"], s["eyy"], s["exy"])


def verify_against_ncorr(data: NcorrData, frame: NcorrFrame,
                         radius: int | None = None) -> dict[str, dict[str, float]]:
    """sigma = 0, all camera corrections off: compare recomputed vs Ncorr strains."""
    if frame.exx is None:
        raise ValueError("This file contains no Ncorr strains to compare against.")
    radius = radius if radius is not None else (data.strain_radius or 15)
    p = Params(sigma=0.0, strain_radius=radius, shift_rot=False, zscale=False, tilt=False,
               known_load=False)
    res = process_frame(data, frame, p)
    out = {}
    for k in ("exx", "eyy", "exy"):
        a, b = getattr(res, k), getattr(frame, k)
        m = np.isfinite(a) & np.isfinite(b)
        d = (a - b)[m]
        out[k] = {
            "n": int(m.sum()),
            "n_ncorr": int(np.isfinite(b).sum()),
            "rms_diff": float(np.sqrt(np.mean(d ** 2))),
            "max_abs_diff": float(np.abs(d).max()),
            "ncorr_std": float(b[m].std()),
            "rel_rms": float(np.sqrt(np.mean(d ** 2)) / b[m].std()),
            "corr": float(np.corrcoef(a[m], b[m])[0, 1]),
        }
    return out


# --------------------------------------------------------------------------- #
# Kirsch profile (Eyy / Eyy_nom along theta = 90 deg through the hole centre)
# --------------------------------------------------------------------------- #
RHO_MAX = 4.0          # largest r/a used for the profile / error metrics
RHO_STEP = 0.05
NEAR_EDGE_MAX = 1.35   # near-edge window: 1.0 <= r/a <= 1.35


@dataclass
class HoleInfo:
    cx: float          # hole centre, column index (grid units)
    cy: float          # hole centre, row index (grid units)
    a: float           # hole radius (grid units)
    kind: str          # 'enclosed', 'edge-left' or 'edge-right'


@dataclass
class ProfileResult:
    strain_radius: int
    eyy_nom: float
    rho: np.ndarray        # r/a samples
    ratio: np.ndarray      # Eyy / Eyy_nom (NaN where not available)
    k_near: float          # mean of the 3 highest ratios with 1.0 <= r/a <= 1.35
    k_peak: float          # maximum of the profile
    rmse: float            # vs Kirsch formula (3)
    mae: float
    n_points: int


def kirsch_ratio(rho: np.ndarray) -> np.ndarray:
    """Kirsch formula (3) at theta = 90 deg: 1 + 0.5 (a/r)^2 + 1.5 (a/r)^4, r/a >= 1."""
    rho = np.asarray(rho, dtype=float)
    return 1.0 + 0.5 / rho ** 2 + 1.5 / rho ** 4


def _fit_circle(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Algebraic (Kasa) least-squares circle fit -> (cx, cy, radius)."""
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(cx), float(cy), float(np.sqrt(max(c + cx ** 2 + cy ** 2, 0.0)))


def _robust_line(rows: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Straight-edge baseline of the specimen side, ignoring notch outliers."""
    keep = np.ones(rows.size, dtype=bool)
    coef = np.polyfit(rows, edge, 1)
    for _ in range(5):
        res = edge - np.polyval(coef, rows)
        thr = max(2.0, 3.0 * float(np.median(np.abs(res[keep]))))
        new_keep = np.abs(res) <= thr
        if new_keep.sum() < 10 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
        coef = np.polyfit(rows[keep], edge[keep], 1)
    return np.polyval(coef, rows)


def detect_hole(roi: np.ndarray, min_area: float = 20.0) -> HoleInfo:
    """Locate the hole from the ROI: an enclosed hole or a notch in the left/right edge."""
    roi = np.asarray(roi, dtype=bool)
    cands: list[tuple[float, HoleInfo]] = []

    holes = ndi.binary_fill_holes(roi) & ~roi
    lab, n = ndi.label(holes)
    if n:
        sizes = np.asarray(ndi.sum(holes, lab, range(1, n + 1)))
        k = int(np.argmax(sizes))
        m = lab == k + 1
        rr, cc = np.nonzero(m)
        cands.append((float(sizes[k]),
                      HoleInfo(float(cc.mean()), float(rr.mean()),
                               float(np.sqrt(sizes[k] / np.pi)), "enclosed")))

    rows = np.nonzero(roi.any(axis=1))[0]
    if rows.size >= 10:
        sub = roi[rows]
        left = np.argmax(sub, axis=1).astype(float)
        right = (roi.shape[1] - 1 - np.argmax(sub[:, ::-1], axis=1)).astype(float)
        for side, edge in (("left", left), ("right", right)):
            base = _robust_line(rows.astype(float), edge)
            depth = (edge - base) if side == "left" else (base - edge)
            runs, nr = ndi.label(depth > 2.0)
            if not nr:
                continue
            sizes = np.asarray(ndi.sum(np.ones_like(depth), runs, range(1, nr + 1)))
            sel = runs == int(np.argmax(sizes)) + 1
            area = float(depth[sel].sum())
            if sel.sum() < 6 or area < min_area:
                continue
            # Boundary lies half a grid cell outside the first valid pixel.
            x = edge[sel] + (0.5 if side == "right" else -0.5)
            cx, cy, a = _fit_circle(x, rows[sel].astype(float))
            if a > 0:
                cands.append((area, HoleInfo(cx, cy, a, f"edge-{side}")))

    if not cands:
        raise ValueError("No hole or edge notch found in the ROI.")
    return max(cands, key=lambda c: c[0])[1]


def _sample_line(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """NaN-aware bilinear sampling (normalized interpolation of the valid neighbours)."""
    valid = np.isfinite(arr)
    coords = np.vstack([ys, xs])
    num = ndi.map_coordinates(np.where(valid, arr, 0.0), coords, order=1, mode="constant")
    den = ndi.map_coordinates(valid.astype(float), coords, order=1, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return np.where(den >= 0.5, out, np.nan)


def profile_samples(eyy: np.ndarray, hole: HoleInfo, rho: np.ndarray) -> np.ndarray:
    """Eyy along the horizontal line through the hole centre (theta = 90 deg)."""
    r = rho * hole.a
    ys = np.full_like(r, hole.cy)
    dirs = {"edge-right": (-1.0,), "edge-left": (1.0,), "enclosed": (-1.0, 1.0)}[hole.kind]
    cols = np.vstack([_sample_line(eyy, hole.cx + d * r, ys) for d in dirs])
    with np.errstate(all="ignore"):
        return np.nanmean(cols, axis=0) if len(dirs) > 1 else cols[0]


def nominal_strain(eyy: np.ndarray, roi: np.ndarray, p_top: float, p_bot: float) -> float:
    """Eyy_nom: mean recomputed Eyy over the top and bottom far-field bands."""
    top, bot, _, _ = far_field_bands(roi, p_top, p_bot)
    v = eyy[(top | bot) & np.isfinite(eyy)]
    return float(v.mean()) if v.size else float("nan")


def compute_kirsch_profile(data: NcorrData, frame: NcorrFrame, corr: CorrectionResult,
                           hole: HoleInfo, params: Params, radius: int) -> ProfileResult:
    """Eyy profile (for one strain radius) normalized by Eyy_nom, with Kirsch metrics."""
    s = compute_strains(corr.U_clean, corr.V_clean, frame.roi, int(radius), data.grid_step)
    eyy = s["eyy"]
    nom = nominal_strain(eyy, frame.roi, params.p_top, params.p_bot)
    rho = np.arange(1.0, RHO_MAX + 1e-9, RHO_STEP)
    if not np.isfinite(nom) or abs(nom) < 1e-12:
        ratio = np.full_like(rho, np.nan)
    else:
        ratio = profile_samples(eyy, hole, rho) / nom
    ok = np.isfinite(ratio)
    n = int(ok.sum())
    if n == 0:
        return ProfileResult(int(radius), nom, rho, ratio, *(float("nan"),) * 4, 0)
    near = ratio[ok & (rho <= NEAR_EDGE_MAX)]
    k_near = float(np.sort(near)[-3:].mean()) if near.size else float("nan")
    err = ratio[ok] - kirsch_ratio(rho[ok])
    return ProfileResult(int(radius), nom, rho, ratio, k_near, float(ratio[ok].max()),
                         float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err))), n)


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def _export_dict(data: NcorrData, frame: NcorrFrame, res: Processed) -> dict[str, np.ndarray]:
    fit = res.correction.fit
    d = {
        "U_corrected": res.U, "V_corrected": res.V,
        "Exx_corrected": res.exx, "Eyy_corrected": res.eyy, "Exy_corrected": res.exy,
        "U_smoothed": res.correction.U_smooth, "V_smoothed": res.correction.V_smooth,
        "U_cam": res.correction.U_cam, "V_cam": res.correction.V_cam,
        "U_raw": frame.U, "V_raw": frame.V,
        "roi": res.roi.astype(np.uint8),
        "grid_step": np.array(data.grid_step),
        "units": np.array(data.units),
        "ncorr_strain_radius": np.array(-1 if data.strain_radius is None else data.strain_radius),
    }
    for k in ("exx", "eyy", "exy"):
        v = getattr(frame, k)
        if v is not None:
            d[f"{k.capitalize()}_raw_ncorr"] = v
    for k, v in asdict(res.params).items():
        d[f"param_{k}"] = np.array(v)
    for k in ("eps0", "u0", "v0", "theta", "c0", "c0x", "c0y", "eps_theo", "cx", "cy"):
        d[f"fit_{k}"] = np.array(getattr(fit, k))
    return d


def export_results(path: str | Path, data: NcorrData, frame: NcorrFrame,
                   res: Processed) -> list[Path]:
    """Export by extension: .npz, .mat, or .csv (one matrix CSV per corrected quantity)."""
    path = Path(path)
    d = _export_dict(data, frame, res)
    ext = path.suffix.lower()
    if ext == ".npz":
        np.savez_compressed(path, **d)
        return [path]
    if ext == ".mat":
        from scipy.io import savemat
        savemat(str(path), {k: np.asarray(v) for k, v in d.items()}, do_compression=True)
        return [path]
    if ext == ".csv":
        written = []
        for key in ("U_corrected", "V_corrected", "Exx_corrected", "Eyy_corrected",
                    "Exy_corrected"):
            p = path.with_name(f"{path.stem}_{key.split('_')[0]}{path.suffix}")
            np.savetxt(p, d[key], delimiter=",", fmt="%.10g")  # NaN outside ROI
            written.append(p)
        return written
    raise ValueError(f"Unsupported export format '{ext}'.")

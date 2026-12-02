"""Loader for Ncorr v1.2.2 ``File -> Save Data`` .mat files.

Supports MATLAB v7 (``scipy.io.loadmat``) and v7.3 / HDF5 (``h5py``) files.
All 2D arrays are returned in MATLAB / image layout ``(height, width)`` with
NaN outside the valid ROI.

Ncorr stores the ROI as an opaque ``ncorr_class_roi`` MCOS object that cannot be
read from Python. Ncorr zero-fills the formatted plot arrays outside the ROI, so
the mask is derived from the data itself (non-zero ``U``/``V``, or the explicit
numeric ROI array when one is present and matches the grid).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT_NAMES = ("data_dic_save", "data_dic")


class NcorrLoadError(Exception):
    """Raised with a user-friendly message when a file cannot be loaded."""


@dataclass
class NcorrFrame:
    U: np.ndarray
    V: np.ndarray
    roi: np.ndarray  # bool
    exx: Optional[np.ndarray] = None
    eyy: Optional[np.ndarray] = None
    exy: Optional[np.ndarray] = None
    strain_roi: Optional[np.ndarray] = None  # bool


@dataclass
class NcorrData:
    path: Path
    mat_version: str
    root_name: str
    spacing: int
    subset_radius: int
    pixtounits: float
    units: str
    strain_radius: Optional[int]
    frames: list[NcorrFrame] = field(default_factory=list)

    @property
    def grid_step(self) -> float:
        """Grid spacing in the same units as U and V: (spacing + 1) * pixtounits."""
        return (self.spacing + 1) * self.pixtounits

    @property
    def shape(self) -> tuple[int, int]:
        return self.frames[0].U.shape

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    @property
    def has_strains(self) -> bool:
        return any(f.exx is not None for f in self.frames)


_EXPORT_HINT = (
    "In Ncorr use File -> Save Data (not Save Session / saving 'handles_ncorr') "
    "and open the resulting .mat file here."
)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _mask_from_data(*arrays: np.ndarray) -> np.ndarray:
    finite = np.ones(arrays[0].shape, dtype=bool)
    nonzero = np.zeros(arrays[0].shape, dtype=bool)
    for a in arrays:
        finite &= np.isfinite(a)
        nonzero |= a != 0
    return finite & nonzero


def _numeric_roi(candidate: Any, shape: tuple[int, int]) -> Optional[np.ndarray]:
    """Return candidate as a bool mask if it is a plain 2D array matching shape."""
    if isinstance(candidate, np.ndarray) and candidate.ndim == 2:
        if candidate.dtype.kind in "biuf" and candidate.shape == shape:
            return candidate.astype(bool)
    return None


def _build_frame(
    u: np.ndarray,
    v: np.ndarray,
    roi_candidate: Any,
    exx: Optional[np.ndarray],
    eyy: Optional[np.ndarray],
    exy: Optional[np.ndarray],
    strain_roi_candidate: Any,
) -> NcorrFrame:
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    if u.shape != v.shape:
        raise NcorrLoadError(f"U and V shapes differ: {u.shape} vs {v.shape}.")
    roi = _numeric_roi(roi_candidate, u.shape)
    if roi is None:
        roi = _mask_from_data(u, v)
    roi &= np.isfinite(u) & np.isfinite(v)
    U = np.where(roi, u, np.nan)
    V = np.where(roi, v, np.nan)

    frame = NcorrFrame(U=U, V=V, roi=roi)
    if exx is not None and eyy is not None and exy is not None:
        exx, eyy, exy = (np.asarray(a, dtype=float) for a in (exx, eyy, exy))
        if exx.shape == u.shape:
            sroi = _numeric_roi(strain_roi_candidate, exx.shape)
            if sroi is None:
                sroi = _mask_from_data(exx, eyy, exy)
            sroi &= np.isfinite(exx) & np.isfinite(eyy) & np.isfinite(exy)
            frame.exx = np.where(sroi, exx, np.nan)
            frame.eyy = np.where(sroi, eyy, np.nan)
            frame.exy = np.where(sroi, exy, np.nan)
            frame.strain_roi = sroi
    return frame


def _scalar(x: Any, default: Any = None) -> Any:
    if x is None:
        return default
    arr = np.asarray(x)
    if arr.size == 0:
        return default
    return arr.ravel()[0]


# --------------------------------------------------------------------------- #
# v7.3 (HDF5)
# --------------------------------------------------------------------------- #
def _load_v73(path: Path) -> NcorrData:
    import h5py

    try:
        f = h5py.File(path, "r")
    except OSError as exc:
        raise NcorrLoadError(f"Cannot open '{path.name}' as a MATLAB v7.3 file: {exc}") from exc

    with f:
        root_name = next((n for n in ROOT_NAMES if n in f), None)
        if root_name is None:
            _raise_no_root(list(f.keys()))
        root = f[root_name]
        if not isinstance(root, h5py.Group):
            _raise_no_root(list(f.keys()))

        def n_items(group: Any, name: str) -> int:
            ds = group[name]
            if h5py.check_dtype(ref=ds.dtype) is not None:
                return int(ds.size)
            return 1

        def get(group: Any, name: str, idx: int) -> Any:
            """Read field `name` for frame `idx`; None if missing/empty."""
            if name not in group:
                return None
            ds = group[name]
            if h5py.check_dtype(ref=ds.dtype) is not None:
                refs = ds[()].ravel()
                if idx >= refs.size:
                    return None
                ds = f[refs[idx]]
            elif idx > 0:
                return None
            arr = ds[()]
            if isinstance(arr, np.ndarray) and arr.ndim == 2:
                if arr.size <= 2:  # MATLAB empty placeholder
                    return None
                return arr.T  # HDF5 stores MATLAB arrays transposed
            return arr

        def get_str(group: Any, name: str, default: str) -> str:
            if name not in group:
                return default
            arr = np.asarray(group[name][()]).ravel()
            try:
                return "".join(chr(int(c)) for c in arr) or default
            except (TypeError, ValueError):
                return default

        for req in ("displacements", "dispinfo"):
            if req not in root:
                raise NcorrLoadError(
                    f"'{root_name}' has no '{req}' field. " + _EXPORT_HINT
                )

        disp, info = root["displacements"], root["dispinfo"]
        spacing = int(_scalar(info["spacing"][()], 0))
        subset_radius = int(_scalar(info["radius"][()], 0))
        pixtounits = float(_scalar(info["pixtounits"][()], 1.0))
        units = get_str(info, "units", "pixels")

        strain_radius = None
        if "straininfo" in root and "radius" in root["straininfo"]:
            strain_radius = int(_scalar(root["straininfo"]["radius"][()], 0))

        has_strains = "strains" in root
        n = n_items(disp, "plot_u_ref_formatted")
        frames = []
        for i in range(n):
            u = get(disp, "plot_u_ref_formatted", i)
            v = get(disp, "plot_v_ref_formatted", i)
            if u is None or v is None:
                continue
            exx = eyy = exy = sroi = None
            if has_strains:
                s = root["strains"]
                exx = get(s, "plot_exx_ref_formatted", i)
                eyy = get(s, "plot_eyy_ref_formatted", i)
                exy = get(s, "plot_exy_ref_formatted", i)
                sroi = get(s, "roi_ref_formatted", i)
            frames.append(
                _build_frame(u, v, get(disp, "roi_ref_formatted", i), exx, eyy, exy, sroi)
            )

    return _finish(path, "v7.3 (HDF5)", root_name, spacing, subset_radius,
                   pixtounits, units, strain_radius, frames)


# --------------------------------------------------------------------------- #
# v7 and older (scipy)
# --------------------------------------------------------------------------- #
def _load_v7(path: Path) -> NcorrData:
    from scipy.io import loadmat

    try:
        mat = loadmat(str(path), simplify_cells=True)
    except Exception as exc:  # scipy raises several types for corrupt/unsupported files
        raise NcorrLoadError(f"Cannot read '{path.name}' as a MATLAB file: {exc}") from exc

    root_name = next((n for n in ROOT_NAMES if n in mat), None)
    if root_name is None:
        _raise_no_root([k for k in mat if not k.startswith("__")])
    root = mat[root_name]
    if not isinstance(root, dict):
        raise NcorrLoadError(f"'{root_name}' is not a struct. " + _EXPORT_HINT)

    def as_list(x: Any) -> list:
        if x is None:
            return []
        if isinstance(x, dict):
            return [x]
        return list(np.asarray(x, dtype=object).ravel())

    for req in ("displacements", "dispinfo"):
        if req not in root:
            raise NcorrLoadError(f"'{root_name}' has no '{req}' field. " + _EXPORT_HINT)

    info = root["dispinfo"]
    if not isinstance(info, dict):
        info = as_list(info)[0]
    spacing = int(_scalar(info.get("spacing"), 0))
    subset_radius = int(_scalar(info.get("radius"), 0))
    pixtounits = float(_scalar(info.get("pixtounits"), 1.0))
    units = str(info.get("units", "pixels")) or "pixels"

    strain_radius = None
    si = root.get("straininfo")
    if isinstance(si, dict) and "radius" in si:
        strain_radius = int(_scalar(si["radius"], 0))

    disps = as_list(root["displacements"])
    strains = as_list(root.get("strains"))
    frames = []
    for i, d in enumerate(disps):
        u, v = d.get("plot_u_ref_formatted"), d.get("plot_v_ref_formatted")
        if u is None or v is None or np.size(u) <= 1:
            continue
        s = strains[i] if i < len(strains) else {}
        frames.append(
            _build_frame(
                u, v, d.get("roi_ref_formatted"),
                s.get("plot_exx_ref_formatted"),
                s.get("plot_eyy_ref_formatted"),
                s.get("plot_exy_ref_formatted"),
                s.get("roi_ref_formatted"),
            )
        )

    return _finish(path, "v7 or older", root_name, spacing, subset_radius,
                   pixtounits, units, strain_radius, frames)


# --------------------------------------------------------------------------- #
def _raise_no_root(keys: list[str]) -> None:
    keys = [k for k in keys if not k.startswith("#")]
    if "handles_ncorr" in keys:
        raise NcorrLoadError(
            "This file contains only 'handles_ncorr', an Ncorr MATLAB class object "
            "that cannot be read from Python.\n\n" + _EXPORT_HINT
        )
    raise NcorrLoadError(
        "Neither 'data_dic_save' nor 'data_dic' was found in the file "
        f"(top-level variables: {keys or 'none'}).\n\n" + _EXPORT_HINT
    )


def _finish(path, version, root_name, spacing, subset_radius, pixtounits,
            units, strain_radius, frames) -> NcorrData:
    if not frames:
        raise NcorrLoadError(
            f"'{root_name}' contains no displacement frames "
            "(was DIC analysis completed before saving?)."
        )
    return NcorrData(
        path=path, mat_version=version, root_name=root_name, spacing=spacing,
        subset_radius=subset_radius, pixtounits=pixtounits, units=units,
        strain_radius=strain_radius, frames=frames,
    )


def load_ncorr_mat(path: str | Path) -> NcorrData:
    """Load an Ncorr ``File -> Save Data`` .mat file."""
    path = Path(path)
    if not path.is_file():
        raise NcorrLoadError(f"File not found: {path}")
    with open(path, "rb") as fh:
        header = fh.read(128)
    if header.startswith(b"MATLAB 7.3"):
        return _load_v73(path)
    if header.startswith(b"MATLAB"):
        return _load_v7(path)
    raise NcorrLoadError(f"'{path.name}' is not a MATLAB .mat file.")

# Project Specification: 2D-DIC Displacement Post-Processor & Camera Motion Compensator

## 1. Goal & Context
Build a standalone Windows desktop GUI application in Python (packageable into a single `.exe` via PyInstaller later) to post-process 2D Digital Image Correlation (DIC) results exported from MATLAB **Ncorr v1.2.2** via `File -> Save Data`.

**Physical problem:** We test a flat tensile specimen with a central circular hole (Kirsch problem) under small elastic uniaxial tension along the vertical Y-axis. Because real elastic strains are very small (~1e-4 to 1e-3), subpixel interpolation waves and slight out-of-plane specimen/camera motion (translation along Z, perspective tilt, small in-plane rotation) severely distort the resulting strain maps (`Exx`, `Eyy`, `Exy`).

**Core pipeline (no manual point picking on raw images):**
1. Load Ncorr `.mat` files exported via `File -> Save Data` (root struct `data_dic_save`).
2. Pre-process and clean the subpixel displacement fields (`U`, `V`) directly:
   - Apply ROI-aware spatial smoothing to suppress subpixel interpolation ripples ("S-curve" / pixel-locking).
   - Estimate and subtract parasitic rigid-body and out-of-plane camera motion using the uniaxial far-field regions (top and bottom bands away from the central hole) and the material's Poisson's ratio `nu`.
3. Recompute clean Green-Lagrangian strain fields (`Exx`, `Eyy`, `Exy`) from the corrected `(U_clean, V_clean)` fields using Ncorr's local least-squares plane-fit method.
4. Provide an interactive GUI comparing raw vs. corrected displacement and strain maps, plus data export.

---

## 2. Tech Stack & Project Structure
- **Language:** Python 3.10+
- **GUI Framework:** `PySide6` (or `PyQt6`) with embedded `matplotlib` canvases (interactive zoom/pan, dynamic colorbar bounds, live cursor value readout).
- **Scientific Libraries:** `numpy`, `scipy`, `h5py` (to support both MATLAB v7 via `scipy.io.loadmat` and v7.3 HDF5 `.mat` files).
- **Folder layout:**
  - `data/` — input Ncorr `.mat` files (inspect any `.mat` file here first to verify exact MATLAB version, struct nesting, and array shapes/types).
  - `docs/` — reference manuals (do not read large PDFs unless strictly needed).
  - `src/` — modular Python source code (`mat_loader.py`, `displacement_correction.py`, `strain_calc.py`, `gui_main.py`).
  - `main.py` — application entry point.

---

## 3. Ncorr `.mat` File Structure Reference (`File -> Save Data`)
Ncorr's `File -> Save Data` exports three top-level structs: `data_dic_save`, `reference_save`, and `current_save`.
- **Root struct detection:** Look primarily for `data_dic_save` at the root of the `.mat` file (with a fallback to `data_dic` if present). If the file contains only an unreadable MATLAB class object such as `handles_ncorr`, raise a clear, user-friendly error message telling the user to export via `File -> Save Data` in Ncorr.
- Inside `data_dic_save`:
  - `displacements` (struct or 1D struct array, one element per current frame):
    - `plot_u_ref_formatted`: 2D float array of horizontal displacements `U` (Lagrangian, WRT reference).
    - `plot_v_ref_formatted`: 2D float array of vertical displacements `V` (Lagrangian, WRT reference).
    - `roi_ref_formatted`: 2D boolean/numeric mask of valid ROI points (`0` or `False` outside ROI / inside hole).
  - `dispinfo` (1x1 struct):
    - `spacing`: integer subset spacing `s`.
    - `radius`: integer subset radius.
    - `pixtounits`: float conversion factor (`units/pixel`; equals `1.0` when units are `'pixels'`).
    - `units`: string (e.g., `'pixels'` or `'mm'`).
    - **Crucial grid step formula:** Ncorr's formatted plot grid is downsampled by `(spacing + 1)` relative to raw image pixels. Therefore, the grid spacing in the same units as `U` and `V` is:
      `grid_step = (spacing + 1) * pixtounits`
      Using `grid_step` for spatial coordinates guarantees that all computed strains (`dU/dx`, `dV/dy`, etc.) are strictly dimensionless regardless of whether Ncorr used pixels or mm.
  - `strains` (struct or 1D struct array, one element per current frame — handle gracefully if absent):
    - `plot_exx_ref_formatted`, `plot_eyy_ref_formatted`, `plot_exy_ref_formatted`: Ncorr's original Green-Lagrangian strain maps.
    - `roi_ref_formatted`: valid strain mask.
  - `straininfo` (1x1 struct):
    - `radius`: integer `Strain Radius` (in grid steps).

*(Implementation notes: Handle both single-frame structs and multi-frame struct arrays gracefully, allowing frame selection if multiple frames exist. Note that in HDF5/v7.3 `.mat` files MATLAB arrays are stored transposed relative to NumPy, so verify orientation against `reference_save` or standard `(height, width)` layout during inspection. Mask out all pixels where `roi_ref_formatted == 0` as `NaN` for display and computation.)*

---

## 4. Mathematical Pipeline (for Stage 2)

### Step A: ROI-Masked Displacement Smoothing
- Smooth `U` and `V` *strictly inside* the valid ROI mask using normalized convolution (Gaussian filter where invalid `NaN` pixels outside the specimen or inside the hole have zero weight and do not bleed across boundaries).
- Expose Gaussian `sigma` (in grid steps, range `0.0` to `5.0`, default `1.5`) as a live GUI parameter.

### Step B: Far-Field Camera Motion & Tilt Compensation on `(U, V)`
- Automatically select two "quiet" uniaxial far-field bands within the bounding box of the valid ROI:
  - Top band: top `p_top%` of valid ROI height (default `15%`, adjustable via slider/spinbox and visualized as dashed horizontal overlay lines on the map).
  - Bottom band: bottom `p_bot%` of valid ROI height (default `15%`).
- Let `(x_c, y_c)` be centered coordinates relative to the ROI centroid, scaled by `grid_step = (spacing + 1) * pixtounits`:
  - `x_c = (x - x_0) * grid_step`
  - `y_c = (y - y_0) * grid_step`
- In the uniaxial far-field under Y-axis tension with user-supplied Poisson's ratio `nu` (default `0.30`):
  - True mechanical displacement:
    - `U_mech(x_c, y_c) = -nu * eps_0 * x_c`
    - `V_mech(x_c, y_c) =  eps_0 * y_c`
  - Parasitic rigid-body & out-of-plane perspective displacement:
    - `U_cam(x_c, y_c) = u_0 - theta * y_c + c_0 * x_c + c_x * x_c^2 + c_y * x_c * y_c`
    - `V_cam(x_c, y_c) = v_0 + theta * x_c + c_0 * y_c + c_x * x_c * y_c + c_y * y_c^2`
- Solve a single stacked linear least-squares system (`np.linalg.lstsq`) over all valid pixels in the top and bottom bands for `[eps_0, u_0, v_0, theta, c_0, c_x, c_y]`. (Because `nu != -1`, `eps_0` and out-of-plane magnification `c_0` are linearly independent.)
- Provide GUI checkboxes so the user can independently toggle correction components:
  - `[x]` Rigid-body shift (`u_0, v_0`) & in-plane rotation (`theta`)
  - `[x]` Out-of-plane Z-motion / magnification (`c_0`)
  - `[x]` Out-of-plane perspective tilt (`c_x, c_y`)
- Subtract only the enabled parasitic terms across the **entire** ROI:
  - `U_clean = U_smooth - U_cam`
  - `V_clean = V_smooth - V_cam`
- Display the fitted diagnostic parameters (`eps_0`, apparent strain `c_0`, tilt `c_x, c_y`, rotation `theta` in degrees) in a summary panel.

### Step C: Strain Re-computation (Ncorr Local Plane-Fit Method)
- For each valid pixel inside the ROI, gather valid neighbors within a circular disk of radius `R_strain` (user-adjustable integer slider, initialized from `straininfo.radius`).
- Fit local planes `U(x_c, y_c) = a_0 + u_x * x_c + u_y * y_c` and `V(x_c, y_c) = b_0 + v_x * x_c + v_y * y_c` via ordinary least squares (use a fast vectorized / `scipy.ndimage` / convolution-based normal-equation solver so updates complete in under 0.5 s).
- Compute finite Green-Lagrangian strains:
  - `E_xx = u_x + 0.5 * (u_x^2 + v_x^2)`
  - `E_yy = v_y + 0.5 * (u_y^2 + v_y^2)`
  - `E_xy = 0.5 * (u_y + v_x + u_x * u_y + v_x * v_y)`

---

## 5. Phased Execution Plan (Implement Strictly One Stage at a Time)

### Stage 1: `.mat` Loader & Raw Maps Viewer (Start Here)
1. Inspect the `.mat` file(s) present in `data/` using a quick Python command to verify MATLAB file version (v7 vs v7.3), exact fields inside `data_dic_save`, and array shapes/orientation.
2. Implement `src/mat_loader.py` to load `data_dic_save` (with fallback to `data_dic`), extracting `U`, `V`, `roi`, `spacing`, `pixtounits`, `units`, `strain_radius`, and original Ncorr strains (`Exx`, `Eyy`, `Exy`).
3. Build `src/gui_main.py` and `main.py` with:
   - "Open .mat File" button (auto-defaulting to `data/`) and metadata display (grid size, subset spacing, `pixtounits`, units, strain radius, frame selector if multi-frame).
   - Tabs or selector to view Raw Displacements (`U`, `V`) and Raw Ncorr Strains (`Exx`, `Eyy`, `Exy`) with `jet` colormap, Min/Max/Mean statistics, manual colorbar Lowerbound/Upperbound inputs, and live hover readout `(x, y, value)`.
4. **Stop after Stage 1**, run the app on the sample file in `data/`, and confirm it launches cleanly and displays the raw maps without errors.

### Stage 2: Displacement Cleaning, Camera Compensation & Strain Comparison
1. Implement `src/displacement_correction.py` (ROI-masked Gaussian smoothing + far-field least-squares fit for `U_cam, V_cam`) and `src/strain_calc.py` (fast vectorized circular plane-fit + Green-Lagrangian strains).
2. Add a verification check: when smoothing `sigma = 0` and all camera corrections are unchecked, recomputed strains at Ncorr's original `Strain Radius` should closely match Ncorr's raw `Exx`, `Eyy`, `Exy`.
3. Add the left control panel to the GUI:
   - Material Poisson's ratio `nu` input (default `0.30`).
   - Top & bottom far-field band percentage controls (with dashed overlay lines on the maps).
   - Gaussian smoothing `sigma` and `Strain Radius` controls.
   - Checkboxes for Shift/Rotation, Out-of-plane Z-scale (`c_0`), and Out-of-plane Tilt (`c_x, c_y`).
   - "Recalculate" button + diagnostics readout (`eps_0`, apparent strain `c_0`, rotation `theta` in deg).
4. Add **Side-by-Side Comparison View** ("Raw Ncorr" vs. "Corrected") with synchronized colorbars for `U`, `V`, `Exx`, `Eyy`, `Exy`, plus export of corrected matrices to `.csv` and `.npz`/`.mat`.

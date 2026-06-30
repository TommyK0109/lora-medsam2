"""
ruler_detection_new.py — pixel-to-mm scale via column projection + peak finding.

Pipeline
--------
1. Crop ruler strip  — scan bottom rows for a light horizontal band.
2. Tick zone         — use only the top fraction of the strip.
3. Column projection — per-column minimum → 1D signal; dark ticks become peaks.
4. Peak finding      — scipy find_peaks with distance constraint prevents
                       double-counting a single tick regardless of blob splits.
5. FFT cross-check   — dominant frequency must agree with peak spacing.
6. Scale             — median gap = 0.5 cm = 5 mm → mm_per_px.
"""

import cv2
import numpy as np
from scipy.signal import find_peaks

# ── tuneable constants ────────────────────────────────────────────────────────

_SEARCH_BOTTOM_FRAC = 0.25   # fraction of image height to search for ruler
_TICK_ZONE_FRAC     = 0.50   # use top N% of ruler strip (ticks above number labels)

_LIGHT_SAT_MAX  = 80         # HSV saturation upper bound for "light" pixels
_LIGHT_VAL_MIN  = 130        # HSV value lower bound for "light" pixels
_ROW_LIGHT_FRAC = 0.25       # fraction of row pixels that must be light

_MIN_TICKS      = 4          # minimum accepted ticks to trust the result
_SPACING_MIN_PX = 8          # sanity lower bound on tick gap (pixels)
_SPACING_MAX_PX = 200        # sanity upper bound on tick gap (pixels)

_PROMINENCE_MIN = 20         # minimum peak prominence on 0–255 inverted scale
_FFT_AGREE_TOL  = 0.20       # projection and FFT must agree within 20%


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def detect_scale(img_rgb: np.ndarray) -> tuple[float | None, dict]:
    """
    Detect physical scale from the ruler embedded in the image.

    Returns
    -------
    mm_per_px : float | None
    info      : dict — n_ticks, spacing_px, spacing_fft, method, error
    """
    info: dict = {"n_ticks": 0, "spacing_px": None, "spacing_fft": None,
                  "mm_per_px": None}

    strip, strip_y0 = _crop_ruler_strip(img_rgb)
    if strip is None:
        info["error"] = "ruler strip not found"
        return None, info
    info["strip_y0"] = strip_y0

    # Primary: column projection + peak finding
    tick_xs, spacing_proj = _projection_tick_spacing(strip)
    info["n_ticks"] = len(tick_xs)

    # Secondary: FFT cross-validation
    spacing_fft = _fft_spacing(strip)
    info["spacing_fft"] = round(spacing_fft, 2) if spacing_fft else None

    # Decide final spacing
    spacing = _resolve_spacing(spacing_proj, spacing_fft, info)
    if spacing is None:
        return None, info

    info["spacing_px"] = round(spacing, 2)
    mm_per_px = 5.0 / spacing        # each tick gap = 0.5 cm = 5 mm
    info["mm_per_px"] = mm_per_px
    return mm_per_px, info


def _resolve_spacing(
    s_proj: float | None,
    s_fft:  float | None,
    info:   dict,
) -> float | None:
    if s_proj is not None and s_fft is not None:
        if abs(s_proj - s_fft) / s_fft < _FFT_AGREE_TOL:
            info["method"] = "projection+fft"
            return s_proj
        # Check harmonic relationship: projection may have found N-th level
        # sub-ticks while FFT found the fundamental (major tick interval).
        ratio = s_fft / s_proj
        n = round(ratio)
        if 2 <= n <= 8 and abs(ratio - n) / n < _FFT_AGREE_TOL:
            info["method"] = "projection+fft"
            info["harmonic"] = n
            return s_fft
        info["method"]  = "mismatch"
        info["error"]   = (
            f"projection ({s_proj:.1f} px) and FFT ({s_fft:.1f} px) disagree"
        )
        return None
    if s_proj is not None:
        info["method"] = "projection"
        return s_proj
    if s_fft is not None:
        info["method"]  = "fft-only"
        info["n_ticks"] = 0
        return s_fft
    if "error" not in info:
        n = info.get("n_ticks", 0)
        info["error"] = (
            f"too few peaks ({n}, need {_MIN_TICKS})"
            if n < _MIN_TICKS
            else "could not determine spacing"
        )
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — isolate ruler strip
# ─────────────────────────────────────────────────────────────────────────────

def _crop_ruler_strip(img_rgb: np.ndarray) -> tuple[np.ndarray | None, int]:
    H, W = img_rgb.shape[:2]
    search_top = int(H * (1.0 - _SEARCH_BOTTOM_FRAC))
    region = img_rgb[search_top:, :]

    hsv = cv2.cvtColor(region, cv2.COLOR_RGB2HSV)
    light_mask = cv2.inRange(
        hsv,
        np.array([0,   0,            _LIGHT_VAL_MIN], dtype=np.uint8),
        np.array([180, _LIGHT_SAT_MAX, 255],          dtype=np.uint8),
    )

    row_frac   = light_mask.mean(axis=1) / 255.0
    light_rows = np.where(row_frac >= _ROW_LIGHT_FRAC)[0]

    if len(light_rows) < 3:
        return None, 0

    y0    = int(light_rows.min())
    y1    = int(light_rows.max()) + 1
    strip = region[y0:y1, :]
    return strip, search_top + y0


# ─────────────────────────────────────────────────────────────────────────────
# Step 2-4 — column projection → peak finding → refined spacing
# ─────────────────────────────────────────────────────────────────────────────

def _projection_tick_spacing(
    strip_rgb: np.ndarray,
) -> tuple[np.ndarray, float | None]:
    """
    Project the tick zone onto the x-axis (per-column minimum), invert so
    dark ticks become peaks, then find peaks with a distance constraint.

    The distance constraint is the key improvement over blob detection:
    once a peak is claimed, no second peak can appear within distance px,
    so a single physical tick can never be counted twice no matter how
    many blobs it splits into.
    """
    H = strip_rgb.shape[0]
    tick_zone = strip_rgb[:max(4, int(H * _TICK_ZONE_FRAC)), :]

    gray = cv2.cvtColor(tick_zone, cv2.COLOR_RGB2GRAY)

    # Per-column minimum: darkest pixel in each column = tick mark if present
    col_min = gray.min(axis=0).astype(np.float32)

    # Invert: dark ticks → tall peaks
    signal = 255.0 - col_min

    # 5-pixel box smooth: merges tiny near-splits of the same tick (~1–2 px gap)
    signal = np.convolve(signal, np.ones(5) / 5.0, mode="same")

    # ── first pass: rough peak set (no distance constraint yet) ──
    peaks, _ = find_peaks(signal, prominence=_PROMINENCE_MIN)

    if len(peaks) < _MIN_TICKS:
        return peaks, None

    rough_spacing = float(np.median(np.diff(peaks)))
    if not (_SPACING_MIN_PX <= rough_spacing <= _SPACING_MAX_PX):
        return peaks, None

    # ── second pass: enforce distance = 70% of rough spacing ──
    # This is the core fix: one physical tick → at most one peak.
    peaks, _ = find_peaks(
        signal,
        prominence=_PROMINENCE_MIN,
        distance=rough_spacing * 0.7,
    )

    if len(peaks) < _MIN_TICKS:
        return peaks, None

    # Refine: some gaps span 2 intervals (missed tick) — normalise before median
    diffs     = np.diff(peaks).astype(float)
    multiples = np.maximum(np.round(diffs / rough_spacing).astype(int), 1)
    refined   = float(np.median(diffs / multiples))

    if _SPACING_MIN_PX <= refined <= _SPACING_MAX_PX:
        return peaks, refined
    return peaks, None


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — FFT cross-check
# ─────────────────────────────────────────────────────────────────────────────

def _fft_spacing(strip_rgb: np.ndarray) -> float | None:
    """
    Estimate tick spacing via the dominant frequency of the column projection.
    Completely independent of blob detection — robust to any threshold choice.
    """
    H = strip_rgb.shape[0]
    tick_zone = strip_rgb[:max(4, int(H * _TICK_ZONE_FRAC)), :]

    gray   = cv2.cvtColor(tick_zone, cv2.COLOR_RGB2GRAY)
    signal = (255.0 - gray.min(axis=0).astype(np.float32))
    signal -= signal.mean()   # remove DC so peak at freq=0 doesn't dominate

    W       = len(signal)
    fft_mag = np.abs(np.fft.rfft(signal))
    freqs   = np.fft.rfftfreq(W)

    # Only consider frequencies whose period falls in the valid spacing range
    valid = (freqs > 1.0 / _SPACING_MAX_PX) & (freqs <= 1.0 / _SPACING_MIN_PX)
    if not np.any(valid):
        return None

    fft_valid         = fft_mag.copy()
    fft_valid[~valid] = 0.0

    noise_floor = float(np.mean(fft_mag[valid]))
    threshold   = noise_floor * 3.0

    # Find all significant peaks in the valid frequency band, then pick the one
    # with the LARGEST spacing (= lowest frequency = fundamental).
    # Taking argmax magnitude instead would often return a harmonic: for narrow
    # tick pulses the 2nd/3rd harmonic can have equal or higher magnitude than
    # the fundamental, causing a 2× spacing error.
    peak_indices, _ = find_peaks(fft_valid, height=threshold)
    if len(peak_indices) == 0:
        # Fall back to the single strongest bin if no peak stands above threshold
        best = int(np.argmax(fft_valid))
        if fft_valid[best] < threshold:
            return None
        peak_indices = np.array([best])

    # Among significant peaks, choose the one with the largest spacing
    spacings = 1.0 / freqs[peak_indices]
    return float(spacings.max())

"""Image processing, dermatological pattern feature extraction, and visual overlays.

Extracts skin-tone-resilient morphological, chromatic, textural, and spatial-geometry
features from uploaded RGB images for insect bite pattern recognition, and produces
interpretable analysis overlays (erythema heatmap and pattern geometry annotations).
"""

from __future__ import annotations

import base64
import io
import math
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import gaussian_filter, label, maximum_filter, sobel

ANALYSIS_SIZE = 160


def load_rgb_image(image_source: Any) -> Image.Image:
    """Load a PIL Image from path, bytes, file-like object, or PIL.Image and normalize EXIF."""
    if isinstance(image_source, Image.Image):
        img = image_source
    elif isinstance(image_source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image_source))
    else:
        img = Image.open(image_source)
    return ImageOps.exif_transpose(img).convert("RGB")


def _center_square(img: Image.Image, size: int) -> Image.Image:
    """Center-crop to square and resize cleanly with Lanczos resampling."""
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = img.crop((left, top, left + side, top + side))
    return cropped.resize((size, size), Image.Resampling.LANCZOS)


def _rgb_to_hsv_np(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0..1] to HSV [0..1] conversion."""
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc
    v = maxc
    s = np.where(maxc > 1e-6, delta / (maxc + 1e-6), 0.0)
    h = np.zeros_like(maxc)
    mask = delta > 1e-6
    r_mask = mask & (maxc == r)
    g_mask = mask & (maxc == g) & (~r_mask)
    b_mask = mask & (~r_mask) & (~g_mask)
    h[r_mask] = (((g[r_mask] - b[r_mask]) / (delta[r_mask] + 1e-6)) % 6.0) / 6.0
    h[g_mask] = (((b[g_mask] - r[g_mask]) / (delta[g_mask] + 1e-6)) + 2.0) / 6.0
    h[b_mask] = (((r[b_mask] - g[b_mask]) / (delta[b_mask] + 1e-6)) + 4.0) / 6.0
    return h, s, v


def _analyze_image_maps(pil_img: Image.Image) -> Dict[str, Any]:
    """Compute core clinical image processing maps and detected pattern structures."""
    sq_img = _center_square(pil_img, ANALYSIS_SIZE)
    rgb = np.asarray(sq_img, dtype=np.float32) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    # Luminance & relative local luminance anomaly
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    lum_bg = gaussian_filter(lum, sigma=16.0)
    lum_diff = lum - lum_bg

    # Skin-tone-invariant erythema excess index (vascular redness above local & global skin baseline)
    # Using a slight luminance compensation factor so darker skin tones retain erythema sensitivity
    mean_lum = float(np.mean(lum))
    tone_gain = float(np.clip(0.68 / (mean_lum + 0.18), 0.85, 1.95))
    erythema_raw = (r - 0.53 * g - 0.47 * b) * tone_gain
    erythema_bg_local = gaussian_filter(erythema_raw, sigma=24.0)
    erythema_baseline = float(np.percentile(erythema_raw, 22))
    erythema_global = np.clip(erythema_raw - erythema_baseline, 0.0, None)
    erythema_local = np.clip(erythema_raw - erythema_bg_local, 0.0, None)
    erythema_map = 0.58 * erythema_global + 0.42 * erythema_local
    erythema_smooth = gaussian_filter(erythema_map, sigma=2.0)

    # HSV saturation elevation relative to baseline skin
    hue, sat, val = _rgb_to_hsv_np(rgb)
    sat_baseline = float(np.percentile(sat, 25))
    sat_excess = np.clip(sat - sat_baseline, 0.0, None)

    # Ignore 6px border artifacts when locating lesion peaks
    border = 6
    valid_mask = np.zeros((ANALYSIS_SIZE, ANALYSIS_SIZE), dtype=bool)
    valid_mask[border:-border, border:-border] = True

    max_eryth = float(np.max(erythema_smooth[valid_mask]))
    p95_eryth = float(np.percentile(erythema_smooth[valid_mask], 95))
    mean_eryth = float(np.mean(erythema_smooth[valid_mask]))
    std_eryth = float(np.std(erythema_smooth[valid_mask]))

    # Active lesion mask (calibrated threshold so clear skin stays empty)
    active_thresh = max(0.055, mean_eryth + 1.45 * std_eryth, max_eryth * 0.36)
    lesion_mask = (erythema_smooth >= active_thresh) & valid_mask

    # Peak detection for distinct bite centers (neighborhood 11x11 ~ 15px on 224x224)
    local_max = maximum_filter(erythema_smooth, size=11) == erythema_smooth
    peak_thresh = max(0.072, max_eryth * 0.40)
    peak_mask = local_max & (erythema_smooth >= peak_thresh) & valid_mask
    peak_coords_raw = np.argwhere(peak_mask)  # (y, x)

    # Non-maximum suppression (minimum center separation 10px)
    peak_vals = [float(erythema_smooth[y, x]) for y, x in peak_coords_raw]
    order = np.argsort(peak_vals)[::-1]
    peaks: List[Tuple[int, int, float]] = []
    for idx in order:
        y, x = int(peak_coords_raw[idx][0]), int(peak_coords_raw[idx][1])
        v = peak_vals[idx]
        if all(math.hypot(y - py, x - px) >= 10.0 for py, px, _ in peaks):
            peaks.append((y, x, v))
            if len(peaks) >= 16:
                break

    # Connected-component blobs on lesion_mask
    labeled_blobs, n_blobs_raw = label(lesion_mask)
    blob_areas: List[float] = []
    blob_centroids: List[Tuple[float, float]] = []
    for b_id in range(1, n_blobs_raw + 1):
        ys, xs = np.where(labeled_blobs == b_id)
        area = float(len(ys))
        if area >= 10.0:
            blob_areas.append(area)
            blob_centroids.append((float(np.mean(ys)), float(np.mean(xs))))

    # Center of mass of erythema energy for concentric / radial ring profiling
    weights = np.clip(erythema_smooth - mean_eryth, 0.0, None) * valid_mask
    w_sum = float(np.sum(weights))
    yy, xx = np.mgrid[0:ANALYSIS_SIZE, 0:ANALYSIS_SIZE].astype(np.float32)
    if w_sum > 1e-5:
        com_y = float(np.sum(yy * weights) / w_sum)
        com_x = float(np.sum(xx * weights) / w_sum)
    else:
        com_y, com_x = ANALYSIS_SIZE / 2.0, ANALYSIS_SIZE / 2.0

    # Radial concentric ring profile (12 radial bins from r=0..60px)
    dist_com = np.sqrt((yy - com_y) ** 2 + (xx - com_x) ** 2)
    ang_com = np.arctan2(yy - com_y, xx - com_x)
    n_radial_bins = 12
    max_r = 60.0
    bin_edges = np.linspace(0.0, max_r, n_radial_bins + 1)
    radial_profile = np.zeros(n_radial_bins, dtype=np.float32)
    radial_coverage = np.zeros(n_radial_bins, dtype=np.float32)
    radial_lum = np.zeros(n_radial_bins, dtype=np.float32)
    ang_bins = 16
    for i in range(n_radial_bins):
        rmask = (dist_com >= bin_edges[i]) & (dist_com < bin_edges[i + 1])
        if np.any(rmask):
            vals_r = erythema_smooth[rmask]
            radial_profile[i] = float(np.mean(vals_r))
            radial_lum[i] = float(np.mean(lum_diff[rmask]))
            # Angular completeness around ring (fraction of 16 sectors with elevated erythema)
            sectors_hit = 0
            sector_thresh = max(0.045, max_eryth * 0.25)
            ang_r = ang_com[rmask]
            for s_idx in range(ang_bins):
                a0 = -math.pi + s_idx * (2 * math.pi / ang_bins)
                a1 = a0 + (2 * math.pi / ang_bins)
                smask = (ang_r >= a0) & (ang_r < a1)
                if np.any(smask) and float(np.mean(vals_r[smask])) >= sector_thresh:
                    sectors_hit += 1
            radial_coverage[i] = sectors_hit / float(ang_bins)

    # Ring dip index (bull's-eye detector: outer peak > middle trough + high outer coverage)
    inner_core = float(np.max(radial_profile[:2]))
    mid_trough = float(np.min(radial_profile[2:6]))
    outer_peak_idx = int(np.argmax(radial_profile[4:10]) + 4)
    outer_peak = float(radial_profile[outer_peak_idx])
    outer_coverage = float(radial_coverage[outer_peak_idx])
    ring_dip_index = max(0.0, outer_peak - mid_trough) * outer_coverage
    center_to_outer_ratio = inner_core / (outer_peak + 1e-5)

    # Spatial arrangement / geometry features from detected peaks
    linearity_ratio = 0.0
    line_residual = 0.0
    nn_dist_mean = 0.0
    nn_dist_std = 0.0
    spread_radius = 0.0
    pca_axis: Tuple[float, float, float, float] | None = None

    if len(peaks) >= 2:
        pts = np.array([[p[1], p[0]] for p in peaks], dtype=np.float32)  # (x, y)
        centroid = np.mean(pts, axis=0)
        centered = pts - centroid
        spread_radius = float(np.mean(np.linalg.norm(centered, axis=1)))

        # Pairwise nearest-neighbor distances
        diff_mat = pts[:, None, :] - pts[None, :, :]
        dist_mat = np.linalg.norm(diff_mat, axis=-1)
        np.fill_diagonal(dist_mat, np.inf)
        nn_dists = np.min(dist_mat, axis=1)
        nn_dist_mean = float(np.mean(nn_dists))
        nn_dist_std = float(np.std(nn_dists))

        if len(peaks) >= 3:
            cov = np.cov(centered.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            eigvals = np.maximum(eigvals, 0.0)
            total_var = float(eigvals[0] + eigvals[1]) + 1e-6
            linearity_ratio = float(eigvals[1] / total_var)
            # Perpendicular RMS distance from main principal axis
            minor_vec = eigvecs[:, 0]
            perp_dists = np.abs(centered @ minor_vec)
            line_residual = float(np.sqrt(np.mean(perp_dists ** 2)))

            major_vec = eigvecs[:, 1]
            proj = centered @ major_vec
            p_start = centroid + float(np.min(proj)) * major_vec
            p_end = centroid + float(np.max(proj)) * major_vec
            pca_axis = (float(p_start[0]), float(p_start[1]), float(p_end[0]), float(p_end[1]))

    # Core-vs-rim luminance & color features around detected peaks
    # Separates: flea (dark hemorrhagic punctum), fire ant (bright pale pustule),
    # mosquito (broad swollen soft bump), bed bug (moderate papule).
    dark_punctum_scores: List[float] = []
    bright_pustule_scores: List[float] = []
    core_to_rim_lum_diffs: List[float] = []
    core_redness_ratios: List[float] = []
    core_pale_whiteness: List[float] = []

    for py, px, _val in peaks[:10]:
        d_p = np.sqrt((yy - py) ** 2 + (xx - px) ** 2)
        core_m = d_p <= 3.0
        rim_m = (d_p > 3.5) & (d_p <= 8.5)
        if np.any(core_m) and np.any(rim_m):
            core_lum = float(np.mean(lum[core_m]))
            core_lum_min = float(np.min(lum[core_m]))
            core_lum_max = float(np.max(lum[core_m]))
            rim_lum = float(np.mean(lum[rim_m]))
            core_diff_min = float(np.min(lum_diff[core_m]))
            core_diff_max = float(np.max(lum_diff[core_m]))

            # Dark punctum: core is noticeably darker than rim & surrounding skin
            dark_punctum_scores.append(max(0.0, rim_lum - core_lum_min) + max(0.0, -core_diff_min))
            # Bright pustule: core is sharply brighter AND less saturated than inflamed red rim
            core_sat = float(np.mean(sat[core_m]))
            rim_sat = float(np.mean(sat[rim_m]))
            bright_pustule_scores.append(max(0.0, core_lum_max - rim_lum) + max(0.0, core_diff_max))
            core_pale_whiteness.append(max(0.0, (core_lum_max - rim_lum) + 0.5 * (rim_sat - core_sat)))
            core_to_rim_lum_diffs.append(core_lum - rim_lum)

            core_ery = float(np.mean(erythema_raw[core_m]))
            rim_ery = float(np.mean(erythema_raw[rim_m]))
            core_redness_ratios.append(core_ery - rim_ery)

    # Also evaluate center-of-mass core darkness/brightness (helpful for single central tick/mosquito)
    com_core = dist_com <= 4.0
    com_rim = (dist_com > 4.5) & (dist_com <= 12.0)
    com_dark_score = 0.0
    com_bright_score = 0.0
    if np.any(com_core) and np.any(com_rim):
        com_dark_score = max(0.0, float(np.mean(lum[com_rim]) - np.min(lum[com_core])))
        com_bright_score = max(0.0, float(np.max(lum[com_core]) - np.mean(lum[com_rim])))

    # Texture / edge gradient features via Sobel operator
    gx = sobel(lum, axis=1)
    gy = sobel(lum, axis=0)
    grad_mag = np.hypot(gx, gy)
    ery_gx = sobel(erythema_smooth, axis=1)
    ery_gy = sobel(erythema_smooth, axis=0)
    ery_grad = np.hypot(ery_gx, ery_gy)

    # Multi-scale spatial grid statistics (rotation-invariant sorted summary)
    grid_vals: List[float] = []
    step = ANALYSIS_SIZE // 4
    for r_i in range(4):
        for c_i in range(4):
            patch = erythema_smooth[r_i * step : (r_i + 1) * step, c_i * step : (c_i + 1) * step]
            grid_vals.append(float(np.mean(patch)))
    grid_vals_sorted = sorted(grid_vals, reverse=True)

    return {
        "sq_img": sq_img,
        "rgb": rgb,
        "lum": lum,
        "lum_diff": lum_diff,
        "hue": hue,
        "sat": sat,
        "sat_excess": sat_excess,
        "erythema_map": erythema_map,
        "erythema_smooth": erythema_smooth,
        "lesion_mask": lesion_mask,
        "peaks": peaks,
        "blob_areas": blob_areas,
        "blob_centroids": blob_centroids,
        "com": (com_x, com_y),
        "radial_profile": radial_profile,
        "radial_coverage": radial_coverage,
        "radial_lum": radial_lum,
        "ring_dip_index": ring_dip_index,
        "outer_peak": outer_peak,
        "outer_peak_idx": outer_peak_idx,
        "outer_coverage": outer_coverage,
        "center_to_outer_ratio": center_to_outer_ratio,
        "linearity_ratio": linearity_ratio,
        "line_residual": line_residual,
        "nn_dist_mean": nn_dist_mean,
        "nn_dist_std": nn_dist_std,
        "spread_radius": spread_radius,
        "pca_axis": pca_axis,
        "dark_punctum_scores": dark_punctum_scores,
        "bright_pustule_scores": bright_pustule_scores,
        "core_pale_whiteness": core_pale_whiteness,
        "core_to_rim_lum_diffs": core_to_rim_lum_diffs,
        "core_redness_ratios": core_redness_ratios,
        "com_dark_score": com_dark_score,
        "com_bright_score": com_bright_score,
        "grad_mag": grad_mag,
        "ery_grad": ery_grad,
        "grid_vals_sorted": grid_vals_sorted,
        "max_eryth": max_eryth,
        "p95_eryth": p95_eryth,
        "mean_eryth": mean_eryth,
        "std_eryth": std_eryth,
    }


def pattern_bounds(lesion_mask: np.ndarray) -> List[float] | None:
    """Return padded, normalized bounds for the visible pattern in the analyzed square."""
    ys, xs = np.nonzero(lesion_mask)
    if xs.size < 10:
        return None
    height, width = lesion_mask.shape
    padding = 5
    return [
        max(0, int(xs.min()) - padding) / width,
        max(0, int(ys.min()) - padding) / height,
        min(width, int(xs.max()) + 1 + padding) / width,
        min(height, int(ys.max()) + 1 + padding) / height,
    ]


def extract_features_with_summary(image_source: Any) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Extract numeric ML feature vector, human-readable pattern summary, and internal maps."""
    pil_img = load_rgb_image(image_source)
    m = _analyze_image_maps(pil_img)

    ery = m["erythema_smooth"]
    lesion_mask = m["lesion_mask"]
    lesion_ratio = float(np.mean(lesion_mask))
    blob_areas = m["blob_areas"]
    peaks = m["peaks"]

    n_peaks = float(len(peaks))
    n_blobs = float(len(blob_areas))
    max_blob_area = float(max(blob_areas)) / (ANALYSIS_SIZE ** 2) if blob_areas else 0.0
    mean_blob_area = float(np.mean(blob_areas)) / (ANALYSIS_SIZE ** 2) if blob_areas else 0.0
    std_blob_area = float(np.std(blob_areas)) / (ANALYSIS_SIZE ** 2) if blob_areas else 0.0
    total_blob_area = float(sum(blob_areas)) / (ANALYSIS_SIZE ** 2) if blob_areas else 0.0
    peak_val_mean = float(np.mean([p[2] for p in peaks])) if peaks else 0.0
    peak_val_max = float(max([p[2] for p in peaks])) if peaks else 0.0
    peak_val_std = float(np.std([p[2] for p in peaks])) if peaks else 0.0

    # Peak center contrast stats
    dark_mean = float(np.mean(m["dark_punctum_scores"])) if m["dark_punctum_scores"] else 0.0
    dark_max = float(np.max(m["dark_punctum_scores"])) if m["dark_punctum_scores"] else 0.0
    bright_mean = float(np.mean(m["bright_pustule_scores"])) if m["bright_pustule_scores"] else 0.0
    bright_max = float(np.max(m["bright_pustule_scores"])) if m["bright_pustule_scores"] else 0.0
    pale_mean = float(np.mean(m["core_pale_whiteness"])) if m["core_pale_whiteness"] else 0.0
    pale_max = float(np.max(m["core_pale_whiteness"])) if m["core_pale_whiteness"] else 0.0
    core_rim_mean = float(np.mean(m["core_to_rim_lum_diffs"])) if m["core_to_rim_lum_diffs"] else 0.0
    core_red_mean = float(np.mean(m["core_redness_ratios"])) if m["core_redness_ratios"] else 0.0

    # Histograms of erythema, saturation excess, and luminance anomaly
    ery_hist, _ = np.histogram(np.clip(ery, 0.0, 0.50), bins=10, range=(0.0, 0.50), density=False)
    ery_hist = (ery_hist / float(ery.size)).astype(np.float32)

    sat_hist, _ = np.histogram(np.clip(m["sat_excess"], 0.0, 0.50), bins=6, range=(0.0, 0.50), density=False)
    sat_hist = (sat_hist / float(ery.size)).astype(np.float32)

    lum_hist, _ = np.histogram(np.clip(m["lum_diff"], -0.25, 0.25), bins=8, range=(-0.25, 0.25), density=False)
    lum_hist = (lum_hist / float(ery.size)).astype(np.float32)

    # Edge / texture features
    grad_mean = float(np.mean(m["grad_mag"]))
    grad_std = float(np.std(m["grad_mag"]))
    grad_p95 = float(np.percentile(m["grad_mag"], 95))
    ery_grad_mean = float(np.mean(m["ery_grad"]))
    ery_grad_p95 = float(np.percentile(m["ery_grad"], 95))
    lesion_grad_mean = float(np.mean(m["grad_mag"][lesion_mask])) if np.any(lesion_mask) else 0.0

    # Global lesion color ratios (normalized to be skin-tone adaptive)
    sat_p95 = float(np.percentile(m["sat_excess"], 95))
    sat_mean = float(np.mean(m["sat_excess"]))
    lum_min_p01 = float(np.percentile(m["lum_diff"], 1))
    lum_max_p99 = float(np.percentile(m["lum_diff"], 99))
    lum_p99_minus_p01 = lum_max_p99 - lum_min_p01

    scalar_features = [
        # Erythema intensity & distribution
        m["max_eryth"],
        m["p95_eryth"],
        m["mean_eryth"],
        m["std_eryth"],
        float(np.percentile(ery, 99)),
        float(np.percentile(ery, 90)),
        float(np.percentile(ery, 75)),
        lesion_ratio,
        # Peak & blob morphology
        n_peaks,
        n_blobs,
        max_blob_area,
        mean_blob_area,
        std_blob_area,
        total_blob_area,
        peak_val_mean,
        peak_val_max,
        peak_val_std,
        # Spatial pattern geometry (linear row vs 2D cluster vs single)
        m["linearity_ratio"],
        m["line_residual"] / float(ANALYSIS_SIZE),
        m["nn_dist_mean"] / float(ANALYSIS_SIZE),
        m["nn_dist_std"] / float(ANALYSIS_SIZE),
        m["spread_radius"] / float(ANALYSIS_SIZE),
        # Annular / bull's-eye ring metrics
        m["ring_dip_index"],
        m["outer_peak"],
        float(m["outer_peak_idx"]) / 12.0,
        m["outer_coverage"],
        m["center_to_outer_ratio"],
        # Core-vs-rim punctum / pustule contrast
        dark_mean,
        dark_max,
        bright_mean,
        bright_max,
        pale_mean,
        pale_max,
        core_rim_mean,
        core_red_mean,
        m["com_dark_score"],
        m["com_bright_score"],
        # Color & luminance extremes
        sat_p95,
        sat_mean,
        lum_min_p01,
        lum_max_p99,
        lum_p99_minus_p01,
        # Texture & gradient
        grad_mean,
        grad_std,
        grad_p95,
        ery_grad_mean,
        ery_grad_p95,
        lesion_grad_mean,
    ]

    vector = np.concatenate(
        [
            np.array(scalar_features, dtype=np.float32),
            m["radial_profile"],       # 12
            m["radial_coverage"],      # 12
            m["radial_lum"],           # 12
            ery_hist,                  # 10
            sat_hist,                  # 6
            lum_hist,                  # 8
            np.array(m["grid_vals_sorted"][:8], dtype=np.float32),  # 8
        ]
    )
    vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)

    # Human-readable diagnostic pattern summary for UI visualization
    pattern_summary = {
        "detected_peaks": int(len(peaks)),
        "detected_regions": int(len(blob_areas)),
        "erythema_intensity_pct": round(float(np.clip(m["max_eryth"] / 0.32 * 100.0, 0.0, 100.0)), 1),
        "affected_area_pct": round(lesion_ratio * 100.0, 1),
        "linearity_score_pct": round(m["linearity_ratio"] * 100.0, 1),
        "annular_ring_score_pct": round(float(np.clip(m["ring_dip_index"] / 0.09 * 100.0, 0.0, 100.0)), 1),
        "dark_punctum_score_pct": round(float(np.clip(dark_max / 0.22 * 100.0, 0.0, 100.0)), 1),
        "pale_center_score_pct": round(float(np.clip(pale_max / 0.24 * 100.0, 0.0, 100.0)), 1),
    }

    return vector, pattern_summary, m


def extract_features(image_source: Any) -> np.ndarray:
    """Convenience helper returning only the 1D float32 feature vector."""
    vec, _, _ = extract_features_with_summary(image_source)
    return vec


def get_feature_names() -> List[str]:
    """Return ordered human-readable names matching `extract_features` output."""
    names = [
        "erythema_max", "erythema_p95", "erythema_mean", "erythema_std",
        "erythema_p99", "erythema_p90", "erythema_p75", "lesion_area_ratio",
        "peak_count", "blob_count", "max_blob_area", "mean_blob_area",
        "std_blob_area", "total_blob_area", "peak_val_mean", "peak_val_max", "peak_val_std",
        "spatial_linearity", "line_residual", "nn_dist_mean", "nn_dist_std", "spread_radius",
        "annular_ring_dip", "outer_ring_peak", "outer_ring_radius", "outer_ring_coverage",
        "center_to_outer_ratio",
        "dark_punctum_mean", "dark_punctum_max", "bright_pustule_mean", "bright_pustule_max",
        "pale_center_mean", "pale_center_max", "core_rim_lum_diff", "core_rim_red_diff",
        "com_dark_score", "com_bright_score",
        "sat_excess_p95", "sat_excess_mean", "lum_diff_p01", "lum_diff_p99", "lum_diff_range",
        "grad_mean", "grad_std", "grad_p95", "ery_grad_mean", "ery_grad_p95", "lesion_grad_mean",
    ]
    names += [f"radial_ery_{i}" for i in range(12)]
    names += [f"radial_cov_{i}" for i in range(12)]
    names += [f"radial_lum_{i}" for i in range(12)]
    names += [f"ery_hist_{i}" for i in range(10)]
    names += [f"sat_hist_{i}" for i in range(6)]
    names += [f"lum_hist_{i}" for i in range(8)]
    names += [f"grid_top_{i}" for i in range(8)]
    return names


def _pil_to_data_uri(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{encoded}"


def generate_analysis_visuals(maps: Dict[str, Any], out_size: int = 320) -> Dict[str, str]:
    """Generate base64-encoded Original, Erythema Heatmap, and Pattern Geometry overlays."""
    sq_img: Image.Image = maps["sq_img"]
    orig_resized = sq_img.resize((out_size, out_size), Image.Resampling.LANCZOS)

    # 1. Erythema Heatmap Overlay (high-contrast teal -> amber -> coral -> crimson thermal gradient)
    ery = maps["erythema_smooth"]
    hi = max(0.11, float(np.percentile(ery, 99.6)))
    lo = float(np.percentile(ery, 35))
    norm = np.clip((ery - lo) / max(0.06, hi - lo), 0.0, 1.0)
    # Build smooth scientific colormap
    hm_r = np.clip(np.interp(norm, [0.0, 0.30, 0.65, 1.0], [15, 245, 226, 178]), 0, 255)
    hm_g = np.clip(np.interp(norm, [0.0, 0.30, 0.65, 1.0], [118, 198, 92, 24]), 0, 255)
    hm_b = np.clip(np.interp(norm, [0.0, 0.30, 0.65, 1.0], [110, 48, 50, 38]), 0, 255)
    heatmap_rgb = np.stack([hm_r, hm_g, hm_b], axis=-1).astype(np.float32)

    base_rgb = maps["rgb"] * 255.0
    alpha = np.clip(np.power(norm, 0.85) * 0.78, 0.0, 0.78)[:, :, None]
    blended = np.clip(base_rgb * (1.0 - alpha) + heatmap_rgb * alpha, 0, 255).astype(np.uint8)
    heatmap_img = Image.fromarray(blended, mode="RGB").resize((out_size, out_size), Image.Resampling.LANCZOS)

    # 2. Pattern Geometry Overlay (detected peaks, reticles, linearity axis, annular ring)
    scale = out_size / float(ANALYSIS_SIZE)
    geo_img = orig_resized.copy().convert("RGBA")
    overlay = Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    peaks = maps["peaks"]
    # Draw PCA alignment vector if 3+ peaks show linear alignment
    if maps["pca_axis"] is not None and maps["linearity_ratio"] >= 0.78:
        x1, y1, x2, y2 = maps["pca_axis"]
        draw.line(
            [(x1 * scale, y1 * scale), (x2 * scale, y2 * scale)],
            fill=(15, 118, 110, 235),
            width=4,
        )

    # Draw outer annular ring reticle if bull's-eye dip is detected
    if maps["ring_dip_index"] >= 0.010 and maps["outer_coverage"] >= 0.55:
        cx, cy = maps["com"][0] * scale, maps["com"][1] * scale
        r_ring = ((maps["outer_peak_idx"] + 0.5) * (60.0 / 12.0)) * scale
        draw.ellipse(
            [cx - r_ring, cy - r_ring, cx + r_ring, cy + r_ring],
            outline=(255, 255, 255, 235),
            width=3,
        )
        draw.ellipse(
            [cx - (r_ring - 4), cy - (r_ring - 4), cx + (r_ring - 4), cy + (r_ring - 4)],
            outline=(15, 118, 110, 220),
            width=2,
        )
        draw.ellipse(
            [cx - 10, cy - 10, cx + 10, cy + 10],
            outline=(217, 93, 57, 245),
            width=3,
        )

    # Draw detected peak markers
    for py, px, _val in peaks:
        cx, cy = px * scale, py * scale
        r_outer = 14
        draw.ellipse(
            [cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer],
            fill=(15, 118, 110, 42),
            outline=(255, 255, 255, 235),
            width=2,
        )
        draw.ellipse(
            [cx - 4, cy - 4, cx + 4, cy + 4],
            fill=(217, 93, 57, 245),
            outline=(255, 255, 255, 255),
            width=1,
        )

    # Subtle bottom-left technical badge on geometry view
    label_txt = f"Detected spots: {len(peaks)} | Linearity: {int(round(maps['linearity_ratio'] * 100))}%"
    draw.rounded_rectangle([10, out_size - 32, out_size - 10, out_size - 10], radius=6, fill=(17, 36, 30, 185))
    draw.text((18, out_size - 26), label_txt, fill=(247, 246, 242, 240))

    geo_final = Image.alpha_composite(geo_img, overlay).convert("RGB")

    return {
        "original": _pil_to_data_uri(orig_resized, fmt="JPEG"),
        "heatmap": _pil_to_data_uri(heatmap_img, fmt="PNG"),
        "geometry": _pil_to_data_uri(geo_final, fmt="PNG"),
    }

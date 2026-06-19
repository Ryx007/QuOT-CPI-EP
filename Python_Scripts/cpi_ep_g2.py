#!/usr/bin/env python3
"""
cpi_ep_g2.py — Fine ~200 ps temporal binning + cross-sensor g2 tensor (CPI-EP)
================================================================================
NET-NEW module for the CPI-EP / SuperEllen pipeline. Computes the spatially
resolved cross-sensor second-order correlation between the two 32x32 SPAD
arrays, with coincidences accumulated on a fine TDC (~205 ps) bin grid.

WHAT IT PRODUCES (per the §1 spec of CPI-EP_codebase_memory.md)
---------------------------------------------------------------
For matched (RESET-aligned) Sensor-1 / Sensor-2 frame pairs:

    C[i, j]   coincidences  — per-frame, same-bin (or ±delta), summed over frames
                              C[i,j] = Σ_frames Σ_bins s1ᶠ[i,bin] · s2ᶠ[j,bin]
    A[i, j]   accidentals   — outer product of the bin-resolved frame-summed
                              singles, divided by N_frames (matched to the
                              same ±delta window as C)
    net       = C − A
    CAR       = C / A                 (bin-resolved coincidence-to-accidental)
    g2        = C · N / (S1ₜₒₜ·S2ₜₒₜ) (textbook normalised second-order corr.,
                                        →1 for uncorrelated light)
    S1, S2    [1024, 256] per-pixel, per-bin singles (the building blocks of A/g2)

The pixel axis is FLAT  i = row*32 + col  (matching the rest of the codebase).
The 1024×1024 C tensor is also written as the explicit 4-D [32,32,32,32] form.

WHY "per-frame then sum" for C and "sum then outer product" for A
-----------------------------------------------------------------
A true coincidence is two photons of one SPDC pair: SAME frame, SAME ~205 ps
bin. So the numerator MUST be multiplied per frame and then summed over frames.
If you instead summed the singles over all frames first (S1, S2) and then took
the outer product, you would get
    Σ_b S1[i,b]·S2[j,b]  =  C[i,j]  +  Σ_b Σ_{f≠f'} s1[i,b,f]·s2[j,b,f']
i.e. true coincidences PLUS every cross-frame pair. The cross-frame terms are
exactly the accidental background. So the summed-then-outer-product is the
accidentals A (denominator), not the coincidences — computing it alone would
defeat the fine binning. This module computes BOTH and reports net / CAR / g2.

ALIGNMENT (cross-sensor frame matching)
---------------------------------------
Two selectable strategies, both delegating to the EXISTING match_frames.py
logic (no re-derivation):
    timestamp : match on exact 64-bit timestamp equality (same RESET epoch).
    aligned   : convert each sensor's frame_id back to sync_cycle by subtracting
                its median (frame_id − timestamp/sync_step) offset, then merge-
                sort match. Robust to the two sensors having different RESET
                epochs and to a mid-experiment RESET (see module docs).
Default: aligned.

INVARIANTS honoured (CPI-EP_codebase_memory.md §4)
--------------------------------------------------
  #1 Coincidences are CROSS-sensor only (S1-pixel × S2-pixel); never intra-sensor.
  #2 Matching reuses match_frames.py verbatim; this module does not change it.
  #4 Pixel (16,24) on Sensor 2 is masked (via PixelMaskFilter) before binning.
  #6 Dense arrays + Numba hot loop; operates on BULK arrays (no per-frame
     FrameRecord materialisation — that was the 1.89 M-frame hang).

Usage
-----
    # Default: aligned matching, strict same-bin (Δ=0), valid TDC codes (1..254)
    python cpi_ep_g2.py --dir-a sensor_1 --dir-b sensor_2

    # Compare strict same-bin AND the ±10-code (~±2 ns) window in one run
    python cpi_ep_g2.py --dir-a sensor_1 --dir-b sensor_2 --delta 0,10

    # Keep the full raw 8-bit TDC range (0..255), exact-timestamp matching
    python cpi_ep_g2.py --dir-a sensor_1 --dir-b sensor_2 --tdc-mode raw --match timestamp

    # Quick test on a few files, no plots
    python cpi_ep_g2.py --dir-a sensor_1 --dir-b sensor_2 --max-files 5 --no-plots

Author: QuOT Laboratory, Università degli Studi di Bari — CPI-EP (NQSTI PE0000023)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ── Reuse the existing pipeline (do NOT duplicate parsing/masking/matching) ──
from data_processor import FileReader, PixelMaskFilter
from match_frames import detect_sync_step, match_sorted  # alignment logic, unchanged

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("cpi_ep_g2")

# ── Numba JIT with graceful fallback (same pattern as data_processor.py) ──
try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def deco(fn):
            return fn
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return deco

    logger.warning("Numba not available — g2 accumulation will use pure Python (slow).")


# ── Geometry / format constants ──
N_ROWS = 32
N_COLS = 32
N_PIX = N_ROWS * N_COLS          # 1024 flat pixels
N_BINS = 256                     # full 8-bit TDC range (codes 0..255)
DEFAULT_MASK_B = [(16, 24)]      # stuck SRAM bit on Sensor 2 (invariant #4)


# ═══════════════════════════════════════════════════════════════════════════════
# 1 · LOADING  (reuse FileReader; applies the Sensor-2 pixel mask)
# ═══════════════════════════════════════════════════════════════════════════════

def load_sensor(directory: str, max_files: Optional[int],
                mask_pixels: Optional[List[Tuple[int, int]]]) -> Dict[str, np.ndarray]:
    """
    Parse all SuperEllen_zip*.bin in `directory` via the existing FileReader,
    optionally masking bad pixels. Returns bulk arrays + a per-frame offset
    array (cumsum of pixel_counts) for O(1) per-frame event slicing.
    """
    mask = PixelMaskFilter(mask_pixels) if mask_pixels else None
    ids, ts, pc, rows, cols, tdcs = FileReader.read_sensor_files(
        directory, max_files=max_files, mask=mask
    )
    offsets = np.concatenate([[0], np.cumsum(pc)]).astype(np.int64)
    return {
        "frame_ids": ids.astype(np.int64),
        "timestamps": ts.astype(np.uint64),
        "pixel_counts": pc.astype(np.int64),
        "rows": rows.astype(np.uint8),
        "cols": cols.astype(np.uint8),
        "tdcs": tdcs.astype(np.uint8),
        "offsets": offsets,
        "n_frames": int(len(ids)),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 2 · ALIGNMENT  (delegates to match_frames.py — logic unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def align_pairs(data_a: Dict, data_b: Dict, method: str = "aligned") -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Return matched frame-index arrays (idx_a, idx_b) using the EXISTING
    match_frames.py strategy:

      'timestamp' : keys = raw 64-bit timestamps (exact equality).
      'aligned'   : keys = frame_id − median(frame_id − timestamp//sync_step),
                    i.e. each sensor's frame_id mapped back to sync_cycle, then
                    merge-sort matched. This is verbatim the 'aligned' branch of
                    match_frames.run_matching — sync_step from Sensor A, median
                    offset per sensor, match_sorted() on the aligned keys.

    Both branches use match_frames.match_sorted (the sorted-array merge walk).
    """
    ts_a, ts_b = data_a["timestamps"], data_b["timestamps"]
    fid_a, fid_b = data_a["frame_ids"], data_b["frame_ids"]
    info: Dict = {"method": method}

    if method == "timestamp":
        keys_a, keys_b = ts_a, ts_b

    elif method == "aligned":
        sync_step = detect_sync_step(ts_a)                      # modal Δts (≈2000 ticks)
        sc_a = (ts_a / sync_step).astype(np.int64)
        sc_b = (ts_b / sync_step).astype(np.int64)
        off_a = int(np.median(fid_a - sc_a))                    # constant per sensor
        off_b = int(np.median(fid_b - sc_b))
        keys_a = fid_a - off_a                                  # = sync_cycle
        keys_b = fid_b - off_b
        info.update(sync_step=int(sync_step), offset_a=off_a, offset_b=off_b)

    else:
        raise ValueError(f"Unknown match method: {method!r} (use 'timestamp' or 'aligned')")

    idx_a, idx_b = match_sorted(keys_a, keys_b)

    # Timestamp cross-check on the matched pairs (diagnostic; not used downstream)
    if len(idx_a) > 0:
        d = ts_a[idx_a].astype(np.int64) - ts_b[idx_b].astype(np.int64)
        info.update(
            n_matched=int(len(idx_a)),
            ts_delta_mean=float(np.mean(d)),
            ts_delta_std=float(np.std(d)),
            ts_delta_max=int(np.max(np.abs(d))),
        )
    else:
        info["n_matched"] = 0
    return idx_a, idx_b, info


# ═══════════════════════════════════════════════════════════════════════════════
# 3 · ACCUMULATION KERNEL  (dense + Numba; bulk arrays, no FrameRecord objects)
# ═══════════════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _accumulate(rows_a, cols_a, tdcs_a, off_a, idx_a,
                rows_b, cols_b, tdcs_b, off_b, idx_b,
                delta, lo, hi):
    """
    Single pass over matched frame pairs. For each pair:
      • accumulate per-pixel/per-bin singles S1, S2 (valid codes only),
      • accumulate per-frame coincidences C[pix_a, pix_b] for every A·B photon
        pair whose TDC bins differ by ≤ delta.

    Validity: a photon is kept iff lo ≤ TDC ≤ hi  (valid: lo=1,hi=254; raw: 0,255).
    All pixel/bin arithmetic is done in int64 to avoid uint8 overflow/wrap.
    Returns (C[1024,1024], S1[1024,256], S2[1024,256]) as int64.
    """
    C = np.zeros((N_PIX, N_PIX), dtype=np.int64)
    S1 = np.zeros((N_PIX, N_BINS), dtype=np.int64)
    S2 = np.zeros((N_PIX, N_BINS), dtype=np.int64)

    n = len(idx_a)
    for m in range(n):
        fa = idx_a[m]
        fb = idx_b[m]
        sa = off_a[fa]; ea = off_a[fa + 1]
        sb = off_b[fb]; eb = off_b[fb + 1]

        # singles — Sensor A
        for ka in range(sa, ea):
            ta = np.int64(tdcs_a[ka])
            if ta < lo or ta > hi:
                continue
            pa = np.int64(rows_a[ka]) * 32 + np.int64(cols_a[ka])
            S1[pa, ta] += 1

        # singles — Sensor B
        for kb in range(sb, eb):
            tb = np.int64(tdcs_b[kb])
            if tb < lo or tb > hi:
                continue
            pb = np.int64(rows_b[kb]) * 32 + np.int64(cols_b[kb])
            S2[pb, tb] += 1

        # coincidences — cross-sensor, per frame, within ±delta bins
        for ka in range(sa, ea):
            ta = np.int64(tdcs_a[ka])
            if ta < lo or ta > hi:
                continue
            pa = np.int64(rows_a[ka]) * 32 + np.int64(cols_a[ka])
            for kb in range(sb, eb):
                tb = np.int64(tdcs_b[kb])
                if tb < lo or tb > hi:
                    continue
                dd = ta - tb
                if dd < 0:
                    dd = -dd
                if dd <= delta:
                    pb = np.int64(rows_b[kb]) * 32 + np.int64(cols_b[kb])
                    C[pa, pb] += 1
    return C, S1, S2


def accumulate(data_a: Dict, data_b: Dict, idx_a: np.ndarray, idx_b: np.ndarray,
               delta: int, lo: int, hi: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin wrapper that hands the bulk arrays to the kernel."""
    if len(idx_a) == 0:
        return (np.zeros((N_PIX, N_PIX), np.int64),
                np.zeros((N_PIX, N_BINS), np.int64),
                np.zeros((N_PIX, N_BINS), np.int64))
    return _accumulate(
        data_a["rows"], data_a["cols"], data_a["tdcs"], data_a["offsets"], idx_a,
        data_b["rows"], data_b["cols"], data_b["tdcs"], data_b["offsets"], idx_b,
        np.int64(delta), np.int64(lo), np.int64(hi),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 4 · DERIVED QUANTITIES  (A, net, CAR, g2 — pure NumPy)
# ═══════════════════════════════════════════════════════════════════════════════

def _box_sum_bins(S: np.ndarray, delta: int) -> np.ndarray:
    """
    Windowed sum along the bin axis: W[p,b] = Σ_{|b'−b|≤delta} S[p,b'] with edge
    clamping (no wrap). Used to widen the accidental estimate to the SAME ±delta
    window as the coincidences. Loop is over 256 bins → negligible cost.
    """
    if delta == 0:
        return S
    P, B = S.shape
    cs = np.zeros((P, B + 1), dtype=np.int64)
    cs[:, 1:] = np.cumsum(S, axis=1)
    W = np.empty((P, B), dtype=np.int64)
    for b in range(B):
        b0 = max(0, b - delta)
        b1 = min(B - 1, b + delta)
        W[:, b] = cs[:, b1 + 1] - cs[:, b0]
    return W


def derive(C: np.ndarray, S1: np.ndarray, S2: np.ndarray,
           n_frames: int, delta: int) -> Dict[str, np.ndarray]:
    """
    Compute A, net, CAR, g2 from coincidences C and bin-resolved singles S1,S2.

        A[i,j]   = ( Σ_b S1[i,b]·S2w[j,b] ) / N_frames      (S2w = ±delta box-sum)
                 = (S1 @ S2w.T) / N_frames
        net      = C − A
        CAR[i,j] = C / A                                    (bin-resolved ratio)
        g2[i,j]  = C · N_frames / (S1ₜₒₜ[i]·S2ₜₒₜ[j])       (textbook normalised)

    CAR uses the bin-resolved same-window accidental (the stricter, physically
    matched background). g2 is the standard second-order coherence normalised by
    the marginal singles (→1 for uncorrelated light). They agree closely at Δ=0
    and diverge as Δ grows (CAR’s denominator stays same-bin; g2’s does not).
    Division by zero → 0 where C==0, +inf where C>0 (np.errstate-guarded).
    """
    Sf = S1.astype(np.float64)
    S2w = _box_sum_bins(S2, delta).astype(np.float64)
    A = (Sf @ S2w.T) / max(n_frames, 1)               # [1024,1024]
    Cf = C.astype(np.float64)
    net = Cf - A

    with np.errstate(divide="ignore", invalid="ignore"):
        CAR = np.where(A > 0, Cf / A, np.where(Cf > 0, np.inf, 0.0))
        s1t = S1.sum(axis=1).astype(np.float64)        # [1024]
        s2t = S2.sum(axis=1).astype(np.float64)
        denom = np.outer(s1t, s2t)
        g2 = np.where(denom > 0, Cf * n_frames / denom,
                      np.where(Cf > 0, np.inf, 0.0))
    return {"A": A, "net": net, "CAR": CAR, "g2": g2}


# ═══════════════════════════════════════════════════════════════════════════════
# 5 · REPORTING  (top pairs, marginal maps, save, plots)
# ═══════════════════════════════════════════════════════════════════════════════

def flat_to_rc(i: int) -> Tuple[int, int]:
    return i // N_COLS, i % N_COLS


def top_pairs(C, A, net, CAR, g2, top_k: int, min_coinc: int = 1) -> List[Dict]:
    """Rank surviving (i,j) pixel pairs by net = C − A (signal above background)."""
    flat = net.ravel().copy()
    flat[C.ravel() < min_coinc] = -np.inf            # drop pairs below the count floor
    order = np.argsort(flat)[::-1][:top_k]
    out = []
    for f in order:
        if not np.isfinite(flat[f]):
            break
        i, j = f // N_PIX, f % N_PIX
        ra, ca = flat_to_rc(i)
        rb, cb = flat_to_rc(j)
        out.append({
            "rank": len(out) + 1,
            "a_row": ra, "a_col": ca, "b_row": rb, "b_col": cb,
            "C": int(C[i, j]), "A": float(A[i, j]), "net": float(net[i, j]),
            "CAR": float(CAR[i, j]), "g2": float(g2[i, j]),
        })
    return out


def marginal_maps(C: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-pixel coincidence images: total coincidences seen by each A / B pixel."""
    cmap_a = C.sum(axis=1).reshape(N_ROWS, N_COLS)   # Σ_j C[i,j]  (Sensor 1)
    cmap_b = C.sum(axis=0).reshape(N_ROWS, N_COLS)   # Σ_i C[i,j]  (Sensor 2)
    return cmap_a, cmap_b


def save_npz(path: Path, C, S1, S2, derived, n_frames, delta, lo, hi,
             tdc_mode, align_info):
    np.savez_compressed(
        path,
        C=C, A=derived["A"], net=derived["net"], CAR=derived["CAR"],
        g2=derived["g2"], S1=S1, S2=S2,
        n_frames=np.int64(n_frames), delta=np.int64(delta),
        tdc_lo=np.int64(lo), tdc_hi=np.int64(hi), tdc_mode=str(tdc_mode),
        pixel_axis="row*32+col", match_method=str(align_info.get("method", "")),
        sync_step=np.int64(align_info.get("sync_step", 0)),
        offset_a=np.int64(align_info.get("offset_a", 0)),
        offset_b=np.int64(align_info.get("offset_b", 0)),
    )


def export_tables(prefix: Path, pairs: List[Dict], summary: Dict):
    """Write the top-pairs table + scalar summary to .csv and .xlsx (openpyxl)."""
    import csv
    cols = ["rank", "a_row", "a_col", "b_row", "b_col", "C", "A", "net", "CAR", "g2"]
    csv_path = prefix.with_suffix(".csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# CPI-EP cross-sensor g2 — top correlated pixel pairs"])
        for k, v in summary.items():
            w.writerow([f"# {k}", v])
        w.writerow(cols)
        for p in pairs:
            w.writerow([p[c] for c in cols])

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
    except ImportError:
        logger.warning("  openpyxl not available — wrote .csv only (skipped .xlsx).")
        return csv_path, None

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = "CPI-EP cross-sensor g2 — run summary"
    ws["A1"].font = Font(bold=True)
    r = 3
    for k, v in summary.items():
        ws.cell(r, 1, k); ws.cell(r, 2, v); r += 1
    ws2 = wb.create_sheet("TopPairs")
    for c, name in enumerate(cols, 1):
        ws2.cell(1, c, name).font = Font(bold=True)
    for ri, p in enumerate(pairs, 2):
        for c, name in enumerate(cols, 1):
            ws2.cell(ri, c, p[name])
    xlsx_path = prefix.with_suffix(".xlsx")
    wb.save(xlsx_path)
    return csv_path, xlsx_path


def make_plots(prefix: Path, C, CAR, pairs):
    """Heatmaps + marginal maps + conjugate map + CAR histogram (matplotlib/Agg)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("  matplotlib not available — skipping plots.")
        return None

    cmap_a, cmap_b = marginal_maps(C)
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))

    im0 = ax[0, 0].imshow(np.log1p(C), aspect="auto", cmap="inferno")
    ax[0, 0].set_title("log(1+C): 1024×1024 coincidences (S1-pixel × S2-pixel)")
    ax[0, 0].set_xlabel("Sensor 2 flat pixel"); ax[0, 0].set_ylabel("Sensor 1 flat pixel")
    fig.colorbar(im0, ax=ax[0, 0], fraction=0.046)

    im1 = ax[0, 1].imshow(cmap_a, cmap="viridis")
    ax[0, 1].set_title("Sensor 1 coincidence image  Σ_j C[i,j]")
    fig.colorbar(im1, ax=ax[0, 1], fraction=0.046)

    im2 = ax[1, 0].imshow(cmap_b, cmap="viridis")
    ax[1, 0].set_title("Sensor 2 coincidence image  Σ_i C[i,j]")
    fig.colorbar(im2, ax=ax[1, 0], fraction=0.046)

    if pairs:
        p = pairs[0]
        i = p["a_row"] * N_COLS + p["a_col"]
        conj = C[i, :].reshape(N_ROWS, N_COLS)
        im3 = ax[1, 1].imshow(conj, cmap="magma")
        ax[1, 1].set_title(f"Conjugate map of top S1 pixel ({p['a_row']},{p['a_col']})")
        fig.colorbar(im3, ax=ax[1, 1], fraction=0.046)
    else:
        ax[1, 1].axis("off")

    fig.tight_layout()
    png = prefix.parent / f"{prefix.name}_maps.png"
    fig.savefig(png, dpi=130)
    plt.close(fig)

    finite = CAR[np.isfinite(CAR) & (CAR > 0)]
    if finite.size:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        ax2.hist(finite.ravel(), bins=80)
        ax2.axvline(1.0, color="r", ls="--", label="CAR = 1 (uncorrelated)")
        ax2.set_xlabel("CAR = C/A"); ax2.set_ylabel("pixel-pair count")
        ax2.set_title("Distribution of CAR over pixel pairs"); ax2.legend()
        fig2.tight_layout()
        png2 = prefix.parent / f"{prefix.name}_CAR_hist.png"
        fig2.savefig(png2, dpi=130)
        plt.close(fig2)
    return png


# ═══════════════════════════════════════════════════════════════════════════════
# 6 · DRIVER
# ═══════════════════════════════════════════════════════════════════════════════

def run(dir_a: str, dir_b: str, deltas: List[int], tdc_mode: str = "valid",
        match: str = "aligned", max_files: Optional[int] = None,
        out_prefix: str = "cpi_ep_g2", top_k: int = 20,
        mask_b: Optional[List[Tuple[int, int]]] = DEFAULT_MASK_B,
        make_plot: bool = True) -> Dict:
    """
    Full pipeline. Importable: returns {delta: {C,S1,S2,...,pairs}} for each delta.
    """
    lo, hi = (1, 254) if tdc_mode == "valid" else (0, 255)

    logger.info("=" * 70)
    logger.info("CPI-EP cross-sensor g2  |  match=%s  tdc_mode=%s (codes %d..%d)  deltas=%s",
                match, tdc_mode, lo, hi, deltas)
    logger.info("=" * 70)

    t0 = time.time()
    data_a = load_sensor(dir_a, max_files, None)     # Sensor 1: no mask
    data_b = load_sensor(dir_b, max_files, mask_b)   # Sensor 2: stuck pixel (16,24) masked (invariant #4)
    logger.info("Loaded: Sensor 1 = %d frames / %d events;  Sensor 2 = %d frames / %d events  (%.1fs)",
                data_a["n_frames"], len(data_a["rows"]),
                data_b["n_frames"], len(data_b["rows"]), time.time() - t0)
    if mask_b:
        logger.info("Sensor 2 pixel mask applied: %s", mask_b)

    idx_a, idx_b, ainfo = align_pairs(data_a, data_b, method=match)
    logger.info("Alignment (%s): %d matched pairs", match, ainfo["n_matched"])
    if "offset_a" in ainfo:
        logger.info("  sync_step=%d ticks  offset_a=%+d  offset_b=%+d",
                    ainfo["sync_step"], ainfo["offset_a"], ainfo["offset_b"])
    if "ts_delta_std" in ainfo:
        logger.info("  TS cross-check on matches: mean=%+.0f std=%.0f max|Δ|=%d ticks",
                    ainfo["ts_delta_mean"], ainfo["ts_delta_std"], ainfo["ts_delta_max"])
    n_frames = ainfo["n_matched"]

    results: Dict = {}
    for delta in deltas:
        logger.info("-" * 70)
        logger.info("Δ = %d bins  (±%d × 205 ps ≈ ±%.2f ns coincidence window)",
                    delta, delta, delta * 0.205)
        tk = time.time()
        C, S1, S2 = accumulate(data_a, data_b, idx_a, idx_b, delta, lo, hi)
        d = derive(C, S1, S2, n_frames, delta)
        pairs = top_pairs(C, d["A"], d["net"], d["CAR"], d["g2"], top_k)
        logger.info("  Σ C = %d coincidences  |  Σ A = %.1f accidentals  |  kernel %.1fs",
                    int(C.sum()), float(d["A"].sum()), time.time() - tk)
        if pairs:
            p = pairs[0]
            logger.info("  Top pair: S1(%d,%d) ↔ S2(%d,%d)  C=%d  A=%.2f  net=%.1f  CAR=%.2f  g2=%.2f",
                        p["a_row"], p["a_col"], p["b_row"], p["b_col"],
                        p["C"], p["A"], p["net"], p["CAR"], p["g2"])

        # ── Save artefacts (suffix encodes delta + mode) ──
        tag = f"{out_prefix}_{match}_{tdc_mode}_d{delta}"
        base = Path(tag)
        save_npz(base.with_suffix(".npz"), C, S1, S2, d, n_frames, delta, lo, hi, tdc_mode, ainfo)
        np.save(base.with_name(f"{tag}_C_4d.npy"),
                C.reshape(N_ROWS, N_COLS, N_ROWS, N_COLS))   # explicit [32,32,32,32]
        summary = {
            "match_method": match, "tdc_mode": tdc_mode, "tdc_lo": lo, "tdc_hi": hi,
            "delta_bins": delta, "n_matched_frames": n_frames,
            "sync_step": ainfo.get("sync_step", ""), "offset_a": ainfo.get("offset_a", ""),
            "offset_b": ainfo.get("offset_b", ""), "sum_C": int(C.sum()),
            "sum_A": float(d["A"].sum()),
        }
        csv_p, xlsx_p = export_tables(base, pairs, summary)
        png = make_plots(base, C, d["CAR"], pairs) if make_plot else None
        logger.info("  Wrote: %s.npz, %s_C_4d.npy, %s%s%s",
                    tag, tag, csv_p.name,
                    f", {xlsx_p.name}" if xlsx_p else "",
                    f", {png.name} (+CAR hist)" if png else "")

        results[delta] = {"C": C, "S1": S1, "S2": S2, **d,
                          "pairs": pairs, "align_info": ainfo}
    logger.info("=" * 70)
    logger.info("Done in %.1fs", time.time() - t0)
    return results


def _parse_deltas(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip() != ""]


def main() -> int:
    ap = argparse.ArgumentParser(
        description="CPI-EP fine TDC binning + cross-sensor g2 tensor",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__,
    )
    ap.add_argument("--dir-a", required=True, help="Sensor 1 directory (SuperEllen_zip*.bin)")
    ap.add_argument("--dir-b", required=True, help="Sensor 2 directory (SuperEllen_zip*.bin)")
    ap.add_argument("--match", choices=["timestamp", "aligned"], default="aligned",
                    help="Cross-sensor matching strategy (default: aligned)")
    ap.add_argument("--delta", type=str, default="0",
                    help="Comma-separated ±bin windows, e.g. '0' or '0,10' (default: 0)")
    ap.add_argument("--tdc-mode", choices=["valid", "raw"], default="valid",
                    help="valid = codes 1..254 (default); raw = full 0..255")
    ap.add_argument("--max-files", type=int, default=None, help="Limit .bin files per sensor")
    ap.add_argument("--top-k", type=int, default=20, help="Number of top pixel pairs to export")
    ap.add_argument("--out-prefix", type=str, default="cpi_ep_g2", help="Output filename prefix")
    ap.add_argument("--no-mask", action="store_true",
                    help="Do NOT mask Sensor 2 pixel (16,24) [invariant #4 — discouraged]")
    ap.add_argument("--no-plots", action="store_true", help="Skip matplotlib plots")
    args = ap.parse_args()

    for label, d in [("Sensor 1", args.dir_a), ("Sensor 2", args.dir_b)]:
        if not Path(d).is_dir():
            ap.error(f"{label} directory not found: {d}")
    deltas = _parse_deltas(args.delta)
    if not deltas:
        ap.error("--delta produced no values")

    run(
        args.dir_a, args.dir_b, deltas,
        tdc_mode=args.tdc_mode, match=args.match, max_files=args.max_files,
        out_prefix=args.out_prefix, top_k=args.top_k,
        mask_b=None if args.no_mask else DEFAULT_MASK_B,
        make_plot=not args.no_plots,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

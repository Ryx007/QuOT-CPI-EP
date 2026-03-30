"""
SuperEllen CPI — Data Processing Pipeline
===========================================
Direct Python translation of ReadZipData.m with performance optimizations.

Modules:
    BinaryParser     — reads the SuperEllen compressed binary format
    FrameMatcher     — timestamp-based frame pairing between sensors
    CoincidenceEngine — TDC coincidence matrix accumulation
    FileReader       — reads saved .bin files (offline analysis)

The compressed binary format per chunk:
    [frame_count: uint32]
    [frame_ids:   uint32 × frame_count]
    [timestamps:  uint64 × frame_count]
    [pixel_counts: uint32 × frame_count]
    [rows: uint8 × total_photons]     (total_photons = sum(pixel_counts))
    [cols: uint8 × total_photons]
    [tdcs: uint8 × total_photons]
"""

import struct
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
from scipy import sparse

logger = logging.getLogger(__name__)

# Type alias for parsed frame data
FrameData = Tuple[np.ndarray, np.ndarray, np.ndarray,
                  np.ndarray, np.ndarray, np.ndarray]
# (frame_ids, timestamps, pixel_counts, rows, cols, tdcs)


# Try to import Numba for JIT acceleration — graceful fallback if unavailable
try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    # Provide no-op decorator so code still runs without Numba
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator
    prange = range
    logger.warning("Numba not available — processing will use pure NumPy (slower)")


# ═══════════════════════════════════════════════════════════════════════════════
# Binary Parser
# ═══════════════════════════════════════════════════════════════════════════════

class BinaryParser:
    """
    Parses the SuperEllen compressed binary data format.
    Handles both live USB data (bytes) and saved .bin files.

    Equivalent to the inner while(1) loop in ReadZipData.m.
    """

    FRAME_SIZE_1D = 32
    FRAME_SIZE_2D = 32 * 32  # 1024 pixels

    @staticmethod
    def parse_chunk(data: bytes, offset: int = 0) -> Tuple[FrameData, int]:
        """
        Parse one chunk from the binary data stream.

        Args:
            data: raw bytes from BTPipeOut or file
            offset: byte offset into data to start reading

        Returns:
            (frame_data_tuple, new_offset)
            frame_data_tuple = (frame_ids, timestamps, pixel_counts, rows, cols, tdcs)

        Raises:
            ValueError: if data is truncated
        """
        pos = offset

        # Frame count (uint32)
        if pos + 4 > len(data):
            raise ValueError("Truncated data: cannot read frame_count")
        frame_count = struct.unpack_from('<I', data, pos)[0]
        pos += 4

        if frame_count == 0:
            empty = np.array([], dtype=np.uint32)
            return (empty, np.array([], dtype=np.uint64), empty,
                    np.array([], dtype=np.uint8), np.array([], dtype=np.uint8),
                    np.array([], dtype=np.uint8)), pos

        # Frame IDs (uint32 × frame_count)
        n_bytes = frame_count * 4
        if pos + n_bytes > len(data):
            raise ValueError(f"Truncated: need {n_bytes} bytes for frame_ids")
        frame_ids = np.frombuffer(data, dtype=np.uint32, count=frame_count, offset=pos)
        pos += n_bytes

        # Timestamps (uint64 × frame_count)
        n_bytes = frame_count * 8
        if pos + n_bytes > len(data):
            raise ValueError(f"Truncated: need {n_bytes} bytes for timestamps")
        timestamps = np.frombuffer(data, dtype=np.uint64, count=frame_count, offset=pos)
        pos += n_bytes

        # Pixel counts per frame (uint32 × frame_count)
        n_bytes = frame_count * 4
        if pos + n_bytes > len(data):
            raise ValueError(f"Truncated: need {n_bytes} bytes for pixel_counts")
        pixel_counts = np.frombuffer(data, dtype=np.uint32, count=frame_count, offset=pos)
        pos += n_bytes

        total_photons = int(pixel_counts.sum())

        if total_photons == 0:
            return (frame_ids, timestamps, pixel_counts,
                    np.array([], dtype=np.uint8),
                    np.array([], dtype=np.uint8),
                    np.array([], dtype=np.uint8)), pos

        # Row addresses (uint8 × total_photons)
        if pos + total_photons > len(data):
            raise ValueError(f"Truncated: need {total_photons} bytes for rows")
        rows = np.frombuffer(data, dtype=np.uint8, count=total_photons, offset=pos)
        pos += total_photons

        # Column addresses (uint8 × total_photons)
        if pos + total_photons > len(data):
            raise ValueError(f"Truncated: need {total_photons} bytes for cols")
        cols = np.frombuffer(data, dtype=np.uint8, count=total_photons, offset=pos)
        pos += total_photons

        # TDC values (uint8 × total_photons)
        if pos + total_photons > len(data):
            raise ValueError(f"Truncated: need {total_photons} bytes for tdcs")
        tdcs = np.frombuffer(data, dtype=np.uint8, count=total_photons, offset=pos)
        pos += total_photons

        return (frame_ids, timestamps, pixel_counts, rows, cols, tdcs), pos

    @staticmethod
    def parse_all_chunks(data: bytes) -> FrameData:
        """
        Parse all chunks in a data buffer, concatenating results.
        Equivalent to the inner while(1)/feof loop in ReadZipData.m.
        """
        all_ids, all_ts, all_pc = [], [], []
        all_rows, all_cols, all_tdcs = [], [], []

        pos = 0
        while pos < len(data):
            try:
                (ids, ts, pc, rows, cols, tdcs), pos = BinaryParser.parse_chunk(data, pos)
                if len(ids) > 0:
                    all_ids.append(ids)
                    all_ts.append(ts)
                    all_pc.append(pc)
                    if len(rows) > 0:
                        all_rows.append(rows)
                        all_cols.append(cols)
                        all_tdcs.append(tdcs)
            except (ValueError, struct.error):
                break

        if not all_ids:
            return (np.array([], dtype=np.uint32), np.array([], dtype=np.uint64),
                    np.array([], dtype=np.uint32), np.array([], dtype=np.uint8),
                    np.array([], dtype=np.uint8), np.array([], dtype=np.uint8))

        return (
            np.concatenate(all_ids),
            np.concatenate(all_ts),
            np.concatenate(all_pc),
            np.concatenate(all_rows) if all_rows else np.array([], dtype=np.uint8),
            np.concatenate(all_cols) if all_cols else np.array([], dtype=np.uint8),
            np.concatenate(all_tdcs) if all_tdcs else np.array([], dtype=np.uint8),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Pixel Mask
# ═══════════════════════════════════════════════════════════════════════════════

class PixelMaskFilter:
    """
    Applies pixel masking to remove known bad pixels from frame data.
    Implements the software-side fix for the stuck SRAM bit at (16,24)
    on Sensor 2.
    """

    def __init__(self, bad_pixels: Optional[List[Tuple[int, int]]] = None):
        """
        Args:
            bad_pixels: list of (row, col) tuples to mask out
        """
        self._mask = np.zeros(1024, dtype=bool)  # flat pixel index mask
        if bad_pixels:
            for r, c in bad_pixels:
                self._mask[r * 32 + c] = True
            logger.info(f"Pixel mask: {len(bad_pixels)} pixel(s) masked: {bad_pixels}")

    def apply(self, rows: np.ndarray, cols: np.ndarray, tdcs: np.ndarray,
              pixel_counts: np.ndarray) -> Tuple[np.ndarray, np.ndarray,
                                                  np.ndarray, np.ndarray]:
        """
        Remove events from masked pixels.

        Returns:
            (filtered_rows, filtered_cols, filtered_tdcs, adjusted_pixel_counts)
        """
        if not self._mask.any():
            return rows, cols, tdcs, pixel_counts

        flat_idx = rows.astype(np.int32) * 32 + cols.astype(np.int32)
        keep = ~self._mask[flat_idx]

        # Adjust pixel_counts per frame
        # Build a frame index for each photon event
        frame_indices = np.repeat(np.arange(len(pixel_counts)), pixel_counts)
        removed_per_frame = np.bincount(
            frame_indices[~keep],
            minlength=len(pixel_counts)
        ).astype(np.uint32)
        adjusted_counts = pixel_counts - removed_per_frame

        return rows[keep], cols[keep], tdcs[keep], adjusted_counts

    @property
    def mask_array(self) -> np.ndarray:
        """Return 32×32 boolean mask (True = masked)."""
        return self._mask.reshape(32, 32)


# ═══════════════════════════════════════════════════════════════════════════════
# Frame Accumulator (builds intensity maps and histograms)
# ═══════════════════════════════════════════════════════════════════════════════

class FrameAccumulator:
    """
    Accumulates frame data into intensity maps and per-pixel TDC histograms.
    Equivalent to the bottom half of the Controls tab in LabView:
    - Accumulated photon counts (32×32 heatmap)
    - Histogram of pixel timestamps (per-pixel TDC distribution)
    """

    def __init__(self, tdc_range: int = 255):
        self.tdc_range = tdc_range
        self.reset()

    def reset(self):
        """Clear all accumulated data."""
        self.intensity_map = np.zeros((32, 32), dtype=np.int64)
        self.total_counts = 0
        self.frame_count = 0
        self.tdc_histogram_all = np.zeros(self.tdc_range, dtype=np.int64)
        self.tdc_histograms_per_pixel = np.zeros((32, 32, self.tdc_range), dtype=np.int64)

    def accumulate(self, rows: np.ndarray, cols: np.ndarray, tdcs: np.ndarray,
                   pixel_counts: np.ndarray):
        """Add new frame data to running accumulators."""
        n_frames = len(pixel_counts)
        n_photons = len(rows)

        if n_photons == 0:
            self.frame_count += n_frames
            return

        # Intensity map: count photon detections per pixel
        np.add.at(self.intensity_map, (rows, cols), 1)

        # Total counts
        self.total_counts += n_photons
        self.frame_count += n_frames

        # TDC histogram (all pixels combined)
        valid_tdc = tdcs[(tdcs > 0) & (tdcs < self.tdc_range)]
        if len(valid_tdc) > 0:
            hist, _ = np.histogram(valid_tdc, bins=np.arange(self.tdc_range + 1))
            self.tdc_histogram_all += hist

        # Per-pixel TDC histograms
        valid_mask = (tdcs > 0) & (tdcs < self.tdc_range)
        if valid_mask.any():
            vr, vc, vt = rows[valid_mask], cols[valid_mask], tdcs[valid_mask]
            np.add.at(self.tdc_histograms_per_pixel, (vr, vc, vt), 1)

    @property
    def counts_per_pixel_per_frame(self) -> float:
        if self.frame_count == 0:
            return 0.0
        return self.total_counts / (1024 * self.frame_count)

    def get_pixel_histogram(self, row: int, col: int) -> np.ndarray:
        """Get TDC histogram for a specific pixel."""
        return self.tdc_histograms_per_pixel[row, col, :]


# ═══════════════════════════════════════════════════════════════════════════════
# Frame Matcher (dual-sensor timestamp alignment)
# ═══════════════════════════════════════════════════════════════════════════════

class FrameMatcher:
    """
    Matches frames between two sensors by timestamp.
    Equivalent to the Processing data section of ReadZipData.m:
        while processingFlag
            if frmTsZip1(frm_i1) == frmTsZip2(frm_i2) ...
    """

    @staticmethod
    def match_by_timestamp(ts_a: np.ndarray, ts_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find frame indices where timestamps match exactly.
        Both arrays must be sorted (they are, from the FPGA).

        Returns:
            (indices_a, indices_b) — paired frame indices

        This is the merge-sort walk from the MATLAB script.
        """
        if len(ts_a) == 0 or len(ts_b) == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        if HAS_NUMBA:
            return _match_timestamps_numba(ts_a, ts_b)
        else:
            return _match_timestamps_numpy(ts_a, ts_b)

    @staticmethod
    def match_by_frame_id(ids_a: np.ndarray, ids_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Match frames by frame ID (assumes hardware-synchronized trigger
        producing identical frame IDs on both boards).

        Returns:
            (indices_a, indices_b) — paired frame indices
        """
        common = np.intersect1d(ids_a, ids_b, assume_unique=True)
        if len(common) == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        idx_a = np.searchsorted(ids_a, common)
        idx_b = np.searchsorted(ids_b, common)
        return idx_a, idx_b


def _match_timestamps_numpy(ts_a, ts_b):
    """Pure NumPy timestamp matching (fallback without Numba)."""
    idx_a, idx_b = [], []
    i, j = 0, 0
    while i < len(ts_a) and j < len(ts_b):
        if ts_a[i] == ts_b[j]:
            idx_a.append(i)
            idx_b.append(j)
            i += 1
            j += 1
        elif ts_a[i] < ts_b[j]:
            i += 1
        else:
            j += 1
    return np.array(idx_a, dtype=np.int64), np.array(idx_b, dtype=np.int64)


if HAS_NUMBA:
    @njit
    def _match_timestamps_numba(ts_a, ts_b):
        """Numba-accelerated timestamp matching."""
        max_len = min(len(ts_a), len(ts_b))
        idx_a = np.empty(max_len, dtype=np.int64)
        idx_b = np.empty(max_len, dtype=np.int64)
        count = 0
        i, j = 0, 0
        while i < len(ts_a) and j < len(ts_b):
            if ts_a[i] == ts_b[j]:
                idx_a[count] = i
                idx_b[count] = j
                count += 1
                i += 1
                j += 1
            elif ts_a[i] < ts_b[j]:
                i += 1
            else:
                j += 1
        return idx_a[:count], idx_b[:count]


# ═══════════════════════════════════════════════════════════════════════════════
# Coincidence Engine
# ═══════════════════════════════════════════════════════════════════════════════

class CoincidenceEngine:
    """
    Computes TDC coincidence matrices between two sensors.
    Equivalent to the tempCorrAll and tempCorrPix calculations in ReadZipData.m.

    The full-array coincidence matrix is 255×255 (TDC code of sensor A vs sensor B).
    The per-pixel coincidence matrix is also 255×255 for a selected pixel pair.
    """

    def __init__(self, tdc_range: int = 255):
        self.tdc_range = tdc_range
        self.reset()

    def reset(self):
        self.corr_all = np.zeros((self.tdc_range, self.tdc_range), dtype=np.int64)
        self.corr_pixel = np.zeros((self.tdc_range, self.tdc_range), dtype=np.int64)
        self.matched_frames = 0
        self.selected_pixel_a = (12, 22)  # default from MATLAB: peakLoc1
        self.selected_pixel_b = (14, 18)  # default from MATLAB: peakLoc2

    def set_pixel_pair(self, pixel_a: Tuple[int, int], pixel_b: Tuple[int, int]):
        """Set the pixel pair for per-pixel coincidence analysis."""
        self.selected_pixel_a = pixel_a
        self.selected_pixel_b = pixel_b
        self.corr_pixel = np.zeros((self.tdc_range, self.tdc_range), dtype=np.int64)

    def accumulate_frame_pair(self,
                              rows_a: np.ndarray, cols_a: np.ndarray, tdcs_a: np.ndarray,
                              rows_b: np.ndarray, cols_b: np.ndarray, tdcs_b: np.ndarray):
        """
        Accumulate coincidences for one matched frame pair.

        This is the inner loop of the MATLAB processing section:
            tempCorrAll(frmZip1(nonzero, frm_i1), frmZip2(nonzero, frm_i2)) += 1
        """
        if len(tdcs_a) == 0 or len(tdcs_b) == 0:
            self.matched_frames += 1
            return

        # Full-array coincidence: outer product of TDC values
        # For every photon in sensor A and every photon in sensor B
        # in this frame, increment corr_all[tdc_a, tdc_b]
        valid_a = tdcs_a[(tdcs_a > 0) & (tdcs_a < self.tdc_range)]
        valid_b = tdcs_b[(tdcs_b > 0) & (tdcs_b < self.tdc_range)]

        if len(valid_a) > 0 and len(valid_b) > 0:
            np.add.at(self.corr_all, (
                np.repeat(valid_a, len(valid_b)),
                np.tile(valid_b, len(valid_a))
            ), 1)

        # Per-pixel coincidence
        pa = self.selected_pixel_a
        pb = self.selected_pixel_b

        mask_a = (rows_a == pa[0]) & (cols_a == pa[1])
        mask_b = (rows_b == pb[0]) & (cols_b == pb[1])

        pix_tdc_a = tdcs_a[mask_a]
        pix_tdc_b = tdcs_b[mask_b]

        if len(pix_tdc_a) > 0 and len(pix_tdc_b) > 0:
            va = pix_tdc_a[(pix_tdc_a > 0) & (pix_tdc_a < self.tdc_range)]
            vb = pix_tdc_b[(pix_tdc_b > 0) & (pix_tdc_b < self.tdc_range)]
            if len(va) > 0 and len(vb) > 0:
                np.add.at(self.corr_pixel, (
                    np.repeat(va, len(vb)),
                    np.tile(vb, len(va))
                ), 1)

        self.matched_frames += 1

    @property
    def delta_tdc_histogram(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the ΔT histogram from the per-pixel coincidence matrix.
        Equivalent to: histcounts(frmPix1 - frmPix2, -100:1:100)
        """
        edges = np.arange(-100, 101)
        # Sum along the diagonal direction of the correlation matrix
        delta = np.zeros(len(edges) - 1, dtype=np.int64)
        for i in range(self.tdc_range):
            for j in range(self.tdc_range):
                d = i - j
                if -100 <= d < 100:
                    delta[d + 100] += self.corr_pixel[i, j]
        return edges[:-1], delta


# ═══════════════════════════════════════════════════════════════════════════════
# File Reader (offline analysis of saved .bin files)
# ═══════════════════════════════════════════════════════════════════════════════

class FileReader:
    """
    Reads saved SuperEllen_zip*.bin files for offline analysis.
    Equivalent to the outer for loop in ReadZipData.m.
    """

    @staticmethod
    def read_sensor_files(directory: str, max_files: Optional[int] = None,
                          mask: Optional[PixelMaskFilter] = None) -> FrameData:
        """
        Read all SuperEllen_zip*.bin files from a directory.

        Args:
            directory: path to sensor data directory
            max_files: limit number of files to read (None = all)
            mask: optional pixel mask to apply during reading

        Returns:
            Concatenated FrameData tuple
        """
        dir_path = Path(directory)
        files = sorted(dir_path.glob('SuperEllen_zip*.bin'))

        if max_files is not None:
            files = files[:max_files]

        logger.info(f"Reading {len(files)} files from {directory}")

        all_ids, all_ts, all_pc = [], [], []
        all_rows, all_cols, all_tdcs = [], [], []

        for i, fpath in enumerate(files):
            logger.info(f"  {i+1}/{len(files)}: {fpath.name}")
            data = fpath.read_bytes()
            ids, ts, pc, rows, cols, tdcs = BinaryParser.parse_all_chunks(data)

            if len(ids) > 0:
                if mask is not None and len(rows) > 0:
                    rows, cols, tdcs, pc = mask.apply(rows, cols, tdcs, pc)

                all_ids.append(ids)
                all_ts.append(ts)
                all_pc.append(pc)
                if len(rows) > 0:
                    all_rows.append(rows)
                    all_cols.append(cols)
                    all_tdcs.append(tdcs)

        if not all_ids:
            return (np.array([], dtype=np.uint32), np.array([], dtype=np.uint64),
                    np.array([], dtype=np.uint32), np.array([], dtype=np.uint8),
                    np.array([], dtype=np.uint8), np.array([], dtype=np.uint8))

        return (
            np.concatenate(all_ids),
            np.concatenate(all_ts),
            np.concatenate(all_pc),
            np.concatenate(all_rows) if all_rows else np.array([], dtype=np.uint8),
            np.concatenate(all_cols) if all_cols else np.array([], dtype=np.uint8),
            np.concatenate(all_tdcs) if all_tdcs else np.array([], dtype=np.uint8),
        )

    @staticmethod
    def build_sparse_frames(ids: np.ndarray, pixel_counts: np.ndarray,
                            rows: np.ndarray, cols: np.ndarray,
                            tdcs: np.ndarray) -> sparse.csc_matrix:
        """
        Build a sparse frame matrix matching the MATLAB frmZip1/frmZip2.

        Returns:
            scipy.sparse.csc_matrix of shape (1024, n_frames)
            where entry [pixel_addr, frame_idx] = TDC value
        """
        n_frames = len(ids)
        total = len(rows)

        if total == 0:
            return sparse.csc_matrix((1024, n_frames), dtype=np.float64)

        # Pixel addresses: row * 32 + col (matching MATLAB's frmRowTmp*32+frmColTmp+1)
        # NOTE: MATLAB uses 1-indexed (+1); Python uses 0-indexed
        pixel_addrs = rows.astype(np.int32) * 32 + cols.astype(np.int32)

        # Frame indices for each photon event
        frame_indices = np.repeat(np.arange(n_frames), pixel_counts)

        return sparse.csc_matrix(
            (tdcs.astype(np.float64), (pixel_addrs, frame_indices)),
            shape=(1024, n_frames)
        )

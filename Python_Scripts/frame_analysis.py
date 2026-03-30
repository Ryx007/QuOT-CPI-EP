"""
SuperEllen CPI — Frame-Level Analysis Module
==============================================
Provides indexed random access to individual frames, per-frame coincidence
detection, and running coincidence statistics.

The key insight: at 0.8% PDE at 810 nm with sparse SPDC flux, most frames
contain 0–2 photon events. True coincidences (both signal and idler detected
in the same frame with matching TDC codes) are extremely rare. This module
enables frame-by-frame inspection to:

    1. Verify optical alignment by checking which pixels fire
    2. Confirm that correlated photon pairs exist before long acquisitions
    3. Distinguish true coincidences from accidentals
    4. Measure the coincidence-to-accidentals ratio (CAR)
    5. Monitor the per-frame coincidence probability in real time

Architecture:
    FrameStore          — indexed storage for random access to any frame
    FramePairAnalyzer   — per-frame coincidence detection and classification
    CoincidenceTracker  — running statistics on coincidence rates
    FrameExporter       — export individual frames or ranges to CSV/HDF5

A single Frame is represented as:
    FrameRecord(frame_id, timestamp, n_photons, rows[], cols[], tdcs[])

A matched FramePair adds coincidence analysis:
    FramePairRecord(frame_a, frame_b, coincidences[], delta_tdc[], is_coincident)
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict
from collections import deque
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Data Structures
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class FrameRecord:
    """A single frame from one sensor."""
    frame_id: int
    timestamp: int            # uint64 FPGA clock ticks
    n_photons: int
    rows: np.ndarray          # uint8[n_photons]
    cols: np.ndarray          # uint8[n_photons]
    tdcs: np.ndarray          # uint8[n_photons]
    sensor_id: int = 1        # 1 or 2

    @property
    def pixel_addresses(self) -> np.ndarray:
        """Flat pixel indices (row * 32 + col)."""
        return self.rows.astype(np.int32) * 32 + self.cols.astype(np.int32)

    @property
    def is_empty(self) -> bool:
        return self.n_photons == 0

    @property
    def pixel_map(self) -> np.ndarray:
        """32×32 array: 0 = no detection, nonzero = TDC code."""
        m = np.zeros((32, 32), dtype=np.uint8)
        if self.n_photons > 0:
            m[self.rows, self.cols] = self.tdcs
        return m

    @property
    def hit_map(self) -> np.ndarray:
        """32×32 boolean: True where a photon was detected."""
        m = np.zeros((32, 32), dtype=bool)
        if self.n_photons > 0:
            m[self.rows, self.cols] = True
        return m

    def photon_at(self, row: int, col: int) -> Optional[int]:
        """Return TDC code at (row, col), or None if no detection."""
        if self.n_photons == 0:
            return None
        mask = (self.rows == row) & (self.cols == col)
        if mask.any():
            return int(self.tdcs[mask][0])
        return None


@dataclass
class CoincidenceEvent:
    """A single coincidence between one photon on each sensor."""
    row_a: int
    col_a: int
    tdc_a: int
    row_b: int
    col_b: int
    tdc_b: int
    delta_tdc: int             # tdc_a - tdc_b

    @property
    def is_spatial_match(self) -> bool:
        """
        Check if the pixel positions are consistent with entangled-pair
        spatial correlations (momentum-anticorrelated, so approximately
        mirror-symmetric about the array centre for a beamsplitter CPI setup).

        This is a rough check — the exact mapping depends on magnification
        and alignment. Override the conjugate mapping for your specific setup.
        """
        # Default: same pixel position (valid for M_a ≈ M_b ≈ 1)
        return self.row_a == self.row_b and self.col_a == self.col_b


@dataclass
class FramePairRecord:
    """A matched frame pair from both sensors with coincidence analysis."""
    frame_a: FrameRecord
    frame_b: FrameRecord
    coincidences: List[CoincidenceEvent] = field(default_factory=list)
    tdc_window: int = 10       # TDC codes (×205 ps ≈ 2 ns default)

    @property
    def n_coincidences(self) -> int:
        return len(self.coincidences)

    @property
    def is_coincident(self) -> bool:
        """At least one photon pair within the TDC coincidence window."""
        return self.n_coincidences > 0

    @property
    def n_photons_a(self) -> int:
        return self.frame_a.n_photons

    @property
    def n_photons_b(self) -> int:
        return self.frame_b.n_photons

    @property
    def both_have_photons(self) -> bool:
        return self.n_photons_a > 0 and self.n_photons_b > 0

    @property
    def classification(self) -> str:
        """
        Classify the frame pair:
            'empty'       — neither sensor detected anything
            'single_a'    — only sensor A detected photons
            'single_b'    — only sensor B detected photons
            'no_coinc'    — both sensors fired but no TDC match
            'coincidence' — at least one TDC-matched pair found
        """
        if self.frame_a.is_empty and self.frame_b.is_empty:
            return 'empty'
        if self.frame_a.is_empty:
            return 'single_b'
        if self.frame_b.is_empty:
            return 'single_a'
        if self.is_coincident:
            return 'coincidence'
        return 'no_coinc'


# ═══════════════════════════════════════════════════════════════════════════════
# Frame Store — indexed random-access storage
# ═══════════════════════════════════════════════════════════════════════════════

class FrameStore:
    """
    Stores parsed frames for random access by frame_id or sequential index.

    The store maintains two parallel lists (sensor A and sensor B) and a
    lookup table from frame_id to list index. During live acquisition, frames
    are appended as they arrive. For offline analysis, all frames from .bin
    files are loaded at once.

    Memory: each frame with N photons costs ~(40 + 3N) bytes.
    At 50 photons/frame average, 1M frames ≈ 190 MB — manageable.
    For longer acquisitions, configure max_frames to use a ring buffer.
    """

    def __init__(self, max_frames: int = 0):
        """
        Args:
            max_frames: maximum frames to keep per sensor.
                        0 = unlimited (store everything).
                        >0 = ring buffer, oldest frames discarded.
        """
        self.max_frames = max_frames

        # Frame storage
        self._frames_a: List[FrameRecord] = []
        self._frames_b: List[FrameRecord] = []

        # Frame ID → index lookup
        self._id_to_idx_a: Dict[int, int] = {}
        self._id_to_idx_b: Dict[int, int] = {}

        # Matched pair cache (lazy, computed on demand)
        self._matched_pairs: Optional[List[Tuple[int, int]]] = None

    def add_frames_from_data(self, sensor_id: int,
                              frame_ids: np.ndarray,
                              timestamps: np.ndarray,
                              pixel_counts: np.ndarray,
                              rows: np.ndarray,
                              cols: np.ndarray,
                              tdcs: np.ndarray):
        """
        Ingest parsed frame data (from BinaryParser output) into the store.
        This is the bridge between the acquisition pipeline and frame-level analysis.
        """
        store = self._frames_a if sensor_id == 1 else self._frames_b
        id_map = self._id_to_idx_a if sensor_id == 1 else self._id_to_idx_b

        offset = 0
        for i in range(len(frame_ids)):
            n = int(pixel_counts[i])
            frame = FrameRecord(
                frame_id=int(frame_ids[i]),
                timestamp=int(timestamps[i]),
                n_photons=n,
                rows=rows[offset:offset + n].copy() if n > 0 else np.array([], dtype=np.uint8),
                cols=cols[offset:offset + n].copy() if n > 0 else np.array([], dtype=np.uint8),
                tdcs=tdcs[offset:offset + n].copy() if n > 0 else np.array([], dtype=np.uint8),
                sensor_id=sensor_id,
            )
            offset += n

            # Ring buffer eviction
            if self.max_frames > 0 and len(store) >= self.max_frames:
                evicted = store.pop(0)
                id_map.pop(evicted.frame_id, None)
                # Rebuild indices (expensive — use deque for production)
                id_map.clear()
                for j, f in enumerate(store):
                    id_map[f.frame_id] = j

            idx = len(store)
            store.append(frame)
            id_map[frame.frame_id] = idx

        # Invalidate matched pair cache
        self._matched_pairs = None

    @property
    def n_frames_a(self) -> int:
        return len(self._frames_a)

    @property
    def n_frames_b(self) -> int:
        return len(self._frames_b)

    def get_frame_a(self, index: int) -> Optional[FrameRecord]:
        """Get sensor A frame by sequential index."""
        if 0 <= index < len(self._frames_a):
            return self._frames_a[index]
        return None

    def get_frame_b(self, index: int) -> Optional[FrameRecord]:
        """Get sensor B frame by sequential index."""
        if 0 <= index < len(self._frames_b):
            return self._frames_b[index]
        return None

    def get_frame_by_id(self, frame_id: int, sensor_id: int) -> Optional[FrameRecord]:
        """Get a frame by its frame_id."""
        id_map = self._id_to_idx_a if sensor_id == 1 else self._id_to_idx_b
        idx = id_map.get(frame_id)
        if idx is not None:
            store = self._frames_a if sensor_id == 1 else self._frames_b
            return store[idx]
        return None

    def get_matched_pair(self, pair_index: int) -> Optional[Tuple[FrameRecord, FrameRecord]]:
        """
        Get the N-th matched frame pair (frames with identical timestamps).
        Builds the match list on first call.
        """
        pairs = self._get_or_build_matched_pairs()
        if 0 <= pair_index < len(pairs):
            idx_a, idx_b = pairs[pair_index]
            return self._frames_a[idx_a], self._frames_b[idx_b]
        return None

    @property
    def n_matched_pairs(self) -> int:
        return len(self._get_or_build_matched_pairs())

    def _get_or_build_matched_pairs(self) -> List[Tuple[int, int]]:
        """Build or return cached matched pair list."""
        if self._matched_pairs is not None:
            return self._matched_pairs

        # Merge-sort match by timestamp (same algorithm as FrameMatcher)
        pairs = []
        i, j = 0, 0
        fa, fb = self._frames_a, self._frames_b

        while i < len(fa) and j < len(fb):
            if fa[i].timestamp == fb[j].timestamp:
                pairs.append((i, j))
                i += 1
                j += 1
            elif fa[i].timestamp < fb[j].timestamp:
                i += 1
            else:
                j += 1

        self._matched_pairs = pairs
        return pairs

    def get_frame_range(self, sensor_id: int, start: int, end: int) -> List[FrameRecord]:
        """Get a range of frames [start, end) by sequential index."""
        store = self._frames_a if sensor_id == 1 else self._frames_b
        return store[start:end]

    def clear(self):
        """Clear all stored frames."""
        self._frames_a.clear()
        self._frames_b.clear()
        self._id_to_idx_a.clear()
        self._id_to_idx_b.clear()
        self._matched_pairs = None


# ═══════════════════════════════════════════════════════════════════════════════
# Frame Pair Analyzer — per-frame coincidence detection
# ═══════════════════════════════════════════════════════════════════════════════

class FramePairAnalyzer:
    """
    Analyzes a single matched frame pair for temporal coincidences.

    For each photon detected on sensor A and each photon detected on sensor B
    in the same frame, checks whether their TDC codes fall within a
    configurable coincidence window (default: ±10 codes ≈ ±2 ns).

    This is the frame-level equivalent of what the MATLAB script does
    across millions of frames — but here you can inspect every single event.
    """

    def __init__(self, tdc_window: int = 10,
                 pixel_mask_b: Optional[np.ndarray] = None):
        """
        Args:
            tdc_window: half-width of the coincidence window in TDC codes.
                        ±10 codes × 205 ps = ±2.05 ns coincidence window.
            pixel_mask_b: 32×32 boolean mask for sensor B bad pixels.
        """
        self.tdc_window = tdc_window
        self._mask_b = pixel_mask_b  # True = masked out

    def analyze(self, frame_a: FrameRecord, frame_b: FrameRecord) -> FramePairRecord:
        """
        Perform coincidence analysis on a single matched frame pair.

        Returns a FramePairRecord containing all coincidence events found.
        """
        result = FramePairRecord(
            frame_a=frame_a,
            frame_b=frame_b,
            tdc_window=self.tdc_window,
        )

        if frame_a.is_empty or frame_b.is_empty:
            return result

        # Check all photon pairs between the two frames
        for ia in range(frame_a.n_photons):
            ra, ca, ta = frame_a.rows[ia], frame_a.cols[ia], int(frame_a.tdcs[ia])

            # Skip invalid TDC codes
            if ta == 0 or ta >= 255:
                continue

            for ib in range(frame_b.n_photons):
                rb, cb, tb = frame_b.rows[ib], frame_b.cols[ib], int(frame_b.tdcs[ib])

                # Skip masked pixels on sensor B
                if self._mask_b is not None and self._mask_b[rb, cb]:
                    continue

                # Skip invalid TDC codes
                if tb == 0 or tb >= 255:
                    continue

                delta = ta - tb

                if abs(delta) <= self.tdc_window:
                    result.coincidences.append(CoincidenceEvent(
                        row_a=int(ra), col_a=int(ca), tdc_a=ta,
                        row_b=int(rb), col_b=int(cb), tdc_b=tb,
                        delta_tdc=delta,
                    ))

        return result

    def analyze_range(self, store: FrameStore,
                       start_pair: int, end_pair: int) -> List[FramePairRecord]:
        """Analyze a range of matched frame pairs."""
        results = []
        for i in range(start_pair, min(end_pair, store.n_matched_pairs)):
            pair = store.get_matched_pair(i)
            if pair:
                fa, fb = pair
                results.append(self.analyze(fa, fb))
        return results


# ═══════════════════════════════════════════════════════════════════════════════
# Coincidence Tracker — running statistics
# ═══════════════════════════════════════════════════════════════════════════════

class CoincidenceTracker:
    """
    Maintains running statistics on frame-level coincidences for real-time
    monitoring during acquisition.

    Key metrics:
        - Coincidence rate: fraction of matched frames with ≥1 coincidence
        - Singles rates: photon detection rate per sensor
        - Coincidence-to-Accidentals Ratio (CAR): true coincidences vs
          what you'd expect from uncorrelated random detections
        - Frame classification breakdown (empty / single_a / single_b / no_coinc / coinc)
    """

    def __init__(self, window_size: int = 10000):
        """
        Args:
            window_size: number of recent frame pairs to track for
                         rolling statistics.
        """
        self.window_size = window_size
        self.reset()

    def reset(self):
        self.total_pairs = 0
        self.total_coincidences = 0

        # Classification counters
        self.n_empty = 0
        self.n_single_a = 0
        self.n_single_b = 0
        self.n_no_coinc = 0
        self.n_coinc = 0

        # Photon totals
        self.total_photons_a = 0
        self.total_photons_b = 0

        # Rolling window for recent statistics
        self._recent_coinc = deque(maxlen=self.window_size)
        self._recent_photons_a = deque(maxlen=self.window_size)
        self._recent_photons_b = deque(maxlen=self.window_size)

        # Delta-TDC histogram (for coincident events)
        self.delta_tdc_hist = np.zeros(201, dtype=np.int64)  # -100 to +100

        # Per-pixel coincidence map
        self.spatial_coinc_map = np.zeros((32, 32), dtype=np.int64)

        # Frames where coincidences were found (for the frame browser)
        self.coincident_frame_indices: List[int] = []

    def update(self, pair_index: int, result: FramePairRecord):
        """Update statistics with a new analyzed frame pair."""
        self.total_pairs += 1

        cls = result.classification
        if cls == 'empty':
            self.n_empty += 1
        elif cls == 'single_a':
            self.n_single_a += 1
        elif cls == 'single_b':
            self.n_single_b += 1
        elif cls == 'no_coinc':
            self.n_no_coinc += 1
        elif cls == 'coincidence':
            self.n_coinc += 1
            self.total_coincidences += result.n_coincidences
            self.coincident_frame_indices.append(pair_index)

            # Accumulate delta-TDC histogram and spatial map
            for c in result.coincidences:
                if -100 <= c.delta_tdc <= 100:
                    self.delta_tdc_hist[c.delta_tdc + 100] += 1
                self.spatial_coinc_map[c.row_a, c.col_a] += 1

        self.total_photons_a += result.n_photons_a
        self.total_photons_b += result.n_photons_b

        # Rolling window
        self._recent_coinc.append(1 if result.is_coincident else 0)
        self._recent_photons_a.append(result.n_photons_a)
        self._recent_photons_b.append(result.n_photons_b)

    @property
    def coincidence_rate(self) -> float:
        """Fraction of matched frames containing ≥1 coincidence."""
        if self.total_pairs == 0:
            return 0.0
        return self.n_coinc / self.total_pairs

    @property
    def rolling_coincidence_rate(self) -> float:
        """Coincidence rate over the recent window."""
        if len(self._recent_coinc) == 0:
            return 0.0
        return sum(self._recent_coinc) / len(self._recent_coinc)

    @property
    def mean_photons_a(self) -> float:
        """Average photons per frame on sensor A."""
        if self.total_pairs == 0:
            return 0.0
        return self.total_photons_a / self.total_pairs

    @property
    def mean_photons_b(self) -> float:
        """Average photons per frame on sensor B."""
        if self.total_pairs == 0:
            return 0.0
        return self.total_photons_b / self.total_pairs

    @property
    def coincidence_to_accidentals_ratio(self) -> float:
        """
        Coincidence-to-Accidentals Ratio (CAR).

        For uncorrelated (accidental) coincidences, the expected rate is:
            P_acc = P_a × P_b × N_tdc_window / N_tdc_range

        where P_a, P_b are the per-frame photon detection probabilities,
        and the TDC window fraction accounts for the timing coincidence.

        CAR = measured_rate / expected_accidental_rate

        CAR > 1 indicates genuine quantum correlations.
        CAR >> 1 (typically > 10) is needed for useful CPI data.
        """
        if self.total_pairs == 0:
            return 0.0

        p_a = self.mean_photons_a / 1024  # per-pixel detection probability
        p_b = self.mean_photons_b / 1024
        tdc_fraction = 21 / 255  # ±10 code window out of 255 range

        # Expected accidental coincidence rate per frame
        # (any pixel on A × any pixel on B within TDC window)
        p_acc = 1024 * p_a * p_b * tdc_fraction

        if p_acc == 0:
            return float('inf') if self.coincidence_rate > 0 else 0.0

        return self.coincidence_rate / p_acc

    @property
    def classification_summary(self) -> Dict[str, int]:
        return {
            'empty': self.n_empty,
            'single_a': self.n_single_a,
            'single_b': self.n_single_b,
            'no_coinc': self.n_no_coinc,
            'coincidence': self.n_coinc,
        }

    @property
    def classification_fractions(self) -> Dict[str, float]:
        if self.total_pairs == 0:
            return {k: 0.0 for k in ['empty', 'single_a', 'single_b', 'no_coinc', 'coincidence']}
        return {k: v / self.total_pairs for k, v in self.classification_summary.items()}

    def get_summary_text(self) -> str:
        """Human-readable summary for display."""
        frac = self.classification_fractions
        return (
            f"Analyzed {self.total_pairs:,} matched frame pairs\n"
            f"  Empty:       {self.n_empty:>8,}  ({frac['empty']:.1%})\n"
            f"  Single A:    {self.n_single_a:>8,}  ({frac['single_a']:.1%})\n"
            f"  Single B:    {self.n_single_b:>8,}  ({frac['single_b']:.1%})\n"
            f"  Both, no Δt: {self.n_no_coinc:>8,}  ({frac['no_coinc']:.1%})\n"
            f"  Coincidence: {self.n_coinc:>8,}  ({frac['coincidence']:.1%})\n"
            f"\n"
            f"  Total coincidence events: {self.total_coincidences:,}\n"
            f"  Mean photons/frame: A={self.mean_photons_a:.2f}, B={self.mean_photons_b:.2f}\n"
            f"  Coincidence rate: {self.coincidence_rate:.6f}\n"
            f"  Rolling rate ({len(self._recent_coinc)} frames): "
            f"{self.rolling_coincidence_rate:.6f}\n"
            f"  CAR: {self.coincidence_to_accidentals_ratio:.1f}\n"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Frame Exporter
# ═══════════════════════════════════════════════════════════════════════════════

class FrameExporter:
    """Export individual frames or ranges to CSV or HDF5."""

    @staticmethod
    def frame_to_csv(frame: FrameRecord, path: str):
        """Export a single frame as CSV with columns: row, col, tdc."""
        header = (
            f"# Frame ID: {frame.frame_id}\n"
            f"# Timestamp: {frame.timestamp}\n"
            f"# Sensor: {frame.sensor_id}\n"
            f"# N_photons: {frame.n_photons}\n"
            f"row,col,tdc\n"
        )
        with open(path, 'w') as f:
            f.write(header)
            for i in range(frame.n_photons):
                f.write(f"{frame.rows[i]},{frame.cols[i]},{frame.tdcs[i]}\n")

    @staticmethod
    def pair_to_csv(pair: FramePairRecord, path: str):
        """Export a matched frame pair with coincidence analysis."""
        with open(path, 'w') as f:
            f.write(f"# Matched Frame Pair Analysis\n")
            f.write(f"# Frame A ID: {pair.frame_a.frame_id}, "
                    f"Timestamp: {pair.frame_a.timestamp}\n")
            f.write(f"# Frame B ID: {pair.frame_b.frame_id}, "
                    f"Timestamp: {pair.frame_b.timestamp}\n")
            f.write(f"# Classification: {pair.classification}\n")
            f.write(f"# Coincidences: {pair.n_coincidences}\n")
            f.write(f"# TDC window: ±{pair.tdc_window} codes\n\n")

            f.write("## Sensor A photons\n")
            f.write("row,col,tdc\n")
            for i in range(pair.frame_a.n_photons):
                f.write(f"{pair.frame_a.rows[i]},{pair.frame_a.cols[i]},"
                        f"{pair.frame_a.tdcs[i]}\n")

            f.write("\n## Sensor B photons\n")
            f.write("row,col,tdc\n")
            for i in range(pair.frame_b.n_photons):
                f.write(f"{pair.frame_b.rows[i]},{pair.frame_b.cols[i]},"
                        f"{pair.frame_b.tdcs[i]}\n")

            if pair.coincidences:
                f.write("\n## Coincidences\n")
                f.write("row_a,col_a,tdc_a,row_b,col_b,tdc_b,delta_tdc\n")
                for c in pair.coincidences:
                    f.write(f"{c.row_a},{c.col_a},{c.tdc_a},"
                            f"{c.row_b},{c.col_b},{c.tdc_b},{c.delta_tdc}\n")

    @staticmethod
    def range_to_hdf5(store: FrameStore, analyzer: FramePairAnalyzer,
                       start: int, end: int, path: str):
        """Export a range of matched frame pairs to HDF5."""
        import h5py

        with h5py.File(path, 'w') as f:
            f.attrs['start_pair'] = start
            f.attrs['end_pair'] = end
            f.attrs['tdc_window'] = analyzer.tdc_window

            for i in range(start, min(end, store.n_matched_pairs)):
                pair = store.get_matched_pair(i)
                if pair is None:
                    continue
                fa, fb = pair
                result = analyzer.analyze(fa, fb)

                grp = f.create_group(f'pair_{i:06d}')
                grp.attrs['frame_id_a'] = fa.frame_id
                grp.attrs['frame_id_b'] = fb.frame_id
                grp.attrs['timestamp'] = fa.timestamp
                grp.attrs['classification'] = result.classification
                grp.attrs['n_coincidences'] = result.n_coincidences

                if fa.n_photons > 0:
                    grp.create_dataset('rows_a', data=fa.rows)
                    grp.create_dataset('cols_a', data=fa.cols)
                    grp.create_dataset('tdcs_a', data=fa.tdcs)
                if fb.n_photons > 0:
                    grp.create_dataset('rows_b', data=fb.rows)
                    grp.create_dataset('cols_b', data=fb.cols)
                    grp.create_dataset('tdcs_b', data=fb.tdcs)

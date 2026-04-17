"""
SuperEllen CPI — Live Synchronisation Monitor
================================================
Real-time diagnostic panel that tracks frame synchronisation health
between both sensors during acquisition. Shows:

    - Per-sensor frame counts and data rates
    - Timestamp matching rate and cumulative matched pairs
    - Frame gap/loss detection per sensor
    - Timestamp delta (latest timestamp A vs B)
    - Per-sensor FIFO pressure indicators
    - Rolling time-series of all key metrics

This panel answers the question: "Are my sensors staying in sync
and am I losing data?" while the experiment is running.
"""

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox,
    QLabel, QFrame
)
from PySide6.QtCore import Qt

import pyqtgraph as pg


# ═══════════════════════════════════════════════════════════════════════════════
# Sync Statistics Engine (runs in the main thread, fed by acquisition worker)
# ═══════════════════════════════════════════════════════════════════════════════

class SyncMonitorState:
    """
    Accumulates per-sensor frame statistics and computes sync health
    metrics. Updated incrementally as data arrives from the acquisition
    worker — no post-processing required.
    """

    def __init__(self, history_length: int = 600):
        """
        Args:
            history_length: number of time-series samples to retain
                            (at 10 Hz update = 60 seconds of history)
        """
        self.history_length = history_length
        self.reset()

    def reset(self):
        # ── Per-sensor cumulative counters ──
        self.frames_a = 0
        self.frames_b = 0
        self.photons_a = 0
        self.photons_b = 0
        self.bytes_a = 0
        self.bytes_b = 0

        # ── Latest timestamps seen ──
        self.last_ts_a: int = 0
        self.last_ts_b: int = 0
        self.last_frame_id_a: int = 0
        self.last_frame_id_b: int = 0

        # ── Gap detection ──
        # A "gap" is when consecutive frame timestamps differ by more
        # than 1 SYNC period, indicating dropped frames
        self.gaps_a = 0           # total gap events on sensor A
        self.gaps_b = 0           # total gap events on sensor B
        self.total_dropped_a = 0  # estimated total dropped frames on A
        self.total_dropped_b = 0  # estimated total dropped frames on B
        self._prev_ts_a: int = 0
        self._prev_ts_b: int = 0
        self._ts_step: int = 0    # expected timestamp step (auto-detected)

        # ── Timestamp matching ──
        # We maintain a small buffer of recent timestamps from each sensor
        # and count how many can be paired
        self._recent_ts_a = deque(maxlen=10000)
        self._recent_ts_b = deque(maxlen=10000)
        self.matched_pairs = 0
        self.unmatched_a = 0      # frames on A with no partner on B
        self.unmatched_b = 0      # frames on B with no partner on A

        # ── Time-series for plotting ──
        self._t0 = time.time()
        self.time_history = deque(maxlen=self.history_length)
        self.rate_a_history = deque(maxlen=self.history_length)
        self.rate_b_history = deque(maxlen=self.history_length)
        self.match_rate_history = deque(maxlen=self.history_length)
        self.loss_a_history = deque(maxlen=self.history_length)
        self.loss_b_history = deque(maxlen=self.history_length)

        # ── Interval counters for rate computation ──
        self._interval_frames_a = 0
        self._interval_frames_b = 0
        self._interval_matched = 0
        self._interval_dropped_a = 0
        self._interval_dropped_b = 0
        self._last_interval_time = time.time()

    def update_sensor_a(self, frame_ids: np.ndarray, timestamps: np.ndarray,
                         pixel_counts: np.ndarray, raw_bytes: int):
        """Called when new data arrives from Sensor A."""
        n = len(frame_ids)
        if n == 0:
            return

        self.frames_a += n
        self.photons_a += int(pixel_counts.sum())
        self.bytes_a += raw_bytes
        self._interval_frames_a += n

        self.last_ts_a = int(timestamps[-1])
        self.last_frame_id_a = int(frame_ids[-1])

        # Gap detection
        self._detect_gaps(timestamps, sensor='a')

        # Buffer timestamps for matching
        for ts in timestamps:
            self._recent_ts_a.append(int(ts))

    def update_sensor_b(self, frame_ids: np.ndarray, timestamps: np.ndarray,
                         pixel_counts: np.ndarray, raw_bytes: int):
        """Called when new data arrives from Sensor B."""
        n = len(frame_ids)
        if n == 0:
            return

        self.frames_b += n
        self.photons_b += int(pixel_counts.sum())
        self.bytes_b += raw_bytes
        self._interval_frames_b += n

        self.last_ts_b = int(timestamps[-1])
        self.last_frame_id_b = int(frame_ids[-1])

        # Gap detection
        self._detect_gaps(timestamps, sensor='b')

        # Buffer timestamps for matching
        for ts in timestamps:
            self._recent_ts_b.append(int(ts))

    def _detect_gaps(self, timestamps: np.ndarray, sensor: str):
        """Detect dropped frames by looking for timestamp gaps."""
        if len(timestamps) < 2:
            return

        prev = self._prev_ts_a if sensor == 'a' else self._prev_ts_b

        # Auto-detect the expected timestamp step from the first consecutive pair
        if self._ts_step == 0 and prev > 0:
            step = int(timestamps[0]) - prev
            if step > 0:
                self._ts_step = step

        if self._ts_step == 0:
            # Can't detect gaps yet, just update prev
            if sensor == 'a':
                self._prev_ts_a = int(timestamps[-1])
            else:
                self._prev_ts_b = int(timestamps[-1])
            return

        # Check for gaps: any step > expected_step indicates dropped frames
        all_ts = np.concatenate([[prev], timestamps]) if prev > 0 else timestamps
        diffs = np.diff(all_ts.astype(np.int64))

        gap_mask = diffs > self._ts_step * 1.5  # allow 50% tolerance for jitter
        if gap_mask.any():
            n_gaps = int(gap_mask.sum())
            # Estimate dropped frames from the gap sizes
            dropped = int(np.sum(diffs[gap_mask] // self._ts_step - 1))

            if sensor == 'a':
                self.gaps_a += n_gaps
                self.total_dropped_a += dropped
                self._interval_dropped_a += dropped
            else:
                self.gaps_b += n_gaps
                self.total_dropped_b += dropped
                self._interval_dropped_b += dropped

        if sensor == 'a':
            self._prev_ts_a = int(timestamps[-1])
        else:
            self._prev_ts_b = int(timestamps[-1])

    def compute_interval_stats(self):
        """
        Called periodically (e.g., 10 Hz) to compute rates and update
        time-series. Returns True if new data was added.
        """
        now = time.time()
        dt = now - self._last_interval_time
        if dt < 0.05:  # minimum 50ms between updates
            return False

        elapsed = now - self._t0
        self.time_history.append(elapsed)

        # Frame rates (frames/s)
        rate_a = self._interval_frames_a / dt if dt > 0 else 0
        rate_b = self._interval_frames_b / dt if dt > 0 else 0
        self.rate_a_history.append(rate_a)
        self.rate_b_history.append(rate_b)

        # Quick match count: count common timestamps in recent buffers
        # (This is an approximation for display — exact matching happens in FrameStore)
        if self._recent_ts_a and self._recent_ts_b:
            set_a = set(self._recent_ts_a)
            set_b = set(self._recent_ts_b)
            interval_matched = len(set_a & set_b)
            interval_total = max(len(set_a), len(set_b))
            match_rate = interval_matched / interval_total if interval_total > 0 else 0
            self.matched_pairs += interval_matched
            self.unmatched_a = self.frames_a - self.matched_pairs
            self.unmatched_b = self.frames_b - self.matched_pairs
        else:
            match_rate = 0

        self.match_rate_history.append(match_rate)

        # Frame loss rates (drops/s)
        loss_a = self._interval_dropped_a / dt if dt > 0 else 0
        loss_b = self._interval_dropped_b / dt if dt > 0 else 0
        self.loss_a_history.append(loss_a)
        self.loss_b_history.append(loss_b)

        # Clear recent buffers and interval counters
        self._recent_ts_a.clear()
        self._recent_ts_b.clear()
        self._interval_frames_a = 0
        self._interval_frames_b = 0
        self._interval_matched = 0
        self._interval_dropped_a = 0
        self._interval_dropped_b = 0
        self._last_interval_time = now

        return True

    @property
    def timestamp_delta(self) -> int:
        """Difference between latest timestamps (should be near zero when both active)."""
        return self.last_ts_a - self.last_ts_b

    @property
    def timestamp_delta_us(self) -> float:
        """Timestamp delta in microseconds (at 100 MHz clock, 1 tick = 10 ns)."""
        return self.timestamp_delta * 0.01  # 10 ns per tick → µs

    @property
    def loss_rate_a(self) -> float:
        """Fraction of estimated frames lost on Sensor A."""
        total = self.frames_a + self.total_dropped_a
        return self.total_dropped_a / total if total > 0 else 0

    @property
    def loss_rate_b(self) -> float:
        """Fraction of estimated frames lost on Sensor B."""
        total = self.frames_b + self.total_dropped_b
        return self.total_dropped_b / total if total > 0 else 0

    @property
    def match_fraction(self) -> float:
        """Fraction of received frames that have a matching partner."""
        total = max(self.frames_a, self.frames_b)
        return self.matched_pairs / total if total > 0 else 0

    @property
    def data_rate_a_MBs(self) -> float:
        elapsed = time.time() - self._t0
        return self.bytes_a / (elapsed * 1e6) if elapsed > 0 else 0

    @property
    def data_rate_b_MBs(self) -> float:
        elapsed = time.time() - self._t0
        return self.bytes_b / (elapsed * 1e6) if elapsed > 0 else 0


# ═══════════════════════════════════════════════════════════════════════════════
# Sync Monitor Tab (GUI)
# ═══════════════════════════════════════════════════════════════════════════════

class SyncMonitorTab(QWidget):
    """
    Live synchronisation health dashboard.
    Shows real-time metrics during acquisition.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state = SyncMonitorState()
        self._board_a = None  # set by set_boards()
        self._board_b = None
        self._reg_delta_history = deque(maxlen=600)
        self._reg_time_history = deque(maxlen=600)
        self._reg_t0 = time.time()
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # ── Top: numeric indicators ──
        indicators = QHBoxLayout()

        # Sensor A stats
        grp_a = QGroupBox("Sensor A (S_a)")
        grp_a.setStyleSheet("QGroupBox { font-weight: bold; color: #22d3ee; }")
        ga = QGridLayout(grp_a)
        self.lbl_frames_a = QLabel("0")
        self.lbl_rate_a = QLabel("0 fps")
        self.lbl_photons_a = QLabel("0")
        self.lbl_data_a = QLabel("0 MB/s")
        self.lbl_drops_a = QLabel("0")
        self.lbl_loss_a = QLabel("0%")
        self.lbl_last_ts_a = QLabel("—")
        for row, (label, widget) in enumerate([
            ("Frames received:", self.lbl_frames_a),
            ("Frame rate:", self.lbl_rate_a),
            ("Photon events:", self.lbl_photons_a),
            ("Data rate:", self.lbl_data_a),
            ("Dropped frames:", self.lbl_drops_a),
            ("Loss rate:", self.lbl_loss_a),
            ("Latest timestamp:", self.lbl_last_ts_a),
        ]):
            ga.addWidget(QLabel(label), row, 0)
            ga.addWidget(widget, row, 1)
        indicators.addWidget(grp_a)

        # Sensor B stats
        grp_b = QGroupBox("Sensor B (S_b)")
        grp_b.setStyleSheet("QGroupBox { font-weight: bold; color: #c084fc; }")
        gb = QGridLayout(grp_b)
        self.lbl_frames_b = QLabel("0")
        self.lbl_rate_b = QLabel("0 fps")
        self.lbl_photons_b = QLabel("0")
        self.lbl_data_b = QLabel("0 MB/s")
        self.lbl_drops_b = QLabel("0")
        self.lbl_loss_b = QLabel("0%")
        self.lbl_last_ts_b = QLabel("—")
        for row, (label, widget) in enumerate([
            ("Frames received:", self.lbl_frames_b),
            ("Frame rate:", self.lbl_rate_b),
            ("Photon events:", self.lbl_photons_b),
            ("Data rate:", self.lbl_data_b),
            ("Dropped frames:", self.lbl_drops_b),
            ("Loss rate:", self.lbl_loss_b),
            ("Latest timestamp:", self.lbl_last_ts_b),
        ]):
            gb.addWidget(QLabel(label), row, 0)
            gb.addWidget(widget, row, 1)
        indicators.addWidget(grp_b)

        # Sync health
        grp_sync = QGroupBox("Synchronisation Health")
        grp_sync.setStyleSheet("QGroupBox { font-weight: bold; color: #22c55e; }")
        gs = QGridLayout(grp_sync)
        self.lbl_matched = QLabel("0")
        self.lbl_match_frac = QLabel("—")
        self.lbl_ts_delta = QLabel("0")
        self.lbl_ts_delta_us = QLabel("0 µs")
        self.lbl_unmatched_a = QLabel("0")
        self.lbl_unmatched_b = QLabel("0")
        self.lbl_sync_status = QLabel("IDLE")
        self.lbl_sync_status.setStyleSheet(
            "font-size: 16px; font-weight: bold; padding: 4px;"
        )
        for row, (label, widget) in enumerate([
            ("Matched pairs:", self.lbl_matched),
            ("Match rate:", self.lbl_match_frac),
            ("Timestamp Δ:", self.lbl_ts_delta),
            ("Timestamp Δ (µs):", self.lbl_ts_delta_us),
            ("Unmatched on A:", self.lbl_unmatched_a),
            ("Unmatched on B:", self.lbl_unmatched_b),
        ]):
            gs.addWidget(QLabel(label), row, 0)
            gs.addWidget(widget, row, 1)
        gs.addWidget(self.lbl_sync_status, gs.rowCount(), 0, 1, 2)
        indicators.addWidget(grp_sync)

        layout.addLayout(indicators)

        # ── Register monitor: raw FPGA counter values ──
        reg_grp = QGroupBox("FPGA Timestamp Registers (live, independent of acquisition)")
        reg_grp.setStyleSheet("QGroupBox { font-weight: bold; color: #f59e0b; }")
        reg_layout = QHBoxLayout(reg_grp)

        # Left: numeric values
        reg_values = QGridLayout()
        self.lbl_reg_a = QLabel("—")
        self.lbl_reg_a.setStyleSheet("font-family: monospace; font-size: 13px; color: #22d3ee;")
        self.lbl_reg_b = QLabel("—")
        self.lbl_reg_b.setStyleSheet("font-family: monospace; font-size: 13px; color: #c084fc;")
        self.lbl_reg_delta = QLabel("Δ = —")
        self.lbl_reg_delta.setStyleSheet("font-family: monospace; font-size: 13px; font-weight: bold;")
        self.lbl_reg_delta_ns = QLabel("(— ns)")
        self.lbl_reg_delta_ns.setStyleSheet("font-family: monospace; font-size: 13px;")
        self.lbl_reg_running = QLabel("—")
        self.lbl_reg_running.setStyleSheet("font-family: monospace; font-size: 11px; color: #9ca3af;")

        reg_values.addWidget(QLabel("Sensor A counter:"), 0, 0)
        reg_values.addWidget(self.lbl_reg_a, 0, 1)
        reg_values.addWidget(QLabel("Sensor B counter:"), 1, 0)
        reg_values.addWidget(self.lbl_reg_b, 1, 1)
        reg_values.addWidget(QLabel("Delta (A − B):"), 2, 0)
        reg_values.addWidget(self.lbl_reg_delta, 2, 1)
        reg_values.addWidget(self.lbl_reg_delta_ns, 2, 2)
        reg_values.addWidget(self.lbl_reg_running, 3, 0, 1, 3)
        reg_layout.addLayout(reg_values)

        # Right: delta time-series plot
        self.reg_delta_plot = pg.PlotWidget(title="Register Δ (ticks)")
        self.reg_delta_plot.setLabel('bottom', 'Time (s)')
        self.reg_delta_plot.setLabel('left', 'A − B (ticks)')
        self.reg_delta_plot.setMaximumHeight(120)
        self.reg_delta_curve = self.reg_delta_plot.plot(
            pen=pg.mkPen('#f59e0b', width=2))
        self.reg_delta_plot.addLine(y=0, pen=pg.mkPen('#555', style=Qt.DashLine))
        reg_layout.addWidget(self.reg_delta_plot, stretch=2)

        layout.addWidget(reg_grp)

        # ── FPGA Diagnostics Panel ──
        diag_grp = QGroupBox("FPGA Diagnostics (register dump, trigger scan, acquisition test)")
        diag_grp.setStyleSheet("QGroupBox { font-weight: bold; color: #fb923c; }")
        diag_outer = QVBoxLayout(diag_grp)

        # Button row
        btn_row = QHBoxLayout()

        from PySide6.QtWidgets import QPushButton, QTextEdit, QComboBox, QSpinBox
        self.btn_dump = QPushButton("Dump All Registers")
        self.btn_dump.clicked.connect(self._on_dump_registers)
        btn_row.addWidget(self.btn_dump)

        self.btn_scan = QPushButton("Scan Triggers")
        self.btn_scan.setToolTip(
            "Fire each TriggerIn bit (0x40 bit 0–15) one at a time.\n"
            "Reports which bits cause register changes.\n"
            "Discovers START/STOP/RESET trigger assignments.")
        self.btn_scan.clicked.connect(self._on_scan_triggers)
        btn_row.addWidget(self.btn_scan)

        self.btn_diag_start = QPushButton("Start Diagnostic Acquisition")
        self.btn_diag_start.setToolTip(
            "Fires the START trigger, monitors registers for N seconds,\n"
            "then fires STOP. Computes clock rate and SYNC period.")
        self.btn_diag_start.clicked.connect(self._on_diag_acquire)
        btn_row.addWidget(self.btn_diag_start)

        self.btn_diag_stop = QPushButton("Emergency STOP")
        self.btn_diag_stop.setStyleSheet("color: #ef4444; font-weight: bold;")
        self.btn_diag_stop.clicked.connect(self._on_diag_stop)
        btn_row.addWidget(self.btn_diag_stop)

        btn_row.addWidget(QLabel("  Board:"))
        self.cmb_diag_board = QComboBox()
        self.cmb_diag_board.addItems(["Sensor A", "Sensor B"])
        btn_row.addWidget(self.cmb_diag_board)

        btn_row.addWidget(QLabel("Duration:"))
        self.spn_diag_dur = QSpinBox()
        self.spn_diag_dur.setRange(1, 60)
        self.spn_diag_dur.setValue(10)
        self.spn_diag_dur.setSuffix(" s")
        btn_row.addWidget(self.spn_diag_dur)

        btn_row.addStretch()
        diag_outer.addLayout(btn_row)

        # Log output
        self.diag_log = QTextEdit()
        self.diag_log.setReadOnly(True)
        self.diag_log.setMaximumHeight(200)
        self.diag_log.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 11px; "
            "background: #1a1a2e; color: #e0e0e0; border: 1px solid #333;")
        diag_outer.addWidget(self.diag_log)

        layout.addWidget(diag_grp)

        # Diagnostic state
        self._diag_running = False
        self._diag_stop_flag = False

        # ── Bottom: time-series plots ──
        plots_layout = QHBoxLayout()

        # Frame rate plot
        self.rate_plot = pg.PlotWidget(title="Frame rate (fps)")
        self.rate_plot.setLabel('bottom', 'Time (s)')
        self.rate_plot.setLabel('left', 'Frames/s')
        self.rate_plot.addLegend()
        self.rate_curve_a = self.rate_plot.plot(
            pen=pg.mkPen('#22d3ee', width=2), name='Sensor A')
        self.rate_curve_b = self.rate_plot.plot(
            pen=pg.mkPen('#c084fc', width=2), name='Sensor B')
        plots_layout.addWidget(self.rate_plot)

        # Match rate plot
        self.match_plot = pg.PlotWidget(title="Timestamp match rate")
        self.match_plot.setLabel('bottom', 'Time (s)')
        self.match_plot.setLabel('left', 'Fraction')
        self.match_plot.setYRange(0, 1.05)
        self.match_curve = self.match_plot.plot(
            pen=pg.mkPen('#22c55e', width=2))
        # Add 95% reference line
        self.match_plot.addLine(y=0.95, pen=pg.mkPen('#555', style=Qt.DashLine))
        plots_layout.addWidget(self.match_plot)

        # Frame loss plot
        self.loss_plot = pg.PlotWidget(title="Frame drops (frames/s)")
        self.loss_plot.setLabel('bottom', 'Time (s)')
        self.loss_plot.setLabel('left', 'Drops/s')
        self.loss_plot.addLegend()
        self.loss_curve_a = self.loss_plot.plot(
            pen=pg.mkPen('#22d3ee', width=2), name='Sensor A')
        self.loss_curve_b = self.loss_plot.plot(
            pen=pg.mkPen('#c084fc', width=2), name='Sensor B')
        plots_layout.addWidget(self.loss_plot)

        layout.addLayout(plots_layout)

    # ── Public interface ──

    def set_boards(self, board_a, board_b):
        """
        Provide references to the FPGA board objects for direct register polling.
        Call this after board discovery, before acquisition starts.
        """
        self._board_a = board_a
        self._board_b = board_b

    def update_sensor_a(self, frame_ids, timestamps, pixel_counts, raw_bytes):
        """Called by the acquisition pipeline when new Sensor A data arrives."""
        self.state.update_sensor_a(frame_ids, timestamps, pixel_counts, raw_bytes)

    def update_sensor_b(self, frame_ids, timestamps, pixel_counts, raw_bytes):
        """Called by the acquisition pipeline when new Sensor B data arrives."""
        self.state.update_sensor_b(frame_ids, timestamps, pixel_counts, raw_bytes)

    def _poll_registers(self):
        """
        Read the raw timestamp counter registers from both FPGAs.
        This works regardless of whether acquisition is running —
        the counters increment from the SuperAlice clock at all times.
        """
        reg_a = 0
        reg_b = 0
        a_ok = False
        b_ok = False

        if self._board_a and self._board_a.is_open:
            try:
                reg_a = self._board_a.read_register_timestamp()
                a_ok = True
            except Exception:
                pass

        if self._board_b and self._board_b.is_open:
            try:
                reg_b = self._board_b.read_register_timestamp()
                b_ok = True
            except Exception:
                pass

        # Update numeric display
        if a_ok:
            self.lbl_reg_a.setText(f"{reg_a:>20,}")
        else:
            self.lbl_reg_a.setText("not connected")

        if b_ok:
            self.lbl_reg_b.setText(f"{reg_b:>20,}")
        else:
            self.lbl_reg_b.setText("not connected")

        if a_ok and b_ok:
            delta = reg_a - reg_b
            delta_ns = delta * 10  # 100 MHz → 10 ns per tick
            self.lbl_reg_delta.setText(f"Δ = {delta:+,} ticks")
            self.lbl_reg_delta_ns.setText(f"({delta_ns:+,} ns)")

            # Colour the delta: green if near zero, yellow if small, red if large
            abs_delta = abs(delta)
            if abs_delta <= 1:
                color = '#22c55e'  # green — perfect sync
            elif abs_delta <= 100:
                color = '#f59e0b'  # yellow — small fixed offset (cable skew)
            else:
                color = '#ef4444'  # red — counters are diverging
            self.lbl_reg_delta.setStyleSheet(
                f"font-family: monospace; font-size: 13px; font-weight: bold; color: {color};")

            # Check if counters are incrementing
            if reg_a > 0 and reg_b > 0:
                self.lbl_reg_running.setText(
                    f"Both counters running. "
                    f"A={reg_a * 10 / 1e9:.3f}s, B={reg_b * 10 / 1e9:.3f}s since RESET"
                )
            else:
                self.lbl_reg_running.setText("Waiting for SuperAlice clock...")

            # Time-series of delta
            elapsed = time.time() - self._reg_t0
            self._reg_time_history.append(elapsed)
            self._reg_delta_history.append(delta)

            if len(self._reg_time_history) > 1:
                self.reg_delta_curve.setData(
                    np.array(self._reg_time_history),
                    np.array(self._reg_delta_history)
                )
        elif a_ok or b_ok:
            active = "A" if a_ok else "B"
            self.lbl_reg_delta.setText("Δ = N/A (single sensor)")
            self.lbl_reg_delta_ns.setText("")
            self.lbl_reg_running.setText(f"Only Sensor {active} connected")
        else:
            self.lbl_reg_delta.setText("Δ = N/A")
            self.lbl_reg_delta_ns.setText("")
            self.lbl_reg_running.setText("No boards connected")

    def refresh_display(self):
        """Called by the GUI timer to update all visuals."""
        # Always poll registers (works without acquisition running)
        self._poll_registers()

        if not self.state.compute_interval_stats():
            return

        s = self.state

        # ── Numeric indicators ──
        self.lbl_frames_a.setText(f"{s.frames_a:,}")
        self.lbl_frames_b.setText(f"{s.frames_b:,}")
        self.lbl_photons_a.setText(f"{s.photons_a:,}")
        self.lbl_photons_b.setText(f"{s.photons_b:,}")
        self.lbl_data_a.setText(f"{s.data_rate_a_MBs:.2f} MB/s")
        self.lbl_data_b.setText(f"{s.data_rate_b_MBs:.2f} MB/s")
        self.lbl_drops_a.setText(f"{s.total_dropped_a:,}")
        self.lbl_drops_b.setText(f"{s.total_dropped_b:,}")
        self.lbl_loss_a.setText(f"{s.loss_rate_a:.2%}")
        self.lbl_loss_b.setText(f"{s.loss_rate_b:.2%}")
        self.lbl_last_ts_a.setText(f"{s.last_ts_a:,}")
        self.lbl_last_ts_b.setText(f"{s.last_ts_b:,}")

        # Frame rates from latest interval
        if s.rate_a_history:
            self.lbl_rate_a.setText(f"{s.rate_a_history[-1]:,.0f} fps")
        if s.rate_b_history:
            self.lbl_rate_b.setText(f"{s.rate_b_history[-1]:,.0f} fps")

        # Sync health
        self.lbl_matched.setText(f"{s.matched_pairs:,}")
        self.lbl_match_frac.setText(f"{s.match_fraction:.2%}")
        self.lbl_ts_delta.setText(f"{s.timestamp_delta:+,} ticks")
        self.lbl_ts_delta_us.setText(f"{s.timestamp_delta_us:+,.1f} µs")
        self.lbl_unmatched_a.setText(f"{s.unmatched_a:,}")
        self.lbl_unmatched_b.setText(f"{s.unmatched_b:,}")

        # Sync status indicator
        if s.frames_a == 0 and s.frames_b == 0:
            self.lbl_sync_status.setText("IDLE")
            self.lbl_sync_status.setStyleSheet(
                "font-size: 16px; font-weight: bold; color: #6b7280; padding: 4px;")
        elif s.frames_a == 0 or s.frames_b == 0:
            active = "A" if s.frames_a > 0 else "B"
            self.lbl_sync_status.setText(f"WAITING — only Sensor {active} active")
            self.lbl_sync_status.setStyleSheet(
                "font-size: 16px; font-weight: bold; color: #fbbf24; padding: 4px;")
        elif s.match_fraction > 0.90:
            self.lbl_sync_status.setText(f"SYNC OK — {s.match_fraction:.1%} matched")
            self.lbl_sync_status.setStyleSheet(
                "font-size: 16px; font-weight: bold; color: #22c55e; padding: 4px;")
        elif s.match_fraction > 0.50:
            self.lbl_sync_status.setText(f"DEGRADED — {s.match_fraction:.1%} matched")
            self.lbl_sync_status.setStyleSheet(
                "font-size: 16px; font-weight: bold; color: #f97316; padding: 4px;")
        else:
            self.lbl_sync_status.setText(f"SYNC LOST — {s.match_fraction:.1%} matched")
            self.lbl_sync_status.setStyleSheet(
                "font-size: 16px; font-weight: bold; color: #ef4444; padding: 4px;")

        # ── Time-series plots ──
        t = np.array(s.time_history)
        if len(t) > 1:
            self.rate_curve_a.setData(t, np.array(s.rate_a_history))
            self.rate_curve_b.setData(t, np.array(s.rate_b_history))
            self.match_curve.setData(t, np.array(s.match_rate_history))
            self.loss_curve_a.setData(t, np.array(s.loss_a_history))
            self.loss_curve_b.setData(t, np.array(s.loss_b_history))

    def reset(self):
        """Reset all statistics (call when starting a new acquisition)."""
        self.state.reset()

    # ── Diagnostics methods ──

    def _get_diag_board(self):
        """Return the board object selected in the diagnostics dropdown."""
        if self.cmb_diag_board.currentIndex() == 0:
            return self._board_a, "Sensor A"
        return self._board_b, "Sensor B"

    def _log(self, text):
        """Append a line to the diagnostics log."""
        self.diag_log.append(text)
        self.diag_log.verticalScrollBar().setValue(
            self.diag_log.verticalScrollBar().maximum())

    def _on_dump_registers(self):
        """Read and display all 32 WireOut registers from the selected board."""
        board, label = self._get_diag_board()
        if not board or not board.is_open:
            self._log(f"[ERROR] {label} not connected.")
            return

        self._log(f"\n{'='*60}")
        self._log(f"  WIREOUT REGISTER DUMP — {label} ({board.serial_number})")
        self._log(f"{'='*60}")

        regs = board.read_all_wireouts()
        if not regs:
            self._log("  Failed to read registers.")
            return

        known = {
            0x20: 'status', 0x21: 'frame_id', 0x22: 'timestamp_lo',
            0x23: 'timestamp_hi', 0x24: 'data_rate', 0x25: 'fifo_status',
        }

        non_zero = 0
        self._log(f"  {'Addr':>6}  {'Hex':>12}  {'Decimal':>12}  {'Binary (16-bit)':>18}  Notes")
        self._log(f"  {'─'*6}  {'─'*12}  {'─'*12}  {'─'*18}  {'─'*16}")
        for addr in range(0x20, 0x40):
            val = regs.get(addr, 0)
            note = known.get(addr, '')
            marker = ' ◄' if val != 0 else ''
            if val != 0:
                non_zero += 1
            self._log(f"  0x{addr:02X}    0x{val:08X}  {val:>12,}  "
                      f"{format(val & 0xFFFF, '016b')}  {note}{marker}")

        # Reconstruct 64-bit timestamp
        ts_lo = regs.get(0x22, 0)
        ts_hi = regs.get(0x23, 0)
        ts_64 = (ts_hi << 32) | ts_lo
        self._log(f"\n  64-bit timestamp (0x23:0x22): {ts_64:,} ticks "
                  f"= {ts_64 * 10e-9:.6f} s")
        self._log(f"  Non-zero registers: {non_zero}/32")
        self._log(f"  Status (0x20): 0x{regs.get(0x20, 0):08X}")

    def _on_scan_triggers(self):
        """
        Fire each TriggerIn bit on 0x40 one at a time, report register changes.
        Runs in a QThread to keep the GUI responsive.
        """
        board, label = self._get_diag_board()
        if not board or not board.is_open:
            self._log(f"[ERROR] {label} not connected.")
            return

        if self._diag_running:
            self._log("[WARN] Diagnostic already in progress.")
            return

        self._diag_running = True
        self.btn_scan.setEnabled(False)
        self.btn_dump.setEnabled(False)
        self.btn_diag_start.setEnabled(False)

        from PySide6.QtCore import QThread, Signal

        class TriggerScanWorker(QThread):
            log_signal = Signal(str)
            finished_signal = Signal()

            def __init__(self, board, label):
                super().__init__()
                self.board = board
                self.label = label

            def run(self):
                self.log_signal.emit(f"\n{'='*60}")
                self.log_signal.emit(f"  TRIGGER SCAN — {self.label} ({self.board.serial_number})")
                self.log_signal.emit(f"  Testing TriggerIn(0x40, bit 0–15)")
                self.log_signal.emit(f"{'='*60}")

                baseline = self.board.read_all_wireouts()
                self.log_signal.emit(
                    f"\n  Baseline status (0x20): 0x{baseline.get(0x20, 0):08X}")
                self.log_signal.emit(
                    f"  Baseline TS: {(baseline.get(0x23, 0) << 32) | baseline.get(0x22, 0):,}")

                found_start = None

                for bit in range(16):
                    before = self.board.read_all_wireouts()
                    self.board.fire_trigger(0x40, bit)
                    import time as _time
                    _time.sleep(0.1)
                    after = self.board.read_all_wireouts()

                    changes = []
                    for a in range(0x20, 0x40):
                        if before.get(a, 0) != after.get(a, 0):
                            changes.append(
                                f"0x{a:02X}: 0x{before.get(a, 0):08X} → "
                                f"0x{after.get(a, 0):08X}")

                    if changes:
                        self.log_signal.emit(
                            f"\n  >>> TriggerIn(0x40, bit {bit}) CAUSED CHANGES:")
                        for c in changes:
                            self.log_signal.emit(f"      {c}")

                        # Check if timestamp started incrementing
                        _time.sleep(0.2)
                        regs2 = self.board.read_all_wireouts()
                        ts_after = (after.get(0x23, 0) << 32) | after.get(0x22, 0)
                        ts_now = (regs2.get(0x23, 0) << 32) | regs2.get(0x22, 0)
                        if ts_now != ts_after and ts_now > 0:
                            self.log_signal.emit(
                                f"      *** TIMESTAMP INCREMENTING: "
                                f"{ts_after:,} → {ts_now:,}")
                            self.log_signal.emit(
                                f"      *** bit {bit} is likely the START trigger")
                            found_start = bit

                            # Try stop with next bit
                            stop_bit = min(bit + 1, 15)
                            self.board.fire_trigger(0x40, stop_bit)
                            _time.sleep(0.1)
                            regs3 = self.board.read_all_wireouts()
                            ts_stop = (regs3.get(0x23, 0) << 32) | regs3.get(0x22, 0)
                            _time.sleep(0.2)
                            regs4 = self.board.read_all_wireouts()
                            ts_check = (regs4.get(0x23, 0) << 32) | regs4.get(0x22, 0)
                            if ts_check == ts_stop:
                                self.log_signal.emit(
                                    f"      *** STOP confirmed on bit {stop_bit}")
                            else:
                                self.log_signal.emit(
                                    f"      *** bit {stop_bit} did NOT stop counter")

                if found_start is None:
                    self.log_signal.emit(
                        f"\n  No trigger bit started the timestamp counter.")
                    self.log_signal.emit(
                        f"  The firmware likely requires WireIn configuration before "
                        f"START will work.")
                    self.log_signal.emit(
                        f"  → Ask Gasparini for the initialisation sequence.")

                self.log_signal.emit(f"\n  Scan complete.")
                self.finished_signal.emit()

        self._scan_worker = TriggerScanWorker(board, label)
        self._scan_worker.log_signal.connect(self._log)
        self._scan_worker.finished_signal.connect(self._on_diag_finished)
        self._scan_worker.start()

    def _on_diag_acquire(self):
        """
        Fire START → monitor registers for N seconds → fire STOP.
        Computes clock rate and SYNC period from register deltas.
        """
        board, label = self._get_diag_board()
        if not board or not board.is_open:
            self._log(f"[ERROR] {label} not connected.")
            return

        if self._diag_running:
            self._log("[WARN] Diagnostic already in progress.")
            return

        self._diag_running = True
        self._diag_stop_flag = False
        self.btn_diag_start.setEnabled(False)
        self.btn_scan.setEnabled(False)
        self.btn_dump.setEnabled(False)

        duration = self.spn_diag_dur.value()

        from PySide6.QtCore import QThread, Signal

        class DiagAcquireWorker(QThread):
            log_signal = Signal(str)
            finished_signal = Signal()

            def __init__(self, board, label, duration, stop_flag_ref):
                super().__init__()
                self.board = board
                self.label = label
                self.duration = duration
                self._parent = stop_flag_ref

            def run(self):
                import time as _time
                ep = self.board._config.fpga if hasattr(self.board, '_config') else None

                self.log_signal.emit(f"\n{'='*60}")
                self.log_signal.emit(
                    f"  DIAGNOSTIC ACQUISITION — {self.label}")
                self.log_signal.emit(f"{'='*60}")

                # Step 1: Baseline
                baseline = self.board.read_all_wireouts()
                status = baseline.get(0x20, 0)
                ts_base = (baseline.get(0x23, 0) << 32) | baseline.get(0x22, 0)
                fid_base = baseline.get(0x21, 0)
                self.log_signal.emit(
                    f"\n  Baseline: status=0x{status:08X}  "
                    f"TS={ts_base:,}  FrmID={fid_base:,}")

                # Step 2: START
                start_addr = 0x40
                start_bit = 0
                stop_bit = 1
                if ep:
                    start_addr = ep.TRIG_IN_START
                    start_bit = ep.BIT_START
                    stop_bit = ep.BIT_STOP

                self.log_signal.emit(
                    f"  Sending START: TriggerIn(0x{start_addr:02X}, bit {start_bit})")
                self.board.fire_trigger(start_addr, start_bit)
                _time.sleep(0.05)

                post = self.board.read_all_wireouts()
                status_post = post.get(0x20, 0)
                ts_post = (post.get(0x23, 0) << 32) | post.get(0x22, 0)
                self.log_signal.emit(
                    f"  After START: status=0x{status_post:08X}  TS={ts_post:,}")

                if status_post != status:
                    self.log_signal.emit(
                        f"  Status changed: 0x{status:08X} → 0x{status_post:08X}")

                # Step 3: Monitor
                self.log_signal.emit(
                    f"\n  Monitoring for {self.duration}s...")
                self.log_signal.emit(
                    f"  {'Time':>7}  {'Status':>10}  {'FrameID':>10}  "
                    f"{'Timestamp':>20}  {'ΔTS':>12}  {'ΔFID':>8}")
                self.log_signal.emit(
                    f"  {'─'*7}  {'─'*10}  {'─'*10}  {'─'*20}  "
                    f"{'─'*12}  {'─'*8}")

                samples = []
                t0 = _time.time()
                prev_ts = ts_post
                prev_fid = fid_base

                while _time.time() - t0 < self.duration:
                    if self._parent._diag_stop_flag:
                        self.log_signal.emit("  [Stopped by user]")
                        break

                    elapsed = _time.time() - t0
                    regs = self.board.read_all_wireouts()
                    st = regs.get(0x20, 0)
                    fid = regs.get(0x21, 0)
                    ts = (regs.get(0x23, 0) << 32) | regs.get(0x22, 0)
                    d_ts = ts - prev_ts
                    d_fid = fid - prev_fid

                    self.log_signal.emit(
                        f"  {elapsed:>6.1f}s  0x{st:08X}  {fid:>10,}  "
                        f"{ts:>20,}  {d_ts:>+12,}  {d_fid:>+8,}")

                    samples.append((elapsed, st, fid, ts))
                    prev_ts = ts
                    prev_fid = fid
                    _time.sleep(0.25)

                # Step 4: STOP
                self.log_signal.emit(
                    f"\n  Sending STOP: TriggerIn(0x{start_addr:02X}, bit {stop_bit})")
                self.board.fire_trigger(start_addr, stop_bit)
                _time.sleep(0.1)

                final = self.board.read_all_wireouts()
                ts_final = (final.get(0x23, 0) << 32) | final.get(0x22, 0)
                self.log_signal.emit(
                    f"  After STOP: status=0x{final.get(0x20, 0):08X}  "
                    f"TS={ts_final:,}")

                # Verify counter stopped
                _time.sleep(0.2)
                check = self.board.read_all_wireouts()
                ts_check = (check.get(0x23, 0) << 32) | check.get(0x22, 0)
                if ts_check == ts_final:
                    self.log_signal.emit("  Counter stopped.")
                else:
                    self.log_signal.emit(
                        f"  ⚠ Counter still running: {ts_check:,}")
                    # Try reset
                    self.board.fire_trigger(0x40, 2)

                # Step 5: Analysis
                self.log_signal.emit(f"\n{'─'*60}")
                self.log_signal.emit(f"  ANALYSIS")
                self.log_signal.emit(f"{'─'*60}")

                ts_values = [s[3] for s in samples]
                fid_values = [s[2] for s in samples]
                t_values = [s[0] for s in samples]

                nonzero_ts = [v for v in ts_values if v > 0]
                if len(nonzero_ts) >= 2:
                    first_nz = next(i for i, v in enumerate(ts_values) if v > 0)
                    wall = t_values[-1] - t_values[first_nz]
                    ticks = ts_values[-1] - ts_values[first_nz]

                    if wall > 0 and ticks > 0:
                        tps = ticks / wall
                        self.log_signal.emit(
                            f"  Clock rate: {tps:,.0f} ticks/s "
                            f"({tps / 1e6:.2f} MHz)")
                        if 95e6 < tps < 105e6:
                            self.log_signal.emit(
                                f"  ✓ Consistent with 100 MHz clock")
                        elif 45e6 < tps < 55e6:
                            self.log_signal.emit(
                                f"  ⚠ Looks like 50 MHz — half expected!")

                    # Frame rate
                    nz_fid = [v for v in fid_values if v > 0]
                    if len(nz_fid) >= 2:
                        first_fi = next(
                            i for i, v in enumerate(fid_values) if v > 0)
                        fid_delta = fid_values[-1] - fid_values[first_fi]
                        fid_wall = t_values[-1] - t_values[first_fi]
                        if fid_wall > 0 and fid_delta > 0:
                            fps = fid_delta / fid_wall
                            self.log_signal.emit(
                                f"  Frame rate: {fps:,.0f} fps")

                            sync_ticks = tps / fps if fps > 0 else 0
                            sync_us = sync_ticks * 0.01
                            self.log_signal.emit(
                                f"  Implied SYNC period: {sync_ticks:,.0f} ticks "
                                f"({sync_us:.1f} µs)")
                            if 900 < sync_ticks < 1100:
                                self.log_signal.emit(
                                    f"  >>> 10 µs SYNC (100 kfps) — as expected!")
                            elif 1800 < sync_ticks < 2200:
                                self.log_signal.emit(
                                    f"  >>> 20 µs SYNC (50 kfps) — THIS IS THE ISSUE")
                            else:
                                self.log_signal.emit(
                                    f"  >>> Unexpected SYNC period")
                else:
                    self.log_signal.emit(
                        "  Timestamp never incremented.")
                    self.log_signal.emit(
                        "  START trigger requires WireIn initialisation first.")
                    self.log_signal.emit(
                        "  → Use the Scan Triggers button to probe trigger bits,")
                    self.log_signal.emit(
                        "     or ask Gasparini for the WireIn register map.")

                self.finished_signal.emit()

        self._acq_worker = DiagAcquireWorker(board, label, duration, self)
        self._acq_worker.log_signal.connect(self._log)
        self._acq_worker.finished_signal.connect(self._on_diag_finished)
        self._acq_worker.start()

    def _on_diag_stop(self):
        """Emergency stop — fires STOP trigger immediately and sets flag."""
        self._diag_stop_flag = True
        board, label = self._get_diag_board()
        if board and board.is_open:
            ep = board._config.fpga if hasattr(board, '_config') else None
            addr = ep.TRIG_IN_STOP if ep else 0x40
            bit = ep.BIT_STOP if ep else 1
            board.fire_trigger(addr, bit)
            self._log(f"  [EMERGENCY STOP sent to {label}]")

    def _on_diag_finished(self):
        """Re-enable buttons after diagnostic completes."""
        self._diag_running = False
        self.btn_dump.setEnabled(True)
        self.btn_scan.setEnabled(True)
        self.btn_diag_start.setEnabled(True)

"""
SuperEllen CPI — Main GUI Application
=======================================
PySide6 + pyqtgraph GUI replicating the lvSuperEllenNew.vi LabView interface.

Five tabs:
    1. Controls       — start/stop, timing, voltages, live heatmaps, histograms
    2. Photon counts  — time-series photon rate monitoring
    3. Sync monitor   — live timestamp matching, frame loss, data rate asymmetry
    4. Frame browser  — per-frame coincidence analysis and diagnostics
    5. Advanced        — low-level DAC/trimmer/FIFO/sensor controls
"""

import sys
import time
import logging
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QGroupBox, QPushButton, QLabel, QSpinBox, QDoubleSpinBox,
    QComboBox, QCheckBox, QFileDialog, QStatusBar, QSplitter, QFrame,
    QLineEdit, QSizePolicy
)
from PySide6.QtCore import Qt, QTimer, Signal, Slot, QThread, QObject
from PySide6.QtGui import QFont, QColor

import pyqtgraph as pg

from config import SystemConfig, DEFAULT_CONFIG
from fpga_interface import (
    FPGAInterface, FPGABoard, MockFPGABoard, BoardManager, BoardStatus
)
from data_processor import (
    BinaryParser, FrameAccumulator, FrameMatcher,
    CoincidenceEngine, PixelMaskFilter
)
from frame_browser_tab import FrameBrowserTab
from sync_monitor_tab import SyncMonitorTab

logger = logging.getLogger(__name__)

# pyqtgraph global configuration
pg.setConfigOptions(antialias=False, imageAxisOrder='row-major')


# ═══════════════════════════════════════════════════════════════════════════════
# Acquisition Worker (runs in QThread)
# ═══════════════════════════════════════════════════════════════════════════════

class AcquisitionWorker(QObject):
    """
    Background worker that reads data from one or two FPGA boards,
    parses frames, applies pixel masking, and emits processed data
    to the GUI thread via signals.
    """

    # Signals to GUI
    data_ready_a = Signal(object)      # FrameData tuple for sensor A
    data_ready_b = Signal(object)      # FrameData tuple for sensor B
    status_a = Signal(object)          # BoardStatus for sensor A
    status_b = Signal(object)          # BoardStatus for sensor B
    error = Signal(str)
    rate_update = Signal(float, float) # (rate_a_MBs, rate_b_MBs)

    READ_SIZE = 1024 * 1024            # 1 MB per read

    def __init__(self, board_a: Optional[FPGAInterface],
                 board_b: Optional[FPGAInterface],
                 mask_b: Optional[PixelMaskFilter] = None):
        super().__init__()
        self.board_a = board_a
        self.board_b = board_b
        self.mask_b = mask_b
        self._running = False

    @Slot()
    def run(self):
        """Main acquisition loop — runs in dedicated thread."""
        self._running = True
        parser = BinaryParser()

        bytes_a = 0
        bytes_b = 0
        t0 = time.time()

        while self._running:
            # ── Read from Sensor A ──
            if self.board_a and self.board_a.is_open:
                raw_a = self.board_a.read_data(self.READ_SIZE)
                if raw_a and len(raw_a) > 0:
                    bytes_a += len(raw_a)
                    try:
                        data_a = parser.parse_all_chunks(raw_a)
                        self.data_ready_a.emit(data_a)
                    except Exception as e:
                        self.error.emit(f"Sensor A parse error: {e}")

                st_a = self.board_a.get_status()
                self.status_a.emit(st_a)

            # ── Read from Sensor B ──
            if self.board_b and self.board_b.is_open:
                raw_b = self.board_b.read_data(self.READ_SIZE)
                if raw_b and len(raw_b) > 0:
                    bytes_b += len(raw_b)
                    try:
                        data_b = parser.parse_all_chunks(raw_b)
                        # Apply pixel mask for Sensor 2
                        if self.mask_b and len(data_b[3]) > 0:
                            ids, ts, pc, rows, cols, tdcs = data_b
                            rows, cols, tdcs, pc = self.mask_b.apply(rows, cols, tdcs, pc)
                            data_b = (ids, ts, pc, rows, cols, tdcs)
                        self.data_ready_b.emit(data_b)
                    except Exception as e:
                        self.error.emit(f"Sensor B parse error: {e}")

                st_b = self.board_b.get_status()
                self.status_b.emit(st_b)

            # ── Rate calculation ──
            dt = time.time() - t0
            if dt >= 1.0:
                self.rate_update.emit(bytes_a / dt / 1e6, bytes_b / dt / 1e6)
                bytes_a = 0
                bytes_b = 0
                t0 = time.time()

    def stop(self):
        self._running = False


# ═══════════════════════════════════════════════════════════════════════════════
# Status LED Widget
# ═══════════════════════════════════════════════════════════════════════════════

class StatusLED(QWidget):
    """Colored rectangle mimicking the LabView boolean LED indicators."""

    COLORS = {
        'green': '#22c55e', 'red': '#ef4444', 'blue': '#3b82f6',
        'grey': '#6b7280', 'dark_red': '#7f1d1d', 'dark_green': '#14532d',
    }

    def __init__(self, label: str, color: str = 'grey', parent=None):
        super().__init__(parent)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._indicator = QLabel()
        self._indicator.setFixedSize(50, 22)
        self._indicator.setAlignment(Qt.AlignCenter)
        self._label = QLabel(label)
        self._layout.addWidget(self._indicator)
        self._layout.addWidget(self._label)
        self.set_color(color)

    def set_color(self, color: str):
        c = self.COLORS.get(color, color)
        self._indicator.setStyleSheet(
            f"background-color: {c}; border: 1px solid #333; border-radius: 2px;"
        )

    def set_active(self, active: bool, active_color: str = 'green'):
        self.set_color(active_color if active else 'grey')


# ═══════════════════════════════════════════════════════════════════════════════
# Controls Tab (Tab 1)
# ═══════════════════════════════════════════════════════════════════════════════

class ControlsTab(QWidget):
    """
    Replicates the LabView 'Controls' tab with:
    - Start/Stop/Exit buttons
    - Sensor timing parameters
    - Trigger configuration
    - Status LEDs
    - SPAD enable/disable and SRAM controls
    - Main reference voltages
    - Live heatmaps, histograms, and frame metadata
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        main_layout = QVBoxLayout(self)

        # ── Top row: controls and status ──
        top = QHBoxLayout()

        # Start/Stop/Exit group
        btn_group = QVBoxLayout()
        self.btn_start = QPushButton("START")
        self.btn_start.setStyleSheet("font-weight: bold; padding: 8px;")
        self.btn_stop = QPushButton("STOP")
        self.btn_stop.setStyleSheet("padding: 8px;")
        self.btn_exit = QPushButton("EXIT")
        self.btn_exit.setStyleSheet("color: #ef4444; padding: 8px;")
        self.btn_save = QPushButton("Save data\nOFF")
        self.btn_save.setCheckable(True)
        self.btn_skip = QPushButton("Skip frames\nOFF")
        self.btn_skip.setCheckable(True)
        self.lbl_frame_rate = QLabel("Frame rate: 0")
        self.spin_min_photons = QSpinBox()
        self.spin_min_photons.setRange(0, 1024)
        self.spin_min_photons.setValue(2)
        self.spin_min_photons.setPrefix("Min #photons: ")
        btn_group.addWidget(self.btn_start)
        btn_group.addWidget(self.btn_stop)
        btn_group.addWidget(self.btn_exit)
        btn_group.addWidget(self.btn_save)
        btn_group.addWidget(self.btn_skip)
        btn_group.addWidget(self.lbl_frame_rate)
        btn_group.addWidget(self.spin_min_photons)
        top.addLayout(btn_group)

        # Sensor timing group
        timing_grp = QGroupBox("Sensor timing")
        tg = QGridLayout(timing_grp)
        self.spin_reset_time = QDoubleSpinBox()
        self.spin_reset_time.setRange(0, 10000)
        self.spin_reset_time.setValue(100.0)
        self.spin_reset_time.setSuffix(" ns")
        self.spin_laser_width = QDoubleSpinBox()
        self.spin_laser_width.setRange(0, 10000)
        self.spin_laser_width.setValue(50.0)
        self.spin_laser_width.setSuffix(" ns")
        tg.addWidget(QLabel("Reset time"), 0, 0)
        tg.addWidget(self.spin_reset_time, 0, 1)
        tg.addWidget(QLabel("Laser pulse width"), 1, 0)
        tg.addWidget(self.spin_laser_width, 1, 1)
        top.addWidget(timing_grp)

        # Output trigger group
        trig_out_grp = QGroupBox("Output trigger to laser")
        tog = QGridLayout(trig_out_grp)
        self.spin_gate_delay = QDoubleSpinBox()
        self.spin_gate_delay.setRange(0, 10000)
        self.spin_gate_delay.setValue(10.0)
        self.spin_gate_delay.setSuffix(" ns")
        tog.addWidget(QLabel("Laser-to-gate delay"), 0, 0)
        tog.addWidget(self.spin_gate_delay, 0, 1)
        top.addWidget(trig_out_grp)

        # Input trigger / synchronisation group
        # Matches LabView "Input trigger from reference" section.
        # The SuperAlice board (standalone, no USB) distributes a common
        # clock to both SuperEllen sensors via BNC cables. This control
        # sets whether the sensor locks to that external clock or runs
        # on its own internal oscillator.
        sync_grp = QGroupBox("Input trigger from reference")
        tig = QGridLayout(sync_grp)
        self.combo_sync_mode = QComboBox()
        self.combo_sync_mode.addItems([
            "No external sync",
            "External sync (SuperAlice clock)",
        ])
        self.combo_sync_mode.setCurrentIndex(0)
        self.combo_sync_mode.setToolTip(
            "No external sync: sensor runs on its internal oscillator.\n"
            "Use for single-sensor testing (DCR maps, TDC calibration).\n\n"
            "External sync: sensor locks to the SuperAlice clock\n"
            "distributed via BNC. Required for dual-sensor CPI operation\n"
            "so that both sensors produce identical frame timestamps."
        )
        self.combo_ext_polarity = QComboBox()
        self.combo_ext_polarity.addItems(["Rising", "Falling"])
        self.spin_ext_delay = QDoubleSpinBox()
        self.spin_ext_delay.setRange(0, 100000)
        self.spin_ext_delay.setValue(300.0)
        self.spin_ext_delay.setSuffix(" ps")
        tig.addWidget(self.combo_sync_mode, 0, 0, 1, 2)
        tig.addWidget(QLabel("Ext polarity"), 1, 0)
        tig.addWidget(self.combo_ext_polarity, 1, 1)
        tig.addWidget(QLabel("Ext delay"), 2, 0)
        tig.addWidget(self.spin_ext_delay, 2, 1)
        top.addWidget(sync_grp)

        # Status LEDs
        led_group = QVBoxLayout()
        self.led_cmd_done = StatusLED("Cmd Done", 'green')
        self.led_running = StatusLED("Running", 'grey')
        self.led_waiting = StatusLED("Waiting", 'blue')
        self.led_usb_error = StatusLED("USB error", 'grey')
        led_group.addWidget(self.led_cmd_done)
        led_group.addWidget(self.led_running)
        led_group.addWidget(self.led_waiting)
        led_group.addWidget(self.led_usb_error)
        top.addLayout(led_group)

        # SPAD SRAM controls
        sram_grp = QGroupBox("SPAD enabling/\ndisabling")
        sg = QVBoxLayout(sram_grp)
        self.btn_reset_sram = QPushButton("Reset SRAM")
        self.btn_write_sram = QPushButton("Write SRAM")
        self.btn_dcr_start = QPushButton("DCR meas start")
        self.spin_dcr_time = QDoubleSpinBox()
        self.spin_dcr_time.setRange(0.1, 10000)
        self.spin_dcr_time.setValue(1.0)
        self.spin_dcr_time.setSuffix(" ms")
        sg.addWidget(self.btn_reset_sram)
        sg.addWidget(self.btn_write_sram)
        sg.addWidget(self.btn_dcr_start)
        sg.addWidget(self.spin_dcr_time)
        top.addWidget(sram_grp)

        # DCR and SRAM maps
        maps_layout = QVBoxLayout()
        self.dcr_map = pg.ImageView()
        self.dcr_map.setFixedSize(120, 120)
        self.dcr_map.ui.roiBtn.hide()
        self.dcr_map.ui.menuBtn.hide()
        self.sram_map = pg.ImageView()
        self.sram_map.setFixedSize(120, 120)
        self.sram_map.ui.roiBtn.hide()
        self.sram_map.ui.menuBtn.hide()
        maps_layout.addWidget(QLabel("DCR map"))
        maps_layout.addWidget(self.dcr_map)
        maps_layout.addWidget(QLabel("SRAM map"))
        maps_layout.addWidget(self.sram_map)
        top.addLayout(maps_layout)

        # Main reference voltages
        volt_grp = QGroupBox("Main reference\nvoltages")
        vg = QGridLayout(volt_grp)
        self.spin_vquench = QDoubleSpinBox()
        self.spin_vquench.setRange(0, 5000)
        self.spin_vquench.setValue(200.0)
        self.spin_vquench.setSuffix(" mV")
        self.spin_vspad = QDoubleSpinBox()
        self.spin_vspad.setRange(0, 30)
        self.spin_vspad.setValue(21.30)
        self.spin_vspad.setSuffix(" V")
        self.spin_vspad.setDecimals(2)
        self.spin_tdc_vctrl = QDoubleSpinBox()
        self.spin_tdc_vctrl.setRange(0, 5)
        self.spin_tdc_vctrl.setValue(2.24)
        self.spin_tdc_vctrl.setSuffix(" V")
        self.spin_tdc_vctrl.setDecimals(2)
        vg.addWidget(QLabel("Vquench (DAC2)"), 0, 0)
        vg.addWidget(self.spin_vquench, 0, 1)
        vg.addWidget(QLabel("VSPAD"), 1, 0)
        vg.addWidget(self.spin_vspad, 1, 1)
        vg.addWidget(QLabel("TdcVctrl (DAC5)"), 2, 0)
        vg.addWidget(self.spin_tdc_vctrl, 2, 1)
        top.addWidget(volt_grp)

        # Frame metadata
        meta_layout = QGridLayout()
        self.lbl_frame_id = QLabel("Frame ID [frame]: 0")
        self.lbl_timestamp = QLabel("Frame timestamp [s]: 0.0000")
        self.lbl_data_rate = QLabel("Data rate [MB/s]: 0")
        meta_layout.addWidget(self.lbl_frame_id, 0, 0)
        meta_layout.addWidget(self.lbl_timestamp, 1, 0)
        meta_layout.addWidget(self.lbl_data_rate, 2, 0)
        top.addLayout(meta_layout)

        main_layout.addLayout(top)

        # ── Bottom row: visualizations ──
        bottom = QHBoxLayout()

        # Photon timestamps plot (placeholder for raw TDC scatter)
        self.ts_plot = pg.PlotWidget(title="Photon timestamps")
        self.ts_plot.setLabel('bottom', 'Frame')
        self.ts_plot.setLabel('left', 'TDC code')
        self.ts_scatter = pg.ScatterPlotItem(size=2, pen=None,
                                              brush=pg.mkBrush(255, 255, 255, 120))
        self.ts_plot.addItem(self.ts_scatter)
        bottom.addWidget(self.ts_plot, stretch=2)

        # Accumulated photon counts heatmap
        heatmap_layout = QVBoxLayout()
        self.heatmap = pg.ImageView()
        self.heatmap.ui.roiBtn.hide()
        self.heatmap.ui.menuBtn.hide()
        heatmap_layout.addWidget(QLabel("Accumulated photon counts"))
        heatmap_layout.addWidget(self.heatmap)

        accum_controls = QHBoxLayout()
        self.lbl_total_counts = QLabel("Total counts: 0")
        self.lbl_cnts_pix_frm = QLabel("Cnts/pix/frm: 0")
        self.spin_num_accum = QSpinBox()
        self.spin_num_accum.setRange(1, 10000000)
        self.spin_num_accum.setValue(10000)
        self.spin_num_accum.setPrefix("Num. accum.: ")
        self.spin_clamp = QSpinBox()
        self.spin_clamp.setRange(1, 100000)
        self.spin_clamp.setValue(1000)
        self.spin_clamp.setPrefix("Clamp: ")
        self.btn_full_range = QPushButton("Full range")
        accum_controls.addWidget(self.lbl_total_counts)
        accum_controls.addWidget(self.lbl_cnts_pix_frm)
        accum_controls.addWidget(self.spin_num_accum)
        accum_controls.addWidget(self.spin_clamp)
        accum_controls.addWidget(self.btn_full_range)
        heatmap_layout.addLayout(accum_controls)
        bottom.addLayout(heatmap_layout, stretch=2)

        # TDC histogram
        hist_layout = QVBoxLayout()
        self.hist_plot = pg.PlotWidget(title="Histogram of pixel timestamps")
        self.hist_plot.setLabel('bottom', 'Bin (TDC code)')
        self.hist_plot.setLabel('left', 'Amplitude')
        self.hist_bar = pg.BarGraphItem(x=np.arange(255), height=np.zeros(255),
                                         width=1.0, brush='w')
        self.hist_plot.addItem(self.hist_bar)
        hist_layout.addWidget(self.hist_plot)

        hist_controls = QHBoxLayout()
        self.spin_pix_row = QSpinBox()
        self.spin_pix_row.setRange(0, 31)
        self.spin_pix_row.setPrefix("Pixel row: ")
        self.spin_pix_col = QSpinBox()
        self.spin_pix_col.setRange(0, 31)
        self.spin_pix_col.setPrefix("Pixel col: ")
        self.btn_reset_hist = QPushButton("Reset histogram")
        self.btn_save_hist = QPushButton("Save histogram")
        hist_controls.addWidget(self.spin_pix_row)
        hist_controls.addWidget(self.spin_pix_col)
        hist_controls.addWidget(self.btn_reset_hist)
        hist_controls.addWidget(self.btn_save_hist)
        hist_layout.addLayout(hist_controls)
        bottom.addLayout(hist_layout, stretch=3)

        main_layout.addLayout(bottom)

    def update_status(self, st: BoardStatus):
        """Update status LEDs and metadata labels."""
        self.led_cmd_done.set_active(st.cmd_done, 'green')
        self.led_running.set_active(st.running, 'green')
        self.led_waiting.set_active(st.waiting, 'blue')
        self.led_usb_error.set_active(st.usb_error, 'red')
        self.lbl_frame_id.setText(f"Frame ID [frame]: {st.frame_id}")
        self.lbl_timestamp.setText(f"Frame timestamp [s]: {st.timestamp_s:.4f}")
        self.lbl_data_rate.setText(f"Data rate [MB/s]: {st.data_rate_MBs:.1f}")


# ═══════════════════════════════════════════════════════════════════════════════
# Photon Counts Over Time Tab (Tab 2)
# ═══════════════════════════════════════════════════════════════════════════════

class CountsTab(QWidget):
    """Time-series photon count monitoring for both sensors."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        # Frames per sample control
        ctrl = QHBoxLayout()
        self.spin_frames_per_sample = QSpinBox()
        self.spin_frames_per_sample.setRange(1, 1000000)
        self.spin_frames_per_sample.setValue(1000)
        ctrl.addWidget(QLabel("Number of frames to accumulate per sample:"))
        ctrl.addWidget(self.spin_frames_per_sample)
        ctrl.addStretch()
        layout.addLayout(ctrl)

        # Two time-series plots side by side
        plots = QHBoxLayout()
        self.plot_a = pg.PlotWidget(title="Sensor 1 — Photon counts over time")
        self.plot_a.setLabel('bottom', 'Samples')
        self.plot_a.setLabel('left', 'Photon counts')
        self.curve_a = self.plot_a.plot(pen='c')

        self.plot_b = pg.PlotWidget(title="Sensor 2 — Photon counts over time")
        self.plot_b.setLabel('bottom', 'Samples')
        self.plot_b.setLabel('left', 'Photon counts')
        self.curve_b = self.plot_b.plot(pen='m')

        plots.addWidget(self.plot_a)
        plots.addWidget(self.plot_b)
        layout.addLayout(plots)

        # Data buffers
        self.max_samples = 1000
        self.data_a = np.zeros(self.max_samples)
        self.data_b = np.zeros(self.max_samples)
        self.idx = 0

    def add_sample(self, counts_a: int, counts_b: int):
        i = self.idx % self.max_samples
        self.data_a[i] = counts_a
        self.data_b[i] = counts_b
        self.idx += 1

        n = min(self.idx, self.max_samples)
        if self.idx <= self.max_samples:
            self.curve_a.setData(self.data_a[:n])
            self.curve_b.setData(self.data_b[:n])
        else:
            start = self.idx % self.max_samples
            self.curve_a.setData(np.roll(self.data_a, -start)[:n])
            self.curve_b.setData(np.roll(self.data_b, -start)[:n])


# ═══════════════════════════════════════════════════════════════════════════════
# Advanced Controls Tab (Tab 3)
# ═══════════════════════════════════════════════════════════════════════════════

class AdvancedTab(QWidget):
    """Low-level FPGA controls matching the LabView Advanced Controls tab."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # Library path
        path_layout = QHBoxLayout()
        path_layout.addWidget(QLabel("Library path:"))
        self.edit_lib_path = QLineEdit(
            r"C:\Users\Quantumoptics\Desktop\OkSuperEllen\LabView_library"
        )
        self.edit_lib_path.setReadOnly(True)
        path_layout.addWidget(self.edit_lib_path)
        layout.addLayout(path_layout)

        err_layout = QHBoxLayout()
        err_layout.addWidget(QLabel("Error:"))
        self.lbl_error = QLabel("0")
        err_layout.addWidget(self.lbl_error)
        err_layout.addStretch()
        layout.addLayout(err_layout)

        # Main row of control groups
        groups = QHBoxLayout()

        # Other sensor timing
        timing_grp = QGroupBox("Other sensor timing")
        tg = QGridLayout(timing_grp)
        self.spin_watchdog = QDoubleSpinBox()
        self.spin_watchdog.setRange(0, 1000)
        self.spin_watchdog.setValue(10.0)
        self.spin_watchdog.setSuffix(" µs")
        self.spin_gate_time = QDoubleSpinBox()
        self.spin_gate_time.setRange(0, 10000)
        self.spin_gate_time.setValue(50.0)
        self.spin_gate_time.setSuffix(" ns")
        self.spin_eval_time = QDoubleSpinBox()
        self.spin_eval_time.setRange(0, 10000)
        self.spin_eval_time.setValue(700.0)
        self.spin_eval_time.setSuffix(" ns")
        tg.addWidget(QLabel("Watchdog time"), 0, 0)
        tg.addWidget(self.spin_watchdog, 0, 1)
        tg.addWidget(QLabel("Gate time"), 1, 0)
        tg.addWidget(self.spin_gate_time, 1, 1)
        tg.addWidget(QLabel("Eval time"), 2, 0)
        tg.addWidget(self.spin_eval_time, 2, 1)
        groups.addWidget(timing_grp)

        # Sensor controls
        sensor_grp = QGroupBox("Sensor controls")
        scg = QVBoxLayout(sensor_grp)
        self.btn_recharge = QPushButton("Recharge ON")
        self.btn_gate_after = QPushButton("Gate after recharge")
        self.btn_row_skip = QPushButton("Row skip ON")
        self.btn_row_skip.setCheckable(True)
        self.btn_row_skip.setChecked(True)
        scg.addWidget(self.btn_recharge)
        scg.addWidget(self.btn_gate_after)
        scg.addWidget(self.btn_row_skip)
        groups.addWidget(sensor_grp)

        # Sensor pad configuration
        pad_grp = QGroupBox("Sensor pad configuration")
        pg_layout = QVBoxLayout(pad_grp)
        self.btn_reset_config = QPushButton("Reset ConfigReg")
        self.spin_drive = QSpinBox()
        self.spin_drive.setRange(0, 15)
        self.spin_drive.setValue(5)
        self.spin_drive.setPrefix("Drive strength: ")
        self.spin_slew = QSpinBox()
        self.spin_slew.setRange(0, 3)
        self.spin_slew.setValue(1)
        self.spin_slew.setPrefix("Slew: ")
        pg_layout.addWidget(self.btn_reset_config)
        pg_layout.addWidget(self.spin_drive)
        pg_layout.addWidget(self.spin_slew)
        groups.addWidget(pad_grp)

        # LED controls
        led_grp = QGroupBox("LED controls")
        lg = QVBoxLayout(led_grp)
        self.btn_leds_off = QPushButton("LEDs off")
        self.btn_test_led = QPushButton("Test LED off")
        lg.addWidget(self.btn_leds_off)
        lg.addWidget(self.btn_test_led)
        groups.addWidget(led_grp)

        # FIFO status
        fifo_grp = QGroupBox("FIFO status")
        fg = QVBoxLayout(fifo_grp)
        self.fifo_leds = {}
        for name, color in [
            ("FIFO out empty", "red"), ("FIFO in empty", "blue"),
            ("FIFO out WR", "red"), ("FIFO in WR", "red"),
            ("FIFO out RD", "red"), ("FIFO in RD", "red"),
        ]:
            led = StatusLED(name, color)
            self.fifo_leds[name] = led
            fg.addWidget(led)
        groups.addWidget(fifo_grp)

        layout.addLayout(groups)

        # Bottom row: DAC, trimmers, reference voltages
        bottom = QHBoxLayout()

        # Digital trimmers
        trim_grp = QGroupBox("Digital trimmers controls")
        trg = QGridLayout(trim_grp)
        self.combo_trim_sel = QComboBox()
        self.combo_trim_sel.addItems(["A", "B"])
        self.spin_trim_addr = QSpinBox()
        self.spin_trim_addr.setRange(0, 255)
        self.spin_trim_addr.setValue(40)
        self.spin_trim_cmd = QSpinBox()
        self.spin_trim_cmd.setRange(0, 255)
        self.spin_trim_val = QSpinBox()
        self.spin_trim_val.setRange(0, 255)
        self.spin_trim_val.setValue(100)
        self.btn_digtrim_write = QPushButton("DigTrim WRITE")
        trg.addWidget(QLabel("Sel"), 0, 0)
        trg.addWidget(self.combo_trim_sel, 0, 1)
        trg.addWidget(QLabel("Addr"), 0, 2)
        trg.addWidget(self.spin_trim_addr, 0, 3)
        trg.addWidget(QLabel("Cmd"), 1, 0)
        trg.addWidget(self.spin_trim_cmd, 1, 1)
        trg.addWidget(QLabel("Val"), 1, 2)
        trg.addWidget(self.spin_trim_val, 1, 3)
        trg.addWidget(self.btn_digtrim_write, 2, 0, 1, 4)
        bottom.addWidget(trim_grp)

        # DAC controls
        dac_grp = QGroupBox("DACs controls")
        dg = QGridLayout(dac_grp)
        self.combo_dac_sel = QComboBox()
        self.combo_dac_sel.addItems(["A", "B"])
        self.spin_dac_addr = QSpinBox()
        self.spin_dac_addr.setRange(0, 255)
        self.spin_dac_cmd = QSpinBox()
        self.spin_dac_cmd.setRange(0, 255)
        self.spin_dac_cmd.setValue(3)
        self.spin_dac_val = QSpinBox()
        self.spin_dac_val.setRange(0, 255)
        self.spin_dac_val.setValue(100)
        self.btn_dac_write = QPushButton("DAC WRITE")
        dg.addWidget(QLabel("Sel"), 0, 0)
        dg.addWidget(self.combo_dac_sel, 0, 1)
        dg.addWidget(QLabel("Addr"), 0, 2)
        dg.addWidget(self.spin_dac_addr, 0, 3)
        dg.addWidget(QLabel("Cmd"), 1, 0)
        dg.addWidget(self.spin_dac_cmd, 1, 1)
        dg.addWidget(QLabel("Val"), 1, 2)
        dg.addWidget(self.spin_dac_val, 1, 3)
        dg.addWidget(self.btn_dac_write, 2, 0, 1, 4)
        bottom.addWidget(dac_grp)

        # Other reference voltages
        ref_grp = QGroupBox("Other reference voltages")
        rg = QGridLayout(ref_grp)
        ref_params = [
            ("Iref1", "6", "µA"), ("Iref2", "6", "µA"),
            ("ActMonIpix (Iref0)", "17", "µA"),
            ("ActMonIb (Iref3)", "10", "µA"),
            ("IrowEmpty (Iref4)", "6", "µA"),
            ("Vclamp (DAC1)", "2.2", "V"),
            ("ActMonVcn (DAC3)", "1.5", "V"),
            ("ActMonVcp (DAC4)", "300", "mV"),
        ]
        self.ref_spins = {}
        for i, (name, default, unit) in enumerate(ref_params):
            lbl = QLabel(name)
            spin = QDoubleSpinBox()
            spin.setRange(0, 50000)
            spin.setValue(float(default))
            spin.setSuffix(f" {unit}")
            rg.addWidget(lbl, i // 3, (i % 3) * 2)
            rg.addWidget(spin, i // 3, (i % 3) * 2 + 1)
            self.ref_spins[name] = spin
        bottom.addWidget(ref_grp)

        layout.addLayout(bottom)
        layout.addStretch()


# ═══════════════════════════════════════════════════════════════════════════════
# Main Window
# ═══════════════════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    """
    Main application window with three tabs matching lvSuperEllenNew.vi.
    Manages the acquisition worker thread and data processing pipeline.
    """

    def __init__(self, config: Optional[SystemConfig] = None, mock: bool = True,
                 board_manager: Optional['BoardManager'] = None,
                 single_sensor: Optional[int] = None):
        """
        Args:
            config: system configuration
            mock: use simulated data
            board_manager: pre-built BoardManager (if None, creates one internally)
            single_sensor: None = dual-sensor mode (both sensors, sync monitor enabled)
                           1 = single-sensor mode, Sensor 1 only (current two-PC workflow)
                           2 = single-sensor mode, Sensor 2 only (current two-PC workflow)
        """
        super().__init__()
        self.config = config or DEFAULT_CONFIG
        self.mock = mock
        self.single_sensor = single_sensor  # None=dual, 1=sensor A only, 2=sensor B only

        # Processing state
        self.accum_a = FrameAccumulator()
        self.accum_b = FrameAccumulator()
        self.coincidence = CoincidenceEngine()
        self.mask_b = PixelMaskFilter(self.config.pixel_mask.sensor_2_stuck_pixels)

        # Board manager — use provided one or create new
        if board_manager is not None:
            self.board_mgr = board_manager
        else:
            self.board_mgr = BoardManager(self.config, mock=self.mock)

        # Acquisition thread
        self._acq_thread: Optional[QThread] = None
        self._acq_worker: Optional[AcquisitionWorker] = None
        self._acquiring = False

        # Photon count accumulators for time-series
        self._photons_a_buffer = 0
        self._photons_b_buffer = 0
        self._frames_a_buffer = 0
        self._frames_b_buffer = 0

        self._build_ui()
        self._connect_signals()
        self._start_display_timer()

        # Auto-discover boards only if no board_manager was provided
        if board_manager is None:
            n = self.board_mgr.discover_and_open()
            if self.board_mgr.mock:
                self.statusBar().showMessage(
                    "Mock mode: 2 simulated sensors. "
                    "Use --hardware for real sensors (requires Opal Kelly SDK)."
                )
            elif n == 0:
                self.statusBar().showMessage(
                    "No sensors found. Check USB connections and ensure "
                    "LabView is closed (it locks the device)."
                )
            elif n == 1:
                self.statusBar().showMessage(
                    f"Hardware: 1 sensor connected "
                    f"({self.board_mgr.board_a.serial_number}). "
                    f"Sync monitor requires both sensors on this PC."
                )
            else:
                self.statusBar().showMessage(
                    f"Hardware: 2 sensors connected "
                    f"(A={self.board_mgr.board_a.serial_number}, "
                    f"B={self.board_mgr.board_b.serial_number}). "
                    f"Ready for dual-sensor CPI acquisition."
                )
        else:
            n_a = 1 if self.board_mgr.board_a else 0
            n_b = 1 if self.board_mgr.board_b else 0
            self.statusBar().showMessage(
                f"{'Mock mode' if self.mock else 'Hardware'}: "
                f"Sensor A={'ready' if n_a else 'none'}, "
                f"Sensor B={'ready' if n_b else 'none'}"
            )

        # Give the sync monitor direct access to the boards for register polling
        self.sync_monitor_tab.set_boards(
            self.board_mgr.board_a, self.board_mgr.board_b
        )

    def _build_ui(self):
        self.setWindowTitle(self.config.gui.window_title)
        self.resize(self.config.gui.window_width, self.config.gui.window_height)

        # Tab widget (matching LabView's three tabs + frame browser)
        self.tabs = QTabWidget()
        self.controls_tab = ControlsTab()
        self.counts_tab = CountsTab()
        self.sync_monitor_tab = SyncMonitorTab()
        self.frame_browser_tab = FrameBrowserTab()
        self.advanced_tab = AdvancedTab()

        self.tabs.addTab(self.controls_tab, "Controls")
        self.tabs.addTab(self.counts_tab, "Photon counts over time")
        self.tabs.addTab(self.sync_monitor_tab, "Sync monitor")
        self.tabs.addTab(self.frame_browser_tab, "Frame browser")
        self.tabs.addTab(self.advanced_tab, "Advanced controls")

        self.setCentralWidget(self.tabs)

        # Status bar
        self.setStatusBar(QStatusBar())

    def _connect_signals(self):
        ct = self.controls_tab

        # Start/Stop/Exit
        ct.btn_start.clicked.connect(self.start_acquisition)
        ct.btn_stop.clicked.connect(self.stop_acquisition)
        ct.btn_exit.clicked.connect(self.close)

        # Save toggle
        ct.btn_save.toggled.connect(self._toggle_save)

        # SRAM controls
        ct.btn_reset_sram.clicked.connect(self._reset_sram)

        # Histogram controls
        ct.btn_reset_hist.clicked.connect(self._reset_histograms)
        ct.btn_full_range.clicked.connect(self._set_full_range)

        # Pixel selector for histogram
        ct.spin_pix_row.valueChanged.connect(self._update_pixel_histogram)
        ct.spin_pix_col.valueChanged.connect(self._update_pixel_histogram)

    def _start_display_timer(self):
        """Timer for refreshing GUI displays independent of acquisition rate."""
        self._display_timer = QTimer(self)
        self._display_timer.timeout.connect(self._refresh_display)
        self._display_timer.start(self.config.gui.display_refresh_ms)

    # ── Acquisition control ──────────────────────────────────────────────────

    def start_acquisition(self):
        if self._acquiring:
            return

        board_a = self.board_mgr.board_a
        board_b = self.board_mgr.board_b

        # ── Configure synchronisation ──
        # The SuperAlice board (standalone, no USB) distributes a common
        # clock to both SuperEllen sensors via BNC cables. The sync_mode
        # setting controls whether each sensor locks to that external clock
        # or runs on its own internal oscillator.
        #   sync_mode 0 = "No external sync"  (internal oscillator)
        #   sync_mode 1 = "External sync"     (lock to SuperAlice clock)
        # Both sensors should use the same setting.
        sync_mode = self.controls_tab.combo_sync_mode.currentIndex()
        rising = self.controls_tab.combo_ext_polarity.currentText() == "Rising"
        delay_ps = self.controls_tab.spin_ext_delay.value()
        use_external = (sync_mode == 1)

        if board_a:
            board_a.set_trigger_config(external=use_external, rising=rising, delay_ps=delay_ps)
        if board_b:
            board_b.set_trigger_config(external=use_external, rising=rising, delay_ps=delay_ps)

        if use_external:
            logger.info("Sync: both sensors locked to SuperAlice external clock")
        else:
            logger.info("Sync: internal oscillator (standalone / single-sensor mode)")

        # ── Start acquisition on both boards ──
        if board_a:
            board_a.start_acquisition()
        if board_b:
            board_b.start_acquisition()

        # Reset accumulators
        self.accum_a.reset()
        self.accum_b.reset()
        self.coincidence.reset()
        self.sync_monitor_tab.reset()

        # Create worker and thread
        self._acq_thread = QThread()
        self._acq_worker = AcquisitionWorker(board_a, board_b, self.mask_b)
        self._acq_worker.moveToThread(self._acq_thread)

        # Connect worker signals
        self._acq_worker.data_ready_a.connect(self._on_data_a)
        self._acq_worker.data_ready_b.connect(self._on_data_b)
        self._acq_worker.status_a.connect(self._on_status_a)
        self._acq_worker.status_b.connect(self._on_status_b)
        self._acq_worker.error.connect(self._on_error)
        self._acq_worker.rate_update.connect(self._on_rate_update)

        self._acq_thread.started.connect(self._acq_worker.run)
        self._acq_thread.start()

        self._acquiring = True
        self.statusBar().showMessage("Acquisition running...")

    def stop_acquisition(self):
        if not self._acquiring:
            return

        if self._acq_worker:
            self._acq_worker.stop()
        if self._acq_thread:
            self._acq_thread.quit()
            self._acq_thread.wait(2000)

        board_a = self.board_mgr.board_a
        board_b = self.board_mgr.board_b
        if board_a:
            board_a.stop_acquisition()
        if board_b:
            board_b.stop_acquisition()

        self._acquiring = False
        self.statusBar().showMessage("Acquisition stopped.")

    # ── Data handlers (called from worker signals) ───────────────────────────

    @Slot(object)
    def _on_data_a(self, data):
        ids, ts, pc, rows, cols, tdcs = data
        if len(ids) > 0:
            self.accum_a.accumulate(rows, cols, tdcs, pc)
            self._photons_a_buffer += len(rows)
            self._frames_a_buffer += len(ids)
            # Feed into frame store for frame-level analysis
            self.frame_browser_tab.ingest_data(1, ids, ts, pc, rows, cols, tdcs)
            # Feed into sync monitor (estimate raw bytes from parsed data)
            raw_bytes = len(ids) * 16 + len(rows) * 3  # header + pixel data
            self.sync_monitor_tab.update_sensor_a(ids, ts, pc, raw_bytes)

    @Slot(object)
    def _on_data_b(self, data):
        ids, ts, pc, rows, cols, tdcs = data
        if len(ids) > 0:
            self.accum_b.accumulate(rows, cols, tdcs, pc)
            self._photons_b_buffer += len(rows)
            self._frames_b_buffer += len(ids)
            # Feed into frame store for frame-level analysis
            self.frame_browser_tab.ingest_data(2, ids, ts, pc, rows, cols, tdcs)
            # Feed into sync monitor
            raw_bytes = len(ids) * 16 + len(rows) * 3
            self.sync_monitor_tab.update_sensor_b(ids, ts, pc, raw_bytes)

    @Slot(object)
    def _on_status_a(self, status: BoardStatus):
        self.controls_tab.update_status(status)

    @Slot(object)
    def _on_status_b(self, status: BoardStatus):
        pass  # Could update a second set of status indicators

    @Slot(str)
    def _on_error(self, msg):
        logger.error(msg)
        self.statusBar().showMessage(f"Error: {msg}")

    @Slot(float, float)
    def _on_rate_update(self, rate_a, rate_b):
        self.controls_tab.lbl_data_rate.setText(
            f"Data rate [MB/s]: A={rate_a:.1f}  B={rate_b:.1f}"
        )

    # ── Display refresh ──────────────────────────────────────────────────────

    def _refresh_display(self):
        """Called by display timer — updates all visualizations."""
        ct = self.controls_tab

        # Heatmap: sensor A intensity
        img = self.accum_a.intensity_map.copy()
        clamp = ct.spin_clamp.value()
        img = np.clip(img, 0, clamp)
        self.controls_tab.heatmap.setImage(img.T, autoLevels=True, autoRange=False)

        # Counts labels
        ct.lbl_total_counts.setText(f"Total counts: {self.accum_a.total_counts}")
        ct.lbl_cnts_pix_frm.setText(
            f"Cnts/pix/frm: {self.accum_a.counts_per_pixel_per_frame:.4f}"
        )
        ct.lbl_frame_rate.setText(f"Frame rate: {self.accum_a.frame_count}")

        # TDC histogram
        row = ct.spin_pix_row.value()
        col = ct.spin_pix_col.value()
        hist = self.accum_a.get_pixel_histogram(row, col)
        self.controls_tab.hist_bar.setOpts(height=hist)

        # Time-series (photon counts over time tab)
        fpt = self.counts_tab.spin_frames_per_sample.value()
        if self._frames_a_buffer >= fpt:
            self.counts_tab.add_sample(self._photons_a_buffer,
                                       self._photons_b_buffer)
            self._photons_a_buffer = 0
            self._photons_b_buffer = 0
            self._frames_a_buffer = 0
            self._frames_b_buffer = 0

        # Frame browser statistics (only refresh if that tab is visible)
        if self.tabs.currentWidget() is self.frame_browser_tab:
            self.frame_browser_tab.refresh_stats_display()

        # Sync monitor (only refresh if visible)
        if self.tabs.currentWidget() is self.sync_monitor_tab:
            self.sync_monitor_tab.refresh_display()

    # ── Button handlers ──────────────────────────────────────────────────────

    def _toggle_save(self, checked):
        self.controls_tab.btn_save.setText(
            "Save data\nON" if checked else "Save data\nOFF"
        )

    def _reset_sram(self):
        if self.board_mgr.board_a:
            self.board_mgr.board_a.reset_sram()
        if self.board_mgr.board_b:
            self.board_mgr.board_b.reset_sram()

    def _reset_histograms(self):
        self.accum_a.reset()
        self.accum_b.reset()

    def _set_full_range(self):
        self.controls_tab.spin_clamp.setValue(
            int(self.accum_a.intensity_map.max()) or 1
        )

    def _update_pixel_histogram(self):
        # Triggered when pixel row/col spinners change — refresh on next timer tick
        pass

    # ── Cleanup ──────────────────────────────────────────────────────────────

    def closeEvent(self, event):
        self.stop_acquisition()
        self.board_mgr.close_all()
        event.accept()

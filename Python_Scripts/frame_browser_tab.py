"""
SuperEllen CPI — Frame Browser Tab
====================================
GUI component for frame-by-frame inspection and coincidence analysis.

Layout:
    ┌─────────────────────────────────────────────────────────────────┐
    │  Navigation: [|<] [<] [Frame spinner] [>] [>|]  [Jump to coinc]│
    ├──────────────────┬──────────────────┬───────────────────────────┤
    │  Sensor A 32×32  │  Sensor B 32×32  │  Coincidence details      │
    │  (hit map)       │  (hit map)       │  • pixel pairs            │
    │                  │                  │  • TDC codes              │
    │                  │                  │  • Δ TDC                  │
    ├──────────────────┴──────────────────┴───────────────────────────┤
    │  Statistics panel:                                               │
    │  • Frame classification breakdown (pie/bar)                     │
    │  • Coincidence rate (rolling)                                   │
    │  • CAR                                                          │
    │  • Δ TDC histogram                                              │
    │  • Spatial coincidence map                                      │
    └─────────────────────────────────────────────────────────────────┘
"""

import numpy as np

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QGroupBox,
    QPushButton, QLabel, QSpinBox, QSlider, QTextEdit, QSplitter,
    QComboBox, QCheckBox, QProgressBar, QFrame
)
from PySide6.QtCore import Qt, Signal, Slot, QTimer

import pyqtgraph as pg

from frame_analysis import (
    FrameStore, FramePairAnalyzer, CoincidenceTracker,
    FramePairRecord, FrameExporter
)


class FrameBrowserTab(QWidget):
    """
    Frame-level analysis tab for the SuperEllen CPI GUI.

    Can operate in two modes:
        1. Live mode: frames are added during acquisition, browser
           updates in real time
        2. Offline mode: all frames loaded from .bin files, full
           random access available immediately
    """

    # Emitted when user requests to export a frame pair
    export_requested = Signal(int)  # pair index

    def __init__(self, parent=None):
        super().__init__(parent)

        self.frame_store = FrameStore(max_frames=500000)
        self.analyzer = FramePairAnalyzer(tdc_window=10)
        self.tracker = CoincidenceTracker(window_size=10000)

        self._current_pair_index = 0
        self._current_result: FramePairRecord = None
        self._auto_advance = False
        self._analysis_running = False

        self._build_ui()
        self._connect_signals()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # ── Navigation bar ──
        nav = QHBoxLayout()

        self.btn_first = QPushButton("|◀")
        self.btn_first.setFixedWidth(40)
        self.btn_prev = QPushButton("◀")
        self.btn_prev.setFixedWidth(40)

        self.spin_pair = QSpinBox()
        self.spin_pair.setRange(0, 0)
        self.spin_pair.setPrefix("Frame pair: ")
        self.spin_pair.setMinimumWidth(180)

        self.btn_next = QPushButton("▶")
        self.btn_next.setFixedWidth(40)
        self.btn_last = QPushButton("▶|")
        self.btn_last.setFixedWidth(40)

        self.btn_prev_coinc = QPushButton("◀ Prev coincidence")
        self.btn_next_coinc = QPushButton("Next coincidence ▶")

        self.lbl_total_pairs = QLabel("/ 0 pairs")

        self.spin_tdc_window = QSpinBox()
        self.spin_tdc_window.setRange(1, 127)
        self.spin_tdc_window.setValue(10)
        self.spin_tdc_window.setPrefix("TDC window: ±")
        self.spin_tdc_window.setSuffix(" codes")

        self.btn_analyze_all = QPushButton("Analyze all frames")
        self.btn_analyze_all.setStyleSheet("font-weight: bold;")

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setMaximumWidth(200)

        nav.addWidget(self.btn_first)
        nav.addWidget(self.btn_prev)
        nav.addWidget(self.spin_pair)
        nav.addWidget(self.lbl_total_pairs)
        nav.addWidget(self.btn_next)
        nav.addWidget(self.btn_last)
        nav.addSpacing(20)
        nav.addWidget(self.btn_prev_coinc)
        nav.addWidget(self.btn_next_coinc)
        nav.addSpacing(20)
        nav.addWidget(self.spin_tdc_window)
        nav.addSpacing(20)
        nav.addWidget(self.btn_analyze_all)
        nav.addWidget(self.progress)
        nav.addStretch()

        layout.addLayout(nav)

        # ── Main content: sensor maps + coincidence details ──
        splitter = QSplitter(Qt.Horizontal)

        # Sensor A map
        sensor_a_widget = QWidget()
        sa_layout = QVBoxLayout(sensor_a_widget)
        self.lbl_frame_a = QLabel("Sensor A — Frame ID: — | Photons: 0")
        self.lbl_frame_a.setStyleSheet("font-weight: bold; color: #22d3ee;")
        self.map_a = pg.ImageView()
        self.map_a.ui.roiBtn.hide()
        self.map_a.ui.menuBtn.hide()
        self.map_a.setColorMap(pg.colormap.get('viridis'))
        sa_layout.addWidget(self.lbl_frame_a)
        sa_layout.addWidget(self.map_a)
        splitter.addWidget(sensor_a_widget)

        # Sensor B map
        sensor_b_widget = QWidget()
        sb_layout = QVBoxLayout(sensor_b_widget)
        self.lbl_frame_b = QLabel("Sensor B — Frame ID: — | Photons: 0")
        self.lbl_frame_b.setStyleSheet("font-weight: bold; color: #c084fc;")
        self.map_b = pg.ImageView()
        self.map_b.ui.roiBtn.hide()
        self.map_b.ui.menuBtn.hide()
        self.map_b.setColorMap(pg.colormap.get('magma'))
        sb_layout.addWidget(self.lbl_frame_b)
        sb_layout.addWidget(self.map_b)
        splitter.addWidget(sensor_b_widget)

        # Coincidence details panel
        details_widget = QWidget()
        det_layout = QVBoxLayout(details_widget)

        self.lbl_classification = QLabel("Classification: —")
        self.lbl_classification.setStyleSheet("font-size: 14px; font-weight: bold;")

        self.lbl_coinc_count = QLabel("Coincidences in this frame: 0")

        self.txt_details = QTextEdit()
        self.txt_details.setReadOnly(True)
        self.txt_details.setMaximumHeight(200)
        self.txt_details.setStyleSheet("font-family: monospace; font-size: 11px;")

        self.btn_export_pair = QPushButton("Export this pair to CSV")

        det_layout.addWidget(self.lbl_classification)
        det_layout.addWidget(self.lbl_coinc_count)
        det_layout.addWidget(QLabel("Photon events:"))
        det_layout.addWidget(self.txt_details)
        det_layout.addWidget(self.btn_export_pair)
        det_layout.addStretch()
        splitter.addWidget(details_widget)

        splitter.setSizes([300, 300, 250])
        layout.addWidget(splitter, stretch=3)

        # ── Statistics panel ──
        stats_splitter = QSplitter(Qt.Horizontal)

        # Text statistics
        stats_text = QGroupBox("Running Statistics")
        st_layout = QVBoxLayout(stats_text)
        self.txt_stats = QTextEdit()
        self.txt_stats.setReadOnly(True)
        self.txt_stats.setStyleSheet("font-family: monospace; font-size: 11px;")
        self.txt_stats.setMaximumHeight(180)
        st_layout.addWidget(self.txt_stats)
        stats_splitter.addWidget(stats_text)

        # Classification bar chart
        class_widget = QGroupBox("Frame Classification")
        cw_layout = QVBoxLayout(class_widget)
        self.class_plot = pg.PlotWidget()
        self.class_plot.setLabel('bottom', 'Category')
        self.class_plot.setLabel('left', 'Count')
        self.class_bars = pg.BarGraphItem(
            x=np.arange(5), height=np.zeros(5), width=0.6,
            brushes=['#6b7280', '#22d3ee', '#c084fc', '#fbbf24', '#22c55e']
        )
        self.class_plot.addItem(self.class_bars)
        ticks = [[(0, 'Empty'), (1, 'Single A'), (2, 'Single B'),
                  (3, 'No Δt'), (4, 'Coinc.')]]
        self.class_plot.getAxis('bottom').setTicks(ticks)
        self.class_plot.setMaximumHeight(180)
        cw_layout.addWidget(self.class_plot)
        stats_splitter.addWidget(class_widget)

        # Delta-TDC histogram
        dtdc_widget = QGroupBox("Coincidence ΔT Histogram")
        dw_layout = QVBoxLayout(dtdc_widget)
        self.dtdc_plot = pg.PlotWidget()
        self.dtdc_plot.setLabel('bottom', 'Δ TDC (codes, ×205 ps)')
        self.dtdc_plot.setLabel('left', 'Counts')
        self.dtdc_curve = self.dtdc_plot.plot(pen=pg.mkPen('#22c55e', width=2))
        self.dtdc_plot.setMaximumHeight(180)
        # Add zero line
        self.dtdc_plot.addLine(x=0, pen=pg.mkPen('#555', style=Qt.DashLine))
        dw_layout.addWidget(self.dtdc_plot)
        stats_splitter.addWidget(dtdc_widget)

        # Spatial coincidence map
        spatial_widget = QGroupBox("Spatial Coincidence Map (Sensor A)")
        sw_layout = QVBoxLayout(spatial_widget)
        self.spatial_map = pg.ImageView()
        self.spatial_map.ui.roiBtn.hide()
        self.spatial_map.ui.menuBtn.hide()
        self.spatial_map.setColorMap(pg.colormap.get('inferno'))
        self.spatial_map.setMaximumHeight(180)
        sw_layout.addWidget(self.spatial_map)
        stats_splitter.addWidget(spatial_widget)

        layout.addWidget(stats_splitter, stretch=2)

    def _connect_signals(self):
        self.btn_first.clicked.connect(lambda: self._go_to_pair(0))
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        self.btn_next.clicked.connect(lambda: self._step(1))
        self.btn_last.clicked.connect(
            lambda: self._go_to_pair(self.frame_store.n_matched_pairs - 1))
        self.spin_pair.valueChanged.connect(self._go_to_pair)
        self.btn_prev_coinc.clicked.connect(self._jump_prev_coincidence)
        self.btn_next_coinc.clicked.connect(self._jump_next_coincidence)
        self.btn_analyze_all.clicked.connect(self._analyze_all)
        self.btn_export_pair.clicked.connect(self._export_current)
        self.spin_tdc_window.valueChanged.connect(self._on_window_changed)

    # ── Public interface for integration with acquisition pipeline ──

    def ingest_data(self, sensor_id: int,
                    frame_ids, timestamps, pixel_counts, rows, cols, tdcs):
        """
        Called by the main window when new data arrives from the acquisition
        worker. Feeds frames into the store for later browsing.
        """
        self.frame_store.add_frames_from_data(
            sensor_id, frame_ids, timestamps, pixel_counts, rows, cols, tdcs
        )
        n = self.frame_store.n_matched_pairs
        self.spin_pair.setMaximum(max(0, n - 1))
        self.lbl_total_pairs.setText(f"/ {n:,} pairs")

    def refresh_stats_display(self):
        """Update statistics displays (called by main window timer)."""
        self.txt_stats.setPlainText(self.tracker.get_summary_text())

        # Classification bars
        s = self.tracker.classification_summary
        heights = [s['empty'], s['single_a'], s['single_b'],
                   s['no_coinc'], s['coincidence']]
        self.class_bars.setOpts(height=np.array(heights, dtype=float))

        # Delta-TDC histogram
        x = np.arange(-100, 101)
        self.dtdc_curve.setData(x, self.tracker.delta_tdc_hist)

        # Spatial map
        if self.tracker.spatial_coinc_map.any():
            self.spatial_map.setImage(
                self.tracker.spatial_coinc_map.T,
                autoLevels=True, autoRange=False
            )

    # ── Navigation ──

    def _step(self, delta: int):
        new = self._current_pair_index + delta
        new = max(0, min(new, self.frame_store.n_matched_pairs - 1))
        self._go_to_pair(new)

    def _go_to_pair(self, index: int):
        if index < 0 or index >= self.frame_store.n_matched_pairs:
            return

        self._current_pair_index = index
        self.spin_pair.blockSignals(True)
        self.spin_pair.setValue(index)
        self.spin_pair.blockSignals(False)

        pair = self.frame_store.get_matched_pair(index)
        if pair is None:
            return

        fa, fb = pair

        # Analyze this pair
        self.analyzer.tdc_window = self.spin_tdc_window.value()
        result = self.analyzer.analyze(fa, fb)
        self._current_result = result

        # Update sensor maps
        self._update_maps(fa, fb, result)

        # Update detail text
        self._update_details(result)

    def _update_maps(self, fa, fb, result: FramePairRecord):
        """Render the 32×32 pixel maps with coincidence highlighting."""
        # Sensor A: TDC values as intensity, with coincident pixels marked
        map_a = fa.pixel_map.astype(float)
        map_b = fb.pixel_map.astype(float)

        self.map_a.setImage(map_a.T, autoLevels=True, autoRange=False)
        self.map_b.setImage(map_b.T, autoLevels=True, autoRange=False)

        self.lbl_frame_a.setText(
            f"Sensor A — ID: {fa.frame_id} | "
            f"TS: {fa.timestamp} | "
            f"Photons: {fa.n_photons}"
        )
        self.lbl_frame_b.setText(
            f"Sensor B — ID: {fb.frame_id} | "
            f"TS: {fb.timestamp} | "
            f"Photons: {fb.n_photons}"
        )

        # Classification label with color coding
        cls = result.classification
        color_map = {
            'empty': '#6b7280',
            'single_a': '#22d3ee',
            'single_b': '#c084fc',
            'no_coinc': '#fbbf24',
            'coincidence': '#22c55e',
        }
        self.lbl_classification.setText(f"Classification: {cls.upper()}")
        self.lbl_classification.setStyleSheet(
            f"font-size: 14px; font-weight: bold; color: {color_map.get(cls, '#fff')};"
        )

        self.lbl_coinc_count.setText(
            f"Coincidences in this frame: {result.n_coincidences}"
        )

    def _update_details(self, result: FramePairRecord):
        """Populate the detail text with photon event listing."""
        lines = []
        fa, fb = result.frame_a, result.frame_b

        # Sensor A events
        lines.append(f"─── Sensor A ({fa.n_photons} photons) ───")
        for i in range(fa.n_photons):
            marker = ""
            # Check if this photon participates in a coincidence
            for c in result.coincidences:
                if c.row_a == fa.rows[i] and c.col_a == fa.cols[i]:
                    marker = f"  ★ COINC (Δ={c.delta_tdc:+d})"
                    break
            lines.append(
                f"  ({fa.rows[i]:2d}, {fa.cols[i]:2d})  TDC={fa.tdcs[i]:3d}"
                f"  [{fa.tdcs[i] * 0.205:.1f} ns]{marker}"
            )

        lines.append("")
        lines.append(f"─── Sensor B ({fb.n_photons} photons) ───")
        for i in range(fb.n_photons):
            marker = ""
            for c in result.coincidences:
                if c.row_b == fb.rows[i] and c.col_b == fb.cols[i]:
                    marker = f"  ★ COINC (Δ={c.delta_tdc:+d})"
                    break
            lines.append(
                f"  ({fb.rows[i]:2d}, {fb.cols[i]:2d})  TDC={fb.tdcs[i]:3d}"
                f"  [{fb.tdcs[i] * 0.205:.1f} ns]{marker}"
            )

        if result.coincidences:
            lines.append("")
            lines.append(f"─── Coincidences ({result.n_coincidences}) ───")
            for c in result.coincidences:
                lines.append(
                    f"  A({c.row_a:2d},{c.col_a:2d}) TDC={c.tdc_a:3d}  ↔  "
                    f"B({c.row_b:2d},{c.col_b:2d}) TDC={c.tdc_b:3d}  "
                    f"Δ={c.delta_tdc:+d} ({c.delta_tdc * 0.205:+.1f} ns)"
                )

        self.txt_details.setPlainText("\n".join(lines))

    def _jump_next_coincidence(self):
        """Jump to the next frame pair that contains a coincidence."""
        indices = self.tracker.coincident_frame_indices
        for idx in indices:
            if idx > self._current_pair_index:
                self._go_to_pair(idx)
                return

        # If we haven't analyzed all frames yet, scan forward
        start = self._current_pair_index + 1
        end = min(start + 1000, self.frame_store.n_matched_pairs)
        for i in range(start, end):
            pair = self.frame_store.get_matched_pair(i)
            if pair:
                fa, fb = pair
                result = self.analyzer.analyze(fa, fb)
                self.tracker.update(i, result)
                if result.is_coincident:
                    self._go_to_pair(i)
                    return

    def _jump_prev_coincidence(self):
        """Jump to the previous frame pair that contains a coincidence."""
        indices = self.tracker.coincident_frame_indices
        for idx in reversed(indices):
            if idx < self._current_pair_index:
                self._go_to_pair(idx)
                return

    def _on_window_changed(self, value):
        """Re-analyze current pair with new TDC window."""
        self.analyzer.tdc_window = value
        self._go_to_pair(self._current_pair_index)

    def _analyze_all(self):
        """
        Run coincidence analysis on ALL matched frame pairs.
        This populates the tracker statistics and coincidence index.
        """
        self.tracker.reset()
        n = self.frame_store.n_matched_pairs

        if n == 0:
            self.txt_stats.setPlainText("No matched frame pairs available.")
            return

        self.progress.setVisible(True)
        self.progress.setRange(0, n)
        self.btn_analyze_all.setEnabled(False)

        self.analyzer.tdc_window = self.spin_tdc_window.value()

        for i in range(n):
            pair = self.frame_store.get_matched_pair(i)
            if pair:
                fa, fb = pair
                result = self.analyzer.analyze(fa, fb)
                self.tracker.update(i, result)

            if (i + 1) % 1000 == 0 or i == n - 1:
                self.progress.setValue(i + 1)
                # Force UI update during long analysis
                from PySide6.QtWidgets import QApplication
                QApplication.processEvents()

        self.progress.setVisible(False)
        self.btn_analyze_all.setEnabled(True)
        self.refresh_stats_display()

    def _export_current(self):
        """Export the current frame pair to CSV."""
        if self._current_result is None:
            return

        from PySide6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Frame Pair",
            f"frame_pair_{self._current_pair_index:06d}.csv",
            "CSV files (*.csv)"
        )
        if path:
            FrameExporter.pair_to_csv(self._current_result, path)

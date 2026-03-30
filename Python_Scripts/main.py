#!/usr/bin/env python3
"""
SuperEllen CPI Acquisition System
===================================
Python replacement for lvSuperEllenNew.vi (LabView)

Unified data acquisition, processing, and coincidence analysis
for dual SuperEllen 32×32 SPAD sensor arrays, synchronised by a
standalone SuperAlice clock distribution board. Each SuperEllen
sensor connects to the PC via its own Opal Kelly FPGA (USB).

Usage:
    # Mock mode (no hardware — for GUI development and testing)
    python main.py --mock

    # Real hardware (auto-discovers connected boards)
    python main.py

    # Specify board serials and bitfile
    python main.py --board-a ABC123 --board-b DEF456 --bitfile superellen.bit

    # Load configuration from YAML
    python main.py --config my_config.yaml

    # Offline processing of saved .bin files
    python main.py --offline --dir-a sensor_1/ --dir-b sensor_2/

Author: QuOT Laboratory, Università degli Studi di Bari
Project: NQSTI PE0000023 — Spoke 4
"""

import argparse
import logging
import sys
from pathlib import Path

from config import SystemConfig, DEFAULT_CONFIG


def setup_logging(level: str = 'INFO'):
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S',
    )


def run_gui(config: SystemConfig, mock: bool = True):
    """Launch the GUI application."""
    from PySide6.QtWidgets import QApplication
    from gui_main import MainWindow

    app = QApplication(sys.argv)

    # Apply dark theme (closer to the LabView grey look)
    app.setStyle('Fusion')
    from PySide6.QtGui import QPalette, QColor
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, QColor(220, 220, 220))
    palette.setColor(QPalette.Base, QColor(35, 35, 35))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, QColor(25, 25, 25))
    palette.setColor(QPalette.ToolTipText, QColor(220, 220, 220))
    palette.setColor(QPalette.Text, QColor(220, 220, 220))
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, QColor(220, 220, 220))
    palette.setColor(QPalette.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, QColor(0, 0, 0))
    app.setPalette(palette)

    window = MainWindow(config=config, mock=mock)
    window.show()

    return app.exec()


def run_offline(config: SystemConfig, dir_a: str, dir_b: str,
                max_files_a: int = None, max_files_b: int = None):
    """
    Offline processing of saved .bin files.
    Equivalent to running the full ReadZipData.m script.
    """
    import numpy as np
    from data_processor import (
        FileReader, FrameAccumulator, FrameMatcher,
        CoincidenceEngine, PixelMaskFilter
    )

    logger = logging.getLogger('offline')

    # Pixel mask for Sensor 2
    mask_b = PixelMaskFilter(config.pixel_mask.sensor_2_stuck_pixels)

    # Read sensor data
    logger.info("=== Reading Sensor 1 data ===")
    ids_a, ts_a, pc_a, rows_a, cols_a, tdcs_a = FileReader.read_sensor_files(
        dir_a, max_files=max_files_a
    )
    logger.info(f"Sensor 1: {len(ids_a)} frames, {len(rows_a)} photon events")

    logger.info("=== Reading Sensor 2 data ===")
    ids_b, ts_b, pc_b, rows_b, cols_b, tdcs_b = FileReader.read_sensor_files(
        dir_b, max_files=max_files_b, mask=mask_b
    )
    logger.info(f"Sensor 2: {len(ids_b)} frames, {len(rows_b)} photon events")

    # Frame matching
    logger.info("=== Matching frames by timestamp ===")
    idx_a, idx_b = FrameMatcher.match_by_timestamp(ts_a, ts_b)
    logger.info(f"Matched {len(idx_a)} frame pairs")

    # Build intensity maps
    accum_a = FrameAccumulator()
    accum_b = FrameAccumulator()
    accum_a.accumulate(rows_a, cols_a, tdcs_a, pc_a)
    accum_b.accumulate(rows_b, cols_b, tdcs_b, pc_b)

    # Coincidence analysis
    logger.info("=== Computing coincidence matrices ===")
    coinc = CoincidenceEngine()

    # Build per-frame offset arrays for efficient indexing
    offsets_a = np.concatenate([[0], np.cumsum(pc_a)])
    offsets_b = np.concatenate([[0], np.cumsum(pc_b)])

    for k in range(len(idx_a)):
        ia, ib = idx_a[k], idx_b[k]

        # Extract pixel data for this matched frame pair
        sa, ea = int(offsets_a[ia]), int(offsets_a[ia + 1])
        sb, eb = int(offsets_b[ib]), int(offsets_b[ib + 1])

        coinc.accumulate_frame_pair(
            rows_a[sa:ea], cols_a[sa:ea], tdcs_a[sa:ea],
            rows_b[sb:eb], cols_b[sb:eb], tdcs_b[sb:eb],
        )

        if (k + 1) % 100000 == 0:
            logger.info(f"  Processed {k+1}/{len(idx_a)} frame pairs")

    logger.info(f"=== Done: {coinc.matched_frames} frames processed ===")

    # Save results
    import h5py
    out_path = Path('cpi_results.h5')
    with h5py.File(out_path, 'w') as f:
        f.create_dataset('intensity_a', data=accum_a.intensity_map)
        f.create_dataset('intensity_b', data=accum_b.intensity_map)
        f.create_dataset('tdc_histogram_a', data=accum_a.tdc_histogram_all)
        f.create_dataset('tdc_histogram_b', data=accum_b.tdc_histogram_all)
        f.create_dataset('coincidence_all', data=coinc.corr_all)
        f.create_dataset('coincidence_pixel', data=coinc.corr_pixel)
        f.attrs['matched_frames'] = coinc.matched_frames
        f.attrs['pixel_a'] = coinc.selected_pixel_a
        f.attrs['pixel_b'] = coinc.selected_pixel_b
    logger.info(f"Results saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description='SuperEllen CPI Acquisition System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--mock', action='store_true', default=True,
                        help='Use mock FPGA boards (default: True)')
    parser.add_argument('--hardware', action='store_true',
                        help='Use real FPGA hardware')
    parser.add_argument('--board-a', type=str, default='',
                        help='Serial number of Sensor 1 board')
    parser.add_argument('--board-b', type=str, default='',
                        help='Serial number of Sensor 2 board')
    parser.add_argument('--bitfile', type=str, default='',
                        help='SuperEllen Opal Kelly FPGA bitfile path')
    parser.add_argument('--config', type=str, default='',
                        help='Configuration YAML file')
    parser.add_argument('--log-level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])

    # Offline processing
    parser.add_argument('--offline', action='store_true',
                        help='Offline processing of saved .bin files')
    parser.add_argument('--dir-a', type=str, default='',
                        help='Directory for Sensor 1 .bin files')
    parser.add_argument('--dir-b', type=str, default='',
                        help='Directory for Sensor 2 .bin files')
    parser.add_argument('--max-files-a', type=int, default=None,
                        help='Max files to read from Sensor 1')
    parser.add_argument('--max-files-b', type=int, default=None,
                        help='Max files to read from Sensor 2')

    args = parser.parse_args()
    setup_logging(args.log_level)

    # Load configuration
    if args.config:
        config = SystemConfig.load(args.config)
    else:
        config = SystemConfig()

    # Override from CLI
    if args.board_a:
        config.board_a_serial = args.board_a
    if args.board_b:
        config.board_b_serial = args.board_b
    if args.bitfile:
        config.bitfile_path = args.bitfile

    mock = not args.hardware

    if args.offline:
        if not args.dir_a or not args.dir_b:
            parser.error("--offline requires --dir-a and --dir-b")
        run_offline(config, args.dir_a, args.dir_b,
                    args.max_files_a, args.max_files_b)
    else:
        sys.exit(run_gui(config, mock=mock))


if __name__ == '__main__':
    main()

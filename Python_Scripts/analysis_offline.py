#!/usr/bin/env python3
"""
Usage:
    python analysis_offline.py --dir-a path/to/sensor_1 --dir-b path/to/sensor_2

    # Limit files for a quick test run
    python analysis_offline.py --dir-a sensor_1 --dir-b sensor_2 --max-files 5

    # Skip the GUI and just produce comparison data
    python analysis_offline.py --dir-a sensor_1 --dir-b sensor_2 --no-guil
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase1")


def load_and_process(
    dir_a: str,
    dir_b: str,
    max_files: int = None,
    pixel_pair_a=(12, 22),
    pixel_pair_b=(14, 18),
):
    """
    Load .bin files and run the full processing pipeline.
    Returns all results needed for both comparison and GUI display.
    """
    from data_processor import (
        BinaryParser,
        CoincidenceEngine,
        FileReader,
        FrameAccumulator,
        FrameMatcher,
        PixelMaskFilter,
    )

    # ── Step 1: Read sensor data ──
    mask_b = PixelMaskFilter(bad_pixels=[(16, 24)])

    logger.info("=" * 60)
    logger.info("STEP 1: Reading sensor data files")
    logger.info("=" * 60)

    t0 = time.time()
    logger.info(f"Sensor 1 directory: {dir_a}")
    ids_a, ts_a, pc_a, rows_a, cols_a, tdcs_a = FileReader.read_sensor_files(
        dir_a, max_files=max_files
    )
    logger.info(f"  → {len(ids_a):,} frames, {len(rows_a):,} photon events")

    logger.info(f"Sensor 2 directory: {dir_b}")
    ids_b, ts_b, pc_b, rows_b, cols_b, tdcs_b = FileReader.read_sensor_files(
        dir_b, max_files=max_files, mask=mask_b
    )
    logger.info(f"  → {len(ids_b):,} frames, {len(rows_b):,} photon events")
    logger.info(f"  → Pixel (16,24) masked on Sensor 2")
    logger.info(f"  Reading took {time.time() - t0:.1f}s")

    # ── Step 2: Match frames by timestamp ──
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 2: Matching frames by timestamp")
    logger.info("=" * 60)

    t0 = time.time()
    idx_a, idx_b = FrameMatcher.match_by_timestamp(ts_a, ts_b)
    n_matched = len(idx_a)
    logger.info(f"  → {n_matched:,} matched frame pairs")
    logger.info(f"  → {len(ids_a) - n_matched:,} unmatched frames on Sensor 1")
    logger.info(f"  → {len(ids_b) - n_matched:,} unmatched frames on Sensor 2")
    logger.info(
        f"  → Match rate: {n_matched / max(len(ids_a), 1):.1%} of Sensor 1 frames"
    )
    logger.info(f"  Matching took {time.time() - t0:.1f}s")

    # ── Step 3: Build intensity maps and TDC histograms ──
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 3: Building intensity maps and TDC histograms")
    logger.info("=" * 60)

    accum_a = FrameAccumulator()
    accum_b = FrameAccumulator()
    accum_a.accumulate(rows_a, cols_a, tdcs_a, pc_a)
    accum_b.accumulate(rows_b, cols_b, tdcs_b, pc_b)

    logger.info(
        f"  Sensor 1: {accum_a.total_counts:,} total photon events across {accum_a.frame_count:,} frames"
    )
    logger.info(
        f"  Sensor 2: {accum_b.total_counts:,} total photon events across {accum_b.frame_count:,} frames"
    )
    logger.info(
        f"  Sensor 1 mean counts/pixel/frame: {accum_a.counts_per_pixel_per_frame:.6f}"
    )
    logger.info(
        f"  Sensor 2 mean counts/pixel/frame: {accum_b.counts_per_pixel_per_frame:.6f}"
    )

    # ── Step 4: Compute coincidence matrices ──
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 4: Computing coincidence matrices")
    logger.info(f"  (this is the equivalent of the ReadZipData.m processing loop)")
    logger.info("=" * 60)

    coinc = CoincidenceEngine()
    coinc.set_pixel_pair(pixel_pair_a, pixel_pair_b)

    # Build per-frame offset arrays for efficient slicing
    offsets_a = np.concatenate([[0], np.cumsum(pc_a)])
    offsets_b = np.concatenate([[0], np.cumsum(pc_b)])

    t0 = time.time()
    for k in range(n_matched):
        ia, ib = idx_a[k], idx_b[k]
        sa, ea = int(offsets_a[ia]), int(offsets_a[ia + 1])
        sb, eb = int(offsets_b[ib]), int(offsets_b[ib + 1])

        coinc.accumulate_frame_pair(
            rows_a[sa:ea],
            cols_a[sa:ea],
            tdcs_a[sa:ea],
            rows_b[sb:eb],
            cols_b[sb:eb],
            tdcs_b[sb:eb],
        )

        if (k + 1) % 100000 == 0:
            elapsed = time.time() - t0
            rate = (k + 1) / elapsed
            eta = (n_matched - k - 1) / rate
            logger.info(
                f"  {k + 1:,}/{n_matched:,} frames "
                f"({rate:.0f} frames/s, ETA {eta:.0f}s)"
            )

    elapsed = time.time() - t0
    logger.info(f"  → {coinc.matched_frames:,} frames processed in {elapsed:.1f}s")
    logger.info(f"  → Correlation matrix sum: {coinc.corr_all.sum():,}")

    # ── Step 5: Save results ──
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 5: Saving results")
    logger.info("=" * 60)

    import h5py

    out_path = Path("cpi_analysis_results.h5")
    with h5py.File(out_path, "w") as f:
        # Intensity maps (compare with MATLAB imagesc plots)
        f.create_dataset("intensity_a", data=accum_a.intensity_map)
        f.create_dataset("intensity_b", data=accum_b.intensity_map)

        # TDC histograms (compare with MATLAB bar plots)
        f.create_dataset("tdc_histogram_a", data=accum_a.tdc_histogram_all)
        f.create_dataset("tdc_histogram_b", data=accum_b.tdc_histogram_all)

        # Full-array correlation matrix (compare with MATLAB tempCorrAll)
        f.create_dataset("coincidence_all", data=coinc.corr_all)

        # Per-pixel correlation matrix (compare with MATLAB tempCorrPix)
        f.create_dataset("coincidence_pixel", data=coinc.corr_pixel)

        # Metadata
        f.attrs["matched_frames"] = coinc.matched_frames
        f.attrs["total_frames_a"] = len(ids_a)
        f.attrs["total_frames_b"] = len(ids_b)
        f.attrs["pixel_pair_a"] = pixel_pair_a
        f.attrs["pixel_pair_b"] = pixel_pair_b
        f.attrs["sensor_2_masked_pixels"] = [(16, 24)]

    logger.info(f"  → Saved to {out_path}")

    # ── Summary ──
    logger.info("")
    logger.info("=" * 60)
    logger.info("SUMMARY — Compare these numbers with MATLAB output")
    logger.info("=" * 60)
    logger.info(f"  Sensor 1 frames:        {len(ids_a):>12,}")
    logger.info(f"  Sensor 2 frames:        {len(ids_b):>12,}")
    logger.info(f"  Matched frame pairs:    {n_matched:>12,}")
    logger.info(f"  Sensor 1 total photons: {accum_a.total_counts:>12,}")
    logger.info(f"  Sensor 2 total photons: {accum_b.total_counts:>12,}")
    logger.info(f"  Correlation matrix sum: {coinc.corr_all.sum():>12,}")
    logger.info(f"  Peak pixel A (row,col): ({pixel_pair_a[0]}, {pixel_pair_a[1]})")
    logger.info(f"  Peak pixel B (row,col): ({pixel_pair_b[0]}, {pixel_pair_b[1]})")
    logger.info(f"  Pixel-pair corr. sum:   {coinc.corr_pixel.sum():>12,}")
    logger.info("")
    logger.info("  NOTE: Sensor 2 photon count will be slightly LOWER than")
    logger.info("  MATLAB because pixel (16,24) is masked here but not in MATLAB.")
    logger.info("  The correlation matrix will also differ slightly for the")
    logger.info("  same reason — the Python result is more accurate.")

    return {
        "ids_a": ids_a,
        "ts_a": ts_a,
        "pc_a": pc_a,
        "rows_a": rows_a,
        "cols_a": cols_a,
        "tdcs_a": tdcs_a,
        "ids_b": ids_b,
        "ts_b": ts_b,
        "pc_b": pc_b,
        "rows_b": rows_b,
        "cols_b": cols_b,
        "tdcs_b": tdcs_b,
        "idx_a": idx_a,
        "idx_b": idx_b,
        "accum_a": accum_a,
        "accum_b": accum_b,
        "coinc": coinc,
    }


def launch_gui_with_data(results: dict):
    """
    Open the GUI with the frame browser pre-populated with loaded data.
    This is the part that has no MATLAB equivalent — frame-level inspection.
    """
    from config import SystemConfig
    from gui_main import MainWindow
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QApplication

    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 6: Launching GUI with frame browser")
    logger.info("=" * 60)
    logger.info("  The frame browser tab is pre-loaded with your data.")
    logger.info("  Click 'Analyze all frames' to run coincidence analysis,")
    logger.info("  then use 'Next coincidence ▶' to find correlated pairs.")
    logger.info("")

    app = QApplication(sys.argv)

    # Dark theme
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, QColor(220, 220, 220))
    palette.setColor(QPalette.Base, QColor(35, 35, 35))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.Text, QColor(220, 220, 220))
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, QColor(220, 220, 220))
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, QColor(0, 0, 0))
    app.setPalette(palette)

    config = SystemConfig()
    window = MainWindow(config=config, mock=True)

    # ── Feed loaded data into the frame browser ──
    fb = window.frame_browser_tab

    logger.info("  Loading Sensor 1 frames into frame browser...")
    fb.ingest_data(
        1,
        results["ids_a"],
        results["ts_a"],
        results["pc_a"],
        results["rows_a"],
        results["cols_a"],
        results["tdcs_a"],
    )

    logger.info("  Loading Sensor 2 frames into frame browser...")
    fb.ingest_data(
        2,
        results["ids_b"],
        results["ts_b"],
        results["pc_b"],
        results["rows_b"],
        results["cols_b"],
        results["tdcs_b"],
    )

    n_pairs = fb.frame_store.n_matched_pairs
    logger.info(f"  → {n_pairs:,} matched frame pairs available for inspection")
    logger.info("  GUI ready. Switch to the 'Frame browser' tab.")

    # Also feed data into the bulk accumulators (Controls tab displays)
    window.accum_a = results["accum_a"]
    window.accum_b = results["accum_b"]
    window.coincidence = results["coinc"]

    # Switch to the frame browser tab
    window.tabs.setCurrentWidget(window.frame_browser_tab)
    window.setWindowTitle("SuperEllen CPI - Offline Frame Analysis")

    window.show()
    return app.exec()


def main():
    parser = argparse.ArgumentParser(
        description="Frame Analysis: Offline analysis of LabView-acquired data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dir-a",
        type=str,
        required=True,
        help="Path to Sensor 1 data directory (SuperEllen_zip*.bin files)",
    )
    parser.add_argument(
        "--dir-b",
        type=str,
        required=True,
        help="Path to Sensor 2 data directory (SuperEllen_zip*.bin files)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Limit number of .bin files per sensor (for quick testing)",
    )
    parser.add_argument(
        "--pixel-a",
        type=str,
        default="12,22",
        help="Peak pixel on Sensor 1 as row,col (default: 12,22)",
    )
    parser.add_argument(
        "--pixel-b",
        type=str,
        default="14,18",
        help="Peak pixel on Sensor 2 as row,col (default: 14,18)",
    )
    parser.add_argument(
        "--no-gui", action="store_true", help="Run processing only, skip GUI launch"
    )

    args = parser.parse_args()

    # Parse pixel coordinates
    pa = tuple(int(x) for x in args.pixel_a.split(","))
    pb = tuple(int(x) for x in args.pixel_b.split(","))

    # Validate directories
    dir_a = Path(args.dir_a)
    dir_b = Path(args.dir_b)
    if not dir_a.is_dir():
        parser.error(f"Sensor 1 directory not found: {dir_a}")
    if not dir_b.is_dir():
        parser.error(f"Sensor 2 directory not found: {dir_b}")

    files_a = list(dir_a.glob("SuperEllen_zip*.bin"))
    files_b = list(dir_b.glob("SuperEllen_zip*.bin"))
    if not files_a:
        parser.error(f"No SuperEllen_zip*.bin files found in {dir_a}")
    if not files_b:
        parser.error(f"No SuperEllen_zip*.bin files found in {dir_b}")

    logger.info(
        f"Found {len(files_a)} files for Sensor 1, {len(files_b)} files for Sensor 2"
    )

    # Run processing
    results = load_and_process(
        str(dir_a),
        str(dir_b),
        max_files=args.max_files,
        pixel_pair_a=pa,
        pixel_pair_b=pb,
    )

    if args.no_gui:
        logger.info("Done (--no-gui specified, skipping GUI).")
        return 0

    # Launch GUI with pre-loaded data
    return launch_gui_with_data(results)


if __name__ == "__main__":
    sys.exit(main())

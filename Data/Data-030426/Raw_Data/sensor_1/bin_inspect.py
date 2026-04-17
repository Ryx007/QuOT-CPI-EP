#!/usr/bin/env python3
"""
Usage:
    # Decode one sensor file
    python decode_bin.py sensor_1/SuperEllen_zip00000000.bin

    # Decode and validate sync alignment across both sensors
    python decode_bin.py --sensor-a sensor_1/SuperEllen_zip00000000.bin \
                         --sensor-b sensor_2/SuperEllen_zip00000000.bin

    # Change the subset size (default 100,000 lines)
    python decode_bin.py file.bin --subset 50000

    # Decode all files in a sensor directory
    python decode_bin.py --dir sensor_1
"""

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np

# ═══════════════════════════════════════════════════════════════════════════════
# Binary parser (same logic as data_processor.py, standalone for this script)
# ═══════════════════════════════════════════════════════════════════════════════


def parse_bin_file(filepath):
    """
    Parse a SuperEllen_zip*.bin file into flat arrays.
    Returns dict with: frame_ids, timestamps, pixel_counts, rows, cols, tdcs
    """
    all_ids, all_ts, all_pc = [], [], []
    all_rows, all_cols, all_tdcs = [], [], []

    with open(filepath, "rb") as f:
        while True:
            raw = f.read(4)
            if len(raw) < 4:
                break
            frm_n = struct.unpack("<I", raw)[0]
            if frm_n == 0:
                break

            ids = np.frombuffer(f.read(4 * frm_n), dtype=np.uint32)
            ts = np.frombuffer(f.read(8 * frm_n), dtype=np.uint64)
            pc = np.frombuffer(f.read(4 * frm_n), dtype=np.uint32)
            total = int(pc.sum())

            rows = (
                np.frombuffer(f.read(total), dtype=np.uint8)
                if total > 0
                else np.array([], dtype=np.uint8)
            )
            cols = (
                np.frombuffer(f.read(total), dtype=np.uint8)
                if total > 0
                else np.array([], dtype=np.uint8)
            )
            tdcs = (
                np.frombuffer(f.read(total), dtype=np.uint8)
                if total > 0
                else np.array([], dtype=np.uint8)
            )

            all_ids.append(ids)
            all_ts.append(ts)
            all_pc.append(pc)
            all_rows.append(rows)
            all_cols.append(cols)
            all_tdcs.append(tdcs)

    return {
        "frame_ids": np.concatenate(all_ids)
        if all_ids
        else np.array([], dtype=np.uint32),
        "timestamps": np.concatenate(all_ts)
        if all_ts
        else np.array([], dtype=np.uint64),
        "pixel_counts": np.concatenate(all_pc)
        if all_pc
        else np.array([], dtype=np.uint32),
        "rows": np.concatenate(all_rows) if all_rows else np.array([], dtype=np.uint8),
        "cols": np.concatenate(all_cols) if all_cols else np.array([], dtype=np.uint8),
        "tdcs": np.concatenate(all_tdcs) if all_tdcs else np.array([], dtype=np.uint8),
    }


def parse_dir(dirpath, max_files=None):
    """Parse all .bin files in a directory, concatenated."""
    files = sorted(Path(dirpath).glob("SuperEllen_zip*.bin"))
    if max_files:
        files = files[:max_files]

    combined = None
    for fpath in files:
        print(f"  Reading {fpath.name}...")
        data = parse_bin_file(str(fpath))
        if combined is None:
            combined = data
        else:
            for k in combined:
                combined[k] = np.concatenate([combined[k], data[k]])
    return combined


# ═══════════════════════════════════════════════════════════════════════════════
# Expand frame-level data into per-photon rows
# ═══════════════════════════════════════════════════════════════════════════════


def expand_to_photon_table(data):
    """
    Expand the frame-level arrays into a flat per-photon-event table.
    Each row = one photon detection with all associated frame metadata.

    Columns produced:
        event_index         — sequential event number (1-based)
        frame_index         — which frame this photon belongs to (0-based)
        frame_id_int        — frame ID as integer
        frame_id_hex        — frame ID as hex string
        frame_id_bin        — frame ID lower 32 bits as binary string
        timestamp_int       — 64-bit timestamp counter value (integer)
        timestamp_hex       — timestamp as hex string
        timestamp_bin       — timestamp lower 32 bits as binary string
        time_since_reset_s  — timestamp × 10 ns, in seconds
        sync_cycle_int      — timestamp ÷ 1000 = which SYNC cycle (frame number since RESET)
        sync_cycle_hex      — sync cycle as hex
        sync_cycle_bin      — sync cycle as binary (lower 24 bits)
        ts_step_from_prev   — timestamp difference from previous frame (ticks)
        ts_step_us          — timestamp step in microseconds
        pixel_count         — how many photons in this frame
        row                 — pixel row (0-31)
        col                 — pixel column (0-31)
        pixel_addr          — linear pixel address (row×32 + col)
        tdc_int             — TDC code as integer (0-255)
        tdc_hex             — TDC code as hex string
        tdc_bin             — TDC code as 8-bit binary string
        tdc_time_ns         — TDC code × 0.205 ns
        tdc_time_ps         — TDC code × 205 ps
    """
    ids = data["frame_ids"]
    ts = data["timestamps"]
    pc = data["pixel_counts"]
    rows = data["rows"]
    cols = data["cols"]
    tdcs = data["tdcs"]

    n_frames = len(ids)
    n_photons = len(rows)

    print(f"  Expanding {n_frames:,} frames, {n_photons:,} photon events...")

    # Build per-frame offset array
    offsets = np.concatenate([[0], np.cumsum(pc)])

    # Compute timestamp steps (0 for first frame)
    ts_steps = np.zeros(n_frames, dtype=np.int64)
    if n_frames > 1:
        ts_steps[1:] = np.diff(ts.astype(np.int64))

    # Detect the SYNC step (most common step)
    if n_frames > 1:
        steps = ts_steps[1:]
        steps_pos = steps[steps > 0]
        if len(steps_pos) > 0:
            unique, counts = np.unique(steps_pos, return_counts=True)
            sync_step = int(unique[counts.argmax()])
        else:
            sync_step = 1000
    else:
        sync_step = 1000

    # Pre-compute frame-level columns
    sync_cycles = (ts / sync_step).astype(np.uint64)
    time_since_reset = ts * 10e-9  # 10 ns per tick

    # Expand frame-level data to per-photon rows
    # Each photon inherits its frame's metadata
    frame_indices = np.repeat(np.arange(n_frames), pc)
    frame_ids_expanded = np.repeat(ids, pc)
    ts_expanded = np.repeat(ts, pc)
    sync_expanded = np.repeat(sync_cycles, pc)
    time_expanded = np.repeat(time_since_reset, pc)
    ts_step_expanded = np.repeat(ts_steps, pc)
    pc_expanded = np.repeat(pc, pc)

    # Build the table as a list of dicts (for pandas)
    print(f"  Building table ({n_photons:,} rows)...")
    table = {
        "event_index": np.arange(1, n_photons + 1),
        "frame_index": frame_indices,
        "frame_id_int": frame_ids_expanded,
        "frame_id_hex": [f"0x{v:08X}" for v in frame_ids_expanded],
        "frame_id_bin": [
            format(int(v) & 0xFFFFFFFF, "032b") for v in frame_ids_expanded
        ],
        "timestamp_int": ts_expanded,
        "timestamp_hex": [f"0x{v:016X}" for v in ts_expanded],
        "timestamp_bin": [format(int(v) & 0xFFFFFFFF, "032b") for v in ts_expanded],
        "time_since_reset_s": time_expanded,
        "sync_cycle_int": sync_expanded,
        "sync_cycle_hex": [f"0x{v:06X}" for v in sync_expanded],
        "sync_cycle_bin": [format(int(v) & 0xFFFFFF, "024b") for v in sync_expanded],
        "ts_step_from_prev": ts_step_expanded,
        "ts_step_us": ts_step_expanded * 0.01,  # ticks × 10 ns = ns, /1000 = µs
        "pixel_count": pc_expanded,
        "row": rows,
        "col": cols,
        "pixel_addr": rows.astype(np.int32) * 32 + cols.astype(np.int32),
        "tdc_int": tdcs,
        "tdc_hex": [f"0x{v:02X}" for v in tdcs],
        "tdc_bin": [format(v, "08b") for v in tdcs],
        "tdc_time_ns": tdcs.astype(np.float64) * 0.205,
        "tdc_time_ps": tdcs.astype(np.int32) * 205,
    }

    return table, sync_step


# ═══════════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════════


def validate_sensor(data, label, sync_step=1000):
    """Print sync validation for one sensor's data."""
    ts = data["timestamps"]
    ids = data["frame_ids"]
    n = len(ts)

    print(f"\n{'=' * 70}")
    print(f"  SYNC VALIDATION — {label}")
    print(f"{'=' * 70}")
    print(f"  Total frames:      {n:>12,}")
    print(f"  Total photons:     {len(data['rows']):>12,}")
    print(f"  First timestamp:   {ts[0]:>20,} ({ts[0] * 10e-9:.6f} s)")
    print(f"  Last timestamp:    {ts[-1]:>20,} ({ts[-1] * 10e-9:.6f} s)")
    print(f"  Duration:          {(ts[-1] - ts[0]) * 10e-9:.6f} s")
    print(f"  First frame ID:    {ids[0]:>12,}")
    print(f"  Last frame ID:     {ids[-1]:>12,}")

    if n < 2:
        print(f"  (not enough frames for step analysis)")
        return

    steps = np.diff(ts.astype(np.int64))
    unique, counts = np.unique(steps, return_counts=True)
    detected_step = int(unique[counts.argmax()])

    print(f"\n  Timestamp step analysis:")
    print(
        f"    Expected SYNC step:     {sync_step:>10,} ticks ({sync_step * 10 / 1000:.1f} µs)"
    )
    print(
        f"    Detected common step:   {detected_step:>10,} ticks ({detected_step * 10 / 1000:.1f} µs)"
    )
    print(f"    Min step:               {steps.min():>10,} ticks")
    print(f"    Max step:               {steps.max():>10,} ticks")
    print(f"    Mean step:              {steps.mean():>14.1f} ticks")

    # Step distribution (top 5)
    sorted_idx = np.argsort(-counts)
    print(f"\n  Step distribution (top {min(5, len(unique))}):")
    print(f"    {'Step (ticks)':>14}  {'Count':>10}  {'Fraction':>10}  {'Meaning':>20}")
    for i in range(min(5, len(unique))):
        idx = sorted_idx[i]
        s, c = int(unique[idx]), int(counts[idx])
        frac = c / len(steps)
        if s == detected_step:
            meaning = "normal frame"
        elif s == 0:
            meaning = "duplicate timestamp!"
        elif s > detected_step:
            dropped = s // detected_step - 1
            meaning = f"~{dropped} frame(s) dropped"
        else:
            meaning = "sub-step (unexpected)"
        print(f"    {s:>14,}  {c:>10,}  {frac:>9.4%}  {meaning:>20}")

    # Gap summary
    gaps = steps[steps > detected_step * 1.5]
    if len(gaps) > 0:
        total_dropped = int(np.sum(gaps // detected_step - 1))
        expected_total = n + total_dropped
        loss_rate = total_dropped / expected_total
        print(f"\n  Frame loss summary:")
        print(f"    Gap events:         {len(gaps):>10,}")
        print(f"    Est. dropped frames:{total_dropped:>10,}")
        print(f"    Est. total frames:  {expected_total:>10,}")
        print(f"    Est. loss rate:     {loss_rate:>9.2%}")
    else:
        print(f"\n  ✓ No frame gaps detected — all frames consecutive")

    # Verify timestamps are monotonically increasing
    non_mono = np.sum(steps <= 0)
    if non_mono > 0:
        print(f"\n  ⚠ {non_mono} non-monotonic timestamp step(s) detected!")
    else:
        print(f"  ✓ Timestamps are strictly monotonically increasing")


def validate_cross_sensor(data_a, data_b):
    """Validate sync alignment between two sensors."""
    ts_a = data_a["timestamps"]
    ts_b = data_b["timestamps"]

    print(f"\n{'=' * 70}")
    print(f"  CROSS-SENSOR SYNC ALIGNMENT")
    print(f"{'=' * 70}")

    # Overlap analysis
    first_common = max(ts_a[0], ts_b[0])
    last_common = min(ts_a[-1], ts_b[-1])
    overlap_s = (last_common - first_common) * 10e-9

    print(
        f"  Sensor A range:  [{ts_a[0]:,} → {ts_a[-1]:,}] ({(ts_a[-1] - ts_a[0]) * 10e-9:.3f} s)"
    )
    print(
        f"  Sensor B range:  [{ts_b[0]:,} → {ts_b[-1]:,}] ({(ts_b[-1] - ts_b[0]) * 10e-9:.3f} s)"
    )
    print(
        f"  Overlap:         [{first_common:,} → {last_common:,}] ({overlap_s:.3f} s)"
    )

    start_offset = abs(int(ts_a[0]) - int(ts_b[0]))
    print(f"\n  Start offset:    {start_offset:,} ticks ({start_offset * 10e-9:.6f} s)")
    if start_offset == 0:
        print(f"  ✓ Both sensors started from the same timestamp")
    else:
        print(
            f"    (This is normal for manual two-PC starts — "
            f"the merge-sort matcher handles it)"
        )

    # Match by timestamp
    print(f"\n  Running timestamp matching...")
    t0 = time.time()
    i, j, matched = 0, 0, 0
    while i < len(ts_a) and j < len(ts_b):
        if ts_a[i] == ts_b[j]:
            matched += 1
            i += 1
            j += 1
        elif ts_a[i] < ts_b[j]:
            i += 1
        else:
            j += 1
    elapsed = time.time() - t0

    print(f"  Matched pairs:   {matched:>12,}")
    print(f"  Unmatched on A:  {len(ts_a) - matched:>12,}")
    print(f"  Unmatched on B:  {len(ts_b) - matched:>12,}")
    print(f"  Match rate (A):  {matched / len(ts_a):.2%}")
    print(f"  Match rate (B):  {matched / len(ts_b):.2%}")
    print(f"  Matching took:   {elapsed:.2f} s")


# ═══════════════════════════════════════════════════════════════════════════════
# Export
# ═══════════════════════════════════════════════════════════════════════════════


def export_csv(table, filepath, max_rows=None):
    """Export the table dict to CSV."""
    import csv

    keys = list(table.keys())
    n = len(table[keys[0]])
    limit = min(n, max_rows) if max_rows else n

    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for i in range(limit):
            row = []
            for k in keys:
                v = table[k][i]
                if isinstance(v, (np.integer, np.floating)):
                    v = v.item()
                row.append(v)
            writer.writerow(row)

    print(f"  Exported {limit:,} rows to {filepath}")


def export_xlsx(table, filepath, max_rows=None, sensor_label=""):
    """Export the table dict to formatted .xlsx."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    keys = list(table.keys())
    n = len(table[keys[0]])
    limit = min(n, max_rows) if max_rows else n

    wb = Workbook()
    ws = wb.active
    ws.title = f"Decoded Data{' (' + sensor_label + ')' if sensor_label else ''}"

    # Header styles
    header_font = Font(name="Arial", bold=True, size=10, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="2F5496")
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    data_font = Font(name="Consolas", size=9)
    binary_font = Font(name="Consolas", size=9, color="006600")
    hex_font = Font(name="Consolas", size=9, color="660066")
    thin_border = Border(
        left=Side(style="thin", color="D0D0D0"),
        right=Side(style="thin", color="D0D0D0"),
        top=Side(style="thin", color="D0D0D0"),
        bottom=Side(style="thin", color="D0D0D0"),
    )

    # Column descriptions for the second header row
    descriptions = {
        "event_index": "Sequential event #",
        "frame_index": "Frame # (0-based)",
        "frame_id_int": "LabView frame counter",
        "frame_id_hex": "Frame ID hex",
        "frame_id_bin": "Frame ID binary (32-bit)",
        "timestamp_int": "64-bit counter value\n(+1 every 10 ns)",
        "timestamp_hex": "Timestamp hex",
        "timestamp_bin": "Timestamp binary\n(lower 32 bits)",
        "time_since_reset_s": "timestamp × 10 ns\nin seconds",
        "sync_cycle_int": "timestamp ÷ 1000\n= SYNC cycle #",
        "sync_cycle_hex": "SYNC cycle hex",
        "sync_cycle_bin": "SYNC cycle binary\n(lower 24 bits)",
        "ts_step_from_prev": "Δ timestamp from\nprevious frame (ticks)",
        "ts_step_us": "Δ timestamp (µs)\nExpect 10.0",
        "pixel_count": "# photons in\nthis frame",
        "row": "Pixel row\n(0-31)",
        "col": "Pixel column\n(0-31)",
        "pixel_addr": "row×32 + col",
        "tdc_int": "TDC code\n(0-255)",
        "tdc_hex": "TDC code hex",
        "tdc_bin": "TDC code binary\n(8-bit)",
        "tdc_time_ns": "TDC × 205 ps\nin nanoseconds",
        "tdc_time_ps": "TDC × 205 ps\nin picoseconds",
    }

    # Identify column types for formatting
    binary_cols = {k for k in keys if k.endswith("_bin")}
    hex_cols = {k for k in keys if k.endswith("_hex")}

    # Write headers
    for col_idx, key in enumerate(keys, 1):
        cell = ws.cell(row=1, column=col_idx, value=key)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_align
        cell.border = thin_border

        desc = descriptions.get(key, "")
        cell2 = ws.cell(row=2, column=col_idx, value=desc)
        cell2.font = Font(name="Arial", size=8, italic=True, color="666666")
        cell2.alignment = Alignment(horizontal="center", vertical="top", wrap_text=True)
        cell2.border = thin_border

    # Write data
    print(f"  Writing {limit:,} rows to xlsx...")
    for i in range(limit):
        for col_idx, key in enumerate(keys, 1):
            v = table[key][i]
            if isinstance(v, (np.integer, np.floating)):
                v = v.item()
            cell = ws.cell(row=i + 3, column=col_idx, value=v)
            cell.border = thin_border

            if key in binary_cols:
                cell.font = binary_font
            elif key in hex_cols:
                cell.font = hex_font
            else:
                cell.font = data_font

            cell.alignment = Alignment(horizontal="center")

        if (i + 1) % 50000 == 0:
            print(f"    {i + 1:,}/{limit:,} rows...")

    # Auto-fit column widths (approximate)
    col_widths = {
        "event_index": 10,
        "frame_index": 10,
        "frame_id_int": 12,
        "frame_id_hex": 12,
        "frame_id_bin": 36,
        "timestamp_int": 20,
        "timestamp_hex": 20,
        "timestamp_bin": 36,
        "time_since_reset_s": 16,
        "sync_cycle_int": 14,
        "sync_cycle_hex": 10,
        "sync_cycle_bin": 28,
        "ts_step_from_prev": 14,
        "ts_step_us": 12,
        "pixel_count": 10,
        "row": 6,
        "col": 6,
        "pixel_addr": 10,
        "tdc_int": 8,
        "tdc_hex": 8,
        "tdc_bin": 12,
        "tdc_time_ns": 12,
        "tdc_time_ps": 12,
    }
    for col_idx, key in enumerate(keys, 1):
        letter = get_column_letter(col_idx)
        ws.column_dimensions[letter].width = col_widths.get(key, 14)

    # Freeze top 2 rows and first column
    ws.freeze_panes = "B3"

    # Row height for description row
    ws.row_dimensions[2].height = 40

    wb.save(filepath)
    print(f"  Exported {limit:,} rows to {filepath}")


# ═══════════════════════════════════════════════════════════════════════════════
# Print sample to terminal
# ═══════════════════════════════════════════════════════════════════════════════


def print_sample(table, n=20):
    """Print first N rows to terminal with key columns."""
    limit = min(n, len(table["event_index"]))

    print(f"\n{'=' * 130}")
    print(f"  SAMPLE DATA (first {limit} photon events)")
    print(f"{'=' * 130}")
    print(
        f"  {'Evt':>5}  {'FrmID':>8}  {'Timestamp(int)':>16}  "
        f"{'SyncCycle':>10}  {'Δ(ticks)':>10}  "
        f"{'Row':>3} {'Col':>3}  "
        f"{'TDC':>3}  {'TDC(hex)':>8}  {'TDC(binary)':>10}  {'TDC(ns)':>8}  "
        f"{'TS(binary, lower 32b)':>34}"
    )
    print(
        f"  {'─' * 5}  {'─' * 8}  {'─' * 16}  "
        f"{'─' * 10}  {'─' * 10}  "
        f"{'─' * 3} {'─' * 3}  "
        f"{'─' * 3}  {'─' * 8}  {'─' * 10}  {'─' * 8}  "
        f"{'─' * 34}"
    )

    for i in range(limit):
        evt = table["event_index"][i]
        fid = table["frame_id_int"][i]
        ts = table["timestamp_int"][i]
        sc = table["sync_cycle_int"][i]
        step = table["ts_step_from_prev"][i]
        r = table["row"][i]
        c = table["col"][i]
        tdc = table["tdc_int"][i]
        tdc_h = table["tdc_hex"][i]
        tdc_b = table["tdc_bin"][i]
        tdc_ns = table["tdc_time_ns"][i]
        ts_b = table["timestamp_bin"][i]

        # Convert numpy types
        if hasattr(evt, "item"):
            evt = evt.item()
        if hasattr(fid, "item"):
            fid = fid.item()
        if hasattr(ts, "item"):
            ts = ts.item()
        if hasattr(sc, "item"):
            sc = sc.item()
        if hasattr(step, "item"):
            step = step.item()
        if hasattr(r, "item"):
            r = r.item()
        if hasattr(c, "item"):
            c = c.item()
        if hasattr(tdc, "item"):
            tdc = tdc.item()
        if hasattr(tdc_ns, "item"):
            tdc_ns = tdc_ns.item()

        print(
            f"  {evt:>5}  {fid:>8,}  {ts:>16,}  "
            f"{sc:>10,}  {step:>+10,}  "
            f"{r:>3} {c:>3}  "
            f"{tdc:>3}  {tdc_h:>8}  {tdc_b:>10}  {tdc_ns:>7.1f}  "
            f"{ts_b:>34}"
        )

    # Verification block
    print(f"\n  ── Binary/Integer verification (first 5 rows) ──")
    for i in range(min(5, limit)):
        tdc = int(table["tdc_int"][i])
        tdc_b = table["tdc_bin"][i]
        ts = int(table["timestamp_int"][i])
        ts_b = table["timestamp_bin"][i]
        fid = int(table["frame_id_int"][i])
        fid_b = table["frame_id_bin"][i]

        # Reconstruct integer from binary string to verify
        tdc_check = int(tdc_b, 2)
        ts_check = int(ts_b, 2)
        fid_check = int(fid_b, 2)

        tdc_ok = "✓" if tdc_check == tdc else "✗"
        ts_ok = "✓" if ts_check == (ts & 0xFFFFFFFF) else "✗"
        fid_ok = "✓" if fid_check == (fid & 0xFFFFFFFF) else "✗"

        print(
            f"  Row {i + 1}: TDC {tdc:>3} = {tdc_b} {tdc_ok}  |  "
            f"TS {ts:>16,} lower32 = {ts_b} {ts_ok}  |  "
            f"FrmID {fid:>8,} = {fid_b} {fid_ok}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Decode SuperEllen .bin files with full binary/hex representations and export to xlsx/csv",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "binfile", nargs="?", default=None, help="Single .bin file to decode"
    )
    parser.add_argument(
        "--sensor-a",
        type=str,
        default=None,
        help="Sensor A .bin file or directory for cross-sensor validation",
    )
    parser.add_argument(
        "--sensor-b",
        type=str,
        default=None,
        help="Sensor B .bin file or directory for cross-sensor validation",
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="Directory of .bin files (all files decoded together)",
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=100000,
        help="Number of rows for the subset export (default: 100,000)",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="Output filename prefix (default: derived from input)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Limit number of .bin files to read per sensor",
    )

    args = parser.parse_args()

    # ── Determine input mode ──
    if args.sensor_a and args.sensor_b:
        # Cross-sensor mode
        print("Mode: Cross-sensor sync validation\n")

        path_a = Path(args.sensor_a)
        path_b = Path(args.sensor_b)

        if path_a.is_dir():
            print(f"Loading Sensor A from directory: {path_a}")
            data_a = parse_dir(str(path_a), args.max_files)
        else:
            print(f"Loading Sensor A: {path_a}")
            data_a = parse_bin_file(str(path_a))

        if path_b.is_dir():
            print(f"Loading Sensor B from directory: {path_b}")
            data_b = parse_dir(str(path_b), args.max_files)
        else:
            print(f"Loading Sensor B: {path_b}")
            data_b = parse_bin_file(str(path_b))

        # Validate each sensor
        validate_sensor(data_a, "Sensor A")
        validate_sensor(data_b, "Sensor B")
        validate_cross_sensor(data_a, data_b)

        # Export both sensors
        for label, data in [("sensor_a", data_a), ("sensor_b", data_b)]:
            prefix = args.output_prefix or label
            table, sync_step = expand_to_photon_table(data)
            print_sample(table)

            export_csv(table, f"{prefix}_full.csv")
            export_csv(
                table, f"{prefix}_first{args.subset // 1000}k.csv", max_rows=args.subset
            )
            export_xlsx(table, f"{prefix}_full.xlsx", sensor_label=label)
            export_xlsx(
                table,
                f"{prefix}_first{args.subset // 1000}k.xlsx",
                max_rows=args.subset,
                sensor_label=label,
            )

    elif args.binfile or args.dir:
        # Single-sensor mode
        if args.dir:
            dirpath = Path(args.dir)
            print(f"Loading all .bin files from: {dirpath}\n")
            data = parse_dir(str(dirpath), args.max_files)
            prefix = args.output_prefix or dirpath.name
        else:
            filepath = Path(args.binfile)
            print(f"Loading: {filepath}\n")
            data = parse_bin_file(str(filepath))
            prefix = args.output_prefix or filepath.stem

        validate_sensor(data, prefix)
        table, sync_step = expand_to_photon_table(data)
        print_sample(table)

        export_csv(table, f"{prefix}_full.csv")
        export_csv(
            table, f"{prefix}_first{args.subset // 1000}k.csv", max_rows=args.subset
        )
        export_xlsx(table, f"{prefix}_full.xlsx")
        export_xlsx(
            table, f"{prefix}_first{args.subset // 1000}k.xlsx", max_rows=args.subset
        )

        print(f"\nDone. Output files:")
        print(
            f"  {prefix}_full.csv          — all {len(table['event_index']):,} events"
        )
        print(
            f"  {prefix}_full.xlsx         — all {len(table['event_index']):,} events (formatted)"
        )
        print(
            f"  {prefix}_first{args.subset // 1000}k.csv   — first {args.subset:,} events"
        )
        print(
            f"  {prefix}_first{args.subset // 1000}k.xlsx  — first {args.subset:,} events (formatted)"
        )

    else:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

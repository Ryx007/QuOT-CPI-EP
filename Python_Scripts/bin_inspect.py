#!/usr/bin/env python3
"""
SuperEllen .bin File Decoder & Exporter (v2)
==============================================
Decodes SuperEllen_zip*.bin files into structured data with full
binary/integer/hex representations. Exports to both .xlsx and .csv.

Modes:
    1. Single file:     python decode_bin.py file.bin
    2. Whole directory:  python decode_bin.py --dir sensor_1
    3. Cross-sensor:     python decode_bin.py --sensor-a sensor_1 --sensor-b sensor_2
    4. Per-file batch:   python decode_bin.py --dir sensor_1 --per-file
    5. Both sensors, per-file:
       python decode_bin.py --sensor-a sensor_1 --sensor-b sensor_2 --per-file

Each mode produces _full and _first<N>k versions in both .csv and .xlsx.
"""

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np


def parse_bin_file(filepath):
    all_ids, all_ts, all_pc = [], [], []
    all_rows, all_cols, all_tdcs = [], [], []
    with open(filepath, 'rb') as f:
        while True:
            raw = f.read(4)
            if len(raw) < 4:
                break
            frm_n = struct.unpack('<I', raw)[0]
            if frm_n == 0:
                break
            ids = np.frombuffer(f.read(4 * frm_n), dtype=np.uint32)
            ts = np.frombuffer(f.read(8 * frm_n), dtype=np.uint64)
            pc = np.frombuffer(f.read(4 * frm_n), dtype=np.uint32)
            total = int(pc.sum())
            rows = np.frombuffer(f.read(total), dtype=np.uint8) if total else np.array([], dtype=np.uint8)
            cols = np.frombuffer(f.read(total), dtype=np.uint8) if total else np.array([], dtype=np.uint8)
            tdcs = np.frombuffer(f.read(total), dtype=np.uint8) if total else np.array([], dtype=np.uint8)
            all_ids.append(ids); all_ts.append(ts); all_pc.append(pc)
            all_rows.append(rows); all_cols.append(cols); all_tdcs.append(tdcs)
    return {
        'frame_ids': np.concatenate(all_ids) if all_ids else np.array([], dtype=np.uint32),
        'timestamps': np.concatenate(all_ts) if all_ts else np.array([], dtype=np.uint64),
        'pixel_counts': np.concatenate(all_pc) if all_pc else np.array([], dtype=np.uint32),
        'rows': np.concatenate(all_rows) if all_rows else np.array([], dtype=np.uint8),
        'cols': np.concatenate(all_cols) if all_cols else np.array([], dtype=np.uint8),
        'tdcs': np.concatenate(all_tdcs) if all_tdcs else np.array([], dtype=np.uint8),
    }


def parse_dir(dirpath, max_files=None):
    files = sorted(Path(dirpath).glob('SuperEllen_zip*.bin'))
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


def detect_resets(timestamps):
    if len(timestamps) < 2:
        return []
    diffs = np.diff(timestamps.astype(np.int64))
    indices = np.where(diffs < 0)[0]
    return [(int(idx + 1), int(timestamps[idx]), int(timestamps[idx + 1])) for idx in indices]


def detect_sync_step(timestamps):
    if len(timestamps) < 2:
        return 1000
    diffs = np.diff(timestamps.astype(np.int64))
    pos = diffs[diffs > 0]
    if len(pos) == 0:
        return 1000
    unique, counts = np.unique(pos, return_counts=True)
    return int(unique[counts.argmax()])


def expand_to_photon_table(data):
    ids = data['frame_ids']
    ts = data['timestamps']
    pc = data['pixel_counts']
    rows = data['rows']
    cols = data['cols']
    tdcs = data['tdcs']
    n_frames = len(ids)
    n_photons = len(rows)

    sync_step = detect_sync_step(ts)
    print(f"  Auto-detected SYNC step: {sync_step:,} ticks ({sync_step * 10 / 1000:.1f} us, "
          f"{1e6 / (sync_step * 10):.0f} fps)")
    print(f"  Expanding {n_frames:,} frames, {n_photons:,} photon events...")

    ts_steps = np.zeros(n_frames, dtype=np.int64)
    if n_frames > 1:
        ts_steps[1:] = np.diff(ts.astype(np.int64))

    sync_cycles = (ts / sync_step).astype(np.uint64)
    time_since_reset = ts * 10e-9

    resets = detect_resets(ts)
    reset_indices = set(r[0] for r in resets)
    reset_epoch = np.zeros(n_frames, dtype=np.uint32)
    epoch = 0
    for i in range(n_frames):
        if i in reset_indices:
            epoch += 1
        reset_epoch[i] = epoch

    frame_indices = np.repeat(np.arange(n_frames), pc)
    frame_ids_exp = np.repeat(ids, pc)
    ts_exp = np.repeat(ts, pc)
    sync_exp = np.repeat(sync_cycles, pc)
    time_exp = np.repeat(time_since_reset, pc)
    step_exp = np.repeat(ts_steps, pc)
    pc_exp = np.repeat(pc, pc)
    epoch_exp = np.repeat(reset_epoch, pc)

    print(f"  Building table ({n_photons:,} rows)...")

    table = {
        'event_index': np.arange(1, n_photons + 1),
        'reset_epoch': epoch_exp,
        'frame_index': frame_indices,
        'frame_id_int': frame_ids_exp,
        'frame_id_hex': [f'0x{v:08X}' for v in frame_ids_exp],
        'frame_id_bin': [format(int(v) & 0xFFFFFFFF, '032b') for v in frame_ids_exp],
        'timestamp_int': ts_exp,
        'timestamp_hex': [f'0x{v:016X}' for v in ts_exp],
        'timestamp_bin': [format(int(v) & 0xFFFFFFFF, '032b') for v in ts_exp],
        'time_since_reset_s': time_exp,
        'sync_cycle_int': sync_exp,
        'sync_cycle_hex': [f'0x{int(v):06X}' for v in sync_exp],
        'sync_cycle_bin': [format(int(v) & 0xFFFFFF, '024b') for v in sync_exp],
        'ts_step_from_prev': step_exp,
        'ts_step_us': step_exp * 0.01,
        'pixel_count': pc_exp,
        'row': rows,
        'col': cols,
        'pixel_addr': rows.astype(np.int32) * 32 + cols.astype(np.int32),
        'tdc_int': tdcs,
        'tdc_hex': [f'0x{v:02X}' for v in tdcs],
        'tdc_bin': [format(v, '08b') for v in tdcs],
        'tdc_time_ns': tdcs.astype(np.float64) * 0.205,
        'tdc_time_ps': tdcs.astype(np.int32) * 205,
    }
    return table, sync_step, resets


def validate_sensor(data, label):
    ts = data['timestamps']
    ids = data['frame_ids']
    n = len(ts)

    print(f"\n{'='*70}")
    print(f"  SYNC VALIDATION - {label}")
    print(f"{'='*70}")
    print(f"  Total frames:      {n:>12,}")
    print(f"  Total photons:     {len(data['rows']):>12,}")
    if n == 0:
        return
    print(f"  First timestamp:   {ts[0]:>20,} ({ts[0] * 10e-9:.6f} s)")
    print(f"  Last timestamp:    {ts[-1]:>20,} ({ts[-1] * 10e-9:.6f} s)")
    print(f"  First frame ID:    {ids[0]:>12,}")
    print(f"  Last frame ID:     {ids[-1]:>12,}")

    if n < 2:
        return

    resets = detect_resets(ts)
    if resets:
        print(f"\n  !!! {len(resets)} RESET event(s) detected:")
        for idx, ts_before, ts_after in resets:
            print(f"    Frame {idx:,}: timestamp {ts_before:,} -> {ts_after:,}")
            print(f"      ({ts_before * 10e-9:.6f} s -> {ts_after * 10e-9:.6f} s)")
        print(f"\n  Analyzing each epoch between RESETs separately:")

    epoch_boundaries = [0] + [r[0] for r in resets] + [n]
    for ep in range(len(epoch_boundaries) - 1):
        start = epoch_boundaries[ep]
        end = epoch_boundaries[ep + 1]
        epoch_ts = ts[start:end]
        epoch_n = len(epoch_ts)
        if epoch_n < 2:
            continue

        sync_step = detect_sync_step(epoch_ts)
        duration = (epoch_ts[-1] - epoch_ts[0]) * 10e-9
        steps = np.diff(epoch_ts.astype(np.int64))

        print(f"\n  -- Epoch {ep} (frames {start:,}-{end-1:,}, {epoch_n:,} frames, {duration:.3f} s) --")
        print(f"    SYNC step:    {sync_step:,} ticks ({sync_step * 10 / 1000:.1f} us, "
              f"{1e6 / (sync_step * 10):.0f} fps)")
        print(f"    TS range:     [{epoch_ts[0]:,} -> {epoch_ts[-1]:,}]")

        unique, counts = np.unique(steps, return_counts=True)
        sorted_idx = np.argsort(-counts)
        print(f"\n    Step distribution (top {min(5, len(unique))}):")
        print(f"      {'Step (ticks)':>14}  {'Count':>10}  {'Fraction':>10}  Meaning")
        for i in range(min(5, len(unique))):
            si = sorted_idx[i]
            s, c = int(unique[si]), int(counts[si])
            frac = c / len(steps)
            if s == sync_step:
                meaning = "normal frame"
            elif s == 0:
                meaning = "duplicate timestamp!"
            elif s > sync_step:
                meaning = f"~{s // sync_step - 1} frame(s) dropped"
            elif s > 0:
                meaning = "sub-step (unexpected)"
            else:
                meaning = "negative (RESET?)"
            print(f"      {s:>14,}  {c:>10,}  {frac:>9.2%}  {meaning}")

        gaps = steps[steps > sync_step * 1.5]
        if len(gaps) > 0:
            dropped = int(np.sum(gaps // sync_step - 1))
            expected = epoch_n + dropped
            print(f"\n    Frame loss: {dropped:,} dropped ({dropped/expected:.1%})")
        else:
            print(f"\n    No frame gaps")

        non_mono = np.sum(steps <= 0)
        if non_mono:
            print(f"    !!! {non_mono} non-monotonic step(s) in this epoch")
        else:
            print(f"    Timestamps strictly monotonic")


def validate_cross_sensor(data_a, data_b):
    ts_a = data_a['timestamps']
    ts_b = data_b['timestamps']

    print(f"\n{'='*70}")
    print(f"  CROSS-SENSOR SYNC ALIGNMENT")
    print(f"{'='*70}")

    resets_a = detect_resets(ts_a)
    resets_b = detect_resets(ts_b)
    if resets_a or resets_b:
        print(f"\n  RESETs: {len(resets_a)} on Sensor A, {len(resets_b)} on Sensor B")

    print(f"\n  Sensor A: {len(ts_a):,} frames, [{ts_a[0]:,} -> {ts_a[-1]:,}]")
    print(f"  Sensor B: {len(ts_b):,} frames, [{ts_b[0]:,} -> {ts_b[-1]:,}]")

    start_offset = abs(int(ts_a[0]) - int(ts_b[0]))
    sync_step = detect_sync_step(ts_a)
    print(f"\n  Start offset: {start_offset:,} ticks ({start_offset * 10e-9:.6f} s, "
          f"~{start_offset / sync_step:.0f} frames)")

    print(f"\n  Running timestamp matching...")
    t0 = time.time()
    i, j, matched = 0, 0, 0
    while i < len(ts_a) and j < len(ts_b):
        if ts_a[i] == ts_b[j]:
            matched += 1; i += 1; j += 1
        elif ts_a[i] < ts_b[j]:
            i += 1
        else:
            j += 1
    elapsed = time.time() - t0

    print(f"  Matched pairs:   {matched:>12,}")
    print(f"  Unmatched on A:  {len(ts_a) - matched:>12,}")
    print(f"  Unmatched on B:  {len(ts_b) - matched:>12,}")
    if len(ts_a) > 0:
        print(f"  Match rate (A):  {matched / len(ts_a):>11.2%}")
    if len(ts_b) > 0:
        print(f"  Match rate (B):  {matched / len(ts_b):>11.2%}")
    print(f"  Matching took:   {elapsed:.2f} s")

    if matched == 0:
        print(f"\n  !!! ZERO MATCHES - possible causes:")
        print(f"    - SuperAlice RESET between sensor acquisitions")
        print(f"    - Sensors not on the same SuperAlice")
        overlap_start = max(ts_a[0], ts_b[0])
        overlap_end = min(ts_a[-1], ts_b[-1])
        if overlap_start > overlap_end:
            print(f"    -> Confirmed: NO timestamp overlap")


def export_csv(table, filepath, max_rows=None):
    import csv
    keys = list(table.keys())
    n = len(table[keys[0]])
    limit = min(n, max_rows) if max_rows else n
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for i in range(limit):
            writer.writerow([
                table[k][i].item() if isinstance(table[k][i], (np.integer, np.floating)) else table[k][i]
                for k in keys
            ])
    print(f"  Exported {limit:,} rows -> {filepath}")


def export_xlsx(table, filepath, max_rows=None, sensor_label=""):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    keys = list(table.keys())
    n = len(table[keys[0]])
    limit = min(n, max_rows) if max_rows else n

    wb = Workbook()
    ws = wb.active
    ws.title = f"Decoded{' ' + sensor_label if sensor_label else ''}"

    hdr_font = Font(name='Arial', bold=True, size=10, color='FFFFFF')
    hdr_fill = PatternFill('solid', fgColor='2F5496')
    hdr_align = Alignment(horizontal='center', vertical='center', wrap_text=True)
    mono = Font(name='Consolas', size=9)
    bin_font = Font(name='Consolas', size=9, color='006600')
    hex_font = Font(name='Consolas', size=9, color='660066')
    border = Border(
        left=Side(style='thin', color='D0D0D0'), right=Side(style='thin', color='D0D0D0'),
        top=Side(style='thin', color='D0D0D0'), bottom=Side(style='thin', color='D0D0D0'),
    )

    descs = {
        'event_index': 'Event #', 'reset_epoch': 'Epoch\n(+1 at RESET)',
        'frame_index': 'Frame #', 'frame_id_int': 'Frame ID',
        'frame_id_hex': 'FrmID hex', 'frame_id_bin': 'FrmID bin (32b)',
        'timestamp_int': 'Counter\n(+1 per 10 ns)',
        'timestamp_hex': 'TS hex', 'timestamp_bin': 'TS bin (lower 32b)',
        'time_since_reset_s': 'TS x 10ns (s)',
        'sync_cycle_int': 'TS / SYNC_step', 'sync_cycle_hex': 'Sync hex',
        'sync_cycle_bin': 'Sync bin (24b)',
        'ts_step_from_prev': 'dTS (ticks)', 'ts_step_us': 'dTS (us)',
        'pixel_count': '# photons', 'row': 'Row', 'col': 'Col',
        'pixel_addr': 'row*32+col', 'tdc_int': 'TDC',
        'tdc_hex': 'TDC hex', 'tdc_bin': 'TDC bin (8b)',
        'tdc_time_ns': 'TDC*205ps (ns)', 'tdc_time_ps': 'TDC*205ps (ps)',
    }

    binary_cols = {k for k in keys if k.endswith('_bin')}
    hex_cols = {k for k in keys if k.endswith('_hex')}

    for ci, key in enumerate(keys, 1):
        cell = ws.cell(row=1, column=ci, value=key)
        cell.font = hdr_font; cell.fill = hdr_fill; cell.alignment = hdr_align; cell.border = border
        cell2 = ws.cell(row=2, column=ci, value=descs.get(key, ''))
        cell2.font = Font(name='Arial', size=8, italic=True, color='666666')
        cell2.alignment = Alignment(horizontal='center', vertical='top', wrap_text=True)
        cell2.border = border

    print(f"  Writing {limit:,} rows to xlsx...")
    for i in range(limit):
        for ci, key in enumerate(keys, 1):
            v = table[key][i]
            if isinstance(v, (np.integer, np.floating)):
                v = v.item()
            cell = ws.cell(row=i + 3, column=ci, value=v)
            cell.border = border
            cell.alignment = Alignment(horizontal='center')
            if key in binary_cols:
                cell.font = bin_font
            elif key in hex_cols:
                cell.font = hex_font
            else:
                cell.font = mono
        if (i + 1) % 50000 == 0:
            print(f"    {i + 1:,}/{limit:,}...")

    widths = {
        'event_index': 10, 'reset_epoch': 8, 'frame_index': 10,
        'frame_id_int': 12, 'frame_id_hex': 12, 'frame_id_bin': 36,
        'timestamp_int': 20, 'timestamp_hex': 20, 'timestamp_bin': 36,
        'time_since_reset_s': 16,
        'sync_cycle_int': 14, 'sync_cycle_hex': 10, 'sync_cycle_bin': 28,
        'ts_step_from_prev': 14, 'ts_step_us': 12, 'pixel_count': 10,
        'row': 6, 'col': 6, 'pixel_addr': 10,
        'tdc_int': 8, 'tdc_hex': 8, 'tdc_bin': 12,
        'tdc_time_ns': 12, 'tdc_time_ps': 12,
    }
    for ci, key in enumerate(keys, 1):
        ws.column_dimensions[get_column_letter(ci)].width = widths.get(key, 14)
    ws.freeze_panes = 'B3'
    ws.row_dimensions[2].height = 40
    wb.save(filepath)
    print(f"  Exported {limit:,} rows -> {filepath}")


def print_sample(table, n=20):
    limit = min(n, len(table['event_index']))
    print(f"\n{'='*140}")
    print(f"  SAMPLE DATA (first {limit} events)")
    print(f"{'='*140}")
    print(f"  {'Evt':>5} {'Ep':>2}  {'FrmID':>8}  {'Timestamp(int)':>16}  "
          f"{'SyncCycle':>10}  {'d(ticks)':>10}  "
          f"{'R':>2} {'C':>2}  "
          f"{'TDC':>3}  {'TDC(hex)':>8}  {'TDC(bin)':>10}  {'TDC(ns)':>8}  "
          f"{'TS(binary, lower 32b)':>34}")
    print(f"  {'_'*5} {'_'*2}  {'_'*8}  {'_'*16}  "
          f"{'_'*10}  {'_'*10}  {'_'*2} {'_'*2}  "
          f"{'_'*3}  {'_'*8}  {'_'*10}  {'_'*8}  {'_'*34}")

    for i in range(limit):
        def g(k):
            v = table[k][i]
            return v.item() if hasattr(v, 'item') else v
        print(f"  {g('event_index'):>5} {g('reset_epoch'):>2}  {g('frame_id_int'):>8,}  "
              f"{g('timestamp_int'):>16,}  {g('sync_cycle_int'):>10,}  "
              f"{g('ts_step_from_prev'):>+10,}  "
              f"{g('row'):>2} {g('col'):>2}  "
              f"{g('tdc_int'):>3}  {table['tdc_hex'][i]:>8}  {table['tdc_bin'][i]:>10}  "
              f"{g('tdc_time_ns'):>7.1f}  {table['timestamp_bin'][i]:>34}")

    print(f"\n  -- Binary/Integer verification (first {min(5, limit)} rows) --")
    for i in range(min(5, limit)):
        tdc = int(table['tdc_int'][i])
        tdc_b = table['tdc_bin'][i]
        ts = int(table['timestamp_int'][i])
        ts_b = table['timestamp_bin'][i]
        fid = int(table['frame_id_int'][i])
        fid_b = table['frame_id_bin'][i]
        t_ok = 'OK' if int(tdc_b, 2) == tdc else 'FAIL'
        s_ok = 'OK' if int(ts_b, 2) == (ts & 0xFFFFFFFF) else 'FAIL'
        f_ok = 'OK' if int(fid_b, 2) == (fid & 0xFFFFFFFF) else 'FAIL'
        print(f"  Row {i+1}: TDC {tdc:>3}={tdc_b} {t_ok} | "
              f"TS {ts:>16,} low32={ts_b} {s_ok} | "
              f"FrmID {fid:>8,}={fid_b} {f_ok}")


def process_and_export(data, prefix, subset_n, label=""):
    validate_sensor(data, label or prefix)
    table, sync_step, resets = expand_to_photon_table(data)
    print_sample(table)
    n = len(table['event_index'])
    sub = f'{subset_n // 1000}k'

    export_csv(table, f'{prefix}_full.csv')
    export_csv(table, f'{prefix}_first{sub}.csv', max_rows=subset_n)
    export_xlsx(table, f'{prefix}_first{sub}.xlsx', max_rows=subset_n, sensor_label=label)

    if n <= 200000:
        export_xlsx(table, f'{prefix}_full.xlsx', sensor_label=label)
    else:
        print(f"  (Skipping full xlsx for {n:,} rows - use _full.csv)")

    print(f"\n  Outputs: {prefix}_full.csv, {prefix}_first{sub}.csv, {prefix}_first{sub}.xlsx")


def main():
    parser = argparse.ArgumentParser(
        description='Decode SuperEllen .bin files, export xlsx/csv, validate sync',
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__
    )
    parser.add_argument('binfile', nargs='?', default=None, help='Single .bin file')
    parser.add_argument('--sensor-a', type=str, help='Sensor A file or directory')
    parser.add_argument('--sensor-b', type=str, help='Sensor B file or directory')
    parser.add_argument('--dir', type=str, help='Single sensor directory')
    parser.add_argument('--per-file', action='store_true', help='Process each .bin individually')
    parser.add_argument('--subset', type=int, default=100000, help='Subset size (default 100000)')
    parser.add_argument('--output-prefix', type=str, default=None, help='Output prefix')
    parser.add_argument('--max-files', type=int, default=None, help='Max .bin files per sensor')
    args = parser.parse_args()

    if args.sensor_a and args.sensor_b:
        print("Mode: Cross-sensor sync validation\n")
        for slabel, spath in [('sensor_a', args.sensor_a), ('sensor_b', args.sensor_b)]:
            path = Path(spath)
            if args.per_file and path.is_dir():
                files = sorted(path.glob('SuperEllen_zip*.bin'))
                if args.max_files: files = files[:args.max_files]
                print(f"\n{'#'*70}\n  Per-file batch: {slabel} ({len(files)} files)\n{'#'*70}")
                for fpath in files:
                    pfx = f"{slabel}_{fpath.stem}"
                    print(f"\n  -- {fpath.name} --")
                    d = parse_bin_file(str(fpath))
                    if len(d['frame_ids']) == 0:
                        print("  (empty)"); continue
                    process_and_export(d, pfx, args.subset, slabel)
            else:
                if path.is_dir():
                    print(f"Loading {slabel} from {path}")
                    d = parse_dir(str(path), args.max_files)
                else:
                    print(f"Loading {slabel}: {path}")
                    d = parse_bin_file(str(path))
                process_and_export(d, args.output_prefix or slabel, args.subset, slabel)

        print(f"\n{'#'*70}\n  Cross-sensor validation\n{'#'*70}")
        pa, pb = Path(args.sensor_a), Path(args.sensor_b)
        da = parse_dir(str(pa), args.max_files) if pa.is_dir() else parse_bin_file(str(pa))
        db = parse_dir(str(pb), args.max_files) if pb.is_dir() else parse_bin_file(str(pb))
        validate_cross_sensor(da, db)

    elif args.dir or args.binfile:
        if args.dir:
            dirpath = Path(args.dir)
            if args.per_file:
                files = sorted(dirpath.glob('SuperEllen_zip*.bin'))
                if args.max_files: files = files[:args.max_files]
                print(f"Mode: Per-file batch ({len(files)} files in {dirpath})\n")
                for fpath in files:
                    pfx = args.output_prefix or f"{dirpath.name}_{fpath.stem}"
                    print(f"\n{'_'*70}\n  {fpath.name}\n{'_'*70}")
                    d = parse_bin_file(str(fpath))
                    if len(d['frame_ids']) == 0:
                        print("  (empty)"); continue
                    process_and_export(d, pfx, args.subset, dirpath.name)
            else:
                print(f"Mode: Merged directory ({dirpath})\n")
                d = parse_dir(str(dirpath), args.max_files)
                process_and_export(d, args.output_prefix or dirpath.name, args.subset, dirpath.name)
        else:
            fp = Path(args.binfile)
            print(f"Mode: Single file ({fp})\n")
            d = parse_bin_file(str(fp))
            process_and_export(d, args.output_prefix or fp.stem, args.subset)
    else:
        parser.print_help(); return 1

    print(f"\n{'='*70}\n  DONE\n{'='*70}")
    return 0

if __name__ == '__main__':
    sys.exit(main())

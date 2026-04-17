#!/usr/bin/env python3
"""
SuperEllen CPI — Unified Analysis Tool
=========================================
Single entry point for all SuperEllen data acquisition, analysis,
and diagnostics. Replaces running individual scripts.

Commands:
    superellen inspect    — Decode .bin files, show frame/timestamp/TDC data
    superellen match      — Cross-sensor frame matching & sync alignment
    superellen analyze    — Full coincidence analysis pipeline
    superellen gui        — Launch the GUI (mock or hardware)
    superellen diag       — FPGA register diagnostics

Each command supports --browse to select directories via a file dialog
instead of typing paths manually.

Examples:
    superellen inspect --browse
    superellen match --browse
    superellen match --sensor-a sensor_1 --sensor-b sensor_2
    superellen analyze --browse --max-files 5
    superellen gui --mock
    superellen gui --hardware --board-a 2417001BCN
"""

import argparse
import sys
import os


def browse_directory(title="Select directory"):
    """Open a native directory picker dialog. Returns path or None."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        path = filedialog.askdirectory(title=title)
        root.destroy()
        return path if path else None
    except Exception:
        print(f"[ERROR] Could not open directory dialog. Specify path manually.")
        return None


def browse_or_arg(value, label):
    """If value is provided, use it. Otherwise open a directory picker."""
    if value:
        return value
    path = browse_directory(f"Select {label} directory")
    if not path:
        print(f"[ERROR] No directory selected for {label}.")
        sys.exit(1)
    print(f"  {label}: {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# INSPECT command
# ═══════════════════════════════════════════════════════════════════════════════

def cmd_inspect(args):
    """Decode and inspect .bin files — timestamps, TDC codes, frame gaps."""
    if args.browse and not args.dir and not args.sensor_a:
        args.dir = browse_directory("Select .bin file directory")
        if not args.dir:
            sys.exit(1)

    # Delegate to bin_inspect
    sys.argv = ['bin_inspect']
    if args.dir:
        sys.argv += ['--dir', args.dir]
    if args.sensor_a:
        sys.argv += ['--sensor-a', args.sensor_a]
    if args.sensor_b:
        sys.argv += ['--sensor-b', args.sensor_b]
    if args.per_file:
        sys.argv += ['--per-file']
    if args.subset:
        sys.argv += ['--subset', str(args.subset)]
    if args.max_files:
        sys.argv += ['--max-files', str(args.max_files)]

    from bin_inspect import main
    sys.exit(main())


# ═══════════════════════════════════════════════════════════════════════════════
# MATCH command
# ═══════════════════════════════════════════════════════════════════════════════

def cmd_match(args):
    """Cross-sensor frame matching with alignment diagnostics and xlsx export."""
    sensor_a = browse_or_arg(args.sensor_a, "Sensor A") if args.browse or not args.sensor_a else args.sensor_a
    sensor_b = browse_or_arg(args.sensor_b, "Sensor B") if args.browse or not args.sensor_b else args.sensor_b

    from match_frames import parse_dir, parse_bin_file, compute_alignment, \
        print_alignment_report, run_matching, detect_sync_step
    from pathlib import Path
    import numpy as np
    import time

    # Load data
    print(f"Loading Sensor A from {sensor_a}")
    pa = Path(sensor_a)
    data_a = parse_dir(str(pa), args.max_files) if pa.is_dir() else parse_bin_file(str(pa))
    print(f"Loading Sensor B from {sensor_b}")
    pb = Path(sensor_b)
    data_b = parse_dir(str(pb), args.max_files) if pb.is_dir() else parse_bin_file(str(pb))

    # Alignment diagnostics
    sync_step, off_a, off_b, info = compute_alignment(data_a, data_b)
    print_alignment_report(info)

    if not args.diagnose:
        print(f"\n{'='*70}")
        print(f"  FRAME MATCHING")
        print(f"{'='*70}")
        methods = ['timestamp', 'frameid', 'aligned'] if args.match == 'all' else [args.match]
        for method in methods:
            run_matching(data_a, data_b, method)

    # Export xlsx
    if args.xlsx or args.xlsx_path:
        out_path = args.xlsx_path or 'match_analysis.xlsx'
        print(f"\n  Exporting analysis to {out_path}...")
        export_match_xlsx(data_a, data_b, info, out_path)
        print(f"  Done: {out_path}")


def export_match_xlsx(data_a, data_b, info, out_path):
    """Export the complete matching analysis to a formatted .xlsx workbook."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    import numpy as np

    wb = Workbook()

    # ── Styles ──
    hdr_font = Font(name='Arial', bold=True, size=10, color='FFFFFF')
    hdr_fill = PatternFill('solid', fgColor='1B2A4A')
    section_fill = PatternFill('solid', fgColor='2F5496')
    section_font = Font(name='Arial', bold=True, size=11, color='FFFFFF')
    mono = Font(name='Consolas', size=9)
    bold_font = Font(name='Arial', bold=True, size=10)
    normal_font = Font(name='Arial', size=10)
    green_font = Font(name='Arial', size=10, color='006600')
    red_font = Font(name='Arial', size=10, color='CC0000')
    border = Border(
        left=Side(style='thin', color='D0D0D0'), right=Side(style='thin', color='D0D0D0'),
        top=Side(style='thin', color='D0D0D0'), bottom=Side(style='thin', color='D0D0D0'))
    center = Alignment(horizontal='center')
    wrap = Alignment(horizontal='center', wrap_text=True)

    def section_row(ws, row, text, n_cols=6):
        for c in range(1, n_cols + 1):
            cell = ws.cell(row=row, column=c)
            cell.fill = section_fill
            cell.font = section_font
            cell.border = border
        ws.cell(row=row, column=1, value=text)
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=n_cols)

    def kv_row(ws, row, key, value, unit='', note=''):
        ws.cell(row=row, column=1, value=key).font = bold_font
        ws.cell(row=row, column=1).border = border
        c = ws.cell(row=row, column=2, value=value)
        c.font = mono
        c.alignment = center
        c.border = border
        if unit:
            ws.cell(row=row, column=3, value=unit).font = normal_font
            ws.cell(row=row, column=3).border = border
        if note:
            ws.cell(row=row, column=4, value=note).font = normal_font
            ws.cell(row=row, column=4).border = border

    # ══════════════════════════════════════════════════════════════════
    # Sheet 1: Alignment Summary
    # ══════════════════════════════════════════════════════════════════
    ws = wb.active
    ws.title = "Alignment Summary"
    ws.column_dimensions['A'].width = 32
    ws.column_dimensions['B'].width = 22
    ws.column_dimensions['C'].width = 14
    ws.column_dimensions['D'].width = 40

    r = 1
    section_row(ws, r, "SENSOR A — OVERVIEW", 4); r += 1
    kv_row(ws, r, "Total frames", f"{info['n_frames_a']:,}"); r += 1
    kv_row(ws, r, "Frame ID range", f"{info['fid_a_range'][0]:,} → {info['fid_a_range'][1]:,}"); r += 1
    kv_row(ws, r, "Timestamp range (ticks)", f"{info['ts_a_range'][0]:,} → {info['ts_a_range'][1]:,}"); r += 1
    kv_row(ws, r, "Timestamp range (seconds)",
           f"{info['ts_a_range'][0]*10e-9:.4f} → {info['ts_a_range'][1]*10e-9:.4f}", "s"); r += 1
    kv_row(ws, r, "SYNC step", f"{info['sync_step_a']:,}", "ticks",
           f"= {info['sync_step_a']*10/1000:.0f} µs = {1e6/(info['sync_step_a']*10):.0f} fps"); r += 1
    kv_row(ws, r, "FID–SyncCycle offset", f"{info['offset_a']:+,}", "",
           "CONSTANT" if info['offset_a_constant'] else "VARIABLE"); r += 1
    ws.cell(row=r-1, column=4).font = green_font if info['offset_a_constant'] else red_font
    r += 1

    section_row(ws, r, "SENSOR B — OVERVIEW", 4); r += 1
    kv_row(ws, r, "Total frames", f"{info['n_frames_b']:,}"); r += 1
    kv_row(ws, r, "Frame ID range", f"{info['fid_b_range'][0]:,} → {info['fid_b_range'][1]:,}"); r += 1
    kv_row(ws, r, "Timestamp range (ticks)", f"{info['ts_b_range'][0]:,} → {info['ts_b_range'][1]:,}"); r += 1
    kv_row(ws, r, "Timestamp range (seconds)",
           f"{info['ts_b_range'][0]*10e-9:.4f} → {info['ts_b_range'][1]*10e-9:.4f}", "s"); r += 1
    kv_row(ws, r, "SYNC step", f"{info['sync_step_b']:,}", "ticks",
           f"= {info['sync_step_b']*10/1000:.0f} µs = {1e6/(info['sync_step_b']*10):.0f} fps"); r += 1
    kv_row(ws, r, "FID–SyncCycle offset", f"{info['offset_b']:+,}", "",
           "CONSTANT" if info['offset_b_constant'] else "VARIABLE"); r += 1
    ws.cell(row=r-1, column=4).font = green_font if info['offset_b_constant'] else red_font
    r += 1

    section_row(ws, r, "OVERLAP ANALYSIS", 4); r += 1

    # Timestamp overlap
    ts_start = max(info['ts_a_range'][0], info['ts_b_range'][0])
    ts_end = min(info['ts_a_range'][1], info['ts_b_range'][1])
    if ts_start <= ts_end:
        dur = (ts_end - ts_start) * 10e-9
        kv_row(ws, r, "Timestamp overlap", f"{ts_start:,} → {ts_end:,}", "ticks",
               f"= {dur:.2f} s of overlap"); r += 1
    else:
        gap = (ts_start - ts_end) * 10e-9
        kv_row(ws, r, "Timestamp overlap", "NONE", "", f"gap = {gap:.2f} s"); r += 1
        ws.cell(row=r-1, column=2).font = Font(name='Consolas', size=9, color='CC0000')

    # Frame ID overlap
    fid_start = max(info['fid_a_range'][0], info['fid_b_range'][0])
    fid_end = min(info['fid_a_range'][1], info['fid_b_range'][1])
    if fid_start <= fid_end:
        kv_row(ws, r, "Frame ID overlap", f"{fid_start:,} → {fid_end:,}"); r += 1
    else:
        kv_row(ws, r, "Frame ID overlap", "NONE"); r += 1
        ws.cell(row=r-1, column=2).font = Font(name='Consolas', size=9, color='CC0000')

    # Aligned overlap
    al_a_s = info['fid_a_range'][0] - info['offset_a']
    al_a_e = info['fid_a_range'][1] - info['offset_a']
    al_b_s = info['fid_b_range'][0] - info['offset_b']
    al_b_e = info['fid_b_range'][1] - info['offset_b']
    al_start = max(al_a_s, al_b_s)
    al_end = min(al_a_e, al_b_e)
    if al_start <= al_end:
        al_dur = (al_end - al_start) * info['sync_step_a'] * 10e-9
        kv_row(ws, r, "Aligned overlap", f"{al_start:,} → {al_end:,}", "",
               f"= {al_dur:.2f} s"); r += 1
    else:
        kv_row(ws, r, "Aligned overlap", "NONE"); r += 1
    r += 1

    if info['offset_a_constant'] and info['offset_b_constant']:
        section_row(ws, r, "KEY FINDING", 4); r += 1
        epoch_diff = info['offset_b'] - info['offset_a']
        epoch_s = epoch_diff * info['sync_step_a'] * 10e-9
        kv_row(ws, r, "Both offsets constant?", "YES", "",
               "SuperAlice clock sync confirmed — zero drift"); r += 1
        ws.cell(row=r-1, column=2).font = Font(name='Consolas', size=9, color='006600', bold=True)
        kv_row(ws, r, "Sensor B leads A by", f"{epoch_diff:,}", "frames",
               f"= {epoch_s:.1f} s (different power-on or RESET times)"); r += 1
        kv_row(ws, r, "Alignment formula A", f"aligned = frame_id - {info['offset_a']:,}"); r += 1
        kv_row(ws, r, "Alignment formula B", f"aligned = frame_id - {info['offset_b']:,}"); r += 1

    # ══════════════════════════════════════════════════════════════════
    # Sheet 2: Matching Results
    # ══════════════════════════════════════════════════════════════════
    from match_frames import match_sorted, detect_sync_step

    ws2 = wb.create_sheet("Matching Results")
    ws2.column_dimensions['A'].width = 28
    ws2.column_dimensions['B'].width = 20
    ws2.column_dimensions['C'].width = 20
    ws2.column_dimensions['D'].width = 20
    ws2.column_dimensions['E'].width = 30

    ts_a = data_a['timestamps']
    ts_b = data_b['timestamps']
    fid_a = data_a['frame_ids'].astype(np.int64)
    fid_b = data_b['frame_ids'].astype(np.int64)

    r = 1
    for method_name, keys_a, keys_b, label in [
        ("TIMESTAMP MATCHING", ts_a, ts_b, "Exact timestamp equality"),
        ("FRAME ID MATCHING", fid_a, fid_b, "Exact frame ID equality"),
        ("ALIGNED MATCHING",
         fid_a - info['offset_a'], fid_b - info['offset_b'],
         f"frame_id - offset (A:{info['offset_a']:+,}, B:{info['offset_b']:+,})"),
    ]:
        section_row(ws2, r, method_name, 5); r += 1
        kv_row(ws2, r, "Strategy", label); r += 1

        idx_a, idx_b = match_sorted(keys_a, keys_b)
        matched = len(idx_a)

        kv_row(ws2, r, "Matched pairs", f"{matched:,}"); r += 1
        kv_row(ws2, r, "Unmatched on A", f"{len(keys_a) - matched:,}"); r += 1
        kv_row(ws2, r, "Unmatched on B", f"{len(keys_b) - matched:,}"); r += 1
        if len(keys_a) > 0:
            kv_row(ws2, r, "Match rate (A)", f"{matched/len(keys_a):.2%}"); r += 1
        if len(keys_b) > 0:
            kv_row(ws2, r, "Match rate (B)", f"{matched/len(keys_b):.2%}"); r += 1

        # Cross-check
        if matched > 0 and method_name != "TIMESTAMP MATCHING":
            ts_deltas = ts_a[idx_a].astype(np.int64) - ts_b[idx_b].astype(np.int64)
            kv_row(ws2, r, "TS delta mean", f"{np.mean(ts_deltas):+,.0f}", "ticks"); r += 1
            kv_row(ws2, r, "TS delta std", f"{np.std(ts_deltas):,.0f}", "ticks"); r += 1
            kv_row(ws2, r, "TS delta range",
                   f"[{np.min(ts_deltas):+,} → {np.max(ts_deltas):+,}]", "ticks"); r += 1
            if np.std(ts_deltas) == 0:
                kv_row(ws2, r, "Cross-check", "PERFECT — identical timestamps"); r += 1
                ws2.cell(row=r-1, column=2).font = Font(name='Consolas', size=9, color='006600', bold=True)
            elif np.std(ts_deltas) < 5000:
                kv_row(ws2, r, "Cross-check", "GOOD — timestamps within a few SYNC cycles"); r += 1
                ws2.cell(row=r-1, column=2).font = Font(name='Consolas', size=9, color='006600')
            else:
                kv_row(ws2, r, "Cross-check", "UNRELIABLE — large timestamp spread (RESET artifacts)"); r += 1
                ws2.cell(row=r-1, column=2).font = Font(name='Consolas', size=9, color='CC0000', bold=True)
        r += 1

    # ══════════════════════════════════════════════════════════════════
    # Sheet 3: Sensor A sample data (first 1000 frames, unique)
    # ══════════════════════════════════════════════════════════════════
    for sensor_label, data, offset in [("Sensor A Data", data_a, info['offset_a']),
                                        ("Sensor B Data", data_b, info['offset_b'])]:
        ws3 = wb.create_sheet(sensor_label)
        cols = ['frame_id', 'timestamp', 'time_s', 'sync_cycle', 'aligned_frame',
                'ts_step', 'photon_count']
        for ci, col in enumerate(cols, 1):
            c = ws3.cell(row=1, column=ci, value=col)
            c.font = hdr_font; c.fill = hdr_fill; c.alignment = wrap; c.border = border

        ts = data['timestamps']
        fids = data['frame_ids']
        pc = data['pixel_counts']
        sync_step = info['sync_step_a']

        # Deduplicate to unique frames (take first occurrence)
        _, unique_idx = np.unique(fids, return_index=True)
        unique_idx = np.sort(unique_idx)
        limit = min(2000, len(unique_idx))

        for i in range(limit):
            idx = unique_idx[i]
            fid = int(fids[idx])
            t = int(ts[idx])
            sc = t // sync_step
            aligned = fid - offset
            step = int(ts[idx] - ts[unique_idx[i-1]]) if i > 0 else 0
            pcount = int(pc[idx])

            row_data = [fid, t, round(t * 10e-9, 6), sc, aligned, step, pcount]
            for ci, val in enumerate(row_data, 1):
                c = ws3.cell(row=i+2, column=ci, value=val)
                c.font = mono; c.alignment = center; c.border = border

        for ci, w in enumerate([14, 20, 14, 14, 14, 12, 12], 1):
            ws3.column_dimensions[get_column_letter(ci)].width = w
        ws3.freeze_panes = 'A2'

    wb.save(out_path)


# ═══════════════════════════════════════════════════════════════════════════════
# ANALYZE command
# ═══════════════════════════════════════════════════════════════════════════════

def cmd_analyze(args):
    """Full coincidence analysis pipeline with optional GUI."""
    dir_a = browse_or_arg(args.dir_a, "Sensor A") if args.browse or not args.dir_a else args.dir_a
    dir_b = browse_or_arg(args.dir_b, "Sensor B") if args.browse or not args.dir_b else args.dir_b

    sys.argv = ['analysis_offline', '--dir-a', dir_a, '--dir-b', dir_b]
    if args.max_files:
        sys.argv += ['--max-files', str(args.max_files)]
    if args.pixel_a:
        sys.argv += ['--pixel-a', args.pixel_a]
    if args.pixel_b:
        sys.argv += ['--pixel-b', args.pixel_b]
    if args.no_gui:
        sys.argv += ['--no-gui']

    from analysis_offline import main
    sys.exit(main())


# ═══════════════════════════════════════════════════════════════════════════════
# GUI command
# ═══════════════════════════════════════════════════════════════════════════════

def cmd_gui(args):
    """Launch the GUI application."""
    from config import SystemConfig

    config = SystemConfig()
    if args.board_a:
        config.board_a_serial = args.board_a
    if args.board_b:
        config.board_b_serial = args.board_b
    if args.bitfile:
        config.bitfile_path = args.bitfile
    if args.config:
        config = SystemConfig.load(args.config)

    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
                        datefmt='%H:%M:%S')

    from main import run_gui
    sys.exit(run_gui(config, mock=not args.hardware))


# ═══════════════════════════════════════════════════════════════════════════════
# DIAG command
# ═══════════════════════════════════════════════════════════════════════════════

def cmd_diag(args):
    """FPGA register diagnostics (SuperAlice or SuperEllen)."""
    print("FPGA Diagnostics")
    print("Use the GUI (superellen gui --hardware) and go to the Sync Monitor tab.")
    print("The diagnostics panel has: Dump Registers, Scan Triggers, Diagnostic Acquisition.")


# ═══════════════════════════════════════════════════════════════════════════════
# Main parser
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        prog='superellen',
        description='SuperEllen CPI — Unified Analysis Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # ── inspect ──
    p_ins = subparsers.add_parser('inspect', help='Decode and inspect .bin files')
    p_ins.add_argument('--browse', action='store_true', help='Open directory picker')
    p_ins.add_argument('--dir', type=str, help='Single sensor directory')
    p_ins.add_argument('--sensor-a', type=str, help='Sensor A directory (cross-sensor)')
    p_ins.add_argument('--sensor-b', type=str, help='Sensor B directory (cross-sensor)')
    p_ins.add_argument('--per-file', action='store_true', help='Process each .bin individually')
    p_ins.add_argument('--subset', type=int, default=100000)
    p_ins.add_argument('--max-files', type=int, default=None)
    p_ins.set_defaults(func=cmd_inspect)

    # ── match ──
    p_mat = subparsers.add_parser('match', help='Cross-sensor frame matching & alignment')
    p_mat.add_argument('--browse', action='store_true', help='Open directory picker')
    p_mat.add_argument('--sensor-a', type=str, help='Sensor A directory')
    p_mat.add_argument('--sensor-b', type=str, help='Sensor B directory')
    p_mat.add_argument('--match', choices=['timestamp', 'frameid', 'aligned', 'all'],
                       default='all')
    p_mat.add_argument('--diagnose', action='store_true', help='Diagnostics only, no matching')
    p_mat.add_argument('--max-files', type=int, default=None)
    p_mat.add_argument('--xlsx', action='store_true', help='Export results to .xlsx')
    p_mat.add_argument('--xlsx-path', type=str, default=None, help='Custom xlsx output path')
    p_mat.set_defaults(func=cmd_match)

    # ── analyze ──
    p_ana = subparsers.add_parser('analyze', help='Full coincidence analysis pipeline')
    p_ana.add_argument('--browse', action='store_true', help='Open directory picker')
    p_ana.add_argument('--dir-a', type=str, help='Sensor A directory')
    p_ana.add_argument('--dir-b', type=str, help='Sensor B directory')
    p_ana.add_argument('--max-files', type=int, default=None)
    p_ana.add_argument('--pixel-a', type=str, default='12,22')
    p_ana.add_argument('--pixel-b', type=str, default='14,18')
    p_ana.add_argument('--no-gui', action='store_true')
    p_ana.set_defaults(func=cmd_analyze)

    # ── gui ──
    p_gui = subparsers.add_parser('gui', help='Launch the GUI')
    p_gui.add_argument('--mock', action='store_true', default=True)
    p_gui.add_argument('--hardware', action='store_true')
    p_gui.add_argument('--board-a', type=str, default='')
    p_gui.add_argument('--board-b', type=str, default='')
    p_gui.add_argument('--bitfile', type=str, default='')
    p_gui.add_argument('--config', type=str, default='')
    p_gui.set_defaults(func=cmd_gui)

    # ── diag ──
    p_diag = subparsers.add_parser('diag', help='FPGA register diagnostics')
    p_diag.set_defaults(func=cmd_diag)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return 1

    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())

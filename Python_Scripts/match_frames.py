#!/usr/bin/env python3
"""
SuperEllen Cross-Sensor Frame Matcher
========================================
Matches frames between two sensors using EITHER timestamps or frame IDs.

Supports three matching strategies:
  1. timestamp  — match on exact timestamp equality (default, requires same RESET epoch)
  2. frameid    — match on exact frame ID equality (requires same power-on epoch)
  3. aligned    — compute per-sensor offset (frame_id - timestamp/sync_step),
                  subtract it, and match on the aligned frame index.
                  This works even when timestamps and frame IDs don't directly
                  overlap, as long as both sensors share the same SuperAlice clock.

Usage:
    # Timestamp matching (classic)
    python match_frames.py --sensor-a sensor_1 --sensor-b sensor_2

    # Frame ID matching
    python match_frames.py --sensor-a sensor_1 --sensor-b sensor_2 --match frameid

    # Aligned matching (auto-corrects epoch offsets)
    python match_frames.py --sensor-a sensor_1 --sensor-b sensor_2 --match aligned

    # Show detailed alignment diagnostics without matching
    python match_frames.py --sensor-a sensor_1 --sensor-b sensor_2 --diagnose
"""

import argparse
import struct
import sys
import time
from pathlib import Path

import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
# Binary parser (same as decode_bin.py)
# ═══════════════════════════════════════════════════════════════════════════════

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


def detect_sync_step(timestamps):
    if len(timestamps) < 2:
        return 2000
    diffs = np.diff(timestamps.astype(np.int64))
    pos = diffs[diffs > 0]
    if len(pos) == 0:
        return 2000
    unique, counts = np.unique(pos, return_counts=True)
    return int(unique[counts.argmax()])


# ═══════════════════════════════════════════════════════════════════════════════
# Alignment diagnostics
# ═══════════════════════════════════════════════════════════════════════════════

def compute_alignment(data_a, data_b):
    """
    Compute the epoch offset for each sensor and check alignment.
    Returns (sync_step, offset_a, offset_b, info_dict).
    """
    ts_a = data_a['timestamps']
    ts_b = data_b['timestamps']
    fid_a = data_a['frame_ids'].astype(np.int64)
    fid_b = data_b['frame_ids'].astype(np.int64)

    sync_step = detect_sync_step(ts_a)
    sync_step_b = detect_sync_step(ts_b)

    # sync_cycle = timestamp / sync_step (frame index relative to timestamp RESET)
    sc_a = (ts_a / sync_step).astype(np.int64)
    sc_b = (ts_b / sync_step_b).astype(np.int64)

    # offset = frame_id - sync_cycle (constant if clock is shared)
    off_a = fid_a - sc_a
    off_b = fid_b - sc_b

    # Check constancy
    off_a_unique = np.unique(off_a)
    off_b_unique = np.unique(off_b)

    info = {
        'sync_step_a': sync_step,
        'sync_step_b': sync_step_b,
        'offset_a_values': off_a_unique,
        'offset_b_values': off_b_unique,
        'offset_a_constant': len(off_a_unique) == 1,
        'offset_b_constant': len(off_b_unique) == 1,
        'offset_a': int(off_a_unique[0]) if len(off_a_unique) == 1 else int(np.median(off_a)),
        'offset_b': int(off_b_unique[0]) if len(off_b_unique) == 1 else int(np.median(off_b)),
        'fid_a_range': (int(fid_a[0]), int(fid_a[-1])),
        'fid_b_range': (int(fid_b[0]), int(fid_b[-1])),
        'ts_a_range': (int(ts_a[0]), int(ts_a[-1])),
        'ts_b_range': (int(ts_b[0]), int(ts_b[-1])),
        'sc_a_range': (int(sc_a[0]), int(sc_a[-1])),
        'sc_b_range': (int(sc_b[0]), int(sc_b[-1])),
        'n_frames_a': len(ts_a),
        'n_frames_b': len(ts_b),
    }

    return sync_step, info['offset_a'], info['offset_b'], info


def print_alignment_report(info):
    print(f"\n{'='*70}")
    print(f"  ALIGNMENT DIAGNOSTICS")
    print(f"{'='*70}")

    print(f"\n  Sensor A: {info['n_frames_a']:,} frames")
    print(f"    Frame IDs:    {info['fid_a_range'][0]:>14,} → {info['fid_a_range'][1]:>14,}")
    print(f"    Timestamps:   {info['ts_a_range'][0]:>14,} → {info['ts_a_range'][1]:>14,}  "
          f"({info['ts_a_range'][0]*10e-9:.2f}s → {info['ts_a_range'][1]*10e-9:.2f}s)")
    print(f"    Sync cycles:  {info['sc_a_range'][0]:>14,} → {info['sc_a_range'][1]:>14,}")
    print(f"    SYNC step:    {info['sync_step_a']:,} ticks ({info['sync_step_a']*10/1000:.0f} us)")
    print(f"    FID-SC offset: {info['offset_a']:+,}  "
          f"({'CONSTANT' if info['offset_a_constant'] else 'VARIABLE !!!'})")

    print(f"\n  Sensor B: {info['n_frames_b']:,} frames")
    print(f"    Frame IDs:    {info['fid_b_range'][0]:>14,} → {info['fid_b_range'][1]:>14,}")
    print(f"    Timestamps:   {info['ts_b_range'][0]:>14,} → {info['ts_b_range'][1]:>14,}  "
          f"({info['ts_b_range'][0]*10e-9:.2f}s → {info['ts_b_range'][1]*10e-9:.2f}s)")
    print(f"    Sync cycles:  {info['sc_b_range'][0]:>14,} → {info['sc_b_range'][1]:>14,}")
    print(f"    SYNC step:    {info['sync_step_b']:,} ticks ({info['sync_step_b']*10/1000:.0f} us)")
    print(f"    FID-SC offset: {info['offset_b']:+,}  "
          f"({'CONSTANT' if info['offset_b_constant'] else 'VARIABLE !!!'})")

    # Overlap analysis for each matching strategy
    print(f"\n  {'─'*60}")
    print(f"  OVERLAP ANALYSIS")
    print(f"  {'─'*60}")

    # Timestamp overlap
    ts_start = max(info['ts_a_range'][0], info['ts_b_range'][0])
    ts_end = min(info['ts_a_range'][1], info['ts_b_range'][1])
    if ts_start <= ts_end:
        ts_dur = (ts_end - ts_start) * 10e-9
        print(f"\n  Timestamp overlap: {ts_start:,} → {ts_end:,} ({ts_dur:.2f}s)")
        print(f"    → timestamp matching WILL work on this overlap region")
    else:
        gap = (ts_start - ts_end) * 10e-9
        print(f"\n  Timestamp overlap: NONE (gap = {gap:.2f}s)")
        print(f"    → timestamp matching WILL NOT work on these files")

    # Frame ID overlap
    fid_start = max(info['fid_a_range'][0], info['fid_b_range'][0])
    fid_end = min(info['fid_a_range'][1], info['fid_b_range'][1])
    if fid_start <= fid_end:
        print(f"\n  Frame ID overlap: {fid_start:,} → {fid_end:,}")
        print(f"    → frame ID matching WILL work on this overlap region")
    else:
        print(f"\n  Frame ID overlap: NONE (gap = {fid_start - fid_end:,} frames)")
        print(f"    → frame ID matching WILL NOT work on these files")

    # Aligned overlap (sync_cycle = frame_id - offset)
    aligned_a_start = info['fid_a_range'][0] - info['offset_a']
    aligned_a_end = info['fid_a_range'][1] - info['offset_a']
    aligned_b_start = info['fid_b_range'][0] - info['offset_b']
    aligned_b_end = info['fid_b_range'][1] - info['offset_b']
    al_start = max(aligned_a_start, aligned_b_start)
    al_end = min(aligned_a_end, aligned_b_end)
    if al_start <= al_end:
        al_dur = (al_end - al_start) * info['sync_step_a'] * 10e-9
        print(f"\n  Aligned overlap:  {al_start:,} → {al_end:,} ({al_dur:.2f}s)")
        print(f"    → aligned matching WILL work (= same as timestamp matching)")
    else:
        gap_frames = al_start - al_end
        gap_s = gap_frames * info['sync_step_a'] * 10e-9
        print(f"\n  Aligned overlap:  NONE (gap = {gap_frames:,} frames = {gap_s:.2f}s)")
        print(f"    → aligned matching WILL NOT work on these files")
        print(f"    → you need .bin files that cover the SAME time window")

    # Key insight
    if info['offset_a_constant'] and info['offset_b_constant']:
        epoch_diff = info['offset_b'] - info['offset_a']
        epoch_diff_s = epoch_diff * info['sync_step_a'] * 10e-9
        print(f"\n  {'─'*60}")
        print(f"  KEY FINDING: Both offsets are perfectly constant (zero drift).")
        print(f"  The SuperAlice clock IS synchronising both sensors correctly.")
        print(f"  Sensor B's frame counter leads Sensor A by {epoch_diff:,} frames")
        print(f"  ({epoch_diff_s:.1f}s), meaning Sensor B was powered on {epoch_diff_s:.1f}s")
        print(f"  before Sensor A, OR they received RESET at different times.")
        print(f"\n  To match frames, use: aligned_frame = frame_id - offset")
        print(f"    Sensor A: aligned = frame_id - {info['offset_a']:,}")
        print(f"    Sensor B: aligned = frame_id - {info['offset_b']:,}")
        print(f"  These aligned values correspond to sync_cycle = timestamp / {info['sync_step_a']}.")


# ═══════════════════════════════════════════════════════════════════════════════
# Matching engines
# ═══════════════════════════════════════════════════════════════════════════════

def match_sorted(keys_a, keys_b):
    """Merge-sort match on sorted integer keys. Returns (idx_a, idx_b) arrays."""
    idx_a, idx_b = [], []
    i, j = 0, 0
    while i < len(keys_a) and j < len(keys_b):
        if keys_a[i] == keys_b[j]:
            idx_a.append(i)
            idx_b.append(j)
            i += 1
            j += 1
        elif keys_a[i] < keys_b[j]:
            i += 1
        else:
            j += 1
    return np.array(idx_a, dtype=np.int64), np.array(idx_b, dtype=np.int64)


def run_matching(data_a, data_b, method='timestamp'):
    """
    Match frames between sensors.
    method: 'timestamp', 'frameid', or 'aligned'
    Returns (matched_count, total_a, total_b, elapsed_s)
    """
    ts_a = data_a['timestamps']
    ts_b = data_b['timestamps']
    fid_a = data_a['frame_ids'].astype(np.int64)
    fid_b = data_b['frame_ids'].astype(np.int64)

    if method == 'timestamp':
        keys_a = ts_a
        keys_b = ts_b
        label = "timestamp"
    elif method == 'frameid':
        keys_a = fid_a
        keys_b = fid_b
        label = "frame ID"
    elif method == 'aligned':
        sync_step = detect_sync_step(ts_a)
        sc_a = (ts_a / sync_step).astype(np.int64)
        sc_b = (ts_b / sync_step).astype(np.int64)
        off_a = int(np.median(fid_a - sc_a))
        off_b = int(np.median(fid_b - sc_b))
        keys_a = fid_a - off_a  # = sync_cycle
        keys_b = fid_b - off_b  # = sync_cycle
        label = f"aligned (offset_a={off_a:+,}, offset_b={off_b:+,})"
    else:
        raise ValueError(f"Unknown method: {method}")

    print(f"\n  Matching on: {label}")
    print(f"    Sensor A keys: {keys_a[0]:,} → {keys_a[-1]:,} ({len(keys_a):,} frames)")
    print(f"    Sensor B keys: {keys_b[0]:,} → {keys_b[-1]:,} ({len(keys_b):,} frames)")

    t0 = time.time()
    idx_a, idx_b = match_sorted(keys_a, keys_b)
    elapsed = time.time() - t0

    matched = len(idx_a)
    print(f"\n    Matched pairs:   {matched:>12,}")
    print(f"    Unmatched on A:  {len(keys_a) - matched:>12,}")
    print(f"    Unmatched on B:  {len(keys_b) - matched:>12,}")
    if len(keys_a) > 0:
        print(f"    Match rate (A):  {matched / len(keys_a):>11.2%}")
    if len(keys_b) > 0:
        print(f"    Match rate (B):  {matched / len(keys_b):>11.2%}")
    print(f"    Time:            {elapsed:.2f}s")

    if matched > 0 and method != 'timestamp':
        # Cross-check: do the matched frames have similar timestamps?
        ts_matched_a = ts_a[idx_a]
        ts_matched_b = ts_b[idx_b]
        ts_deltas = ts_matched_a.astype(np.int64) - ts_matched_b.astype(np.int64)
        print(f"\n    Timestamp cross-check on matched pairs:")
        print(f"      TS delta mean:   {np.mean(ts_deltas):>+,.0f} ticks ({np.mean(ts_deltas)*10e-9:+.6f}s)")
        print(f"      TS delta std:    {np.std(ts_deltas):>,.0f} ticks")
        print(f"      TS delta range:  [{np.min(ts_deltas):+,} → {np.max(ts_deltas):+,}]")
        if np.std(ts_deltas) == 0:
            print(f"      → PERFECT: all matched frames have identical timestamps")
        elif np.std(ts_deltas) < 10:
            print(f"      → Excellent: timestamps match within {np.std(ts_deltas):.0f} ticks")
    
    return matched, len(keys_a), len(keys_b), elapsed


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Match frames between two SuperEllen sensors',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--sensor-a', required=True, help='Sensor A directory or .bin file')
    parser.add_argument('--sensor-b', required=True, help='Sensor B directory or .bin file')
    parser.add_argument('--match', choices=['timestamp', 'frameid', 'aligned', 'all'],
                        default='all', help='Matching strategy (default: try all three)')
    parser.add_argument('--diagnose', action='store_true',
                        help='Print alignment diagnostics only, no matching')
    parser.add_argument('--max-files', type=int, default=None,
                        help='Limit number of .bin files per sensor')
    args = parser.parse_args()

    # Load data
    for label, path in [('Sensor A', args.sensor_a), ('Sensor B', args.sensor_b)]:
        print(f"Loading {label} from {path}")
    
    pa, pb = Path(args.sensor_a), Path(args.sensor_b)
    data_a = parse_dir(str(pa), args.max_files) if pa.is_dir() else parse_bin_file(str(pa))
    data_b = parse_dir(str(pb), args.max_files) if pb.is_dir() else parse_bin_file(str(pb))

    # Alignment diagnostics (always)
    sync_step, off_a, off_b, info = compute_alignment(data_a, data_b)
    print_alignment_report(info)

    if args.diagnose:
        return 0

    # Matching
    print(f"\n{'='*70}")
    print(f"  FRAME MATCHING")
    print(f"{'='*70}")

    methods = ['timestamp', 'frameid', 'aligned'] if args.match == 'all' else [args.match]
    for method in methods:
        run_matching(data_a, data_b, method)

    print(f"\n{'='*70}")
    print(f"  DONE")
    print(f"{'='*70}")
    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""
Usage:
    python superellen_live_diag.py
    python superellen_live_diag.py --serial 2417001BCN
    python superellen_live_diag.py --serial 2417001BCN --duration 10
    python superellen_live_diag.py --scan-triggers   # probe all trigger bits
    python superellen_live_diag.py --dump-all         # full register dump while acquiring
"""

import argparse
import sys
import time

# ═══════════════════════════════════════════════════════════════════════════════
# Register map (guessed from Opal Kelly conventions — to be verified)
# ═══════════════════════════════════════════════════════════════════════════════

# WireOut (read) addresses — standard Opal Kelly range
WIREOUT_STATUS = 0x20  # Status register (we saw 0xF0F00018 when idle)
WIREOUT_FRAME_ID = 0x21  # Frame counter
WIREOUT_TS_LO = 0x22  # Timestamp low 32 bits
WIREOUT_TS_HI = 0x23  # Timestamp high 32 bits
WIREOUT_DATA_RATE = 0x24  # Data throughput
WIREOUT_FIFO = 0x25  # FIFO status

# TriggerIn (write) — standard convention is 0x40
TRIGIN_ADDR = 0x40

# Common trigger bit assignments (to be discovered)
TRIG_START = 0  # bit 0 = start acquisition
TRIG_STOP = 1  # bit 1 = stop acquisition
TRIG_RESET = 2  # bit 2 = reset counters


def read_all_wireouts(dev):
    """Read all 32 WireOut registers."""
    dev.UpdateWireOuts()
    return {addr: dev.GetWireOutValue(addr) for addr in range(0x20, 0x40)}


def read_key_registers(dev):
    """Read the important registers and return as dict."""
    dev.UpdateWireOuts()
    status = dev.GetWireOutValue(WIREOUT_STATUS)
    frame_id = dev.GetWireOutValue(WIREOUT_FRAME_ID)
    ts_lo = dev.GetWireOutValue(WIREOUT_TS_LO)
    ts_hi = dev.GetWireOutValue(WIREOUT_TS_HI)
    ts_64 = (ts_hi << 32) | ts_lo
    data_rate = dev.GetWireOutValue(WIREOUT_DATA_RATE)
    fifo = dev.GetWireOutValue(WIREOUT_FIFO)
    return {
        "status": status,
        "frame_id": frame_id,
        "ts_64": ts_64,
        "ts_lo": ts_lo,
        "ts_hi": ts_hi,
        "data_rate": data_rate,
        "fifo": fifo,
    }


def print_registers(t, regs, prev_regs=None):
    """Print one line of register values."""
    delta_ts = regs["ts_64"] - prev_regs["ts_64"] if prev_regs else 0
    delta_fid = regs["frame_id"] - prev_regs["frame_id"] if prev_regs else 0

    print(
        f"  {t:>7.1f}s  "
        f"0x{regs['status']:08X}  "
        f"{regs['frame_id']:>10,}  "
        f"{regs['ts_64']:>20,}  "
        f"{delta_ts:>+12,}  "
        f"{delta_fid:>+8,}  "
        f"0x{regs['data_rate']:04X}  "
        f"0x{regs['fifo']:04X}"
    )


def print_header():
    print(
        f"  {'Time':>7}  "
        f"{'Status':>10}  "
        f"{'FrameID':>10}  "
        f"{'Timestamp(64b)':>20}  "
        f"{'dTS':>12}  "
        f"{'dFrmID':>8}  "
        f"{'DRate':>6}  "
        f"{'FIFO':>6}"
    )
    print(
        f"  {'─' * 7}  "
        f"{'─' * 10}  "
        f"{'─' * 10}  "
        f"{'─' * 20}  "
        f"{'─' * 12}  "
        f"{'─' * 8}  "
        f"{'─' * 6}  "
        f"{'─' * 6}"
    )


def scan_triggers(dev):
    """
    Try each trigger bit on address 0x40 and 0x41,
    checking if any register changes afterward.
    This discovers which trigger bits do what.
    """
    print(f"\n{'=' * 70}")
    print(f"  TRIGGER SCAN")
    print(f"  Testing each TriggerIn bit to find START/STOP/RESET")
    print(f"{'=' * 70}")

    # Baseline
    baseline = read_all_wireouts(dev)
    print(f"\n  Baseline status (0x20): 0x{baseline[0x20]:08X}")
    print(f"  Baseline TS:            {(baseline[0x23] << 32) | baseline[0x22]:,}")

    for addr in [0x40, 0x41, 0x42]:
        for bit in range(16):
            # Read before
            before = read_all_wireouts(dev)

            # Fire trigger
            mask = 1 << bit
            dev.ActivateTriggerIn(addr, bit)
            time.sleep(0.1)  # let firmware react

            # Read after
            after = read_all_wireouts(dev)

            # Check what changed
            changes = []
            for a in range(0x20, 0x40):
                if before[a] != after[a]:
                    changes.append(f"0x{a:02X}: 0x{before[a]:08X} -> 0x{after[a]:08X}")

            if changes:
                print(f"\n  >>> TriggerIn(0x{addr:02X}, bit {bit}) CAUSED CHANGES:")
                for c in changes:
                    print(f"      {c}")

                # Check if timestamp started incrementing
                time.sleep(0.2)
                dev.UpdateWireOuts()
                ts_now = (dev.GetWireOutValue(0x23) << 32) | dev.GetWireOutValue(0x22)
                ts_before = (after[0x23] << 32) | after[0x22]
                if ts_now != ts_before:
                    print(
                        f"      *** TIMESTAMP IS INCREMENTING: {ts_before:,} -> {ts_now:,}"
                    )
                    print(f"      *** THIS IS LIKELY THE START TRIGGER")

                    # Try to stop it by firing bit+1 on same address
                    print(
                        f"      Attempting stop with TriggerIn(0x{addr:02X}, bit {bit + 1})..."
                    )
                    dev.ActivateTriggerIn(addr, min(bit + 1, 15))
                    time.sleep(0.1)
                    dev.UpdateWireOuts()
                    ts_after_stop = (
                        dev.GetWireOutValue(0x23) << 32
                    ) | dev.GetWireOutValue(0x22)
                    time.sleep(0.2)
                    dev.UpdateWireOuts()
                    ts_check = (dev.GetWireOutValue(0x23) << 32) | dev.GetWireOutValue(
                        0x22
                    )
                    if ts_check == ts_after_stop:
                        print(f"      *** STOP CONFIRMED on bit {bit + 1}")
                    else:
                        print(
                            f"      *** bit {bit + 1} did NOT stop. Counter still running."
                        )
                        print(
                            f"          You may need to power cycle or find the correct stop bit."
                        )
            else:
                # Only print non-changes at high verbosity
                pass

    print(f"\n  Scan complete.")


def dump_all_registers(dev, duration=5.0, interval=0.5):
    """Dump ALL 32 WireOut registers periodically."""
    print(f"\n{'=' * 70}")
    print(f"  FULL REGISTER DUMP (every {interval}s for {duration}s)")
    print(f"{'=' * 70}")

    t0 = time.time()
    while time.time() - t0 < duration:
        elapsed = time.time() - t0
        regs = read_all_wireouts(dev)

        print(f"\n  --- t = {elapsed:.1f}s ---")
        for addr in range(0x20, 0x40):
            val = regs[addr]
            marker = " <<<" if val != 0 else ""
            print(f"    0x{addr:02X} = 0x{val:08X}  ({val:>12,}){marker}")

        time.sleep(interval)


def live_monitor(dev, duration=30.0, interval=0.25):
    """Monitor key registers at high speed."""
    print(f"\n{'=' * 70}")
    print(f"  LIVE REGISTER MONITOR ({duration}s at {1 / interval:.0f} Hz)")
    print(f"{'=' * 70}")

    print_header()
    t0 = time.time()
    prev = None

    try:
        while time.time() - t0 < duration:
            elapsed = time.time() - t0
            regs = read_key_registers(dev)
            print_registers(elapsed, regs, prev)
            prev = regs
            time.sleep(interval)
    except KeyboardInterrupt:
        print(f"\n  Stopped by user.")


def start_acquire_monitor_stop(dev, duration=10.0):
    """
    The main diagnostic sequence:
    1. Read baseline registers
    2. Send START trigger
    3. Monitor registers for <duration> seconds
    4. Send STOP trigger
    5. Read final registers
    """
    print(f"\n{'=' * 70}")
    print(f"  START -> MONITOR -> STOP SEQUENCE")
    print(f"{'=' * 70}")

    # Step 1: Baseline
    print(f"\n  Step 1: Reading baseline registers...")
    baseline = read_key_registers(dev)
    print(f"    Status:    0x{baseline['status']:08X}")
    print(f"    Frame ID:  {baseline['frame_id']:,}")
    print(f"    Timestamp: {baseline['ts_64']:,}")
    print(f"    FIFO:      0x{baseline['fifo']:04X}")

    # Step 2: Send START
    print(
        f"\n  Step 2: Sending START trigger (0x{TRIGIN_ADDR:02X}, bit {TRIG_START})..."
    )
    dev.ActivateTriggerIn(TRIGIN_ADDR, TRIG_START)
    time.sleep(0.05)

    # Check if anything changed
    post_start = read_key_registers(dev)
    status_changed = post_start["status"] != baseline["status"]
    ts_changed = post_start["ts_64"] != baseline["ts_64"]

    if status_changed:
        print(
            f"    Status changed: 0x{baseline['status']:08X} -> 0x{post_start['status']:08X}"
        )
    else:
        print(f"    Status unchanged: 0x{post_start['status']:08X}")

    if ts_changed:
        print(
            f"    Timestamp changed: {baseline['ts_64']:,} -> {post_start['ts_64']:,}"
        )
        print(f"    >>> Acquisition appears to have started!")
    else:
        print(f"    Timestamp still zero — trigger may not be the START bit.")
        print(f"    Try --scan-triggers to find the correct trigger.")

    # Step 3: Monitor
    print(f"\n  Step 3: Monitoring for {duration} seconds...")
    print_header()
    t0 = time.time()
    prev = None
    samples = []

    try:
        while time.time() - t0 < duration:
            elapsed = time.time() - t0
            regs = read_key_registers(dev)
            print_registers(elapsed, regs, prev)
            samples.append((elapsed, regs))
            prev = regs
            time.sleep(0.25)
    except KeyboardInterrupt:
        print(f"\n  Stopped early by user.")

    # Step 4: Send STOP
    print(f"\n  Step 4: Sending STOP trigger (0x{TRIGIN_ADDR:02X}, bit {TRIG_STOP})...")
    dev.ActivateTriggerIn(TRIGIN_ADDR, TRIG_STOP)
    time.sleep(0.1)

    post_stop = read_key_registers(dev)
    print(f"    Status after stop: 0x{post_stop['status']:08X}")
    print(f"    Timestamp:         {post_stop['ts_64']:,}")

    # Check if counter stopped
    time.sleep(0.2)
    check = read_key_registers(dev)
    if check["ts_64"] == post_stop["ts_64"]:
        print(f"    Counter stopped successfully.")
    else:
        print(
            f"    Counter still running ({check['ts_64']:,}). Trying bit 2 (RESET)..."
        )
        dev.ActivateTriggerIn(TRIGIN_ADDR, TRIG_RESET)
        time.sleep(0.1)
        check2 = read_key_registers(dev)
        print(
            f"    After RESET: TS = {check2['ts_64']:,}, Status = 0x{check2['status']:08X}"
        )

    # Step 5: Analysis
    if len(samples) >= 2:
        print(f"\n  {'=' * 70}")
        print(f"  ANALYSIS")
        print(f"  {'=' * 70}")

        ts_values = [s[1]["ts_64"] for s in samples]
        nonzero = [t for t in ts_values if t > 0]

        if len(nonzero) >= 2:
            deltas = [
                ts_values[i + 1] - ts_values[i]
                for i in range(len(ts_values) - 1)
                if ts_values[i + 1] > ts_values[i]
            ]

            if deltas:
                wall_time = samples[-1][0] - samples[0][0]
                total_ticks = ts_values[-1] - ts_values[0]

                if wall_time > 0 and total_ticks > 0:
                    ticks_per_sec = total_ticks / wall_time
                    print(
                        f"    Clock rate: {ticks_per_sec:,.0f} ticks/sec "
                        f"({ticks_per_sec / 1e6:.2f} MHz)"
                    )

                    if 95e6 < ticks_per_sec < 105e6:
                        print(f"    Consistent with 100 MHz clock")
                    elif 45e6 < ticks_per_sec < 55e6:
                        print(f"    Looks like 50 MHz — half expected rate!")

                # Look at frame ID progression
                fid_values = [s[1]["frame_id"] for s in samples]
                fid_nonzero = [f for f in fid_values if f > 0]
                if len(fid_nonzero) >= 2:
                    fid_rate = (fid_values[-1] - fid_values[0]) / wall_time
                    print(f"    Frame rate: {fid_rate:,.0f} frames/sec")

                    # Infer SYNC period from frame rate
                    if fid_rate > 0 and ticks_per_sec > 0:
                        sync_ticks = ticks_per_sec / fid_rate
                        sync_us = sync_ticks * 0.01
                        print(
                            f"    Implied SYNC period: {sync_ticks:,.0f} ticks "
                            f"({sync_us:.1f} us)"
                        )
                        if 900 < sync_ticks < 1100:
                            print(f"    >>> 10 us SYNC confirmed!")
                        elif 1800 < sync_ticks < 2200:
                            print(f"    >>> 20 us SYNC confirmed — this is the issue!")
        else:
            print(f"    Timestamp never incremented. START trigger may not be correct.")
            print(f"    Run: python superellen_live_diag.py --scan-triggers")


def main():
    parser = argparse.ArgumentParser(
        description="SuperEllen live register diagnostic — starts acquisition, "
        "monitors registers, stops acquisition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--serial", type=str, default="", help="Opal Kelly serial number"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Monitoring duration in seconds (default: 10)",
    )
    parser.add_argument(
        "--scan-triggers",
        action="store_true",
        help="Scan all trigger bits to discover START/STOP",
    )
    parser.add_argument(
        "--dump-all",
        action="store_true",
        help="Dump all 32 WireOut registers periodically",
    )
    parser.add_argument(
        "--monitor-only",
        action="store_true",
        help="Just monitor without sending any triggers",
    )
    parser.add_argument("--save", type=str, default=None, help="Save output to file")

    args = parser.parse_args()

    try:
        import ok
    except ImportError:
        print("ERROR: Opal Kelly FrontPanel SDK not installed.")
        return 1

    # Enumerate
    devices = ok.FrontPanelDevices()
    count = devices.GetCount()
    print(f"Found {count} Opal Kelly device(s)")
    for i in range(count):
        print(f"  Device {i}: serial={devices.GetSerial(i)}")

    if count == 0:
        print("No devices. Check USB.")
        return 1

    target = args.serial or devices.GetSerial(0)
    dev = ok.okCFrontPanel()
    ret = dev.OpenBySerial(target)
    if ret != ok.okCFrontPanel.NoError:
        print(f"Failed to open '{target}': error {ret}")
        return 1

    print(f"Opened: {target}")
    print(f"FrontPanel: {'enabled' if dev.IsFrontPanelEnabled() else 'NOT enabled'}")

    if not dev.IsFrontPanelEnabled():
        print("FrontPanel not enabled — cannot read/write registers.")
        dev.Close()
        return 1

    try:
        if args.scan_triggers:
            scan_triggers(dev)
        elif args.dump_all:
            # Start, dump, stop
            print("Sending START...")
            dev.ActivateTriggerIn(TRIGIN_ADDR, TRIG_START)
            time.sleep(0.1)
            dump_all_registers(dev, duration=args.duration)
            print("Sending STOP...")
            dev.ActivateTriggerIn(TRIGIN_ADDR, TRIG_STOP)
        elif args.monitor_only:
            live_monitor(dev, duration=args.duration)
        else:
            start_acquire_monitor_stop(dev, duration=args.duration)
    except KeyboardInterrupt:
        print(f"\nInterrupted — sending STOP trigger for safety...")
        dev.ActivateTriggerIn(TRIGIN_ADDR, TRIG_STOP)
        time.sleep(0.1)
    finally:
        dev.Close()
        print(f"Device closed.")

    return 0


if __name__ == "__main__":
    sys.exit(main())

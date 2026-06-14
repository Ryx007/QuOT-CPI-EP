#!/usr/bin/env python3
"""
SuperEllen Sensor Diagnostics Tool
===================================
Monitors and compares data acquisition metrics between two sensors
connected to the same or different PCs via USB/Serial interfaces.

Usage:
    python sensor_diagnostics.py --port1 COM3 --port2 COM4
    python sensor_diagnostics.py --port1 /dev/ttyUSB0 --port2 /dev/ttyUSB1
    python sensor_diagnostics.py --scan                  # Auto-detect ports
    python sensor_diagnostics.py --usb-info              # USB device diagnostics only
    python sensor_diagnostics.py --monitor-files DIR1 DIR2  # Monitor .bin file output rates

Requirements:
    pip install pyserial psutil
    (Optional) pip install pyusb   # For deeper USB diagnostics
"""

import argparse
import glob
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

try:
    import serial
    import serial.tools.list_ports

    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

try:
    import psutil

    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


# ──────────────────────────────────────────────────────────
#  1. USB / SERIAL PORT SCANNING AND INFORMATION
# ──────────────────────────────────────────────────────────


def scan_serial_ports():
    """List all available serial/USB-serial ports with detailed metadata."""
    if not HAS_SERIAL:
        print("[!] pyserial not installed. Run: pip install pyserial")
        return []

    ports = serial.tools.list_ports.comports()
    results = []

    for p in sorted(ports, key=lambda x: x.device):
        info = {
            "device": p.device,
            "name": p.name,
            "description": p.description,
            "hwid": p.hwid,
            "vid": f"0x{p.vid:04X}" if p.vid else None,
            "pid": f"0x{p.pid:04X}" if p.pid else None,
            "serial_number": p.serial_number,
            "manufacturer": p.manufacturer,
            "product": p.product,
            "interface": p.interface,
            "location": p.location,
        }
        results.append(info)
    return results


def print_port_scan(ports):
    """Pretty-print scanned port info."""
    if not ports:
        print("\n  No serial/USB-serial ports detected.")
        return

    print(f"\n  Found {len(ports)} serial port(s):\n")
    for i, p in enumerate(ports, 1):
        print(f"  ── Port {i} {'─' * 50}")
        print(f"  Device       : {p['device']}")
        print(f"  Description  : {p['description']}")
        print(f"  HWID         : {p['hwid']}")
        if p["vid"]:
            print(f"  VID:PID      : {p['vid']}:{p['pid']}")
        if p["manufacturer"]:
            print(f"  Manufacturer : {p['manufacturer']}")
        if p["product"]:
            print(f"  Product      : {p['product']}")
        if p["serial_number"]:
            print(f"  Serial #     : {p['serial_number']}")
        if p["location"]:
            print(f"  USB Location : {p['location']}")
        print()


def get_usb_tree_info():
    """Get USB bus topology to check if sensors are on the same hub/controller."""
    system = platform.system()
    info = {"system": system, "usb_devices": []}

    if system == "Linux":
        try:
            result = subprocess.run(
                ["lsusb", "-t"], capture_output=True, text=True, timeout=5
            )
            info["usb_tree"] = result.stdout
        except (FileNotFoundError, subprocess.TimeoutExpired):
            info["usb_tree"] = "lsusb not available"

        try:
            result = subprocess.run(
                ["lsusb", "-v"], capture_output=True, text=True, timeout=10
            )
            info["usb_verbose"] = result.stdout[:5000]
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    elif system == "Windows":
        try:
            result = subprocess.run(
                [
                    "powershell",
                    "-Command",
                    "Get-PnpDevice -Class USB | "
                    "Select-Object Status, Class, FriendlyName, InstanceId | "
                    "Format-Table -AutoSize",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            info["usb_devices_raw"] = result.stdout
        except (FileNotFoundError, subprocess.TimeoutExpired):
            info["usb_devices_raw"] = "PowerShell query failed"

        # Check USB controller bandwidth
        try:
            result = subprocess.run(
                [
                    "powershell",
                    "-Command",
                    "Get-PnpDevice -Class USBController | "
                    "Select-Object Status, FriendlyName, InstanceId | "
                    "Format-Table -AutoSize",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            info["usb_controllers"] = result.stdout
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    elif system == "Darwin":  # macOS
        try:
            result = subprocess.run(
                ["system_profiler", "SPUSBDataType"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            info["usb_tree"] = result.stdout[:5000]
        except (FileNotFoundError, subprocess.TimeoutExpired):
            info["usb_tree"] = "system_profiler not available"

    return info


# ──────────────────────────────────────────────────────────
#  2. SERIAL PORT CONNECTION DIAGNOSTICS
# ──────────────────────────────────────────────────────────


def get_port_connection_info(port_path, timeout=2):
    """
    Open a serial port and retrieve its configuration.
    Does NOT send commands to avoid interfering with LabView.
    """
    if not HAS_SERIAL:
        return {"error": "pyserial not installed"}

    info = {"port": port_path, "timestamp": datetime.now().isoformat()}

    try:
        # Try opening at common baud rates to detect the configured one
        # NOTE: This will fail if LabView already has the port open
        ser = serial.Serial()
        ser.port = port_path
        ser.timeout = timeout

        # Try to open (will fail if LabView has it locked)
        try:
            ser.open()
            info["status"] = "accessible"
            info["baud_rate"] = ser.baudrate
            info["byte_size"] = ser.bytesize
            info["parity"] = ser.parity
            info["stop_bits"] = ser.stopbits
            info["xonxoff"] = ser.xonxoff
            info["rtscts"] = ser.rtscts
            info["dsrdtr"] = ser.dsrdtr
            info["write_timeout"] = ser.write_timeout
            info["inter_byte_timeout"] = ser.inter_byte_timeout

            # Check control line states
            try:
                info["cts"] = ser.cts  # Clear To Send
                info["dsr"] = ser.dsr  # Data Set Ready
                info["ri"] = ser.ri  # Ring Indicator
                info["cd"] = ser.cd  # Carrier Detect
            except (serial.SerialException, OSError):
                info["control_lines"] = "not available"

            # Quick throughput test: read whatever is in the buffer
            info["bytes_in_waiting"] = ser.in_waiting
            info["bytes_out_waiting"] = ser.out_waiting

            ser.close()

        except serial.SerialException as e:
            error_msg = str(e)
            if "PermissionError" in error_msg or "Access is denied" in error_msg:
                info["status"] = "locked_by_another_process"
                info["note"] = (
                    "Port is in use (likely LabView). "
                    "This is expected during acquisition."
                )
            else:
                info["status"] = "error"
                info["error"] = error_msg

    except Exception as e:
        info["status"] = "error"
        info["error"] = str(e)

    return info


def check_port_owner(port_path):
    """Find which process is using a serial port."""
    if not HAS_PSUTIL:
        return {"note": "psutil not installed, cannot determine port owner"}

    system = platform.system()
    owners = []

    if system == "Windows":
        # On Windows, we check for LabView processes and their handles
        for proc in psutil.process_iter(["pid", "name", "cpu_percent", "memory_info"]):
            try:
                name = proc.info["name"].lower()
                if any(
                    kw in name for kw in ["labview", "lv", "ni", "visa", "serial"]
                ):
                    owners.append(
                        {
                            "pid": proc.info["pid"],
                            "name": proc.info["name"],
                            "cpu_percent": proc.info["cpu_percent"],
                            "memory_mb": round(
                                proc.info["memory_info"].rss / 1024 / 1024, 1
                            ),
                        }
                    )
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                pass

    elif system == "Linux":
        try:
            result = subprocess.run(
                ["fuser", port_path], capture_output=True, text=True, timeout=5
            )
            pids = result.stdout.strip().split()
            for pid_str in pids:
                try:
                    pid = int(pid_str.strip())
                    proc = psutil.Process(pid)
                    owners.append(
                        {
                            "pid": pid,
                            "name": proc.name(),
                            "cpu_percent": proc.cpu_percent(),
                            "memory_mb": round(
                                proc.memory_info().rss / 1024 / 1024, 1
                            ),
                        }
                    )
                except (psutil.AccessDenied, psutil.NoSuchProcess, ValueError):
                    pass
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    return {"port": port_path, "owner_processes": owners}


# ──────────────────────────────────────────────────────────
#  3. .BIN FILE OUTPUT RATE MONITOR
# ──────────────────────────────────────────────────────────


def monitor_bin_files(dir1, dir2, duration=60, poll_interval=1.0):
    """
    Monitor two directories for new .bin files and compare
    output rates in real-time. This is the most direct way
    to measure the effective acquisition rate.
    """
    print(f"\n{'=' * 70}")
    print(f"  .bin FILE OUTPUT RATE MONITOR")
    print(f"  Sensor 1 dir : {dir1}")
    print(f"  Sensor 2 dir : {dir2}")
    print(f"  Duration     : {duration}s (Ctrl+C to stop)")
    print(f"{'=' * 70}\n")

    def count_bins(directory):
        return len(glob.glob(os.path.join(directory, "*.bin")))

    def get_bin_sizes(directory):
        files = glob.glob(os.path.join(directory, "*.bin"))
        return {f: os.path.getsize(f) for f in files}

    def total_size(size_dict):
        return sum(size_dict.values())

    # Initial snapshot
    initial_1 = count_bins(dir1)
    initial_2 = count_bins(dir2)
    initial_sizes_1 = get_bin_sizes(dir1)
    initial_sizes_2 = get_bin_sizes(dir2)

    print(
        f"  {'Time':>6}  {'S1 Files':>9}  {'S2 Files':>9}  "
        f"{'D(S1-S2)':>9}  {'S1 Rate':>10}  {'S2 Rate':>10}  "
        f"{'S1 Bytes/s':>12}  {'S2 Bytes/s':>12}"
    )
    print(
        f"  {'_' * 6}  {'_' * 9}  {'_' * 9}  "
        f"{'_' * 9}  {'_' * 10}  {'_' * 10}  "
        f"{'_' * 12}  {'_' * 12}"
    )

    log_entries = []
    start_time = time.time()
    prev_count_1, prev_count_2 = initial_1, initial_2
    prev_sizes_1, prev_sizes_2 = initial_sizes_1, initial_sizes_2

    try:
        while True:
            time.sleep(poll_interval)
            elapsed = time.time() - start_time
            if elapsed > duration:
                break

            count_1 = count_bins(dir1)
            count_2 = count_bins(dir2)
            sizes_1 = get_bin_sizes(dir1)
            sizes_2 = get_bin_sizes(dir2)

            new_1 = count_1 - initial_1
            new_2 = count_2 - initial_2
            delta = new_1 - new_2

            # Files per second (rolling)
            rate_1 = new_1 / elapsed if elapsed > 0 else 0
            rate_2 = new_2 / elapsed if elapsed > 0 else 0

            # Bytes per second (instantaneous over last interval)
            bytes_1 = (
                (total_size(sizes_1) - total_size(prev_sizes_1)) / poll_interval
            )
            bytes_2 = (
                (total_size(sizes_2) - total_size(prev_sizes_2)) / poll_interval
            )

            entry = {
                "elapsed_s": round(elapsed, 1),
                "s1_total": new_1,
                "s2_total": new_2,
                "delta": delta,
                "s1_rate_fps": round(rate_1, 3),
                "s2_rate_fps": round(rate_2, 3),
                "s1_bytes_per_s": round(bytes_1, 0),
                "s2_bytes_per_s": round(bytes_2, 0),
            }
            log_entries.append(entry)

            print(
                f"  {elapsed:6.1f}  {new_1:9d}  {new_2:9d}  "
                f"  {delta:+8d}  {rate_1:8.3f}/s  {rate_2:8.3f}/s  "
                f"  {bytes_1:10.0f}  {bytes_2:10.0f}"
            )

            prev_count_1, prev_count_2 = count_1, count_2
            prev_sizes_1, prev_sizes_2 = sizes_1, sizes_2

    except KeyboardInterrupt:
        print("\n  [Stopped by user]")

    # Summary
    total_elapsed = time.time() - start_time
    final_1 = count_bins(dir1) - initial_1
    final_2 = count_bins(dir2) - initial_2

    print(f"\n{'=' * 70}")
    print(f"  SUMMARY (over {total_elapsed:.1f}s)")
    print(f"{'=' * 70}")
    print(f"  Sensor 1: {final_1} new files  ({final_1 / total_elapsed:.3f} files/s)")
    print(f"  Sensor 2: {final_2} new files  ({final_2 / total_elapsed:.3f} files/s)")
    print(f"  Gap      : {final_1 - final_2} files")
    if final_1 > 0:
        ratio = final_2 / final_1
        print(f"  Ratio    : Sensor 2 is at {ratio:.1%} of Sensor 1's rate")
        if ratio < 0.95:
            print(
                f"\n  WARNING: Sensor 2 is acquiring data {(1 - ratio):.1%} "
                f"slower than Sensor 1."
            )
            print(
                f"  Over 30 measurements, expect ~{30 - int(30 * ratio)} "
                f"fewer files from Sensor 2."
            )
    print()

    # Save log
    log_path = f"bin_monitor_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(log_path, "w") as f:
        json.dump(
            {
                "dir1": dir1,
                "dir2": dir2,
                "duration_s": total_elapsed,
                "entries": log_entries,
            },
            f,
            indent=2,
        )
    print(f"  Log saved to: {log_path}\n")

    return log_entries


# ──────────────────────────────────────────────────────────
#  4. .BIN FILE TIMESTAMP ANALYSIS
# ──────────────────────────────────────────────────────────


def analyze_bin_timestamps(dir1, dir2):
    """
    Compare file creation/modification timestamps between two
    directories to detect acquisition timing drift.
    """
    print(f"\n{'=' * 70}")
    print(f"  .bin FILE TIMESTAMP ANALYSIS")
    print(f"{'=' * 70}\n")

    def get_file_times(directory):
        files = sorted(glob.glob(os.path.join(directory, "*.bin")))
        times = []
        for f in files:
            stat = os.stat(f)
            times.append(
                {
                    "file": os.path.basename(f),
                    "size_bytes": stat.st_size,
                    "mtime": stat.st_mtime,
                    "ctime": stat.st_ctime,
                }
            )
        return times

    times_1 = get_file_times(dir1)
    times_2 = get_file_times(dir2)

    print(f"  Sensor 1: {len(times_1)} .bin files in {dir1}")
    print(f"  Sensor 2: {len(times_2)} .bin files in {dir2}")
    print(f"  File count difference: {len(times_1) - len(times_2)}\n")

    if not times_1 or not times_2:
        print("  Need files in both directories for comparison.\n")
        return

    # Check file sizes
    sizes_1 = [t["size_bytes"] for t in times_1]
    sizes_2 = [t["size_bytes"] for t in times_2]

    print(
        f"  Sensor 1 file sizes: min={min(sizes_1):,} "
        f"max={max(sizes_1):,} avg={sum(sizes_1) / len(sizes_1):,.0f} bytes"
    )
    print(
        f"  Sensor 2 file sizes: min={min(sizes_2):,} "
        f"max={max(sizes_2):,} avg={sum(sizes_2) / len(sizes_2):,.0f} bytes"
    )

    if sizes_1 and sizes_2:
        size_ratio = (sum(sizes_2) / len(sizes_2)) / (sum(sizes_1) / len(sizes_1))
        if abs(size_ratio - 1.0) > 0.05:
            print(
                f"\n  WARNING: File size discrepancy detected. Sensor 2 files are "
                f"{size_ratio:.2%} the size of Sensor 1 files."
            )
            print(
                f"    This could indicate different acquisition settings "
                f"or truncated frames."
            )

    # Inter-file intervals
    if len(times_1) > 1:
        intervals_1 = [
            times_1[i + 1]["mtime"] - times_1[i]["mtime"]
            for i in range(len(times_1) - 1)
        ]
        avg_interval_1 = sum(intervals_1) / len(intervals_1)
        print(f"\n  Sensor 1 avg inter-file interval: {avg_interval_1:.4f}s")
        print(
            f"    std dev: {_std(intervals_1):.4f}s, "
            f"min: {min(intervals_1):.4f}s, max: {max(intervals_1):.4f}s"
        )

    if len(times_2) > 1:
        intervals_2 = [
            times_2[i + 1]["mtime"] - times_2[i]["mtime"]
            for i in range(len(times_2) - 1)
        ]
        avg_interval_2 = sum(intervals_2) / len(intervals_2)
        print(f"  Sensor 2 avg inter-file interval: {avg_interval_2:.4f}s")
        print(
            f"    std dev: {_std(intervals_2):.4f}s, "
            f"min: {min(intervals_2):.4f}s, max: {max(intervals_2):.4f}s"
        )

        if len(times_1) > 1:
            drift = avg_interval_2 - avg_interval_1
            print(
                f"\n  Interval drift: Sensor 2 is {drift * 1000:+.2f}ms "
                f"slower per file"
            )
            if abs(drift) > 0.001:
                projected = (
                    drift * 30 / avg_interval_1 if avg_interval_1 > 0 else 0
                )
                print(
                    f"  Projected gap after 30 measurements: "
                    f"~{abs(projected):.1f} files"
                )

    # Temporal alignment check
    min_len = min(len(times_1), len(times_2))
    if min_len > 0:
        print(f"\n  Temporal alignment (first {min(min_len, 10)} paired files):")
        print(
            f"  {'File #':>7}  {'S1 mtime':>20}  {'S2 mtime':>20}  {'Delta (ms)':>10}"
        )
        print(f"  {'_' * 7}  {'_' * 20}  {'_' * 20}  {'_' * 10}")

        for i in range(min(min_len, 10)):
            t1 = times_1[i]["mtime"]
            t2 = times_2[i]["mtime"]
            delta_ms = (t2 - t1) * 1000
            dt1 = datetime.fromtimestamp(t1).strftime("%H:%M:%S.%f")[:-3]
            dt2 = datetime.fromtimestamp(t2).strftime("%H:%M:%S.%f")[:-3]
            print(f"  {i + 1:7d}  {dt1:>20}  {dt2:>20}  {delta_ms:+10.1f}")

    print()


def _std(values):
    """Simple standard deviation."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return variance**0.5


# ──────────────────────────────────────────────────────────
#  5. SYSTEM-LEVEL DIAGNOSTICS
# ──────────────────────────────────────────────────────────


def system_diagnostics():
    """Collect system info that could affect data acquisition."""
    print(f"\n{'=' * 70}")
    print(f"  SYSTEM DIAGNOSTICS")
    print(f"{'=' * 70}\n")

    print(f"  OS          : {platform.system()} {platform.release()}")
    print(f"  Platform    : {platform.platform()}")
    print(f"  Python      : {platform.python_version()}")

    if HAS_PSUTIL:
        print(
            f"  CPU count   : {psutil.cpu_count(logical=True)} logical, "
            f"{psutil.cpu_count(logical=False)} physical"
        )
        print(f"  CPU usage   : {psutil.cpu_percent(interval=1):.1f}%")

        mem = psutil.virtual_memory()
        print(
            f"  RAM         : {mem.total / 1024 / 1024 / 1024:.1f} GB total, "
            f"{mem.percent:.1f}% used"
        )

        # Check for NI / LabView processes
        print(f"\n  NI/LabView related processes:")
        found = False
        for proc in psutil.process_iter(
            ["pid", "name", "cpu_percent", "memory_info"]
        ):
            try:
                name = proc.info["name"].lower()
                if any(
                    kw in name
                    for kw in ["labview", "lv_", "ni", "visa", "nidev", "nipxi"]
                ):
                    mem_mb = proc.info["memory_info"].rss / 1024 / 1024
                    print(
                        f"    PID {proc.info['pid']:>6}  "
                        f"{proc.info['name']:<30}  "
                        f"CPU: {proc.info['cpu_percent']:>5.1f}%  "
                        f"Mem: {mem_mb:>7.1f} MB"
                    )
                    found = True
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                pass
        if not found:
            print("    (none found)")

        # Disk I/O
        try:
            disk = psutil.disk_io_counters()
            print(
                f"\n  Disk I/O    : "
                f"Read {disk.read_bytes / 1024 / 1024:.0f} MB, "
                f"Write {disk.write_bytes / 1024 / 1024:.0f} MB"
            )
        except Exception:
            pass
    else:
        print("  [Install psutil for detailed system info: pip install psutil]")

    print()


# ──────────────────────────────────────────────────────────
#  6. FULL DIAGNOSTIC REPORT
# ──────────────────────────────────────────────────────────


def full_diagnostic_report(port1=None, port2=None, dir1=None, dir2=None):
    """Run all diagnostics and produce a comprehensive report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"\n{'=' * 70}")
    print(f"  SuperEllen Sensor Diagnostic Report")
    print(f"  {timestamp}")
    print(f"{'=' * 70}")

    # System info
    system_diagnostics()

    # USB topology
    print(f"{'=' * 70}")
    print(f"  USB BUS TOPOLOGY")
    print(f"{'=' * 70}")
    usb_info = get_usb_tree_info()
    if "usb_tree" in usb_info:
        print(usb_info["usb_tree"])
    if "usb_controllers" in usb_info:
        print("\n  USB Controllers:")
        print(usb_info["usb_controllers"])
    if "usb_devices_raw" in usb_info:
        print(usb_info["usb_devices_raw"])

    # Port scan
    print(f"{'=' * 70}")
    print(f"  SERIAL PORT SCAN")
    print(f"{'=' * 70}")
    ports = scan_serial_ports()
    print_port_scan(ports)

    # Individual port diagnostics
    if port1:
        print(f"{'=' * 70}")
        print(f"  PORT DIAGNOSTICS: {port1} (Sensor 1)")
        print(f"{'=' * 70}")
        info = get_port_connection_info(port1)
        for k, v in info.items():
            print(f"  {k:<25}: {v}")
        owner = check_port_owner(port1)
        if owner.get("owner_processes"):
            print(f"  Used by:")
            for o in owner["owner_processes"]:
                print(
                    f"    PID {o['pid']} - {o['name']} "
                    f"(CPU: {o['cpu_percent']}%, Mem: {o['memory_mb']} MB)"
                )
        print()

    if port2:
        print(f"{'=' * 70}")
        print(f"  PORT DIAGNOSTICS: {port2} (Sensor 2)")
        print(f"{'=' * 70}")
        info = get_port_connection_info(port2)
        for k, v in info.items():
            print(f"  {k:<25}: {v}")
        owner = check_port_owner(port2)
        if owner.get("owner_processes"):
            print(f"  Used by:")
            for o in owner["owner_processes"]:
                print(
                    f"    PID {o['pid']} - {o['name']} "
                    f"(CPU: {o['cpu_percent']}%, Mem: {o['memory_mb']} MB)"
                )
        print()

    # File timestamp analysis
    if dir1 and dir2:
        analyze_bin_timestamps(dir1, dir2)

    # Recommendations
    print(f"{'=' * 70}")
    print(f"  TROUBLESHOOTING RECOMMENDATIONS")
    print(f"{'=' * 70}")
    print(
        """
  Based on your symptom (issue follows Sensor 2 across PCs and cables):

  1. SENSOR HARDWARE
     - Check Sensor 2's USB/serial interface chip (e.g., FTDI, CP2102).
       A degraded chip can cause slower throughput.
     - Inspect the physical connector on Sensor 2 for bent pins or
       corrosion.
     - If the sensor has status LEDs, compare behavior between sensors.

  2. SENSOR INTERNAL CONFIGURATION
     - Compare register settings between both sensors if possible.
     - Check if both sensors have identical firmware versions.
     - Verify integration time / exposure settings match.

  3. FPGA-TO-SENSOR PATH
     - The SuperAlice FPGA drives both sensors -- check if the FPGA's
       output channels are symmetric (same clock, same buffer depth).
     - Try swapping which FPGA channel drives which sensor.
     - Monitor FPGA status indicators during acquisition.

  4. TEMPORAL ALIGNMENT
     - Add frame counters or timestamps to your .bin data if not present.
     - Use the file monitor (--monitor-files) to quantify the exact
       rate difference during acquisition.
     - Check if Sensor 2 drops frames or merely delays them.

  5. DATA RATE VERIFICATION
     - Run: python sensor_diagnostics.py --monitor-files DIR1 DIR2
       during an acquisition session to get real-time comparison.
     - If ports are accessible, run with --port1 and --port2 for
       connection-level diagnostics.
    """
    )


def interactive_menu():
    """Interactive menu for running diagnostics without CLI arguments."""
    print(f"\n{'=' * 70}")
    print(f"  SuperEllen Sensor Diagnostics Tool")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 70}")
    print(f"""
  Select a diagnostic mode:

    [1] Scan serial ports          - Detect connected sensors
    [2] USB bus topology            - Check USB controllers and hubs
    [3] System diagnostics          - CPU, RAM, NI/LabView processes
    [4] Port connection info        - Query specific serial port(s)
    [5] Monitor .bin file rates     - Real-time comparison of output dirs
    [6] Analyze .bin timestamps     - Post-acquisition drift analysis
    [7] Full diagnostic report      - Run everything
    [8] Quick scan (1 + 2 + 3)      - Fast overview, no ports needed
    [0] Exit
    """)

    try:
        choice = input("  Enter choice [1-8, 0 to exit]: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n  Exiting.")
        return

    if choice == "0":
        return

    elif choice == "1":
        ports = scan_serial_ports()
        print_port_scan(ports)

    elif choice == "2":
        info = get_usb_tree_info()
        print(f"\n{'=' * 70}")
        print(f"  USB BUS TOPOLOGY ({info['system']})")
        print(f"{'=' * 70}")
        for key in ("usb_tree", "usb_controllers", "usb_devices_raw"):
            if key in info:
                print(info[key])

    elif choice == "3":
        system_diagnostics()

    elif choice == "4":
        port1 = input("  Sensor 1 port (e.g. COM3 or /dev/ttyUSB0): ").strip()
        if port1:
            info = get_port_connection_info(port1)
            print(f"\n  Sensor 1 ({port1}):")
            for k, v in info.items():
                print(f"    {k:<25}: {v}")
            owner = check_port_owner(port1)
            if owner.get("owner_processes"):
                print(f"  Processes using this port:")
                for o in owner["owner_processes"]:
                    print(f"    PID {o['pid']} - {o['name']}")

        port2 = input("  Sensor 2 port (Enter to skip): ").strip()
        if port2:
            info = get_port_connection_info(port2)
            print(f"\n  Sensor 2 ({port2}):")
            for k, v in info.items():
                print(f"    {k:<25}: {v}")
            owner = check_port_owner(port2)
            if owner.get("owner_processes"):
                print(f"  Processes using this port:")
                for o in owner["owner_processes"]:
                    print(f"    PID {o['pid']} - {o['name']}")

    elif choice == "5":
        dir1 = input("  Sensor 1 .bin directory: ").strip()
        dir2 = input("  Sensor 2 .bin directory: ").strip()
        if dir1 and dir2:
            if not os.path.isdir(dir1):
                print(f"  [!] Directory not found: {dir1}")
                return
            if not os.path.isdir(dir2):
                print(f"  [!] Directory not found: {dir2}")
                return
            dur = input("  Duration in seconds [120]: ").strip()
            dur = int(dur) if dur else 120
            monitor_bin_files(dir1, dir2, duration=dur)
        else:
            print("  [!] Both directories are required.")

    elif choice == "6":
        dir1 = input("  Sensor 1 .bin directory: ").strip()
        dir2 = input("  Sensor 2 .bin directory: ").strip()
        if dir1 and dir2:
            if not os.path.isdir(dir1):
                print(f"  [!] Directory not found: {dir1}")
                return
            if not os.path.isdir(dir2):
                print(f"  [!] Directory not found: {dir2}")
                return
            analyze_bin_timestamps(dir1, dir2)
        else:
            print("  [!] Both directories are required.")

    elif choice == "7":
        port1 = input("  Sensor 1 port (Enter to skip): ").strip() or None
        port2 = input("  Sensor 2 port (Enter to skip): ").strip() or None
        dir1 = input("  Sensor 1 data dir (Enter to skip): ").strip() or None
        dir2 = input("  Sensor 2 data dir (Enter to skip): ").strip() or None
        full_diagnostic_report(
            port1=port1,
            port2=port2,
            dir1=dir1,
            dir2=dir2,
        )

    elif choice == "8":
        print("\n--- Serial Port Scan ---")
        ports = scan_serial_ports()
        print_port_scan(ports)
        print("\n--- USB Topology ---")
        info = get_usb_tree_info()
        for key in ("usb_tree", "usb_controllers", "usb_devices_raw"):
            if key in info:
                print(info[key])
        print("\n--- System Info ---")
        system_diagnostics()

    else:
        print(f"  [!] Invalid choice: {choice}")
        return

    # Offer to run again
    print()
    try:
        again = input("  Run another diagnostic? [y/N]: ").strip().lower()
        if again in ("y", "yes"):
            interactive_menu()
    except (EOFError, KeyboardInterrupt):
        print("\n  Done.")


# ──────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="SuperEllen Sensor Diagnostics Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python sensor_diagnostics.py --scan
  python sensor_diagnostics.py --usb-info
  python sensor_diagnostics.py --port1 COM3 --port2 COM4
  python sensor_diagnostics.py --monitor-files C:/data/sensor1 C:/data/sensor2
  python sensor_diagnostics.py --analyze C:/data/sensor1 C:/data/sensor2
  python sensor_diagnostics.py --full --port1 COM3 --port2 COM4 \\
      --monitor-dirs C:/data/sensor1 C:/data/sensor2
        """,
    )

    parser.add_argument(
        "--scan", action="store_true", help="Scan for serial ports"
    )
    parser.add_argument(
        "--usb-info", action="store_true", help="Show USB topology"
    )
    parser.add_argument(
        "--system", action="store_true", help="System diagnostics"
    )
    parser.add_argument(
        "--port1", type=str, help="Sensor 1 serial port (e.g. COM3)"
    )
    parser.add_argument(
        "--port2", type=str, help="Sensor 2 serial port (e.g. COM4)"
    )
    parser.add_argument(
        "--monitor-files",
        nargs=2,
        metavar=("DIR1", "DIR2"),
        help="Monitor .bin file output rates in two directories",
    )
    parser.add_argument(
        "--monitor-duration",
        type=int,
        default=120,
        help="Duration for file monitoring in seconds (default: 120)",
    )
    parser.add_argument(
        "--analyze",
        nargs=2,
        metavar=("DIR1", "DIR2"),
        help="Analyze .bin file timestamps in two directories",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full diagnostic report",
    )
    parser.add_argument(
        "--monitor-dirs",
        nargs=2,
        metavar=("DIR1", "DIR2"),
        help="Data directories for full report (use with --full)",
    )

    args = parser.parse_args()

    # Default: interactive menu if no arguments provided
    if len(sys.argv) == 1:
        interactive_menu()
        return

    if args.scan:
        ports = scan_serial_ports()
        print_port_scan(ports)

    if args.usb_info:
        info = get_usb_tree_info()
        print(f"\n{'=' * 70}")
        print(f"  USB BUS TOPOLOGY ({info['system']})")
        print(f"{'=' * 70}")
        if "usb_tree" in info:
            print(info["usb_tree"])
        if "usb_controllers" in info:
            print("\n  USB Controllers:")
            print(info["usb_controllers"])
        if "usb_devices_raw" in info:
            print(info["usb_devices_raw"])

    if args.system:
        system_diagnostics()

    if args.port1 and not args.full:
        info = get_port_connection_info(args.port1)
        print(f"\n  Sensor 1 ({args.port1}):")
        for k, v in info.items():
            print(f"    {k:<25}: {v}")

    if args.port2 and not args.full:
        info = get_port_connection_info(args.port2)
        print(f"\n  Sensor 2 ({args.port2}):")
        for k, v in info.items():
            print(f"    {k:<25}: {v}")

    if args.monitor_files:
        monitor_bin_files(
            args.monitor_files[0],
            args.monitor_files[1],
            duration=args.monitor_duration,
        )

    if args.analyze:
        analyze_bin_timestamps(args.analyze[0], args.analyze[1])

    if args.full:
        full_diagnostic_report(
            port1=args.port1,
            port2=args.port2,
            dir1=args.monitor_dirs[0] if args.monitor_dirs else None,
            dir2=args.monitor_dirs[1] if args.monitor_dirs else None,
        )


if __name__ == "__main__":
    main()
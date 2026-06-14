#!/usr/bin/env python3
"""
SuperEllen Sensor Diagnostics Tool
===================================

Usage (CLI):
    python sensor_diagnostics.py --scan                     # Detect Opal Kelly devices
    python sensor_diagnostics.py --system                   # System diagnostics
    python sensor_diagnostics.py --sram PATTERN_DIR         # SRAM stuck-bit check

    Dual-PC live acquisition logging:
      PC 1: python sensor_diagnostics.py --log C:/data/s1 --name sensor1
      PC 2: python sensor_diagnostics.py --log D:/data/s2 --name sensor2
      (start acquisition, Ctrl+C when done, copy log to same PC)
      PC 1: python sensor_diagnostics.py --compare sensor1_log.json sensor2_log.json

    Post-acquisition (after copying sensor 2 data to PC 1):
      python sensor_diagnostics.py --analyze C:/data/s1 C:/data/s2
      python sensor_diagnostics.py --full --dirs C:/data/s1 C:/data/s2

Requirements:
    pip install psutil
"""

import argparse
import ctypes
import glob
import json
import os
import platform
import re
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# Known Opal Kelly USB Vendor/Product IDs
# 0x151F is the registered Opal Kelly VID
# Some boards use custom VIDs set in firmware
OPALKELLY_VIDS = {"151F", "BEEF"}
OPALKELLY_KEYWORDS = ["opal kelly", "xem", "frontpanel"]


# ──────────────────────────────────────────────────────────
#  1. USB DEVICE DETECTION (Opal Kelly / SuperAlice)
# ──────────────────────────────────────────────────────────


def scan_usb_devices():
    """Detect Opal Kelly FPGA boards and other USB devices on Windows."""
    system = platform.system()
    results = {
        "system": system,
        "all_usb": [],
        "opalkelly_devices": [],
        "usb_controllers": [],
        "usb_hubs": [],
    }

    if system == "Windows":
        # Get all USB devices with detailed info
        try:
            cmd = (
                "Get-PnpDevice -Class USB -Status OK,Unknown,Error,Degraded "
                "| Select-Object Status, FriendlyName, InstanceId, "
                "DeviceID, Problem "
                "| ConvertTo-Json -Depth 2"
            )
            r = subprocess.run(
                ["powershell", "-Command", cmd],
                capture_output=True, text=True, timeout=15,
            )
            if r.stdout.strip():
                devices = json.loads(r.stdout)
                if isinstance(devices, dict):
                    devices = [devices]

                for dev in devices:
                    name = dev.get("FriendlyName", "")
                    instance = dev.get("InstanceId", "")
                    status = dev.get("Status", "")
                    device_id = dev.get("DeviceID", "")

                    entry = {
                        "name": name,
                        "status": status,
                        "instance_id": instance,
                        "device_id": device_id,
                        "vid_pid": _extract_vid_pid(instance),
                    }
                    results["all_usb"].append(entry)

                    # Classify
                    vid = entry["vid_pid"].get("vid", "").upper()
                    if vid in OPALKELLY_VIDS or any(
                        kw in name.lower() for kw in OPALKELLY_KEYWORDS
                    ):
                        entry["identified_as"] = "Opal Kelly FPGA (SuperAlice)"
                        results["opalkelly_devices"].append(entry)
                    elif "host controller" in name.lower() or "xhci" in name.lower():
                        results["usb_controllers"].append(entry)
                    elif "hub" in name.lower():
                        results["usb_hubs"].append(entry)

        except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            results["error"] = str(e)

        # Also get USB controllers specifically
        try:
            cmd2 = (
                "Get-PnpDevice -Class USBController -Status OK "
                "| Select-Object FriendlyName, InstanceId "
                "| ConvertTo-Json -Depth 2"
            )
            r2 = subprocess.run(
                ["powershell", "-Command", cmd2],
                capture_output=True, text=True, timeout=10,
            )
            if r2.stdout.strip():
                controllers = json.loads(r2.stdout)
                if isinstance(controllers, dict):
                    controllers = [controllers]
                for c in controllers:
                    results["usb_controllers"].append({
                        "name": c.get("FriendlyName", ""),
                        "instance_id": c.get("InstanceId", ""),
                    })
        except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
            pass

        # Get USB speed/bandwidth info using wmic or pnputil
        try:
            cmd3 = (
                "Get-WmiObject Win32_USBHub "
                "| Select-Object DeviceID, Name, Status, PNPDeviceID "
                "| ConvertTo-Json -Depth 2"
            )
            r3 = subprocess.run(
                ["powershell", "-Command", cmd3],
                capture_output=True, text=True, timeout=10,
            )
            if r3.stdout.strip():
                results["usb_hubs_wmi"] = json.loads(r3.stdout)
        except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
            pass

    elif system == "Linux":
        try:
            r = subprocess.run(
                ["lsusb", "-v"], capture_output=True, text=True, timeout=10
            )
            results["lsusb_verbose"] = r.stdout[:5000]
            r2 = subprocess.run(
                ["lsusb", "-t"], capture_output=True, text=True, timeout=5
            )
            results["lsusb_tree"] = r2.stdout
        except (FileNotFoundError, subprocess.TimeoutExpired):
            results["error"] = "lsusb not available"

    return results


def _extract_vid_pid(instance_id):
    """Extract VID and PID from a USB instance ID string."""
    m = re.search(r"VID_([0-9A-Fa-f]{4})&PID_([0-9A-Fa-f]{4})", instance_id)
    if m:
        return {"vid": m.group(1), "pid": m.group(2)}
    return {"vid": "", "pid": ""}


def print_usb_scan(results):
    """Pretty-print USB scan results focused on SuperAlice detection."""
    print(f"\n{'=' * 70}")
    print(f"  USB DEVICE SCAN ({results['system']})")
    print(f"{'=' * 70}")

    # Opal Kelly devices (most important)
    ok_devs = results.get("opalkelly_devices", [])
    if ok_devs:
        print(f"\n  OPAL KELLY / SUPERALICE DEVICES FOUND: {len(ok_devs)}")
        for i, dev in enumerate(ok_devs, 1):
            vp = dev["vid_pid"]
            print(f"\n  Device {i}:")
            print(f"    Name        : {dev['name']}")
            print(f"    Status      : {dev['status']}")
            print(f"    VID:PID     : {vp.get('vid', '?')}:{vp.get('pid', '?')}")
            print(f"    Instance    : {dev['instance_id']}")
    else:
        print(f"\n  WARNING: No Opal Kelly devices detected!")
        print(f"  The SuperAlice FPGA board may not be connected or powered.")
        print(f"  Known Opal Kelly VIDs: {', '.join(OPALKELLY_VIDS)}")
        # Show devices that might be the board under a custom VID
        unknowns = [
            d for d in results.get("all_usb", [])
            if d["status"] in ("Unknown", "Error", "Degraded")
            and d["vid_pid"].get("vid")
        ]
        if unknowns:
            print(f"\n  Devices with non-OK status (could be the FPGA board):")
            for d in unknowns:
                vp = d["vid_pid"]
                print(f"    {d['name']:<45} VID:PID={vp['vid']}:{vp['pid']}  "
                      f"Status={d['status']}")

    # USB Controllers
    controllers = results.get("usb_controllers", [])
    if controllers:
        print(f"\n  USB CONTROLLERS ({len(controllers)}):")
        seen = set()
        for c in controllers:
            key = c.get("name", "")
            if key and key not in seen:
                seen.add(key)
                print(f"    {key}")

    # USB Hubs
    hubs = results.get("usb_hubs", [])
    if hubs:
        print(f"\n  USB HUBS ({len(hubs)}):")
        for h in hubs:
            print(f"    {h['name']:<45} Status={h['status']}")

    # Summary of all USB devices
    all_devs = results.get("all_usb", [])
    if all_devs:
        print(f"\n  ALL USB DEVICES ({len(all_devs)}):")
        print(f"  {'Name':<45} {'VID:PID':<12} {'Status':<10}")
        print(f"  {'_' * 45} {'_' * 12} {'_' * 10}")
        for d in all_devs:
            vp = d["vid_pid"]
            vid_pid_str = (
                f"{vp['vid']}:{vp['pid']}" if vp.get("vid") else "N/A"
            )
            print(f"  {d['name'][:45]:<45} {vid_pid_str:<12} {d['status']:<10}")

    print()


# ──────────────────────────────────────────────────────────
#  2. SYSTEM DIAGNOSTICS
# ──────────────────────────────────────────────────────────


def system_diagnostics():
    """Collect system info relevant to SuperEllen data acquisition."""
    print(f"\n{'=' * 70}")
    print(f"  SYSTEM DIAGNOSTICS")
    print(f"{'=' * 70}\n")

    print(f"  OS          : {platform.system()} {platform.release()}")
    print(f"  Platform    : {platform.platform()}")
    print(f"  Python      : {platform.python_version()}")

    if not HAS_PSUTIL:
        print("  [Install psutil for detailed info: pip install psutil]")
        print()
        return

    print(f"  CPU count   : {psutil.cpu_count(logical=True)} logical, "
          f"{psutil.cpu_count(logical=False)} physical")
    print(f"  CPU usage   : {psutil.cpu_percent(interval=1):.1f}%")

    mem = psutil.virtual_memory()
    print(f"  RAM         : {mem.total / 1024 / 1024 / 1024:.1f} GB total, "
          f"{mem.percent:.1f}% used")

    # Disk I/O
    try:
        disk = psutil.disk_io_counters()
        print(f"  Disk I/O    : Read {disk.read_bytes / 1024 / 1024:.0f} MB, "
              f"Write {disk.write_bytes / 1024 / 1024:.0f} MB")
    except Exception:
        pass

    # Disk write speed estimate for the drives where data is saved
    if platform.system() == "Windows":
        try:
            drives = set()
            for part in psutil.disk_partitions():
                if "fixed" in part.opts.lower() or "rw" in part.opts.lower():
                    drives.add(part.mountpoint)
            print(f"\n  Disk partitions with write access:")
            for d in sorted(drives):
                try:
                    usage = psutil.disk_usage(d)
                    print(f"    {d:<6} {usage.free / 1024 / 1024 / 1024:.1f} GB free "
                          f"/ {usage.total / 1024 / 1024 / 1024:.1f} GB total "
                          f"({usage.percent:.0f}% used)")
                except (PermissionError, OSError):
                    pass
        except Exception:
            pass

    # NI/LabVIEW processes (refined matching)
    print(f"\n  NI/LabVIEW processes:")
    ni_keywords = [
        "labview", "ni.", "nimxs", "nisvcloc", "nisds", "niauth",
        "nipxicms", "nipxism", "nimdns", "niroco", "nidisc", "nidevldu",
        "nidmsrv", "nilxi", "niweb", "nissrv", "nigel", "frontpanel",
        "okfrontpanel",
    ]
    found = False
    labview_found = False
    for proc in psutil.process_iter(["pid", "name", "cpu_percent", "memory_info"]):
        try:
            name = proc.info["name"].lower()
            if any(kw in name for kw in ni_keywords):
                mem_mb = proc.info["memory_info"].rss / 1024 / 1024
                marker = ""
                if "labview" in name:
                    labview_found = True
                    marker = "  <-- LabVIEW"
                elif "frontpanel" in name or "okfrontpanel" in name:
                    marker = "  <-- Opal Kelly FrontPanel"
                print(f"    PID {proc.info['pid']:>6}  {proc.info['name']:<35} "
                      f"CPU: {proc.info['cpu_percent']:>5.1f}%  "
                      f"Mem: {mem_mb:>7.1f} MB{marker}")
                found = True
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            pass
    if not found:
        print("    (none found)")

    if labview_found:
        print(f"\n  LabVIEW is running (good - needed for acquisition)")
    else:
        print(f"\n  NOTE: LabVIEW not detected. Start it before acquisition.")

    # Check if FrontPanel DLL/driver is installed
    if platform.system() == "Windows":
        fp_paths = [
            r"C:\Program Files\Opal Kelly\FrontPanelUSB",
            r"C:\Program Files (x86)\Opal Kelly\FrontPanelUSB",
            os.path.expanduser(r"~\AppData\Local\OpalKelly"),
        ]
        print(f"\n  Opal Kelly FrontPanel SDK:")
        fp_found = False
        for p in fp_paths:
            if os.path.exists(p):
                print(f"    Found: {p}")
                fp_found = True
                # Look for the DLL
                for root, dirs, files in os.walk(p):
                    for f in files:
                        if f.lower() in ("okfrontpanel.dll", "okfrontpanel.so"):
                            print(f"    Driver: {os.path.join(root, f)}")
                    break  # just top level
        if not fp_found:
            print(f"    Not found in standard locations")
            print(f"    (May be installed elsewhere or bundled with LabVIEW VI)")

    print()


# ──────────────────────────────────────────────────────────
#  3. SINGLE-SENSOR LOGGER (runs on each PC independently)
# ──────────────────────────────────────────────────────────


def log_sensor(data_dir, sensor_name="sensor", duration=300, poll_interval=1.0):
    """
    Log .bin file creation for ONE sensor on THIS PC.
    Run this on PC 1 and PC 2 simultaneously, then use --compare
    to merge the two log files after copying them together.

    Workflow:
      PC 1:  python sensor_diagnostics.py --log C:/data/sensor1 --name sensor1
      PC 2:  python sensor_diagnostics.py --log D:/data/sensor2 --name sensor2
      (start acquisition on both PCs)
      (Ctrl+C when done)
      (copy sensor2 log file to PC 1)
      PC 1:  python sensor_diagnostics.py --compare sensor1_log.json sensor2_log.json
    """
    print(f"\n{'=' * 70}")
    print(f"  SINGLE-SENSOR ACQUISITION LOGGER")
    print(f"  Sensor       : {sensor_name}")
    print(f"  Directory    : {data_dir}")
    print(f"  Duration     : {duration}s (Ctrl+C to stop early)")
    print(f"  PC hostname  : {platform.node()}")
    print(f"  Started at   : {datetime.now().isoformat()}")
    print(f"{'=' * 70}\n")

    def get_bin_info(directory):
        """Get list of .bin files with sizes and modification times."""
        files = sorted(glob.glob(os.path.join(directory, "*.bin")))
        return [
            {"file": os.path.basename(f), "size": os.path.getsize(f),
             "mtime": os.path.getmtime(f)}
            for f in files
        ]

    # Snapshot before acquisition starts
    initial_files = {e["file"] for e in get_bin_info(data_dir)}
    initial_count = len(initial_files)

    print(f"  Existing .bin files: {initial_count}")
    print(f"  Waiting for new files... (start acquisition now)\n")

    print(f"  {'Elapsed':>8}  {'New':>5}  {'Rate':>9}  "
          f"{'Last Size':>11}  {'Total KB':>10}  {'File'}")
    print(f"  {'_' * 8}  {'_' * 5}  {'_' * 9}  "
          f"{'_' * 11}  {'_' * 10}  {'_' * 20}")

    log_entries = []
    file_events = []  # every new file with its wall-clock timestamp
    start_time = time.time()
    start_iso = datetime.now().isoformat()
    prev_files = set(initial_files)

    try:
        while True:
            time.sleep(poll_interval)
            elapsed = time.time() - start_time
            if elapsed > duration:
                print(f"\n  Duration limit reached ({duration}s).")
                break

            current = get_bin_info(data_dir)
            current_names = {e["file"] for e in current}
            new_names = current_names - prev_files

            total_new = len(current_names) - initial_count
            rate = total_new / elapsed if elapsed > 0 else 0
            total_kb = sum(
                e["size"] for e in current if e["file"] not in initial_files
            ) / 1024

            # Log each new file individually with wall-clock time
            for entry in current:
                if entry["file"] in new_names:
                    event = {
                        "file": entry["file"],
                        "size": entry["size"],
                        "mtime": entry["mtime"],
                        "wall_time": time.time(),
                        "wall_iso": datetime.now().isoformat(),
                        "elapsed_s": round(elapsed, 3),
                    }
                    file_events.append(event)

            # Periodic summary line
            last_file = ""
            last_size = ""
            if new_names:
                newest = sorted(new_names)[-1]
                last_file = newest
                for e in current:
                    if e["file"] == newest:
                        last_size = f"{e['size']:,}"
                        break

            log_entries.append({
                "elapsed_s": round(elapsed, 1),
                "total_new": total_new,
                "rate_fps": round(rate, 3),
                "total_kb": round(total_kb, 1),
                "new_this_tick": len(new_names),
            })

            new_marker = f" +{len(new_names)}" if new_names else ""
            print(f"  {elapsed:7.1f}s  {total_new:5d}  "
                  f"{rate:7.3f}/s  {last_size:>11}  "
                  f"{total_kb:9.1f}  {last_file}{new_marker}")

            prev_files = current_names

    except KeyboardInterrupt:
        print(f"\n  [Stopped by user at {elapsed:.1f}s]")

    # Final summary
    total_elapsed = time.time() - start_time
    final_info = get_bin_info(data_dir)
    final_new = [e for e in final_info if e["file"] not in initial_files]

    print(f"\n{'=' * 70}")
    print(f"  SUMMARY — {sensor_name}")
    print(f"{'=' * 70}")
    print(f"  Duration     : {total_elapsed:.1f}s")
    print(f"  New files    : {len(final_new)}")
    if total_elapsed > 0 and final_new:
        print(f"  Rate         : {len(final_new) / total_elapsed:.3f} files/s")
        sizes = [e["size"] for e in final_new]
        print(f"  File sizes   : min={min(sizes):,}  max={max(sizes):,}  "
              f"avg={sum(sizes) / len(sizes):,.0f} bytes")
        print(f"  Total data   : {sum(sizes) / 1024 / 1024:.1f} MB")

        if len(final_new) > 1:
            mtimes = sorted(e["mtime"] for e in final_new)
            intervals = [mtimes[i + 1] - mtimes[i]
                         for i in range(len(mtimes) - 1)]
            avg_int = sum(intervals) / len(intervals)
            print(f"  Avg interval : {avg_int:.4f}s "
                  f"(std={_std(intervals):.4f}s)")

    # Save log file
    log_data = {
        "sensor_name": sensor_name,
        "hostname": platform.node(),
        "data_dir": os.path.abspath(data_dir),
        "start_time": start_iso,
        "end_time": datetime.now().isoformat(),
        "duration_s": round(total_elapsed, 2),
        "total_new_files": len(final_new),
        "file_events": file_events,
        "periodic_log": log_entries,
        "final_files": [
            {"file": e["file"], "size": e["size"], "mtime": e["mtime"]}
            for e in final_new
        ],
    }

    log_name = f"{sensor_name}_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    log_path = os.path.join(data_dir, log_name)
    try:
        with open(log_path, "w") as f:
            json.dump(log_data, f, indent=2)
    except OSError:
        log_path = log_name
        with open(log_path, "w") as f:
            json.dump(log_data, f, indent=2)

    print(f"\n  Log saved: {log_path}")
    print(f"  >> Copy this file to the other PC, then run:")
    print(f"     python sensor_diagnostics.py --compare <log1.json> <log2.json>")
    print()

    return log_data


# ──────────────────────────────────────────────────────────
#  3b. COMPARE TWO SENSOR LOGS (after copying to same PC)
# ──────────────────────────────────────────────────────────


def compare_logs(log_path_1, log_path_2):
    """
    Compare two sensor log files produced by --log on separate PCs.
    Aligns by wall-clock time and computes rate difference and drift.
    """
    print(f"\n{'=' * 70}")
    print(f"  CROSS-PC ACQUISITION COMPARISON")
    print(f"{'=' * 70}\n")

    # Load logs
    try:
        with open(log_path_1) as f:
            log1 = json.load(f)
        with open(log_path_2) as f:
            log2 = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"  Error reading log files: {e}")
        return

    name1 = log1.get("sensor_name", "sensor1")
    name2 = log2.get("sensor_name", "sensor2")
    host1 = log1.get("hostname", "PC1")
    host2 = log2.get("hostname", "PC2")

    print(f"  {name1:>12} : {host1}  |  dir: {log1.get('data_dir', '?')}")
    print(f"  {name2:>12} : {host2}  |  dir: {log2.get('data_dir', '?')}")
    print(f"  {name1:>12} : started {log1.get('start_time', '?')}")
    print(f"  {name2:>12} : started {log2.get('start_time', '?')}")

    # File counts and rates
    n1 = log1.get("total_new_files", 0)
    n2 = log2.get("total_new_files", 0)
    d1 = log1.get("duration_s", 1)
    d2 = log2.get("duration_s", 1)
    r1 = n1 / d1 if d1 > 0 else 0
    r2 = n2 / d2 if d2 > 0 else 0

    print(f"\n  FILE COUNTS:")
    print(f"  {name1:>12} : {n1:>6} files  in {d1:.1f}s  ({r1:.3f} files/s)")
    print(f"  {name2:>12} : {n2:>6} files  in {d2:.1f}s  ({r2:.3f} files/s)")
    print(f"  {'Gap':>12} : {n1 - n2:>6} files")

    if r1 > 0 and r2 > 0:
        ratio = r2 / r1
        print(f"  {'Ratio':>12} : {name2} at {ratio:.1%} of {name1}'s rate")
        if ratio < 0.95:
            print(f"\n  >> {name2} is {(1 - ratio):.1%} slower than {name1}.")
            projected_gap = 30 * (1 - ratio)
            print(f"     Projected gap over 30 measurements: "
                  f"~{projected_gap:.0f} fewer files")
        elif ratio > 1.05:
            print(f"\n  >> {name2} is actually {(ratio - 1):.1%} faster.")
        else:
            print(f"\n  Rates are comparable (within 5%).")

    # File size comparison
    files1 = log1.get("final_files", [])
    files2 = log2.get("final_files", [])

    if files1 and files2:
        sizes1 = [f["size"] for f in files1]
        sizes2 = [f["size"] for f in files2]
        avg1 = sum(sizes1) / len(sizes1)
        avg2 = sum(sizes2) / len(sizes2)

        print(f"\n  FILE SIZES:")
        print(f"  {name1:>12} : avg={avg1:,.0f}  "
              f"min={min(sizes1):,}  max={max(sizes1):,} bytes")
        print(f"  {name2:>12} : avg={avg2:,.0f}  "
              f"min={min(sizes2):,}  max={max(sizes2):,} bytes")
        if avg1 > 0:
            sr = avg2 / avg1
            if abs(sr - 1.0) > 0.05:
                print(f"  >> Size ratio: {sr:.2%} — ", end="")
                if sr > 1.05:
                    print(f"{name2} files are LARGER (more data per frame).")
                    print(f"     Consistent with unmasked hot pixel on {name2}.")
                else:
                    print(f"{name2} files are SMALLER.")

    # Inter-file interval comparison
    print(f"\n  INTER-FILE INTERVALS:")
    for name, files in [(name1, files1), (name2, files2)]:
        if len(files) > 1:
            mtimes = sorted(f["mtime"] for f in files)
            intervals = [mtimes[i + 1] - mtimes[i]
                         for i in range(len(mtimes) - 1)]
            avg_int = sum(intervals) / len(intervals)
            print(f"  {name:>12} : avg={avg_int:.4f}s  "
                  f"std={_std(intervals):.4f}s  "
                  f"min={min(intervals):.4f}s  max={max(intervals):.4f}s")

    if len(files1) > 1 and len(files2) > 1:
        mtimes1 = sorted(f["mtime"] for f in files1)
        mtimes2 = sorted(f["mtime"] for f in files2)
        int1 = [mtimes1[i + 1] - mtimes1[i] for i in range(len(mtimes1) - 1)]
        int2 = [mtimes2[i + 1] - mtimes2[i] for i in range(len(mtimes2) - 1)]
        avg1 = sum(int1) / len(int1)
        avg2 = sum(int2) / len(int2)
        drift = avg2 - avg1
        print(f"\n  Per-file drift: {name2} is {drift * 1000:+.2f} ms "
              f"{'slower' if drift > 0 else 'faster'} per file")
        if avg1 > 0 and abs(drift) > 0.001:
            projected = drift * 30 / avg1
            print(f"  Projected gap after 30 measurements: "
                  f"~{abs(projected):.1f} files")

    # Clock sync warning
    print(f"\n  NOTE ON CLOCK ALIGNMENT:")
    print(f"  The two PCs have independent system clocks. File modification")
    print(f"  timestamps (mtime) may have an offset between PCs. The rate")
    print(f"  and interval comparisons above are valid regardless of clock")
    print(f"  offset, but absolute timestamps should not be directly compared")
    print(f"  unless the PCs are NTP-synchronized to the same time server.")

    print()


# ──────────────────────────────────────────────────────────
#  4. .BIN FILE TIMESTAMP & SIZE ANALYSIS
# ──────────────────────────────────────────────────────────


def analyze_bin_timestamps(dir1, dir2):
    """
    Compare file timestamps and sizes between two acquisition
    directories to quantify drift and detect anomalies.
    """
    print(f"\n{'=' * 70}")
    print(f"  .bin FILE TIMESTAMP & SIZE ANALYSIS")
    print(f"{'=' * 70}\n")

    def get_file_info(directory):
        files = sorted(glob.glob(os.path.join(directory, "*.bin")))
        entries = []
        for f in files:
            stat = os.stat(f)
            entries.append({
                "file": os.path.basename(f),
                "path": f,
                "size": stat.st_size,
                "mtime": stat.st_mtime,
                "ctime": stat.st_ctime,
            })
        return entries

    files_1 = get_file_info(dir1)
    files_2 = get_file_info(dir2)

    print(f"  Sensor 1 : {len(files_1)} .bin files in {dir1}")
    print(f"  Sensor 2 : {len(files_2)} .bin files in {dir2}")
    diff = len(files_1) - len(files_2)
    if diff != 0:
        print(f"  Difference: Sensor 1 has {abs(diff)} {'more' if diff > 0 else 'fewer'} files")
    print()

    if not files_1 or not files_2:
        print("  Need .bin files in both directories for comparison.\n")
        return

    # === File size analysis ===
    sizes_1 = [f["size"] for f in files_1]
    sizes_2 = [f["size"] for f in files_2]

    avg_s1 = sum(sizes_1) / len(sizes_1)
    avg_s2 = sum(sizes_2) / len(sizes_2)

    print(f"  FILE SIZE COMPARISON:")
    print(f"  Sensor 1 : min={min(sizes_1):>10,}  max={max(sizes_1):>10,}  "
          f"avg={avg_s1:>10,.0f} bytes")
    print(f"  Sensor 2 : min={min(sizes_2):>10,}  max={max(sizes_2):>10,}  "
          f"avg={avg_s2:>10,.0f} bytes")

    if avg_s1 > 0:
        size_ratio = avg_s2 / avg_s1
        if abs(size_ratio - 1.0) > 0.05:
            print(f"\n  >> SIZE DISCREPANCY: Sensor 2 files are {size_ratio:.2%} "
                  f"the size of Sensor 1 files.")
            if size_ratio > 1.05:
                print(f"     Sensor 2 has LARGER files -> more data per measurement.")
                print(f"     Consistent with unmasked hot pixel generating extra events.")
            else:
                print(f"     Sensor 2 has SMALLER files -> less data per measurement.")
                print(f"     Could indicate dropped frames or fewer photon detections.")
        else:
            print(f"\n  File sizes are comparable (ratio: {size_ratio:.3f})")

    # === Inter-file timing analysis ===
    print(f"\n  INTER-FILE TIMING:")

    if len(files_1) > 1:
        intervals_1 = [
            files_1[i + 1]["mtime"] - files_1[i]["mtime"]
            for i in range(len(files_1) - 1)
        ]
        avg_int_1 = sum(intervals_1) / len(intervals_1)
        print(f"  Sensor 1 : avg interval = {avg_int_1:.4f}s  "
              f"(std = {_std(intervals_1):.4f}s, "
              f"min = {min(intervals_1):.4f}s, "
              f"max = {max(intervals_1):.4f}s)")

    if len(files_2) > 1:
        intervals_2 = [
            files_2[i + 1]["mtime"] - files_2[i]["mtime"]
            for i in range(len(files_2) - 1)
        ]
        avg_int_2 = sum(intervals_2) / len(intervals_2)
        print(f"  Sensor 2 : avg interval = {avg_int_2:.4f}s  "
              f"(std = {_std(intervals_2):.4f}s, "
              f"min = {min(intervals_2):.4f}s, "
              f"max = {max(intervals_2):.4f}s)")

        if len(files_1) > 1:
            drift = avg_int_2 - avg_int_1
            print(f"\n  Per-file drift  : Sensor 2 is {drift * 1000:+.2f} ms "
                  f"{'slower' if drift > 0 else 'faster'} per file")
            if avg_int_1 > 0 and abs(drift) > 0.001:
                projected = drift * 30 / avg_int_1
                print(f"  Projected @ 30  : ~{abs(projected):.1f} files gap")

    # === Temporal alignment of paired files ===
    min_len = min(len(files_1), len(files_2))
    if min_len > 0:
        n_show = min(min_len, 15)
        print(f"\n  TEMPORAL ALIGNMENT (first {n_show} paired files):")
        print(f"  {'#':>4}  {'S1 time':>14}  {'S2 time':>14}  "
              f"{'Delta ms':>10}  {'S1 KB':>8}  {'S2 KB':>8}")
        print(f"  {'_' * 4}  {'_' * 14}  {'_' * 14}  "
              f"{'_' * 10}  {'_' * 8}  {'_' * 8}")

        deltas = []
        for i in range(n_show):
            t1 = files_1[i]["mtime"]
            t2 = files_2[i]["mtime"]
            d_ms = (t2 - t1) * 1000
            deltas.append(d_ms)
            dt1 = datetime.fromtimestamp(t1).strftime("%H:%M:%S.%f")[:-3]
            dt2 = datetime.fromtimestamp(t2).strftime("%H:%M:%S.%f")[:-3]
            s1_kb = files_1[i]["size"] / 1024
            s2_kb = files_2[i]["size"] / 1024
            drift_marker = " <<" if abs(d_ms) > 1000 else ""
            print(f"  {i + 1:4d}  {dt1:>14}  {dt2:>14}  "
                  f"{d_ms:+10.1f}  {s1_kb:8.1f}  {s2_kb:8.1f}{drift_marker}")

        # Check if delta is growing (progressive drift)
        if len(deltas) >= 5:
            early_avg = sum(deltas[:3]) / 3
            late_avg = sum(deltas[-3:]) / 3
            growth = late_avg - early_avg
            print(f"\n  Drift trend: early avg = {early_avg:+.1f} ms, "
                  f"late avg = {late_avg:+.1f} ms")
            if abs(growth) > 50:
                print(f"  >> PROGRESSIVE DRIFT DETECTED: gap grew by "
                      f"{growth:+.0f} ms over {n_show} files")
                print(f"     This confirms the acquisition rate asymmetry is "
                      f"compounding over time.")
            else:
                print(f"  Drift is stable (not growing significantly)")

    print()


def _std(values):
    """Simple standard deviation."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return variance ** 0.5


# ──────────────────────────────────────────────────────────
#  5. SRAM PATTERN ANALYSIS
# ──────────────────────────────────────────────────────────


def analyze_sram_patterns(pattern_dir=None, pattern_files=None):
    """
    Analyze SRAM test pattern readback files to identify stuck bits.
    Expects 32-line files with 32 binary characters per line.
    """
    print(f"\n{'=' * 70}")
    print(f"  SRAM STUCK-BIT ANALYSIS")
    print(f"{'=' * 70}\n")

    if pattern_files is None:
        if pattern_dir is None:
            pattern_dir = "."
        pattern_files = sorted(glob.glob(os.path.join(pattern_dir, "sram_*.txt")))

    if not pattern_files:
        print("  No sram_*.txt files found. Provide SRAM test pattern files.")
        print("  Expected format: 32 lines x 32 binary chars (0/1)\n")
        return

    stuck_at_1 = []  # positions stuck at 1 (found in all-0s pattern)
    stuck_at_0 = []  # positions stuck at 0 (found in all-1s pattern)
    all_errors = {}

    for fpath in pattern_files:
        fname = os.path.basename(fpath)
        try:
            with open(fpath, "r") as f:
                lines = [line.strip() for line in f if line.strip()]
        except OSError:
            print(f"  Could not read: {fpath}")
            continue

        if len(lines) != 32:
            print(f"  WARNING: {fname} has {len(lines)} lines (expected 32)")
            continue

        errors = []
        for row, line in enumerate(lines):
            if len(line) != 32:
                print(f"  WARNING: {fname} row {row} has {len(line)} chars "
                      f"(expected 32)")
                continue
            for col, ch in enumerate(line):
                if ch not in ("0", "1"):
                    continue

        # Detect stuck bits in specific test patterns
        if "all_0s" in fname:
            print(f"  {fname} (expect all 0s):")
            for row, line in enumerate(lines):
                for col, ch in enumerate(line):
                    if ch == "1":
                        errors.append((row, col))
                        stuck_at_1.append((row, col))
            if errors:
                for r, c in errors:
                    pixel_k = c + 1 + 32 * r  # k = y + 32*(x-1), 1-indexed
                    print(f"    STUCK-AT-1: row={r}, col={c}  "
                          f"(pixel index k={pixel_k})")
            else:
                print(f"    OK - all zeros")

        elif "all_1s_but" in fname:
            # This pattern has mostly 1s with intentional 0s
            print(f"  {fname} (expect all 1s with known exceptions):")
            for row, line in enumerate(lines):
                for col, ch in enumerate(line):
                    if ch == "0":
                        errors.append((row, col))
                        stuck_at_0.append((row, col))
            if errors:
                for r, c in errors:
                    pixel_k = c + 1 + 32 * r
                    print(f"    STUCK-AT-0: row={r}, col={c}  "
                          f"(pixel index k={pixel_k})")
            else:
                print(f"    OK - all ones")

        elif "all_1s" in fname and "but" not in fname:
            print(f"  {fname} (expect all 1s):")
            for row, line in enumerate(lines):
                for col, ch in enumerate(line):
                    if ch == "0":
                        errors.append((row, col))
                        stuck_at_0.append((row, col))
            if errors:
                for r, c in errors:
                    pixel_k = c + 1 + 32 * r
                    print(f"    STUCK-AT-0: row={r}, col={c}  "
                          f"(pixel index k={pixel_k})")
            else:
                print(f"    OK - all ones")

        else:
            print(f"  {fname}: loaded ({len(lines)} rows x "
                  f"{len(lines[0]) if lines else 0} cols)")

        all_errors[fname] = errors

    # Summary
    print(f"\n  SUMMARY:")
    if stuck_at_1:
        print(f"  Stuck-at-1 bits: {len(stuck_at_1)}")
        for r, c in stuck_at_1:
            pixel_k = c + 1 + 32 * r
            print(f"    Row {r}, Col {c}  (pixel k={pixel_k})")
            print(f"    >> This pixel CANNOT be masked via SRAM!")
            print(f"    >> If it's a hot pixel, it fires every frame,")
            print(f"       defeating row-skip and frame-skip zero suppression.")
    else:
        print(f"  No stuck-at-1 bits detected")

    if stuck_at_0:
        print(f"  Stuck-at-0 bits: {len(stuck_at_0)}")
        for r, c in stuck_at_0:
            pixel_k = c + 1 + 32 * r
            print(f"    Row {r}, Col {c}  (pixel k={pixel_k})")
            print(f"    >> This pixel is permanently disabled (benign)")
    else:
        print(f"  No stuck-at-0 bits detected")

    print()
    return {"stuck_at_1": stuck_at_1, "stuck_at_0": stuck_at_0}


# ──────────────────────────────────────────────────────────
#  6. FULL DIAGNOSTIC REPORT
# ──────────────────────────────────────────────────────────


def full_diagnostic_report(dir1=None, dir2=None, sram_dir=None):
    """Run all diagnostics and produce a comprehensive report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    print(f"\n{'=' * 70}")
    print(f"  SuperEllen / SuperAlice Diagnostic Report")
    print(f"  {timestamp}")
    print(f"{'=' * 70}")

    system_diagnostics()

    print(f"{'=' * 70}")
    print(f"  USB DEVICE SCAN")
    print(f"{'=' * 70}")
    usb_results = scan_usb_devices()
    print_usb_scan(usb_results)

    if dir1 and dir2:
        analyze_bin_timestamps(dir1, dir2)

    if sram_dir:
        analyze_sram_patterns(pattern_dir=sram_dir)

    # Recommendations
    print(f"{'=' * 70}")
    print(f"  TROUBLESHOOTING CHECKLIST FOR SENSOR 2 SLOW ACQUISITION")
    print(f"{'=' * 70}")
    print("""
  1. SRAM STUCK-BIT TEST (highest priority)
     Run: python sensor_diagnostics.py --sram <dir_with_sram_txt_files>
     If stuck-at-1 found -> that pixel defeats zero suppression.
     Fix: implement FPGA-side secondary pixel mask in firmware.

  2. MONITOR LIVE ACQUISITION RATES
     Run: python sensor_diagnostics.py --monitor <dir1> <dir2>
     Start this BEFORE pressing Start in LabVIEW.
     Compare file creation rates and sizes in real-time.

  3. CHECK LABVIEW CONFIGURATION
     - Verify both sensor VIs use identical settings
     - Check "Sensor Timing Option" is the same for both
     - Compare VSPAD and TDC voltage settings
     - Verify frame-skip threshold is identical

  4. FPGA REGISTER COMPARISON
     - Read back all FrontPanel wire-out registers for both FSM channels
     - Compare readout clock dividers, integration windows, thresholds
     - Use Opal Kelly FrontPanel API to dump register state

  5. DARK COUNT RATE TEST
     - Cap both sensors (total darkness)
     - Acquire for 60 seconds
     - Compare total event counts per sensor
     - Sensor 2 should show higher count if hot pixel is unmasked

  6. USB BANDWIDTH
     - Ensure each PC has a dedicated USB 3.0 root port
     - Don't share a hub between the FPGA and other devices
     - Check USB controller: Intel xHCI is recommended
    """)


# ──────────────────────────────────────────────────────────
#  7. INTERACTIVE MENU
# ──────────────────────────────────────────────────────────


def interactive_menu():
    """Interactive menu when no CLI arguments are given."""
    print(f"\n{'=' * 70}")
    print(f"  SuperEllen / SuperAlice Diagnostics")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'=' * 70}")
    print(f"""
  [1] USB device scan          - Detect Opal Kelly FPGA boards
  [2] System diagnostics        - CPU, RAM, LabVIEW, NI services
  [3] Log sensor acquisition    - Monitor ONE sensor on THIS PC
  [4] Compare two sensor logs   - Merge logs from PC 1 and PC 2
  [5] Analyze .bin timestamps   - Compare dirs (post-copy to same PC)
  [6] SRAM stuck-bit analysis   - Check pixel masking SRAM patterns
  [7] Full diagnostic report    - Run everything
  [0] Exit
    """)

    try:
        choice = input("  Choice [0-7]: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n  Exiting.")
        return

    if choice == "0":
        return

    elif choice == "1":
        results = scan_usb_devices()
        print_usb_scan(results)

    elif choice == "2":
        system_diagnostics()

    elif choice == "3":
        data_dir = input("  .bin output directory for this sensor: ").strip()
        if not data_dir or not os.path.isdir(data_dir):
            print(f"  [!] Directory not found: {data_dir}")
            return
        name = input("  Sensor name [sensor1]: ").strip() or "sensor1"
        dur_input = input("  Duration in seconds [300]: ").strip()
        dur = int(dur_input) if dur_input else 300
        log_sensor(data_dir, sensor_name=name, duration=dur)

    elif choice == "4":
        log1 = input("  Sensor 1 log file (.json): ").strip()
        log2 = input("  Sensor 2 log file (.json): ").strip()
        if log1 and log2:
            if not os.path.isfile(log1):
                print(f"  [!] Not found: {log1}")
                return
            if not os.path.isfile(log2):
                print(f"  [!] Not found: {log2}")
                return
            compare_logs(log1, log2)
        else:
            print("  Both log files required.")

    elif choice == "5":
        dir1 = input("  Sensor 1 .bin directory: ").strip()
        dir2 = input("  Sensor 2 .bin directory: ").strip()
        if dir1 and dir2:
            for d in (dir1, dir2):
                if not os.path.isdir(d):
                    print(f"  [!] Not found: {d}")
                    return
            analyze_bin_timestamps(dir1, dir2)
        else:
            print("  Both directories required.")

    elif choice == "5":
        dir1 = input("  Sensor 1 .bin directory: ").strip()
        dir2 = input("  Sensor 2 .bin directory: ").strip()
        if dir1 and dir2:
            for d in (dir1, dir2):
                if not os.path.isdir(d):
                    print(f"  [!] Not found: {d}")
                    return
            analyze_bin_timestamps(dir1, dir2)
        else:
            print("  Both directories required.")

    elif choice == "6":
        sdir = input("  Directory containing sram_*.txt files: ").strip()
        if sdir and os.path.isdir(sdir):
            analyze_sram_patterns(pattern_dir=sdir)
        elif sdir:
            if os.path.isfile(sdir):
                analyze_sram_patterns(pattern_files=[sdir])
            else:
                print(f"  [!] Not found: {sdir}")
        else:
            print("  Directory path required.")

    elif choice == "7":
        dir1 = input("  Sensor 1 data dir (Enter to skip): ").strip() or None
        dir2 = input("  Sensor 2 data dir (Enter to skip): ").strip() or None
        sram = input("  SRAM pattern dir (Enter to skip): ").strip() or None
        full_diagnostic_report(dir1=dir1, dir2=dir2, sram_dir=sram)

    else:
        print(f"  Invalid choice: {choice}")
        return

    # Run again?
    print()
    try:
        again = input("  Run another diagnostic? [y/N]: ").strip().lower()
        if again in ("y", "yes"):
            interactive_menu()
    except (EOFError, KeyboardInterrupt):
        print("\n  Done.")


# ──────────────────────────────────────────────────────────
#  8. CLI ENTRY POINT
# ──────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="SuperEllen/SuperAlice Sensor Diagnostics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python sensor_diagnostics.py                            # Interactive menu
  python sensor_diagnostics.py --scan                     # USB device scan
  python sensor_diagnostics.py --system                   # System diagnostics
  python sensor_diagnostics.py --sram C:/patterns         # SRAM stuck-bit check

  Dual-PC acquisition logging workflow:
    PC 1:  python sensor_diagnostics.py --log C:/data/s1 --name sensor1
    PC 2:  python sensor_diagnostics.py --log D:/data/s2 --name sensor2
    (start LabVIEW acquisition on both PCs, Ctrl+C when done)
    (copy sensor2 .json log file from PC 2 to PC 1)
    PC 1:  python sensor_diagnostics.py --compare sensor1_log.json sensor2_log.json

  Post-acquisition analysis (after copying data to one PC):
    python sensor_diagnostics.py --analyze C:/data/s1 C:/data/s2
    python sensor_diagnostics.py --full --dirs C:/data/s1 C:/data/s2 --sram C:/patterns
        """,
    )

    parser.add_argument("--scan", action="store_true",
                        help="Scan for Opal Kelly USB devices")
    parser.add_argument("--system", action="store_true",
                        help="System diagnostics")
    parser.add_argument("--log", type=str, metavar="DIR",
                        help="Log .bin file creation for ONE sensor on THIS PC")
    parser.add_argument("--name", type=str, default="sensor",
                        help="Sensor name for log file (default: sensor)")
    parser.add_argument("--duration", type=int, default=300,
                        help="Log/monitor duration in seconds (default: 300)")
    parser.add_argument("--compare", nargs=2, metavar=("LOG1", "LOG2"),
                        help="Compare two sensor log .json files from separate PCs")
    parser.add_argument("--analyze", nargs=2, metavar=("DIR1", "DIR2"),
                        help="Analyze .bin timestamps (dirs on same PC after copy)")
    parser.add_argument("--sram", type=str, metavar="DIR",
                        help="Directory with sram_*.txt pattern files")
    parser.add_argument("--full", action="store_true",
                        help="Run full diagnostic report")
    parser.add_argument("--dirs", nargs=2, metavar=("DIR1", "DIR2"),
                        help="Data directories (use with --full)")

    args = parser.parse_args()

    # No arguments -> interactive menu
    if len(sys.argv) == 1:
        interactive_menu()
        return

    if args.scan:
        results = scan_usb_devices()
        print_usb_scan(results)

    if args.system:
        system_diagnostics()

    if args.log:
        log_sensor(args.log, sensor_name=args.name, duration=args.duration)

    if args.compare:
        compare_logs(args.compare[0], args.compare[1])

    if args.analyze:
        analyze_bin_timestamps(args.analyze[0], args.analyze[1])

    if args.sram:
        analyze_sram_patterns(pattern_dir=args.sram)

    if args.full:
        full_diagnostic_report(
            dir1=args.dirs[0] if args.dirs else None,
            dir2=args.dirs[1] if args.dirs else None,
            sram_dir=args.sram,
        )


if __name__ == "__main__":
    main()
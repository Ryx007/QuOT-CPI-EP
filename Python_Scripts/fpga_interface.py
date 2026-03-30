"""
SuperEllen CPI — FPGA Interface Layer
=======================================
Wraps the Opal Kelly FrontPanel SDK for communication with the SuperEllen
sensor boards. Each SuperEllen sensor has its own Opal Kelly FPGA module
and its own USB connection to a PC.

The SuperAlice board is a standalone clock/trigger distribution unit with
pre-loaded firmware and no USB connection. It is not controlled by this
software — it provides synchronisation hardware for both sensors via BNC.

Usage:
    # Real hardware (one instance per SuperEllen sensor)
    board = FPGABoard(serial='ABC123', bitfile='superellen.bit', config=cfg)

    # Mock for development
    board = MockFPGABoard(config=cfg)

Both implement the same interface (FPGAInterface protocol).
"""

import struct
import threading
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntFlag
from pathlib import Path
from typing import Optional

import numpy as np

from config import SystemConfig, FPGAEndpoints

logger = logging.getLogger(__name__)


# ── Status flag bits from WIRE_OUT_STATUS ────────────────────────────────────
class StatusFlags(IntFlag):
    CMD_DONE    = 0x0001
    RUNNING     = 0x0002
    WAITING     = 0x0004
    USB_ERROR   = 0x0008
    FIFO_OUT_EMPTY = 0x0010
    FIFO_IN_EMPTY  = 0x0020
    FIFO_OUT_WR    = 0x0040
    FIFO_IN_WR     = 0x0080
    FIFO_OUT_RD    = 0x0100
    FIFO_IN_RD     = 0x0200


@dataclass
class BoardStatus:
    """Parsed status from FPGA WireOut registers."""
    cmd_done: bool = False
    running: bool = False
    waiting: bool = False
    usb_error: bool = False
    frame_id: int = 0
    timestamp_s: float = 0.0
    data_rate_MBs: float = 0.0
    fifo_out_empty: bool = True
    fifo_in_empty: bool = True


# ── Abstract interface ──────────────────────────────────────────────────────
class FPGAInterface(ABC):
    """Protocol for FPGA board communication."""

    @abstractmethod
    def open(self) -> bool:
        """Open connection to the board. Returns True on success."""
        ...

    @abstractmethod
    def close(self):
        """Close connection and release resources."""
        ...

    @abstractmethod
    def configure(self, bitfile: str) -> bool:
        """Download bitfile to FPGA. Returns True on success."""
        ...

    @abstractmethod
    def start_acquisition(self):
        """Start data acquisition."""
        ...

    @abstractmethod
    def stop_acquisition(self):
        """Stop data acquisition."""
        ...

    @abstractmethod
    def read_data(self, size: int) -> Optional[bytes]:
        """Read raw data from BTPipeOut. Returns None on error."""
        ...

    @abstractmethod
    def get_status(self) -> BoardStatus:
        """Read current board status from WireOut registers."""
        ...

    @abstractmethod
    def set_wire(self, addr: int, value: int, mask: int = 0xFFFFFFFF):
        """Set a WireIn value."""
        ...

    @abstractmethod
    def fire_trigger(self, addr: int, bit: int):
        """Fire a TriggerIn."""
        ...

    @abstractmethod
    def reset_sram(self):
        """Reset SPAD enable SRAM to all-enabled."""
        ...

    @abstractmethod
    def write_sram(self, mask_array: np.ndarray):
        """Write pixel mask to SRAM (True = masked/disabled)."""
        ...

    @abstractmethod
    def set_voltages(self, vquench_mV: float, vspad_V: float, tdc_vctrl_V: float):
        """Set main reference voltages via DAC."""
        ...

    @abstractmethod
    def set_timing(self, reset_ns: float, gate_ns: float, eval_ns: float):
        """Set sensor timing parameters."""
        ...

    @abstractmethod
    def set_trigger_config(self, external: bool, rising: bool, delay_ps: float):
        """
        Configure the sensor's external sync / trigger input.

        Args:
            external: True  = lock to SuperAlice external clock (CPI operation).
                      False = use internal oscillator (standalone testing).
            rising:   True = trigger on rising edge, False = falling edge.
            delay_ps: fine delay in picoseconds applied to the trigger path.
        """
        ...

    @property
    @abstractmethod
    def is_open(self) -> bool:
        ...

    @property
    @abstractmethod
    def serial_number(self) -> str:
        ...


# ── Real FPGA board via Opal Kelly FrontPanel ────────────────────────────────
class FPGABoard(FPGAInterface):
    """
    Controls a SuperEllen sensor board through its Opal Kelly FrontPanel SDK.

    Each SuperEllen sensor has its own Opal Kelly FPGA and USB connection.
    The SuperAlice board is standalone and not controlled by this class.

    Thread safety: all API calls are serialized through self._lock.
    Different FPGABoard instances (different physical boards) can be
    used from different threads without cross-instance locking.
    """

    def __init__(self, serial: str = '', bitfile: str = '',
                 config: Optional[SystemConfig] = None):
        self._serial = serial
        self._bitfile = bitfile
        self._config = config or SystemConfig()
        self._ep = self._config.fpga
        self._lock = threading.Lock()
        self._dev = None
        self._opened = False

    def open(self) -> bool:
        try:
            import ok  # Opal Kelly FrontPanel Python module
        except ImportError:
            logger.error(
                "Opal Kelly FrontPanel SDK not found. "
                "Install the 'ok' package from the SDK download "
                "(Pins portal → FrontPanel SDK → API/Python/)."
            )
            return False

        with self._lock:
            self._dev = ok.okCFrontPanel()
            ret = self._dev.OpenBySerial(self._serial)
            if ret != ok.okCFrontPanel.NoError:
                logger.error(f"Failed to open device '{self._serial}': error {ret}")
                self._dev = None
                return False

            self._serial = self._dev.GetSerialNumber()
            info = ok.okTDeviceInfo()
            self._dev.GetDeviceInfo(info)
            logger.info(
                f"Opened {info.productName} "
                f"(serial={self._serial}, "
                f"firmware={info.firmwareMajor}.{info.firmwareMinor})"
            )
            self._opened = True
            return True

    def close(self):
        with self._lock:
            if self._dev is not None:
                self._dev.Close()
                self._dev = None
                self._opened = False

    def configure(self, bitfile: str = '') -> bool:
        bf = bitfile or self._bitfile
        with self._lock:
            if not self._dev:
                return False
            ret = self._dev.ConfigureFPGA(bf)
            if ret != 0:
                logger.error(f"ConfigureFPGA('{bf}') failed: error {ret}")
                return False
            if not self._dev.IsFrontPanelEnabled():
                logger.error("FrontPanel host interface not detected after configuration")
                return False
            logger.info(f"FPGA configured with {bf}")
            return True

    def start_acquisition(self):
        self.fire_trigger(self._ep.TRIG_IN_START, self._ep.BIT_START)
        logger.info("Acquisition started")

    def stop_acquisition(self):
        self.fire_trigger(self._ep.TRIG_IN_STOP, self._ep.BIT_STOP)
        logger.info("Acquisition stopped")

    def read_data(self, size: int) -> Optional[bytes]:
        buf = bytearray(size)
        with self._lock:
            if not self._dev:
                return None
            n = self._dev.ReadFromBlockPipeOut(
                self._ep.BTPIPE_OUT_DATA,
                self._ep.BTPIPE_BLOCK_SIZE,
                buf
            )
        if n < 0:
            logger.warning(f"BTPipeOut read error: {n}")
            return None
        return bytes(buf[:n]) if n > 0 else b''

    def get_status(self) -> BoardStatus:
        with self._lock:
            if not self._dev:
                return BoardStatus()
            self._dev.UpdateWireOuts()
            raw = self._dev.GetWireOutValue(self._ep.WIRE_OUT_STATUS)
            fid = self._dev.GetWireOutValue(self._ep.WIRE_OUT_FRAME_ID)
            ts_lo = self._dev.GetWireOutValue(self._ep.WIRE_OUT_TIMESTAMP_LO)
            ts_hi = self._dev.GetWireOutValue(self._ep.WIRE_OUT_TIMESTAMP_HI)
            rate = self._dev.GetWireOutValue(self._ep.WIRE_OUT_DATA_RATE)

        flags = StatusFlags(raw & 0x03FF)
        ts_ticks = (ts_hi << 32) | ts_lo
        ts_s = ts_ticks * 10e-9  # 100 MHz clock → 10 ns per tick

        return BoardStatus(
            cmd_done=bool(flags & StatusFlags.CMD_DONE),
            running=bool(flags & StatusFlags.RUNNING),
            waiting=bool(flags & StatusFlags.WAITING),
            usb_error=bool(flags & StatusFlags.USB_ERROR),
            frame_id=fid,
            timestamp_s=ts_s,
            data_rate_MBs=rate / 1e6,
            fifo_out_empty=bool(flags & StatusFlags.FIFO_OUT_EMPTY),
            fifo_in_empty=bool(flags & StatusFlags.FIFO_IN_EMPTY),
        )

    def set_wire(self, addr: int, value: int, mask: int = 0xFFFFFFFF):
        with self._lock:
            if not self._dev:
                return
            self._dev.SetWireInValue(addr, value, mask)
            self._dev.UpdateWireIns()

    def fire_trigger(self, addr: int, bit: int):
        with self._lock:
            if not self._dev:
                return
            self._dev.ActivateTriggerIn(addr, bit)

    def reset_sram(self):
        self.fire_trigger(self._ep.TRIG_IN_RESET_SRAM, self._ep.BIT_RESET_SRAM)

    def write_sram(self, mask_array: np.ndarray):
        """
        Write a 32×32 boolean mask to the SPAD SRAM.
        True = pixel DISABLED, False = pixel ENABLED.
        """
        assert mask_array.shape == (32, 32), "Mask must be 32×32"
        flat = mask_array.ravel().astype(np.uint8)
        # Write pixel-by-pixel (the FPGA may support bulk write via
        # a different mechanism — adjust based on firmware docs)
        for idx in range(1024):
            if flat[idx]:
                row, col = divmod(idx, 32)
                self.set_wire(self._ep.WIRE_IN_SRAM_ADDR, idx)
                self.set_wire(self._ep.WIRE_IN_SRAM_DATA, 0)  # 0 = disable
                self.fire_trigger(self._ep.TRIG_IN_WRITE_SRAM, self._ep.BIT_WRITE_SRAM)

    def set_voltages(self, vquench_mV: float, vspad_V: float, tdc_vctrl_V: float):
        # Voltage-to-DAC conversion is firmware-specific
        # Placeholder: assumes 12-bit DAC with known reference
        logger.info(f"Set voltages: Vquench={vquench_mV}mV, VSPAD={vspad_V}V, TDC={tdc_vctrl_V}V")
        # Implementation depends on the DAC address mapping in firmware

    def set_timing(self, reset_ns: float, gate_ns: float, eval_ns: float):
        logger.info(f"Set timing: reset={reset_ns}ns, gate={gate_ns}ns, eval={eval_ns}ns")
        # Encode timing values into WireIn register format per firmware spec

    def set_trigger_config(self, external: bool, rising: bool, delay_ps: float):
        config_word = 0
        if external:
            config_word |= 0x01  # bit 0: lock to SuperAlice external clock
        if rising:
            config_word |= 0x02  # bit 1: trigger on rising edge
        delay_code = int(delay_ps / 50)  # assume 50ps step size
        config_word |= (delay_code & 0xFF) << 8
        self.set_wire(self._ep.WIRE_IN_TRIGGER_CONFIG, config_word)
        mode = "external sync (SuperAlice clock)" if external else "internal oscillator"
        edge = "rising" if rising else "falling"
        logger.info(f"Trigger [{self._serial}]: {mode}, {edge} edge, delay={delay_ps}ps")

    @property
    def is_open(self) -> bool:
        return self._opened

    @property
    def serial_number(self) -> str:
        return self._serial


# ── Shared mock clock (simulates SuperAlice clock distribution) ─────────
# Both mock sensors reference this common start time so their timestamps
# are synchronised, just as the real SuperAlice synchronises both sensors.
_mock_shared_clock_origin: float = 0.0


def _get_mock_clock_origin() -> float:
    """Get or initialise the shared mock clock origin."""
    global _mock_shared_clock_origin
    if _mock_shared_clock_origin == 0.0:
        _mock_shared_clock_origin = time.time()
    return _mock_shared_clock_origin


def _reset_mock_clock():
    """Reset the shared mock clock (call when starting acquisition)."""
    global _mock_shared_clock_origin
    _mock_shared_clock_origin = time.time()


# ── Mock FPGA board for development without hardware ────────────────────────
class MockFPGABoard(FPGAInterface):
    """
    Simulates a SuperEllen sensor board generating synthetic SPAD data.
    Produces realistic zero-suppressed frames with configurable photon rate.

    Both mock sensors share a common clock origin (simulating the SuperAlice
    clock distribution), so their frame timestamps are synchronised and
    frame matching produces exact pairs — just like the real hardware.
    """

    def __init__(self, sensor_id: int = 1,
                 photon_rate: float = 50.0,
                 config: Optional[SystemConfig] = None,
                 stuck_pixel: Optional[tuple] = None):
        """
        Args:
            sensor_id: 1 or 2 (for labeling)
            photon_rate: average detected photons per frame
            stuck_pixel: (row, col) tuple for a stuck pixel (simulates Sensor 2 bug)
        """
        self._sensor_id = sensor_id
        self._serial = f'MOCK-SENSOR{sensor_id}'
        self._photon_rate = photon_rate
        self._config = config or SystemConfig()
        self._stuck_pixel = stuck_pixel
        self._opened = False
        self._running = False
        self._frame_counter = 0
        self._start_time = 0.0
        self._lock = threading.Lock()

        # Create a spatial intensity pattern (Gaussian spot)
        y, x = np.mgrid[0:32, 0:32]
        cx, cy = 16 + sensor_id * 2, 16 - sensor_id  # slightly offset per sensor
        self._intensity = np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * 5**2))
        self._intensity /= self._intensity.sum()

    def open(self) -> bool:
        self._opened = True
        logger.info(f"Mock board {self._serial} opened")
        return True

    def close(self):
        self._running = False
        self._opened = False

    def configure(self, bitfile: str = '') -> bool:
        logger.info(f"Mock board configured (bitfile ignored)")
        return True

    def start_acquisition(self):
        self._running = True
        self._start_time = _get_mock_clock_origin()
        self._frame_counter = 0

    def stop_acquisition(self):
        self._running = False

    def read_data(self, size: int) -> Optional[bytes]:
        """Generate synthetic compressed data matching the SuperEllen binary format."""
        if not self._running:
            return b''

        time.sleep(0.005)  # simulate ~5ms USB transfer latency

        # Generate a chunk of ~100 frames
        n_frames = min(100, size // 50)
        if n_frames == 0:
            return b''

        parts = []

        # Header: frame count
        parts.append(struct.pack('<I', n_frames))

        # Frame IDs
        frame_ids = np.arange(self._frame_counter,
                              self._frame_counter + n_frames, dtype=np.uint32)
        parts.append(frame_ids.tobytes())
        self._frame_counter += n_frames

        # Timestamps (100 MHz clock ticks since start)
        elapsed = time.time() - self._start_time
        base_tick = int(elapsed * 1e8)
        timestamps = np.array([base_tick + i * 1000 for i in range(n_frames)],
                              dtype=np.uint64)
        parts.append(timestamps.tobytes())

        # Generate pixel data for each frame
        all_pixel_counts = []
        all_rows = []
        all_cols = []
        all_tdcs = []

        for _ in range(n_frames):
            # Poisson-distributed photon count
            n_photons = max(0, np.random.poisson(self._photon_rate))

            # Sample pixel positions from intensity distribution
            flat_idx = np.random.choice(1024, size=n_photons, p=self._intensity.ravel())
            rows = (flat_idx // 32).astype(np.uint8)
            cols = (flat_idx % 32).astype(np.uint8)

            # TDC values: Gaussian distribution centered at ~128 with spread ~20
            tdcs = np.clip(np.random.normal(128, 20, n_photons), 1, 254).astype(np.uint8)

            # Inject stuck pixel if configured
            if self._stuck_pixel is not None:
                sr, sc = self._stuck_pixel
                rows = np.append(rows, sr)
                cols = np.append(cols, sc)
                tdcs = np.append(tdcs, np.random.randint(1, 255, dtype=np.uint8))
                n_photons += 1

            all_pixel_counts.append(n_photons)
            all_rows.append(rows)
            all_cols.append(cols)
            all_tdcs.append(tdcs)

        # Pixel counts per frame
        pixel_counts = np.array(all_pixel_counts, dtype=np.uint32)
        parts.append(pixel_counts.tobytes())

        # Concatenated pixel data
        if all_rows:
            parts.append(np.concatenate(all_rows).tobytes())
            parts.append(np.concatenate(all_cols).tobytes())
            parts.append(np.concatenate(all_tdcs).tobytes())

        return b''.join(parts)

    def get_status(self) -> BoardStatus:
        return BoardStatus(
            cmd_done=not self._running,
            running=self._running,
            waiting=not self._running,
            usb_error=False,
            frame_id=self._frame_counter,
            timestamp_s=time.time() - self._start_time if self._running else 0,
            data_rate_MBs=self._photon_rate * 3 * 100000 / 1e6 if self._running else 0,
        )

    def set_wire(self, addr, value, mask=0xFFFFFFFF):
        logger.debug(f"Mock SetWireIn(0x{addr:02X}, 0x{value:04X})")

    def fire_trigger(self, addr, bit):
        logger.debug(f"Mock ActivateTriggerIn(0x{addr:02X}, {bit})")

    def reset_sram(self):
        logger.info("Mock SRAM reset")

    def write_sram(self, mask_array):
        masked_count = mask_array.sum()
        logger.info(f"Mock SRAM write: {masked_count} pixels masked")

    def set_voltages(self, vquench_mV, vspad_V, tdc_vctrl_V):
        logger.info(f"Mock voltages: Vq={vquench_mV}mV, Vs={vspad_V}V, Tdc={tdc_vctrl_V}V")

    def set_timing(self, reset_ns, gate_ns, eval_ns):
        logger.info(f"Mock timing: reset={reset_ns}ns, gate={gate_ns}ns, eval={eval_ns}ns")

    def set_trigger_config(self, external, rising, delay_ps):
        logger.info(f"Mock trigger: ext={external}, rising={rising}, delay={delay_ps}ps")

    @property
    def is_open(self):
        return self._opened

    @property
    def serial_number(self):
        return self._serial


# ── Board manager: handles dual-board enumeration and assignment ────────────
class BoardManager:
    """
    Manages one or two SuperEllen sensor boards (each with its own Opal
    Kelly FPGA and USB connection).

    Hardware topology:
        SuperAlice (standalone, no USB) provides clock via BNC to both sensors.
        Each SuperEllen sensor has its own Opal Kelly USB → PC connection.
        Currently two PCs are used; this software can run both from one PC.
    """

    def __init__(self, config: SystemConfig, mock: bool = False):
        self.config = config
        self.mock = mock
        self.board_a: Optional[FPGAInterface] = None  # Sensor 1
        self.board_b: Optional[FPGAInterface] = None  # Sensor 2

    def discover_and_open(self) -> int:
        """
        Discover connected SuperEllen boards and open them.
        Returns the number of boards successfully opened.
        """
        if self.mock:
            _reset_mock_clock()  # shared clock origin for both mock sensors
            self.board_a = MockFPGABoard(
                sensor_id=1, photon_rate=50.0, config=self.config
            )
            self.board_b = MockFPGABoard(
                sensor_id=2, photon_rate=50.0, config=self.config,
                stuck_pixel=(16, 24)  # simulate the known stuck pixel
            )
            self.board_a.open()
            self.board_b.open()
            return 2

        # Real hardware: enumerate via FrontPanel SDK
        try:
            import ok
            devices = ok.FrontPanelDevices()
            count = devices.GetCount()
            logger.info(f"Found {count} Opal Kelly device(s)")

            if count == 0:
                return 0

            # Open first device as Sensor 1
            serial_a = self.config.board_a_serial or devices.GetSerial(0)
            self.board_a = FPGABoard(serial=serial_a, config=self.config)
            if not self.board_a.open():
                self.board_a = None
                return 0

            # Open second device as Sensor 2 if available
            if count >= 2:
                serial_b = self.config.board_b_serial or devices.GetSerial(1)
                self.board_b = FPGABoard(serial=serial_b, config=self.config)
                if not self.board_b.open():
                    self.board_b = None
                    return 1

            return count

        except ImportError:
            logger.error("Opal Kelly SDK not installed — falling back to mock mode")
            self.mock = True
            return self.discover_and_open()

    def close_all(self):
        if self.board_a:
            self.board_a.close()
        if self.board_b:
            self.board_b.close()

    @property
    def dual_sensor(self) -> bool:
        return self.board_a is not None and self.board_b is not None

"""
SuperEllen CPI Acquisition System — Configuration
===================================================
Default parameters extracted from lvSuperEllenNew.vi LabView front panel.
All values match the screenshots of the running LabView application.

Hierarchy:
    SENSOR_DEFAULTS   — per-sensor hardware parameters
    TIMING_DEFAULTS   — timing/trigger settings
    ADVANCED_DEFAULTS — low-level DAC/trimmer/current references
    ACQ_DEFAULTS      — acquisition and display parameters
    GUI_DEFAULTS      — GUI layout and refresh settings
    FPGA_ENDPOINTS    — Opal Kelly WireIn/WireOut/Pipe address map
"""

from dataclasses import dataclass, field
from typing import Optional
import yaml
from pathlib import Path


# ── Sensor hardware parameters (from Controls & Advanced Controls tabs) ──────
@dataclass
class SensorDefaults:
    # Main reference voltages (Controls tab, right side)
    vquench_dac2_mV: float = 200.0       # Vquench (DAC2)
    vspad_V: float = 21.30               # VSPAD bias voltage
    tdc_vctrl_dac5_V: float = 2.24       # TdcVctrl (DAC5) — sets TDC speed

    # Other reference voltages (Advanced Controls tab)
    vclamp_dac1_V: float = 2.2           # Vclamp (DAC1)
    actmon_vcn_dac3_V: float = 1.5       # ActMonVcn (DAC3)
    actmon_vcp_dac4_mV: float = 300.0    # ActMonVcp (DAC4)

    # Current references (Advanced Controls tab)
    iref1_uA: float = 6.0
    iref2_uA: float = 6.0
    actmon_ipix_iref0_uA: float = 17.0
    actmon_ib_iref3_uA: float = 10.0
    irow_empty_iref4_uA: float = 6.0

    # Sensor timing (Advanced Controls tab)
    watchdog_time_us: float = 10.0
    gate_time_ns: float = 50.0
    eval_time_ns: float = 700.0
    row_skip_on: bool = True

    # Sensor pad configuration (Advanced Controls tab)
    drive_strength: int = 5
    slew: int = 1

    # Pixel array
    n_rows: int = 32
    n_cols: int = 32
    pixel_pitch_um: float = 44.64
    tdc_bits: int = 8
    tdc_range: int = 255                  # max TDC code (0-254 valid, 255=overflow)
    tdc_resolution_ps: float = 205.0      # ~205 ps LSB


# ── Timing and trigger configuration (Controls tab) ─────────────────────────
@dataclass
class TimingDefaults:
    # Sensor timing group
    reset_time_ns: float = 100.0
    laser_pulse_width_ns: float = 50.0

    # Output trigger to laser
    laser_to_gate_delay_ns: float = 10.0

    # Input trigger from reference (SuperAlice clock input)
    external_sync: bool = False           # "No external sync" in LabView (default)
    ext_polarity_rising: bool = True      # "Rising" polarity
    ext_delay_ps: float = 300.0

    # ── Synchronisation architecture ──
    # A standalone SuperAlice board (firmware pre-loaded, no USB connection
    # to any PC) provides the common clock and gate signals to both
    # SuperEllen sensors via BNC cables:
    #
    #   SuperAlice LASER (BNC)     → T-split → Sensor 1 & Sensor 2
    #   SuperAlice CLK SYNCH OUT   → BNC     → one sensor
    #   SuperAlice CLK SYNCH IN    → BNC     → other sensor
    #
    # Both sensors receive the same frame clock from the SuperAlice,
    # so their uint64 frame timestamps are inherently synchronised.
    # Frame matching in software is exact (timestamp equality).
    #
    # Each SuperEllen sensor has its own Opal Kelly FPGA and its own
    # USB connection to a PC. Currently two PCs are used (one per sensor);
    # this software can consolidate both onto a single PC.
    #
    # The "external sync" setting controls whether the SuperEllen sensor
    # locks to the SuperAlice clock (True = normal CPI operation) or
    # runs on its own internal oscillator (False = standalone testing).


# ── Advanced controls: DAC and digital trimmer settings ─────────────────────
@dataclass
class AdvancedDefaults:
    # Digital trimmers (Advanced Controls tab)
    digtrim_sel: str = 'A'
    digtrim_addr: int = 40
    digtrim_cmd: int = 0
    digtrim_val: int = 100

    # DAC controls (Advanced Controls tab)
    dac_sel: str = 'A'
    dac_addr: int = 0
    dac_cmd: int = 3
    dac_val: int = 100

    # Library path (Advanced Controls tab)
    # Points to the Opal Kelly FrontPanel LabView wrapper DLLs
    labview_library_path: str = r'C:\Users\Quantumoptics\Desktop\OkSuperEllen\LabView_library'

    # LED controls
    leds_off: bool = True


# ── Acquisition parameters (Controls tab, bottom section) ───────────────────
@dataclass
class AcquisitionDefaults:
    # Frame skip (zero-suppression threshold)
    skip_frames: bool = False             # "Skip frames OFF" in LabView
    min_photons: int = 2                  # minimum photons to keep frame

    # Save data
    save_data: bool = False               # "Save data OFF" in LabView
    save_dir: str = ''
    save_prefix: str = 'SuperEllen_zip'

    # Accumulation display
    num_accumulations: int = 10000        # "Num. of accum." for photon count map
    clamp_value: int = 1000               # max display value for heatmap

    # Photon counts over time (Tab 2)
    frames_per_sample: int = 1000         # "Number of frames to accumulate per sample"

    # DCR measurement
    dcr_observation_time_ms: float = 1.0

    # Per-pixel histogram
    default_pixel_row: int = 0
    default_pixel_col: int = 0


# ── GUI layout and refresh timing ───────────────────────────────────────────
@dataclass
class GUIDefaults:
    display_refresh_ms: int = 100         # GUI update interval (10 fps)
    heatmap_colormap: str = 'inferno'
    histogram_bins: int = 255
    window_title: str = 'SuperEllen CPI Acquisition System'
    window_width: int = 1500
    window_height: int = 800


# ── Opal Kelly FrontPanel endpoint address map ──────────────────────────────
# These must match the SuperEllen Opal Kelly FPGA firmware register definitions.
# The SuperAlice is a standalone clock board and is not addressed by this software.
@dataclass
class FPGAEndpoints:
    """
    Opal Kelly FrontPanel endpoint address map for the SuperEllen FPGA.

    Each SuperEllen sensor board has its own Opal Kelly FPGA with these
    endpoints. The SuperAlice board is standalone (no USB) and is not
    controlled by the FrontPanel SDK.

    WireIn  addresses: 0x00 – 0x1F  (host → FPGA, latched)
    WireOut addresses: 0x20 – 0x3F  (FPGA → host, latched)
    TriggerIn         : 0x40 – 0x5F  (host → FPGA, edge-sensitive)
    TriggerOut        : 0x60 – 0x7F  (FPGA → host, edge-sensitive)
    PipeOut           : 0x80 – 0x9F  (FPGA → host, streaming)
    BTPipeOut         : 0xA0 – 0xBF  (FPGA → host, block-throttled)

    NOTE: The actual addresses must be confirmed from the SuperEllen
    Opal Kelly firmware source. The values below are best-guess
    assignments based on the LabView block diagram structure.
    """
    # ── WireIn (control registers) ──
    WIRE_IN_CONTROL         : int = 0x00   # start/stop/reset bits
    WIRE_IN_TIMING          : int = 0x01   # reset_time, gate_time encoding
    WIRE_IN_TRIGGER_CONFIG  : int = 0x02   # ext sync enable, polarity, delay
    WIRE_IN_SRAM_DATA       : int = 0x03   # SRAM pixel mask data
    WIRE_IN_SRAM_ADDR       : int = 0x04   # SRAM pixel mask address
    WIRE_IN_DAC_DATA        : int = 0x05   # DAC configuration word
    WIRE_IN_DIGTRIM_DATA    : int = 0x06   # digital trimmer config
    WIRE_IN_THRESHOLD       : int = 0x07   # min_photons for frame skip

    # ── WireOut (status registers) ──
    WIRE_OUT_STATUS         : int = 0x20   # running, waiting, cmd_done, usb_error
    WIRE_OUT_FRAME_ID       : int = 0x21   # current frame ID
    WIRE_OUT_TIMESTAMP_LO   : int = 0x22   # frame timestamp low 32 bits
    WIRE_OUT_TIMESTAMP_HI   : int = 0x23   # frame timestamp high 32 bits
    WIRE_OUT_DATA_RATE      : int = 0x24   # measured data rate
    WIRE_OUT_FIFO_STATUS    : int = 0x25   # FIFO flags (empty, full, etc.)

    # ── TriggerIn ──
    TRIG_IN_START           : int = 0x40   # bit 0: start acquisition
    TRIG_IN_STOP            : int = 0x40   # bit 1: stop acquisition
    TRIG_IN_RESET_SRAM      : int = 0x40   # bit 2: reset SRAM
    TRIG_IN_WRITE_SRAM      : int = 0x40   # bit 3: write SRAM
    TRIG_IN_DCR_START       : int = 0x40   # bit 4: start DCR measurement
    TRIG_IN_DAC_WRITE       : int = 0x41   # bit 0: commit DAC write
    TRIG_IN_DIGTRIM_WRITE   : int = 0x41   # bit 1: commit trimmer write

    # Trigger bit indices within the trigger address
    BIT_START               : int = 0
    BIT_STOP                : int = 1
    BIT_RESET_SRAM          : int = 2
    BIT_WRITE_SRAM          : int = 3
    BIT_DCR_START           : int = 4

    # ── BTPipeOut (data streaming) ──
    BTPIPE_OUT_DATA         : int = 0xA0   # main data stream
    BTPIPE_BLOCK_SIZE       : int = 1024   # block size in bytes


# ── Pixel mask for known bad pixels ────────────────────────────────────────
@dataclass
class PixelMask:
    """Known bad pixels to be masked in software during processing."""
    sensor_2_stuck_pixels: list = field(default_factory=lambda: [(16, 24)])


# ── Master configuration container ──────────────────────────────────────────
@dataclass
class SystemConfig:
    sensor: SensorDefaults = field(default_factory=SensorDefaults)
    timing: TimingDefaults = field(default_factory=TimingDefaults)
    advanced: AdvancedDefaults = field(default_factory=AdvancedDefaults)
    acquisition: AcquisitionDefaults = field(default_factory=AcquisitionDefaults)
    gui: GUIDefaults = field(default_factory=GUIDefaults)
    fpga: FPGAEndpoints = field(default_factory=FPGAEndpoints)
    pixel_mask: PixelMask = field(default_factory=PixelMask)

    # Board identification (each SuperEllen sensor has its own Opal Kelly FPGA)
    board_a_serial: str = ''              # Opal Kelly serial for Sensor 1
    board_b_serial: str = ''              # Opal Kelly serial for Sensor 2
    bitfile_path: str = ''                # SuperEllen Opal Kelly FPGA bitfile
    # Note: The SuperAlice board has its firmware pre-loaded and does not
    # connect to any PC. Only the SuperEllen Opal Kelly FPGAs are configured
    # from the PC via the FrontPanel SDK.

    def save(self, path: str):
        """Save configuration to YAML file."""
        import dataclasses
        d = dataclasses.asdict(self)
        with open(path, 'w') as f:
            yaml.dump(d, f, default_flow_style=False, sort_keys=False)

    @classmethod
    def load(cls, path: str) -> 'SystemConfig':
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            d = yaml.safe_load(f)
        # Reconstruct nested dataclasses
        cfg = cls()
        if d:
            for section_name, section_cls in [
                ('sensor', SensorDefaults), ('timing', TimingDefaults),
                ('advanced', AdvancedDefaults), ('acquisition', AcquisitionDefaults),
                ('gui', GUIDefaults), ('fpga', FPGAEndpoints),
                ('pixel_mask', PixelMask),
            ]:
                if section_name in d and d[section_name]:
                    setattr(cfg, section_name, section_cls(**d[section_name]))
            for key in ('board_a_serial', 'board_b_serial', 'bitfile_path'):
                if key in d:
                    setattr(cfg, key, d[key])
        return cfg


# ── Convenience: default config instance ────────────────────────────────────
DEFAULT_CONFIG = SystemConfig()

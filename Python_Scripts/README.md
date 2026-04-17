# SuperEllen CPI Acquisition System

**Unified data acquisition, processing, and coincidence analysis for Correlation Plenoptic Imaging with entangled photons.**

Developed at the Quantum Optics Technologies (QuOT) Laboratory, Dipartimento Interateneo di Fisica, Università degli Studi di Bari Aldo Moro. Funded under NQSTI — National Quantum Science and Technology Institute (PE0000023, Spoke 4), PNRR / NextGenerationEU.

---

## Overview

This software replaces the existing LabView acquisition interface (`lvSuperEllenNew.vi`) and MATLAB processing script (`ReadZipData.m`) with a single, unified Python application for controlling dual SuperEllen 32×32 SPAD sensor arrays. Each sensor has its own Opal Kelly FPGA and USB connection to a PC. A standalone SuperAlice board (firmware pre-loaded, no USB) distributes a common clock to both sensors via BNC for frame synchronisation.

The system is designed for a CPI experiment using entangled photon pairs from Type-II spontaneous parametric down-conversion (SPDC) in a 5 mm BBO crystal (405 nm pump → 810 nm degenerate signal/idler). Sensor S_a records the spatial (ghost) image while sensor S_b records the angular (source) image; second-order correlations between the two sensors enable diffraction-limited plenoptic refocusing with a depth of field that degrades only as the square root of the defocus distance.

The application provides real-time acquisition and display, timestamp-based frame matching, TDC coincidence analysis, frame-by-frame inspection of individual photon events, and offline batch processing of saved data files — all from a single interface that can be built into a standalone `.exe` for distribution.

---

## Experimental context

The CPI optical setup uses the following components:

| Component | Specification |
|---|---|
| Pump laser | Coherent OBIS LX 405 nm (CW) |
| Nonlinear crystal | BBO, 5 mm, Type-II phase matching (41.8° cut) |
| Degenerate wavelength | 810 nm (signal and idler) |
| Detectors | 2× SuperEllen (FBK) 32×32 SPAD arrays |
| Pixel pitch | 44.64 µm |
| Fill factor | 19.48% |
| TDC resolution | ~205 ps (8-bit, tunable 200–300 ps) |
| PDE at 810 nm | 0.8% |
| FPGA controller | SuperEllen Opal Kelly module (per sensor) + SuperAlice clock board (standalone) |
| Interface | USB 2.0 (XEM6010) or USB 3.0 (XEM6310) via FrontPanel SDK |
| Collection optics | 2-inch achromatic doublets, f = 150 mm |
| Demagnification | ~1/3 to 1/6 (pixel-limited regime) |

At 0.8% PDE and 19.48% fill factor, coincident detection of both signal and idler photons in the same frame is an extremely rare event. The frame browser and coincidence analysis tools in this software are specifically designed to find and characterise these events amid a background of empty frames and single-photon detections.

---

## Features

**Data acquisition**
- Direct FPGA control via the Opal Kelly FrontPanel Python SDK
- Dual-sensor operation from a single PC (both boards on separate USB controllers)
- All sensor parameters accessible: timing, voltages, SRAM pixel mask, DAC/trimmer configuration
- Synchronisation via standalone SuperAlice clock distribution board (BNC)
- Mock mode for GUI development and testing without hardware

**Real-time display**
- Live 32×32 intensity heatmaps for both sensors
- Per-pixel TDC histogram with selectable pixel coordinates
- Photon count time-series monitoring
- Frame rate, data rate, and FIFO status indicators
- All LabView front panel controls replicated (three original tabs preserved)

**Coincidence analysis**
- Full-array TDC coincidence matrix (255×255) accumulated across matched frames
- Per-pixel-pair coincidence matrix with configurable pixel selection
- ΔT histogram for temporal coincidence characterisation
- Coincidence-to-Accidentals Ratio (CAR) computation

**Frame-level analysis**
- Indexed random access to any individual frame by frame ID or sequential index
- Side-by-side sensor pixel maps showing exactly which pixels fired and their TDC codes
- Per-frame coincidence detection with configurable TDC window (default ±10 codes ≈ ±2 ns)
- Frame pair classification: empty, single_a, single_b, no_coincidence, coincidence
- "Jump to next coincidence" navigation through the frame sequence
- Running statistics with classification breakdown, rolling coincidence rate, and CAR
- Spatial coincidence map showing which pixels on S_a participate in correlated events
- Export individual frame pairs to CSV or ranges to HDF5

**Offline batch processing**
- Reads the same `SuperEllen_zip*.bin` files produced by the LabView system
- Performs the complete `ReadZipData.m` processing pipeline in Python
- Outputs intensity maps, TDC histograms, and coincidence matrices to HDF5

**Software-side pixel masking**
- Filters out the known stuck SRAM bit at pixel (16, 24) on Sensor 2
- Configurable mask loaded from file or calibration dark frames
- Applied at the earliest pipeline stage, before coincidence accumulation

**Packaging**
- PyInstaller spec file and build script for producing a standalone Windows `.exe`
- No Python installation required on target machines
- Graceful fallback to mock mode when the Opal Kelly SDK is not present

---

## Project structure

```
superellen_cpi/
├── main.py                  Entry point (GUI and offline modes)
├── config.py                Configuration dataclasses with LabView-matched defaults
├── fpga_interface.py        Opal Kelly FrontPanel wrapper + MockFPGA for testing
├── data_processor.py        Binary parser, frame matcher, coincidence engine
├── frame_analysis.py        Frame store, per-frame coincidence analyser, statistics
├── gui_main.py              PySide6 GUI (Controls, Counts, Advanced tabs)
├── frame_browser_tab.py     Frame browser GUI tab
├── requirements.txt         Python dependencies
├── superellen_cpi.spec      PyInstaller build specification
├── build.bat                One-click Windows build script
├── BUILD.md                 Build and packaging documentation
└── README.md                This file
```

---

## Installation

### Prerequisites

- Python 3.10, 3.11, or 3.12 (Numba does not yet support 3.13)
- pip (included with Python)
- Opal Kelly FrontPanel SDK (for hardware mode; not required for mock mode or offline analysis)

### Setup

```bash
# Clone or copy the project
cd superellen_cpi

# Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### Opal Kelly FrontPanel SDK (hardware mode only)

1. Download the FrontPanel SDK from the Opal Kelly Pins portal (requires registration).
2. Install the SDK following Opal Kelly's instructions.
3. Install the Python module:
   ```bash
   pip install path/to/FrontPanelSDK/API/Python/x64/ok-<version>-py3-none-any.whl
   ```
4. On Linux, add the SDK library directory to `LD_LIBRARY_PATH`.

The application detects the SDK at runtime and falls back to mock mode if it is not found.

---

## Usage

### GUI mode (default)

```bash
# Mock mode — simulated sensors, no hardware required
python main.py --mock

# Hardware mode — connects to real SuperEllen sensor boards
python main.py --hardware

# Specify board serial numbers and bitfile
python main.py --hardware --board-a ABC123 --board-b DEF456 --bitfile superellen.bit

# Load a saved configuration
python main.py --config my_experiment.yaml
```

The GUI opens with four tabs:

1. **Controls** — Start/stop acquisition, sensor timing, trigger configuration, reference voltages, SRAM pixel mask, live intensity heatmap, TDC histogram, and frame metadata. Replicates the LabView Controls tab.
2. **Photon counts over time** — Dual time-series plots of photon rate per sensor with configurable accumulation period. Replicates the LabView Photon counts tab.
3. **Frame browser** — Step through individual matched frame pairs, inspect pixel maps side by side, view coincidence event details, navigate directly to frames containing coincidences, and monitor running coincidence statistics.
4. **Advanced controls** — Low-level DAC, digital trimmer, sensor pad, and FIFO status controls. Replicates the LabView Advanced Controls tab.

### Offline batch processing

```bash
# Process saved .bin files from both sensors
python main.py --offline --dir-a path/to/sensor_1/ --dir-b path/to/sensor_2/

# Limit the number of files to process
python main.py --offline --dir-a sensor_1/ --dir-b sensor_2/ --max-files-a 37 --max-files-b 30
```

This runs the full processing pipeline equivalent to `ReadZipData.m` and saves results to `cpi_results.h5` containing: intensity maps for both sensors, TDC histograms, and the full-array and per-pixel coincidence matrices.

### Command-line reference

| Argument | Description |
|---|---|
| `--mock` | Use simulated FPGA boards (default) |
| `--hardware` | Use real FPGA hardware |
| `--board-a SERIAL` | Opal Kelly serial number for Sensor 1 |
| `--board-b SERIAL` | Opal Kelly serial number for Sensor 2 |
| `--bitfile PATH` | SuperAlice FPGA bitfile path |
| `--config PATH` | Load configuration from YAML file |
| `--offline` | Offline processing of saved `.bin` files |
| `--dir-a PATH` | Sensor 1 data directory (offline mode) |
| `--dir-b PATH` | Sensor 2 data directory (offline mode) |
| `--max-files-a N` | Maximum files to read from Sensor 1 |
| `--max-files-b N` | Maximum files to read from Sensor 2 |
| `--log-level LEVEL` | Logging verbosity: DEBUG, INFO, WARNING, ERROR |

---

## Data format

The SuperAlice FPGA firmware writes compressed binary files (`SuperEllen_zip*.bin`) containing variable-length chunks. Each chunk is structured as:

| Field | Type | Count | Description |
|---|---|---|---|
| `frame_count` | uint32 | 1 | Number of frames in this chunk |
| `frame_ids` | uint32 | frame_count | Sequential frame identifiers |
| `timestamps` | uint64 | frame_count | FPGA clock ticks (100 MHz → 10 ns resolution) |
| `pixel_counts` | uint32 | frame_count | Number of detected photons per frame |
| `rows` | uint8 | Σ pixel_counts | Row addresses of detected photons |
| `cols` | uint8 | Σ pixel_counts | Column addresses of detected photons |
| `tdcs` | uint8 | Σ pixel_counts | TDC codes (~205 ps per code) |

Frames with zero detected photons are omitted (zero-suppression). The `rows`, `cols`, and `tdcs` arrays are concatenated across all frames in the chunk; the `pixel_counts` array encodes how many events belong to each frame.

---

## Synchronisation architecture

For coincidence detection in CPI, both sensors must share a common time reference. This is provided by a standalone SuperAlice board that acts as a dedicated clock distribution and gate generation unit.

The SuperAlice board has its firmware pre-loaded and does not connect to any PC via USB. It provides three BNC outputs:

- **LASER**: a gate/trigger signal that is T-split and delivered to both SuperEllen sensors simultaneously, ensuring they open their SPAD gates at the same moment within each frame.
- **CLK SYNCH OUT**: a clock synchronisation signal connected via BNC to one SuperEllen sensor.
- **CLK SYNCH IN**: a clock synchronisation signal connected via BNC to the other SuperEllen sensor.

Each SuperEllen sensor has its own Opal Kelly FPGA module and its own USB connection. Currently two separate PCs are used (one per sensor), each running an independent instance of the LabView VI. The data is merged offline using the MATLAB script. This software can consolidate both sensors onto a single PC, with both Opal Kelly USB devices controlled from one application.

Because both sensors receive their frame clock from the same SuperAlice board, their `uint64` frame timestamps are inherently synchronised. Frame matching in software is exact (timestamp equality) — no tolerance-based matching or drift compensation is required.

When "External sync" is selected in the GUI, both sensors lock to the SuperAlice clock. When "No external sync" is selected (for standalone testing, DCR maps, or TDC calibration), each sensor runs on its own internal oscillator. The internal oscillator mode is not suitable for coincidence detection because the independent crystal oscillators will drift apart.

The laser (Coherent OBIS LX 405 nm) runs in CW mode for SPDC pumping and does not participate in the trigger chain. The LASER BNC output from the SuperAlice provides SPAD gating timing, not laser modulation.

---

## Known hardware issues

**Sensor 2 — stuck SRAM bit at pixel (16, 24).** A single stuck-at-1 bit in the SPAD enable SRAM causes pixel (16, 24) to report a detection on every frame regardless of actual photon activity. This defeats zero-suppression for that pixel, inflating the data volume from Sensor 2 and creating a progressive throughput asymmetry between the two sensors as the FPGA's USB arbiter becomes contended. The software applies a pixel mask that discards events from (16, 24) at the earliest pipeline stage. The permanent fix requires an FPGA firmware modification to add a secondary pixel mask in the FSM-B readout state machine.

---

## Configuration

All instrument parameters are stored in YAML configuration files. The defaults match the values visible in the LabView front panel screenshots. To generate a default configuration file:

```python
from config import SystemConfig
SystemConfig().save('my_config.yaml')
```

Key configuration sections: `sensor` (voltages, timing, pixel array parameters), `timing` (trigger mode, external sync, delays), `advanced` (DAC addresses, trimmer values, current references), `acquisition` (frame skip threshold, accumulation counts, save directory), `gui` (refresh rate, colormap, window dimensions), `fpga` (Opal Kelly endpoint address map), and `pixel_mask` (bad pixel coordinates for software masking).

The FPGA endpoint addresses in the default configuration are best-guess assignments based on the LabView block diagram structure. They must be verified against the actual SuperEllen Opal Kelly FPGA firmware source before hardware deployment.

---

## Building a standalone executable

```bash
# One-command build on Windows
build.bat

# Output: dist\SuperEllenCPI\SuperEllenCPI.exe
```

The build uses PyInstaller to freeze the application and all dependencies into a directory that runs on any Windows PC without Python installed. See `BUILD.md` for detailed instructions, prerequisites, size estimates, troubleshooting, and distribution guidelines.

The Opal Kelly FrontPanel SDK is proprietary and is not bundled unless it is installed on the build machine. Target machines without the SDK run the application in mock mode.

---

## Dependencies

| Package | Version | Purpose | License |
|---|---|---|---|
| PySide6 | ≥ 6.5.0 | GUI framework (Qt 6 for Python) | LGPL v3 |
| pyqtgraph | ≥ 0.13.3 | Real-time scientific visualisation | MIT |
| NumPy | ≥ 1.24.0 | Numerical computing | BSD |
| SciPy | ≥ 1.10.0 | Sparse matrix operations | BSD |
| Numba | ≥ 0.57.0 | JIT compilation for frame matching (optional) | BSD |
| h5py | ≥ 3.8.0 | HDF5 data export | BSD |
| PyYAML | ≥ 6.0 | Configuration file I/O | MIT |
| Opal Kelly FrontPanel SDK | — | FPGA communication (hardware mode) | Proprietary |

Numba is optional. If not installed, the application falls back to pure NumPy implementations for all processing functions. The performance penalty is significant for large datasets (10–100× slower frame matching) but negligible for real-time display at typical quantum-light photon rates.

---

## References

1. F. V. Pepe, F. Di Lena, A. Mazzilli, E. Edrei, A. Garuccio, G. Scarcelli, and M. D'Angelo, "Diffraction-limited plenoptic imaging with correlated light," *Physical Review Letters* **119**, 243602 (2017).

2. F. Di Lena, F. V. Pepe, A. Garuccio, and M. D'Angelo, "Correlation plenoptic imaging with entangled photons," *Technologies* **4**, 17 (2016). [arXiv:1606.02263]

3. L. Gasparini *et al.*, "Scalable, multi-functional CMOS SPAD arrays for scientific imaging," *Image Sensors Workshop* (2020). [SuperEllen / SuperTwins sensor specifications]

4. F. V. Pepe *et al.*, "Correlation Plenoptic Imaging with entangled photons," Supplemental Material, *Physical Review Letters* **119**, 243602 (2017).

5. T. B. Pittman, "Two-photon geometric optics," Ph.D. thesis, University of Maryland, Baltimore County (1996).

---

## Authors and acknowledgements

**Development**: QuOT Laboratory, Dipartimento Interateneo di Fisica, Università degli Studi di Bari Aldo Moro.

**Principal Investigator**: Prof. Milena D'Angelo.

**Supervisor**: Fabrizio Sgobba.

**Sensor development**: Fondazione Bruno Kessler (FBK), Trento, Italy. The original MATLAB correlation analysis script (`ReadZipData.m`) was developed by FBK.

**Funding**: This work is supported by NQSTI — National Quantum Science and Technology Institute (PE0000023, Spoke 4), funded by the European Union under NextGenerationEU through the Italian PNRR (Piano Nazionale di Ripresa e Resilienza).

---

## License

This software is developed for internal use within the NQSTI project consortium. Distribution and licensing terms are subject to the NQSTI consortium agreement and Università degli Studi di Bari institutional policies. The Opal Kelly FrontPanel SDK is proprietary software subject to Opal Kelly's license terms and cannot be redistributed with this application.

# Building SuperEllen CPI as a Standalone Application

## Quick Start

```
pip install pyinstaller
build.bat
```

The output appears in `dist/SuperEllenCPI/`. Double-click `SuperEllenCPI.exe` to run.

---

## Prerequisites

### Required

- **Python 3.10–3.12** (3.13 has known issues with Numba as of early 2026)
- **pip** with all project dependencies: `pip install -r requirements.txt`
- **PyInstaller 6.0+**: `pip install pyinstaller`

### Recommended

- **UPX** (binary compressor): reduces output size by ~30%. Download from https://upx.github.io/ and place `upx.exe` in your PATH.
- **Virtual environment**: the build script creates `.build_venv/` automatically. Using a clean venv prevents PyInstaller from bundling unrelated packages.

### Optional (for hardware support)

- **Opal Kelly FrontPanel SDK**: install from the Opal Kelly Pins portal. Set the environment variable `OKFP_SDK` to the SDK's `API/Python/x64` directory, and the build will automatically bundle the DLL. Without it, the application runs in mock mode only.

---

## Build Modes

### Full build (recommended)
```
build.bat
```
Creates a fresh virtual environment, installs all dependencies, and builds. Takes 5–10 minutes on first run, faster on subsequent runs because pip caches packages.

### Quick rebuild
```
build.bat --quick
```
Skips the venv setup and dependency installation. Use after modifying source code when you know dependencies haven't changed.

### Clean
```
build.bat --clean
```
Removes all build artifacts (`build/`, `dist/`, `.build_venv/`).

---

## What Gets Bundled

| Component | Size (approx.) | Notes |
|-----------|---------------|-------|
| Python 3.12 runtime | ~15 MB | Interpreter + standard library |
| PySide6 (Qt 6) | ~80 MB | GUI framework; unused modules excluded |
| NumPy | ~25 MB | Numerical computing |
| Numba + LLVM | ~80 MB | JIT compilation runtime |
| pyqtgraph | ~5 MB | Real-time visualization |
| SciPy (sparse only) | ~15 MB | Sparse matrix support |
| h5py + HDF5 | ~10 MB | Data export |
| Application code | <1 MB | Our Python source (compiled to .pyc) |
| **Total** | **~200–250 MB** | After UPX compression |

### What is NOT bundled

- **Opal Kelly FrontPanel SDK** (`okFrontPanel.dll`, `_ok.pyd`): proprietary, cannot be redistributed. Users must install separately or copy the DLL into the application directory.
- **SuperEllen FPGA bitfile**: project-specific Opal Kelly firmware for the SuperEllen sensor boards. Place in the application directory or specify via `--bitfile` argument. The SuperAlice board has its firmware pre-loaded and is not controlled by this software.

---

## Distribution

### For lab PCs (simplest)
Copy the entire `dist/SuperEllenCPI/` folder to the target machine. No installation needed — just run the .exe. If hardware support is needed, also copy `okFrontPanel.dll` and `_ok.pyd` from the Opal Kelly SDK installation on the build machine.

### For collaborators
Zip the `dist/SuperEllenCPI/` folder and send it. Include a note that they need to install the Opal Kelly SDK separately for hardware mode. The application runs in mock mode without it, so they can still use offline analysis and the frame browser on saved `.bin` files.

### For formal distribution (future)
Wrap the output directory with **Inno Setup** (free, https://jrsoftware.org/isinfo.php) to create a proper Windows installer with Start Menu shortcuts, file associations for `.bin` files, and an uninstaller. A basic Inno Setup script would look like:

```iss
[Setup]
AppName=SuperEllen CPI Acquisition System
AppVersion=1.0.0
DefaultDirName={autopf}\SuperEllenCPI
DefaultGroupName=SuperEllen CPI
OutputBaseFilename=SuperEllenCPI_Setup_1.0.0

[Files]
Source: "dist\SuperEllenCPI\*"; DestDir: "{app}"; Flags: recursesubdirs

[Icons]
Name: "{group}\SuperEllen CPI"; Filename: "{app}\SuperEllenCPI.exe"
Name: "{commondesktop}\SuperEllen CPI"; Filename: "{app}\SuperEllenCPI.exe"
```

---

## Troubleshooting

### "ModuleNotFoundError: No module named 'numba'"
Numba has many hidden imports that PyInstaller misses. The `.spec` file includes `collect_submodules('numba')` to handle this. If you still see this error, add the specific missing module to the `hidden_imports` list in the spec file.

### Application launches but shows a blank window
Usually caused by missing Qt platform plugins. Check that `dist/SuperEllenCPI/_internal/PySide6/plugins/platforms/` contains `qwindows.dll`. If not, PyInstaller's Qt hooks may have failed — try rebuilding with `--debug all` to see what's happening.

### "pyqtgraph.canvas" crash during build
This is a known PyInstaller bug with pyqtgraph ≤ 0.13.3. Fixed in PyInstaller 6.5+. Upgrade PyInstaller: `pip install --upgrade pyinstaller`.

### Very slow first launch
Numba's LLVM JIT compiler needs to compile functions on first use. This is normal and happens once — subsequent calls use cached machine code. The delay is typically 5–15 seconds on first launch. The cache persists in `%LOCALAPPDATA%\__pycache__` across runs.

### Antivirus flags the .exe
PyInstaller-built executables are commonly flagged as false positives by antivirus software because they contain a Python interpreter and unpack code at runtime. You can:
1. Add an exception in your antivirus for the application directory
2. Sign the executable with a code-signing certificate (requires purchasing a certificate)
3. Submit the executable to your antivirus vendor for whitelisting

### Build size is too large
The `excludes` list in the spec file already removes unused Qt modules. For further reduction:
- Install UPX (saves ~30%)
- Remove Numba if JIT acceleration isn't needed (saves ~80 MB) — the application falls back to pure NumPy automatically
- Use `--onefile` mode for a single .exe (slower startup, same total size)

---

## Version Management

Update the version in three places:
1. `superellen_cpi.spec` → `APP_VERSION`
2. `config.py` → `GUIDefaults.window_title` (optional)
3. `build.bat` → README text (optional)

---

## CI/CD (future)

For automated builds on every code change, use GitHub Actions with a Windows runner:

```yaml
name: Build
on: push
jobs:
  build:
    runs-on: windows-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.12'
      - run: pip install -r requirements.txt pyinstaller
      - run: pyinstaller superellen_cpi.spec --noconfirm
      - uses: actions/upload-artifact@v4
        with:
          name: SuperEllenCPI
          path: dist/SuperEllenCPI/
```

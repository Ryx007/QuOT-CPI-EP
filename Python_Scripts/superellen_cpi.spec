# -*- mode: python ; coding: utf-8 -*-
"""
SuperEllen CPI Acquisition System — PyInstaller Build Specification
====================================================================

Build with:
    pyinstaller superellen_cpi.spec

Or use the build script:
    build.bat           (Windows)
    ./build.sh          (Linux/macOS)

Output:
    dist/SuperEllenCPI/
        SuperEllenCPI.exe       (main executable, Windows)
        _internal/              (Python runtime + all dependencies)
        config/                 (default configuration files)
        README.txt              (quick start guide)

The Opal Kelly FrontPanel SDK (okFrontPanel.dll / .so) is NOT bundled
because it is proprietary. Users must install the SDK separately and
either place the DLL in the application directory or in their system PATH.
The application detects its absence and falls back to mock mode gracefully.

Size estimate: ~200-300 MB (mostly Qt + NumPy + Numba LLVM runtime)
"""

import sys
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules, collect_data_files

# ── Project paths ──
SPEC_DIR = os.path.dirname(os.path.abspath(SPECPATH)) if 'SPECPATH' in dir() else '.'
SRC_DIR = SPEC_DIR  # spec file lives in project root

# ── Application metadata ──
APP_NAME = 'SuperEllenCPI'
APP_VERSION = '1.0.0'
APP_AUTHOR = 'QuOT Laboratory, Università degli Studi di Bari Aldo Moro'
APP_DESCRIPTION = 'Dual-SPAD Acquisition & Coincidence Analysis for CPI'

# ── Source files ──
# All .py modules in the project
source_modules = [
    'main.py',
    'config.py',
    'fpga_interface.py',
    'data_processor.py',
    'frame_analysis.py',
    'frame_browser_tab.py',
    'gui_main.py',
]

# ── Hidden imports ──
# These modules are imported dynamically or via string references and
# PyInstaller's static analysis misses them.
hidden_imports = [
    # PySide6 core modules used by pyqtgraph
    'PySide6.QtCore',
    'PySide6.QtGui',
    'PySide6.QtWidgets',
    'PySide6.QtOpenGL',        # required by pyqtgraph for ImageView
    'PySide6.QtOpenGLWidgets',
    'PySide6.QtSvg',

    # pyqtgraph internals
    'pyqtgraph.graphicsItems.GradientEditorItem',
    'pyqtgraph.graphicsItems.ViewBox.ViewBox',
    'pyqtgraph.imageview',
    'pyqtgraph.colormap',

    # NumPy / SciPy
    'numpy',
    'numpy.core._methods',
    'numpy.lib.format',
    'scipy.sparse',
    'scipy.sparse._sparsetools',

    # Numba and LLVM (large but necessary for JIT acceleration)
    # These pull in the entire LLVM runtime (~80 MB)
    'numba',
    'numba.core',
    'numba.np',
    'numba.np.ufunc',

    # h5py for HDF5 export
    'h5py',
    'h5py._errors',
    'h5py.h5ac',

    # YAML configuration
    'yaml',

    # Standard library modules sometimes missed
    'logging.handlers',
    'xml.etree.ElementTree',
    'struct',
    'threading',
    'queue',
]

# Collect ALL submodules for packages that dynamically load components
hidden_imports += collect_submodules('pyqtgraph')
hidden_imports += collect_submodules('numba')

# ── Data files ──
# Non-Python files that must be included in the distribution
datas = []

# Numba needs its runtime support files
datas += collect_data_files('numba')

# pyqtgraph ships with colormaps and other data
datas += collect_data_files('pyqtgraph')

# Include default config if it exists
if os.path.exists(os.path.join(SRC_DIR, 'default_config.yaml')):
    datas.append((os.path.join(SRC_DIR, 'default_config.yaml'), 'config'))

# ── Binary exclusions ──
# Reduce package size by excluding unnecessary Qt modules
excludes = [
    'PySide6.QtWebEngine',
    'PySide6.QtWebEngineCore',
    'PySide6.QtWebEngineWidgets',
    'PySide6.Qt3DCore',
    'PySide6.Qt3DRender',
    'PySide6.Qt3DInput',
    'PySide6.Qt3DLogic',
    'PySide6.Qt3DExtras',
    'PySide6.Qt3DAnimation',
    'PySide6.QtBluetooth',
    'PySide6.QtNfc',
    'PySide6.QtPositioning',
    'PySide6.QtLocation',
    'PySide6.QtMultimedia',
    'PySide6.QtMultimediaWidgets',
    'PySide6.QtRemoteObjects',
    'PySide6.QtSensors',
    'PySide6.QtSerialPort',
    'PySide6.QtTextToSpeech',
    'PySide6.QtWebChannel',
    'PySide6.QtWebSockets',
    'PySide6.QtQuick',
    'PySide6.QtQml',

    # Don't bundle test frameworks
    'pytest',
    'unittest',

    # Don't bundle IPython / Jupyter
    'IPython',
    'jupyter',
    'notebook',

    # Don't bundle matplotlib (we use pyqtgraph for live display)
    'matplotlib',

    # tkinter (not used)
    'tkinter',
    '_tkinter',
]

# ── Opal Kelly SDK handling ──
# The FrontPanel SDK DLL is proprietary and CANNOT be redistributed.
# We check if it's installed and warn the user if not.
# The application falls back to mock mode when the SDK is absent.
ok_dll_paths = []
for search_path in [
    r'C:\Program Files\Opal Kelly\FrontPanelUSB\API\Python\x64',
    r'C:\Program Files\Opal Kelly\FrontPanelUSB\API\lib\x64',
    os.environ.get('OKFP_SDK', ''),
]:
    if search_path and os.path.isdir(search_path):
        for dll in Path(search_path).glob('okFrontPanel.*'):
            ok_dll_paths.append((str(dll), '.'))
            print(f"  [OK SDK] Found: {dll}")

if not ok_dll_paths:
    print("\n  [WARNING] Opal Kelly FrontPanel SDK not found.")
    print("  The built application will work in MOCK MODE only.")
    print("  For hardware support, install the SDK and set OKFP_SDK env var.\n")

# ── Analysis ──
a = Analysis(
    [os.path.join(SRC_DIR, 'main.py')],
    pathex=[SRC_DIR],
    binaries=ok_dll_paths,
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# ── Remove duplicate binaries/data (reduces size) ──
# PyInstaller sometimes collects the same Qt DLL from multiple sources
seen = set()
new_binaries = []
for name, path, typecode in a.binaries:
    basename = os.path.basename(name).lower()
    if basename not in seen:
        seen.add(basename)
        new_binaries.append((name, path, typecode))
a.binaries = new_binaries

# ── PYZ archive (compressed Python bytecode) ──
pyz = PYZ(a.pure, a.zipped_data, cipher=None)

# ── Executable ──
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,       # use directory mode, not onefile
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,                    # compress binaries with UPX if available
    console=False,               # windowed mode (no console window)
    disable_windowed_traceback=False,  # show tracebacks in error dialog
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    # icon='assets/superellen_cpi.ico',  # uncomment when icon is ready
)

# ── Collect into output directory ──
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=APP_NAME,
)

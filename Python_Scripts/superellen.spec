# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for SuperEllen CPI Unified Tool.

Build:
    pip install pyinstaller
    pyinstaller superellen.spec

Output: dist/superellen/superellen.exe
"""

import sys
from pathlib import Path

block_cipher = None

# All Python source modules to bundle
all_modules = [
    'superellen.py',
    'bin_inspect.py',
    'match_frames.py',
    'analysis_offline.py',
    'data_processor.py',
    'fpga_interface.py',
    'frame_analysis.py',
    'frame_browser_tab.py',
    'gui_main.py',
    'sync_monitor_tab.py',
    'config.py',
    'main.py',
]

a = Analysis(
    ['superellen.py'],
    pathex=['.'],
    binaries=[],
    datas=[],
    hiddenimports=[
        'bin_inspect',
        'match_frames',
        'analysis_offline',
        'data_processor',
        'fpga_interface',
        'frame_analysis',
        'frame_browser_tab',
        'gui_main',
        'sync_monitor_tab',
        'config',
        'main',
        'numpy',
        'openpyxl',
        'h5py',
        'yaml',
        'PySide6',
        'PySide6.QtWidgets',
        'PySide6.QtGui',
        'PySide6.QtCore',
        'pyqtgraph',
        'csv',
        'tkinter',
        'tkinter.filedialog',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Qt conflicts
        'PyQt5', 'PyQt6', 'PyQt5.sip', 'PyQt6.sip',
        # Unnecessary Anaconda packages that get pulled in
        'matplotlib', 'IPython', 'jupyter', 'notebook', 'nbformat', 'nbconvert',
        'sphinx', 'docutils', 'jinja2', 'babel',
        'pytest', 'black', 'astroid', 'pylint', 'yapf', 'yapf_third_party',
        'pygments', 'jedi', 'parso',
        'cryptography', 'bcrypt', 'zmq', 'tornado',
        'PIL', 'Pillow', 'lxml',
        'pandas', 'sklearn', 'skimage',
        'blib2to3', 'chardet', 'psutil',
        'scipy.spatial.cKDTree',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='superellen',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,  # console app — subcommands print to stdout
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='superellen',
)

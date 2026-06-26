# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for the backend service (onedir build).

Build with:   pyinstaller --noconfirm --clean server.spec
Output:       dist/Backend/BackendService/BackendService.exe

The packages listed in COLLECT_PACKAGES below use dynamic imports and ship
data files (model configs, lookup tables, etc.). collect_all() pulls in their
submodules, binaries and data so the frozen build does not crash with a
ModuleNotFoundError or a missing-data error at runtime.
"""
from PyInstaller.utils.hooks import collect_all, collect_submodules

# Packages that need their data files + dynamically imported submodules bundled.
COLLECT_PACKAGES = [
    "timm",            # model definitions are looked up dynamically
    "albumentations",  # transform registry
    "albucore",        # albumentations 2.x core
    "skimage",         # pulled in by albumentations
    "scipy",
    "sklearn",
    "nibabel",         # NIfTI loading
    "flask",
]

datas, binaries, hiddenimports = [], [], []
for pkg in COLLECT_PACKAGES:
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# torchvision has a C-extension (ops) and dynamically referenced model modules.
hiddenimports += collect_submodules("torchvision")

# The backend's own source files live next to this spec. They are plain local
# modules (not an installed package), so force them into the bundle explicitly -
# otherwise `from app import app` fails at runtime with ModuleNotFoundError.
hiddenimports += [
    "app",
    "Classificator",
    "CnnLstmModel",
    "DataAugmentation",
    "CustomTransforms",
    "ImageUtils",
    "IndexTracker",
]

a = Analysis(
    ["server.py"],
    pathex=[SPECPATH],  # SPECPATH = this spec's directory; lets PyInstaller find the local modules
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",       # no GUI in the backend
        "matplotlib",    # only used by the debug-only showAugmentedImages (now a lazy import)
        "sklearn",       # not imported on the inference path
        "pandas",        # only used by DsaDataset (training), never by the backend
    ],
    noarchive=False,
)

# OpenCV bundles ~55 MB of FFmpeg video-I/O DLLs. The backend only does image
# resize/warp - never video capture - so strip them from the build.
a.binaries = [b for b in a.binaries if "opencv_videoio_ffmpeg" not in b[0].lower()]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BackendService",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,          # keep the console so backend logs stay visible
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="BackendService",
)

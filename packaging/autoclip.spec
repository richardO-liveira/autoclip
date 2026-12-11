# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for AutoClip Windows Desktop (onedir)."""

from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

ROOT = Path(SPECPATH).resolve().parent

datas = [
    (str(ROOT / "src" / "gui" / "web"), "src/gui/web"),
    (str(ROOT / "configs" / "presets"), "configs/presets"),
    (str(ROOT / "assets" / "fonts"), "assets/fonts"),
    (str(ROOT / "assets" / "models"), "assets/models"),
]
binaries = []
hiddenimports = [
    "src.gui.app",
    "src.gui.worker",
    "src.pipeline",
    "webview",
    "pythonnet",
    "clr_loader",
    "keyring",
    "keyring.backends",
    "keyring.backends.Windows",
    "win32ctypes",
    "win32ctypes.pywin32",
    "win32ctypes.pywin32.win32cred",
    "soundfile",
    "google.genai",
    "sqlmodel",
    "sqlalchemy.dialects.sqlite",
    "pydantic",
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "yt_dlp",
    "av",
    "numpy",
]

for pkg in ("faster_whisper", "ctranslate2", "onnxruntime", "webview", "_soundfile_data", "keyring"):
    p_datas, p_bins, p_hidden = collect_all(pkg)
    datas += p_datas
    binaries += p_bins
    hiddenimports += p_hidden

hiddenimports += collect_submodules("yt_dlp")
datas += collect_data_files("yt_dlp", includes=["**/*.js"])

for cuda_pkg in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_nvrtc"):
    try:
        binaries += [
            item for item in collect_dynamic_libs(cuda_pkg)
            if item[0].lower().endswith(".dll")
        ]
    except Exception:
        pass

for dist_name in ("keyring", "faster-whisper"):
    datas += copy_metadata(dist_name)

datas += collect_data_files("google.genai")

a = Analysis(
    [str(ROOT / "src" / "gui" / "app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "click", "rich", "scipy"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AutoClip",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "src" / "gui" / "web" / "img" / "icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AutoClip",
)

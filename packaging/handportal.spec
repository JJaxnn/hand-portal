# pyinstaller packaging/handportal.spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

root = Path(SPECPATH).parent
package = root / "handportal"

a = Analysis(
    [str(root / "packaging" / "run.py")],
    pathex=[str(root)],
    datas=[
        (str(package / "shaders"), "handportal/shaders"),
        (str(package / "assets"), "handportal/assets"),
        *collect_data_files("mediapipe"),
    ],
    binaries=collect_dynamic_libs("mediapipe") + collect_dynamic_libs("glfw"),
    runtime_hooks=[str(root / "packaging" / "stub_unused.py")],
    excludes=["matplotlib", "sounddevice", "tkinter", "PIL", "IPython", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    exclude_binaries=True,
    name="HandPortal",
    icon=str(root / "packaging" / "handportal.ico"),
    console=False,
)
COLLECT(exe, a.binaries, a.datas, name="HandPortal")

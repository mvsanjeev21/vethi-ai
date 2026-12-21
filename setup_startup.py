"""Create or remove silent Windows startup & Desktop shortcuts for VETHI AI desktop."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pythoncom
import win32com.client

import config
from main import APP_TITLE, ensure_app_icon

SHORTCUT_NAME = f"{APP_TITLE}.lnk"


def _startup_dir() -> Path:
    appdata = os.environ.get("APPDATA", "")
    if not appdata:
        raise RuntimeError("APPDATA environment variable is missing.")
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def _create_shortcut(lnk_path: Path, target: Path, arguments: str, work_dir: Path, icon_path: Path) -> None:
    shell = win32com.client.Dispatch("WScript.Shell")
    shortcut = shell.CreateShortcut(str(lnk_path))
    shortcut.TargetPath = str(target)
    shortcut.Arguments = arguments
    shortcut.WorkingDirectory = str(work_dir)
    shortcut.Description = f"{APP_TITLE} - silent voice assistant"
    shortcut.WindowStyle = 7  # minimized / no flashing console
    if icon_path.exists():
        shortcut.IconLocation = f"{icon_path},0"
    shortcut.Save()


def install(include_desktop: bool = True) -> None:
    base_dir = Path(getattr(config, "BASE_DIR", Path(__file__).resolve().parent))
    pythonw = base_dir / "venv" / "Scripts" / "pythonw.exe"
    target = pythonw if pythonw.exists() else Path(sys.executable)
    script = base_dir / "main.py"
    icon_path = ensure_app_icon(base_dir / "vethi_icon.ico")

    pythoncom.CoInitialize()
    try:
        startup_lnk = _startup_dir() / SHORTCUT_NAME
        startup_lnk.parent.mkdir(parents=True, exist_ok=True)
        _create_shortcut(startup_lnk, target, f'"{script}"', base_dir, icon_path)
        print(f"Created Startup shortcut: {startup_lnk}")

        if include_desktop:
            shell = win32com.client.Dispatch("WScript.Shell")
            desktop_dir = Path(shell.SpecialFolders("Desktop"))
            desktop_lnk = desktop_dir / SHORTCUT_NAME
            _create_shortcut(desktop_lnk, target, f'"{script}"', base_dir, icon_path)
            print(f"Created Desktop shortcut: {desktop_lnk}")

        print(f"Target: {target} \"{script}\"")
        print(f"{APP_TITLE} will now launch silently when you sign in to Windows.")
    finally:
        pythoncom.CoUninitialize()


def remove() -> None:
    pythoncom.CoInitialize()
    try:
        startup_lnk = _startup_dir() / SHORTCUT_NAME
        if startup_lnk.exists():
            startup_lnk.unlink()
            print(f"Removed Startup shortcut: {startup_lnk}")
        else:
            print("Startup shortcut was not present.")

        shell = win32com.client.Dispatch("WScript.Shell")
        desktop_lnk = Path(shell.SpecialFolders("Desktop")) / SHORTCUT_NAME
        if desktop_lnk.exists():
            desktop_lnk.unlink()
            print(f"Removed Desktop shortcut: {desktop_lnk}")
    finally:
        pythoncom.CoUninitialize()


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Manage startup shortcuts for {APP_TITLE}")
    parser.add_argument("--remove", action="store_true", help="Remove Startup and Desktop shortcuts.")
    parser.add_argument("--no-desktop", action="store_true", help="Skip creating the Desktop shortcut.")
    args = parser.parse_args()
    if args.remove:
        remove()
    else:
        install(include_desktop=not args.no_desktop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

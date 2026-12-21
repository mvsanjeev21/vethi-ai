"""Import-time stubs so the offline test suite runs on headless Linux.

The app is Windows-only: it imports pystray, pycaw, pyautogui, sounddevice
(PortAudio) and friends at module level. On Windows those are the real
packages; on a Linux CI box they are missing, so the tests would fail at
import time before exercising anything.

``install()`` runs on import and inserts a stub module for every dependency that
cannot be imported for real. Stubs only fill the gap - a package that imports
successfully is never replaced, so the tests use the genuine code wherever it
exists.

    import test_support  # noqa: F401  (must come before importing the app)
    import brain
"""

from __future__ import annotations

import importlib
import sys
import types

# Windows-only or hardware-backed modules used at import time.
STUBBED_MODULES = (
    "pygame",
    "pygame.mixer",
    "pyttsx3",
    "pystray",
    "comtypes",
    "pycaw",
    "pycaw.pycaw",
    "pyautogui",
    "pygetwindow",
    "screen_brightness_control",
    "sounddevice",
    "googleapiclient",
    "googleapiclient.discovery",
    "googleapiclient.errors",
    "google_auth_oauthlib",
    "google_auth_oauthlib.flow",
    "win32com",
    "win32com.client",
    "pythoncom",
    "pywintypes",
)


class _Stub:
    """Permissive stand-in: callable, subscriptable, context manager, any attr."""

    def __call__(self, *args, **kwargs) -> "_Stub":
        return self

    def __getattr__(self, _name: str) -> "_Stub":
        return self

    def __getitem__(self, _key) -> "_Stub":
        return self

    def __setitem__(self, _key, _value) -> None:
        return None

    def __iter__(self):
        return iter(())

    def __len__(self) -> int:
        return 0

    def __bool__(self) -> bool:
        return False

    def __enter__(self) -> "_Stub":
        return self

    def __exit__(self, *_exc) -> bool:
        return False

    def __repr__(self) -> str:
        return "<test stub>"


def _make_module(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__getattr__ = lambda attr: _Stub()  # type: ignore[attr-defined]
    module.__all__ = []  # type: ignore[attr-defined]
    return module


def _install_one(name: str) -> bool:
    try:
        importlib.import_module(name)
        return False
    except Exception:
        pass
    if name in sys.modules:
        return False
    module = _make_module(name)
    sys.modules[name] = module
    parent, _, child = name.rpartition(".")
    if parent:
        _install_one(parent)
        parent_module = sys.modules.get(parent)
        if parent_module is not None:
            setattr(parent_module, child, module)
    return True


def install() -> list[str]:
    """Stub every missing dependency; returns the names that were stubbed."""
    return [name for name in STUBBED_MODULES if _install_one(name)]


STUBBED = install()

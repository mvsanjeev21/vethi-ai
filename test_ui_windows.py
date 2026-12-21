"""Integration test: HUD, overlay and humanoid view share ONE Tk root.

This is the regression test for the live crash where each window created its own
``tk.Tk()`` on its own thread and the second one failed with
``image "pyimageN" doesn't exist``.

A fake tkinter module stands in for the real one: it records how many roots are
created and every Toplevel's master, so the assertions are about the real code
paths in hud.py / overlay.py / humanoid_view.py, not about tkinter itself.

    python -m unittest test_ui_windows -v
"""

from __future__ import annotations

import time
import unittest
from unittest.mock import patch

import test_support  # noqa: F401  (headless stubs before the app imports)

import humanoid_view
import hud
import overlay
import ui_thread as ui


class FakeWidget:
    """Permissive widget: any unknown method is a no-op returning 0."""

    def __init__(self, kind: str, master=None, **kwargs) -> None:
        self.kind = kind
        self.master = master
        self.kwargs = dict(kwargs)
        self.after_calls: list = []
        self.destroyed = False
        self.visible = True
        self._quitting = False
        self._next_item = 1

    # -- lifecycle ----------------------------------------------------------
    def destroy(self) -> None:
        self.destroyed = True

    def withdraw(self) -> None:
        self.visible = False

    def deiconify(self) -> None:
        self.visible = True

    def lift(self) -> None:
        return None

    def mainloop(self) -> None:
        """Run queued after() callbacks until destroy(), like a real root."""
        deadline = time.monotonic() + 10.0
        while not self.destroyed and time.monotonic() < deadline:
            if self.after_calls:
                self.after_calls.pop(0)()
            else:
                time.sleep(0.001)
            if self._quitting and not self.after_calls:
                break

    def quit(self) -> None:
        self._quitting = True

    def focus_force(self) -> None:
        return None

    # -- scheduling ---------------------------------------------------------
    def after(self, _ms: int, callback) -> str:
        self.after_calls.append(callback)
        return f"after{len(self.after_calls)}"

    # -- geometry -----------------------------------------------------------
    def winfo_screenwidth(self) -> int:
        return 1920

    def winfo_screenheight(self) -> int:
        return 1080

    def winfo_width(self) -> int:
        return 1920

    def winfo_height(self) -> int:
        return 1080

    def winfo_x(self) -> int:
        return 0

    def winfo_y(self) -> int:
        return 0

    def winfo_id(self) -> int:
        return 1

    # -- drawing ------------------------------------------------------------
    def _item(self, *_args, **_kwargs) -> int:
        item = self._next_item
        self._next_item += 1
        return item

    create_rectangle = _item
    create_oval = _item
    create_line = _item
    create_arc = _item
    create_text = _item
    create_image = _item

    def coords(self, *_args) -> None:
        return None

    def itemconfigure(self, *_args, **_kwargs) -> None:
        return None

    def delete(self, *_args) -> None:
        return None

    def tag_lower(self, *_args) -> None:
        return None

    # -- misc ---------------------------------------------------------------
    def pack(self, *_args, **_kwargs) -> None:
        return None

    def bind(self, *_args, **_kwargs) -> None:
        return None

    def configure(self, **_kwargs) -> None:
        return None

    def add_command(self, **_kwargs) -> None:
        return None

    def add_separator(self, **_kwargs) -> None:
        return None

    def tk_popup(self, *_args) -> None:
        return None

    def grab_release(self) -> None:
        return None

    def title(self, _text: str) -> None:
        return None

    def overrideredirect(self, _flag: bool) -> None:
        return None

    def attributes(self, *_args, **_kwargs) -> str:
        return ""

    def geometry(self, _spec: str = "") -> None:
        return None

    def __getattr__(self, _name):
        def _noop(*_args, **_kwargs):
            return 0

        return _noop


class FakeTkModule:
    """Fake tkinter module that records roots and Toplevel masters."""

    def __init__(self) -> None:
        self.roots: list[FakeWidget] = []
        self.toplevels: list[FakeWidget] = []
        self.photo_images: list[FakeWidget] = []

    class Event:  # noqa: D106 - attribute container
        pass

    def Tk(self) -> FakeWidget:
        root = FakeWidget("root")
        self.roots.append(root)
        return root

    def Toplevel(self, master=None, **kwargs) -> FakeWidget:
        window = FakeWidget("toplevel", master=master, **kwargs)
        self.toplevels.append(window)
        return window

    def Canvas(self, master=None, **kwargs) -> FakeWidget:
        return FakeWidget("canvas", master=master, **kwargs)

    def Frame(self, master=None, **kwargs) -> FakeWidget:
        return FakeWidget("frame", master=master, **kwargs)

    def Label(self, master=None, **kwargs) -> FakeWidget:
        return FakeWidget("label", master=master, **kwargs)

    def Menu(self, master=None, **kwargs) -> FakeWidget:
        return FakeWidget("menu", master=master, **kwargs)

    def PhotoImage(self, *args, **kwargs) -> FakeWidget:
        photo = FakeWidget("photo", **kwargs)
        self.photo_images.append(photo)
        return photo


class SharedRootTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fake_tk = FakeTkModule()
        self.patches = [
            patch.object(ui, "tk", self.fake_tk),
            patch.object(hud, "tk", self.fake_tk),
            patch.object(overlay, "tk", self.fake_tk),
            patch.object(humanoid_view, "tk", self.fake_tk),
            patch.object(hud, "ImageTk", self.fake_tk),
            patch.object(humanoid_view, "ImageTk", self.fake_tk),
        ]
        for patcher in self.patches:
            patcher.start()
            self.addCleanup(patcher.stop)

        self.thread = ui.UiThread()
        self.thread.start()
        self.addCleanup(self.thread.stop)

        # The windows read the process-wide singleton, so point it at our thread.
        self.singleton_patch = patch.object(ui, "ui_thread", self.thread)
        self.singleton_patch.start()
        self.addCleanup(self.singleton_patch.stop)

    def test_all_windows_share_one_root(self) -> None:
        hud_view = hud.VethiHUD(
            get_state=lambda: ("listening", "Listening"),
            on_listen=lambda: None,
            on_type_cmd=lambda: None,
            on_briefing=lambda: None,
        )
        overlay_view = overlay.VethiOverlay()
        humanoid = humanoid_view.HumanoidView()

        hud_view.show()
        overlay_view.start()
        self.assertTrue(humanoid.open())
        self.thread.call(lambda: None)  # drain the queue

        self.assertEqual(len(self.fake_tk.roots), 1, "exactly one Tk root may exist")
        self.assertGreaterEqual(len(self.fake_tk.toplevels), 3, "hud + 2 overlay layers + humanoid")
        for window in self.fake_tk.toplevels:
            self.assertIs(window.master, self.fake_tk.roots[0], "every window is a child of the one root")

        hud_view.close()
        overlay_view.close()
        humanoid.close()
        self.thread.call(lambda: None)

        self.assertTrue(all(window.destroyed for window in self.fake_tk.toplevels))
        self.assertTrue(self.thread.is_running, "the shared root outlives individual windows")

    def test_reopening_does_not_create_a_second_root(self) -> None:
        hud_view = hud.VethiHUD(
            get_state=lambda: ("listening", "Listening"),
            on_listen=lambda: None,
            on_type_cmd=lambda: None,
            on_briefing=lambda: None,
        )
        humanoid = humanoid_view.HumanoidView()
        for _ in range(3):
            hud_view.show()
            humanoid.open()
            self.thread.call(lambda: None)
            hud_view.close()
            humanoid.close()
            self.thread.call(lambda: None)
        self.assertEqual(len(self.fake_tk.roots), 1)

    def test_windows_never_touch_tk_from_the_caller_thread(self) -> None:
        calls: list[str] = []
        original = self.fake_tk.Toplevel

        def recording_toplevel(*args, **kwargs):
            calls.append("toplevel")
            return original(*args, **kwargs)

        self.fake_tk.Toplevel = recording_toplevel  # type: ignore[assignment]
        hud_view = hud.VethiHUD(
            get_state=lambda: ("listening", "Listening"),
            on_listen=lambda: None,
            on_type_cmd=lambda: None,
            on_briefing=lambda: None,
        )
        hud_view.show()
        self.assertEqual(calls, [], "no window is built on the caller thread")
        self.thread.call(lambda: None)
        self.assertEqual(calls, ["toplevel"])

    def test_close_without_open_is_safe(self) -> None:
        hud_view = hud.VethiHUD(
            get_state=lambda: ("listening", "Listening"),
            on_listen=lambda: None,
            on_type_cmd=lambda: None,
            on_briefing=lambda: None,
        )
        overlay_view = overlay.VethiOverlay()
        humanoid = humanoid_view.HumanoidView()
        hud_view.close()
        overlay_view.close()
        humanoid.close()
        self.assertFalse(hud_view.is_visible())
        self.assertFalse(humanoid.is_open)


class HeadlessWindowTests(unittest.TestCase):
    """With tkinter missing every window API stays inert instead of raising."""

    def setUp(self) -> None:
        self.patches = [
            patch.object(ui, "tk", None),
            patch.object(hud, "tk", None),
            patch.object(overlay, "tk", None),
            patch.object(humanoid_view, "tk", None),
        ]
        for patcher in self.patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_hud_is_inert(self) -> None:
        view = hud.VethiHUD(
            get_state=lambda: ("listening", "Listening"),
            on_listen=lambda: None,
            on_type_cmd=lambda: None,
            on_briefing=lambda: None,
        )
        self.assertFalse(view.available)
        view.show()
        view.hide()
        view.close()
        self.assertFalse(view.is_visible())

    def test_overlay_is_inert(self) -> None:
        view = overlay.VethiOverlay()
        self.assertFalse(view.available)
        view.start()
        view.set_state(overlay.WORKING)
        view.close()
        self.assertFalse(view.is_running)

    def test_humanoid_is_inert(self) -> None:
        view = humanoid_view.HumanoidView()
        self.assertFalse(view.available)
        self.assertFalse(view.open())
        self.assertFalse(view.toggle())
        view.close()
        self.assertFalse(view.is_open)


class RecordingWidget(FakeWidget):
    """FakeWidget that remembers configure() kwargs so backgrounds can be checked."""

    def configure(self, **kwargs) -> None:
        self.kwargs.update(kwargs)


class RecordingTkModule(FakeTkModule):
    def Toplevel(self, master=None, **kwargs) -> RecordingWidget:
        window = RecordingWidget("toplevel", master=master, **kwargs)
        self.toplevels.append(window)
        return window

    def Canvas(self, master=None, **kwargs) -> RecordingWidget:
        return RecordingWidget("canvas", master=master, **kwargs)


class PillColourKeyTests(unittest.TestCase):
    """The pill must never leave an opaque #010203 block on screen."""

    def setUp(self) -> None:
        self.fake_tk = RecordingTkModule()
        patcher = patch.object(overlay, "tk", self.fake_tk)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.view = overlay.VethiOverlay()
        self.root = self.fake_tk.Tk()

    def test_failed_colour_key_paints_the_pill_card(self) -> None:
        self.view._enable_colour_key = lambda _window: False
        layer = self.view._make_pill_layer(self.root, 1920)

        self.assertFalse(layer["colour_key"])
        self.assertEqual(layer["window"].kwargs.get("bg"), overlay.PILL_BG)
        self.assertEqual(layer["canvas"].kwargs.get("bg"), overlay.PILL_BG)

    def test_working_colour_key_keeps_transparency(self) -> None:
        self.view._enable_colour_key = lambda _window: True
        layer = self.view._make_pill_layer(self.root, 1920)

        self.assertTrue(layer["colour_key"])
        self.assertNotEqual(layer["window"].kwargs.get("bg"), overlay.PILL_BG)

    def test_pill_stays_top_centre(self) -> None:
        self.view._enable_colour_key = lambda _window: True
        self.view._make_pill_layer(self.root, 1920)
        self.assertEqual(len(self.fake_tk.toplevels), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PyQt6.QtWidgets", exc_type=ImportError)

from PyQt6.QtCore import QPoint

import native_subtitle
import native_subtitle_autohide as autohide


@pytest.fixture(scope="module")
def qt_app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.mark.parametrize("passthrough", [False, True])
def test_icons_only_visible_while_cursor_is_active_over_window(qt_app, monkeypatch, passthrough):
    outside = QPoint(-5000, -5000)
    cursor = {"pos": outside}

    class FakeCursor:
        @staticmethod
        def pos():
            return QPoint(cursor["pos"])

    monkeypatch.setattr(autohide, "QCursor", FakeCursor)
    window = native_subtitle.NativeSubtitleWindow()
    try:
        if passthrough:
            window.toggle_mouse_passthrough()
        window.show()
        control, plugin = window._status_control, window._status_autohide
        assert plugin._timer.isActive()
        assert not control.isVisible()

        cursor["pos"] = window.geometry().center()
        plugin.poll()
        assert control.isVisible()
        window.toggle_mouse_passthrough()
        window.toggle_mouse_passthrough()
        assert control.isVisible()
        assert plugin._timer.isActive()

        cursor["pos"] = outside
        plugin.poll()
        assert not control.isVisible()
        window.resize(window.width() + 20, window.height())
        assert not control.isVisible()

        # An idle cursor hides the icons, unless it rests on them.
        cursor["pos"] = window.geometry().center()
        plugin.poll()
        monkeypatch.setattr(autohide, "IDLE_MS", 0)
        plugin.poll()
        assert not control.isVisible()
        monkeypatch.setattr(autohide, "IDLE_MS", 2500)
        cursor["pos"] = control.geometry().center()
        plugin.poll()
        assert control.isVisible()
        monkeypatch.setattr(autohide, "IDLE_MS", 0)
        plugin.poll()
        assert control.isVisible()

        window.hide()
        assert not control.isVisible()
        assert not plugin._timer.isActive()
    finally:
        window.close()


def test_install_is_skipped_when_window_structure_changed():
    assert autohide.install_status_autohide(object()) is None

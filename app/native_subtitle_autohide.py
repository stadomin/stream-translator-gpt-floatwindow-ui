"""字幕視窗狀態圖示（ASR 指示燈、滑鼠穿透按鈕）自動隱藏外掛。

獨立於 native_subtitle.py，方便合併上游更新；該檔只需在 __init__ 結尾呼叫
install_status_autohide(self)。移除該呼叫即恢復圖示常駐。
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import QElapsedTimer, QEvent, QObject, QPoint, QTimer
from PyQt6.QtGui import QCursor


logger = logging.getLogger(__name__)

IDLE_MS = 2500
POLL_MS = 100


class StatusAutoHide(QObject):
    """滑鼠移入字幕視窗才顯示圖示；移開或靜止 IDLE_MS 後隱藏。

    滑鼠穿透時視窗收不到 enter/leave 事件，所以輪詢游標位置。
    """

    def __init__(self, window) -> None:
        super().__init__(window)
        self._window = window
        self._control = window._status_control
        self._original_sync = window._sync_status_control
        self._active = False
        self._last_pos: QPoint | None = None
        self._idle_clock = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self.poll)
        window._sync_status_control = self._sync
        window.installEventFilter(self)
        if window.isVisible():
            self._timer.start()
            self._sync()

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Show:
            self._timer.start()
        elif event.type() == QEvent.Type.Hide:
            self._timer.stop()
        return False

    def poll(self) -> None:
        pos = QCursor.pos()
        if pos != self._last_pos:
            self._last_pos = pos
            self._idle_clock.start()
        on_control = self._active and self._control.geometry().contains(pos)
        active = on_control or (
            self._window.geometry().contains(pos) and self._idle_clock.elapsed() < IDLE_MS
        )
        if active != self._active:
            self._active = active
            self._sync()

    def _sync(self) -> None:
        if self._active:
            self._original_sync()
        else:
            self._control.hide()


def install_status_autohide(window) -> StatusAutoHide | None:
    """掛載外掛；上游改掉所需屬性時只記錄警告，圖示維持原本行為。"""
    if not (hasattr(window, "_status_control") and hasattr(window, "_sync_status_control")):
        logger.warning("字幕視窗結構已變更，略過狀態圖示自動隱藏")
        return None
    return StatusAutoHide(window)

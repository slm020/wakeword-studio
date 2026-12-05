"""Wakeword Studio desktop app (Qt): a small window, one step at a time, hands-free recording."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QSizePolicy, QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import flow as F
from . import jobs as J
from .config import Project, list_projects
from .recorder import Recorder, db, input_devices

BG, SIDE, LINE, CARD = "#1C1C1E", "#242426", "#38383A", "#2C2C2E"
TEXT, DIM, ACCENT, GREEN, RED, AMBER = "#F2F2F7", "#AEAEB2", "#0A84FF", "#30D158", "#FF453A", "#FFD60A"

QSS = f"""
* {{ font-family: 'IBM Plex Sans','Inter','Noto Sans','Open Sans',sans-serif; }}
QMainWindow, QDialog {{ background: {BG}; }}
QWidget {{ color: {TEXT}; font-size: 15px; }}
QLabel {{ background: transparent; }}
QMenuBar {{ background: {SIDE}; color: {DIM}; }} QMenuBar::item:selected {{ background: {CARD}; }}
QMenu {{ background: {CARD}; border: 1px solid {LINE}; }} QMenu::item:selected {{ background: {ACCENT}; }}
QPushButton {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 10px; padding: 0 18px; min-height: 44px; }}
QPushButton:hover {{ background: #3A3A3C; }}
QPushButton:disabled {{ color: #636366; background: #262628; }}
QPushButton#primary {{ background: {ACCENT}; border: none; color: white; font-weight: 600; font-size: 16px; min-height: 48px; padding: 0 28px; }}
QPushButton#primary:hover {{ background: #3395FF; }}
QPushButton#primary:disabled {{ background: #26394f; color: #6a7a8c; }}
QPushButton#link {{ background: transparent; border: none; color: {DIM}; min-height: 36px; padding: 0 8px; }}
QPushButton#link:hover {{ color: {TEXT}; }}
QPushButton#chip {{ border-radius: 22px; min-height: 40px; padding: 0 16px; }}
QLineEdit, QPlainTextEdit, QComboBox {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 10px; padding: 8px 12px; min-height: 28px; selection-background-color: {ACCENT}; }}
QProgressBar {{ background: #3A3A3C; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QFrame#sidebar {{ background: {SIDE}; border-right: 1px solid {LINE}; }}
QFrame#banner {{ background: {CARD}; border-top: 1px solid {LINE}; }}
"""


def lbl(text="", size=15, weight=400, color=TEXT, wrap=True, align=None) -> QLabel:
    l = QLabel(text)
    l.setStyleSheet(f"color: {color}; font-size: {size}px; font-weight: {weight};")
    l.setWordWrap(wrap)
    if align:
        l.setAlignment(align)
    return l


def btn(text, name=None, slot=None) -> QPushButton:
    b = QPushButton(text)
    if name:
        b.setObjectName(name)
    b.setCursor(Qt.PointingHandCursor)
    if slot:
        b.clicked.connect(slot)
    return b


class Meter(QWidget):
    """A quiet level meter that never changes size."""
    def __init__(self, width=160):
        super().__init__()
        self.setFixedSize(width, 8)
        self.v = 0.0

    def set_db(self, d: float):
        self.v = max(0.0, min(1.0, (d + 60) / 60))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#3A3A3C"))
        p.drawRoundedRect(QRectF(0, 0, self.width(), 8), 4, 4)
        p.setBrush(QColor(GREEN if self.v < 0.8 else (AMBER if self.v < 0.92 else RED)))
        p.drawRoundedRect(QRectF(0, 0, self.width() * self.v, 8), 4, 4)


class SideItem(QPushButton):
    def __init__(self, text):
        super().__init__(text)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(44)
        self.state = "future"        # done | current | future
        self.setStyleSheet("QPushButton { background: transparent; border: none; border-radius: 8px; text-align: left; "
                           "padding-left: 42px; font-size: 15px; } QPushButton:hover { background: #2f2f31; }")

    def set_state(self, state: str, enabled: bool):
        self.state = state
        self.setEnabled(enabled)
        col = {"current": "#FFFFFF", "done": DIM, "future": "#8E8E93"}[state]
        bg = "#3A3A3C" if state == "current" else "transparent"
        w = 600 if state == "current" else 400
        self.setStyleSheet(f"QPushButton {{ background: {bg}; color: {col}; border: none; border-radius: 8px; text-align: left; "
                           f"padding-left: 42px; font-size: 15px; font-weight: {w}; }} QPushButton:hover {{ background: #3a3a3c; }}"
                           f"QPushButton:disabled {{ color: #636366; }}")
        self.update()

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = QPoint(24, self.height() // 2)
        if self.state == "done":
            p.setBrush(QColor(GREEN))
            p.setPen(Qt.NoPen)
            p.drawEllipse(c, 10, 10)
            p.setPen(QPen(QColor(BG), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawLine(c.x() - 4, c.y(), c.x() - 1, c.y() + 3)
            p.drawLine(c.x() - 1, c.y() + 3, c.x() + 5, c.y() - 3)
        else:
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(ACCENT if self.state == "current" else "#48484A"), 2))
            p.drawEllipse(c, 9, 9)


def page(*widgets_layout) -> QWidget:
    w = QWidget()
    v = QVBoxLayout(w)
    v.setContentsMargins(36, 28, 36, 28)
    v.setSpacing(12)
    return w, v


# =========================================================================================== pages
class WakePage(QWidget):
    done = Signal()

    def __init__(self, win):
        super().__init__()
        self.win = win
        v = QVBoxLayout(self)
        v.setContentsMargins(36, 28, 36, 28)
        self.stack = QStackedWidget()
        v.addWidget(self.stack)
        # picker
        pk = QWidget()
        pv = QVBoxLayout(pk)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.setSpacing(12)
        pv.addWidget(lbl("What should it answer to?", 28, 600))
        pv.addWidget(lbl("Tap one, or type your own.", 15, 400, DIM))
        row = QHBoxLayout()
        row.setSpacing(8)
        for e in F.EXAMPLES[:3]:
            row.addWidget(btn(e, "chip", lambda _=False, e=e: self.edit.setText(e)))
        row.addStretch()
        pv.addLayout(row)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText("or type your own, e.g. hello kitchen")
        self.edit.textChanged.connect(lambda t: self.warn.setText(F.phrase_warning(t)))
        self.edit.returnPressed.connect(self.create)
        pv.addWidget(self.edit)
        self.warn = lbl("", 14, 400, AMBER)
        pv.addWidget(self.warn)
        pv.addLayout(self.accent_row())
        pv.addStretch()
        self.go = btn("Continue", "primary", self.create)
        pv.addWidget(self.go, 0, Qt.AlignLeft)
        self.stack.addWidget(pk)
        # existing
        ex = QWidget()
        ev = QVBoxLayout(ex)
        ev.setContentsMargins(0, 0, 0, 0)
        ev.setSpacing(10)
        ev.addWidget(lbl("Your wake word", 15, 400, DIM))
        self.phrase = lbl("", 48, 700)
        ev.addWidget(self.phrase)
        ev.addWidget(lbl("Say it out loud in the next step. I'll listen and save each one by myself.", 16, 400, DIM))
        ev.addLayout(self.accent_row())
        ev.addStretch()
        row2 = QHBoxLayout()
        row2.addWidget(btn("Continue", "primary", self.done.emit))
        row2.addWidget(btn("Change it", "link", self.change))
        row2.addStretch()
        ev.addLayout(row2)
        self.stack.addWidget(ex)

    def accent_row(self) -> QHBoxLayout:
        """'How do you say it?' ticks: British and/or American. Used for practice voices and for sound-alike ideas."""
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addWidget(lbl("Accent", 14, 500, DIM, wrap=False))
        pair = []
        for name in ("British", "American"):
            cb = QCheckBox(name)
            cb.setChecked(name == "British")
            cb.toggled.connect(self.accent_changed)
            row.addWidget(cb)
            pair.append(cb)
        row.addStretch()
        self._accent_boxes = getattr(self, "_accent_boxes", []) + [pair]
        return row

    def accent_changed(self, _=None):
        src = self.sender()
        pair = next((p for p in self._accent_boxes if src in p), self._accent_boxes[0])
        if not any(c.isChecked() for c in pair):          # at least one accent
            pair[0].setChecked(True)
            return
        for other in self._accent_boxes:
            if other is not pair:
                for c, d in zip(pair, other):
                    d.blockSignals(True)
                    d.setChecked(c.isChecked())
                    d.blockSignals(False)
        p = self.win.project
        if p is not None and self.stack.currentIndex() == 1:
            F.set_accents(p, pair[0].isChecked(), pair[1].isChecked())

    def accents(self) -> tuple[bool, bool]:
        b = self._accent_boxes[0]
        return b[0].isChecked(), b[1].isChecked()

    def change(self):
        self.edit.clear()
        self.stack.setCurrentIndex(0)

    def create(self):
        try:
            p = F.create_project(self.edit.text())
        except ValueError as e:
            self.warn.setText(str(e))
            return
        F.set_accents(p, *self.accents())
        self.win.set_project(p)
        self.done.emit()

    def refresh(self):
        p = self.win.project
        if p is None:
            self.stack.setCurrentIndex(0)
        else:
            self.phrase.setText(p.display or p.accepted[0])
            for pair in self._accent_boxes:
                for c, on in zip(pair, (p.accent in ("british", "mixed"), p.accent in ("american", "mixed"))):
                    c.blockSignals(True)
                    c.setChecked(on)
                    c.blockSignals(False)
            if self.stack.currentIndex() != 0 or not self.edit.text():
                self.stack.setCurrentIndex(1)


class SoundsPage(QWidget):
    """Two tick lists: other spellings that should wake it, and look-alike words that must not."""
    done = Signal()

    def __init__(self, win):
        super().__init__()
        self.win = win
        self._for = None
        v = QVBoxLayout(self)
        v.setContentsMargins(36, 28, 36, 28)
        v.setSpacing(10)
        self.title = lbl("What sounds like it?", 28, 600)
        v.addWidget(self.title)
        v.addWidget(lbl("Suggested for the accents you chose. Untick anything you don't want, or add your own.", 15, 400, DIM))
        cols = QHBoxLayout()
        cols.setSpacing(16)
        self.lists = {}
        for key, head, hint in (("same", "Should wake it", "Same sound, different spelling"),
                                ("ignore", "Should NOT wake it", "Sounds close, but isn't it")):
            col = QVBoxLayout()
            col.setSpacing(6)
            col.addWidget(lbl(head, 16, 600))
            col.addWidget(lbl(hint, 13, 400, DIM))
            lw = QListWidget()
            lw.setStyleSheet(f"QListWidget{{background:{CARD};border:1px solid {LINE};border-radius:10px;padding:4px}}"
                             "QListWidget::item{padding:5px 6px}"
                             "QScrollBar:vertical{background:transparent;width:8px;margin:2px}"
                             "QScrollBar::handle:vertical{background:#48484A;border-radius:4px;min-height:24px}"
                             "QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0}"
                             "QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical{background:transparent}")
            col.addWidget(lw, 1)
            e = QLineEdit()
            e.setPlaceholderText("Add one and press Enter")
            e.returnPressed.connect(lambda k=key: self.add(k))
            col.addWidget(e)
            self.lists[key] = (lw, e)
            cols.addLayout(col, 1)
        v.addLayout(cols, 1)
        row = QHBoxLayout()
        self.go = btn("Continue", "primary", self.save)
        row.addWidget(self.go)
        self.note = lbl("", 13, 400, DIM, wrap=False)
        row.addWidget(self.note)
        row.addStretch()
        v.addLayout(row)

    def _put(self, key, text, ticked):
        lw, _ = self.lists[key]
        if any(lw.item(i).text() == text for i in range(lw.count())):
            return
        it = QListWidgetItem(text)
        it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
        it.setCheckState(Qt.Checked if ticked else Qt.Unchecked)
        lw.addItem(it)

    def add(self, key):
        lw, e = self.lists[key]
        t = e.text().strip().lower()
        if t:
            self._put(key, t, True)
            e.clear()
            lw.scrollToBottom()

    def ticked(self, key):
        lw, _ = self.lists[key]
        return [lw.item(i).text() for i in range(lw.count()) if lw.item(i).checkState() == Qt.Checked]

    def refresh(self):
        p = self.win.project
        if p is None or self._for == (p.name, p.display, p.accent):
            return
        self._for = (p.name, p.display, p.accent)
        ideas = F.sound_ideas(p)
        for k in ("same", "ignore"):
            self.lists[k][0].clear()
            for t, on in ideas[k]:
                self._put(k, t, on)
        self.title.setText(f"What sounds like “{ideas['phrase']}”?")
        self.note.setText("Practice voices already made won't change until you make them again." if p.adopted else "")

    def save(self):
        F.save_sounds(self.win.project, self.ticked("same"), self.ticked("ignore"))
        self.done.emit()


class VoicePage(QWidget):
    done = Signal()

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.rec: Recorder = win.rec
        self.probing = False
        v = QVBoxLayout(self)
        v.setContentsMargins(36, 28, 36, 28)
        self.stack = QStackedWidget()
        v.addWidget(self.stack)

        # ---- mic check
        mc = QWidget()
        m = QVBoxLayout(mc)
        m.setContentsMargins(0, 0, 0, 0)
        m.setSpacing(12)
        m.addWidget(lbl("Quick microphone check", 28, 600))
        m.addWidget(lbl("Press the button, then say anything for three seconds.", 16, 400, DIM))
        self.mic_meter = Meter(320)
        m.addWidget(self.mic_meter)
        self.mic_msg = lbl("", 16, 500, TEXT)
        self.mic_msg.setMinimumHeight(48)
        m.addWidget(self.mic_msg)
        self.dev = QComboBox()
        self.dev.addItem("Default microphone", None)
        for i, n in input_devices():
            self.dev.addItem(n, i)
        self.dev.currentIndexChanged.connect(lambda _: self.rec.set_device(self.dev.currentData()))
        m.addWidget(self.dev)
        m.addStretch()
        row = QHBoxLayout()
        self.check_btn = btn("Check my microphone", "primary", self.run_check)
        self.start_btn = btn("Start recording", "primary", self.begin)
        self.start_btn.setVisible(False)
        row.addWidget(self.check_btn)
        row.addWidget(self.start_btn)
        row.addWidget(btn("Skip", "link", self.begin))
        row.addStretch()
        m.addLayout(row)
        self.stack.addWidget(mc)

        # ---- recording
        rc = QWidget()
        r = QVBoxLayout(rc)
        r.setContentsMargins(0, 0, 0, 0)
        r.setSpacing(6)
        top = QHBoxLayout()
        self.title = lbl("", 14, 400, DIM)
        self.count = lbl("", 14, 400, DIM, align=Qt.AlignRight)
        top.addWidget(self.title)
        top.addWidget(self.count)
        r.addLayout(top)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        r.addWidget(self.bar)
        r.addSpacing(14)
        r.addWidget(lbl("Say", 15, 400, DIM))
        self.big = lbl("", 46, 700)
        self.big.setMinimumHeight(110)
        self.big.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        r.addWidget(self.big)
        self.hint = lbl("", 15, 400, DIM)
        self.hint.setMinimumHeight(44)
        r.addWidget(self.hint)
        self.msg = lbl("", 15, 500, AMBER)
        self.msg.setFixedHeight(24)
        r.addWidget(self.msg)
        r.addStretch()
        bot = QHBoxLayout()
        self.dot = QLabel()
        self.dot.setFixedSize(12, 12)
        self.status = lbl("Listening", 16, 500, TEXT, wrap=False)
        self.meter = Meter(120)
        bot.addWidget(self.dot)
        bot.addWidget(self.status)
        bot.addSpacing(10)
        bot.addWidget(self.meter)
        bot.addStretch()
        self.undo_btn = btn("Undo last", "link", self.undo)
        self.pause_btn = btn("Pause", None, self.toggle_pause)
        self.pause_btn.setFixedWidth(110)
        bot.addWidget(self.undo_btn)
        bot.addWidget(self.pause_btn)
        r.addLayout(bot)
        self.stack.addWidget(rc)

        # ---- round done
        dn = QWidget()
        d = QVBoxLayout(dn)
        d.setContentsMargins(0, 0, 0, 0)
        d.setSpacing(12)
        self.d_title = lbl("", 28, 600)
        self.d_text = lbl("", 16, 400, DIM)
        d.addWidget(self.d_title)
        d.addWidget(self.d_text)
        d.addStretch()
        self.d_btn = btn("", "primary", self.after_done)
        d.addWidget(self.d_btn, 0, Qt.AlignLeft)
        self.d_redo = btn("", "link", self.redo_last)
        d.addWidget(self.d_redo, 0, Qt.AlignLeft)
        self.stack.addWidget(dn)

        self.rec.level.connect(self.on_level)
        self.rec.clip.connect(self.on_clip)
        self.rec.speaking.connect(self.on_speaking)
        self.rec.failed.connect(lambda m: self.mic_msg.setText(m))
        self.flash = QTimer(self, singleShot=True, timeout=self.reset_status)
        self._paused = False

    # ---- mic check
    def run_check(self):
        self.probing = True
        self.mic_msg.setText("Listening… say anything")
        self.mic_msg.setStyleSheet(f"color: {TEXT};")
        self.check_btn.setEnabled(False)
        self.rec.set_paused(True)
        self.rec.start()
        self.rec.probe()
        QTimer.singleShot(3200, self.finish_check)

    def finish_check(self):
        noise, speech = self.rec.finish_probe()
        self.probing = False
        ok, text = F.mic_verdict(noise, speech)
        self.mic_msg.setText(("✓ " if ok else "") + text)
        self.mic_msg.setStyleSheet(f"color: {GREEN if ok else AMBER};")
        self.check_btn.setEnabled(True)
        self.check_btn.setText("Check again")
        self.start_btn.setVisible(ok)
        self.check_btn.setObjectName("" if ok else "primary")
        self.check_btn.setStyleSheet("")
        self.check_btn.style().unpolish(self.check_btn)
        self.check_btn.style().polish(self.check_btn)

    def on_level(self, d):
        if self.stack.currentIndex() == 0:
            self.mic_meter.set_db(d)
        else:
            self.meter.set_db(d)

    # ---- recording
    def begin(self):
        self.stack.setCurrentIndex(1)
        self._paused = False
        self.show_state()
        self.rec.start()
        self.rec.set_paused(False)

    def toggle_pause(self):
        self._paused = not self._paused
        self.rec.set_paused(self._paused)
        self.reset_status()

    def stop_listening(self):
        self.rec.set_paused(True)

    def on_speaking(self, s):
        if s and self.stack.currentIndex() == 1:
            self.set_status("Hearing you…", ACCENT)

    def set_status(self, text, color):
        self.status.setText(text)
        self.dot.setStyleSheet(f"background: {color}; border-radius: 6px;")

    def reset_status(self):
        if self._paused:
            self.set_status("Paused", "#8E8E93")
            self.pause_btn.setText("Resume")
        else:
            self.set_status("Listening", RED)
            self.pause_btn.setText("Pause")

    def on_clip(self, audio):
        p = self.win.project
        if p is None or self.stack.currentIndex() != 1 or self._paused:
            return
        ok, msg = F.save_clip(p, audio)
        self.rec.hold(0.5)
        self.msg.setText(msg)
        if ok:
            self.set_status("Got it", GREEN)
            QApplication.beep() if False else None
        else:
            self.set_status("Again, please", AMBER)
        self.flash.start(700)
        self.show_state(after_clip=True)
        self.win.refresh(stay=True)

    def undo(self):
        p = self.win.project
        if p and F.undo_rec(p):
            self.msg.setText("Removed your last recording.")
            self.show_state()
            self.win.refresh(stay=True)

    def show_state(self, after_clip=False):
        p = self.win.project
        if p is None:
            return
        ph = F.current_phase(p)
        if ph is None:
            self.rec.set_paused(True)
            self.d_title.setText("All recorded")
            self.d_text.setText("That's everything I need from you. Next, the computer makes practice voices.")
            self.d_btn.setText("Continue")
            self._after = "next"
            self._redo = phases_last(p)
            self.d_redo.setText(f"Redo {F.phase_label(self._redo)}")
            self.d_redo.setVisible(True)
            self.stack.setCurrentIndex(2)
            return
        kind, sess, target = ph
        n = F.n_rec(p, kind, sess)
        if after_clip and n == 0 and sess != "round 1":
            prev = {"round 2": "Round 1", "sentences": "Round 2"}[sess]
            self.rec.set_paused(True)
            self.d_title.setText(f"{prev} done")
            self.d_text.setText("Move somewhere different (another room, or further away) and I'll listen again."
                                if sess == "round 2" else
                                "Last thing: read three short sentences, so I can make copies of your voice.")
            self.d_btn.setText("Start " + ("round 2" if sess == "round 2" else "reading"))
            self._after = "resume"
            self._redo = prev.lower()
            self.d_redo.setText(f"Redo {F.phase_label(self._redo)}")
            self.d_redo.setVisible(True)
            self.stack.setCurrentIndex(2)
            return
        self.rec.set_long(kind == "reference")
        big, hint = F.prompt_for(p, kind, sess)
        size = 46 if kind == "wake" else 24
        self.big.setStyleSheet(f"color: {TEXT}; font-size: {size}px; font-weight: 700;")
        self.big.setText(big)
        self.hint.setText(hint)
        self.title.setText(F.phase_title(sess))
        self.count.setText(f"{n} of {target}")
        self.bar.setMaximum(target)
        self.bar.setValue(n)
        self.reset_status()

    def redo_last(self):
        p = self.win.project
        if p is None or not getattr(self, "_redo", None):
            return
        F.redo_phase(p, self._redo)
        self._after = "resume"
        self.after_done()
        self.win.refresh(stay=True)

    def after_done(self):
        if self._after == "next":
            self.done.emit()
        else:
            self.stack.setCurrentIndex(1)
            self.show_state()
            self._paused = False
            self.rec.set_paused(False)

    def refresh(self):
        p = self.win.project
        if p is None:
            return
        cur = self.stack.currentIndex()
        if cur == 0 and F.n_wake(p) > 0 and not self.probing:
            self.stack.setCurrentIndex(1)
            self.show_state()
            self._paused = False
            self.rec.start()
            self.rec.set_paused(False)
        elif cur == 1:
            self.show_state()

    def leave(self):
        self.rec.set_paused(True)


def phases_last(p) -> str:
    return F.phases(p)[-1][1]


class SimplePage(QWidget):
    """Title, a paragraph, optional lines, one primary action (+ optional second)."""
    def __init__(self, win, title):
        super().__init__()
        self.win = win
        self.v = QVBoxLayout(self)
        self.v.setContentsMargins(36, 28, 36, 28)
        self.v.setSpacing(10)
        self.title = lbl(title, 28, 600)
        self.text = lbl("", 16, 400, DIM)
        self.lines = lbl("", 15, 400, DIM)
        self.v.addWidget(self.title)
        self.v.addWidget(self.text)
        self.v.addWidget(self.lines)
        self.v.addStretch()
        self.row = QHBoxLayout()
        self.v.addLayout(self.row)


class PracticePage(SimplePage):
    done = Signal()

    def __init__(self, win):
        super().__init__(win, "Make the practice voices")
        self.go = btn("Make practice voices", "primary", self.start)
        self.nxt = btn("Continue", "primary", self.done.emit)
        self.row.addWidget(self.go)
        self.row.addWidget(self.nxt)
        self.row.addStretch()

    def start(self):
        p = self.win.project
        if F.on_battery():
            QMessageBox.information(self, "Plug in first", "Making the voices works the computer hard. Please plug it in.")
            return
        try:
            self.win.start_job("Making practice voices", F.voices_args(p))
        except RuntimeError as e:
            QMessageBox.warning(self, "Can't start", str(e))

    def refresh(self):
        p = self.win.project
        if p is None:
            return
        flags = F.done_flags(p)
        busy = self.win.job_running()
        kept, rej, checked = F.n_voices(p)
        self.text.setText(F.voices_text(p))
        self.go.setText("Make them again" if flags[3] else ("Finish the check" if kept and not checked else "Make practice voices"))
        self.go.setObjectName("" if flags[3] else "primary")
        self.go.style().unpolish(self.go)
        self.go.style().polish(self.go)
        self.go.setEnabled(not busy)
        self.nxt.setVisible(flags[3])


class TrainPage(SimplePage):
    done = Signal()

    def __init__(self, win):
        super().__init__(win, "Train it")
        self.go = btn("Train and test it", "primary", self.start)
        self.dl = btn("Download background sounds", None, self.download)
        self.link = btn("Use folders I already have…", "link", self.link_dir)
        self.nxt = btn("See how it did", "primary", self.done.emit)
        for b in (self.go, self.dl, self.link, self.nxt):
            self.row.addWidget(b)
        self.row.addStretch()

    def start(self):
        try:
            self.win.start_job("Training and testing", F.training_args(self.win.project))
        except RuntimeError as e:
            QMessageBox.warning(self, "Can't start", str(e))

    def download(self):
        self.win.start_job("Downloading datasets", ["data", "--download", "rirs,background,negatives"])

    def link_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Folder containing mit_rirs, fma_16k, negative_datasets")
        if d:
            self.win.start_job("Linking datasets", ["data", "--link", d])

    def refresh(self):
        p = self.win.project
        if p is None:
            return
        lines, can = F.training_info(p)
        busy = self.win.job_running()
        self.text.setText("The computer learns your wake word. You just wait.")
        self.lines.setText("\n\n".join(lines))
        from . import data as D
        missing = bool(D.ready())
        self.dl.setVisible(missing)
        self.link.setVisible(missing)
        self.go.setEnabled(can and not busy)
        _, rep = F.latest_report(p)
        self.nxt.setVisible(rep is not None)
        self.go.setText("Train again" if rep is not None else "Train and test it")


class TryPage(SimplePage):
    def __init__(self, win):
        super().__init__(win, "How did it do?")
        self.verdict = lbl("", 18, 600)
        self.v.insertWidget(1, self.verdict)
        self.res = lbl("", 15, 500, TEXT, wrap=False)
        self.res.setMinimumHeight(24)
        self.v.insertWidget(4, self.res)
        self.try_btn = btn("Say it now to test it", None, self.try_it)
        self.copy_btn = btn("Copy ESPHome lines", None, self.copy)
        self.save_btn = btn("Save the two files…", "primary", self.save)
        self.more_btn = btn("Record another round", None, self.more)
        for b in (self.try_btn, self.copy_btn, self.save_btn, self.more_btn):
            self.row.addWidget(b)
        self.row.addStretch()
        self.cutoff = 0.97
        self.win.rec.clip.connect(self.on_clip)
        self.listening = False

    def refresh(self):
        p = self.win.project
        if p is None:
            return
        run, rep = F.latest_report(p)
        self.run = run
        if rep is None:
            self.verdict.setText("Nothing to show yet")
            self.text.setText("Train the model first (step 4). This page then tells you, in plain words, how well it works.")
            self.lines.setText("")
            for b in (self.try_btn, self.copy_btn, self.save_btn):
                b.setEnabled(False)
            return
        level, head, lines, c = F.explain(p, rep)
        self.cutoff = c
        col = {"good": GREEN, "ok": AMBER, "bad": RED}[level]
        self.verdict.setText(head)
        self.verdict.setStyleSheet(f"color: {col};")
        self.text.setText("")
        self.lines.setText("\n".join(lines))
        for b in (self.try_btn, self.copy_btn, self.save_btn):
            b.setEnabled(True)

    def try_it(self):
        self.listening = True
        self.res.setText("Listening… say your wake word")
        self.win.rec.start()
        self.win.rec.set_paused(False)

    def on_clip(self, audio):
        if not self.listening:
            return
        self.listening = False
        self.win.rec.set_paused(True)
        from . import evaluate as E
        p = self.win.project
        t, prob = E.trace(str(p.path("runs", self.run, f"{p.name}.tflite")), np.asarray(audio, dtype=np.float32), p.sliding_window)
        peak = float(prob.max()) if len(prob) else 0.0
        ok = peak > self.cutoff
        self.res.setText(("✓ That would have woken it" if ok else "✗ That would not have woken it") + f"  (score {peak:.2f})")
        self.res.setStyleSheet(f"color: {GREEN if ok else RED};")

    def more(self):
        p = self.win.project
        p.extra_rounds += 1
        p.save()
        self.win.go(2)

    def copy(self):
        QGuiApplication.clipboard().setText(F.ESPHOME_SNIPPET.format(name=self.win.project.name))
        self.res.setText("Copied. Paste it into the speaker's YAML.")
        self.res.setStyleSheet(f"color: {DIM};")

    def save(self):
        from .cli import export
        p = self.win.project
        d = QFileDialog.getExistingDirectory(self, "Where should the two files go? (e.g. your ESPHome wake_words folder)")
        if not d:
            return
        export(p, self.run, None, d)
        self.res.setText(f"Saved {p.name}.tflite and {p.name}.json to {d}")
        self.res.setStyleSheet(f"color: {GREEN};")


# =========================================================================================== settings
class SettingsDialog(QDialog):
    def __init__(self, parent, p: Project):
        super().__init__(parent)
        self.p = p
        self.setWindowTitle("Settings")
        self.setMinimumWidth(460)
        f = QFormLayout(self)
        f.setContentsMargins(24, 24, 24, 24)
        f.setSpacing(14)
        self.sens = QComboBox()
        for t, v in (("Fewer false wake-ups", 0.1), ("Balanced", 0.2), ("Wakes more easily", 0.5)):
            self.sens.addItem(t, v)
        self.sens.setCurrentIndex(min(range(3), key=lambda i: abs(self.sens.itemData(i) - p.max_faph)))
        self.length = QComboBox()
        for t, v in (("Quick (about 10 min)", 8000), ("Normal (about 25 min)", 20000), ("Thorough (about 40 min)", 30000)):
            self.length.addItem(t, v)
        self.length.setCurrentIndex(min(range(3), key=lambda i: abs(self.length.itemData(i) - p.steps)))
        from . import data as D
        self.tv = QCheckBox("Ignore TV and films")
        self.tv.setChecked(bool(p.tv) and D.tv_available())
        self.tv.setToolTip("Uses short clips from videos you own so the wake word learns to ignore TV dialogue.\n"
                           "You pick the folder the first time; nothing leaves your computer.")
        f.addRow("Sensitivity", self.sens)
        f.addRow("Training length", self.length)
        f.addRow("", self.tv)
        bb = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.save)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def save(self):
        p = self.p
        p.max_faph = float(self.sens.currentData())
        p.steps = int(self.length.currentData())
        from . import data as D
        want_tv = self.tv.isChecked()
        if want_tv and not D.tv_available():
            d = QFileDialog.getExistingDirectory(self, "Pick a folder of films / TV episodes you own (ideally 50+ titles)",
                                                 str(Path.home()))
            if not d:
                want_tv = False
            else:
                p.tv, p.tv_bg = 2.0, True
                p.save()
                self.accept()
                try:
                    self.parent().start_job("Preparing TV audio", ["tv", "--videos", d, "--project", p.name])
                except RuntimeError as e:
                    QMessageBox.information(self.parent(), "TV and films", f"{e}\n\nTick it again in Settings afterwards.")
                return
        p.tv, p.tv_bg = (2.0, True) if want_tv else (0.0, False)
        p.save()
        self.accept()


class CompareDialog(QDialog):
    """All tested models side by side, each at the cutoff where they wake equally often."""
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Compare models")
        self.resize(960, 420)
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 20)
        v.setSpacing(10)
        rows, basis = F.compare_rows(win.project)
        v.addWidget(lbl("Compare models", 24, 600))
        v.addWidget(lbl(f"Compared fairly: {basis}. Fewer false wake-ups is better." if rows else
                        "Nothing tested yet. Add a model file to test it.", 14, 400, DIM))
        cols = ["Model", "Sensitivity", "British", "American", "Your voice", "TV / hour", "Chatter / hour", "Look-alikes"]
        t = QTableWidget(len(rows), len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QTableWidget.NoEditTriggers)
        t.setSelectionMode(QTableWidget.NoSelection)
        t.horizontalHeader().setStretchLastSection(True)
        t.setStyleSheet("QTableWidget{background:#242426;color:#F2F2F7;gridline-color:#38383A;border:1px solid #38383A;"
                        "border-radius:8px}QHeaderView::section{background:#2C2C2E;color:#AEAEB2;border:none;"
                        "padding:6px}QTableWidget::item{padding:6px}")
        t.setShowGrid(False)
        t.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        t.verticalHeader().setDefaultSectionSize(40)

        def pct(pos, start):
            vals = [x for k, x in pos.items() if k.startswith(start) and k.endswith("clean")]
            return f"{vals[0] * 100:.0f}%" if vals else "-"
        for r, row in enumerate(rows):
            cells = [row["model"], f"{row['cutoff']:.2f}", pct(row["pos"], "British"), pct(row["pos"], "American"),
                     pct(row["pos"], "your voice"), "-" if row["tv"] is None else f"{row['tv']:.2f}",
                     "-" if row["chatter"] is None else f"{row['chatter']:.2f}",
                     "-" if row["near"] is None else f"{row['near'] * 100:.0f}%"]
            for c, text in enumerate(cells):
                t.setItem(r, c, QTableWidgetItem(text))
        t.resizeColumnsToContents()
        v.addWidget(t, 1)
        bb = QHBoxLayout()
        bb.addWidget(btn("Add a model file…", "primary", self.add))
        bb.addStretch()
        bb.addWidget(btn("Close", None, self.accept))
        v.addLayout(bb)

    def add(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Choose model files", str(Path.home()), "Wake word models (*.tflite)")
        if files:
            self.accept()
            self.win.start_job("Testing models", ["test", self.win.project.name, "--model", *files])


# =========================================================================================== window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Wakeword Studio")
        self.resize(780, 540)
        self.setMinimumSize(700, 480)
        self.project: Project | None = F.current_project()
        self.rec = Recorder()
        self.step = 0
        self._job_key = ""

        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        body = QHBoxLayout()
        body.setSpacing(0)
        outer.addLayout(body, 1)

        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(210)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(12, 18, 12, 14)
        sv.setSpacing(4)
        self.items = []
        for i, n in enumerate(F.STEP_NAMES):
            it = SideItem(n)
            it.clicked.connect(lambda _=False, i=i: self.go(i))
            sv.addWidget(it)
            self.items.append(it)
        sv.addStretch()
        sv.addWidget(lbl("Settings are in the menu", 13, 400, "#8E8E93"))
        body.addWidget(side)

        self.stack = QStackedWidget()
        self.pages = [WakePage(self), SoundsPage(self), VoicePage(self), PracticePage(self), TrainPage(self), TryPage(self)]
        for pg in self.pages:
            self.stack.addWidget(pg)
        body.addWidget(self.stack, 1)
        for i in range(5):
            self.pages[i].done.connect(lambda i=i: self.go(i + 1))

        # job banner
        self.banner = QFrame()
        self.banner.setObjectName("banner")
        bl = QHBoxLayout(self.banner)
        bl.setContentsMargins(16, 8, 16, 8)
        self.job_text = lbl("", 14, 500, TEXT, wrap=False)
        self.job_bar = QProgressBar()
        self.job_bar.setTextVisible(False)
        self.job_bar.setFixedWidth(220)
        self.job_stop = btn("Stop", "link", self.stop_job)
        self.job_log = btn("Details", "link", self.show_log)
        bl.addWidget(self.job_text)
        bl.addStretch()
        bl.addWidget(self.job_bar)
        bl.addWidget(self.job_log)
        bl.addWidget(self.job_stop)
        self.banner.setVisible(False)
        outer.addWidget(self.banner)

        self.build_menu()
        self.timer = QTimer(self, interval=1000, timeout=self.tick)
        self.timer.start()
        self.step = self.initial_step()
        self.refresh()

    # ---- menu
    def build_menu(self):
        mb = self.menuBar()
        m = mb.addMenu("Wake word")
        for text, slot in (("New wake word…", self.new_word), ("Switch wake word…", self.switch_word),
                           ("Compare models…", self.compare)):
            a = QAction(text, self)
            a.triggered.connect(slot)
            m.addAction(a)
        r = mb.addMenu("Recordings")
        a = QAction("Undo my last recording", self)
        a.triggered.connect(lambda: (self.project and F.undo_rec(self.project), self.refresh(stay=True)))
        r.addAction(a)
        for sess in ("round 1", "round 2", "sentences"):
            a = QAction(f"Redo {F.phase_label(sess)}…", self)
            a.triggered.connect(lambda _=False, x=sess: self.redo_phase(x))
            r.addAction(a)
        a = QAction("Clear all my recordings…", self)
        a.triggered.connect(self.clear_recordings)
        r.addAction(a)
        s = mb.addMenu("Settings")
        a = QAction("Settings…", self)
        a.setShortcut("Ctrl+,")
        a.triggered.connect(self.open_settings)
        s.addAction(a)

    def compare(self):
        if self.project:
            CompareDialog(self).exec()

    def new_word(self):
        self.project = None
        self.step = 0
        self.pages[0].change()
        self.refresh()

    def switch_word(self):
        from PySide6.QtWidgets import QInputDialog
        names = list_projects()
        if len(names) < 2:
            QMessageBox.information(self, "Switch wake word", "You only have one wake word so far. Use New wake word… to add another.")
            return
        n, ok = QInputDialog.getItem(self, "Switch wake word", "Wake word:", names, 0, False)
        if ok:
            self.set_project(Project.load(n))
            self.step = self.initial_step()
            self.refresh()

    def redo_phase(self, sess: str):
        p = self.project
        if p is None or sess not in [x[1] for x in F.phases(p)]:
            return
        if QMessageBox.question(self, "Redo", f"Delete your recordings of {F.phase_label(sess)} and record them again?",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        F.redo_phase(p, sess)
        self.step = 2
        pg = self.pages[2]
        pg._after = "resume"
        pg.after_done()
        self.refresh()

    def clear_recordings(self):
        if self.project is None:
            return
        n = F.n_wake(self.project)
        if QMessageBox.question(self, "Clear recordings", f"Delete every recording of your voice for this wake word ({n} clips)?\n\nThis can't be undone.",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            F.clear_recs(self.project)
            self.pages[2].stack.setCurrentIndex(0)
            self.refresh()

    def open_settings(self):
        if self.project:
            SettingsDialog(self, self.project).exec()
            self.refresh()

    # ---- state
    def set_project(self, p: Project):
        self.project = p
        F.remember_project(p.name)

    def initial_step(self) -> int:
        j = F.job_step(J.current())
        if j is not None:
            return j
        return min(F.reach_of(F.done_flags(self.project)), 5)

    def go(self, i: int):
        reach = F.reach_of(F.done_flags(self.project))
        if i > reach:
            return
        if self.step == 2 and i != 2:
            self.pages[2].leave()
        self.step = i
        self.refresh()

    def refresh(self, stay=False):
        flags = F.done_flags(self.project)
        reach = F.reach_of(flags)
        self.step = max(0, min(self.step, reach))
        for i, it in enumerate(self.items):
            st = "current" if i == self.step else ("done" if i < 5 and flags[i] and i < reach else "future")
            it.set_state(st, i <= reach)
        self.stack.setCurrentIndex(self.step)
        pg = self.pages[self.step]
        if not stay:
            pg.refresh()
        else:
            if self.step in (3, 4, 5):
                pg.refresh()

    # ---- jobs
    def start_job(self, title, args):
        J.start(title, args)
        self.tick()
        self.refresh()

    def job_running(self) -> bool:
        j = J.current()
        return bool(j and j["running"])

    def stop_job(self):
        J.stop()
        self.tick()

    def show_log(self):
        """A live terminal view of what the running job prints."""
        if getattr(self, "_log_win", None) and self._log_win.isVisible():
            self._log_win.raise_()
            return
        d = QDialog(self)
        d.setWindowTitle("What's happening")
        d.resize(860, 480)
        lay = QVBoxLayout(d)
        lay.setContentsMargins(12, 12, 12, 12)
        box = QPlainTextEdit()
        box.setReadOnly(True)
        box.setLineWrapMode(QPlainTextEdit.NoWrap)
        box.setStyleSheet("QPlainTextEdit{background:#0B0B0C;color:#D1D1D6;border:1px solid #38383A;border-radius:8px;"
                          "font-family:'JetBrains Mono','DejaVu Sans Mono',monospace;font-size:12px;padding:8px}")
        lay.addWidget(box)

        def update():
            text = J.tail(J.current(), 400) or "No log yet."
            bar = box.verticalScrollBar()
            stick = bar.value() >= bar.maximum() - 4
            if text != box.toPlainText():
                box.setPlainText(text)
                if stick:
                    bar.setValue(bar.maximum())
        t = QTimer(d, interval=1000, timeout=update)
        update()
        box.verticalScrollBar().setValue(box.verticalScrollBar().maximum())
        t.start()
        self._log_win = d
        d.show()

    def eta_text(self, step: int) -> str:
        """Time left from the speed over the last few minutes, smoothed and rounded so it doesn't jump around."""
        now = time.time()
        hist = self.__dict__.setdefault("_eta_hist", [])
        if hist and step < hist[-1][1]:
            hist.clear()
            self._eta_ema = None
        if not hist or now - hist[-1][0] >= 5:
            hist.append((now, step))
        del hist[:-60]
        t0, s0 = hist[0]
        if now - t0 < 90 or step <= s0:
            return "  ·  working out the time left"
        left = (self.project.steps - step) / ((step - s0) / (now - t0)) / 60
        ema = getattr(self, "_eta_ema", None)
        self._eta_ema = left if ema is None else ema + 0.1 * (left - ema)
        m = max(1, int(round(self._eta_ema / 5.0)) * 5) if self._eta_ema > 7 else max(1, round(self._eta_ema))
        return f"  ·  about {m} min left"

    def tick(self):
        j = J.current()
        running = bool(j and j["running"])
        failed = bool(j and not running and j.get("exit") not in (0, 143))
        if running or failed:
            prog = J.progress(j)
            frac, extra = 0, ""
            m = re.search(r"training step (\d+)", prog)
            if m and self.project:
                n = int(m.group(1))
                frac = n / max(1, self.project.steps)
                extra = self.eta_text(n)
            else:
                m2 = re.search(r"(\d+)/(\d+)$", prog)
                if m2:
                    frac = int(m2.group(1)) / max(1, int(m2.group(2)))
            self.job_text.setText((f"{j['title']}… {int(frac * 100)}%{extra}" if running and frac else f"{j['title']}…{extra}" if running else f"{j['title']} didn't finish"))
            self.job_text.setStyleSheet(f"color: {TEXT if running else AMBER};")
            self.job_bar.setVisible(running)
            self.job_bar.setMaximum(1000)
            self.job_bar.setValue(int(frac * 1000) if frac else 0)
            if running and not frac:
                self.job_bar.setMaximum(0)
            self.job_stop.setVisible(running)
            self.banner.setVisible(True)
        else:
            self.banner.setVisible(False)
        key = f"{j['log']}:{j.get('exit')}" if j and not running else ""
        if key and key != self._job_key:
            self._job_key = key
            self.refresh()
        elif running and self.step in (3, 4):
            self.pages[self.step].refresh()

    def closeEvent(self, e):
        self.rec.stop()
        super().closeEvent(e)


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Wakeword Studio")
    app.setDesktopFileName("wakeword-studio")
    app.setStyleSheet(QSS)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

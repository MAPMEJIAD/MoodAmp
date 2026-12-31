"""Character selection shared by the launcher and the amplifier."""
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import (
    QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
)
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from .paths import ASSETS


class CharacterCard(QPushButton):
    def __init__(self, key, name, scene, accent, current):
        super().__init__()
        self.key = key
        self.name = name
        self.scene = scene
        self.accent = QColor(accent)
        self.current = current
        self.setAccessibleName(f"{name} · {scene}" + (" · выбран" if current else ""))
        self.setAutoDefault(False)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(300, 324)
        self.image = QPixmap(str(ASSETS.parent / "docs" / "screenshots" / f"{key}-player.jpg"))

    def paintEvent(self, event):
        box = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        active = self.underMouse() or self.hasFocus()
        shape = QPainterPath()
        shape.addRoundedRect(box, 14, 14)
        with QPainter(self) as p:
            p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
            p.setClipPath(shape)
            p.fillPath(shape, self.accent.darker(380))
            if not self.image.isNull():
                # Frame the musician in the right half of the player screenshot.
                width = self.image.width() * .5
                height = width * box.height() / box.width()
                p.drawPixmap(box, self.image, QRectF(width, 0, width, height))
            fade = QLinearGradient(0, 0, 0, box.height())
            fade.setColorAt(0, QColor(9, 8, 12, 0 if active else 26))
            fade.setColorAt(.5, QColor(9, 8, 12, 15))
            fade.setColorAt(.8, QColor(9, 8, 12, 207))
            fade.setColorAt(1, QColor("#0d0c10"))
            p.fillPath(shape, fade)
            if self.isDown():
                p.fillPath(shape, QColor(0, 0, 0, 65))
            font = QFont("Segoe UI")
            font.setPixelSize(27)
            font.setWeight(QFont.DemiBold)
            p.setFont(font)
            p.setPen(QColor("#fff6ef"))
            p.drawText(20, 267, self.name)
            font.setPixelSize(15)
            font.setWeight(QFont.Medium)
            p.setFont(font)
            p.setPen(self.accent)
            p.drawText(21, 293, self.scene)
            if self.current:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(10, 9, 12, 210))
                p.drawRoundedRect(QRectF(14, 14, 94, 29), 14, 14)
                p.setPen(self.accent)
                p.drawText(QRectF(14, 13, 94, 29), Qt.AlignCenter, "Сейчас")
            p.setClipping(False)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(self.accent if active else QColor("#514950"), 2 if active else 1))
            p.drawPath(shape)


class CharacterChooser(QDialog):
    def __init__(self, parent=None, current=None):
        super().__init__(parent)
        self.selection = None
        self.setWindowTitle("MoodAmp")
        self.setStyleSheet("""
            QDialog { background: #141216; }
            QLabel { color: #fff6ef; font: 600 26px 'Segoe UI'; }
            QLabel#hint { color: #bfb3b0; font: 14px 'Segoe UI'; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 22, 26, 23)
        layout.setSpacing(15)
        layout.addWidget(QLabel("Выбрать гитариста" if current else "Что будем слушать?"))
        cards = QHBoxLayout()
        cards.setSpacing(16)
        layout.addLayout(cards)
        for key, name, scene, accent in (
            ("charlie", "Charlie Rose", "Концерт и студия", "#ff8e9b"),
            ("doomer", "Doomer", "Вечерний двор · VHS", "#ffca89"),
        ):
            card = CharacterCard(key, name, scene, accent, key == current)
            card.clicked.connect(lambda checked=False, k=key: self.select(k))
            cards.addWidget(card)
            if key == current:
                card.setFocus()
        hint = QLabel("При смене сцены сохранятся трек и позиция." if current else
                      "Нажми F2 в плеере, чтобы сменить гитариста.")
        hint.setObjectName("hint")
        layout.addWidget(hint)
        self.setFixedSize(self.sizeHint())

    def select(self, key):
        self.selection = key
        self.accept()

"""Interfaz PySide6 opcional: ventana convencional + burbuja en sesiones X11."""
from __future__ import annotations

from html import escape
import os
import sys

from PySide6.QtCore import QPoint, QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPushButton, QTextBrowser, QVBoxLayout, QWidget, QFileDialog,
)

from .app import OrbiService
from .config import Settings, save_settings


STYLE = """
QMainWindow, QWidget#Root { background-color: #101b2d; color: #e8f1fb; }
QLabel { color: #e8f1fb; }
QTextBrowser { background-color: #192a43; border: 1px solid #37516c; border-radius: 15px;
  color: #f1f5f9; padding: 12px; font-size: 13px; }
QLineEdit { background-color: #1d3048; border: 1px solid #3c5974; border-radius: 16px;
  padding: 12px; color: #fff; font-size: 13px; }
QPushButton { background-color: #235c80; border: none; border-radius: 13px;
  padding: 9px 13px; font-weight: 600; color: white; }
QPushButton:hover { background-color: #2d799e; }
QPushButton:disabled { background-color: #31445a; color: #879aaa; }
QPushButton#Send { background-color: #3d9eb7; color: #071c2c; }
"""


class ChatWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, service: OrbiService, message: str):
        super().__init__()
        self.service = service
        self.message = message

    def run(self):
        try:
            self.done.emit(self.service.ask(self.message, "personal"))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class IndexWorker(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, service: OrbiService):
        super().__init__()
        self.service = service

    def run(self):
        try:
            self.done.emit(self.service.index())
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class BubbleWindow(QWidget):
    def __init__(self, main_window: "OrbiWindow"):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint)
        self.main_window = main_window
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedSize(70, 70)
        self.drag_start: QPoint | None = None
        self.moved = False
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(screen.right() - 95, screen.bottom() - 110)
        self.setToolTip("Orbi — clic para abrir, arrastrar para mover")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#142f50"))
        painter.drawEllipse(QRectF(5, 5, 60, 60))
        painter.setBrush(QColor("#4abbd2"))
        painter.drawEllipse(QRectF(14, 14, 42, 42))
        painter.setPen(QPen(QColor("#e6bf77"), 5))
        painter.drawArc(QRectF(4, 23, 64, 28), 205 * 16, 305 * 16)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#f5ffff"))
        painter.drawEllipse(QRectF(33, 30, 9, 9))
        painter.end()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_start = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self.moved = False

    def mouseMoveEvent(self, event):
        if self.drag_start is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.moved = True
            self.move(event.globalPosition().toPoint() - self.drag_start)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if not self.moved:
                self.main_window.showNormal()
                self.main_window.raise_()
                self.main_window.activateWindow()
            self.drag_start = None


class OrbiWindow(QMainWindow):
    def __init__(self, settings: Settings, show_bubble: bool = False):
        super().__init__()
        self.settings = settings
        self.service = OrbiService(settings)
        self.worker = None
        self.index_worker = None
        self.bubble = None
        self.setWindowTitle("Orbi — Tu agente local")
        self.resize(800, 630)
        self.setMinimumSize(540, 420)
        self.setStyleSheet(STYLE)
        root = QWidget()
        root.setObjectName("Root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(22, 20, 22, 20)
        outer.setSpacing(12)
        title = QLabel("◉  ORBI")
        title.setFont(QFont("Sans Serif", 24, QFont.Weight.Bold))
        outer.addWidget(title)
        subtitle = QLabel("Tu asistente local · Archivos, documentos y herramientas seguras")
        subtitle.setStyleSheet("color:#9db6cc; font-size:12px;")
        outer.addWidget(subtitle)
        toolbar = QHBoxLayout()
        self.toolbar_buttons = []
        for label, handler in (("+ Carpeta", self.add_folder), ("Indexar", self.start_index),
                               ("Autorizar movimiento", self.authorize), ("Burbuja", self.toggle_bubble)):
            button = QPushButton(label)
            button.clicked.connect(handler)
            toolbar.addWidget(button)
            self.toolbar_buttons.append(button)
        outer.addLayout(toolbar)
        self.transcript = QTextBrowser()
        self.transcript.setOpenExternalLinks(False)
        outer.addWidget(self.transcript, stretch=1)
        controls = QHBoxLayout()
        self.message = QLineEdit()
        self.message.setPlaceholderText("Busca el PDF de Poisson, ¿qué dice mi informe DQN?, abre el segundo...")
        self.message.returnPressed.connect(self.send)
        controls.addWidget(self.message)
        self.send_button = QPushButton("Enviar")
        self.send_button.setObjectName("Send")
        self.send_button.clicked.connect(self.send)
        controls.addWidget(self.send_button)
        outer.addLayout(controls)
        self.status = QLabel("Listo · Las operaciones de escritura requieren aprobación")
        self.status.setStyleSheet("color:#9db6cc; font-size:11px;")
        outer.addWidget(self.status)
        self.setCentralWidget(root)
        self.add_chat("Orbi", "¡Hola! Soy Orbi. Busca documentos, consulta su contenido o escribe 'ayuda'.")
        self.add_chat("Orbi", "Para la búsqueda por contenido, presiona 'Indexar'. Solo leo carpetas autorizadas.")
        if show_bubble:
            self.toggle_bubble()

    def add_chat(self, who: str, text: str):
        color = "#58c8df" if who == "Orbi" else "#e9bf80"
        safe_text = escape(text).replace("\n", "<br>")
        self.transcript.append(f"<p style='line-height:1.4'><b style='color:{color}'>{escape(who)}</b><br>{safe_text}</p>")
        sb = self.transcript.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _set_busy(self, busy: bool):
        self.message.setEnabled(not busy)
        self.send_button.setEnabled(not busy)
        for button in self.toolbar_buttons:
            button.setEnabled(not busy)
        self.status.setText("Procesando en segundo plano..." if busy else "Listo")

    def send(self):
        question = self.message.text().strip()
        if not question or (self.worker and self.worker.isRunning()) or (self.index_worker and self.index_worker.isRunning()):
            return
        self.message.clear()
        self.add_chat("Tú", question)
        self._set_busy(True)
        self.worker = ChatWorker(self.service, question)
        self.worker.done.connect(self._got_answer)
        self.worker.failed.connect(self._error)
        self.worker.start()

    def _got_answer(self, result: dict):
        self.add_chat("Orbi", result["reply"])
        self._set_busy(False)

    def _error(self, text: str):
        self.add_chat("Orbi", "Error: " + text)
        self._set_busy(False)

    def start_index(self):
        if (self.worker and self.worker.isRunning()) or (self.index_worker and self.index_worker.isRunning()):
            return
        if not self.settings.roots:
            QMessageBox.warning(self, "Sin carpetas", "Agrega una carpeta antes de indexar.")
            return
        self._set_busy(True)
        self.index_worker = IndexWorker(self.service)
        self.index_worker.done.connect(self._index_done)
        self.index_worker.failed.connect(self._error)
        self.index_worker.start()

    def _index_done(self, result: dict):
        self._set_busy(False)
        mode = "semántico" if result["embedding_mode"] else "léxico (Ollama no disponible)"
        self.add_chat("Orbi", f"Índice {mode}: {result['indexed']} indexados, "
                               f"{result['unchanged']} sin cambios, {len(result['errors'])} errores.")
        if result["errors"]:
            self.add_chat("Orbi", "Primeros errores:\n" + "\n".join(result["errors"][:4]))

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Autorizar una carpeta para Orbi")
        if folder:
            from pathlib import Path
            root = Path(folder).resolve()
            if root not in self.settings.roots:
                self.settings.roots.append(root)
                save_settings(self.settings)
                self.add_chat("Orbi", f"Carpeta autorizada: {root}")

    def authorize(self):
        token, ok = QInputDialog.getText(self, "Autorizar operación",
                                          "Introduce el código de 12 caracteres de la vista previa:")
        if not ok or not token.strip():
            return
        choice = QMessageBox.question(self, "Confirmación", "¿Autorizar la operación de movimiento "
                                      "asociada a ese código? No se sobrescribirán archivos.")
        if choice != QMessageBox.StandardButton.Yes:
            return
        try:
            result = self.service.tools.approve_move(token.strip(), "personal")
            self.add_chat("Orbi", result)
        except Exception as exc:
            self.add_chat("Orbi", f"No se ejecutó: {exc}")

    def toggle_bubble(self):
        if os.environ.get("XDG_SESSION_TYPE", "").lower() != "x11":
            QMessageBox.information(self, "Compatibilidad Wayland",
                "En esta sesión Wayland se utiliza la ventana independiente. "
                "La burbuja arrastrable requiere X11 en esta versión.")
            return
        if self.bubble is None:
            self.bubble = BubbleWindow(self)
            self.bubble.show()
        elif self.bubble.isVisible():
            self.bubble.hide()
        else:
            self.bubble.show()

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "Orbi", "Hay una consulta en proceso; termina antes de cerrar.")
            event.ignore()
            return
        if self.index_worker and self.index_worker.isRunning():
            QMessageBox.information(self, "Orbi", "La indexación está activa; termina antes de cerrar.")
            event.ignore()
            return
        if self.bubble:
            self.bubble.close()
        event.accept()


def launch(settings: Settings, *, bubble: bool = False) -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Orbi")
    window = OrbiWindow(settings, show_bubble=bubble)
    window.show()
    return app.exec()

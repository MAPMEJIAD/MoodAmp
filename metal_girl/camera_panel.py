from pathlib import Path
import json
import sys
import time
from statistics import median

from PySide6.QtCore import QProcess, QTimer
from PySide6.QtWidgets import QCheckBox, QLabel, QPushButton, QProgressBar, QVBoxLayout, QWidget
from .headcam import CAPTURE_BLOCKED, MAX_GAP, DEFAULT, MODES, NodDetector, rest_measurement

STEPS = ('Сиди спокойно', 'Хэдбэнг', 'Сильный хэдбэнг · комфортный максимум')


CALIBRATION_LABEL = f'Калибровка · {len(STEPS)} этапа по 5 сек'


PHASES = {
    b"start": "запуск процесса",
    b"model": "загрузка модели",
    b"open": "открытие камеры",
    b"read": "ожидание первого кадра",
    b"process": "обработка первого кадра",
    b"stream": "обработка видеопотока",
}


class CameraPanel(QWidget):
    def __init__(self, view, settings):
        super().__init__()
        self.view, self.settings = view, settings
        self.profile = json.loads(settings.value('headcam/profile',json.dumps(DEFAULT)))
        self.detector = NodDetector(self.profile)
        self.stage = None
        self.phase = b"start"
        self.worker = QProcess(self)
        self.worker.readyReadStandardOutput.connect(self.receive)
        self.worker.readyReadStandardError.connect(self.worker.readAllStandardError)
        self.worker.finished.connect(self.stopped)
        self.worker.errorOccurred.connect(self.failed)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0,8,0,0)
        self.enable = QCheckBox('Управлять кивками через камеру')
        self.enable.setStyleSheet('color:#fff1df;font:14px "Segoe UI"')
        self.enable.toggled.connect(self.toggle)
        self.status = QLabel('Камера выключена')
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(7)
        self.bar.setStyleSheet('QProgressBar{background:#393135;border:0} QProgressBar::chunk{background:#ed7d8b}')
        self.prompt = QLabel()
        self.prompt.setWordWrap(True)
        self.start = QPushButton(CALIBRATION_LABEL)
        self.start.setEnabled(False)
        self.start.clicked.connect(self.calibrate)
        for widget in (self.enable,self.status,self.bar,self.prompt,self.start):
            layout.addWidget(widget)
        if CAPTURE_BLOCKED:
            self.enable.setEnabled(False)
            self.status.setWordWrap(True)
            self.status.setText("Камера временно отключена после сбоя видеодрайвера AMD. Калибровка сохранена.")
        self.bar.hide()
        self.prompt.hide()

    def toggle(self,on):
        if on and CAPTURE_BLOCKED:
            self.enable.setChecked(False)
            return
        args = ['-u','-m','metal_girl.headcam']
        self.reset_stage()
        self.view.camera_level = 0
        self.detector = NodDetector(self.profile)
        self.bar.setVisible(on)
        self.bar.setValue(0)
        if on:
            self.phase = b"start"
            self.status.setText('Запуск камеры…')
            python = Path(sys.executable)
            if python.name.lower() == "charlieplayer.exe":
                python = python.with_name("python.exe")
            self.worker.start(str(python),args)
            self.timer.start(80)
        else:
            self.timer.stop()
            self.start.setEnabled(False)
            if self.worker.state() != QProcess.NotRunning:
                self.enable.setEnabled(False)
                self.status.setText('Отключение камеры…')
                self.worker.closeWriteChannel()
                return
            self.status.setText('Камера выключена')

    def stopped(self,*args):
        self.receive()
        if self.enable.isChecked():
            self.failed()
        elif not self.enable.isEnabled() and not CAPTURE_BLOCKED:
            self.status.setText('Камера выключена')
        self.enable.setEnabled(not CAPTURE_BLOCKED)

    def failed(self,*args):
        if self.enable.isChecked():
            self.enable.setChecked(False)
            self.enable.setEnabled(not CAPTURE_BLOCKED)
            self.status.setText(f'Сбой камеры · {PHASES[self.phase]}')

    def receive(self):
        while self.worker.canReadLine():
            fields = bytes(self.worker.readLine()).split()
            if len(fields)!=2:
                continue
            if fields[0] == b"stage" and fields[1] in PHASES:
                self.phase = fields[1]
                continue
            try:
                t = float(fields[0])
                pitch = None if fields[1]==b'None' else float(fields[1])
            except ValueError:
                continue
            self.phase = b"stream"
            if pitch is None:
                continue
            self.detector.feed(t,pitch)
            if self.stage is not None and self.begin<=t<=self.begin+5:
                self.samples.append((t,pitch,self.detector.amplitude))

    def reset_stage(self):
        self.stage = None
        self.start.setText(CALIBRATION_LABEL)
        self.prompt.hide()

    def calibrate(self):
        if self.stage is None:
            self.results = []
            self.prompt.show()
        self.stage = len(self.results)
        self.start.setText('Повторить этап')
        self.begin = time.monotonic()+2
        self.samples = []
        self.retry = False
        self.detector = NodDetector(self.profile)
        self.view.camera_level = 0

    def refresh(self):
        if self.phase != b"stream":
            self.status.setText(f'Камера · {PHASES[self.phase]}…')
            return
        now = time.monotonic()
        d = self.detector
        found = now-d.last < .45
        level = d.current(now)
        self.view.camera_level = level if self.stage is None else 0
        holding = not found and level >= 2
        self.start.setEnabled(found or holding)
        self.status.setText(f'Лицо в кадре · {d.amplitude:.1f}° · {MODES[level]}' if found else 'Ожидание лица в кадре')
        if holding:
            self.status.setText(f'Лицо перекрыто · удержание · {MODES[level]}')
        self.bar.setValue(min(100,round(100*d.amplitude/self.profile[-1])))
        if self.stage is None:
            return
        if self.retry:
            return
        left = self.begin+5-now
        if left>0:
            timing = 'Приготовься' if left>5 else f'{int(left)+1} сек'
            if self.stage == 0 and left <= 5:
                timing += f' · {len(self.samples)} кадров'
            self.prompt.setText(f'{self.stage+1}/{len(STEPS)} · {STEPS[self.stage]} · {timing}')
            return
        if self.stage == 0:
            value, error = rest_measurement(self.samples)
        else:
            valid = [a for _,_,a in self.samples if a>0]
            value = median(valid) if valid else 0.
            error = ''
            if now-d.last > MAX_GAP or len(self.samples)<24:
                error = f'Мало данных о лице ({len(self.samples)} кадров).'
            elif len(valid)<10:
                error = 'Не удалось распознать серию кивков.'
            elif value < max(4.,self.results[-1]+2.):
                error = f'Размах {value:.1f}° слишком близок к предыдущему этапу.'
        if error:
            self.retry = True
            self.prompt.setText(f'{self.stage+1}/{len(STEPS)} · {error} Повтори этап.')
            return
        self.results.append(round(value,2))
        if len(self.results)<len(STEPS):
            self.calibrate()
        else:
            # Keep the four-level detector and existing saved profiles compatible.
            rest, normal, strong = self.results
            light = round(rest + .4*(normal-rest), 2)
            self.profile = [rest, light, normal, strong]
            self.settings.setValue('headcam/profile',json.dumps(self.profile))
            self.detector = NodDetector(self.profile)
            self.reset_stage()
            self.prompt.setText('Сохранено · '+' / '.join(f'{v:.1f}°' for v in self.results))
            self.prompt.show()

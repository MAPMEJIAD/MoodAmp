"""Player window and animation controls."""
import math
import sys
import time
from pathlib import Path

from PySide6.QtCore import QSettings, QTimer, Qt
from PySide6.QtGui import QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QFileDialog, QFormLayout, QVBoxLayout, QHBoxLayout, QComboBox,
    QMessageBox, QSpinBox, QDialog, QDoubleSpinBox
)

from . import separation
from .amplifier import Amp
from .audio import AudioEngine, BANDS
from .stage import CharacterView


class SonyStyle(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Charlie Rose  •  Gothic Amplifier")
        self.setMinimumSize(1080, 700)
        self.resize(1200, 800)
        self.engine = AudioEngine()
        self.playlist = []
        self.current_index = -1
        self.duration = 0
        self._build_ui()
        self.engine.position_changed.connect(self.update_position)
        self.engine.state_changed.connect(self.update_state)
        self.engine.error.connect(self.show_error)
        self.engine.levels_changed.connect(self.amp.set_levels)
        self.engine.rhythm_ready.connect(self.girl_view.set_grid)
        self.engine.analysis_changed.connect(self.show_analysis_status)
        self.engine.state_changed.connect(self.girl_view.set_audio_state)
        self.engine.seeked.connect(self.girl_view.on_seek)
        self.clock_timer = QTimer(self)
        self.clock_timer.timeout.connect(self.update_clock)
        self.clock_timer.start(1000)
        self.update_clock()

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        view = CharacterView
        doomer = '--doomer' in sys.argv
        if doomer:
            from .mike import DoomerView
            view = DoomerView
            self.setWindowTitle("Doomer  •  Ритм")
        self.girl_view = view(self.engine)
        self.girl_view.setParent(root)
        QApplication.instance().aboutToQuit.connect(self.girl_view.shutdown)
        self.panel = QWidget(root) if doomer else root
        self.amp = Amp(self.panel, BANDS, doomer=doomer)
        self.preferences = QDialog(self)
        self.preferences.setWindowTitle("Настройки")
        self.preferences.setMinimumWidth(365)
        self.gear = self.amp.gear
        self.gear.clicked.connect(self.show_preferences)
        form = QFormLayout(self.preferences)
        form.setContentsMargins(22,18,22,20)
        form.setSpacing(12)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.preset = QComboBox()
        self.preset.addItems(["CUSTOM", "FLAT", "ROCK", "POP", "JAZZ", "CLASSICAL", "BASS BOOST"])
        self.preset.currentTextChanged.connect(self.apply_preset)
        form.addRow("Эквалайзер", self.preset)
        self.tempo = self._small_label("DANCE  —")
        self.tempo.setToolTip("Темп танца. На быстрых треках может быть вдвое ниже темпа песни.")
        form.addRow("Темп движения", self.tempo)
        self.sync_delay = QSpinBox()
        self.sync_delay.setRange(-500, 500)
        self.sync_delay.setSingleStep(10)
        self.sync_delay.setSuffix(" ms")
        self.sync_delay.setToolTip("Плюс — движение позже, минус — раньше. 0 — без поправки.")
        self.settings = QSettings("SonyEqualizer", "Dance")
        if not doomer:
            self.environment = QComboBox()
            self.environment.addItems(["Готическая сцена", "Студия"])
            self.environment.setCurrentIndex(int(self.settings.value("studio", False, type=bool)))
            self.environment.currentIndexChanged.connect(self.change_environment)
            self.girl_view.concert = self.environment.currentIndex() == 0
            form.addRow("Окружение", self.environment)
            self.lighting = QComboBox()
            self.lighting.addItems(["Прожекторы", "Концертный свет"])
            self.lighting.setToolTip("Концертный свет меняет яркость всей сцены в такт ударным.")
            self.lighting.setCurrentIndex(int(self.settings.value("live_lighting", False, type=bool)))
            self.lighting.setEnabled(self.girl_view.concert)
            self.girl_view.live_lighting = bool(self.lighting.currentIndex())
            self.girl_view.cabinet_light.connect(self.amp.set_lighting)
            self.lighting.currentIndexChanged.connect(self.change_lighting)
            form.addRow("Освещение", self.lighting)
        self.sync_delay.setValue(self.settings.value("delay_ms", 0, type=int))
        self.girl_view.delay_ms = self.sync_delay.value()
        self.sync_delay.valueChanged.connect(self.change_delay)
        form.addRow("Задержка движений", self.sync_delay)
        self.clock = QLabel("--:--")
        self.clock.setObjectName("clock")
        form.addRow("Время", self.clock)
        self.seek_slider = self.amp.track
        self.seek_slider.committed.connect(self.seek_to)
        self.seek_slider.sliderMoved.connect(self.preview_seek)
        self.volume_slider = self.amp.volume
        self.volume_slider.valueChanged.connect(lambda v: self.engine.set_volume(v/100))
        self.volume_slider.valueChanged.connect(self.volume_changed)
        self.mute_btn = self.amp.mute
        self.mute_btn.clicked.connect(self.toggle_mute)
        self.eq_sliders = self.amp.faders
        for i,slider in enumerate(self.eq_sliders):
            slider.valueChanged.connect(lambda v,idx=i:self.eq_changed(idx,v))
        actions = (self.open_files,self.previous_track,self.play_track,
                   self.engine.pause,self.engine.stop,self.next_track)
        for button,action in zip(self.amp.buttons,actions):
            button.clicked.connect(action)
        debug = QPushButton("Диагностика ритма     F8")
        debug.setToolTip("Диагностика ритма")
        self.debug_key = QShortcut(QKeySequence("F8"), self)
        self.debug_key.setContext(Qt.WidgetWithChildrenShortcut)
        self.debug_key.activated.connect(self.toggle_diagnostics)
        self.preferences_key = QShortcut(QKeySequence("F8"), self.preferences)
        self.preferences_key.activated.connect(self.toggle_diagnostics)
        debug.clicked.connect(self.toggle_diagnostics)
        form.addRow(debug)
        self.camera = None
        if not doomer:
            from .camera_panel import CameraPanel
            self.camera = CameraPanel(self.girl_view,self.settings)
            form.addRow(self.camera)
            self.preferences.finished.connect(lambda _: self.camera.reset_stage())
        self.monitor = QDialog(self)
        self.monitor_key = QShortcut(QKeySequence("F8"), self.monitor)
        self.monitor_key.activated.connect(self.monitor.close)
        self.monitor.setWindowTitle("Metal Girl · Диагностика ритма")
        self.monitor.setStyleSheet("background:#111415;color:#ff995b;font:14px Consolas;")
        panel = QVBoxLayout(self.monitor)
        self.readout = QLabel()
        self.readout.setMinimumSize(535,215)
        panel.addWidget(self.readout)
        analysis = QHBoxLayout()
        self.analyzer = QComboBox()
        self.analyzer.addItems(["Classic", "Hybrid · Demucs"])
        self.analyzer.setToolTip("Hybrid уточняет гитару и ударные в фоне. Звук остаётся исходным.")
        enabled = self.settings.value("demucs", separation.available(), type=bool)
        self.analyzer.setCurrentIndex(int(enabled))
        self.engine.set_demucs(enabled)
        self.analyzer.currentIndexChanged.connect(self.change_analyzer)
        analysis.addWidget(self.analyzer)
        self.analysis_status = QLabel("Ожидание трека")
        self.analysis_status.setTextFormat(Qt.PlainText)
        self.analysis_status.setWordWrap(True)
        analysis.addWidget(self.analysis_status, 1)
        panel.addLayout(analysis)
        self.stem_levels = QLabel()
        self.stem_levels.hide()
        panel.addWidget(self.stem_levels)
        gaze = QHBoxLayout()
        gaze.addWidget(QLabel("Взгляд на гриф каждые"))
        self.glance = QSpinBox()
        self.glance.setRange(1, 32)
        self.glance.setValue(self.settings.value("glance_bars", 4, type=int))
        gaze.addWidget(self.glance)
        gaze.addWidget(QLabel("такт.   На"))
        self.look_time = QDoubleSpinBox()
        self.look_time.setRange(.6, 3.)
        self.look_time.setSingleStep(.1)
        self.look_time.setValue(self.settings.value("glance_beats", 1.65, type=float))
        gaze.addWidget(self.look_time)
        gaze.addWidget(QLabel("доли"))
        panel.addLayout(gaze)
        self.glance.valueChanged.connect(self.change_gaze)
        self.look_time.valueChanged.connect(self.change_gaze)
        self.change_gaze()
        stance = QHBoxLayout()
        stance.addWidget(QLabel("Стойка"))
        self.stance = QComboBox()
        self.stance.addItems(["Авто", "Нога на комбике", "Ноги рядом"])
        self.stance.setToolTip("Во время глубокого наклона смена стойки ждёт окончания подъёма.")
        self.stance.setCurrentIndex(self.settings.value("stance_mode", 0, type=int))
        self.girl_view.stance_mode = self.stance.currentIndex()
        self.stance.currentIndexChanged.connect(self.change_stance)
        stance.addWidget(self.stance)
        panel.addLayout(stance)
        self.deep_controls = {}
        for key, label, low, high, step in (
                ('minimum','Мин. удержание, такты',1,8,1),
                ('maximum','Макс. удержание, такты',1,16,1),
                ('amplitude','Размах головы, °',15,25,1),
                ('frequency','Макс. частота, Гц',1,3,.1),
                ('rock','Размах корпуса, °',0,7,1),
                ('sensitivity','Чувствительность бочки',.5,2,.1)):
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            box = QDoubleSpinBox()
            box.setDecimals(0 if step==1 else 1)
            box.setRange(low,high)
            box.setSingleStep(step)
            box.setValue(self.settings.value('bent_'+key,getattr(self.girl_view.motion,key),type=float))
            row.addWidget(box)
            panel.addLayout(row)
            self.deep_controls[key] = box
        self.change_deep()
        for box in self.deep_controls.values():
            box.valueChanged.connect(self.change_deep)
        self.monitor_timer = QTimer(self.monitor)
        self.monitor_timer.timeout.connect(self.refresh_diagnostics)
        self.monitor.finished.connect(lambda _: self.monitor_timer.stop())
        self.setStyleSheet("""
            QWidget#root { background:#070a0a; }
        """)
        accent = "#ffd08c" if doomer else "#ff8699"
        self.preferences.setStyleSheet("""
            QDialog {background:#151315;}
            QLabel {color:#ebdfd5; font:13px "Segoe UI";}
            QLabel#clock {color:ACCENT; font:bold 15px Consolas;}
            QComboBox, QSpinBox, QPushButton {
                color:#fff1df; background:#272225; border:1px solid #58494b;
                border-radius:5px; padding:6px 10px; font:13px "Segoe UI";
            }
            QPushButton:hover, QComboBox:focus, QSpinBox:focus {border-color:ACCENT;}
            QComboBox QAbstractItemView {background:#151314;color:#eee;selection-background-color:#802339;}
        """.replace("ACCENT", accent))
        if doomer:
            self.girl_view.attach_panel(self.panel)

    def change_environment(self, index):
        self.girl_view.concert = index == 0
        self.settings.setValue("studio", index == 1)
        self.lighting.setEnabled(self.girl_view.concert)
        self.girl_view.update_lighting()
        self.girl_view.update()

    def change_lighting(self, index):
        self.girl_view.live_lighting = bool(index)
        self.settings.setValue("live_lighting", bool(index))
        self.girl_view.update_lighting()
        self.girl_view.update()

    def show_preferences(self):
        self.preferences.show()
        self.preferences.raise_()
        self.preferences.activateWindow()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        width,height = self.centralWidget().width(),self.centralWidget().height()
        self.girl_view.setGeometry(self.centralWidget().rect())
        w = min(width//2-24,round((height*.5-34)*1672/941))
        h = round(w*self.amp.panel_height/1672)
        x = width//2-w-8
        if self.panel is not self.centralWidget():
            self.panel.setGeometry(x,height-h,w,h)
            self.amp.setGeometry(0,0,w,h)
            return
        # The feet end two pixels above the bottom edge.
        bottom = height + round(2*h/self.amp.panel_height)
        self.girl_view.scene_offset_y = bottom - round(height*.958)
        self.amp.setGeometry(x,bottom-h,w,h)

    def play_track(self):
        if not self.playlist:
            self.open_files()
        elif not self.engine.playing or self.engine.paused:
            self.engine.toggle()

    def _small_label(self, text):
        label = QLabel(text)
        label.setStyleSheet("color:#929698; font: bold 10px Consolas; letter-spacing:1px;")
        return label

    def open_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Добавить аудиофайлы", "",
            "Медиафайлы (*.mp4 *.m4a *.mp3 *.wav *.flac *.ogg *.aac *.wma);;Все файлы (*)"
        )
        if not files:
            return
        self.playlist = files
        self.load_track(0)

    def load_track(self, index):
        if not self.playlist:
            return
        self.current_index = index % len(self.playlist)
        path = self.playlist[self.current_index]
        self.engine.load(path)
        artist,sep,song = Path(path).stem.partition(" - ")
        self.amp.title = artist
        self.amp.subtitle = song if sep else Path(path).suffix.upper().lstrip('.')+'  •  STEREO'
        self.amp.setToolTip(Path(path).name)
        self.duration = self.engine.duration
        self.seek_slider.setEnabled(self.duration>0)
        self.update_position(0,self.duration)

    def next_track(self):
        if self.playlist:
            self.load_track(self.current_index + 1)

    def previous_track(self):
        if self.playlist:
            if self.engine.position > 3:
                self.seek_to(0)
            else:
                self.load_track(self.current_index - 1)

    def preview_seek(self,value):
        self.amp.time = self.format_time(self.duration*value/1000)
        self.amp.update()

    def seek_to(self, value):
        if self.duration > 0:
            self.engine.seek(self.duration * value / 1000)

    def change_deep(self):
        controls = self.deep_controls
        controls['maximum'].setMinimum(controls['minimum'].value())
        motion = self.girl_view.motion
        for key,box in controls.items():
            setattr(motion,key,box.value())
            self.settings.setValue('bent_'+key,box.value())
        motion.plan_kicks(self.girl_view.candidates)

    def change_stance(self, mode):
        self.girl_view.stance_mode = mode
        self.settings.setValue("stance_mode", mode)

    def change_gaze(self):
        self.girl_view.glance_bars = self.glance.value()
        self.girl_view.glance_duration = self.look_time.value()
        self.settings.setValue("glance_bars", self.glance.value())
        self.settings.setValue("glance_beats", self.look_time.value())

    def change_analyzer(self, index):
        self.settings.setValue("demucs", bool(index))
        self.engine.set_demucs(bool(index))

    def show_analysis_status(self, token, message):
        if token is self.engine.analysis_cancel and not token.is_set():
            self.analysis_status.setText(message)

    def refresh_diagnostics(self):
        info = self.girl_view.diagnostics
        if self.camera:
            info += "\nOpenGL · " + getattr(self.girl_view, "gpu_renderer", "—")
        if self.camera and self.camera.enable.isChecked():
            info += "\nКамера · " + self.camera.status.text()
        self.readout.setText(info)
        grid = self.girl_view.grid
        separated = self.engine.playing and grid is not None and len(grid[2]) >= 31
        self.stem_levels.setVisible(separated)
        if separated:
            frame = min(grid[2].shape[1]-1, int(self.engine.audible_position()*50))
            rms = grid[2][25:31, max(0, frame)]
            db = [round(20 * math.log10(max(float(value), .00001))) for value in rms]
            self.stem_levels.setText(
                f"Гитара {db[0]:4}    Ударные {db[1]:4}    Бас {db[2]:4}  дБFS\n"
                f"Вокал  {db[3]:4}    Прочее  {db[4]:4}    Пиано {db[5]:4}")

    def toggle_diagnostics(self):
        if self.monitor.isVisible():
            self.monitor.close()
        else:
            self.refresh_diagnostics()
            self.monitor.show()
            self.monitor_timer.start(80)

    def change_delay(self, value):
        self.girl_view.delay_ms = value
        self.settings.setValue("delay_ms", value)

    def update_position(self, pos, dur):
        bpm = self.girl_view.dance_bpm
        self.tempo.setText(f"DANCE  {bpm} BPM" if bpm else "DANCE  —")
        self.duration = dur or self.duration
        if not self.seek_slider.isSliderDown() and self.duration > 0:
            self.seek_slider.setValue(int(1000 * min(pos, self.duration) / self.duration))
        if not self.seek_slider.isSliderDown():
            self.amp.time = self.format_time(pos)
        self.amp.end = self.format_time(self.duration)
        self.amp.update()

    def update_state(self, state):
        self.amp.state = state
        self.amp.update()
        if state == 'STOP':
            self.analysis_status.setText("Ожидание трека")
            self.update_position(0,self.duration)
        elif state == 'END' and len(self.playlist)>1:
            QTimer.singleShot(300,self.next_track)

    def eq_changed(self,index,value):
        self.engine.set_gain(index,value)
        self.preset.setCurrentText("CUSTOM")

    def apply_preset(self, name):
        presets = {
            "CUSTOM": None,
            "FLAT": [0] * 10,
            "ROCK": [5, 4, 3, 0, -2, 1, 3, 4, 5, 5],
            "POP": [-1, 1, 3, 4, 2, -1, -1, 1, 2, 2],
            "JAZZ": [3, 2, 1, 2, -2, -2, 0, 1, 3, 4],
            "CLASSICAL": [4, 3, 2, 1, -1, -1, 0, 2, 3, 4],
            "BASS BOOST": [8, 7, 5, 2, 0, 0, 0, 0, 0, 0],
        }
        values = presets.get(name)
        if values is None:
            return
        for i, value in enumerate(values):
            self.eq_sliders[i].blockSignals(True)
            self.eq_sliders[i].setValue(value)
            self.eq_sliders[i].blockSignals(False)
            self.eq_sliders[i].refresh()
            self.engine.set_gain(i, value)

    def volume_changed(self,value):
        self.mute_btn.setToolTip("Выключить звук" if value else "Включить звук")
        self.amp.update()

    def toggle_mute(self):
        if self.volume_slider.value() > 0:
            self._previous_volume = self.volume_slider.value()
            self.volume_slider.setValue(0)
        else:
            self.volume_slider.setValue(getattr(self, "_previous_volume", 80))

    def update_clock(self):
        self.clock.setText(time.strftime("%H:%M"))

    @staticmethod
    def format_time(seconds):
        seconds = max(0, int(seconds))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def show_error(self, message):
        QMessageBox.warning(self, "Audio engine", message)

    def closeEvent(self, event):
        if self.camera:
            self.camera.enable.setChecked(False)
            if self.camera.worker.state() != self.camera.worker.ProcessState.NotRunning:
                event.ignore()
                QTimer.singleShot(200, self.close)
                return
        self.girl_view.shutdown()
        self.engine.close()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = SonyStyle()
    window.show()
    sys.exit(app.exec())

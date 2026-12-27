"""FFmpeg decoding, playback and equalizer filters."""
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
from PySide6.QtCore import QObject, Signal
from scipy.signal import iirpeak, lfilter

from .rhythm import analyze

SAMPLE_RATE = 44100
CHANNELS = 2
BLOCK = 1024
BANDS = [31, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]


def ffmpeg_path():
    path = shutil.which("ffmpeg")
    if not path and os.name == 'nt':
        path = next((str(p) for p in Path("C:/ffmpeg").glob("*/bin/ffmpeg.exe") if p.is_file()), None)
    return path


class AudioEngine(QObject):
    position_changed = Signal(float, float)
    state_changed = Signal(str)
    error = Signal(str)
    levels_changed = Signal(object)
    rhythm_ready = Signal(object, object)
    analysis_changed = Signal(object, str)
    seeked = Signal(float)

    def __init__(self):
        super().__init__()
        self.path = None
        self.process = None
        self.stream = None
        self.decoder_thread = None
        self.stop_event = threading.Event()
        self.audio_queue = queue.Queue(maxsize=32)
        self.lock = threading.RLock()
        self.playing = False
        self.paused = False
        self.duration = 0.0
        self.position = 0.0
        self.volume = 0.8
        self.gains = np.zeros(10, dtype=np.float64)
        self.filters = []
        self.zi = []
        self._build_filters()
        self._last_pos_emit = 0.0
        self.analysis_cancel = threading.Event()
        self.analysis_thread = None
        self.demucs = False
        self.clock_anchor = None
        self.signal_level = 0.0
        self._samples_played = 0

    def _build_filters(self):
        filters, states = [], []
        for freq in BANDS:
            w0 = min(freq, SAMPLE_RATE * 0.45) / (SAMPLE_RATE / 2)
            b, a = iirpeak(w0, Q=1.15)
            filters.append((b.astype(np.float64), a.astype(np.float64)))
            states.append(np.zeros((max(len(a), len(b)) - 1, CHANNELS), dtype=np.float64))
        self.filters, self.zi = filters, states

    def set_gain(self, index, db):
        with self.lock:
            self.gains[index] = float(db)

    def set_volume(self, value):
        with self.lock:
            self.volume = max(0.0, min(1.0, value))

    def load(self, path):
        self.stop()
        self.path = str(path)
        self.duration = self._get_duration(self.path)
        self.position = 0.0
        self._start_stream()
        self.state_changed.emit("READY")
        self._start_decoder(0.0)
        if self.playing:
            self._start_analysis()

    def set_demucs(self, enabled):
        if self.demucs != enabled:
            self.demucs = enabled
            if self.playing:
                self._start_analysis()

    def _start_analysis(self):
        self.analysis_cancel.set()
        self.analysis_cancel = threading.Event()
        self.analysis_changed.emit(self.analysis_cancel, "Анализ микса…")
        self.analysis_thread = threading.Thread(
            target=self._analyze, args=(self.path, self.analysis_cancel, self.demucs),
            daemon=True)
        self.analysis_thread.start()

    def _analyze(self, path, cancel, demucs):
        def report(message):
            if not cancel.is_set():
                self.analysis_changed.emit(cancel, message)

        try:
            analyze(ffmpeg_path(), path, cancel,
                    lambda grid: self.rhythm_ready.emit(cancel, grid),
                    demucs=demucs, report=report)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"Rhythm analysis: {exc}", file=sys.stderr)
            report("Ошибка анализа трека")

    def audible_position(self):
        anchor = self.clock_anchor
        if not anchor:
            return self.position
        pos, when, limit = anchor
        return max(0.0, min(limit, pos + time.monotonic() - when))

    def _get_duration(self, path):
        ff = ffmpeg_path()
        if not ff:
            return 0.0
        probe = Path(ff).with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        try:
            result = subprocess.run(
                [str(probe) if probe.is_file() else "ffprobe", "-v", "error",
                 "-show_entries", "format=duration", "-of", "csv=p=0", path],
                capture_output=True, text=True, timeout=8)
            return max(0.0, float(result.stdout.strip()))
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return 0.0

    def _start_stream(self):
        if self.stream is None:
            try:
                self.stream = sd.OutputStream(
                    samplerate=SAMPLE_RATE, channels=CHANNELS,
                    dtype="float32", blocksize=BLOCK, callback=self._audio_callback
                )
                self.stream.start()
            except Exception as exc:
                self.error.emit(f"Не удалось открыть аудиовыход: {exc}")
                self.stream = None

    def _start_decoder(self, start_seconds, paused=False):
        ff = ffmpeg_path()
        if not ff:
            self.error.emit("Не найден FFmpeg. Установите FFmpeg и добавьте его в PATH.")
            return
        self.clock_anchor = None
        self.signal_level = 0.0
        self.stop_event = threading.Event()
        self._clear_queue()
        self.paused = paused
        self.playing = True
        self.position = float(start_seconds)
        self._samples_played = 0
        cmd = [
            ff, "-nostdin", "-v", "error", "-ss", str(max(0.0, start_seconds)),
            "-i", self.path, "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
            "-ar", str(SAMPLE_RATE), "-ac", str(CHANNELS), "pipe:1"
        ]
        try:
            self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except Exception as exc:
            self.error.emit(f"Не удалось запустить FFmpeg: {exc}")
            self.playing = False
            return
        self.decoder_thread = threading.Thread(target=self._decode_loop,
            args=(self.process, self.stop_event), daemon=True)
        self.decoder_thread.start()
        self.state_changed.emit("PAUSE" if paused else "PLAY")

    def _decode_loop(self, process, stop):
        try:
            while not stop.is_set():
                raw = process.stdout.read(BLOCK * CHANNELS * 4)
                data = np.frombuffer(raw, dtype=np.float32).reshape(-1, CHANNELS).copy() if raw else None
                while not stop.is_set():
                    try:
                        self.audio_queue.put(data, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if not raw:
                    break
        except Exception as exc:
            if not stop.is_set():
                self.error.emit(f"Ошибка декодирования: {exc}")

    def _audio_callback(self, outdata, frames, time_info, status):
        if self.paused or not self.playing:
            outdata.fill(0)
            return
        data = np.zeros((frames, CHANNELS), dtype=np.float32)
        filled = 0
        while filled < frames:
            try:
                chunk = self.audio_queue.get_nowait()
            except queue.Empty:
                break
            if chunk is None:
                self.playing = False
                self.state_changed.emit("END")
                break
            take = min(len(chunk), frames - filled)
            data[filled:filled + take] = chunk[:take]
            filled += take
            if take < len(chunk):
                try:
                    self.audio_queue.put_nowait(chunk[take:])
                except queue.Full:
                    pass
        analysis_mono = data[:filled].mean(axis=1).astype(np.float64) if filled else np.zeros(0, dtype=np.float64)
        with self.lock:
            gains = self.gains.copy()
            volume = self.volume
            for i, ((b, a), gain) in enumerate(zip(self.filters, gains)):
                if abs(gain) < 0.01:
                    continue
                wet, self.zi[i] = lfilter(b, a, data.astype(np.float64), axis=0, zi=self.zi[i])
                data += (wet * (10.0 ** (gain / 20.0) - 1.0)).astype(np.float32)
        outdata[:] = np.clip(data * volume, -1.0, 1.0)
        if filled:
            delay = max(0.0, time_info.outputBufferDacTime - time_info.currentTime)
            self.clock_anchor = (self.position, time.monotonic() + delay,
                                 self.position + filled / SAMPLE_RATE)
            self.signal_level = float(np.sqrt(np.mean(analysis_mono ** 2)))
        self._samples_played += filled
        self.position += filled / SAMPLE_RATE
        now = time.monotonic()
        if now - self._last_pos_emit > 0.15:
            self._last_pos_emit = now
            self.position_changed.emit(self.position, self.duration)
        if len(analysis_mono) >= 128:
            spectrum = np.fft.rfft(analysis_mono * np.hanning(len(analysis_mono)))
            power = np.abs(spectrum) ** 2

            edges = np.geomspace(1, max(2, len(power) - 1), 17).astype(int)
            bands = np.array([
                float(np.max(np.sqrt(power[edges[i]:max(edges[i] + 1, edges[i + 1])])))
                for i in range(16)
            ])
            peak = float(np.max(bands)) + 1e-9
            self.levels_changed.emit(np.clip(bands / peak, 0.0, 1.0))


    def _clear_queue(self):
        while True:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    def pause(self):
        if self.playing and not self.paused:
            self.paused = True
            self.state_changed.emit("PAUSE")

    def resume(self):
        if self.playing and self.paused:
            # Wait for the first new DAC timestamp. The last callback's clock
            # has aged while the transport was stopped.
            self.clock_anchor = None
            self.paused = False
            self.state_changed.emit("PLAY")

    def toggle(self):
        if self.path is None:
            return
        if self.playing and not self.paused:
            self.pause()
        elif self.playing and self.paused:
            self.resume()
        else:
            self.seek(self.position if self.position < self.duration else 0.0)

    def seek(self, seconds):
        if not self.path:
            return
        paused = self.paused
        self._terminate_decoder()
        self._start_stream()
        target = max(0.0, min(float(seconds), self.duration or float(seconds)))
        self._start_decoder(target, paused)
        if self.playing:
            if self.analysis_cancel.is_set():
                self._start_analysis()
            self.seeked.emit(target)
        self.position_changed.emit(self.position, self.duration)

    def _terminate_decoder(self):
        self.stop_event.set()
        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=1)
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass
            self.process = None
        self.playing = False
        self.paused = False
        if self.decoder_thread and self.decoder_thread.is_alive():
            self.decoder_thread.join(timeout=.25)
        self._clear_queue()

    def stop(self):
        self.analysis_cancel.set()
        self._terminate_decoder()
        self.position = 0.0
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.state_changed.emit("STOP")

    def close(self):
        self.stop()
        if self.analysis_thread is not None:
            self.analysis_thread.join(timeout=1)

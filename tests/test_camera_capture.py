import subprocess
import sys
import threading
import unittest
from unittest.mock import Mock, patch

from metal_girl import headcam


class CaptureTests(unittest.TestCase):
    def test_disabled_worker_does_not_initialize_tracker(self):
        with patch.object(headcam, "CAPTURE_BLOCKED", True), patch.object(headcam, "tracker") as tracker:
            with self.assertRaises(SystemExit):
                headcam.run()
            tracker.assert_not_called()

    def test_no_retry_or_mode_change(self):
        for opened in (True, False):
            cv = Mock()
            cap = cv.VideoCapture.return_value
            cap.isOpened.return_value = opened
            cap.read.return_value = (False, None)
            with self.assertRaises(RuntimeError):
                headcam.process_frames(cv, Mock(), Mock(), threading.Event())
            cv.VideoCapture.assert_called_once_with(0, cv.CAP_MSMF)
            cap.set.assert_not_called()
            cap.release.assert_called_once()

    def test_stop_during_startup_or_read(self):
        cv, face = Mock(), Mock()
        stop = threading.Event()
        stop.set()
        headcam.process_frames(cv, Mock(), face, stop)
        cv.VideoCapture.assert_not_called()
        stop.clear()

        def read():
            stop.set()
            return True, Mock()

        cap = cv.VideoCapture.return_value
        cap.read.side_effect = read
        headcam.process_frames(cv, Mock(), face, stop)
        cap.release.assert_called_once()
        face.detect_for_video.assert_not_called()

    def test_worker_loads_opencv_before_parent_disconnect(self):
        code = """
from metal_girl import headcam
from contextlib import nullcontext
def fake_capture(cv, mp, face, stop):
    print("ready", stop.is_set(), flush=True)
    while not stop.is_set():
        stop.wait(.02)
headcam.CAPTURE_BLOCKED = False
headcam.tracker = nullcontext
headcam.process_frames = fake_capture
headcam.run()
"""
        with subprocess.Popen([sys.executable, "-u", "-c", code],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            try:
                output = []
                reader = threading.Thread(target=lambda: output.extend((proc.stdout.readline(), proc.stdout.readline())))
                reader.start()
                reader.join(15)
                self.assertEqual([line.strip() for line in output], [b"stage model", b"ready False"])
            finally:
                proc.stdin.close()
                if proc.poll() is None:
                    try:
                        proc.wait(10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        raise
                reader.join()
            self.assertEqual(proc.returncode, 0)

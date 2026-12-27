"""Local camera worker and pitch-only motion detector."""
import math
import time
from pathlib import Path
from statistics import median

DEFAULT = (0., 8., 20., 36.)
MODES = ('Авто', 'Кивки', 'Хэдбэнг', 'Deep Headbang')


MAX_GAP = .85

def capture_blocked():
    """Keep capture off after a driver fault, including across restarts."""
    import sys
    if sys.platform != "win32":
        return False
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\SonyEqualizer\Dance\headcam") as key:
            try:
                if winreg.QueryValueEx(key, "driverFault")[0]:
                    return True
            except FileNotFoundError:
                pass
            blocked_boot = winreg.QueryValueEx(key, "blockedBoot")[0]
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        path = r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management\PrefetchParameters"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return winreg.QueryValueEx(key, "BootId")[0] == blocked_boot
    except OSError:
        return True


CAPTURE_BLOCKED = capture_blocked()


def rest_measurement(samples):
    """Find a steady two-second interval, independent of the last frame."""
    best = None
    for end, *_ in samples:
        window = [(t,p) for t,p,_ in samples if end-2.2 <= t <= end]
        if len(window)<10 or end-window[0][0]<1.9:
            continue
        if any(b[0]-a[0]>.5 for a,b in zip(window,window[1:])):
            continue
        angles = sorted(p for _,p in window)
        trim = len(angles)//10
        spread = angles[-1-trim]-angles[trim]
        best = spread if best is None else min(best,spread)
    if best is None:
        return None, f'Мало данных ({len(samples)} кадров). Держи лицо в кадре 2 секунды.'
    if best >= 5:
        return None, f'Разброс {best:.1f}°. Посиди спокойно 2 секунды.'
    return best, ''


class NodDetector:
    """Track alternating extrema. Amplitude is peak-to-peak in degrees."""
    def __init__(self, profile=DEFAULT):
        self.profile = profile
        self.last = -100.
        self.level = self.direction = 0
        self.turns = []
        self.pending = None
        self.velocity = 0.
        self.amplitude = 0.

    def feed(self, t, pitch):
        gap = t-self.last
        if gap <= 0:
            return
        if gap > MAX_GAP:
            self.__init__(self.profile)
            self.pitch = self.extreme = pitch
            self.when = t
            self.raw = pitch
        elif gap >= .12 and self.pending is None:
            # Wait for the outgoing slope before estimating an obscured turn.
            self.pending = (self.last,self.raw,self.velocity)
            self.last, self.raw = t,pitch
            self.velocity = 0.
            return
        else:
            velocity = (pitch-self.raw)/gap
            if self.pending:
                start, before, incoming = self.pending
                self.pending = None
                duration = self.last-start
                if gap < .12 and incoming*velocity < 0 and min(abs(incoming),abs(velocity)) > 20:
                    # Half-sine approximation, bounded to avoid large extrapolations.
                    extra = min(16., min(abs(incoming),abs(velocity))*duration/math.pi)
                    peak = (max(before,self.raw)+extra if incoming>0
                            else min(before,self.raw)-extra)
                    self._sample(start+duration/2,peak,1.)
                self._sample(self.last,self.raw)
            self.velocity = velocity
        self.last, self.raw = t,pitch
        self._sample(t,pitch)

    def _sample(self,t,pitch,alpha=.65):
        self.pitch += alpha*(pitch-self.pitch)
        delta = self.pitch-self.extreme
        if not self.direction:
            if abs(delta) < 1.2:
                return
            self.direction = 1 if delta > 0 else -1
        if delta*self.direction >= 0:
            self.extreme, self.when = self.pitch, t
        elif abs(delta) >= 1.2:
            if self.turns and not .095 <= self.when-self.turns[-1][0] <= 1.15:
                self.turns.clear()
            self.turns = self.turns[-4:]+[(self.when,self.extreme)]
            self.direction *= -1
            self.extreme, self.when = self.pitch, t
            if len(self.turns) >= 4:
                swings = [abs(a[1]-b[1]) for a,b in zip(self.turns,self.turns[1:])]
                self.amplitude = median(swings[-3:])
                while self.level < 3 and self.amplitude > self.threshold(self.level,.60):
                    self.level += 1
                while self.level and self.amplitude < self.threshold(self.level-1,.40):
                    self.level -= 1

    def threshold(self, i, ratio):
        a,b = self.profile[i:i+2]
        return max(3. if i == 0 else 0., a+(b-a)*ratio)

    def current(self, t):
        timeout = MAX_GAP if self.level >= 2 else .45
        if t-self.last > timeout or not self.turns or t-self.turns[-1][0] > 1.45:
            self.level = self.amplitude = 0
        return self.level


def tracker():
    import mediapipe as mp
    vision = mp.tasks.vision
    model = Path(__file__).resolve().parents[1]/'assets'/'face_landmarker.task'
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes(),
                                          delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO,
        output_facial_transformation_matrixes=True))


def process_frames(cv2, mp, face, stop):
    # Use one MSMF stream at its negotiated format. Resize only in memory.
    if stop.is_set():
        return
    print("stage open",flush=True)
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    try:
        if not cap.isOpened():
            raise RuntimeError("Media Foundation could not open the camera")
        first = True
        print("stage read",flush=True)
        while not stop.is_set():
            t = time.monotonic()
            ok, frame = cap.read()
            if stop.is_set():
                break
            if not ok:
                raise RuntimeError("No camera frame")
            if first:
                print("stage process",flush=True)
                first = False
            h,w = frame.shape[:2]
            if w > 640:
                frame = cv2.resize(frame,(640,round(h*640/w)),interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            matrices = face.detect_for_video(image,int(t*1000)).facial_transformation_matrixes
            pitch = None
            if len(matrices):
                r = matrices[0]
                if abs(r[2,0]) < .66:
                    pitch = math.degrees(math.atan2(r[2,1],r[2,2]))
            print(t,pitch,flush=True)
            stop.wait(max(0.,t+.04-time.monotonic()))
    finally:
        cap.release()


class ParentPipe:
    """Check for player disconnect without holding a CRT file lock during imports."""
    def __init__(self):
        import os
        if os.name == 'nt':
            import ctypes
            import msvcrt
            from ctypes import wintypes
            self.handle = msvcrt.get_osfhandle(0)
            self.peek = ctypes.WinDLL('kernel32').PeekNamedPipe
            self.peek.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            self.peek.restype = wintypes.BOOL
        else:
            self.peek = None

    def is_set(self):
        if self.peek is not None:
            return not self.peek(self.handle, None, 0, None, None, None)
        import select
        return bool(select.select([0], [], [], 0)[0])

    def wait(self, seconds):
        time.sleep(seconds)


def run():
    if CAPTURE_BLOCKED:
        raise SystemExit('Camera capture disabled after Windows crashes')
    import os
    stop = ParentPipe()
    if stop.is_set():
        return
    # Worker only. Avoid passing camera transforms and inference to the GPU.
    os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
    os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
    import cv2
    cv2.ocl.setUseOpenCL(False)
    import mediapipe as mp
    if stop.is_set():
        return
    print("stage model",flush=True)
    with tracker() as face:
        process_frames(cv2,mp,face,stop)


if __name__ == '__main__':
    run()

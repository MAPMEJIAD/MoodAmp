"""Music-driven skeletal animation of the Charlie Rose GLB in Qt."""
import math
import time

import numpy as np
from scipy.signal import find_peaks
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QOpenGLContext, QMatrix4x4 as Matrix, QVector3D as V, QQuaternion, QSurfaceFormat
from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram,
                              QOpenGLTexture, QOpenGLTextureBlitter, QOpenGLVertexArrayObject)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from .charlie_model import Model, NAILS, weights
from .paths import BACKGROUND, SHADERS
from .performance import ChestSpring, DeepMotion, Fretting, attention
from .rhythm import RATE, REASONS, SECTIONS, WINDOW, deep_windows, held_riffs

VERTEX = (SHADERS / "stage.vert").read_text(encoding="utf-8")

FRAGMENT = (SHADERS / "stage.frag").read_text(encoding="utf-8")


def move(x=0., y=0., z=0.):
    m = Matrix()
    m.translate(float(x), float(y), float(z))
    return m


def turn(parent, center, pitch=0., roll=0., yaw=0.):
    m = Matrix(parent)
    m.translate(*center)
    m.rotate(float(pitch), 1, 0, 0)
    m.rotate(float(roll), 0, 1, 0)
    m.rotate(float(yaw), 0, 0, 1)
    m.translate(*(-v for v in center))
    return m


def ease(t):
    t = min(1., max(0., t))
    return t*t*t*(10 + t*(6*t-15))


def accent(x):
    """Twice the speed at the centre, same extrema and beat timing."""
    return 2*x/math.sqrt(1+3*x*x)


def sharpen(u):
    return .5+.5*accent(2*u-1)


def bow(beat):
    t = beat % 4
    return sharpen(ease(t) if t < 1 else 1 - ease((t-1)/2.45))


# Vary the emphasis at phrase boundaries without resetting the beat clock.
# The same bar always has the same motion, including after a seek.
PHRASES = ((0,0), (4,1), (8,2), (16,3), (20,1), (24,0), (28,2))
QUIET_MOVES = ('Повороты головы', 'Мягкий кивок', 'Перенос веса', 'Качание плеч')
RIFF_MOVES = ('Хэдбэнг', 'Короткий кивок', 'Боковой акцент', 'Двойной кивок')


def variation(beat):
    bar = max(0.,beat)/4 % 32
    i = next(i for i in reversed(range(len(PHRASES))) if bar>=PHRASES[i][0])
    start,current = PHRASES[i]
    previous = PHRASES[i-1][1] if beat>=16 else current
    mix = ease((bar-start)*4)
    weights = [0.]*4
    weights[previous] = 1-mix
    weights[current] += mix
    return current, weights


def gestures(phase, heavy, weights, impact, split, rest, body):
    """Pose accents outside Deep, including the rests between muted hits."""
    _,quiet,shift,shoulders = weights
    slow = math.sin(math.pi*phase/4)
    beat_nod = .5+.5*math.cos(math.tau*phase)
    sway = (slow*(1-.5*quiet)+.45*shift*math.sin(math.pi*phase/2))
    roll = math.sin(math.pi*phase)*(3.2*shoulders+1.6*shift)
    # Away from a planned fold the torso only sways. The head can still
    # accent individual beats without dragging the entire spine with it.
    single = weights[0]+quiet*.58+shift*.85
    normal = body*(1-rest)
    depth = normal*heavy*(single+shoulders*.72)
    bend = depth*(.13-.08*math.cos(math.pi*phase/4))
    chest = depth*(.13-.08*math.cos(math.pi*(phase-.065)/4))
    head_phase = phase-.13
    double = .5-.5*math.cos(math.pi*head_phase)
    nod = heavy*(18*(single*bow(head_phase)+shoulders*.72*double)
                 +7*quiet*beat_nod)
    nod += (1-heavy)*(quiet*12+shoulders*5)*beat_nod
    chin = normal*nod+5*split*impact-rest*6
    sink = normal*.009*beat_nod + split*.007*impact
    return sway*normal, roll*normal, bend, chest, chin, sink


# Bind-space landmarks on Charlie Rose, in metres (X right, -Y towards camera).
LEGS = ((V(-.108,.088,.951),V(-.157,.19,.542),V(-.213,.288,.162)),
        (V(.021,.060,.951),V(-.022,-.290,1.04),V(.157,-.102,.674)))
ARMS = ((V(-.125,.144,1.319),V(-.181,.044,1.18),V(-.097,-.147,1.185),9),
        (V(.078,.12,1.309),V(.18,.101,1.144),V(.188,-.092,1.16),16))
HIP = (-.043,.073,.96)
NECK = (-.023,.133,1.392)
SKULL = (-.019,.129,1.463)
FRET = V(.148,-.178,1.202)


def limb(a,b,c,base,tip,flare=0.,elbow_down=0.):
    """Two fixed-length segments, with the bend plane transported from the GLB."""
    start,end = base.map(a),tip.map(c)
    axis = (end-start).normalized()
    length = max(.001,(end-start).length())
    upper,lower = (b-a).length(),(b-c).length()
    rest = (c-a).normalized()
    pole = (b-a)-rest*V.dotProduct(b-a,rest)
    pole = QQuaternion.rotationTo(rest,axis).rotatedVector(pole).normalized()
    if flare:
        pole = QQuaternion.fromAxisAndAngle(axis,flare).rotatedVector(pole)
    if elbow_down:
        down = V(0.,0.,-1.)
        down = (down-axis*V.dotProduct(down,axis)).normalized()
        pole = (pole*(1.-elbow_down)+down*elbow_down).normalized()
    along = (upper**2-lower**2+length**2)/(2*length)
    middle = start+axis*along+pole*math.sqrt(max(0.,upper**2-along**2))

    def segment(p,q,s,e):
        m = Matrix()
        m.translate(s)
        m.rotate(QQuaternion.rotationTo((q-p).normalized(),(e-s).normalized()))
        m.translate(-p)
        return m
    return segment(a,b,start,middle),segment(c,b,end,middle)


# Calibrated against the two pickup centres on the GLB, in guitar space.
PICK_SHIFT = V(-.159,-.012,-.061)
HANG_REACH = .967*min((b-a).length()+(c-b).length() for a,b,c,_ in ARMS)


def fold_clearance(fold,step):
    """Side bend, knee correction (degrees) and lift past the raised knee."""
    raised = 1.-ease(step/.55)
    # The elbow needs space halfway down. Release it once the instrument
    # hangs below the knee. The same path runs in reverse on the ascent.
    passing = ease((fold-.03)/.40)*(1.-ease((fold-.54)/.45))
    tilt = -9.*ease((fold-.12)/.65)
    knee = -50.*ease(fold/.82)+22.*fold
    return tilt*raised,knee*raised,passing*raised


def strap_mesh():
    """Two taut spans. Each pin follows the guitar, each anchor the chest."""
    spans = (
        ((-.103,-.147,1.148), (.035,.072,1.345), .44),  # left trapezius
        ((-.309,-.021,1.089), (-.120,.110,1.230), .25),  # right armpit
    )
    vertices, indices = [], []
    for pin, anchor, length in spans:
        base = len(vertices)
        # The vertex shader receives both endpoints to clear the front of
        # the moving torso. The underarm span is always straight.
        segments = 32 if base == 0 else 1
        for i in range(segments+1):
            t = i / segments
            for side in (-1,1):
                vertices.append((*pin,*anchor,side,t*length,7,t,0,0,1,0,0,0))
            if i:
                a = base + 2*i
                indices.extend((a-2,a-1,a,a,a-1,a+1))
    return np.array(vertices,'f'), np.array(indices,'uint32')


def guitar_pose(torso,shift,bend,passing=0.,step=0.):
    right = ARMS[0][2]+PICK_SHIFT
    left = ARMS[1][2]+shift
    shoulder = torso.map(ARMS[0][0])
    span = torso.map(ARMS[1][0])-shoulder
    # Lower the instrument on an arc as the player folds over it.
    lean = min(1.,max(0.,bend))
    u = 1.-(1.-lean)**3
    # Keep the neck raised with both feet down, then release into the hang.
    lift = (1.-.43*ease(step))*(1.-ease(lean/.63))
    rotation = turn(Matrix(),(0.,0.,0.),-8*u,8.-2.5*u-32.*lift,-12*u-6.*lift)
    # At full hang the wrists are wider apart than the shoulders. The
    # midpoint of the two reaches lies on their perpendicular bisector.
    spread = rotation.mapVector(left-right)-span
    down = V(0.,-.84+.28*lean,-.53-.30*lean+.32*passing)
    axis = spread.normalized()
    down -= axis*V.dotProduct(down,axis)
    # Leave room for the wrist stroke and a small bend in each elbow.
    drop = math.sqrt(max(0.,HANG_REACH**2-.25*spread.lengthSquared()))
    hang = down.normalized()*drop-spread*.5
    upright = V(-.088,-.281,-.238)
    reach = upright*(1-u)+hang*u+V(-.041,-.022,.069)*lift
    # Keep both wrists inside their reach even at the outermost frets.
    for delta, (a,b,c,_) in zip((spread,V()),reversed(ARMS)):
        limit = ((a-b).length()+(b-c).length())*.975
        if (reach+delta).length() > limit:
            reach = (reach+delta).normalized()*limit-delta
    target = shoulder+reach
    return move(*(target-rotation.mapVector(right)).toTuple()) * rotation


def instrument_pose(torso,stroke,fret,bend,passing=0.,step=0.):
    shift,_,*digits = fret.params
    distance = .038+.59*(shift-.022)
    palm_shift = V(.93*distance,-.15*distance-.005*fret.lift,.34*distance)
    guitar = guitar_pose(torso,palm_shift,bend,passing,step)
    # Most of the stroke comes from the wrist, keeping the instrument steady.
    offset = PICK_SHIFT+V(.003*stroke,0.,-.005*stroke)
    wrist = turn(guitar*move(*offset.toTuple()),
                 ARMS[0][2].toTuple(),5*stroke,11+15*stroke,13.-7.*max(0.,stroke)**2)
    palm = guitar*move(*palm_shift.toTuple())
    grip = [palm]
    for i,nail in enumerate(NAILS):
        x,_,_,curl = digits[i*4:i*4+4]
        lift = fret.lift*.008 + .005*max(0.,-curl/9.)
        slide = .36*(x-(-.00265+.0053*i))
        pivot = (nail[0],nail[1]+.025,nail[2]-.043)
        digit = turn(palm*move(.002*i*fret.lift,-lift,-slide),pivot,
                     7*fret.lift+.28*curl,-curl*.29)
        grip.append(digit)
    return guitar,wrist,grip


def quiet_passages(grid):
    """Plan a single down/up pair per sustained quiet passage, in beat space."""
    beats,offset,levels = grid
    intervals = []
    first = None
    # Ignore partial bars and leave room for the foot to return before a riff.
    bars = (len(beats)-1-offset)//4
    for bar in range(bars+1):
        quiet = False
        if bar < bars:
            i = offset+4*bar
            a,b = round(beats[i]*50),round(beats[i+4]*50)
            part = levels[:,a:b]
            if part.shape[1]:
                quiet = (part[4].max()<3 and part[13].max()<0 and
                         part[0].mean()<.42 and part[6].mean()<.60)
        if quiet:
            if first is None:
                first = bar
        elif first is not None:
            # One bar to establish the passage, at least two with both feet
            # planted, and a return in the last bar. Avoid repeated short breaks.
            if bar-first>=4 and (not intervals or first*4-intervals[-1][1]>=16):
                intervals.append((4*(first+1),4*bar))
            first = None
    return intervals


STEP_BEATS = 1.6  # Same duration stepping onto and off the amp.


def stance_plan(grid, windows):
    """Schedule rare foot changes independently of the upper-body phrase."""
    beats,offset,levels = grid
    last = len(beats)-offset-1
    quiet = quiet_passages(grid)
    # Prefer entering a sustained quiet passage. A heavier section does
    # not force a return to the cabinet. Keep both feet planted during Deep.
    preferred = {start for start,_ in quiet}
    floor = []
    down = False
    changed = 0
    # Unequal phrase lengths avoid tying a specific gesture to one stance.
    lengths = (32,32,48,32,48)
    count = 0
    for beat in range(4,last-8,4):
        age = beat-changed
        if age < lengths[count%len(lengths)] and (down or beat not in preferred or (changed and age<20)):
            continue
        if beat%16 and (down or beat not in preferred):
            continue
        if any(start-4 <= beat < stop+DeepMotion.up+3 for start,stop in windows):
            continue
        a,b = round(beats[offset+beat]*50),round(beats[offset+beat+1]*50)
        part = levels[:,a:b]
        if (not part.shape[1] or part[1].mean()<.5 or
                (len(part)>=23 and part[20:23].max()>.1)):
            continue
        if down:
            floor.append((changed,beat+STEP_BEATS))
        changed = beat
        count += 1
        down = not down
    if down:
        floor.append((changed,math.inf))
    return floor


def floor_step(beat,intervals):
    for start,end in intervals:
        if start<=beat<end:
            return min(1.,min(beat-start,end-beat)/STEP_BEATS)
    return 0.


def stance_root(step,x,lean,sink):
    # Recenter the pelvis over the two boots as the second foot lands.
    balance = ease((step-.24)/.76)
    root = move(x-.091*balance,.067*lean+.123*balance,-sink+.014*balance)
    return root,7*balance*(1.-lean)


def squat_depth(descending,hip,rock,nod_wave):
    # Ease into the first accent. Follow the unsharpened head cycle and
    # taper the knees earlier than the head during the long ascent.
    amount = hip*hip if descending else .5*(1.+nod_wave)*rock*rock
    return .028*amount


def boot_pose(step):
    # First clear the top, then cross the left edge, then settle on the floor.
    across = ease((step-.01)/.49)
    land = ease((step-.40)/.6)
    height = .046*ease(step/.21)*(1.-land)-.48665*land
    toe = 27*ease((step-.3)/.19)*(1.-ease((step-.55)/.32))
    return turn(move(-.230*across,.326*ease(step/.85),height),
                LEGS[1][2].toTuple(),pitch=toe,yaw=-8*across)


def pose(pelvis,lumbar,torso,neck,head,stroke,fret,bend,lag,side,step=0.,fold=None):
    joints = [Matrix() for _ in range(30)]
    joints[:5] = [pelvis,lumbar,torso,neck,head]
    for sign,j in ((-1,5),(1,6)):
        root = (sign*.098-.014,.135,1.57)
        locks = turn(head,root,lag*.58-17*bend,sign*lag*.22-6*side,side*4)
        joints[j] = locks
        joints[j+21] = turn(locks,(sign*.154-.014,.13,1.515),
                             lag*.42-9*bend,sign*lag*.29-3*side)
    _,knee,passing = fold_clearance(bend if fold is None else fold,step)
    guitar,wrist,grip = instrument_pose(torso,stroke,fret,bend,passing,step)
    joints[7],joints[9] = guitar,wrist
    joints[16:21] = grip
    joints[15] = boot_pose(step)
    # Open the knee to clear the guitar, then bring it in beside the other leg.
    knee_turn = knee-10.*ease(step/.29)+21.*ease((step-.49)/.5)
    for i,(a,b,c) in enumerate(LEGS):
        j = 10+3*i
        flare = -4*bend+96.*ease((step-.28)/.68) if i==0 else -22*bend+knee_turn
        joints[j:j+2] = limb(a,b,c,pelvis,joints[j+2],flare)
    for i,(a,b,c,control) in enumerate(ARMS):
        j = 22+2*i
        lower = (1.-.10*ease(step))*(1.-ease(bend/.63)) if i else 0.
        joints[j:j+2] = limb(a,b,c,torso,joints[control],-65. if i==0 else 65.*passing,lower)
    return joints


def nod_pose(torso,chin,pitch=0.,yaw=0.):
    neck = turn(torso,NECK,chin*.22+pitch*.3,0.,yaw*.33)
    head = turn(neck,SKULL,chin*.78+pitch*.7,0.,yaw*.67)
    return neck,head


def rest():
    neck,head = nod_pose(Matrix(),0.,-10.,-26.)
    return pose(Matrix(),Matrix(),Matrix(),neck,head,0.,Fretting(),0.,0.,0.)


def head_windup(progress, torso_angle, riff):
    """Let the chest lead, then release the neck before the first downbeat."""
    if not 0. < progress < 1.:
        return 0.
    limit = 10. if riff else 15.
    # Counter-rotate most of the initial tilt, with a small lift of the chin.
    lead = .90 * torso_angle + 2.5 * ease(progress / .38)
    release = ease((progress - .38) / .60)
    return -limit * math.tanh(lead / limit) * (1. - release)


def riff_curve(t, delay, rise):
    """Use the original quick bow once, then stay low until the ascent."""
    return sharpen(ease((t-delay)/(1.-delay)))*(1.-ease((t-rise)/DeepMotion.up))


def deep_curve(t, delay, rise):
    if t < DeepMotion.down:
        u = max(0., t/DeepMotion.down)
        u += (.017-delay*.28)*math.sin(math.pi*u)
        return sharpen(.5-.5*math.cos(math.pi*u))
    return 1-sharpen(ease((t-rise)/DeepMotion.up))


def concert_envelope(levels):
    """Build a seekable 50 Hz lighting cue track, with a minimum 600 ms between peaks."""
    kicks = levels[18]
    strength = np.maximum(kicks, .44*levels[24]) if len(levels)>24 else kicks
    peaks = find_peaks(np.pad(strength, 1), height=.75, distance=30)[0]-1
    envelope = np.zeros(len(kicks), dtype='f')
    # Ease up into a drum hit, then let the lamps decay over half a second.
    frames = np.arange(-5,26)
    u = np.where(frames<0, -frames/5., frames/25.)
    pulse = 1.-u*u*(3.-2.*u)
    for peak in peaks:
        start, end = max(0,peak-5), min(len(kicks),peak+26)
        offset = start-peak+5
        gain = min(1., .35+.36*strength[peak])
        envelope[start:end] = gain*pulse[offset:offset+end-start]
    return envelope


class CharacterView(QOpenGLWidget):
    cabinet_light = Signal(int)
    light_track = None
    live_lighting = False
    wash = (0.,0.)

    def update_lighting(self):
        depth = accent_level = 0.
        if self.live_lighting and self.concert and self.last is not None and self.light_track is not None:
            frame = (self.last - self.motion.frame_delay)*50
            i = math.floor(frame)
            if 0 <= i < len(self.light_track):
                a = self.light_track[i]
                b = self.light_track[min(i+1,len(self.light_track)-1)]
                depth = .68+.32*self.heavy
                accent_level = float(a+(b-a)*(frame-i))
        self.wash = (float(depth), accent_level)
        self.cabinet_light.emit(round(depth*(110-140*accent_level)))

    def __init__(self, engine):
        super().__init__()
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)
        self.setMinimumSize(260, 500)
        self.scene_ready = False
        self.scene_offset_y = 0
        self.engine = engine
        self.fret = Fretting()
        self.glance_bars, self.glance_duration = 4, 1.65
        self.expression = (0.,0.,0.,0.)
        self.grid = self.last = self.dance_bpm = None
        self.windows, self.builds = [], []
        self.riff_starts = set()
        self.floor_intervals = []
        self.camera_level = 0
        self.cam_mix = self.cam_bow = self.cam_nod = 0.
        self.stance_mode = 0
        self.step = 0.
        self.delay_ms = 0
        self.playing = self.paused = False
        self.pending_seek = None
        self.phase = self.speed = self.pick = 0.
        self.turn_rate = 0.
        self.turn_angle = 0.
        self.amount = self.heavy = self.energy = 0.
        self.hair = self.velocity = 0.
        self.joints = rest()
        self.motion = DeepMotion()
        self.chest_spring = ChestSpring()
        self.cue = ''
        self.drum_shift_ms = 0.
        self.previous_target = None
        self.candidates = []
        self.guitar_state = ""
        self.diagnostics = 'Ожидание музыки'
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.animate)
        self.timer.start(16)

    concert = False
    stage_texture = None
    stage_program = None
    light_hit = 0.
    background = BACKGROUND
    vertex_source = VERTEX
    fragment_source = FRAGMENT
    joint_count = 30
    camera_angle = 28.
    scene_center = (-.045,0.,-.86)

    def geometry(self):
        model = Model()
        chunks, elements = [], []
        base = offset = 0
        for kind,xyz,normals,uv,indices in model.meshes():
            ids, weight = weights(kind,xyz,indices)
            chunks.append(np.column_stack((xyz,normals,uv,ids,weight)).astype('f'))
            elements.append(indices.astype('uint32')+base)
            image,tint = model.material(kind)
            texture = QOpenGLTexture(image) if image is not None else None
            self.parts.append((kind,texture,tint,len(indices),offset))
            base += len(xyz)
            offset += len(indices)*4
        band, faces = strap_mesh()
        chunks.append(band)
        elements.append(faces+base)
        self.parts.append((40,None,(.09,.075,.08),len(faces),offset))
        return chunks, elements

    def initializeGL(self):
        self.gl = self.context().functions()
        self.gpu_renderer = self.gl.glGetString(0x1F01) or "Unknown"  # GL_RENDERER
        self.gl.glEnable(0x0B71)  # depth test
        self.gl.glClearColor(.031, .043, .043, 1.)
        image = QImage(str(self.background))
        self.backdrop = None
        self.blitter = QOpenGLTextureBlitter()
        if not image.isNull() and self.blitter.create():
            self.backdrop = QOpenGLTexture(image)
        if self.background == BACKGROUND:
            self.init_concert()
        self.program = p = QOpenGLShaderProgram(self)
        for kind, source in [(QOpenGLShader.ShaderTypeBit.Vertex, self.vertex_source),
                             (QOpenGLShader.ShaderTypeBit.Fragment, self.fragment_source)]:
            if not p.addShaderFromSourceCode(kind, source):
                raise RuntimeError(p.log())
        if not p.link() or not p.bind():
            raise RuntimeError(p.log())
        self.vao = QOpenGLVertexArrayObject(self)
        self.vao.create()
        self.vao.bind()
        self.buffer = QOpenGLBuffer()
        self.buffer.create()
        self.buffer.bind()
        # PySide's glDrawElements binding rejects byte offsets into an EBO.
        import ctypes as ct
        signature = getattr(ct,'WINFUNCTYPE',ct.CFUNCTYPE)
        draw = signature(None,ct.c_uint,ct.c_int,ct.c_uint,ct.c_void_p)
        self.draw_elements = draw(self.context().getProcAddress(b'glDrawElements'))
        self.parts = []
        chunks, elements = self.geometry()
        vertices = np.concatenate(chunks)
        self.buffer.allocate(vertices.tobytes(),vertices.nbytes)
        for i,(start,width) in enumerate([(0,3),(3,3),(6,2),(8,4),(12,4)]):
            p.enableAttributeArray(i)
            p.setAttributeBuffer(i,0x1406,start*4,width,64)
        self.index_buffer = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        self.index_buffer.create()
        self.index_buffer.bind()
        indices = np.concatenate(elements)
        self.index_buffer.allocate(indices.tobytes(),indices.nbytes)
        self.locations = [p.uniformLocation(f'joint[{i}]') for i in range(self.joint_count)]
        self.uniforms = {key:p.uniformLocation(key) for key in
                         ('expression','camera','kind','tint','textured','diffuse','hemBlend','chestOffset','rimLight','wash')}
        self.vao.release()
        self.index_buffer.release()
        self.buffer.release()
        p.release()
        self.scene_ready = True
        self.context().aboutToBeDestroyed.connect(self.release_scene,Qt.DirectConnection)

    def shutdown(self):
        self.timer.stop()
        self.release_scene()

    def release_scene(self):
        # A window close, application quit and context teardown may all fire.
        if not self.scene_ready:
            return
        context = self.context()
        if context is None or not context.isValid():
            return
        self.makeCurrent()
        if QOpenGLContext.currentContext() != context:
            return
        try:
            for _,texture,*_ in self.parts:
                if texture is not None:
                    texture.destroy()
            self.parts.clear()
            self.index_buffer.destroy()
            self.buffer.destroy()
            self.vao.destroy()
            if self.blitter.isCreated():
                self.blitter.destroy()
            if self.backdrop is not None:
                self.backdrop.destroy()
                self.backdrop = None
            if self.stage_texture is not None:
                self.stage_texture.destroy()
                self.stage_texture = None
                self.stage_program.removeAllShaders()
                self.stage_program.deleteLater()
                self.stage_program = None
            self.scene_ready = False
        finally:
            self.doneCurrent()

    def framing(self, ratio):
        return max(1.86, 2.83/ratio), .5, -2.*self.scene_offset_y/max(1,self.height())

    def init_concert(self):
        image = QImage(str(BACKGROUND.with_name("gothic_atlas.png")))
        if image.isNull():
            return
        program = QOpenGLShaderProgram(self)
        for kind, file in ((QOpenGLShader.Vertex, 'vhs.vert'), (QOpenGLShader.Fragment, 'concert.frag')):
            if not program.addShaderFromSourceCode(kind,(SHADERS/file).read_text('utf8')):
                raise RuntimeError(program.log())
        if not program.link():
            raise RuntimeError(program.log())
        self.stage_program = program
        self.stage_texture = QOpenGLTexture(image)
        self.stage_start = time.monotonic()

    def draw_concert(self, ratio):
        p = self.stage_program
        self.gl.glDisable(0x0B71)
        self.vao.bind()
        p.bind()
        self.stage_texture.bind(0)
        p.setUniformValue('atlas',0)
        p.setUniformValue('wash',*self.wash)
        p.setUniformValue('scene',float(time.monotonic()-self.stage_start),float(ratio),
                          float(self.light_hit),float(self.heavy))
        self.gl.glDrawArrays(4,0,3)
        self.stage_texture.release()
        p.release()
        self.vao.release()
        self.gl.glEnable(0x0B71)

    def draw_backdrop(self, ratio):
        if self.concert and self.stage_texture is not None:
            self.draw_concert(ratio)
            return
        # Cover the window without stretching. Keep the moon in view on wide screens.
        scale = self.backdrop.width()/self.backdrop.height()/ratio
        target = Matrix()
        target.translate(0.,-.75*max(0.,1./scale-1.),0.)
        target.scale(max(1.,scale),max(1.,1./scale),1.)
        self.gl.glDisable(0x0B71)
        self.blitter.bind()
        self.blitter.blit(self.backdrop.textureId(),target,QOpenGLTextureBlitter.Origin.OriginTopLeft)
        self.blitter.release()
        self.gl.glEnable(0x0B71)

    def paintGL(self):
        if not self.scene_ready:
            return
        self.gl.glClear(0x4100)
        ratio = self.width()/max(self.height(),1)
        height, x, y = self.framing(ratio)
        if self.backdrop is not None:
            self.draw_backdrop(ratio)
        self.program.bind()
        self.vao.bind()
        camera = Matrix()
        camera.translate(x, y, 0.)
        camera.ortho(-height*ratio/2, height*ratio/2, -height/2, height/2, -4., 4.)
        camera.rotate(-84., 1., 0., 0.)
        camera.rotate(self.camera_angle, 0., 0., 1.)
        camera.translate(*self.scene_center)
        self.projection = camera
        u = self.uniforms
        if u['wash'] >= 0:
            self.program.setUniformValue(u['wash'],*self.wash)
        if u['rimLight'] >= 0:
            rim = .48+.32*self.heavy+.36*self.light_hit if self.concert and self.stage_texture else 0.
            self.program.setUniformValue(u['rimLight'],float(rim))
        self.program.setUniformValue(u['camera'],camera)
        self.program.setUniformValue(u['hemBlend'],ease((self.step-.36)/.56),ease((self.step-.60)/.4))
        self.program.setUniformValue(u['chestOffset'],*self.chest_spring.offset)
        self.program.setUniformValue(u['expression'],*self.expression)
        for loc, matrix in zip(self.locations, self.joints):
            self.program.setUniformValue(loc, matrix)
        self.program.setUniformValue(u['diffuse'],0)
        for kind,texture,tint,count,offset in self.parts:
            self.program.setUniformValue(u['kind'],kind)
            self.program.setUniformValue(u['textured'],int(texture is not None))
            self.program.setUniformValue(u['tint'],*tint)
            if texture is not None:
                texture.bind(0)
            self.draw_elements(4,count,0x1405,offset)
        self.vao.release()
        self.program.release()

    def set_grid(self, token, grid):
        if token is self.engine.analysis_cancel and not token.is_set():
            self.grid = grid
            levels = grid[2]
            # Like beat_map, timestamp the centre of each FFT window.
            self.motion.frame_delay = WINDOW/(2*RATE)
            self.candidates = [(j/50,float(levels[18,j])) for j in np.flatnonzero(levels[18])]
            self.motion.transients = ([j/50+self.motion.frame_delay for j in np.flatnonzero(levels[24])]
                                      if len(levels)>24 else [])
            self.motion.plan_kicks(self.candidates)
            self.light_track = concert_envelope(levels)
            self.previous_target = None
            self.motion.phrase_starts = (frozenset(np.unique(levels[13]))
                                         if len(levels) > 25 else frozenset())
            self.windows, self.builds = deep_windows(grid)
            riffs = held_riffs(grid,self.windows)
            self.riff_starts = {start for start,_ in riffs}
            self.windows = sorted(tuple(pair) for pair in self.windows+riffs)
            # Do not lock the stance for the unused tail of a long phrase.
            planted = [(a,min(b,a+1+4*self.motion.maximum)) if a in self.riff_starts
                       else (a,b) for a,b in self.windows]
            self.floor_intervals = stance_plan(grid,planted)
            if self.pending_seek is not None:
                self.on_seek(self.pending_seek)

    def describe(self, beat, section, deep, t, angle):
        if self.details is None:
            self.diagnostics = 'Анализ записи…\nБой под временный пульс'
            return
        energy, active, density, nod, _, kick, heavy, attacks, hold, grit, drums, stable, code, _ = self.details[:14]
        mode = ('Deep Heavy Headbang' if deep else 'Покой' if active < .05 else
                'Хэдбэнг' if section >= 3 else 'Перенос веса' if self.details[14] else 'Повороты головы')
        why = REASONS[int(code)]
        m = self.motion
        if deep:
            why = {'PREPARE':'устойчивый медленный рифф', 'DESCEND':'глубокий наклон',
                   'BENT_HEADBANG':'достигнут наклон', 'ASCEND':m.reason,
                   'RECOVERY':m.reason if m.cancelled else 'подъём завершён'}[m.state]
            if m.riff:
                mode = 'Deep Headbang'
                if m.state in ('PREPARE','DESCEND','BENT_HEADBANG'):
                    why = 'повторяется ритм риффа · один наклон на фразу'
        elif not self.details[14]:
            mode, why = ('Ритмичный бой' if active > .04 else 'Покой'), 'нет гитарной партии'
        if self.cue:
            mode = self.cue
        if mode == 'Подводка к риффу':
            why = 'ждём смены рисунка ударных'
        elif mode == 'Брейкдаун':
            why = 'гитарные акценты с бочкой и просветы между ними'
        elif mode == 'Музыкальная пауза':
            why = 'затих весь микс'
        stance = 'комбик' if self.step == 0. else 'ноги рядом' if self.step == 1. else 'шаг'
        source = 'дорожка' if self.details[19] else 'оценка микса'
        bar = f'{int(beat//4)+1}' if beat >= 0 else 'затакт'
        sync = ('Кивки по бочке' if m.state in ('BENT_HEADBANG','ASCEND') else
                f'Сдвиг доли {self.drum_shift_ms:+.0f} мс')
        if deep and m.riff:
            elapsed = max(0.,min(beat,m.rise)-m.start-m.entry)/4
            hold_info = f'Удержание {elapsed:.1f} из {(m.rise-m.start-m.entry)/4:g} тактов'
        else:
            hold_info = f'Подходящих тактов в окне {stable:.0f} из 4'
        reason_label = ('Реакция' if mode in ('Брейкдаун','Музыкальная пауза','Подводка к риффу') else
                        'Цикл' if deep else 'Deep не выбран')
        self.diagnostics = (
            f'{SECTIONS[section]}   /   {mode}   ·   {self.fret.name}   ·   {stance}\n'
            f'{self.dance_bpm} BPM    Такт {bar}    Доля {beat%4+1:.2f}    Наклон {angle:.0f}°\n\n'
            f'Энергия {energy:.2f}    Тяжесть {heavy:.2f}    Атаки {density:.2f}\n'
            f'Бочка {"●" if kick else "○"}    Ударов за такт {drums:.0f}    Поворот {self.turn_angle:+.0f}°\n\n'
            f'Гитара ({source}) · {self.guitar_state} · {m.state}\n'
            f'Атаки {attacks:.2f}/с    Сустейн {hold:.2f} с    Перегруз {grit:.2f}\n'
            f'{hold_info}    {sync}\n\n'
            f'{reason_label} · {why}')

    def set_audio_state(self, state):
        self.playing = state == 'PLAY'
        self.paused = state == 'PAUSE'
        # A transport pause freezes the exact displayed frame, including
        # finger interpolation, facial expression and hair spring velocity.
        if self.paused:
            return
        self.pending_seek = None
        if state == 'READY':
            self.windows, self.builds = [], []
            self.riff_starts.clear()
            self.floor_intervals = []
            self.grid = self.dance_bpm = None
            self.light_track = None
        if not self.playing:
            self.light_hit = 0.
            self.last = None
            self.update_lighting()
            self.pick = 0.
            self.step = 0.
            self.amount = self.heavy = self.energy = 0.
            self.hair = self.velocity = 0.
            self.chest_spring = ChestSpring()
            self.joints = rest()
            self.fret = Fretting()
            self.motion.reset()
            self.diagnostics = 'Ожидание музыки'
            self.update()

    def on_seek(self, seconds):
        # Even a tiny backward seek must invalidate cached gesture state.
        self.last = None
        if not self.paused:
            return
        pos = max(0.,seconds-self.delay_ms/1000)
        if self.grid is None or pos >= self.grid[2].shape[1]/50:
            # A seek can land beyond the preliminary 12-second analysis.
            self.pending_seek = seconds
            return
        self.pending_seek = None
        self.render_position(pos)

    def music(self, pos):
        self.details = None
        self.effects = (0.,0.,0.,0.)
        if self.grid is None or pos >= self.grid[2].shape[1]/50:
            return pos*2, 2., .35, 0., .5+.5*math.cos(math.tau*pos), 0
        beats, offset, levels = self.grid
        i = min(len(beats)-2, max(0, int(np.searchsorted(beats,pos))-1))
        lo, hi = max(0,i-2), min(len(beats)-1,i+3)
        rate = float((hi-lo)/(beats[hi]-beats[lo]))
        self.dance_bpm = round(rate*60)
        beat = i-offset + float((pos-beats[i])/(beats[i+1]-beats[i]))
        t = pos*50
        j = int(t)
        energy, active, _, nod, _ = levels[:5,j] + (levels[:5,min(j+1,levels.shape[1]-1)]-levels[:5,j])*(t-j)
        self.details = levels[:,j]
        if len(levels)>=24:
            frame = max(0.,(pos-self.motion.frame_delay)*50)
            k = int(frame)
            first = levels[20:24,k]
            last = levels[20:24,min(k+1,levels.shape[1]-1)]
            self.effects = tuple(map(float,first+(last-first)*(frame-k)))
        return beat, rate, float(energy), float(active), float(nod), int(levels[4,j])

    def animate(self):
        if self.paused or (self.playing and self.engine.clock_anchor is None):
            return
        if not self.playing:
            now = time.monotonic()
            if self.last is None:
                self.expression = (math.sin(now)*.001,0.,math.sin(math.pi*ease((now%5)/.21))**2,0.)
                neck,head = nod_pose(Matrix(),0.,-10.,-26.+math.sin(now)*1.3)
                self.joints[3:7] = [neck,head,head,head]
                self.joints[26:28] = [head,head]
                self.update()
            return
        pos = max(0., self.engine.audible_position()-self.delay_ms/1000)
        self.render_position(pos)

    def render_position(self, pos):
        beat, rate, energy, active, nod, section = self.music(pos)
        audible = active if self.details is not None else float(self.engine.signal_level > .001)
        rest_level, restart, breakdown, impact = self.effects
        m = self.motion
        target_phase = m.groove(pos,self.grid[0],self.grid[1]) if self.details is not None else beat
        if self.details is not None:
            beats, offset, _ = self.grid
            near = min(len(beats)-1,max(0,round(beat)+offset))
            self.drum_shift_ms = 1000*(m.markers[near]-beats[near])
        playing = self.details is not None and bool(self.details[14]) and active>.04
        age = self.details[16] if playing else math.inf
        self.guitar_state = ('нет' if not playing else 'сустейн' if age>.34 else
                             'спокойная' if section<3 else
                             'медленный рифф' if self.details[13]>=0 else 'энергичный рифф')
        active = active if playing else 0.
        audible *= 1-rest_level
        repositioned = self.last is None or abs(pos-self.last) > .4
        if repositioned:
            self.fret = Fretting()
            self.motion.reset()
            self.turn_rate = ease((rate-1.82)/.32)
            self.amount = active
            self.pick = audible
            self.subdivision = 2 if section >= 3 and rate < 2.45 else 1
            self.phase = self.previous_target = target_phase
            self.heavy = (0., .2, .04, 1., .78)[section]
            self.energy = energy
            self.speed = rate
            self.last = pos - .016
        dt = pos-self.last
        if dt <= 0.:
            return
        self.last = pos
        def follow(value, goal, tau):
            return goal + (value-goal)*math.exp(-dt/tau)

        # Phase-lock to the audio clock without resetting a limb on each onset.
        self.speed = follow(self.speed, rate, .22)
        # Follow local tempo exactly. Only ease discrepancies when a revised
        # analysis or an F8 setting changes the grid under the playhead.
        delta = target_phase-self.previous_target if self.previous_target is not None else 0.
        self.previous_target = target_phase
        travel = delta if .4*rate*dt < delta < 1.8*rate*dt else self.speed*dt
        error = (target_phase-self.phase-travel+2)%4-2
        advance = travel + max(-.65*dt,min(.65*dt,error*(1-math.exp(-dt*9))))
        prior = self.phase
        if repositioned:
            advance = 0.
        self.phase += advance
        # Use the same drum clock as the pose, with a short exponential tail.
        hit = 0.
        if self.details is not None and len(self.details)>18:
            row = self.grid[2][18]
            end = min(len(row), int(pos*50)+1)
            hit = min(1.,float(max(row[max(0,end-3):end], default=0.))*.72)
        self.light_hit = hit if repositioned else max(hit,self.light_hit*math.exp(-dt/.19))
        self.amount = follow(self.amount, active, .065)
        self.energy = follow(self.energy, energy, .16)
        self.heavy = follow(self.heavy, (0., .2, .04, 1., .78)[section], .26/rate)
        self.update_lighting()
        self.turn_rate = follow(self.turn_rate, ease((rate-1.82)/.32), .36)
        p, a, h = self.phase, self.amount, self.heavy
        build_start = next((start for start,end in self.builds if start<=beat<end),None)
        building = build_start is not None
        strong = playing and self.details[6] >= .53 and section>=3
        m.update(beat,self.windows,playing,strong,repositioned,self.riff_starts)
        deep = m.state != 'NORMAL'
        t = beat-m.start if deep else 0.
        rise = m.rise-m.start if deep else m.down
        blend = ease((t+3)/3)*ease((rise+m.up+3-t)/3) if deep else 0.
        rock = wave = 0.
        nod_wave = 0.
        if m.state in ('BENT_HEADBANG','ASCEND') and self.grid is not None:
            beats, offset, _ = self.grid
            rock = 1-ease((t-rise)/m.up)
            nod_wave = m.wave(pos,beats,int(m.start+m.entry)+offset)
            wave = accent(nod_wave)*rock*(1-rest_level)
            nod_wave *= 1-rest_level
        # Switch subdivisions only at a shared zero crossing of both strokes.
        if math.floor(prior) != math.floor(p):
            self.subdivision = 2 if section >= 3 and rate < 2.45 else 1
        self.pick = follow(self.pick,audible,.055)
        if self.pick < .001:
            self.pick = 0.
        split = breakdown*(1-blend)*(1-rest_level)
        stroke = accent(math.sin(math.tau*p*self.subdivision))*(.62+.38*self.energy)
        # Keep strumming between accents. Stop only in a gap in the full mix.
        stroke *= 1-.36*split*(1-impact)
        stroke = (stroke*(1-restart)+restart)*self.pick*(1-rest_level)
        # At a seek, restore the planned pose. If full analysis arrives late,
        # ease into the new plan without teleporting the boot.
        target_step = floor_step(beat,self.floor_intervals) if self.details is not None else 0.
        if self.stance_mode:
            target_step = float(self.stance_mode == 2)
        # A manual change during a deep bow takes effect after recovery.
        if deep and not repositioned and m.state not in ('PREPARE','RECOVERY'):
            target_step = float(self.step>=.5)
        limit = 1.25*dt*rate/STEP_BEATS
        self.step = target_step if repositioned else self.step+max(-limit,min(limit,target_step-self.step))
        variant, weights = variation(beat)
        self.cue = ''
        if rest_level > .5:
            self.cue = 'Музыкальная пауза'
        elif building:
            self.cue = 'Подводка к риффу'
        elif not deep and split > .5:
            self.cue = 'Брейкдаун'
        elif not deep and playing:
            self.cue = (RIFF_MOVES if section>=3 else QUIET_MOVES)[variant]
        free = 1-blend
        if building:
            # Ease into small nods instead of folding during the build.
            h *= 1-.72*ease(beat-build_start)
        sway, roll, bend, chest, extra_chin, bounce = gestures(
            p,h,weights,impact,split,rest_level*free,a*free)
        side = (1-self.turn_rate)*math.cos(math.pi*p)+self.turn_rate*math.cos(.5*math.pi*p)
        side *= a*free*(1-h)*(1-.8*weights[1])*(1-split)*(1-rest_level)
        held = deep and m.riff
        if held:
            hip = spine = shoulder = head_drop = 0.
            bend += riff_curve(t,0.,rise)
            chest += riff_curve(t,.065,rise)
            extra_chin += 18*riff_curve(t,.13,rise)
        else:
            hip, spine, shoulder, head_drop = [deep_curve(0 if m.cancelled else t,d,rise)
                                               for d in (0,.12,.24,.38)]
        upper_rock = -.5*m.rock*(rock-wave)
        # Camera selects intensity only. Keep the existing audio phase and picking.
        level = self.camera_level if audible > .04 else 0
        self.cam_mix = follow(self.cam_mix,float(bool(level)),.24 if level else .48)
        self.cam_nod = follow(self.cam_nod,(0.,8.,18.,26.)[level],.22)
        direction = 1 if level == 3 else -1
        self.cam_bow = min(1.,max(0.,self.cam_bow+direction*dt*rate/(2 if direction>0 else 3)))
        camera = max(self.cam_mix,ease(self.cam_bow))
        if camera > .0001:
            auto = 1.-camera
            bend *= auto
            chest *= auto
            side *= auto
            hip = hip*auto+ease(self.cam_bow)
            spine = spine*auto+ease((self.cam_bow-.04)/.96)
            shoulder = shoulder*auto+ease((self.cam_bow-.08)/.92)
            upper_rock *= auto
            self.cue = 'Камера · ' + ('Авто','Кивки','Хэдбэнг','Deep Headbang')[level]
        # While stepping, keep the torso clear of the lifted boot and thigh.
        crossing = ease(self.step/.11)*(1.-ease((self.step-.26)/.22))
        bend *= 1.-.33*crossing
        chest *= 1.-.33*crossing
        tilt,_,passing = fold_clearance(hip,self.step)
        lean = .46*bend+hip
        squat = squat_depth(m.state=='DESCEND',bend if held else hip,rock,nod_wave)
        sink = .012*bend+bounce+.006*abs(sway)+.021*hip+squat
        x = .019*sway+.006*side-.085*lean
        root,straighten = stance_root(self.step,x,lean,sink)
        pelvis = turn(root,HIP,6*bend+30*hip,1.3*sway)
        lumbar = turn(pelvis,(-.045,.074,1.058),17*bend+33*spine+straighten,1.7*sway+tilt)
        torso = turn(lumbar,(-.04,.102,1.161),19*chest+32*shoulder,
                     1.6*sway+1.4*side+roll,2*sway+2*side)
        torso = turn(torso,(-.025,.126,1.29),upper_rock)
        self.chest_spring.update(torso,dt,repositioned)
        chin = 2*head_drop-.5*m.amplitude*(rock-wave)
        chin += extra_chin-5*rest_level*blend
        angle = 23*bend+19*chest+30*hip+33*spine+32*shoulder+upper_rock
        if m.state == 'DESCEND':
            chin += head_windup(t / m.entry, angle, held)
        if camera > .0001:
            pulse = accent(math.sin(math.tau*p))
            chin = chin*(1-camera)+self.cam_nod*(pulse-.55*ease(self.cam_bow))
        attacks,hold = self.details[7:9] if self.details is not None else (1.,.4)
        if playing and rest_level<.5:
            attack = age<.12 and m.state!='DESCEND'
            self.fret.update(p,section,deep,attacks,hold,attack or repositioned)
            if repositioned:
                self.fret.params = self.fret.source = self.fret.target
                self.fret.start = p-1.
        else:
            self.fret.start += advance
            self.fret.slot = None
        if repositioned:
            _,_,grip = instrument_pose(torso,stroke,self.fret,lean,passing,self.step)
            hand = grip[0].map(FRET)
        else:
            hand = self.joints[16].map(FRET)
        freedom = free*(1-.9*chest)
        yaw, pitch, ex, ey, blink = attention(p,pos,self.glance_bars,self.glance_duration,
            freedom*(1-rest_level),hand)
        pitch -= 8*freedom*rest_level
        glance = ease((pitch+8*freedom)/12)
        yaw = max(-30.,min(30.,yaw+28.*side*(1-glance)))
        self.turn_angle = yaw
        # A brief eye closure on the quiet nod, outside fretboard glances.
        close = math.sin(math.pi*ease((p%8-4.45)/1.1))**2
        close *= weights[1]*a*free*(1-h)*(1-glance)*(1-split)*(1-rest_level)
        self.expression = (ex+.003*side*(1-glance),ey,max(blink,close),h)
        # Charlie starts with her gaze already tilted down and to the side.
        neck,head = nod_pose(torso,chin,pitch-3.,yaw-26.*(1.-glance)*(1.-blend))
        target = angle+chin
        if repositioned:
            self.hair, self.velocity = target, 0.
        substeps = max(1,math.ceil(dt/.008))
        tick = dt/substeps
        for _ in range(substeps):
            self.velocity += tick*(175*(target-self.hair)-16*self.velocity)
            self.hair += tick*self.velocity
        lag = max(-32,min(29,self.hair-target))
        self.joints = pose(pelvis,lumbar,torso,neck,head,stroke,self.fret,lean,lag,side,self.step,hip)
        self.describe(beat,section,deep,t,angle)
        self.update()

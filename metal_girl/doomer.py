"""Seated Doomer preview. Run with python -m metal_girl --doomer."""
from collections import deque
import math
import time

import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtOpenGL import QOpenGLTexture

from .doomer_source import CharacterSource
from .doomer_motion import SeatedRig
from .rhythm import RATE, WINDOW
from .paths import ASSETS, SHADERS
from .stage import CharacterView, Matrix, turn

FOLDER = ASSETS / 'doomer'


class DoomerView(CharacterView):
    vertex_source = (SHADERS / 'doomer.vert').read_text(encoding='utf8')
    fragment_source = (SHADERS / 'doomer.frag').read_text(encoding='utf8')
    camera_angle = -4.
    scene_center = (.006,.04,-.74)

    def initializeGL(self):
        super().initializeGL()
        if self.rig:
            self.program.bind()
            self.program.setUniformValue('ember', self.rig.ember)
            self.program.setUniformValue('eyeA', self.rig.eyes[0])
            self.program.setUniformValue('eyeB', self.rig.eyes[1])
            self.program.release()

    def geometry(self):
        chunks, elements = [], []
        base = offset = 0
        scene = FOLDER / 'gopnik.npz'
        textures = {
            'guitar': QImage(str(FOLDER / 'old-electric-guitar/textures/Gitar_Base_Color.jpg')),
        }
        if scene.is_file():
            portrait = next((FOLDER / 'gopnik/source').glob('*.glb'))
            textures['person'] = QImage.fromData(CharacterSource(portrait).diffuse())
            textures['bench'] = QImage(str(FOLDER / 'bench/textures/klupa2_BaseColor.png'))
            textures['hat'] = QImage(str(FOLDER / 'black-street-hat/textures/Hat2_albedo.jpeg'))
        else:
            scene = FOLDER / 'doomer.npz'
            textures['person'] = QImage.fromData(CharacterSource().diffuse())
        with np.load(scene, allow_pickle=False) as data:
            self.bones = list(data['names'])
            self.pivots = data['pivot']
            self.parents = data['parents']
            self.joint_count = len(self.bones)
            self.rig = SeatedRig(data) if 'ember' in data else None
            self.history = deque()
            self.smoke = []
            for name in data['materials']:
                chunk, indices = data['v_'+name], data['i_'+name]
                chunks.append(chunk)
                elements.append(indices + base)
                texture = None
                if name in textures:
                    image = textures[name]
                    if image.isNull():
                        raise ValueError(f"Missing texture for {name}")
                    texture = QOpenGLTexture(image)
                kind = {'person':1,'guitar':2,'wood':3,'skin':4,'nylon':5,'bench':6,'hat':7,'tracksuit':8,'stripes':9,'throat':12}.get(name,0)
                color = tuple(float(c) for c in data['c_'+name])
                self.parts.append((kind,texture,color,len(indices),offset))
                base += len(chunk)
                offset += indices.nbytes
        if self.rig:
            # Add the translucent pass to the existing VAO, after the opaque parts.
            for kind, steps in ((10, 1), (11, 80)):
                strip = np.zeros((2*(steps+1), 16), dtype='f')
                strip[:, 6] = np.tile([-1., 1.], steps+1)
                strip[:, 7] = np.repeat(np.linspace(0., 1., steps+1), 2)
                strip[:, 12] = 1.
                start = np.arange(steps)[:, None]*2 + base
                index = (start + [0, 1, 2, 2, 1, 3]).astype('uint32').ravel()
                chunks.append(strip)
                elements.append(index)
                self.smoke.append((kind, len(index), offset))
                base += len(strip)
                offset += index.nbytes
            self.perform(0., 12., 2., 0., 0., idle=True)
        else:
            self.set_pose(0.,0.)
        return chunks, elements

    def set_pose(self, breath, beat):
        angles = {'Head':(2.+breath+beat,0.,6.), 'Neck':(1.,0.,0.),
                  'Spine.4':(.55*breath,0.,0.),'Hand.R':(0.,beat*2.,0.)}
        self.joints = []
        for name, pivot, parent in zip(self.bones,self.pivots,self.parents):
            m = self.joints[parent] if parent >= 0 else Matrix()
            if name in angles:
                m = turn(m,tuple(pivot),*angles[name])
            self.joints.append(m)

    def paintGL(self):
        super().paintGL()
        if not self.scene_ready or not self.smoke:
            return
        gl = self.gl
        self.program.bind()
        self.vao.bind()
        gl.glEnable(0x0BE2)  # GL_BLEND
        gl.glBlendFunc(0x0302, 0x0303)  # SRC_ALPHA, ONE_MINUS_SRC_ALPHA
        gl.glDepthMask(False)
        try:
            for i, point in enumerate(self.trail):
                self.program.setUniformValue(f'plume[{i}]', point)
            for kind, count, offset in self.smoke:
                self.program.setUniformValue(self.uniforms['kind'], kind)
                self.draw_elements(4, count, 0x1405, offset)
        finally:
            gl.glDepthMask(True)
            gl.glDisable(0x0BE2)
            self.vao.release()
            self.program.release()

    def smoke_path(self, seconds, tip):
        # Older smoke drifts independently when the head turns. Never draw a
        # streak across a seek, a change of track or a discontinuous frame.
        history = self.history
        if history and not 0. < seconds-history[-1][0] < .25:
            history.clear()
        history.append((seconds, tip))
        while len(history)>2 and history[1][0] < seconds-1.6:
            history.popleft()
        self.trail = [tip]
        j = len(history)-1
        for i in range(1, 9):
            when = seconds-.2*i
            while j and history[j][0] > when:
                j -= 1
            old, point = history[j]
            if j+1 < len(history) and when > old:
                end, other = history[j+1]
                point = point + (other-point)*((when-old)/(end-old))
            self.trail.append(point)

    def perform(self, seconds, beat, rate, energy, active, *, idle=False):
        self.joints, tip, chord, look = self.rig.sample(
            seconds, beat, rate, energy, active, idle=idle)
        self.smoke_path(seconds, tip)
        heat = .57 + .30*math.sin(1.63*seconds) + .09*math.sin(7.5*seconds)
        self.expression = (seconds, heat, look, 1.)
        gaze = 'гриф' if look > .5 else 'вдаль'
        self.diagnostics = (f'Doomer · {chord} · взгляд {gaze}\n'
                            f'{60*rate:.0f} BPM · такт {max(1, 1+int(beat//4))}'
                            if active else 'Doomer · сидя на лавке')

    def set_audio_state(self, state):
        self.playing = state == 'PLAY'
        self.paused = state == 'PAUSE'
        if not self.paused:
            self.pending_seek = None
        if state == 'READY':
            self.grid = None

    def set_grid(self, token, grid):
        if token is self.engine.analysis_cancel and not token.is_set():
            self.grid = grid
            levels = grid[2]
            self.motion.frame_delay = WINDOW/(2*RATE)
            self.motion.transients = ([i/50+self.motion.frame_delay for i in np.flatnonzero(levels[24])]
                                      if len(levels) > 24 else [])
            self.motion.plan_kicks([(i/50, float(levels[18,i])) for i in np.flatnonzero(levels[18])]
                                   if len(levels)>18 else [])
            if self.pending_seek is not None:
                self.on_seek(self.pending_seek)

    def on_seek(self, seconds):
        if self.scene_ready:
            self.history.clear()
        if self.paused:
            self.pending_seek = None
            if self.grid is None or seconds-self.delay_ms/1000 >= self.grid[2].shape[1]/50:
                self.pending_seek = seconds
            self.render_position(seconds)

    def animate(self):
        if self.scene_ready and not self.paused:
            self.render_position(self.engine.audible_position() if self.playing else None)

    def render_position(self, pos):
        if not self.scene_ready:
            return
        seconds = time.monotonic() % 3600. if pos is None else max(0., pos-self.delay_ms/1000)
        beat, rate, energy, active = 12.+seconds*1.35, 1.35, 0., 0.
        if pos is not None and self.grid is not None:
            beat, rate, energy, active, *_ = self.music(seconds)
            if self.details is not None:
                beat = self.motion.groove(seconds, self.grid[0], self.grid[1])
        if self.rig:
            self.perform(seconds, beat, rate, energy, active, idle=pos is None or self.grid is None)
        else:
            self.set_pose(math.sin(seconds*1.75), (1.5+energy)*active*math.cos(beat*math.tau))
            self.diagnostics = 'Doomer · сидя на лавке'
        self.update()

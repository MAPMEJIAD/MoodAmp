"""Runtime for the seated Mike performance and the off-screen review camera."""
import time
from scipy.spatial.transform import Rotation
import numpy as np
from PySide6.QtGui import QImage, QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLTexture
from .paths import ASSETS, YARD
from .vhs import PanelCapture, Tape
from .stage import CharacterView, Matrix
from .rhythm import RATE, WINDOW

DIR=ASSETS/'doomer'
OUT=DIR/'deliverables'

def cigarette(head):
    # Local coordinates in the seated bind pose, from the lip to the ash.
    start=np.array([-.034,-.357,1.202])
    axis=np.array([-.048,-.051,-.021])
    forward=axis/np.linalg.norm(axis)
    lateral=np.cross(forward,[0,0,1])
    lateral/=np.linalg.norm(lateral)
    up=np.cross(lateral,forward)
    rows,tri=[],[]
    for j,(t,r) in enumerate(((0,.0042),(.94,.0042),(1,.0039),(1.015,0))):
        for i in range(12):
            a=i*np.pi/6
            n=np.cos(a)*lateral+np.sin(a)*up if r else forward
            rows.append([*(start+t*axis+r*n),*n,t,0,head,0,0,0,1,0,0,0])
            if j:
                k=12*j+i
                l=12*j+(i+1)%12
                tri.extend([k-12,k,l,l,l-12,k-12])
    return np.array(rows,'f'),np.array(tri,'uint32'),QVector3D(*(start+axis))


class DoomerView(CharacterView):
    background = YARD
    camera_angle = -8.
    scene_center = (0.,.20,-.73)
    shot = None
    tape = panel_capture = None

    def attach_panel(self, panel):
        self.panel_capture = PanelCapture(panel, self)
        panel.setGraphicsEffect(self.panel_capture)

    def initializeGL(self):
        super().initializeGL()
        if self.shot is None:
            self.tape = Tape(self)

    def framing(self, ratio):
        # Projected soles are 0.779 m below scene centre at this camera angle.
        height = max(1.86, 3.10/ratio)
        return height, .48, 2*.779/height-.975

    def draw_backdrop(self, ratio):
        self.tape.draw(self, self.backdrop.textureId(), True)

    vertex_source="""#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 texcoord;
layout(location=3) in vec4 indices;
layout(location=4) in vec4 weights;
layout(location=5) in vec3 delta;
uniform mat4 joint[112];
uniform int kind;
uniform mat4 camera;
uniform vec4 expression;
out vec3 N,P;
uniform vec2 eyeBones;
out float eye;
out vec2 uv;
void main(){
    ivec4 i=ivec4(indices);
    eye=float(i.x==eyeBones.x || i.x==eyeBones.y);
    mat4 m=joint[i.x]*weights.x+joint[i.y]*weights.y+joint[i.z]*weights.z+joint[i.w]*weights.w;
    P=(m*vec4(position+delta*(kind==5?expression.y:expression.x),1.)).xyz;
    N=mat3(m)*normal;
    uv=texcoord;
    gl_Position=camera*vec4(P,1.);
}"""
    fragment_source="""#version 330 core
in vec3 N,P;
in float eye;
uniform float ember;
in vec2 uv;
uniform vec3 tint;
uniform sampler2D diffuse;
uniform int kind,textured,outdoor;
out vec4 frag;
void main(){
    vec3 n=normalize(N);
    vec3 c=tint;
    if(textured!=0)c*=texture(diffuse,uv).rgb;
    if(kind==3)c=mix(c,vec3(dot(c,vec3(.3,.55,.15))),.87)*.55;
    vec3 key=normalize(vec3(-.72,-.83,1.1));
    float l=max(0.,dot(n,key));
    float rim=max(0.,dot(n,normalize(vec3(.81,.8,.69))));
    float blue=max(0.,dot(n,normalize(vec3(-.82,.38,.51))));
    float fill=max(0.,dot(n,normalize(vec3(.42,-.8,.15))));
    vec3 lit=vec3(.51,.57,.67)+vec3(.55,.45,.36)*l+vec3(.2,.2,.24)*fill;
    vec3 spec=vec3(.17,.094,.047)*rim*rim+vec3(.062,.12,.17)*blue*blue;
    if(kind==2)spec+=vec3(.105)*pow(max(0.,dot(n,normalize(vec3(.14,-1.,.04)))),18.);
    if(outdoor!=0){
        // The courtyard sun is behind the player on the left. Keep a little
        // warm edge light on the cap and sleeves and soften the studio fill.
        float edge=max(0.,dot(n,normalize(vec3(-.86,.52,.28))));
        lit*=vec3(.91,.855,.80);
        spec=spec*.65+vec3(.27,.105,.038)*pow(edge,4.);
        if(kind==4){
            vec2 d=P.xy/vec2(.34,.32);
            lit*=.86-.48*exp(-dot(d,d))*smoothstep(.33,.43,P.z);
        }
    }
    if(kind==6){
        vec3 paper=mix(vec3(.58,.34,.15),vec3(.86,.78,.67),step(.28,uv.x));
        vec3 coal=mix(vec3(.26,.17,.12),vec3(.99,.33,.06),ember);
        frag=vec4(mix(paper*lit,coal,smoothstep(.91,.95,uv.x)),1.);
        return;
    }
    if(eye>.5){
        c=clamp((c-.35)*1.32+.39,0.,1.);
        lit+=vec3(.09,.085,.08);
        spec+=vec3(.28,.26,.23)*pow(max(0.,dot(n,normalize(vec3(-.26,-1.,.22)))),55.);
    }
    float contact=smoothstep(.0,.08,P.z);
    frag=vec4((c*lit+spec)*mix(.65,1.,contact),1.);
}"""

    def geometry(self):
        self.program.setUniformValue(self.program.uniformLocation('outdoor'),int(self.shot is None))
        chunks,elements,deltas=[],[],[]
        textures={'person':'T_pose man/textures/MikeAlger_Texture.jpeg',
                  'hat':'black-street-hat/textures/Hat2_albedo.jpeg',
                  'bench':'bench/textures/klupa2_BaseColor.png',
                  'guitar':'old-electric-guitar/textures/Gitar_Base_Color.jpg'}
        base=offset=0
        with np.load(OUT/'mike.npz',allow_pickle=False) as data:
            self.bones=list(data['names'])
            self.joint_count=len(self.bones)
            self.program.setUniformValue(self.program.uniformLocation('eyeBones'),
                                         float(self.bones.index('LeftEye')),float(self.bones.index('RightEye')))
            self.frames=data['poses']
            self.live=data['live'] if 'live' in data else self.frames
            self.pause_at=float(data['pause']) if 'pause' in data else 0.
            self.breaths=data['breath']
            self.quats=[Rotation.from_matrix(x[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(len(x),self.joint_count,4)
                        for x in (self.frames,self.live)]
            self.blinks=data['blink']
            self.rate=float(data['fps'])/float(data['step'])
            self.bpm=float(data['bpm'])
            self.period=max(1,len(self.frames)-1)
            for name in data['objects']:
                key=str(data['k'+name])
                color=tuple(map(float,data['c'+key]))
                if key=='shirt':
                    key='person'  # same UV atlas, independent cotton tint
                texture=None
                if key in textures:
                    image=QImage(str(DIR/textures[key]))
                    if image.isNull():raise FileNotFoundError(textures[key])
                    texture=QOpenGLTexture(image)
                chunk,idx=data['v'+name],data['t'+name]
                chunks.append(chunk)
                deltas.append(data['eyelids'] if name=='Body' else data['hoodie'] if name=='Sweatshirt' else np.zeros((len(chunk),3),'f'))
                elements.append(idx+base)
                kind={'person':1,'guitar':2,'hat':3,'bench':4}.get(key,0)
                if name=='Sweatshirt':kind=5
                self.parts.append((kind,texture,color,len(idx),offset))
                base+=len(chunk)
                offset+=idx.nbytes
        self.head_index=self.bones.index('Head')
        self.eye_center=QVector3D(-.024,-.344,1.265)
        chunk,idx,self.tip=cigarette(self.head_index)
        chunks.append(chunk)
        elements.append(idx+base)
        deltas.append(np.zeros((len(chunk),3),'f'))
        self.parts.append((6,None,(1.,1.,1.),len(idx),offset))
        delta=np.concatenate(deltas)
        self.morph=QOpenGLBuffer()
        self.morph.create()
        self.morph.bind()
        self.morph.allocate(delta.tobytes(),delta.nbytes)
        self.program.enableAttributeArray(5)
        self.program.setAttributeBuffer(5,0x1406,0,3,12)
        self.buffer.bind()
        self.sample(0.)
        return chunks,elements

    def release_scene(self):
        if self.scene_ready and self.context() and self.context().isValid():
            self.makeCurrent()
            if self.tape is not None:
                self.tape.destroy()
                self.tape = None
            self.morph.destroy()
        super().release_scene()

    def sample(self,t,live=False):
        u=(t*self.rate)%self.period
        i=int(u)
        j=min(i+1,len(self.frames)-1)
        w=u-i
        self.expression=(float((1-w)*self.blinks[i]+w*self.blinks[j]),float((1-w)*self.breaths[i]+w*self.breaths[j]),0.,0.)
        frames=self.live if live else self.frames
        mats=frames[i]*(1-w)+frames[j]*w
        if w>1.e-6:
            quats=self.quats[int(live)]
            a,b=quats[i],quats[j]
            dot=(a*b).sum(axis=1,keepdims=True)
            b=np.where(dot<0,-b,b)
            theta=np.arccos(np.clip(abs(dot),0.,.99999999))
            q=a*np.sin((1-w)*theta)+b*np.sin(w*theta)
            mats[:,:3,:3]=Rotation.from_quat(q).as_matrix()
        self.joints=[Matrix(*m) for m in mats.reshape(-1,16).tolist()]

    def paintGL(self):
        if not self.scene_ready:return
        if self.shot is None:
            t=time.monotonic()
            self.glow=.39+.12*np.sin(1.7*t)+.34*max(0.,np.sin(.57*t))**6
            self.program.bind()
            self.gl.glUniform1f(self.program.uniformLocation('ember'),float(self.glow))
            self.program.release()
            super().paintGL()
            self.tape.finish(self, self.panel_capture)
            return
        center,pitch,yaw,size=self.shot
        gl=self.gl
        gl.glClearColor(.17,.215,.255,1.)
        gl.glClear(0x4100)
        self.program.bind()
        self.vao.bind()
        camera=Matrix()
        h=size*self.height()/self.width()
        camera.ortho(-size/2,size/2,-h/2,h/2,-6.,6.)
        camera.rotate(pitch,1.,0.,0.)
        camera.rotate(yaw,0.,0.,1.)
        camera.translate(*(-np.asarray(center)))
        u=self.uniforms
        self.program.setUniformValue(u['camera'],camera)
        self.program.setUniformValue(u['expression'],*self.expression)
        for loc, matrix in zip(self.locations,self.joints):
            self.program.setUniformValue(loc,matrix)
        self.program.setUniformValue(u['diffuse'],0)
        for kind,texture,tint,count,offset in self.parts:
            self.program.setUniformValue(u['kind'],kind)
            self.program.setUniformValue(u['textured'],int(texture is not None))
            self.program.setUniformValue(u['tint'],*tint)
            if texture is not None:texture.bind(0)
            self.draw_elements(4,count,0x1405,offset)
        self.vao.release()
        self.program.release()

    def set_audio_state(self, state):
        self.playing = state == 'PLAY'
        self.paused = state == 'PAUSE'
        if not self.paused:
            self.pending_seek = None
        if state == 'READY':
            self.grid = self.timeline = None

    def set_grid(self, token, grid):
        if token is self.engine.analysis_cancel and not token.is_set():
            self.grid = grid
            self.timeline = getattr(grid,'timeline',None)
            levels = grid[2]
            self.motion.frame_delay = WINDOW/(2*RATE)
            self.motion.transients = ([i/50+self.motion.frame_delay for i in np.flatnonzero(levels[24])]
                                      if len(levels) > 24 else [])
            self.motion.plan_kicks([(i/50, float(levels[18,i])) for i in np.flatnonzero(levels[18])]
                                   if len(levels)>18 else [])
            if self.pending_seek is not None:
                self.on_seek(self.pending_seek)

    def on_seek(self, seconds):
        if self.paused:
            self.pending_seek = None
            if self.grid is None or seconds-self.delay_ms/1000 >= self.grid[2].shape[1]/50:
                self.pending_seek = seconds
            self.render_position(seconds)

    def animate(self):
        if self.scene_ready:
            if self.paused:
                self.update()  # tape grain continues over a frozen pose
            else:
                self.render_position(self.engine.audible_position() if self.playing else None)

    def render_position(self,pos):
        if not self.scene_ready:return
        if pos is None:
            # Stay within the recorded instrumental rest. Never advance on PAUSE.
            t=time.monotonic()
            self.sample(self.pause_at+2.03+1.4*np.sin(t*.62))
            self.diagnostics='Doomer · на лавочке'
        else:
            t=max(0.,pos-self.delay_ms*.001)
            beat=t*self.bpm/60.
            bpm=self.bpm
            if self.grid is not None and len(self.grid[0])>1:
                raw,rate,*_=self.music(t)
                if self.details is not None:
                    beat=self.motion.groove(t,self.grid[0],self.grid[1])
                    bpm=60.*rate
            self.sample(beat*60./self.bpm,live=True)
            self.diagnostics=f'Doomer · шестёрка · {bpm:.0f} BPM · такт {max(1,int(beat//4)+1)}'
        self.update()


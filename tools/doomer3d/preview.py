"""Run from the root using venv/Scripts/python -m tools.doomer3d.preview."""
from metal_girl.mike import DoomerView,OUT
from metal_girl.audio import ffmpeg_path
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from pathlib import Path
import tempfile, subprocess, sys
import numpy as np
from . import config as c
from .score import demo

# Draw the courtyard behind the same 3D meshes used by the player. The ground
# receives contact shadows in world coordinates, independent of the view angle.
scenery="""
float noise(vec2 v){return fract(sin(dot(v,vec2(23.412,91.87)))*3918.58);}
float blob(vec2 d,vec2 w){d=d/w;return exp(-dot(d,d));}
vec3 sky(vec2 st){
    st=st*.5+.5;
    float grain=noise(floor(gl_FragCoord.xy));
    vec3 col=mix(vec3(.096,.153,.187),vec3(.024,.043,.082),st.y);
    vec2 grid=mat2(1.,.04,-.01,1.)*st*vec2(14.,8.)+vec2(.31,.38);
    vec2 box=floor(grid);
    vec2 q=fract(grid)-.5;
    float r=noise(box);
    vec3 lamp=mix(vec3(.325,.52,.71),vec3(1.,.60,.26),step(.74,r));
    float l=smoothstep(.55,.98,r);
    vec2 v=abs(q)-vec2(.133,.157);
    float lit=1.-smoothstep(-.075,.23,length(max(v,0.)));
    vec3 w=lamp*l*(.66*lit+.16*exp(-dot(q,q)*10.));
    col+=w*smoothstep(.32,.68,st.y);
    col+=vec3(.90,.37,.09)*blob(st-vec2(.13,.695),vec2(.093,.18))*.30;
    col+=vec3(.08,.205,.28)*blob(st-vec2(.74,.52),vec2(.33,.31))*.61;
    col*=.93-.88*dot(st-.5,st-.5);
    return col+.015*(grain-.5);
}
vec3 paving(vec3 p){
    vec2 a=p.xy;
    float g=noise(floor(a*vec2(300.,115.)));
    float e=noise(floor(a*vec2(132.,44.)));
    vec3 c=vec3(.115,.145,.164)+vec3(.135,.059,.02)*blob(a+vec2(.85,.15),vec2(.47,3.8));
    c+=vec3(.018,.075,.105)*blob(a-vec2(.65,0),vec2(.54,2.1));
    float ao=.64*blob(a+vec2(.02,.14),vec2(.73,.45));
    ao+=.58*blob(a-vec2(.257,-.55),vec2(.091,.165));
    ao+=.58*blob(a-vec2(-.39,-.55),vec2(.107,.164));
    for(int k=0;k<4;k++)
        ao+=.74*blob(a-vec2(k<2?-.50:.474,k%2==0?-.18:.06),vec2(.075,.054));
    return (c+(.046*g+.031*e-.039))*max(.14,1.-ao);
}
"""
class Review(DoomerView):
    vertex_source=DoomerView.vertex_source.replace(
        'gl_Position=camera*vec4(P,1.);',
        'gl_Position=kind==8?vec4(position.xy,.99999,1.):camera*vec4(P,1.);')
    fragment_source=DoomerView.fragment_source.replace('void main(){',scenery+"""
void main(){
    if(kind==8){frag=vec4(sky(P.xy),1.);return;}
    if(kind==9){frag=vec4(mix(paving(P),sky(uv),smoothstep(.15,1.9,P.y)),1.);return;}
""").replace('vec3(.51,.57,.67)','vec3(.372,.431,.544)').replace(
        'vec3(.55,.45,.36)','vec3(.62,.44,.28)').replace('vec3(.062,.12,.17)','vec3(.091,.213,.292)').replace(
        'vec3(.17,.094,.047)','vec3(.284,.119,.039)').replace('frag=vec4((c*lit+spec)',"""
    if(kind==4){
        lit*=.70;
        lit*=1.-.69*blob(P.xy,vec2(.27,.29))*smoothstep(.36,.43,P.z);
    }
    if(kind==1){
        lit*=1.-.18*blob(P.xz-vec2(0.,1.16),vec2(.095,.06));
        lit*=1.-.24*blob(P.xz-vec2(0.,.713),vec2(.248,.20))*smoothstep(-.38,-.24,P.y);
    }
    frag=vec4((c*lit+spec)""").replace('sky(uv)','sky(2.*gl_FragCoord.xy/screen-1.)').replace(
        'out vec4 frag;', 'out vec4 frag; uniform vec2 screen;')
    def paintGL(self):
        floor=self.parts.pop() if self.scene_ready and self.shot[1]<-90 else None
        try:super().paintGL()
        finally:
            if floor is not None:self.parts.append(floor)

    def geometry(self):
        chunks,elements=super().geometry()
        base=sum(len(a) for a in chunks)
        offset=sum(i.nbytes for i in elements)
        for k,r,lo,hi in ((8,1.,-1.,1.),(9,3.,-3.,2.8)):
            a=np.zeros((4,16),dtype='f')
            a[:,:2]=[[-r,lo],[r,lo],[r,hi],[-r,hi]]
            a[:,12]=1.
            chunks.append(a)
            elements.append(np.array([0,1,2,2,3,0],dtype=np.uint32)+base)
            self.parts.append((k,None,(1.,1.,1.),6,offset))
            base+=4
            offset+=24
        self.morph.bind()
        total=sum(len(a) for a in chunks)
        with np.load(OUT/'mike.npz',allow_pickle=False) as data:
            delta=np.zeros((total,3),'f')
            at=0
            for n,a in zip(data['objects'],chunks):
                if n in ('Body','Sweatshirt'):
                    delta[at:at+len(a)]=data['eyelids' if n=='Body' else 'hoodie']
                at+=len(a)
            self.morph.allocate(delta.tobytes(),delta.nbytes)
        self.buffer.bind()
        self.program.setUniformValue('screen',float(self.width()*self.devicePixelRatioF()),float(self.height()*self.devicePixelRatioF()))
        return chunks,elements

focus=(0,-.165,.726)
shots={
    '01_front':(focus,-86.,0.,1.79),
    '02_back':(focus,-86.,180.,1.80),
    '03_left':(focus,-86.,-90.,1.78),
    '04_right':(focus,-86.,90.,1.78),
    '05_three_quarter':(focus,-81.,45.,1.84),
    '06_top':(focus,0.,0.,1.77),
    '07_face':((-.012,-.245,1.27),-88.,7.,.43),
    '08_fretting':((.39,-.48,1.047),-85.,-16.,.355),
    '09_pick':((.067,-.405,.705),-112.,-50.,.23),
    '10_hand':((.0,-.386,.744),-86.,26.,.459),
}
def camera(t):
    if t<12:return focus,-82.,9.-t*.7,2.285-.013*t
    if t<18:return ((.006,-.35,.76),-84.,8.+2*(t-12),.833+.02*(t-12))
    if t<24:return ((0,-.24,1.23),-88.,8.-1.6*(t-18),.795+.021*(t-18))
    if t<30:return ((.146,-.26,1.013),-85.,-14.+1.8*(t-24),1.31)
    if t<36:return ((.37,-.446,1.028),-84.,-20.+2.5*(t-30),.541+.019*(t-30))
    return focus,-82.,-6.+1.25*(t-36),2.16+.0104*(t-36)

def render():
    app=QApplication([])
    video='--movie' in sys.argv
    w,h=(1152,864) if video else (976,976)
    win=Review(None)
    win.shot=camera(0) if video else shots['01_front']
    win.timer.stop()
    win.setAttribute(Qt.WA_DontShowOnScreen)
    win.resize(w,h)
    win.show()
    app.processEvents()
    assert win.scene_ready
    def frame(t,cam):
        win.shot=cam
        win.sample(t)
        im=win.grabFramebuffer()
        if im.width()!=w:im=im.scaled(w,h,Qt.IgnoreAspectRatio,Qt.SmoothTransformation)
        return im
    try:
        if not video:
            folder=OUT/'views'
            folder.mkdir(exist_ok=True)
            for k,cam in shots.items():
                t=1.5 if k not in ('08_fretting','09_pick') else 0.
                assert frame(t,cam).save(str(folder/(k+'.png')))
            return
        with tempfile.TemporaryDirectory() as tmp:
            music=Path(tmp)/'demo.wav'
            demo(music,win.pause_at)
            file=OUT/'doomer_preview.mp4'
            cmd=[ffmpeg_path(),'-v','error','-y','-f','rawvideo','-pix_fmt','rgba','-s',f'{w}x{h}',
                 '-r',str(c.FPS),'-i','pipe:0','-i',str(music),'-c:v','libx264','-threads','4','-preset','veryfast','-crf','16',
                 '-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart',str(file)]
            with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
                for i in range(round(240./c.BPM*c.BARS*c.FPS)):
                    t=i/c.FPS
                    view=frame(t,camera(t)).convertToFormat(QImage.Format_RGBA8888)
                    encoder.stdin.write(view.constBits())
                    if i%180==0:
                        print('Time',t,flush=True)
                        app.processEvents()
                encoder.stdin.close()
                if encoder.wait():raise RuntimeError('ffmpeg failed')
        assert win.gl.glGetError()==0
    finally:
        win.shutdown()
        win.close()

if __name__=='__main__':render()

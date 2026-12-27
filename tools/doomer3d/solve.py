"""Absolute-time pose in metres, Blender axes. All hand targets are instrument local."""
from math import sin, cos, radians, atan2, degrees, pi, tau, sqrt
from mathutils import Vector as V, Matrix as M, Quaternion as Q
import config as c
from pathlib import Path
import numpy as np

with np.load(Path(__file__).resolve().parents[2]/'assets/doomer/compact_grip.npz') as data:
    grip=[[V(p) for p in chain] for chain in data['joints']]

I = Q()
sole=[]
def rot(a,d): return Q(a,radians(d))
def X(d): return rot((1,0,0),d)
def Y(d): return rot((0,1,0),d)
def Z(d): return rot((0,0,1),d)
def mix(a,b,x): return a+(b-a)*x
def sat(x): return max(0.,min(x,1.))
def ease(x):
    x=sat(x)
    return x*x*(3-2*x)
def rigid(p,q): return M.LocRotScale(p,q,None)
def align(x,y):
    z=x.cross(y).normalized()
    x=x.normalized()
    return M((x,z.cross(x),z)).transposed().to_quaternion()
def reach(a,b,u,v,pole):
    axis=(b-a).normalized()
    length=max(abs(u-v)+.0001,min(u+v-.0001,(b-a).length))
    t=(u*u+length*length-v*v)/(2*length)
    h=sqrt(max(0,u*u-t*t))
    return a+axis*t+(pole-axis*pole.dot(axis)).normalized()*h
def aim(d,e): return d.rotation_difference(e)

sides=('Left','Right')
digits=('Index','Middle','Ring','Pinky','Thumb')
parent={'Root':None,'COM':'Root','Hips':'COM'}
spine=['Lumbar1','Lumbar2','Lumbar3','Thoracic1','Thoracic2','Thoracic3','Chest']
def chain(root,*names):
    for name in names:
        parent[name]=root
        root=name

def skeleton(source):
    global j, picking_upper, picking_axis, picking_elbow, playing_grip
    j=source.copy()
    j['Root']=V((0,0,0))
    j['COM']=j['Hips']-V((0,0,.045))
    for k,n in enumerate(spine):
        a,b,lo,hi=[('Spine','Spine1',0,3),('Spine1','Spine2',3,6),('Spine2','Neck',6,7)][k//3]
        j[n]=mix(j[a],j[b],(k-lo)/(hi-lo))
    chain('Hips',*spine,'Neck','Neck2','Head','Jaw')
    j['Neck2']=mix(j['Neck'],j['Head'],.5)
    j['Jaw']=V((.011,-.027,1.62))
    for s in sides:
        chain('Head',s+'Eye')
        chain('Chest',s+'Scapula',s+'Shoulder',s+'Arm',s+'ForeArm',s+'Wrist',s+'Hand')
        j[s+'Scapula']=j[s+'Shoulder']+V((0,.042,-.063))
        j[s+'Wrist']=j[s+'Hand']
        j[s+'ForearmTwist']=mix(j[s+'ForeArm'],j[s+'Hand'],.66)
        chain(s+'ForeArm',s+'ForearmTwist')
        chain('Hips',s+'UpLeg',s+'Leg',s+'Foot',s+'ToeBase')
        for d in digits:
            name=s+'Hand'+d
            p=s+'Hand'
            if d!='Thumb':
                j[name+'0']=mix(j[p],j[name+'1'],.19)
                chain(p,name+'0')
                p=name+'0'
            chain(p,name+'1',name+'2',name+'3')
    chain('Root','Guitar_Root','Guitar_Pick')
    for s in sides:
        chain('Chest',s+'Cord')
        j[s+'Cord']=V((.01+(.04 if s=='Left' else -.04),-.116,1.47))
    chain('Chest','Hood')
    j['Hood']=V((0,.105,1.416))
    j['Guitar_Root']=j['Guitar_Pick']=V((0,0,0))

    # Solve the neutral elbow once. The entire upper arm follows the chest
    # rigidly, independent of both stroke direction and pick clearance.
    p=Pose()
    p.seat()
    p.instrument()
    wrist=p.g(PICK_CENTER+PICK_TO_WRIST)
    p.limb('Right',wrist,p.q['Guitar_Root']@PICK_GRIP)
    picking_upper=p.q['Chest'].inverted()@p.q['RightArm']
    picking_elbow=p.q['Guitar_Root'].inverted()@(p.p['RightForeArm']-p.p['Guitar_Root'])
    picking_axis=p.q['Guitar_Root'].inverted()@(wrist-p.p['RightForeArm'])
    picking_axis.y=0
    picking_axis.normalize()
    playing_grip=make_playing_grip()

# These offsets define the original mesh bind and the fixed upper arm.
PICK_CENTER=V((.023,-.029,0.))
PICK_TO_WRIST=V((-.105,-.016,.111))
PICK_GRIP=align(V((-.60,.303,.80)),V((-.80,0,-.60)))

def joint_length(a,b): return (j[a]-j[b]).length

# Local strumming frame. The blade points along +Y into the strings.
FINGER_AXIS=V((.49,0,-1)).normalized()
PICK_NORMAL=V((-FINGER_AXIS.z,0,FINGER_AXIS.x))
PICK_FACE=aim(V((0,0,1)),PICK_NORMAL)
INWARD=V((0,1,0))
CONTACT=-.022*INWARD

def flex(angle):
    return cos(radians(angle))*FINGER_AXIS+sin(radians(angle))*INWARD

# Absolute directions: start alongside the middle finger, curl 101° then 68°.
INDEX_DIRECTIONS=tuple(flex(a) for a in (-8,93,161))

def make_playing_grip():
    # Work backwards from the pad, 65% along the distal index phalanx.
    knuckle=CONTACT-.0083*PICK_NORMAL
    for k,direction in enumerate(INDEX_DIRECTIONS,1):
        length=joint_length('RightHandIndex'+str(k),'RightHandIndex'+str(k+1))
        knuckle-=direction*length*(.65 if k==3 else 1.)
    across=j['RightHandIndex1']-j['RightHandThumb1']
    palm=aim(PICK_GRIP@across,V((.039,-.012,-.070)))@PICK_GRIP
    wrist=knuckle-palm@(j['RightHandIndex1']-j['RightHand'])
    return wrist,palm

class Pose:
    def __init__(self):
        self.p,self.q={},{}
    def set(self,n,p,q):
        self.p[n],self.q[n]=p,q
    def carry(self,n,q=None):
        a=parent[n]
        self.set(n,self.point(a,j[n]),self.q[a] if q is None else q)
    def point(self,n,v): return self.p[n]+self.q[n]@(v-j[n])
    def matrix(self,n): return rigid(self.p[n],self.q[n])
    def skin(self,n):return self.matrix(n)@M.Translation(-j[n])
    def seat(self,rock=0,breath=0,tap=0,cloth=0):
        self.set('Root',V((0,0,0)),I)
        self.set('COM',V((0,-.096,.577)),I)
        self.carry('Hips',X(6))
        for s,m in zip(sides,(1,-1)):
            a,b,d=[s+k for k in ('UpLeg','Leg','Foot')]
            hip=self.point('Hips',j[a])
            ankle=V((m*(.230 if m==1 else .358),-.486 if m==1 else -.481,.105))
            foot=Z(m*(4 if m==1 else 12))
            if m==-1:
                tilt=rot(foot@V((1,.36,0)),-tap)
                heel=ankle+V((.011,.052,-.105))
                ankle=heel+tilt@(ankle-heel)
                foot=tilt@foot
                if sole:ankle.z=-min((tilt@v).z for v in sole)
            knee=reach(hip,ankle,joint_length(a,b),joint_length(b,d),V((m*(.34 if m==1 else .61),-1,.91)))
            for n,end,start,target in ((a,b,hip,knee),(b,d,knee,ankle)):
                u=Z(m*(26 if m==1 else 32))
                self.set(n,start,aim(u@(j[end]-j[n]),target-start)@u)
            self.set(d,ankle,foot)
            self.carry(s+'ToeBase')
        for k,n in enumerate(spine):
            pitch=c.BODY_FORWARD_LEAN+(k-3)*2.65
            self.carry(n,Z(-3)@Y(rock*(.36+.10*k))@X(pitch-breath*.8))
        for s,m in zip(sides,(1,-1)):
            self.carry(s+'Scapula')
            shoulder_lift=1.6*breath if s=='Left' else 0.
            self.carry(s+'Shoulder',self.q['Chest']@Z(-m*26)@Y(m*(9-shoulder_lift)))
            self.carry(s+'Cord',self.q['Chest']@Y(cloth*4)@X(m*cloth))
        self.carry('Hood',self.q['Chest']@X(cloth*1.6))
    def instrument(self):
        self.set('Guitar_Root',V((.066,-.373,.696)),Z(-14)@X(-11)@Z(-9)@Y(-c.GUITAR_NECK_ANGLE)@X(-5))
    def g(self,p):return self.point('Guitar_Root',V(p))
    def limb(self,s,wrist,palm,pole=None):
        a,b,h=s+'Arm',s+'ForeArm',s+'Hand'
        shoulder=self.point(s+'Shoulder',j[a])
        if pole is None:pole=V((-1,.197,-.33))
        length=joint_length(a,b)+joint_length(b,h)
        if (wrist-shoulder).length>=length:
            raise ValueError(f'{s} arm unreachable by {(wrist-shoulder).length-length:.4f} m')
        elbow=reach(shoulder,wrist,joint_length(a,b),joint_length(b,h),pole)
        # Keep elbow crease aligned with the plane of flexion, distribute pronation.
        x=(elbow-shoulder).normalized()
        y=(wrist-elbow).normalized()
        sign=1 if s=='Left' else -1
        upper=align(sign*x,-y)@align(sign*(j[b]-j[a]),V((0,1,0))).inverted()
        self.set(a,shoulder,upper)
        self.forearm(s,elbow,wrist,palm)
    def forearm(self,s,elbow,wrist,palm):
        b,h=s+'ForeArm',s+'Hand'
        upper=self.q[s+'Arm']
        y=(wrist-elbow).normalized()
        low=aim(upper@(j[h]-j[b]),y)@upper
        distal=aim(palm@(j[h]-j[b]),y)@palm
        # Bring the distal radius into the palm plane before the wrist.
        self.set(b,elbow,low.slerp(distal,.45 if s=='Left' else .32))
        self.carry(s+'ForearmTwist',low.slerp(distal,.95 if s=='Left' else .80))
        self.set(s+'Wrist',wrist,palm)
        self.carry(h)
        for digit in digits[:-1]:self.carry(h+digit+'0')
    def finger(self,s,d,target,pole,curl=.48):
        n=s+'Hand'+d
        a,b,e,tip=[n+str(k) for k in range(1,5)]
        driver=n+'0' if s=='Left' and d!='Thumb' else s+'Hand'
        root=self.point(driver,j[a])
        u,v,w=joint_length(a,b),joint_length(b,e),joint_length(e,tip)
        # A continuous circular curl. Solve for total flexion by bisection,
        # then distribute bend over PIP and DIP without changing any lengths.
        vec=self.g(target)-root
        axis=vec.normalized()
        out=self.q['Guitar_Root']@V(pole)
        out=(out-axis*axis.dot(out)).normalized()
        lo,hi=0.,radians(98 if d!='Thumb' else 76)
        for _ in range(11):
            angle=(lo+hi)*.5
            z=u+v*cos(angle)+w*cos(angle*(1+curl))
            r=v*sin(angle)+w*sin(angle*(1+curl))
            if z*z+r*r>vec.length_squared:lo=angle
            else:hi=angle
        start=atan2(r,z)
        prev=self.q[driver]
        for k,t,phi in ((a,b,start),(b,e,start-angle),(e,tip,start-angle*(1+curl))):
            line=axis*cos(phi)+out*sin(phi)
            q=aim(prev@(j[t]-j[k]),line)@prev
            self.set(k,root,q)
            root=self.point(k,j[t])
            prev=q
    def compact_grip(self,x,strings=None,lift=None,release=0):
        # Sculpted joint centres in the neck frame. Flex each chain about
        # its own knuckles without stretching the approved phalanges.
        frame=self.q['Guitar_Root']
        for i,d in enumerate(digits[:-1]):
            n='LeftHand'+d
            chain=grip[i]
            start=self.g(chain[0]+V((x,0,0)))
            flex=raise_off=0.
            if strings is not None:
                flex=105*(strings[i]-(.005,.014,-.001,-.010)[i])
                raise_off=660*(lift[i]+release*(1+.11*i)) + 11*(.539-x)
                if i==1:
                    raise_off+=1.55
            for k in range(1,4):
                a=n+str(k)
                # Slight abduction keeps the little finger clear on release.
                spread=-3.2 if i==3 and strings is not None else 0.
                swing=frame@Y(spread)@X(raise_off+(flex if k>1 else 0))
                segment=chain[k]-chain[k-1]
                self.set(a,start,swing@aim(j[n+str(k+1)]-j[a],segment))
                start=start+swing@segment
    def fret(self,x=.532,release=0,strings=(.014,.004,-.006,-.013),lift=(0,0,0,.012),source=False):
        # The palm runs under the lower edge. Aim its knuckles in the guitar
        # frame and recover the wrist from the original metacarpal length.
        frame=self.q['Guitar_Root']
        palm=align(V((.704,-.690,-.175)),V((-1,0,.33)))
        mcp=V((x+.035,-.054,-.063))
        wrist=mcp-palm@(j['LeftHandMiddle1']-j['LeftHand'])
        travel=sat((.539-x)/.131)
        pole=frame@V((.35-.25*travel,.20-.18*travel,-1))
        self.limb('Left',self.g(wrist),frame@palm,pole)
        self.finger('Left','Thumb',(x+.036,-.00515+.0065*(x-.539),.004),(.35,1,-.08),.72)
        if not source:
            self.compact_grip(x,strings,lift,release)
        for k,d in enumerate(digits[:-1]):
            l=release*(1+.11*k)+lift[k]
            # Fan metacarpals about their own pivots. Solve the position of
            # the MCP on a circle of fixed metacarpal length, not by scaling.
            n='LeftHand'+d
            origin=wrist+palm@(j[n+'0']-j['LeftHand'])
            ray=palm@(j[n+'1']-j[n+'0'])
            along=x+(.053,.030,.0077,-.0185)[k]-origin.x
            radial=V((0,ray.y,ray.z)).normalized()*sqrt(ray.length_squared-along*along)
            span=V((along,radial.y,radial.z))
            self.carry(n+'0',frame@aim(ray,span)@palm)
            if not source:
                continue
            base=origin+span
            # Follow the taper of the original strings. Tip bones sit
            # inside the pad and must remain above the string surface.
            pad=(.02755,.0280,.0277,.0276)[k]
            y=-pad+.013*(x-.539)-l
            z=strings[k]+l*(.92,.55,.53,.52)[k]
            tip=V((base.x-(.013,.014,.014,.013)[k],y,z))
            self.finger('Left',d,tip,(0,base.z-z,y-base.y),.64)
    def _swing(self,mount,stroke,pressure,tilt,roll,rest):
        offset_to_wrist,palm=mount
        self.carry('RightArm',self.q['Chest']@picking_upper)
        pivot=self.point('RightArm',j['RightForeArm'])
        frame=self.q['Guitar_Root']
        elbow=frame.inverted()@(pivot-self.p['Guitar_Root'])
        # During a rest hold the pick still above the guitar. Finger targets
        # stay put while the wrist absorbs the small breathing displacement.
        elbow=elbow.lerp(picking_elbow,rest)
        # Resolve clearance along the guitar normal, then swing the entire
        # forearm and grip around the elbow to reach the requested string.
        grip=Y(tilt)@X(roll)
        offset=grip@offset_to_wrist
        dy=PICK_CENTER.y-pressure+offset.y-elbow.y
        length=joint_length('RightForeArm','RightWrist')
        if abs(dy)>=length:
            raise ValueError('Picking forearm cannot reach the string plane')
        fore=picking_axis*sqrt(length*length-dy*dy)
        fore.y=dy
        ray=fore-offset
        dz=stroke-elbow.z
        # Use the forward arc (positive X toward the neck). Shorten only
        # unreachable strokes if a different guitar angle is configured.
        radius=sqrt(ray.x**2+ray.z**2)
        dz=max(-radius,min(radius,dz))
        dx=sqrt(max(0.,radius*radius-dz*dz))
        swing=Y(degrees(atan2(ray.z,ray.x)-atan2(dz,dx)))
        q=swing@grip
        tip=V((elbow.x+dx,PICK_CENTER.y-pressure,elbow.z+dz))
        wrist=self.g(tip+q@offset_to_wrist)
        if rest:
            wrist=pivot+(wrist-pivot).normalized()*length
        self.forearm('Right',pivot,wrist,frame@q@palm)
        return tip,q

    def bind_strum(self):
        # Preserve the seated bind, including the orientation of the pick mesh.
        tip,q=self._swing((PICK_TO_WRIST,PICK_GRIP),0,0,0,0,0)
        def at(p):return tip+q@V(p)
        self.finger('Right','Index',at((-.005,-.020,.009)),(.1,-.25,-1),.68)
        self.finger('Right','Thumb',at((.005,-.019,.008)),(.94,-.35,.04),.5)
        for k,d in enumerate(digits[1:4]):
            self.finger('Right',d,at((-.026-k*.018,-.029+k*.004,-.018-.007*sin(k*2))),(.15,-.61,-1),.47)
        self.set('Guitar_Pick',self.g(tip),self.q['Guitar_Root']@q)

    def strum(self,stroke,pressure,tilt,roll,rest,phase):
        tip,q=self._swing(playing_grip,stroke,pressure,tilt,roll,rest)
        pick=self.g(tip)
        frame=self.q['Guitar_Root']@q
        self.set('Guitar_Pick',pick,frame@PICK_FACE)
        for k,d in enumerate(digits):
            name='RightHand'+d
            root=self.point('RightHand',j[name+'1'])
            prev=self.q['RightHand']
            if d=='Index':
                directions=INDEX_DIRECTIONS
            elif d=='Thumb':
                # Oppose the pads on either side of the blade. Solve the two
                # proximal segments while keeping the distal one on its face.
                last=flex(-3)
                base=frame.inverted()@(root-pick)
                end=CONTACT+.0089*PICK_NORMAL-last*(.58*joint_length(name+'3',name+'4'))
                mid=reach(base,end,joint_length(name+'1',name+'2'),
                          joint_length(name+'2',name+'3'),PICK_NORMAL-.12*INWARD)
                directions=(mid-base,end-mid,last)
            else:
                drift=1.6*sin(phase-.34-k*.12)*(1-rest)
                directions=tuple(flex(a+drift) for a in (-8,6,20))
            for i,direction in enumerate(directions,1):
                joint,nxt=name+str(i),name+str(i+1)
                prev=aim(prev@(j[nxt]-j[joint]),frame@direction.normalized())@prev
                self.set(joint,root,prev)
                root=self.point(joint,j[nxt])

    def look(self,pitch=4,yaw=-12,eye_pitch=0,eye_yaw=0):
        q=Z(yaw)@X(pitch)
        self.carry('Neck',self.q['Chest'].slerp(q,.55))
        self.carry('Neck2',self.q['Chest'].slerp(q,.81))
        self.carry('Head',q)
        self.carry('Jaw')
        for s in sides:self.carry(s+'Eye',q@Z(eye_yaw)@X(eye_pitch))

def still():
    p=Pose()
    p.seat()
    p.instrument()
    p.fret(.532,0,(.005,.014,-.001,-.010),(0,.009,0,.001),source=True)
    p.bind_strum()
    p.look()
    return p

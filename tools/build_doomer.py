"""Run in Blender from the project root using -b --factory-startup -P tools/build_doomer.py."""
import sys
import tempfile
import bpy as b
import numpy as np
from pathlib import Path
if not b.app.background:
    raise RuntimeError("Run with blender -b --factory-startup -P tools/build_doomer.py")
project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project))
from metal_girl.doomer_source import CharacterSource

b.ops.wm.read_factory_settings(use_empty=True)
folder = project / "assets" / "doomer"
b.ops.wm.fbx_import(filepath=str(folder/'old-electric-guitar/source/untitled.fbx'))

from math import sin, cos, pi, radians
from mathutils import Vector as V, Matrix
from collections import defaultdict

guitar = b.context.scene.objects[0]
guitar.name = "Vintage electric"
bones = {}
def bone(name, a, end, parent=None):
    bones[name] = V(a), V(end), parent
    return name

root = bone("Root",(0,0,0),(0,0,.25))
hips = bone("Pelvis",(0,0,.48),(0,0,.60),root)
spine = [(0,0,.60),(0,.008,.71),(0,0,.83),(0,-.021,.96),(0,-.055,1.08),(0,-.085,1.182)]
back = hips
for i in range(5):
    back=bone(f"Spine.{i+1}",spine[i],spine[i+1],back)
neck=bone("Neck",spine[-1],(0,-.105,1.258),back)
head=bone("Head",(0,-.105,1.258),(0,-.155,1.50),neck)
bone("Jaw",(0,-.149,1.29),(0,-.204,1.237),head)
bone("Guitar",(-.177,-.304,.799),(.5,-.233,.955),root)
bone("Bench",(0,.14,.02),(0,.14,.47))
palette = dict(nylon="25262c", hood="22232a", hem="111217", jeans="202126", seam="151619",
               rib="36373b", metal="999892", skin="bd8e82", nail="c69a8b",
               wood="67483a", iron="27242a", person="ffffff", guitar="ffffff")
textures = {'guitar':folder/'old-electric-guitar/textures/Gitar_Base_Color.jpg'}
mats={}
for k,color in palette.items():
    m=b.data.materials.new(k)
    mats[k]=m
    rgb=tuple((c/255)**2.2 for c in bytes.fromhex(color))
    m.diffuse_color=(*rgb,1)
    shader=m.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value=m.diffuse_color
    if k in textures:
        tex=m.node_tree.nodes.new('ShaderNodeTexImage')
        tex.image=b.data.images.load(str(textures[k]))
        m.node_tree.links.new(tex.outputs['Color'],shader.inputs['Base Color'])
    if k=='guitar':
        for name,slot in [('Metallic','Metallic'),('Roughness','Roughness')]:
            tex=m.node_tree.nodes.new('ShaderNodeTexImage')
            tex.image=b.data.images.load(str(textures[k].with_name('Gitar_'+name+'.jpg')))
            tex.image.colorspace_settings.name='Non-Color'
            m.node_tree.links.new(tex.outputs['Color'],shader.inputs[slot])

objects=[]
def attach(obj,mat,groups):
    obj.data.materials.clear()
    obj.data.materials.append(mats[mat])
    for key,vals in groups.items():
        group=obj.vertex_groups.new(name=key)
        for weight,indices in vals.items():
            group.add(indices,weight,'REPLACE')
    objects.append(obj)

def mesh(name,verts,faces,mat,bind,soft=True):
    data=b.data.meshes.new(name)
    data.from_pydata(verts,[],faces)
    data.update()
    obj=b.data.objects.new(name,data)
    b.context.collection.objects.link(obj)
    groups=defaultdict(lambda:defaultdict(list))
    for i,link in enumerate(bind):
        for key,w in ({link:1} if isinstance(link,str) else link).items():
            if w: groups[key][w].append(i)
    for f in data.polygons:f.use_smooth=soft
    attach(obj,mat,groups)
    return obj

X=V((1,0,0))
Y=V((0,1,0))
Z=V((0,0,1))
def tube(name,mat,path,bind,axis=X,n=20,pleat=0.):
    # Sections are perpendicular to the centreline. Use parallel transport
    # to avoid flipping the sleeve and trouser cross sections at the joints.
    if len(path)>4 and mat in ('jeans','hood','skin','hem'):
        # Interpolate centre and radii together for rounded knees and elbows.
        rows=np.array([[*p,w,d] for p,w,d in path])
        refined=[]
        groups=[]
        for i in range(len(rows)-1):
            a,c,d,e=rows[max(0,i-1)],rows[i],rows[i+1],rows[min(i+2,len(rows)-1)]
            for t in (0.,.333,.667):
                q=c+.5*t*((d-a)+t*((2*a-5*c+4*d-e)+t*(-a+3*c-3*d+e)))
                refined.append((q[:3],float(q[3]),float(q[4])))
                if isinstance(bind,list):
                    weights=defaultdict(float)
                    for key,f in [(bind[i],1-t),(bind[i+1],t)]:
                        for k,v in ({key:1} if isinstance(key,str) else key).items():
                            weights[k]+=f*v
                    groups.append(dict(weights))
        path=refined+[path[-1]]
        if groups:bind=groups+[bind[-1]]
    verts=[]; links=[]; quads=[]
    for i,(center,width,depth) in enumerate(path):
        c=V(center)
        tangent=(V(path[min(len(path)-1,i+1)][0])-V(path[max(0,i-1)][0])).normalized()
        axis=(axis-tangent*axis.dot(tangent)).normalized()
        second=tangent.cross(axis)
        for j in range(n):
            angle=2*pi*j/n
            r=1+pleat*(.56*cos(7*angle+.4*i)+.44*sin(11*angle-.16*i))
            v=c+r*(width*cos(angle)*axis+depth*sin(angle)*second)
            verts.append(v)
            links.append(bind[i] if isinstance(bind,list) else bind)
            if i:
                a=(i-1)*n+j; d=(i-1)*n+(j+1)%n
                quads.append((a,d,d+n,a+n))
    quads.extend([tuple(reversed(range(n))),tuple(range(len(verts)-n,len(verts)))])
    return mesh(name,verts,quads,mat,links)

def cord(name,mat,points,r,link,axis=X,n=10):
    return tube(name,mat,[(p,r,r) for p in points],link,axis,n)

def levels(name,mat,rows,link,n=40,fold=0):
    return tube(name,mat,[((0,y,z),w,d) for z,y,w,d in rows],link,X,n,fold)

def mix(a,c,u):
    return {a:1-u,c:u}

def box(name,mat,c,size):
    from itertools import product
    pts=[V(c)+V(tuple(a*b/2 for a,b in zip(s,size))) for s in product((-1,1),repeat=3)]
    mesh(name,pts,[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)],mat,['Bench']*8,soft=False)

# Slatted bench with inset steel supports.
for i in range(5):box('Seat','wood',(0,-.18+i*.087,.452),(1.32,.08,.04))
for i in range(3):box('Backrest','wood',(0,.224+.018*i,.63+.1*i),(1.32,.04,.088))
for sign in (-1,1):
    x=sign*.50
    for y in (-.148,.154):
        box('Support','iron',(x,y,.216),(.045,.044,.432))
    box('Rail','iron',(x,0,.406),(.05,.423,.052))
    cord('Back support','iron',[(x,.18,.38),(x,.249,.58),(x,.295,.865)],.023,'Bench')
    box('Foot','iron',(x,0,.018),(.064,.418,.036))

# The scan has no skin and its sleeves and pockets share vertices.
# Retain the portrait, coat panels and trousers in the original UV space.
source=CharacterSource()
with tempfile.TemporaryDirectory() as tmp:
    file=Path(tmp)/'BusStopMan2.png'
    file.write_bytes(source.diffuse())
    atlas=b.data.images.load(str(file))
    atlas.pack()
    atlas.filepath='//BusStopMan2.png'

# Separate material regions without modifying the original texture.
regions = [('Skin and shoes',1.),('Black knit',.235),('Black denim',.59),('Black nylon',.52)]
materials=[]
for label,strength in regions:
    m=b.data.materials.new(label)
    nodes=m.node_tree.nodes
    connect=m.node_tree.links.new
    tex=nodes.new('ShaderNodeTexImage')
    tex.image=atlas
    tex.location=(-590,260)
    output=tex.outputs['Color']
    if strength!=1.:
        color=nodes.new('ShaderNodeHueSaturation')
        color.inputs['Saturation'].default_value=.035
        color.inputs['Value'].default_value=strength**2.2
        color.location=(-260,260)
        connect(output,color.inputs['Color'])
        output=color.outputs['Color']
    connect(output,nodes.get('Principled BSDF').inputs['Base Color'])
    materials.append(m)

xyz,scan_uv,tri=source.geometry()
x,y,z=xyz.T
center=xyz[tri].mean(axis=1)
cx,cy,cz=center.T
scan_parts=[]

def smooth(a,b,t):
    f=np.clip((t-a)/(b-a),0,1)
    return f*f*(3-2*f)

def part(name,mask,transform,labels,rigging):
    used,idx=np.unique(tri[mask].ravel(),return_inverse=True)
    idx=idx.astype('i').ravel()
    pos=np.ascontiguousarray(transform(used),dtype='f')
    material=np.asarray(labels[mask],dtype='i')
    mesh=b.data.meshes.new(name)
    mesh.vertices.add(len(used))
    mesh.vertices.foreach_set('co',pos.ravel())
    mesh.loops.add(len(idx))
    mesh.loops.foreach_set('vertex_index',idx)
    mesh.polygons.add(len(idx)//3)
    mesh.polygons.foreach_set('loop_start',np.arange(0,len(idx),3,dtype='i'))
    mesh.update(calc_edges=True)
    for m in materials:mesh.materials.append(m)
    mesh.polygons.foreach_set('material_index',material)
    mesh.polygons.foreach_set('use_smooth',np.ones(len(material),bool))
    coords=scan_uv[used].copy()
    coords[:,1]=1.-coords[:,1]
    mesh.uv_layers.new().data.foreach_set('uv',coords[idx].ravel())
    obj=b.data.objects.new(name,mesh)
    b.context.collection.objects.link(obj)
    links=[]
    for key,w in rigging(used):
        group=obj.vertex_groups.new(name=key)
        values=np.round(w*64).astype(int)
        for value in np.unique(values):
            if value:group.add(np.flatnonzero(values==value).tolist(),float(value/64),'REPLACE')
        links.append((key,values/64))
    obj.parent=None
    scan_parts.append((obj,idx,used,material,links))

# The brim slopes down behind the ears. Preserve the face including its brows.
def portrait(ix):
    a=x[ix]-.032
    d=y[ix]+.051
    h=z[ix]-.963
    return np.column_stack((a*1.56-.014*h,-.122+1.53*d-.25*h,1.25+1.56*h+.25*d))

# Cut along the jaw rather than across the back roll of the old scarf.
jaw=.959+.056*smooth(-.125,-.033,cy)+.007*smooth(.018,.056,abs(cx-.032))
brim=np.interp(cy,[-.134,-.121,-.102,-.079,-.055,-.032,-.01,.035],
               [1.084,1.08,1.053,1.017,1.002,1.003,1.012,1.022])
part('BusStopMan - portrait', (cz>jaw)&(abs(cx-.03)<.086),
     portrait,np.where(cz>brim,1,0),lambda i:[(head,np.ones(len(i)))])
levels('Neck','skin',[(1.134,-.088,.074,.078),(1.198,-.11,.073,.076),
                      (1.238,-.105,.067,.077),(1.264,-.114,.067,.083),
 (1.306,-.139,.077,.089),(1.346,-.134,.083,.106)], [back,neck,neck,mix(neck,head,.65),head,head])

# The scarf also covered the lower ears.
for sign in (-1,1):
    ear=[((sign*w,y,h),r,r*1.4) for w,y,h,r in [
        (.073,-.123,1.303,.005),(.081,-.121,1.311,.010),
        (.086,-.119,1.331,.012),(.087,-.121,1.35,.008),(.081,-.127,1.358,.003)]]
    tube('Ear','skin',ear,head,X,16)
    cord('Helix','skin',[(sign*.087,-.116,1.312),(sign*.095,-.107,1.333),
                          (sign*.095,-.12,1.346),(sign*.09,-.13,1.341)],.0035,head,X)
# Remove the scarf, bag and joined arms. Collapse the strip under the zip
# to the coat surface. An inner lining closes the side and shoulder cuts.
def coat(ix):
    a,d,h=x[ix],y[ix],z[ix]
    side=np.clip(a-.011,-.128,.128)
    out=1.5*side
    back_y=np.minimum(d,.084)
    hem=np.interp(h,[.54,.64,.78,.85,.92,.95],[-.118,-.135,-.139,-.132,-.095,-.055])
    placket=smooth(.065,.022,abs(a-.027))*smooth(-.076,-.11,d)
    surface=back_y*(1-placket)+hem*placket
    return np.column_stack((out,1.35*surface-.126*(h-.55),.605+1.43*(h-.54)))

def spine_weights(i):
    f=np.interp(z[i],[.54,.625,.70,.79,.875,.94],np.arange(6))
    return [(key,np.clip(1-abs(f-n),0,1)) for n,key in enumerate(
            [hips]+[f'Spine.{j}' for j in range(1,6)])]

body=(cz>.544)&(cz<.948)&(cy<.094)&(abs(cx-.009)<.123+.021*smooth(.818,.909,cz))
body &= (cy > -.035) & (cz<.914)
body &= ~((cx<-.07)&(cy>.048))
part('BusStopMan - quilted jacket',body,coat,np.full(len(tri),3),spine_weights)
# Replace the missing front under the hanging scarf and shoulder strap
# with the quilted panels of the same jacket, fitted around the seated waist.
coat_profile = np.array([
  (.57,-.013,.185,.145),(.604,-.014,.204,.163),(.648,-.018,.209,.168),
  (.697,-.014,.217,.177),(.754,-.022,.214,.168),(.815,-.031,.208,.16),
  (.918,-.043,.214,.163),(1.002,-.052,.22,.173),(1.077,-.063,.231,.168),
  (1.125,-.071,.227,.153),(1.158,-.074,.167,.123),(1.186,-.087,.122,.11)])
def chest(h):
    return [float(np.interp(h,coat_profile[:,0],col)) for col in coat_profile[:,1:].T]

def make_panels():
    verts=[]; links=[]; quads=[]
    steps=96
    for i,h in enumerate(np.linspace(.571,1.185,172)):
        offset,w,d=chest(h)
        region=np.clip((h-.584)/.118,0.,4.999)
        index=int(region)
        keys=[hips]+[f'Spine.{j}' for j in range(1,6)]
        skin=mix(keys[index],keys[index+1],region-index)
        for j in range(steps):
            theta=2*pi*j/steps
            a=cos(theta)
            panel=(h+.018*a*a+.006*sin(4*theta+11*h))/.087
            inflation=.008*sin(pi*panel)**2-.005*np.exp(-42*sin(pi*panel)**2)
            crease=.002*sin(8*theta+14*h)+.0015*sin(13*theta-37*h)
            r=inflation+crease
            verts.append(((w+r)*a,offset+(d+r)*sin(theta),h))
            links.append(skin)
            if i:
                left=(i-1)*steps+j; right=(i-1)*steps+(j+1)%steps
                quads.append((left,right,right+steps,left+steps))
    mesh('Quilted panels',verts,quads,'nylon',links)
make_panels()
levels('Jacket hem','hem',[(.558,-.018,.193,.151),(.564,-.018,.202,.16),(.605,-.018,.204,.163),(.607,-.018,.202,.16)],hips)
levels('Stand collar','nylon',[(1.123,-.073,.142,.144),(1.158,-.078,.14,.132),
 (1.189,-.084,.126,.118),(1.22,-.089,.117,.114),(1.228,-.09,.113,.11),
 (1.23,-.09,.089,.092)],back,60,.014)
levels('Collar piping','hem',[(1.219,-.089,.119,.116),(1.225,-.09,.119,.115),
 (1.229,-.09,.112,.111)],back,60)
zipline=[(0,-.191,.576),(0,-.201,.641),(0,-.204,.704),(0,-.202,.744),(0,-.206,.812),
 (0,-.218,.918),(0,-.236,1.004),(0,-.243,1.077),(0,-.23,1.127),(0,-.222,1.156),
 (0,-.212,1.192),(0,-.209,1.225)]
bindings=[hips,hips,'Spine.1','Spine.1','Spine.2','Spine.3','Spine.4','Spine.4',back,back,back,back]
for side in (-1,1):
    cord('Zip tape','hem',[(a+side*.009,d,h) for a,d,h in zipline],.009,bindings)
cord('Zip teeth','rib',[(a,d-.007,h) for a,d,h in zipline],.0035,bindings)
cord('Slider','metal',[(0,-.218,1.217),(0,-.224,1.192)],.005,back)

levels('Seat of trousers','jeans',[(.47,0,.126,.096),(.487,0,.175,.132),
 (.526,-.025,.193,.154),(.585,-.016,.189,.147),(.64,0,.159,.116)],hips)
for s,side in [(-1,'.R'),(1,'.L')]:
    a=V((s*.092,.002,.562))
    k=V((s*.227,-.411,.536 if s==-1 else .49))
    ankle=V((s*.238,-.327 if s==-1 else -.468,.096))
    toe=ankle+V((.042*s,-.183,-.041))
    thigh=bone('Thigh'+side,a,k,hips)
    shin=bone('Shin'+side,k,ankle,thigh)
    foot=bone('Foot'+side,ankle,toe,shin)
    bone('Toe'+side,toe,toe+V((.005*s,-.049,0)),foot)
    def leg(ix):
        h=z[ix]; t=smooth(.235,.385,h)
        # Bend around a continuous centreline to keep the knee folds intact.
        lateral=(x[ix]-np.interp(h,[.08,.23,.32,.412,.50],
                 [-.069,-.076,-.065,-.052,-.049] if s<0 else [.093,.094,.084,.076,.072]))
        depth=y[ix]-np.interp(h,[.08,.21,.30,.39,.5],[.045,.042,.011,-.003,-.012])
        shin_t=np.clip(h/.31,0,1)
        thigh_t=np.clip((h-.31)/.206,0,1)
        bend_y=ankle.y+(k.y-ankle.y)*shin_t
        thigh_y=k.y+(a.y-k.y)*(h-.31)/.206
        bend_z=k.z*h/.31
        thigh_z=k.z+(a.z-k.z)*thigh_t
        # Rounded arc through the knee rather than folding a tube in place.
        arc=(h-.31)
        fillet=np.maximum(0.,.07-abs(arc))**2/.28
        bend_y=bend_y+1.82*fillet
        thigh_y=thigh_y+1.82*fillet
        bend_z=bend_z-1.6*fillet
        thigh_z=thigh_z-1.6*fillet
        width=ankle.x+(k.x-ankle.x)*shin_t+(a.x-k.x)*thigh_t
        return np.column_stack((width+lateral*1.57,
            (1-t)*bend_y+t*thigh_y+1.6*depth*np.cos(1.57*t),
            np.maximum(.003,(1-t)*bend_z+t*thigh_z-1.57*depth*np.sin(1.57*t))))

    def leg_weights(i):
        up=smooth(.252,.357,z[i])
        sole=1.-smooth(.052,.126,z[i])
        return [(foot,sole),(shin,1-sole-up),(thigh,up)]
    part('BusStopMan - denim'+side,(cz<.516)&((cx-.009)*s>0)&(cy<.107),
         leg,np.where(cz<.025,0,2),leg_weights)
# Map the FBX long axis to the neck and its soundboard toward the listener.
rot=Matrix.Rotation(radians(6),3,'Z')@Matrix.Rotation(radians(-13),3,'Y')
origin=V((-.177,-.304,.799))
def G(x,y,z):
    return origin+rot@V((x,y,z))
basis=Matrix(((0,0,1),(0,1,0),(-1,0,0)))
guitar.data.transform(Matrix.Translation(origin)@(rot@basis*.0118).to_4x4()@Matrix.Translation((-1,0,0))@guitar.matrix_world)
guitar.matrix_world=Matrix.Identity(4)
guitar.data.update()
attach(guitar,'guitar',{'Guitar':{1.:list(range(len(guitar.data.vertices)))}})


def sleeve(center,elbow,wrist,clav,upper,fore,side):
    path=[]; skin=[]
    # Compress the quilting on the inside of the elbow.
    controls=[(-.23,.019),(-.19,.056),(-.105,.085),(0,.095),(.21,.093),
              (.67,.082),(.93,.078),(1.,.078),(1.2,.080),(1.64,.073),(1.91,.057)]
    for t in np.linspace(-.225,1.91,94):
        r=float(np.interp(t,*zip(*controls)))
        line=center.lerp(elbow,t) if t<1 else elbow.lerp(wrist,t-1)
        if .78<t<1.22:
            a=center.lerp(elbow,.78);c=elbow.lerp(wrist,.22)
            u=float((t-.78)/.44)
            line=a.lerp(elbow,u).lerp(elbow.lerp(c,u),u)
        if side=='.R' and t>1:
            line.y-=.036*sin((t-1)*pi)
        seam=abs((t+.097)% .31-.155)
        r-=.0058*np.exp(-((seam/.022)**2))
        r+=.0026*sin(28*t)+.0023*cos(44*t)
        path.append((line,float(r),float(.96*r)))
        if t<.24: skin.append(mix(clav,upper,float(smooth(-.21,.24,t))))
        else: skin.append(mix(upper,fore,float(smooth(.78,1.22,t))))
    tube('Quilted sleeve'+side,'nylon',path,skin,Y,44,.03)
    tube('Knit cuff'+side,'hem',[(elbow.lerp(wrist,t)-Y*(.036*sin(t*pi) if side=='.R' else 0.),r,r)
         for t,r in [(.855,.052),(.89,.053),(.96,.045),(1.,.04)]],fore,Z,40,.02)

for s,side in [(-1,'.R'),(1,'.L')]:
    shoulder=V((s*.213,-.056,1.078))
    elbow=V((-.407,-.335,.997)) if s<0 else V((.343,-.147,.746))
    wrist=G(.025,-.091,.066) if s<0 else G(.51,.024,-.078)
    palm=G(.099,-.064,.014) if s<0 else G(.507,-.010,-.049)
    clav=bone('Clavicle'+side,(0,-.069,1.095),shoulder,back)
    upper=bone('UpperArm'+side,shoulder,elbow,clav)
    fore=bone('Forearm'+side,elbow,wrist,upper)
    hand=bone('Hand'+side,wrist,palm,fore)
    sleeve(shoulder,elbow,wrist,clav,upper,fore,side)
    tube('Palm'+side,'skin',[(wrist.lerp(palm,t),r,d) for t,r,d in
         [(-.12,.032,.022),(.12,.033,.024),(.52,.041,.028),(.86,.042,.022),
          (1.,.039,.021),(1.12,.028,.012)]],hand,rot@(Z if s<0 else X),28)
    for i,digit in enumerate(['Thumb','Index','Middle','Ring','Little']):
        dx=(i-2.5)*.018
        short=.006*abs(i-2)
        if s>0:
            pts=[G(.507+dx+off,y,h-short) for off,y,h in
                 [(0.,-.010,-.048),(.002,-.037,-.034),(.003,-.041,.001),(.007,-.032,.019)]]
            if not i:pts=[G(.485,.021,-.054),G(.504,.016,-.02),G(.515,.007,.008),G(.52,.002,.025)]
        else:
            # Fan the knuckles across the strings, index closest to the thumb.
            d=(2.5-i)*.017
            pts=[G(x-short+d*.41,y,h+d*.80) for x,y,h in
                 [(.096,-.065,.017),(.121,-.068,-.002),(.13,-.056,-.017),(.126,-.044,-.022)]]
            if not i:pts=[G(.061,-.076,.05),G(.095,-.083,.05),G(.127,-.066,.032),G(.133,-.043,.012)]
        parent=hand
        for j in range(3):
            parent=bone(digit+str(j+1)+side,pts[j],pts[j+1],parent)
        keys=[digit+str(j+1)+side for j in range(3)]
        joints=[keys[0],mix(*keys[:2],.5),mix(*keys[1:],.5),keys[-1],keys[-1],keys[-1]]
        points=pts+[pts[3].lerp(pts[2],-.22),pts[3].lerp(pts[2],-.32)]
        size=[.0115,.0105,.0094,.0088,.006,.0025]
        if i==0:size=[r*1.22 for r in size]
        if i==4:size=[r*.86 for r in size]
        tube(digit+side,'skin',[(p,r,r) for p,r in zip(points,size)],joints,rot@(X if s>0 else Z),16)
arm=b.data.armatures.new('Doomer Skeleton')
rig=b.data.objects.new('Doomer',arm)
b.context.collection.objects.link(rig)
b.context.view_layer.objects.active=rig
rig.select_set(True)
b.ops.object.mode_set(mode='EDIT')
for name,(a,c,parent) in bones.items():
    part=arm.edit_bones.new(name)
    part.head=a
    part.tail=c
    if parent:part.parent=arm.edit_bones[parent]
b.ops.object.mode_set(mode='OBJECT')
for obj in objects+[item[0] for item in scan_parts]:
    obj.parent=rig
    obj.modifiers.new('Skin','ARMATURE').object=rig
for image in b.data.images:
    if image.source=='FILE' and not image.packed_file:
        image.filepath='//'+Path(image.filepath).relative_to(folder).as_posix()
b.ops.object.select_all(action='DESELECT')
b.context.view_layer.objects.active=rig
# Open the editable file in the same three-quarter view as the player.
for screen in b.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            space=area.spaces.active
            space.overlay.show_overlays=False
            space.shading.type='MATERIAL'
            space.region_3d.view_distance=2.65
            space.region_3d.view_location=(0.,-.1,.77)
            space.region_3d.view_rotation=(Matrix.Rotation(radians(23),3,'Z') @
                                            Matrix.Rotation(radians(84),3,'X')).to_quaternion()
b.context.preferences.filepaths.save_version=0
b.ops.wm.save_as_mainfile(filepath=str(folder/'Doomer.blend'),relative_remap=False,compress=True)

# Runtime vertex stream grouped by material. Keep UV seams on the FBX.
names=list(bones)
chunks=defaultdict(list)
for obj in objects:
    m=obj.data
    m.calc_loop_triangles()
    vi=np.array([v.vertex_index for v in m.loops])
    uv=np.zeros((len(vi),2),'f')
    if m.uv_layers:
        m.uv_layers.active.data.foreach_get('uv',uv.ravel())
        uv[:,1]=1-uv[:,1]
    vertex=np.empty((len(m.vertices),3),'f')
    m.vertices.foreach_get('co',vertex.ravel())
    normals=np.empty_like(vertex)
    m.vertices.foreach_get('normal',normals.ravel())
    weights=np.zeros((len(vertex),8),'f')
    if obj==guitar:
        weights[:,0]=names.index('Guitar')
        weights[:,4]=1
    else:
        for v in m.vertices:
            for j,g in enumerate(v.groups):
                weights[v.index,j]=names.index(obj.vertex_groups[g.group].name)
                weights[v.index,4+j]=g.weight
    data=np.column_stack([vertex[vi],normals[vi],uv,weights[vi]])
    tris=np.array([t.loops[:] for t in m.loop_triangles])
    mats_id=np.array([t.material_index for t in m.loop_triangles])
    for mid in np.unique(mats_id):
        mat=m.materials[mid].name
        chunks[mat].append(data[tris[mats_id==mid].ravel()])
archive=dict(names=names,pivot=[tuple(v[0]) for v in bones.values()],
             parents=[names.index(v[2]) if v[2] else -1 for v in bones.values()],materials=list(chunks))
for name,parts in chunks.items():
    vertices,index=np.unique(np.concatenate(parts),axis=0,return_inverse=True)
    archive['v_'+name]=vertices
    archive['i_'+name]=index.flatten().astype('uint32')
    archive['c_'+name]=np.frombuffer(bytes.fromhex(palette[name]),dtype='u1')/255.
# The scanned surface already has indexed vertices. A whole UV tile offset
# distinguishes clothing materials without duplicating the 4K colour atlas.
streams=[]; faces=[]; base=0
for obj,idx,used,material,links in scan_parts:
    m=obj.data
    vertex=np.empty((len(used),3),'f')
    normals=np.empty_like(vertex)
    m.vertices.foreach_get('co',vertex.ravel())
    m.vertices.foreach_get('normal',normals.ravel())
    weights=np.zeros((len(used),8),'f')
    for j,(key,value) in enumerate(links):
        nz=value>0
        slot=(weights[:,4:]>0).sum(axis=1)
        weights[nz,slot[nz]]=names.index(key)
        weights[nz,4+slot[nz]]=value[nz]
    for category in np.unique(material):
        ix,triangles=np.unique(idx.reshape(-1,3)[material==category],return_inverse=True)
        coords=scan_uv[used[ix]].copy()
        coords[:,0]+=2*category
        streams.append(np.column_stack((vertex[ix],normals[ix],coords,weights[ix])))
        faces.append(triangles.ravel().astype('uint32')+base)
        base+=len(ix)
archive['v_person']=np.concatenate(streams)
archive['i_person']=np.concatenate(faces)
archive['c_person']=np.ones(3,'f')
archive['materials']=list(chunks)+['person']
np.savez_compressed(folder/'doomer.npz',**archive)
print('Exported',len(names),'bones',len(objects),'parts')


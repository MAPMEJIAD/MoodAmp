"""Blender 5, run from project root with -b --factory-startup -P tools/build_gopnik.py."""
import bpy as b
from pathlib import Path
import tempfile
from zipfile import ZipFile
from collections import defaultdict
from math import sin, cos, radians, pi
from mathutils import Matrix, Vector as V
import numpy as np

if not b.app.background:
    raise RuntimeError("Run as a background Blender job")
folder=Path(__file__).resolve().parents[1]/'assets'/'doomer'
b.ops.wm.read_factory_settings(use_empty=True)
def asset(path):
    before=set(b.data.objects)
    if path.suffix=='.glb':
        b.ops.import_scene.gltf(filepath=str(path))
    elif path.suffix=='.obj':
        b.ops.wm.obj_import(filepath=str(path))
    else:
        b.ops.wm.fbx_import(filepath=str(path))
    b.context.view_layer.update()
    obj,=[o for o in b.data.objects if o not in before and o.type=='MESH']
    obj.data.transform(obj.matrix_world)
    obj.matrix_world=Matrix.Identity(4)
    return obj

scan=asset(next((folder/'gopnik/source').glob('*.glb')))
atlas=scan.data.materials[0].node_tree.nodes.get('Image Texture')
if not atlas:
    atlas=next(n for n in scan.data.materials[0].node_tree.nodes if n.type=='TEX_IMAGE')
atlas=atlas.image
atlas.name="Gopnik original"
if not atlas.packed_file:atlas.pack()
guitar=asset(folder/'old-electric-guitar/source/untitled.fbx')
with tempfile.TemporaryDirectory() as tmp:
    def unpack(model, filename):
        file=Path(tmp)/filename
        with ZipFile(next((folder/model/'source').glob('*.zip'))) as package:
            file.write_bytes(package.read(filename))
            if filename.endswith('.obj'):
                (file.parent/'Hat2.mtl').write_text('newmtl None\n')
        return asset(file)
    hat=unpack('black-street-hat','Hat2.obj')
    bench=unpack('bench','klupa.FBX')
hat.name='Ribbed street beanie'
bench.name='Weathered bench'
guitar.name='Vintage electric'

palette=dict(fingertip='bc876a',skin='c39379',throat='ac7961',nape='48332b',guitar='ffffff',tracksuit='15161b',stripes='d6d7dc',
             bench='ffffff',hat='ffffff',person='ffffff',rib='11141e',nails='d3a68e')
texsets={
    'guitar': ('old-electric-guitar/textures', 'Gitar_Base_Color.jpg','Gitar_Normal_DirectX.jpg'),
    'hat': ('black-street-hat/textures','Hat2_albedo.jpeg','Hat2_normal.png'),
    'bench': ('bench/textures','klupa2_BaseColor.png','klupa2_Normal.png')
}
mats={}
for k,color in palette.items():
    m=b.data.materials.new(k)
    mats[k]=m
    rgb=tuple((c/255)**2.2 for c in bytes.fromhex(color))
    m.diffuse_color=(*rgb,1)
    nodes=m.node_tree.nodes
    link=m.node_tree.links.new
    shader=nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value=m.diffuse_color
    shader.inputs['Roughness'].default_value=.69
    shader.inputs['Specular IOR Level'].default_value=.19
    if k in ('hat','tracksuit','stripes','rib'):
        shader.inputs['Sheen Weight'].default_value=.095
    if k=='skin':
        shader.inputs['Subsurface Weight'].default_value=.095
        shader.inputs['Subsurface Scale'].default_value=.007
    def texture(file,image=None,nc=True):
        node=nodes.new('ShaderNodeTexImage')
        node.image=image or b.data.images.load(str(file),check_existing=True)
        if nc:node.image.colorspace_settings.name='Non-Color'
        node.location=(-1000,-270*len([n for n in nodes if n.type=='TEX_IMAGE'])+500)
        return node.outputs[0]
    if k in texsets or k=='person':
        if k=='person':
            color=texture(None,atlas,False)
        else:
            base,diff,norm=texsets[k]
            base=folder/base
            color=texture(base/diff,nc=False)
            normal=nodes.new('ShaderNodeNormalMap')
            normal.location=(-400,-230)
            normal.inputs['Strength'].default_value=.83 if k=='hat' else .58
            normal_map=texture(base/norm)
            if k=='guitar':
                sep=nodes.new('ShaderNodeSeparateColor')
                comb=nodes.new('ShaderNodeCombineColor')
                invert=nodes.new('ShaderNodeMath')
                sep.location=(-785,-230)
                invert.location=(-660,-310)
                comb.location=(-525,-220)
                invert.operation='SUBTRACT'
                invert.inputs[0].default_value=1
                link(normal_map,sep.inputs[0])
                link(sep.outputs[0],comb.inputs[0])
                link(sep.outputs[1],invert.inputs[1])
                link(invert.outputs[0],comb.inputs[1])
                link(sep.outputs[2],comb.inputs[2])
                normal_map=comb.outputs[0]
                shader.inputs['Specular IOR Level'].default_value=.44
                for slot in ('Metallic','Roughness'):
                    link(texture(base/('Gitar_'+slot+'.jpg')),shader.inputs[slot])
            link(normal_map,normal.inputs['Color'])
            link(normal.outputs[0],shader.inputs['Normal'])
        if k=='hat':
            dark=nodes.new('ShaderNodeHueSaturation')
            dark.location=(-400,230)
            dark.inputs['Saturation'].default_value=.15
            dark.inputs['Value'].default_value=.29
            link(color,dark.inputs['Color'])
            color=dark.outputs[0]
            link(texture(base/'Hat2_roughness.jpeg'),shader.inputs['Roughness'])
        link(color,shader.inputs['Base Color'])
bones = {}
def bone(name, a, end, parent=None):
    bones[name] = V(a), V(end), parent
    return name

root = bone("Root",(0,0,0),(0,0,.25))
hips = bone("Pelvis",(0,0,.48),(0,0,.60),root)
spine = [(0,0,.60),(0,.008,.71),(0,0,.83),(0,.01,.96),(0,.002,1.08),(0,.002,1.163)]
back = hips
for i in range(5):
    back=bone(f"Spine.{i+1}",spine[i],spine[i+1],back)
neck=bone("Neck",spine[-1],(0,.002,1.254),back)
head=bone("Head",(0,.002,1.254),(0,.002,1.509),neck)
bone("Jaw",(0,-.045,1.259),(0,-.144,1.198),head)
bone("Bench",(0,.14,.02),(0,.14,.47))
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

def rigid(obj,key,binding):
    attach(obj,key,{binding:{1.:list(range(len(obj.data.vertices)))}})

def smooth(a,c,f):
    f=np.clip((f-a)/(c-a),0,1)
    return f*f*(3-2*f)

def R(ax,degrees):
    return Matrix.Rotation(radians(degrees),3,ax)

def rotate(v,m):
    return np.asarray(v)@np.array(m).T

rigid(bench,'bench','Bench')
m=scan.data
m.calc_loop_triangles()
verts=np.empty((len(m.vertices),3),'f')
m.vertices.foreach_get('co',verts.ravel())
# Raw axes face +X, work in a metric frame with the viewer on -Y.
vertices=verts[:,[1,0,2]].copy()
vertices[:,1]*=-1
v,reverse=np.unique(vertices,return_inverse=True,axis=0)
x,y,z=v.T
ids=np.array([p.vertex_index for p in m.loops])
uv=np.empty((len(ids),2),'f')
m.uv_layers.active.data.foreach_get('uv',uv.ravel())
corners=np.array([t.loops[:] for t in m.loop_triangles])
tri=reverse.ravel()[ids[corners]]
cx,cy,cz=v[tri].mean(1).T
pixels=np.empty((atlas.size[1],atlas.size[0],4),'f')
atlas.pixels.foreach_get(pixels.ravel())
st=(uv[corners].mean(1)*np.array(atlas.size)).astype(int)
r,g,blue=pixels[st[:,1]%atlas.size[1],st[:,0]%atlas.size[0],:3].T
def piece(name,faces,coords,skin):
    used,indices=np.unique(tri[faces],return_inverse=True)
    obj=mesh(name,coords[used].tolist(),indices.reshape(-1,3).tolist(),
             'person',[skin[i] for i in used])
    obj.data.uv_layers.new().data.foreach_set('uv',uv[corners[faces]].ravel())
    obj.data.update()
    return obj

scale=1.09
def body(v):
    return rotate((v-[0,.183,-.353])*scale,R('X',-25))+[-.015,-.058,.464]
# Stand the head over the neck. The original scan has a fused raised
# collar so the two surfaces need separate vertices along the nape.
skull_rotation=R('X',-18)@R('Y',14)
def skull(v):
    pivot=np.array([.008,-.099,.248])
    return rotate((v-pivot)*scale,skull_rotation)+[-.017,-.008,1.196]
skin_face=(r>blue*1.35)&(r>g*1.08)
portrait=(cz>.199)&(abs(cx)<.116)&(
    (cy<-.151) | ((cy<-.084)&skin_face) |
    ((cy<-.074)&(cz>.278)) | ((cy<-.056)&(cz>.309)) |
    ((cy<-.049)&(cz>.341)))
# The black collar touches both ears in the scan. Separate the fabric by
# its sampled colour, also keeping the polarised dark areas of the beard.
portrait &= ~((cy>-.147)&(r<blue*.97))
portrait &= ~((cy>-.128)&(abs(cx)>.102))
portrait &= (cy<-.091)|(cz>.277)
# The expression follows the oblique lip line in scan space. Keep the
# cigarette and central lip contact fixed while softening the mouth corners.
face=v.copy()
dx=x-.033
dz=z-.275-.242*dx
patch=smooth(-.175,-.213,y)*smooth(-.266,-.244,y)
mouth=patch*np.exp(-(dx/.050)**6-(dz/.020)**2)
face[:,0]-=.158*dx*mouth
face[:,2]-=mouth*(.038*dx+.0051*smooth(.010,.034,abs(dx)))
# Relax the upper eyelids, without moving the lower lid or brow.
eyes=np.array([[-.018,-.217,.340],[.051,-.225,.360]])
for ex,ey,ez in eyes:
    lid=z-ez-.26*(x-ex)
    face[:,2]-=.0011*smooth(-.16,-.202,y)*np.exp(-((x-ex)/.018)**4-((lid-.004)/.0055)**2)
portrait_xyz=skull(face)
posed=body(v)
# Fold the high collar down to the trapezius in the unposed jacket.
collar=smooth(.189,.339,z)*smooth(.18,.087,abs(x))
posed[:,2]-=collar*(.039+.024*smooth(.0,.155,y))
posed[:,1]+=.019*collar*smooth(.01,-.065,y)
# End the fused skin at the jaw instead of carrying the scan's throat
# and the tips of the original lapels along with the turning head.
jaw_x,jaw_y,jaw_z=portrait_xyz[tri].mean(axis=1).T
lower=(jaw_z<1.239)&(jaw_y>-.059)
portrait&=~(lower&((abs(jaw_x)>.067)|(jaw_z<1.208)))
portrait&=~((jaw_z<1.273)&(jaw_y>-.048)&(r<.008))
seam=smooth(1.256,1.207,portrait_xyz[:,2])*smooth(-.104,-.041,portrait_xyz[:,1])
portrait_xyz[:,:2]*=1.-seam[:,None]*.21
# Store the actual emitter in bind space for both the ember and the plume.
ember=skull(np.array([.02887,-.30564,.21551]))
eye_centres=skull(eyes)

hats=R('Y',-15)@R('X',10)
hat.data.transform((skull_rotation@hats@Matrix.Diagonal(V((.119,.122,.116)))).to_4x4())
hat.data.transform(Matrix.Translation(V(skull((-.012,-.166,.445)))))
hat.data.update()
for poly in hat.data.polygons:poly.use_smooth=True
rigid(hat,'hat',head)
cap=(cz>.411+.26*cx+.17*cy)&(cz>.315)
cap|=((cy<-.266)&(cz>.315))|(cz>.414)
cap|=((cz-.25*cx>.355)&(cy<-.17)&(r<.028))
# Continue the forehead under the knit rim, including the old visor seam.
forehead=smooth(.352,.370,z-.269*x)*smooth(-.165,-.217,y)
portrait_xyz[:,2]+=.013*forehead
portrait_xyz[:,1]+=.008*forehead

# Centre the concave lower bout on the seated player's right thigh.
rot=R('Z',-8)@R('Y',-8)@R('X',-16)
origin=V((-.224,-.265,.762))
def G(x,y,z):
    return origin+rot@V((x,y,z))
bone("Guitar",origin,G(.68,0,0),root)
basis=Matrix(((0,0,1),(0,1,0),(-1,0,0)))
guitar.data.transform(Matrix.Translation(origin)@(rot@basis*.0118).to_4x4()@Matrix.Translation((-1,0,0)))
guitar.data.update()
rigid(guitar,'guitar','Guitar')

# Derive smooth deformation zones for the two sleeves. The squat scan has
# a continuous surface at the knee, cuff, fingers and beer bottle.
links=[back for _ in v]
for i in np.flatnonzero(z<.145):
    links[i]=mix('Spine.2',back,float(smooth(-.11,.145,z[i])))
# Separate the top of the tracksuit from the legs below the zipper.
coat=(cz>-.114)&(cy>-.119)&(abs(cx-.02)<.17+.08*(cz+.085))
coat|=(cy>.113)&(cz>-.088)&(abs(cx)<.184)
coat|=(cz>.077)
coat|=(cz>-.005)&(abs(cx)>.177)
coat|=(cz>.028)&(cy<-.118)
coat|=(cz>-.04)&(cx<-.226)&(cy<-.117)
coat|=(cz>-.04)&(cx>.22)&(cy<-.178)
coat&=~((cz<.063)&(cy>.038)&(abs(cx-.01)>.16))
coat&=~((cz<.01)&(cy>-.124)&(abs(cx-.01)>.155))
coat&=~((cz<.057)&(cy<-.084)&(cy>-.202)&(cx>.119)&(cx<.225))
coat&=~((cz<.009)&(cy<-.112)&(cx>.134))
coat&=~cap
coat&=~((cy<-.226)&(cx>-.20)&(cx<-.079)&(cz<.047))
coat&=~((cy<-.21)&(cx>-.04)&(cx<.168-.34*cz)&(cz<.036))
# Preserve the original picking fingers without the bottle in the same mesh.
fingers=(cy<-.227)&(cx<-.12)&(cz<.015)&(cz>-.167)&(r>g*1.09)&(blue>r*.34)&(blue>.164)&(r>.4)
fingers&=~((cx>-.184)&(cy>-.323)&(cz>-.067))
fingers&=~((cx>-.188)&(cy>-.319)&(cz<-.116))
fingers&=~((cz<-.131)&(cx>-.204)&((cy>-.345)|(cx<-.159)))
fingers&=~((cz<-.145)&(cx>-.201))
fingers&=~((cz<-.128)&(cx<-.203))
fingers&=~((cz<-.115)&(cx>-.187)&(cy>-.34))
coat|=fingers
coat&=~((cy<-.24)&(cx>-.204)&(cz<.038)&~fingers)

# At the cut seams, turn the outside row of vertices underneath the lining.
edges,counts=np.unique(np.sort(np.concatenate([tri[coat][:,[i,(i+1)%3]] for i in range(3)]),axis=1),axis=0,return_counts=True)
rim=np.zeros(len(v))
rim[edges[counts==1]]=1
rim[(z>.224)|((y<-.227)&(x<-.106))]=0
rows,cols=np.vstack((edges,edges[:,::-1])).T
def diffuse(field):
    return np.bincount(rows,weights=field[cols],minlength=len(v))/np.maximum(np.bincount(rows,minlength=len(v)),1)
rim=np.maximum(rim,.79*diffuse(rim))
rim=np.maximum(rim,.56*diffuse(rim))
anchor=posed.copy()
anchor[:,:2]=anchor[:,:2]*.31+[0,-.041]
anchor[:,2]=np.minimum(anchor[:,2],.84)

for s,side in [(-1,'.R'),(1,'.L')]:
    raw_s=np.array([-.164,.038,.226] if s<0 else [.216,.016,.25])
    raw_e=np.array([-.315,-.133,.044] if s<0 else [.308,-.205,.044])
    raw_w=np.array([-.251,-.287,-.045] if s<0 else [.18,-.286,-.032])
    shoulder=V((s*.205,.012,1.151))
    # Both sides use the same segment lengths. The pole only chooses
    # the bend plane, avoiding the stretched shoulder of the squat scan.
    wrist=G(-.004,-.096,.056) if s<0 else G(.51,.022,-.079)
    pole=V((-.355,-.162,.953) if s<0 else (.301,-.065,.843))
    reach=(wrist-shoulder).length
    axis=(wrist-shoulder).normalized()
    pole-=shoulder
    pole=(pole-axis*axis.dot(pole)).normalized()
    upper_length,fore_length=.305,.254
    along=(reach*reach+upper_length**2-fore_length**2)/(2*reach)
    elbow=shoulder+axis*along+pole*(upper_length**2-along**2)**.5
    palm=G(.104,-.061,.012) if s<0 else G(.506,-.010,-.049)
    clav=bone('Clavicle'+side,(0,.002,1.13),shoulder,back)
    upper=bone('UpperArm'+side,shoulder,elbow,clav)
    fore=bone('Forearm'+side,elbow,wrist,upper)
    hand=bone('Hand'+side,wrist,palm,fore)
    def bend(a,c,p,q):
        delta=c-a
        u=delta@delta
        t=(v-a)@delta/u
        rot1=V(delta).rotation_difference(q-p).to_matrix()
        delta2=(v-a)-np.outer(t,delta)
        return rotate(delta2*1.04,rot1)+np.outer(t,q-p)+np.array(p),t
    bicep,t0=bend(raw_s,raw_e,shoulder,elbow)
    sleeve,t1=bend(raw_e,raw_w,elbow,wrist)
    weight=smooth(.129,.234,s*x+.025*s*(-1)-.52*np.minimum(y+.09,0))
    weight*=smooth(.148,.044,y)*smooth(.377,.21,z)*smooth(-.02,.067,s*x)
    weight=np.where((y<-.17)&(s*x>.103)&(z<.13),1.,weight)
    # The elbow rotation is blended only through the cloth fold.
    f=smooth(-.24,.30,t1)*smooth(.45,.95,t0)
    if s<0:
        f=np.maximum(f,smooth(-.196,-.268,y))
        # Keep the original grip as one piece and turn it towards the strings.
        grip=rotate(v-raw_w,R('Z',34))*[.99,.70,.965]
        grip[:,1]=np.minimum(grip[:,1],.036)
        grip=rotate(grip,rot)+np.array(wrist)
        h=smooth(.74,1.05,t1)
        sleeve+=(grip-sleeve)*h[:,None]
    else:
        f=np.maximum(f,smooth(.203,.128,x)*smooth(-.192,-.254,y))
        h=np.zeros(len(v))
    arm=bicep+(sleeve-bicep)*f[:,None]
    axis_u=np.array(shoulder)+np.outer(t0.clip(0,1.02),elbow-shoulder)
    axis_f=np.array(elbow)+np.outer(t1.clip(0,1),wrist-elbow)
    center=axis_u+(axis_f-axis_u)*f[:,None]
    radial=np.linalg.norm(arm-center,axis=1)
    target=.09-.017*t0.clip(0,1)-.012*t1.clip(0,1)
    shrink=smooth(.3,.88,t0)*(1-h)*np.clip(1.-target/np.maximum(radial,.001),0.,1.)
    arm+=(center-arm)*shrink[:,None]
    if s<0:
        tuck=smooth(-.11,.13,t1)*smooth(.58,.93,t0)*(1.-smooth(.70,.94,t1))
        arm+=(center-arm)*(.43*tuck[:,None])
    else:
        tuck=np.maximum(smooth(.04,-.01,z)*smooth(-.19,-.28,y),smooth(.05,.4,t1)*f)
        arm+=(center-arm)*(.52*tuck[:,None])
    anchor+=(center-anchor)*weight[:,None]
    posed+=(arm-posed)*weight[:,None]
    for j in np.flatnonzero(weight>.01):
        if weight[j]<.96:links[j]=mix(back,upper,float(weight[j]))
        elif h[j]>.01:links[j]=mix(fore,hand,float(h[j]))
        else:links[j]=mix(upper,fore,float(f[j]))
    # Underside of the sleeves at the previous knee contact.
    if s<0:
        facing=tube('Sleeve facing.R','tracksuit',[(elbow.lerp(wrist,t),r,r) for t,r in
           [(-.22,.018),(-.14,.049),(-.06,.062),(.065,.068),(.155,.066),
            (.24,.063),(.35,.066),(.46,.057),(.53,.061),(.62,.059),(.72,.055),
            (.79,.05),(.86,.049),(.94,.042)]],fore,Z,88,.034)
        facing.data.materials.append(mats['stripes'])
        for p in facing.data.polygons:
            if len(p.vertices)==4 and p.index%88 in (5,6,9,10,13,14) and p.index>=88:
                p.material_index=1
    else:
        facing=tube('Sleeve facing.L','tracksuit',[(elbow.lerp(wrist,t),r,r) for t,r in
              [(-.2,.018),(-.12,.049),(-.05,.061),(.07,.068),(.17,.067),
               (.24,.062),(.35,.065),(.46,.057),(.54,.06),(.62,.058),
               (.72,.054),(.83,.046),(.95,.04),(.98,.035)]],fore,Z,88,.03)
        facing.data.materials.append(mats['stripes'])
        for p in facing.data.polygons:
            if len(p.vertices)==4 and p.index%88 in (71,72,75,76,79,80) and p.index>=88:
                p.material_index=1
    if s<0:
        # Round the distal ends where the grip was fused to the bottle.
        def fingertip(x,y,z):
            c=rotate(np.array([x,y,z])*.001-raw_w,R('Z',34))*[.99,.70,.965]
            c[1]=min(.035,c[1])
            return wrist+rot@V(c)
        for i,(start,tip,rad) in enumerate([
             ((-146,-350,-131),(-147,-338,-154),.0085),
             ((-168,-361,-110),(-168,-345,-137),.0102),
             ((-194,-355,-105),(-193,-338,-126),.0095),
             ((-216,-346,-113),(-210,-319,-138),.0094)]):
            a,c=fingertip(*start),fingertip(*tip)
            tube('Distal phalanx.R','fingertip',[(a.lerp(c,t),rad*u,rad*u) for t,u in
                [(-.15,.42),(.05,.91),(.4,1.),(.78,.89),(.94,.51),(1.,.1)]],hand,X,22)
        tube('Cuff.R','rib',[(elbow.lerp(wrist,t),r,r) for t,r in [(.79,.051),(.87,.053),(.98,.043),(1.028,.04)]],fore,Z,44,.012)
        continue
    tube('Wrist.L','skin',[(elbow.lerp(wrist,t),r,r*.83) for t,r in [(.75,.041),(.94,.033),(1.05,.03)]],fore,Z,32)
    tube('Cuff.L','rib',[(elbow.lerp(wrist,t),r,r) for t,r in [(.715,.055),(.81,.057),(.88,.047),(.91,.047)]],fore,Z,44,.018)
    tube('Palm.L','skin',[(wrist.lerp(palm,t),r,d) for t,r,d in
         [(-.12,.031,.023),(.12,.033,.024),(.52,.041,.028),(.86,.042,.022),
          (1.,.039,.021),(1.12,.028,.012)]],hand,rot@X,28)
    for i,digit in enumerate(['Thumb','Index','Middle','Ring','Little']):
        dx=(2.5-i)*.019
        short=.006*abs(i-2)
        pts=[G(.507+dx+off,y,h-short) for off,y,h in
             [(0.,-.010,-.048),(.002,-.037,-.034),(.003,-.041,.001),(.007+.002*i,-.032,.019-.002*i)]]
        if not i:pts=[G(.525,.021,-.054),G(.54,.016,-.02),G(.541,.006,.008),G(.538,-.003,.026)]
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

posed+=(anchor-posed)*(.71*rim**1.25)[:,None]
# Tuck the loose back into the waist rather than letting it flare at the seat.
rear=smooth(.05,.158,posed[:,1])*smooth(1.115,.72,posed[:,2])
posed[:,1]-=rear*np.maximum(0.,posed[:,1]-.093)
posed[:,1]-=.76*np.maximum(0.,posed[:,1]-.156)
posed[:,2]-=rear*.034
# Drop small detached paint fragments from the label that touched the palm.
def connected(triangles):
    active=np.zeros(len(v),bool)
    active[np.argmax(z*(abs(x)<.03)*(z<.27))]=True
    active[np.argmin(np.sum((v-[0,-.21,.282])**2,axis=1))]=True
    for _ in range(400):
        old=active.sum()
        active[cols[active[rows]]]=True
        if active.sum()==old:break
    return active[triangles].all(axis=1)
coat&=connected(tri)
# The collar belongs to the chest, including its rear edge. The jaw and
# cigarette are bound to Head without sharing vertices with the textile.
# Include just the connected portrait. Discard isolated pieces of the brim.
face_tris=tri[coat&portrait]
live=np.zeros(len(v),bool)
live[np.argmin(np.sum((v-[0,-.21,.282])**2,axis=1))]=True
while True:
    before=live.sum()
    live[face_tris[live[face_tris].any(1)]]=True
    if live.sum()==before:break
piece('Face and cigarette',coat&portrait&live[tri].all(1),portrait_xyz,[head]*len(v))
wear=coat&~portrait
wear&=~((abs(cx)<.112)&(cz>.21)&(cy<-.10))
# Remove the remaining neck patch, including the skin just inside the zip.
throat=(abs(cx)<.106)&(cz>.090)&(cy<-.023)&(cy>-.164)&skin_face
wear&=~throat
wear&=~((cy>-.11)&(cz>.217)&(abs(cx)<.078)&(r>blue*1.04))
high=smooth(1.115,1.234,posed[:,2])*smooth(.19,.084,abs(posed[:,0]))
posed[:,2]-=high*.053
posed[:,0]*=1.-.11*high
posed[:,1]+=.019*high
waist=smooth(.928,.823,posed[:,2])*smooth(-.224,-.159,y)*smooth(.25,.171,abs(posed[:,0]))
posed[:,1]+=waist*np.maximum(0.,-.116-posed[:,1])
for _ in range(4):
    mean=np.column_stack([diffuse(axis) for axis in posed.T])
    posed+=(mean-posed)*(.56*waist[:,None])
shirt=piece('Track jacket',wear,posed,links)
levels('Neck','throat',[(1.051,.002,.074,.081),(1.126,.002,.076,.077),
 (1.18,.002,.066,.071),(1.216,.002,.067,.069),(1.252,.002,.065,.069),
 (1.28,.002,.056,.063)],neck,64)
levels('Back of skull','nape',[(1.225,.001,.044,.036),(1.265,.002,.068,.071),
 (1.305,.003,.075,.075),(1.347,.002,.078,.079),(1.395,.001,.070,.073)],head,64)
# A knit neckline visible inside the open zip.
def neckline(name,mat,rings):
    verts,faces=[],[]
    sides=72
    for j,(z0,width,depth,drop) in enumerate(rings):
        for i in range(sides):
            a=2*pi*i/sides
            front=max(0.,-sin(a))
            verts.append((cos(a)*width,.006+sin(a)*depth,z0-drop*front**2))
            if j:
                first=(j-1)*sides+i
                second=(j-1)*sides+(i+1)%sides
                faces.append((first,second,second+sides,first+sides))
    mesh(name,verts,faces,mat,[back]*len(verts))
neckline('Undershirt','rib',[(.927,.101,.095,.0),(.991,.102,.107,0.),
 (1.076,.105,.099,.009),(1.133,.096,.097,.022),(1.148,.084,.093,.027),
 (1.148,.070,.080,.027)])
neckline('Neck binding','tracksuit',[(1.132,.089,.097,.026),(1.144,.088,.096,.027),
 (1.148,.084,.094,.027),(1.149,.075,.085,.027)])
neckline('Back of collar','tracksuit',[(1.094,.13,.084,.04),
 (1.15,.117,.086,.073),(1.183,.10,.086,.089),(1.182,.087,.078,.09)])
levels('Jacket lining','tracksuit',[(.537,-.028,.169,.13),(.595,-.027,.192,.15),(.681,-.043,.184,.146),
 (.756,.012,.184,.137),(.824,.021,.18,.112),(.903,.027,.161,.10),(.975,.011,.141,.09)],hips,56,.029)
levels('Seat','tracksuit',[(.445,-.022,.117,.088),(.466,-.016,.17,.127),(.533,-.018,.19,.155),(.594,-.02,.182,.137)],hips)


# Re-cut both trouser legs around independent knees. Continue the three
# side tapes through the fabric folds and keep the original textured shoes.
for s,side in [(-1,'.R'),(1,'.L')]:
    a=V((s*.092,-.008,.561))
    k=V((-.19 if s<0 else .30,-.435 if s<0 else -.391,.536 if s<0 else .501))
    ankle=V((-.208 if s<0 else .316,-.359 if s<0 else -.431,.10))
    toe=ankle+V((.042*s,-.183,-.041))
    thigh=bone('Thigh'+side,a,k,hips)
    shin=bone('Shin'+side,k,ankle,thigh)
    foot=bone('Foot'+side,ankle,toe,shin)
    bone('Toe'+side,toe,toe+V((s*.005,-.052,0)),foot)
    shoes=(cz<-.379)&(cx*s>0)
    old_ankle=[-.146,.132,-.40] if s<0 else [.26,-.026,-.4]
    lifted=rotate((v-old_ankle)*.981,R('Z',19 if s<0 else 10))+np.array(ankle)
    piece('Sneaker'+side,shoes,lifted,[foot]*len(v))
    A=np.array(a)
    K=np.array(k)
    F=np.array(ankle)
    def line(t):
        # C1 fillet at the outer knee.
        u=float(smooth(.72,1.28,t))
        if t<=.72:return A+t*(K-A)
        if t>=1.28:return K+(t-1)*(F-K)
        w=(t-.72)/.56
        return K+.28*((A-K)*(1-w)**2+(F-K)*w**2)
    rings=141
    verts=[]
    ids=[]
    faces=[]
    fabrics=[]
    # Shared sides at stripe boundaries.
    n=112
    for j,t in enumerate(np.linspace(-.15,2.025,rings)):
        ctr=V(line(t))
        axis=V(line(t+.001)-line(t-.001)).normalized()
        out=(X-axis*axis.dot(X)).normalized()*s
        sideway=axis.cross(out)
        h=float(np.interp(t,[-.16,0,.2,.4,.68,.85,1.,1.1,1.25,1.51,1.75,1.85,1.905,1.96,2.03],
                    [.055,.11,.119,.113,.103,.096,.092,.096,.094,.084,.076,.084,.079,.061,.052]))
        up=float(smooth(.81,1.24,t))
        for i in range(n):
            angle=i*2*pi/n
            # Diagonal creases across the lap and stacked folds near the shoes.
            wave=12*t+1.6*sin(angle+.5)+.6*sin(3*angle-7*t)
            lap=sin(26*t+3*cos(angle))*.0038+sin(wave*1.6)*.0026
            bunch=(.0027+.004*sin(9*t+2.7*angle)**2+smooth(1.62,1.92,t)*.001)*sin(39*t+3.1*cos(angle+2.7*t)+.85*sin(angle*3+13*t))
            crease=.0023*cos(6*angle-6*t)+.0022*sin(4*angle+11*t)
            r=h+crease+lap*(1-.5*up)+up*bunch
            p=ctr+out*(cos(angle)*r)+sideway*(sin(angle)*r*(.94+.08*up))
            if t<.69:p.z=max(.453,p.z)
            if s<0 and p.z>.56 and p.y<-.331:
                fold=((p.x+.187)/.036)**2+((p.y+.349)/.025)**2
                p.z+=.013*np.exp(-fold)*smooth(.56,.61,p.z)*smooth(-.331,-.344,p.y)
            if s<0 and p.z>.56 and p.y>-.275:
                # The fabric bunches behind the waist of the instrument.
                crease=((p.x+.196)/.041)**2+((p.y+.246)/.043)**2
                p.z+=.031*np.exp(-crease)*smooth(.56,.615,p.z)*smooth(-.275,-.257,p.y)
            verts.append(p)
            ids.append(mix(thigh,shin,up))
            if j:
                first=(j-1)*n+i
                second=(j-1)*n+(i+1)%n
                faces.append((first,second,second+n,first+n))
                fabrics.append(int(i in (0,1,5,6,7,n-1,n-6,n-5,n-4) and t<1.947))
    obj=mesh('Track pants'+side,verts,faces,'tracksuit',ids)
    obj.data.materials.append(mats['stripes'])
    for p,label in zip(obj.data.polygons,fabrics):
        p.material_index=label

b.data.objects.remove(scan,do_unlink=True)

# Give the underside of the sleeve clearance over the upper bout. In the
# guitar frame the wrist rotates about Y, so clearance is maintained.
for obj in objects:
    arm_ids={g.index for g in obj.vertex_groups if g.name in ('Hand.R','Forearm.R')}
    if not arm_ids:continue
    m=obj.data
    selected=[pt.index for pt in m.vertices if any(g.group in arm_ids and g.weight>.35 for g in pt.groups)]
    if not selected:continue
    pts=np.empty((len(m.vertices),3),'f')
    m.vertices.foreach_get('co',pts.ravel())
    local=(pts[selected]-np.array(origin))@np.array(rot)
    a,d,h=local.T
    reach=smooth(.018,.087,a)*smooth(.092,.014,h)
    d+=.048*reach
    # Round the inside of the sleeve over the top of the instrument.
    # Keep the cloth round. Ease the sleeve forward over the rim before
    # limiting the last few millimetres of fabric against the soundboard.
    zone=smooth(-.236,-.188,a)*smooth(.05,.008,a)*smooth(.27,.143,h)
    d-=.048*zone*smooth(.018,-.07,a)
    excess=np.maximum(0.,d+.056)
    d+=zone*(.022*np.tanh(excess/.022)-excess)
    pts[selected]=local@np.array(rot).T+np.array(origin)
    m.vertices.foreach_set('co',pts.ravel())
    m.update()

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
for obj in objects:
    obj.parent=rig
    obj.modifiers.new('Skin','ARMATURE').object=rig
b.data.orphans_purge(do_recursive=True)
for image in b.data.images:
    if image.source=='FILE' and not image.packed_file and image.users:
        image.pack()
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
            space.region_3d.view_rotation=(Matrix.Rotation(radians(4),3,'Z') @
                                            Matrix.Rotation(radians(84),3,'X')).to_quaternion()
# Render setup is separate from the meshes exported to the music player.
scene=b.context.scene
studio=b.data.collections.new('Portrait studio • render only')
scene.collection.children.link(studio)
studio.hide_viewport=True
scene.world=b.data.worlds.new('Cool ambient')
world=scene.world.node_tree.nodes.get('Background')
world.inputs['Color'].default_value=(.235,.285,.44,1)
world.inputs['Strength'].default_value=.31
def aim(obj,target):
    obj.rotation_euler=(V(target)-obj.location).to_track_quat('-Z','Y').to_euler()
def view(name,eye,target,lens):
    camera=b.data.cameras.new(name)
    obj=b.data.objects.new(name,camera)
    studio.objects.link(obj)
    obj.location=eye
    aim(obj,target)
    camera.lens=lens
    return obj
scene.camera=view('Player angle',(.34,-4.85,1.37),(-.003,-.117,.71),87)
view('Details',(-.76,-3.22,1.612),(-.008,-.186,1.06),91)
def light(name,pt,color,watts,size,target=(0,-.10,.95)):
    lamp=b.data.lights.new(name,'AREA')
    lamp.shape='DISK'
    lamp.energy=watts
    lamp.color=color
    lamp.size=size
    obj=b.data.objects.new(name,lamp)
    studio.objects.link(obj)
    obj.location=pt
    aim(obj,target)
light('Softbox',(-1.95,-2.36,3.55),(1.,.865,.732),171,2.4)
light('Fill',(2.17,-2.27,1.875),(.68,.81,1.),93,2.3)
light('Cyan edge',(-1.63,.93,2.28),(.39,.73,1.),127,1.13)
light('Amber edge',(1.6,.64,2.),(1.,.34,.14),93,.82)
light('Bounce',(-.25,-2.47,.56),(1.,.80,.69),19,1.4)
cove=b.data.meshes.new('Studio cove')
profile=[(-8.,0.),(.85,0.)]+[(.85+1.35*sin(.5*pi*i/24),1.35*(1-cos(.5*pi*i/24))) for i in range(1,25)]+[(2.2,8.)]
cove.from_pydata([(x,y,z) for y,z in profile for x in (-9.,9.)],[],
                 [(i,i+1,i+3,i+2) for i in range(0,len(profile)*2-2,2)])
for poly in cove.polygons:poly.use_smooth=True
graphite=b.data.materials.new('Slate')
graphite.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(.034,.046,.062,1)
graphite.node_tree.nodes.get('Principled BSDF').inputs['Roughness'].default_value=.82
cove.materials.append(graphite)
studio.objects.link(b.data.objects.new('Seamless floor',cove))
scene.render.engine='CYCLES'
scene.cycles.samples=32
scene.cycles.use_denoising=True
scene.cycles.max_bounces=4
scene.render.resolution_x=1140
scene.render.resolution_y=1220
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.view_settings.view_transform='AgX'
scene.view_settings.look='AgX - Medium High Contrast'
scene.view_settings.exposure=.17
b.context.preferences.filepaths.save_version=0
b.ops.wm.save_as_mainfile(filepath=str(folder/'Gopnik.blend'),relative_remap=False,compress=True)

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
archive=dict(names=names,ember=ember,eyes=eye_centres,guitar_basis=np.array(rot),
             tail=[tuple(v[1]) for v in bones.values()],pivot=[tuple(v[0]) for v in bones.values()],
             parents=[names.index(v[2]) if v[2] else -1 for v in bones.values()],materials=list(chunks))
for name,parts in chunks.items():
    vertices,index=np.unique(np.concatenate(parts),axis=0,return_inverse=True)
    archive['v_'+name]=vertices
    archive['i_'+name]=index.flatten().astype('uint32')
    archive['c_'+name]=np.frombuffer(bytes.fromhex(palette[name]),dtype='u1')/255.
np.savez_compressed(folder/'gopnik.npz',**archive)
print('Exported',len(names),'bones',len(objects),'parts')

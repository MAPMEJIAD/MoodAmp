"""Blender 5, run from project root with -b --factory-startup -P tools/doomer3d/build.py."""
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
folder=Path(__file__).resolve().parents[2]/'assets'/'doomer'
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


import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import solve as s
import config as c
from mathutils import Quaternion as Q
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

out=folder/'deliverables'
out.mkdir(exist_ok=True)
quick='--quick' in sys.argv
scene=b.context.scene
b.context.preferences.filepaths.save_version=0
b.ops.wm.fbx_import(filepath=str(folder/'T_pose man/source/MikeAlger.fbx'))
b.context.view_layer.update()
orig=b.data.objects['MikeAlger']
s.skeleton({i.name[10:]:orig.matrix_world@i.head_local for i in orig.data.bones})
rest=s.still()
j=s.j
models={o.name:o for o in b.data.objects if o.type=='MESH' and o.data.uv_layers}
# The FBX contains a separate leather band intersecting the left wrist.
# Exclude that mesh from the bind, preview and GLB. Keep the source intact.
models.pop('Bracelet',None)
def coords(m):
    a=np.empty((len(m.vertices),3),'f')
    m.vertices.foreach_get('co',a.ravel())
    return a
def put(m,a):
    m.vertices.foreach_set('co',np.ascontiguousarray(a,'f').ravel())
    m.update()
def array3(data):
    v=np.empty((len(data),3),'f')
    data.foreach_get('co',v.ravel())
    return v
for name,o in models.items():
    # Keep the original blink deltas. Set a subdued expression in the base.
    mat=o.matrix_world.copy()
    if name=='Body':
        keys=o.data.shape_keys.key_blocks
        base=array3(keys[0].data)
        def delta(name):
            return sum(array3(keys[name+'_'+side].data)-base for side in s.sides)
        blink=delta('Blink')@np.array(mat.to_3x3()).T
        a=base+.205*delta('Frown')+.09*delta('BrowsOuterLower')+.193*delta('Blink')
        a+=.035*(array3(keys['Jaw_Down'].data)-base)
        o.shape_key_clear()
        put(o.data,a)
    o.parent=None
    o.matrix_world=Matrix.Identity(4)
    o.modifiers.clear()
    o.data.transform(mat)
for o in list(b.data.objects):
    if o not in models.values():b.data.objects.remove(o,do_unlink=True)
b.data.orphans_purge(do_recursive=True)
atlas=b.data.images.load(str(folder/'T_pose man/textures/MikeAlger_Texture.jpeg'),check_existing=True)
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


basis=Matrix(((0,0,1),(0,1,0),(-1,0,0)))
guitar.data.transform((basis*.0118).to_4x4()@Matrix.Translation((-1,0,0)))
hat.data.transform(Matrix.LocRotScale(V((.011,-.018,1.754)),Q(),V((.097,.110,.104))))
models['Beanie']=hat
# The blue cotton on the shared atlas averages RGB (108,136,165).
# This multiplier neutralises it to a soft black while retaining the weave.
palette=dict(person='ffffff',shirt='3e3129',hat='ffffff',bench='ffffff',guitar='ffffff',pick='372f36',stubble='443734',shadow='754731')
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
    if k in texsets or k in ('person','shirt'):
        if k in ('person','shirt'):
            color=texture(None,atlas,False)
            if k=='shirt':
                multiply=nodes.new('ShaderNodeMix')
                multiply.location=(-400,230)
                multiply.data_type='RGBA'
                multiply.blend_type='MULTIPLY'
                multiply.inputs[0].default_value=1.
                link(color,multiply.inputs[6])
                multiply.inputs[7].default_value=(*rgb,1.)
                color=multiply.outputs[2]
                shader.inputs['Roughness'].default_value=.86
                shader.inputs['Specular IOR Level'].default_value=.10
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

def finish(o,key,smooth=True):
    m=o.data
    m.materials.clear()
    m.materials.append(mats[key])
    if smooth:
        m.polygons.foreach_set('use_smooth',np.ones(len(m.polygons),bool))
    m.update()
    if m.has_custom_normals and key in ('person','shirt'):
        m.normals_split_custom_set([(0,0,0)]*len(m.loops))
    materials[o]=key
materials={}
finish(bench,'bench',False)
finish(guitar,'guitar',False)
guitar.data.transform(rest.matrix('Guitar_Root'))

# Dual quaternion skinning is used only for the extreme transition from T pose.
# The resulting seated bind is portable to ordinary four-influence glTF skinning.
names=list(s.parent)
num={k:i for i,k in enumerate(names)}
def dq(n):
    q=rest.q[n]
    p=rest.p[n]-q@j[n]
    return np.array([q,.5*np.array(Q((0,*p))@q)])
dq_table=np.array([dq(n) for n in names])
def deform(a,idx,w):
    table=dq_table[idx]
    ref=table[:,0,0,:]
    sign=np.where((table[:,:,0,:]*ref[:,None]).sum(2)<0,-1.,1.)
    blend=np.einsum('ij,ijkl->ikl',sign*w,table)
    blend/=np.maximum(np.linalg.norm(blend[:,0],axis=1)[:,None,None],1e-8)
    q,d=blend[:,0],blend[:,1]
    u=q[:,1:]
    return a+2*(np.cross(u,np.cross(u,a)+q[:,:1]*a)+q[:,:1]*d[:,1:]-d[:,:1]*u+np.cross(u,d[:,1:]))

def bone_map(name,o,p,raw):
    x,y,z=p
    if name in ('Beanie','Hair'):return {'Head':1.}
    side='Left' if x>.004 else 'Right'
    if name=='Shoes':return {side+'Foot':1.}
    if name=='Body' and z>1.55:
        if raw.get(side+'Eye',0)>.6:return {side+'Eye':1.}
        jaw=.28*s.ease((1.602-z)/.031)*s.ease((-y-.07)/.04)
        return {'Head':1.-jaw,'Jaw':jaw}
    result=defaultdict(float)
    for k,w in raw.items():
        if k.startswith('Spine'):
            i=max(0,min(5,next((h-1 for h,t in enumerate(s.spine) if j[t].z>z),5)))
            f=s.sat((z-j[s.spine[i]].z)/(j[s.spine[i+1]].z-j[s.spine[i]].z))
            result[s.spine[i]]+=w*(1-f)
            result[s.spine[i+1]]+=w*f
        elif k in ('Head','Neck') and name in ('Sweatshirt','Shirt'):
            result['Chest']+=w
        elif k=='Neck':
            r=s.ease((z-1.493)/.05)
            result['Neck']+=w*(1-r)
            result['Neck2']+=w*r
        elif k==side+'ForeArm':
            f=s.ease((abs(x)-.42)/.178)
            result[k]+=w*(1-f)
            result[side+'ForearmTwist']+=w*f
        elif k==side+'Hand' and name=='Body':
            digit=min(s.digits[:4],key=lambda d:abs(y-j[k+d+'1'].y))
            f=.68*s.ease((abs(x)-.666)/.063)
            result[k+digit+'0']+=w*f
            result[k]+=w*(1-f)
        elif k.endswith('Shoulder'):
            result[k]+=w*.8
            result[side+'Scapula']+=w*.2
        else:result[k]+=w
    if name=='Body' and .58<x<.710:
        # Keep the twist on the shaft. Blend through the carpal region into
        # the hand with the original knuckle and thumb weights intact.
        chain=('LeftForeArm','LeftForearmTwist','LeftWrist','LeftHand')
        total=sum(result.pop(n,0.) for n in chain)
        turn=s.ease((x-.42)/.178)
        wrist=s.ease((x-.613)/.062)
        palm=s.ease((x-.648)/.046)
        result['LeftForeArm']=total*(1-turn)*(1-wrist)
        result['LeftForearmTwist']=total*turn*(1-wrist)
        result['LeftWrist']=total*wrist*(1-palm)
        result['LeftHand']=total*wrist*palm
    if name=='Sweatshirt':
        hood=s.ease((y-.042)/.084)*s.ease((z-1.315)/.13)*s.ease((.2-abs(x))/.06)
        if hood>0:
            for n in result:result[n]*=1-hood
            result['Hood']+=hood
    return result

skin={}
def bind(o,idx,w):
    skin[o]=(idx,w)
    o.vertex_groups.clear()
    for i in np.unique(idx):
        g=o.vertex_groups.new(name=names[i])
        rows,cols=np.where((idx==i)&(w>1.e-5))
        if len(rows) and np.all(w[rows,cols]==1.):g.add(rows.tolist(),1.,'REPLACE')
        else:
            for r,t in zip(rows,cols):g.add([int(r)],float(w[r,t]),'REPLACE')
def single(o,bone):
    idx=np.zeros((len(o.data.vertices),4),int)
    idx[:,0]=num[bone]
    bind(o,idx,(idx==num[bone]).astype(float) if num[bone] else np.eye(4)[idx[:,0]])
single(bench,'Root')
single(guitar,'Guitar_Root')
def mesh(name,verts,faces,key):
    data=b.data.meshes.new(name)
    data.from_pydata(verts,[],faces)
    o=b.data.objects.new(name,data)
    scene.collection.objects.link(o)
    finish(o,key)
    return o

for name,o in list(models.items()):
    m=o.data
    finish(o,{'Beanie':'hat','Shirt':'shirt'}.get(name,'person'))
    a=coords(m)
    if name=='Body':
        # The two rolled cuffs sit at different positions in the source T pose.
        x=a[:,0]
        left=np.clip((.55-x)/.034,0,1)*np.clip((x-.36)/.09,0,1)
        a[:,1:]=[.032,1.428]+(a[:,1:]-[.032,1.428])*(1-.38*left[:,None])
        # Right cuff lip is at x=-.515 m. Keep the full forearm there and
        # compress only the open end of the skin mesh inside the sleeve.
        right=(x<-.45)&(x>-.505)
        t=np.clip((x[right]+.505)/.025,0,1)
        scale=1-.16*t*t*(3-2*t)
        center=np.array([.056,1.425])
        a[right,1:]=center+(a[right,1:]-center)*scale[:,None]
    if name=='Hair':
        a[:,1]+=.024*np.clip((a[:,2]-1.683)/.048,0,1)*np.clip((-a[:,1]-.02)/.05,0,1)
    idx=np.zeros((len(a),4),int)
    w=np.zeros_like(idx,float)
    group=[g.name[10:] for g in o.vertex_groups]
    for i,v in enumerate(m.vertices):
        weights=bone_map(name,o,a[i],{group[g.group]:g.weight for g in v.groups if g.weight>.00001})
        best=sorted(weights.items(),key=lambda x:-x[1])[:4]
        if not best: best=[('Hips',1.)]
        for k,(bone,value) in enumerate(best):
            idx[i,k]=num[bone]
            w[i,k]=value
    w/=w.sum(axis=1,keepdims=True)
    bnd=deform(a,idx,w)
    if name=='Body':
        blink=deform(a+blink,idx,w)-bnd
        face_source=a.copy()
    if name in ('Pants','Sweatshirt','Shirt') and c.ENABLE_COLLISION_CORRECTION:
        x,y,z=bnd.T
        if name=='Sweatshirt':
            y-=.0038*np.exp(-((x-.15)/.075)**2-((z-.945)/.066)**2)*np.clip((-y-.17)/.09,0,1)
        if name=='Pants':
            y+=.087*np.exp(-((x/.09)**2))*np.clip((-y-.18)/.12,0,1)
        seat=(abs(x)<.41)&(y>-.254)&(y<.149)&(z>.29)
        z[seat]=.464+np.logaddexp(0.,(z[seat]-.464)/.004)*.004
    if c.ENABLE_COLLISION_CORRECTION and name in ('Pants','Sweatshirt'):
        # The cloth is compressed against the instrument here. Keep the centre
        # of each patch stationary, fall off smoothly towards free fabric.
        centres=([(-.105,-.289,.61),(.139,-.423,.567)] if name=='Pants' else [(.149,-.314,.941)])
        radius=np.minimum.reduce([np.linalg.norm(bnd-p,axis=1) for p in centres])
        for i in np.flatnonzero(radius<.098):
            hold=s.ease((.098-radius[i])/.052)
            w[i]*=1-hold
            idx[i,-1]=num['Root']
            w[i,-1]=hold
            w[i]/=w[i].sum()
    if name=='Body':
        # Relax the web between thumb and index, where four-way skinning of
        # the very flat source hand leaves a protruding tip after opposition.
        pairs=np.array([e.vertices[:] for e in m.edges])
        pairs=np.concatenate((pairs,pairs[:,::-1]))
        count=np.maximum(1,np.bincount(pairs[:,0],minlength=len(a)))
        group_weights=lambda fragment:sum(w[:,k]*np.isin(idx[:,k],[i for n,i in num.items() if n.startswith(fragment)]) for k in range(4))
        web=np.clip(group_weights('LeftHandThumb1')*6,0,1)*np.clip(group_weights('LeftHandIndex')*6,0,1)
        # Smooth only the webbing and bend creases of the left hand. Keep
        # the distal pads and the wrist untouched by this correction.
        edge=rest.p['LeftHandIndex1'].lerp(rest.p['LeftHandThumb2'],.5)
        alpha=np.exp(-np.sum(((bnd-np.array(edge))/.038)**2,axis=1))
        first=sum(group_weights('LeftHand'+d+'1') for d in s.digits[:-1])
        crease=group_weights('LeftHandPinky2')
        # The ring and little fingers share a deeper fold when the little
        # finger is planted and the ring finger lifts away from the strings.
        between=group_weights('LeftHandRing1')+group_weights('LeftHandPinky1')
        weight=np.maximum(.58*alpha*np.maximum(web,.37),
                          np.minimum(.66,.53*first+.12*between+.34*crease))[:,None]
        # Blend the webbing over the first centimetre of each gap, even
        # on vertices which the source weighted entirely to the palm.
        webs=[]
        for d in s.digits[:-1]:
            knuckle='LeftHand'+d
            webs.append(rest.p[knuckle+'1'].lerp(rest.p[knuckle+'2'],.43))
        falls=[]
        for u,v in zip(webs,webs[1:]):
            midpoint=np.array(u.lerp(v,.5))
            falls.append(np.exp(-np.sum(((bnd-midpoint)/.012)**2,axis=1)))
        folds=np.maximum.reduce(falls)[:,None]
        for it in range(11):
            if it==6:weight=folds*.64
            total=np.stack([np.bincount(pairs[:,0],weights=bnd[pairs[:,1],k],minlength=len(a)) for k in range(3)],axis=1)
            bnd+=weight*(total/count[:,None]-bnd)
        # Sparse corrective sculpt from the approved third-fret pose.
        with np.load(folder/'compact_grip.npz') as grip:
            bnd[grip['indices']]+=grip['delta']@np.array(rest.q['Guitar_Root'].to_matrix()).T
        rest.compact_grip(.532)
    if name=='Shoes':
        for mask in (bnd[:,0]>0,bnd[:,0]<0):
            bnd[mask,2]-=bnd[mask,2].min()
    put(m,bnd)
    bind(o,idx,w)
    print(name,len(a),'bounds',bnd.min(0).round(3),bnd.max(0).round(3))
    if name=='Body':
        o.shape_key_add(name='Basis')
        blink_key=o.shape_key_add(name='Blink')
        blink_key.value=0.
        blink_key.data.foreach_set('co',np.ascontiguousarray(bnd+blink,'f').ravel())

    if name=='Sweatshirt':
        # Inflate the free front panels only. Leave the left support patch still.
        o.shape_key_add(name='Basis')
        breath_key=o.shape_key_add(name='Rib expansion')
        breath_key.value=0.
        x,y,z=bnd.T
        weight=np.exp(-((z-.94)/.114)**2)*np.clip((-y-.09)/.132,0,1)*np.clip((.184-abs(x))/.06,0,1)
        weight*=np.clip((.135-x)/.088,0,1)
        expansion=weight[:,None]*np.column_stack([.015*x,np.full(len(x),-.0038),np.full(len(x),.0014)])
        breath_key.data.foreach_set('co',np.ascontiguousarray(bnd+expansion,'f').ravel())

def pick_mesh():
    # Local +y points into the strings. Subdivide corners twice.
    profile=[(0.,0.),(.013,-.024),(.011,-.028),(-.011,-.028),(-.013,-.024)]
    for _ in range(3):
        a=np.array(profile)
        profile=[v for p,t in zip(a,np.roll(a,-1,axis=0)) for v in (.79*p+.21*t,.21*p+.79*t)]
    n=len(profile)
    top=max(p[1] for p in profile)
    verts=[tuple(rest.matrix('Guitar_Pick')@V((x,y-top,z))) for z in (-.00062,.00062) for x,y in profile]
    faces=[tuple(range(n)),tuple(reversed(range(n,n*2)))]
    for i in range(n):
        k=(i+1)%n
        faces.append((k,i,i+n,k+n))
    o=mesh('Tortoise • 1.24 mm',verts,faces,'pick')
    single(o,'Guitar_Pick')
    return o
pick=pick_mesh()

def fit_hat():
    # Build a radial clearance field in the head frame. Project only the inner
    # rim and its immediate neighbours. The face and hair stay unmodified.
    inv=rest.skin('Head').inverted()
    def in_head(o):
        return np.array([inv@v.co for v in o.data.vertices])
    cap=models['Beanie']
    hat_xyz=in_head(cap)
    centre=np.array([.011,-.016])
    d=hat_xyz[:,:2]-centre
    radius=np.linalg.norm(d,axis=1)
    unit=d/radius[:,None]
    radial=np.zeros(len(d))
    for k in ('Hair','Body'):
        o=models[k]
        head=in_head(o)
        field=BVHTree.FromPolygons(head,[p.vertices[:] for p in o.data.polygons])
        for i in np.flatnonzero((hat_xyz[:,2]<1.821)&(radius>.056)):
            a=unit[i]
            direction=V((-a[0],-a[1],0))
            for z in (-.0022,0.,.0022):
                start=V((*centre,hat_xyz[i,2]+z))-direction*.153
                p,_,_,length=field.ray_cast(start,direction,.15)
                if p is not None:radial[i]=max(radial[i],.153-length+.0024)
    offset=np.maximum(0,radial-radius)
    edges=np.array([e.vertices[:] for e in cap.data.edges])
    edges=np.concatenate([edges,edges[:,::-1]])
    count=np.bincount(edges[:,0],minlength=len(d))
    for _ in range(6):
        influence=np.bincount(edges[:,0],weights=offset[edges[:,1]],minlength=len(d))
        offset=np.maximum(offset,.89*influence/np.maximum(count,1))
    print('Knit adjustment',round(offset.max()*1000,2),'mm')
    hat_xyz[:,:2]+=unit*offset[:,None]
    put(cap.data,[rest.skin('Head')@V(v) for v in hat_xyz])
    def tree(o):
        return BVHTree.FromPolygons(coords(o.data),[f.vertices[:] for f in o.data.polygons])
    t=tree(cap)
    for k in ('Hair','Body'):
        print('Hat intersections',k,len(t.overlap(tree(models[k]))))
if c.ENABLE_COLLISION_CORRECTION:
    fit_hat()
    shoe_points=coords(models['Shoes'].data)
    s.sole=[V(v)-rest.p['RightFoot'] for v in shoe_points if v[0]<0 and v[2]<.018]

# Follow the original atlas's beard area. Individual short, tapered fibres
# break up highlights over the existing moustache and chin texture.
rng=np.random.default_rng(c.SEED)
body=models['Body']
src=face_source
body.data.calc_loop_triangles()
verts,faces=[],[]
for t in body.data.loop_triangles:
    tri=src[list(t.vertices)]
    x,y,z=tri.mean(axis=0)
    x=abs(x-.012)
    jaw=1.583+.040*s.sat(x/.065)
    sideburn=x>.055 and y<-.036 and z<1.663
    lip=(1.599<z<1.61 and x<.026 and y<-.109)
    if not (1.552<z and y<-.016 and (sideburn or lip or z<jaw)):
        continue
    if y>-.063 and x<.035 or (1.578<z<1.603 and x<.027):continue
    a,b0,d=map(V,tri)
    cross=(b0-a).cross(d-a)
    n=cross.normalized()
    if n.y>.2 or n.z>.6:continue
    density=320000 if x<.03 or sideburn else 170000
    for _ in range(rng.poisson(.5*cross.length*density)):
        u,v=map(float,rng.random(2))
        if u+v>1:u,v=1-u,1-v
        start=a+u*(b0-a)+v*(d-a)
        edge=V((1,.2,0)).cross(n)
        tangent=n.cross(edge).normalized()
        direction=(n*.72+V((rng.uniform(-.35,.35),0,-.8))).normalized()
        tip=start+direction*rng.uniform(.00048,.00155)
        i=len(verts)
        for p in (start+tangent*.00011,start-tangent*.00011,tip):
            verts.append(tuple(rest.point('Head',p)))
        faces.append((i,i+1,i+2))
if faces:
    beard=mesh('Jaw • short fibres',verts,faces,'stubble')
    single(beard,'Head')
# Cord paths attached to the hood seam. Tips lag the chest independently.
for side,mult in zip(s.sides,(1,-1)):
    path=[]
    for i in range(19):
        u=i/18
        p=V((.009+mult*(.065+.017*sin(pi*u)-.007*u),-.077-.085*s.ease(u*1.52),1.481-u*(.234+.022*mult)))
        path.append(rest.point('Chest',p))
    verts,faces=[],[]
    for i,p in enumerate(path):
        for k in range(8):
            ang=2*pi*k/8
            radius=.0024 if i<17 else .003
            verts.append(tuple(p+V((cos(ang)*radius,sin(ang)*radius,0))))
            if i:
                a=(i-1)*8+k
                b1=(i-1)*8+(k+1)%8
                faces.append((a,a+8,b1+8,b1))
    cord=mesh(side+' drawcord',verts,faces,'pick')
    idx=np.zeros((len(verts),4),int)
    idx[:,0]=num['Chest']
    idx[:,1]=num[side+'Cord']
    w=np.zeros_like(idx,float)
    w[:,1]=np.repeat(np.linspace(0,1,len(path))**1.25,8)
    w[:,0]=1-w[:,1]
    bind(cord,idx,w)

# Sample the actual seat, neck and instrument instead of treating them as boxes.
def nearest_pairs():
    m=guitar.data
    surface=BVHTree.FromPolygons(coords(m),[f.vertices[:] for f in m.polygons])
    contact={}
    for label,name,mask in (
            ('Thigh','Pants',lambda x,y,z:x>.07),
            ('Chest','Sweatshirt',lambda x,y,z:(z>.78)&(x>-.12)&(x<.18)),
            ('Forearm','Body',lambda x,y,z:(x<-.061)&(z<.96))):
        pts=coords(models[name].data)
        distance,q,v=min(((r[3],r[0],p) for p in pts[mask(*pts.T)] if (r:=surface.find_nearest(p))[0] is not None),key=lambda pair:pair[0])
        contact[label]=rest.matrix('Guitar_Root').inverted()@q
        print('Support',label,round(distance*1000,2),'mm')
    return contact
contacts=nearest_pairs()
def checks():
    def tree(o):
        return BVHTree.FromPolygons(coords(o.data),[f.vertices[:] for f in o.data.polygons])
    t=tree(guitar)
    for name in ('Pants','Body','Sweatshirt','Shirt'):
        o=models[name]
        cross=t.overlap(tree(o))
        if cross:
            v=np.array([o.data.polygons[k].center for n,k in cross])
            print('CLIP',name,len(cross),v.min(0).round(3),v.max(0).round(3))
    for n in ('Pants','Body','Sweatshirt'):
        pts=coords(models[n].data)
        for side in (1,-1):
            area=pts[(pts[:,0]*side>.0)&(pts[:,1]<-.21)]
            if side<0 and n=='Body':area=area[area[:,0]<-.05]
            dist,a=min((t.find_nearest(p)[-1],ix) for ix,p in enumerate(area))
            print(n,side,round(dist*1000,1),area[a].round(3))
    for side in s.sides:
        a,b,d=[side+n for n in ('Arm','ForeArm','Hand')]
        x,y,z=[rest.p[k] for k in (a,b,d)]
        print(side,'elbow',np.array(y).round(3),'wrist',np.array(z).round(3),'angle',round((z-y).angle(rest.q[d]@(s.j[d+'Middle1']-s.j[d]))*57.296))
checks()


def archive(poses,blinks,breaths=(0.,),live=None):
    dest=out/('bind_check.npz' if quick else 'mike.npz')
    result=dict(names=names,poses=np.asarray(poses,'f'),blink=np.asarray(blinks,'f'),bpm=c.BPM,step=c.STEP,fps=c.FPS)
    result['breath']=np.asarray(breaths,'f')
    if live is not None:
        result['live']=live
        result['pause']=perf.pause
    for o,key in materials.items():
        m=o.data
        m.calc_loop_triangles()
        a=coords(m)
        normal=np.empty_like(a)
        m.vertices.foreach_get('normal',normal.ravel())
        index=np.empty(len(m.loops),'i')
        m.loops.foreach_get('vertex_index',index)
        uv=np.zeros((len(index),2),'f')
        if m.uv_layers:
            m.uv_layers.active.data.foreach_get('uv',uv.ravel())
            uv[:,1]=1-uv[:,1]
        ids,w=skin[o]
        v=np.column_stack((a[index],normal[index],uv,ids[index],w[index])).astype('f')
        tri=np.empty(3*len(m.loop_triangles),'i')
        m.loop_triangles.foreach_get('loops',tri)
        keyname=o.name
        result['v'+keyname]=v
        result['t'+keyname]=tri.astype('uint32')
        result['k'+keyname]=key
        if keyname=='Sweatshirt':result['hoodie']=expansion[index].astype('f')
        if keyname=='Body':result['eyelids']=blink[index].astype('f')
    result['objects']=[o.name for o in materials]
    for k,color in palette.items():result['c'+k]=np.array(list(bytes.fromhex(color)))/255
    if quick:np.savez(dest,**result)
    else:np.savez_compressed(dest,**result)
if quick:
    archive([np.tile(np.eye(4),(len(names),1,1))],[0])


if quick:
    sys.exit(0)

scene.render.fps=c.FPS
data=b.data.armatures.new('Mike • seated bind')
rig=b.data.objects.new('Doomer',data)
scene.collection.objects.link(rig)
b.context.view_layer.objects.active=rig
rig.select_set(True)
data.display_type='STICK'
rig.show_in_front=True
b.ops.object.mode_set(mode='EDIT')
def tail(n):
    if n=='Guitar_Root':return rest.g((.607,0,0))
    if n=='Guitar_Pick':return rest.g((.023,-.053,0))
    if n.endswith('Eye'):return rest.p[n]+rest.q[n]@V((0,-.04,0))
    if n.endswith('ToeBase'):return rest.point(n,j[n.replace('Base','_End')])
    if n.endswith('Wrist'):return rest.p[n]+rest.q[n]@V((.018 if n.startswith('Left') else -.018,0,0))
    if n=='Head':return rest.point(n,j['HeadTop_End'])
    if n=='Jaw':return rest.p[n]+V((0,-.066,-.03))
    if n.endswith('Cord'):return rest.p[n]+V((0,-.061,-.19))
    if n.endswith('ForearmTwist'):return rest.p[n.replace('ForearmTwist','Wrist')]
    if n.endswith('Hand'):return rest.p[n+'Middle1']
    if n.startswith('LeftHand') and n.endswith('3') and 'Thumb' not in n:
        return rest.g(s.grip[s.digits.index(n[8:-1])][3]+V((.532,0,0)))
    if 'Hand' in n and n.endswith('3'):return rest.point(n,j[n[:-1]+'4'])
    if n=='Root':return V((0,-.26,0))
    if n=='Chest':return rest.p['Neck']
    for child in names:
        if s.parent[child]==n and not child.endswith('Twist'):
            return rest.p[child]
    return rest.p[n]+V((0,0,.06))

for name in names:
    bone=data.edit_bones.new(name)
    bone.head=rest.p[name]
    bone.tail=tail(name)
    if s.parent[name]:bone.parent=data.edit_bones[s.parent[name]]
    if name in ('LeftForeArm','LeftForearmTwist','LeftWrist','LeftHand'):
        bone.align_roll(rest.q[name]@V((0,0,1)))
    if bone.length<.0005:raise ValueError(name)
b.ops.object.mode_set(mode='OBJECT')
for o in materials:
    mod=o.modifiers.new('Seated bind','ARMATURE')
    mod.object=rig
    o.parent=rig

controls=b.data.collections.new('Controls • IK and contacts')
scene.collection.children.link(controls)
controls.hide_render=True
def marker(n,m,shape='SPHERE',size=.019,par=None):
    e=b.data.objects.new(n,None)
    controls.objects.link(e)
    e.empty_display_type=shape
    e.empty_display_size=size
    e.show_in_front=True
    if par:e.parent=par
    e.matrix_basis=m
    return e
def slider(con,key):
    rig[key]=0.
    rig.id_properties_ui(key).update(min=0.,max=1.,description='0 baked FK / 1 live target')
    d=con.driver_add('influence').driver
    d.type='AVERAGE'
    var=d.variables.new()
    var.type='SINGLE_PROP'
    var.targets[0].id=rig
    var.targets[0].data_path='["'+key+'"]'

def limit(pb,angles):
    con=pb.constraints.new('LIMIT_ROTATION')
    con.owner_space='LOCAL'
    for axis,ang in zip('xyz',angles):
        setattr(con,'use_limit_'+axis,True)
        setattr(con,'min_'+axis,-radians(ang))
        setattr(con,'max_'+axis,radians(ang))
    return con
pb=rig.pose.bones
for n in names:
    pb[n].rotation_mode='QUATERNION'
    if 'Hand' in n and n[-1].isdigit():
        limit(pb[n],(100,65,100))
        data.bones[n].color.palette='THEME04'
    if n=='LeftWrist':limit(pb[n],(28,32,24))
    if n=='RightWrist':limit(pb[n],(72,85,72))
    if n in ('Neck','Neck2','Head'):limit(pb[n],(47,64,47))
gctrl=marker('Guitar_Root',rest.matrix('Guitar_Root'),'ARROWS',.12)
tracks={'Neck_Target':V((.532,-.026,0)),'Strumming_Target':V((.023,-.029,0)),
        'Bridge':V((-.041,-.027,0)),**{k+'_Contact':v for k,v in contacts.items()}}
points={k:marker('Guitar_'+k,Matrix.Translation(v),'SPHERE',.009,gctrl) for k,v in tracks.items()}
pc=marker('Guitar_Pick',Matrix.Translation(tracks['Strumming_Target']),'CUBE',.009,gctrl)
handgaze=marker('Gaze_Hand',Matrix.Translation((0,0,0)),'CIRCLE',.045,points['Neck_Target'])
gaze=marker('Gaze',Matrix.Translation((-.58,-2.61,1.21)),'CIRCLE',.084)
copy=pb['Guitar_Root'].constraints.new('COPY_TRANSFORMS')
copy.mix_mode='REPLACE'
g_offset=marker('Instrument mount',rest.matrix('Guitar_Root').inverted()@data.bones['Guitar_Root'].matrix_local,'PLAIN_AXES',.01,gctrl)
copy.target=g_offset
slider(copy,'Guitar control')
def pole_position(a,h,d):
    axis=(d-a).normalized()
    outward=((h-a)-(h-a).dot(axis)*axis).normalized()
    return h+outward*.26

for side in s.sides:
    eye=pb[side+'Eye'].constraints.new('DAMPED_TRACK')
    eye.target=gaze
    eye.track_axis='TRACK_Y'
    slider(eye,'Follow gaze')
    for section,segments in [('Arm',('Arm','ForeArm','Wrist')),('Leg',('UpLeg','Leg','Foot'))]:
        upper,lower,target=[side+k for k in segments]
        a,h,d=[rest.p[k] for k in (upper,lower,target)]
        point=pole_position(a,h,d)
        slider_name=side+' '+section+' IK'
        location=data.bones[target].matrix_local
        is_arm=section=='Arm'
        goal=marker('IK_'+target,rest.matrix('Guitar_Root').inverted()@location if is_arm else location,
                    'CUBE',.041,gctrl if is_arm else None)
        pole=marker('Pole_'+lower,Matrix.Translation(point),'CONE',.046)
        ik=pb[lower].constraints.new('IK')
        ik.target=goal
        ik.pole_target=pole
        ik.chain_count=2
        ik.use_stretch=False
        pb[upper].ik_stretch=pb[lower].ik_stretch=0.
        direction=(h-a).normalized()
        local_x=data.bones[upper].matrix_local.to_3x3().col[0]
        normal=(d-a).cross(point-a)
        desired=normal.cross(direction).normalized()
        ik.pole_angle=-s.atan2(direction.dot(local_x.cross(desired)),local_x.dot(desired))
        slider(ik,slider_name)
        rot=pb[target].constraints.new('COPY_ROTATION')
        rot.target=goal
        slider(rot,slider_name)
controls.hide_viewport=False
for obj in controls.objects:obj.hide_set(True)
rig.hide_set(True)
b.context.view_layer.update()
for screen in b.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':
            space=area.spaces.active
            space.region_3d.view_location=(0,-.22,.72)
            space.region_3d.view_distance=2.53
            space.region_3d.view_rotation=s.Z(11)@s.X(83)
            space.shading.color_type='TEXTURE'
            space.shading.light='STUDIO'
            space.overlay.show_floor=False
            space.overlay.show_axis_x=space.overlay.show_axis_y=False
            space.overlay.show_cursor=False
            space.clip_start=.005
for key,mat in mats.items():
    tex=next((node for node in mat.node_tree.nodes if node.type=='TEX_IMAGE'),None)
    if tex:mat.node_tree.nodes.active=tex
b.data.orphans_purge(do_recursive=True)
for image in b.data.images:
    if image.source=='FILE' and image.users and not image.packed_file:image.pack()
def save(name):
    b.ops.wm.save_as_mainfile(filepath=str(out/(name+'.blend')),compress=False)
if '--animation-only' not in sys.argv:
    for o in (guitar,bench,pick):
        o.hide_set(True)
        o.hide_render=True
    rig.hide_set(False)
    save('doomer_rig')
    for o in (guitar,bench,pick):
        o.hide_set(False)
        o.hide_render=False
    rig.hide_set(True)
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
scene.camera=view('Player angle',(1.72,-4.58,1.37),(-.003,-.117,.742),84)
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
scene.view_settings.exposure=-.25

if '--animation-only' not in sys.argv:save('doomer_guitar_scene')


import motion
from math import ceil
perf=motion.Performance()
print('Gaze',perf.gaze,'Pause',perf.pause)
frame_count=round(motion.DURATION*c.FPS)
scene.frame_start=1
scene.frame_end=frame_count
times=list(range(0,frame_count,c.STEP))+[frame_count]
inv=[rest.matrix(n).inverted() for n in names]
poses=[]
morphs=[]
gazes=[]
breaths=[]
played={}
picks=[]
left_goals=[]
left_poles=[]
wrist_mount=rest.matrix('LeftWrist').inverted()@data.bones['LeftWrist'].matrix_local
rig.hide_set(False)
for frame in times:
    p=perf.pose(frame/c.FPS)
    poses.append([p.matrix(n)@m for n,m in zip(names,inv)])
    morphs.append(p.blink)
    breaths.append(p.breath)
    if perf.pause-.33<frame/c.FPS<perf.pause+1.64*motion.SECONDS:
        q=perf.pose(frame/c.FPS,live=True)
        played[len(poses)-1]=[q.matrix(n)@m for n,m in zip(names,inv)]
    gazes.append(rest.matrix('Guitar_Root').inverted()@p.target)
    picks.append(rest.matrix('Guitar_Root').inverted()@p.matrix('Guitar_Pick'))
    left_goals.append(p.matrix('Guitar_Root').inverted()@p.matrix('LeftWrist')@wrist_mount)
    left_poles.append(pole_position(*(p.p[n] for n in ('LeftArm','LeftForeArm','LeftWrist'))))
poses=np.asarray(poses,'f')
assert np.max(np.abs(poses[0]-poses[-1]))<1e-5
assert np.isfinite(poses).all()
def collision_report():
    m=guitar.data
    surface=BVHTree.FromPolygons(coords(m),[f.vertices[:] for f in m.polygons])
    for n in ('Body','Sweatshirt','Shirt','Pants'):
        o=models[n]
        a=coords(o.data)
        ids,w=skin[o]
        sel=np.where((a[:,2]>.45)&(a[:,2]<1.19)&(a[:,1]<-.132))[0]
        polygons=[list(f.vertices) for f in o.data.polygons if f.center.z<1.17 and f.center.z>.45 and f.center.y<-.15]
        base=a.copy()
        hom=np.column_stack([a[sel],np.ones(len(sel))])
        samples=[]
        for i in range(0,len(times),4):
            base[sel]=np.einsum('ijkl,ij,il->ik',poses[i,ids[sel],:3],w[sel],hom)
            if n=='Sweatshirt':base[sel]+=expansion[sel]*breaths[i]
            tree=BVHTree.FromPolygons(base,polygons)
            pairs=surface.overlap(tree)
            if pairs:
                pts=np.array([base[polygons[k]].mean(0) for h,k in pairs])
                samples.append((times[i]/c.FPS,len(pairs),pts.min(0),pts.max(0)))
        print(n,'contacts',len(samples),'/',len(times[::4]))
        if samples:
            print('extent',np.min([v[2] for v in samples],axis=0),np.max([v[3] for v in samples],axis=0))
            for t,k,x,y in sorted(samples,key=lambda v:-v[1])[:3]:print(' ',round(t,3),k,x.round(4),y.round(4))
if '--check' in sys.argv:
    collision_report()
live=poses.copy()
for i,pose in played.items():live[i]=pose
archive(poses,morphs,breaths,live)
if '--test' in sys.argv:sys.exit(0)

# Transfer global joint transforms to parent-relative channels of the seated bind.
# At rest every matrix_basis is the identity. A fresh channelbag per data block
# keeps the high-density bake independent from Blender's auto-key preferences.
def bag(owner,name):
    action=b.data.actions.new(name)
    slot=action.slots.new(owner.id_type,owner.name)
    owner.animation_data_create()
    owner.animation_data.action=action
    owner.animation_data.action_slot=slot
    strip=action.layers.new('Performance').strips.new(type='KEYFRAME')
    return strip.channelbag(slot,ensure=True)
def write(group,path,cols):
    for k,column in enumerate(np.array(cols).T):
        if np.max(np.abs(column))<1e-6:continue
        fc=group.fcurves.new(data_path=path,index=k)
        fc.keyframe_points.add(len(times))
        fc.keyframe_points.foreach_set('co',np.column_stack([np.asarray(times)+1,column]).astype('f').ravel())
        fc.keyframe_points.foreach_set('interpolation',np.full(len(times),b.types.Keyframe.bl_rna.properties['interpolation'].enum_items['LINEAR'].value,'i'))
        fc.update()
def rotations(group,path,quats):
    q=np.array(quats)
    for i in range(1,len(q)):
        if q[i-1].dot(q[i])<0:q[i]*=-1
    if np.max(abs(q[:,1:]))>1e-5:write(group,path,q)
action=bag(rig,'Courtyard • six')
for i,name in enumerate(names):
    bindpose=data.bones[name].matrix_local
    inverse=bindpose.inverted()
    par=s.parent[name]
    if par is not None:
        idx=num[par]
        rel=[inverse@Matrix(a[idx]).inverted()@Matrix(a[i])@bindpose for a in poses]
    else:rel=[inverse@Matrix(a[i])@bindpose for a in poses]
    base='pose.bones["'+name+'"].'
    loc=np.array([x.translation for x in rel])
    if np.max(abs(loc))>1.e-5:write(action,base+'location',loc)
    rotations(action,base+'rotation_quaternion',[x.to_quaternion() for x in rel])
write(bag(models['Sweatshirt'].data.shape_keys,'Inhale'),'key_blocks["Rib expansion"].value',np.array(breaths)[:,None])
write(bag(body.data.shape_keys,'Heavy eyelids'),'key_blocks["Blink"].value',np.array(morphs)[:,None])
write(bag(points['Neck_Target'],'Fretting'),'location',gazes)
# Match the manipulators to FK throughout the clip. This also lets a small
# adjustment of Guitar_Root move the wrist in instrument space with IK enabled.
left_goal=b.data.objects['IK_LeftWrist']
left_goal.rotation_mode='QUATERNION'
wrist_keys=bag(left_goal,'Left wrist • neck space')
write(wrist_keys,'location',[v.translation for v in left_goals])
rotations(wrist_keys,'rotation_quaternion',[v.to_quaternion() for v in left_goals])
write(bag(b.data.objects['Pole_LeftForeArm'],'Elbow path'),'location',left_poles)
group=bag(pc,'Pick')
pc.rotation_mode='QUATERNION'
write(group,'location',[v.translation for v in picks])
rotations(group,'rotation_quaternion',[v.to_quaternion() for v in picks])
for t,key in perf.gaze:
    scene.timeline_markers.new('Gaze • '+key,frame=round(t*c.FPS)+1)
scene.timeline_markers.new('Breath',frame=round(perf.pause*c.FPS)+1)
scene.frame_set(1)
rig.hide_set(True)
save('doomer_guitar_animated')
if '--no-glb' not in sys.argv:
    rig.hide_set(False)
    b.ops.object.select_all(action='DESELECT')
    for o in (rig,*materials):o.select_set(True)
    b.context.view_layer.objects.active=rig
    scene.frame_end=frame_count+1
    b.ops.export_scene.gltf(filepath=str(out/'doomer_guitar.glb'),export_format='GLB',use_selection=True,
        export_animations=True,export_frame_range=True,export_frame_step=c.STEP,export_animation_mode='SCENE',
        export_anim_slide_to_zero=True,export_anim_scene_split_object=False,export_morph=True,export_morph_normal=False,
        export_skins=True,export_def_bones=False,export_image_format='AUTO',export_yup=True)

    # glTF has no Blender Hue/Saturation shader. Preserve the knit colour
    # multiplier in the PBR material without re-encoding the packed textures.
    import struct,json
    path=out/'doomer_guitar.glb'
    raw=path.read_bytes()
    size=struct.unpack_from('<I',raw,12)[0]
    doc=json.loads(raw[20:20+size])
    for material in doc['materials']:
        if material['name']=='hat':
            material['pbrMetallicRoughness']['baseColorFactor']=[.29,.29,.29,1.]
    doc['animations'][0]['name']='Courtyard'
    header=json.dumps(doc,separators=(',',':')).encode('utf-8')
    header+=b' '*(-len(header)%4)
    content=raw[20+size:]
    path.write_bytes(struct.pack('<4sIII4s',b'glTF',2,20+len(header)+len(content),len(header),b'JSON')+header+content)

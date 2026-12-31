"""Run in Blender background mode from the repository root, with both archives extracted."""
import bpy as b, pathlib
from mathutils import Vector,Matrix
root=pathlib.Path.cwd()
from math import radians
b.ops.wm.read_factory_settings(use_empty=True)
sc=b.context.scene
def add(f):
 with b.data.libraries.load(str(f),link=False) as (src,dst): dst.objects=src.objects
 for o in dst.objects:sc.collection.objects.link(o)
 b.context.view_layer.update()
 return dst.objects
body=add(next((root/'assets/bass').glob('scarlet*/source/4.blend')))[0]
body.data.transform(body.matrix_world)
body.matrix_world=Matrix.Identity(4)
def blend(x):
 x=min(1,max(0,x))
 return x*x*(3-2*x)
import numpy as np
# Collect whole connected locks before bending the arms. Splitting on a
# Y threshold stretches the tips that curl back around the waist.
from collections import defaultdict
adjacency=defaultdict(set)
points=[tuple(round(x,5) for x in v.co) for v in body.data.vertices]
for edge in body.data.edges:
 u,v=(points[i] for i in edge.vertices)
 adjacency[u].add(v)
 adjacency[v].add(u)
locks={p for p in points if p[1]>.117 and p[2]>.54}
stack=list(locks)
while stack:
 for p in adjacency[stack.pop()]:
  if p not in locks:
   locks.add(p)
   stack.append(p)
print('back hair',len(locks))
weights=[]
for vert in body.data.vertices:
 p=vert.co.copy()
 x,y,z=p
 s=1 if x>0 else -1
 a=abs(x)
 # Two influences per vertex, with accessory motion on trailing hair and skirt.
 side=int(x>0)
 hair=points[vert.index] in locks
 if hair:
  pair=(3,4+side,blend((.87-z)/.22))
 elif z>.77:
  pair=(2,3,blend((z-.785)/.055))
 elif z>.52:
  pair=(1,2,blend((z-.54)/.15))
 elif z>.454 and (a>.111 or y<-.05 or y>.085):
  pair=(1,6,blend((.53-z)/.07))
 elif z>.40:
  pair=(1,7+2*side,blend((.5-z)/.08))
 elif z>.17:
  pair=(7+2*side,8+2*side,blend((.30-z)/.08))
 else:
  pair=(8+2*side,0,blend((.145-z)/.064))
 finger=length=0.
 if not hair and a>.076 and .715<z<.848 and y<.084:
  base=Vector((s*.092,.033,.787))
  el=Vector((s*.165,-.034,.65)) if s<0 else Vector((.154,-.01,.636))
  palm=Vector((-.048,-.177,.558)) if s<0 else Vector((.206,-.138,.690))
  axis=Vector((s,0,0))
  rot=axis.rotation_difference((el-base).normalized())
  fore=axis.rotation_difference((palm-el).normalized())
  upper=base+rot@(p-base)
  low=el+fore@(p-Vector((s*.235,.033,.784)))
  if s>0:
   wrist=Vector((.212,-.097,.614))
   fore=axis.rotation_difference((wrist-el).normalized())
   low=el+fore@(p-Vector((s*.235,.033,.784)))
   hand=Vector((.212-(y-.027),-.099-(z-.784)-.044*blend((a-.312)/.057),.614+(a-.315)))
  else:
   wrist=Vector((-.093,-.145,.608))
   fore=axis.rotation_difference((wrist-el).normalized())
   low=el+fore@(p-Vector((s*.235,.033,.784)))
   hand=wrist+Vector((.54*(a-.315)-.84*(y-.025),-(z-.784),-.84*(a-.315)-.54*(y-.025)))
  low=low.lerp(hand,blend((a-.294)/.043))
  result=upper.lerp(low,blend((a-.203)/.065))
  j=12+side*3
  if a<.17: pair=(2,j,blend((a-.076)/.052)*blend((.084-y)/.016))
  elif a<.293: pair=(j,j+1,blend((a-.203)/.065))
  else: pair=(j+1,j+2,blend((a-.306)/.032))
  if a>.345:
   finger=1 if z<.776 and y<.008 else 2+int(np.searchsorted([.017,.033,.049],y))
   length=blend((a-.345)/.035) if finger==1 else blend((a-.365)/(.041 if finger==5 else .051))
  vert.co=p.lerp(result,blend((a-.076)/.052)*blend((.084-y)/.016))
 if z<.52:
  vert.co.x+=s*.006*blend((.52-z)/.43)
 weights.append((*pair,finger,length))
body.data.update()
b.ops.import_scene.fbx(filepath=str(next((root/'assets/bass').glob('draft*/source/*.fbx'))))
bass=[o for o in b.context.selected_objects if o.type=='MESH']
M=Matrix.Translation((.056,-.103,.606))@Matrix.Rotation(radians(63),4,'Y')@Matrix.Scale(6.4,4)
for o in bass:
 mat=o.matrix_world.copy()
 o.parent=None
 o.matrix_world=M@mat

rows=[]
for o in [body]+bass:
 mesh=o.data
 mesh.calc_loop_triangles()
 mat=o.matrix_world
 norm=mat.to_3x3().inverted().transposed()
 uv=mesh.uv_layers.active
 marker=0
 if o!=body:
  bounds=np.array([mat@Vector(c) for c in o.bound_box])
  if np.ptp(bounds[:,0])>.43 and np.ptp(bounds[:,1])<.009:
   bounds=np.array([mat@v.co for v in mesh.vertices])
   marker=-1-int(round((.524-bounds[:,2].min())/.009))
   print('string',o.name,marker)
 for tri in mesh.loop_triangles:
  material=mesh.materials[tri.material_index]
  rgb=tuple(material.diffuse_color[:3]) if o!=body else (-1.,0.,0.)
  for idx in tri.loops:
   loop=mesh.loops[idx]
   k=loop.vertex_index
   pt=mat@mesh.vertices[k].co
   normal=(norm@loop.normal).normalized()
   tex=tuple(uv.data[idx].uv) if o==body else (0.,0.)
   skin=weights[k] if o==body else (11,11,0.,marker,0.)
   rows.append((*pt,*normal,*tex,*skin,*rgb))
vertices,indices=np.unique(np.array(rows,'f'),axis=0,return_inverse=True)
print(vertices.shape,len(rows))
# Locate the two separate iris meshes by their bind-space bounds.
for sign in (-1,1):
 mask=(vertices[:,9]==3)&(abs(vertices[:,1]+.0291)<.00091)&(abs(vertices[:,0]*sign-.0293)<.009)
 mask&=abs(vertices[:,2]-.9045)<.0097
 vertices[mask,11]=-6
 print("iris",mask.sum())
texture=np.frombuffer(next((root/'assets/bass').glob('scarlet*/textures/2.png')).read_bytes(),dtype='uint8')
np.savez_compressed(root/'assets/bass/scarlet.npz',vertices=vertices,indices=indices.astype('uint32').ravel(),texture=texture)

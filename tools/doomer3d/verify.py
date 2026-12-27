"""Blender background round-trip check. Run from the project directory."""
from pathlib import Path
import bpy as b, numpy as np
from mathutils import Vector
if not b.app.background:
    raise RuntimeError('Use background Blender')
out=Path(__file__).resolve().parents[2]/'assets/doomer/deliverables'
archive=np.load(out/'mike.npz')
bones=list(archive['names'])
frames=archive['poses']
b.ops.wm.open_mainfile(filepath=str(out/'doomer_guitar_animated.blend'))
sc=b.context.scene
rig=b.data.objects['Doomer']
print('source packed',[(i.name,bool(i.packed_file)) for i in b.data.images if i.source=='FILE'])
assert all(i.packed_file for i in b.data.images if i.source=='FILE' and i.users)
fps=int(archive['fps'])
step=int(archive['step'])
assert len(bones)==len(rig.pose.bones)
assert np.allclose(frames[0],frames[-1],atol=1.e-5)
checks=np.linspace(0,len(frames)-2,8,dtype=int)
poses={}
for i in checks:
 t=int(i)*step
 sc.frame_set(t+1)
 pb=rig.pose.bones
 mats=np.array([pb[n].matrix@pb[n].bone.matrix_local.inverted() for n in bones])
 errs=np.max(np.abs(mats-frames[i]),axis=(1,2))
 print('blend',t,round(float(max(errs)),6),[str(n) for n,e in zip(bones,errs) if e>.001][:10])
 assert max(errs)<1.e-4
 poses[t]={n:np.array(pb[n].head) for n in bones}
b.ops.wm.read_factory_settings(use_empty=True)
sc=b.context.scene
sc.render.fps=fps
b.ops.import_scene.gltf(filepath=str(out/'doomer_guitar.glb'))
rig=next(o for o in b.data.objects if o.type=='ARMATURE')
print('reimport',len(rig.pose.bones),[o.name for o in b.data.objects if o.type=='MESH'])
for t in poses:
 sc.frame_set(t)
 errs={n:np.linalg.norm(np.array(rig.matrix_world@rig.pose.bones[n].head)-p) for n,p in poses[t].items()}
 print('glb',t,round(float(max(errs.values()))*1000,3),'mm',sorted([(round(float(x)*1000,2),str(n)) for n,x in errs.items() if x>.0001],reverse=True)[:5])
 assert max(errs.values())<.0001
print('Animation round trip OK')
b.ops.wm.open_mainfile(filepath=str(out/'doomer_guitar_scene.blend'))
sc=b.context.scene
objs=b.data.objects

o=objs['Doomer']
o.hide_set(False)
for k in list(o.keys()):
 if k.endswith(" IK"):
    o[k]=1.
o.update_tag()
b.context.view_layer.update()
for n in ('LeftArm','LeftForeArm','RightForeArm','LeftLeg','RightLeg','LeftHand','RightHand','LeftFoot','RightFoot'):
 p=o.pose.bones[n]
 assert (p.head-p.bone.head_local).length<1.e-4
 print(n,'rest',np.array(p.bone.head_local).round(3),'ik',np.array(p.head).round(3),'error',round((p.head-p.bone.head_local).length*1000,3))

print('IK rest match OK')

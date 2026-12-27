"""Check all evaluated Blender frames for a wrist flip, bone drift or neck penetration."""
from pathlib import Path
from math import degrees

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

if not bpy.app.background:
    raise RuntimeError("Run as a Blender background job")

folder = Path(__file__).resolve().parents[2] / "assets/doomer/deliverables"
bpy.ops.wm.open_mainfile(filepath=str(folder / "doomer_guitar_animated.blend"))
scene = bpy.context.scene
objects = bpy.data.objects
rig = objects["Doomer"]
bones = rig.pose.bones
body = objects["Body"]
guitar = objects["Vintage electric"]
assert "Bracelet" not in objects
digits = ("Index", "Middle", "Ring", "Pinky")
mask = [p for p in body.data.polygons if p.center.x > .225 and p.center.z < 1.24]
vertex_ids = sorted({i for p in mask for i in p.vertices})
order = {k: i for i, k in enumerate(vertex_ids)}
faces = [[order[i] for i in p.vertices] for p in mask]
surface = BVHTree.FromPolygons(
    [v.co for v in guitar.data.vertices], [p.vertices[:] for p in guitar.data.polygons]
)
# The guitar is fixed during the clip. Exclude its high-poly modifier from
# evaluation for this check only. No changes are saved in the project.
guitar.hide_viewport = True
verts = np.empty((len(body.data.vertices),3), dtype="f")
# Track finger-only triangles with no common vertex. Check for intersections
# between digits at every different grip and throughout slides.
finger_groups = set()
for g in body.vertex_groups:
    if g.name.startswith(tuple("LeftHand"+d for d in digits)):
        finger_groups.add(g.index)
finger_ids = {order[v.index] for v in body.data.vertices if v.index in order
              and any(g.group in finger_groups and g.weight > .32 for g in v.groups)}
finger_faces = [f for f in faces if any(i in finger_ids for i in f)]
shared = list(map(set,finger_faces))
statistics, hits, folds = [], [], []
arm = bones["LeftArm"]
forearm = bones["LeftForeArm"]
palm = bones["LeftHand"]
middle = bones["LeftHandMiddle1"]
target = bones["Guitar_Root"]
rest_lengths = np.array([arm.bone.length, forearm.bone.length,
                         (middle.bone.head_local-palm.bone.head_local).length])
previous = None
for frame in range(scene.frame_start,scene.frame_end+1):
    scene.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    body.evaluated_get(dg).data.vertices.foreach_get("co",verts.ravel())
    hand = BVHTree.FromPolygons(verts[vertex_ids], faces)
    pairs = hand.overlap(surface)
    if pairs:
        hits.append((frame,len(pairs)))
    if frame%4==1:
        fingers = BVHTree.FromPolygons(verts[vertex_ids], finger_faces)
        crossings = sum(i<j and shared[i].isdisjoint(shared[j]) for i,j in fingers.overlap(fingers))
        if crossings:folds.append((frame,crossings))
    along = (target.tail-target.head).normalized()
    roots = [bones["LeftHand"+d+"1"].head for d in digits]
    tips = [bones["LeftHand"+d+"3"].tail for d in digits]
    offsets = [(u-v).dot(along) for u,v in zip(roots,tips)]
    spacing = [(u-v).dot(along) for u,v in zip(tips,tips[1:])]
    lengths = [(forearm.head-arm.head).length, (palm.head-forearm.head).length,
               (middle.head-palm.head).length]
    delta = np.max(np.abs(lengths-rest_lengths))
    axis = middle.head-palm.head
    angle = degrees(axis.angle(palm.head-forearm.head))
    speed = degrees(previous.angle(axis)) if previous is not None else 0.
    previous = axis
    statistics.append([angle,1000*min(offsets),1000*min(spacing),1000*delta,speed])
    if frame%480==0:print("Checked",frame,flush=True)
stats = np.asarray(statistics)
print("Wrist angle range (deg)",stats[:,0].min(),stats[:,0].max())
print("Minimum root lead and tip spacing (mm)",stats[:,1:3].min(axis=0))
print("Max length error (mm), axis step (deg)",stats[:,3:].max(axis=0))
print("Frames intersecting guitar",len(hits),hits[:10])
assert stats[:,0].max()<17
assert stats[:,1:3].min()>0
assert stats[:,3].max()<.05
assert stats[:,4].max()<2
print('Finger contact samples',len(folds),folds[:10])
assert not hits
assert not folds

# A live wrist target must keep its transform relative to the neck when the
# animator adjusts the mount. This changes memory only, never the saved file.
from mathutils import Matrix
mount = objects["Guitar_Root"]
original = mount.matrix_basis.copy()
points = ["LeftWrist", "LeftHand"] + ["LeftHand"+d+"3" for d in (*digits,"Thumb")]
def local_grip():
    inv = target.matrix.inverted()
    return np.array([inv@bones[n].tail for n in points])

errors=[]
for at in (1,200,356,417,538,777,888,1146):
    scene.frame_set(at)
    rest = local_grip()
    rig["Left Arm IK"]=1.
    rig["Guitar control"]=1.
    rig.update_tag()
    bpy.context.view_layer.update()
    errors.append(np.max(np.linalg.norm(local_grip()-rest,axis=1)))
    mount.matrix_basis = Matrix.Translation((.003,-.002,.001))@original@Matrix.Rotation(.018,4,'Y')
    bpy.context.view_layer.update()
    errors.append(np.max(np.linalg.norm(local_grip()-rest,axis=1)))
    mount.matrix_basis=original
    rig["Left Arm IK"]=rig["Guitar control"]=0.
    rig.update_tag()
    bpy.context.view_layer.update()
print("Maximum relative drift after IK and mount adjustment (mm)",1000*max(errors))
assert max(errors)<.0001

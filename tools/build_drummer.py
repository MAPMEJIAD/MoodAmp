"""Run with Blender -b assets/drums/drummer.blend -P tools/build_drummer.py.

Bake a lighter, seated copy of the source scene with two joint influences per
vertex. The full resolution Blender source and packed texture stay editable.
"""
from pathlib import Path
import bpy
import numpy as np

root = Path(__file__).resolve().parents[1] / 'assets' / 'drums'
scene = bpy.context.scene
parts = [o for o in scene.objects if o.type == 'MESH' and o.parent and o.parent.name == 'Drummer']
bpy.ops.object.select_all(action='DESELECT')
for o in parts:
    o.select_set(True)
bpy.context.view_layer.objects.active = parts[0]
bpy.ops.object.join()
player = bpy.context.object
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.remove_doubles(threshold=.00004)
bpy.ops.object.mode_set(mode='OBJECT')
decimate = player.modifiers.new('Stage LOD', 'DECIMATE')
decimate.ratio = .044
bpy.ops.object.modifier_apply(modifier=decimate.name)
for o in scene.objects:
    if o.type == 'CURVE':
        o.data.bevel_resolution = 0


def smooth(x):
    t = np.clip(x, 0, 1)
    return t*t*(3-2*t)


def bind(obj, points):
    x, y, z = points.T
    weights = np.zeros((len(z), 3), 'f')
    if obj is not player:
        joints = {'Stick.R': 6, 'Stick.L': 9, 'CrashCymbal': 10, 'RideCymbal': 11,
                  'CymbalTop': 12, 'BassDrum': 13, 'BassDrum.001': 14, 'Kick': 15,
                  'Cylinder.001': 15, 'Cylinder.002': 15, 'BassPedal': 16}
        weights[:, 0] = joints.get(obj.name, 0)
        if obj.name.startswith('Stick.'):
            z -= .165
        if obj.parent and obj.parent.name == 'Kit • Stool':
            z -= .165*smooth((z-.11)/.49)
            weights[:, 0] = 20  # seat follows the player's root
        return weights

    # Shoulders, elbows and wrists in the posed Blender mesh.
    lateral = abs(x)
    weights[:, :2] = (20, 1)
    weights[:, 2] = smooth((z-.92)/.35)
    neck = z > 1.63
    weights[neck, :2] = (1, 2)
    weights[neck, 2] = smooth((z[neck]-1.63)/.15)
    # Let loose tips move independently of the face and scalp.
    fringe = smooth((lateral-.145)/.085)*smooth((z-1.74)/.09)
    fringe = np.maximum(fringe, smooth((z-2.14)/.10))
    fringe = np.maximum(fringe, smooth((y-1.545)/.116)*smooth((z-1.68)/.15))
    fringe *= smooth(lateral/.085)*smooth((z-1.775)/.06)
    hair = fringe > 0
    weights[hair, 0] = 2
    weights[hair, 1] = np.where(x[hair] < 0, 3, 17)
    weights[hair, 2] = fringe[hair]
    for sign, start, elbow, wrist in [
        (-1, 4, [.463, 1.439, 1.329], [.401, 1.114, 1.561]),
        (1, 7, [.445, 1.445, 1.309], [.314, 1.086, 1.439]),
    ]:
        pos = points * [sign, 1, 1]
        fore = np.array(wrist)-elbow
        f = (pos-elbow) @ fore / (fore @ fore)
        # Keep the hands on their sticks even when they cross the torso in projection.
        forearm = (y < 1.36) & (lateral > .242) & (z > 1.15)
        arm = (x*sign > .18) & (z > 1.12) & ((z < 1.675) | (y < 1.18)) & ((lateral > .206) | forearm)
        weights[arm, :2] = (1, start)
        weights[arm, 2] = smooth((lateral[arm]-.21)/.108)
        bend = arm & (((lateral > .321) & (y < 1.51)) | forearm)
        weights[bend, :2] = (start, start+1)
        weights[bend, 2] = smooth((1.48-y[bend]+.31*(lateral[bend]-.44))/.127)
        hand = arm & (f > .57) & (y < 1.30)
        weights[hand, :2] = (start+1, start+2)
        weights[hand, 2] = smooth((f[hand]-.73)/.25)
    # Lower the seat and hips together, leaving both boots on the floor.
    z -= .165*smooth((z-.22)/.50)
    return weights


def values(items, key, width, dtype='f'):
    out = np.empty((len(items), width), dtype)
    items.foreach_get(key, out.ravel())
    return out


materials = ['pbr_material','Black','Black_Metal','Metal','Gold','White','Mat','Material']
bpy.context.view_layer.update()
graph = bpy.context.evaluated_depsgraph_get()
vertices, faces, base = [], [], 0
for obj in list(scene.objects):
    if obj.type not in {'MESH', 'CURVE'}:
        continue
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    world = np.array(obj.matrix_world)
    p = values(mesh.vertices,'co',3) @ world[:3,:3].T + world[:3,3]
    n = values(mesh.vertices,'normal',3) @ world[:3,:3].T
    if obj.name == 'SnareDrum':
        # Tilt the snare towards the seat so a level stroke clears the near hoop.
        theta = np.radians(-16.)
        c, s = np.cos(theta), np.sin(theta)
        tilt = np.array([[1,0,0],[0,c,-s],[0,s,c]])
        pivot = np.array([.03,.86,1.015])
        p = (p-pivot) @ tilt.T + pivot - [0,0,.048]
        n = n @ tilt.T
    # Move the near instruments with their stands to leave room for the
    # forearm and stick in front of the player. Keep ARMS in sync.
    if obj.parent and obj.parent.name == 'Kit • Snare':
        p[:, 1] -= .14
    if obj.parent and obj.parent.name == 'Kit • Hi-Hat':
        p[:, 1] -= .24
    binding = bind(obj, p)
    mesh.calc_loop_triangles()
    loops = values(mesh.loop_triangles,'loops',3,'i').ravel()
    ids = values(mesh.loops,'vertex_index',1,'i').ravel()[loops]
    slots = [materials.index(m.name) for m in mesh.materials]
    mat = np.repeat(np.array(slots)[values(mesh.loop_triangles,'material_index',1,'i').ravel()],3)
    uv = np.zeros((len(ids), 2), 'f')
    if obj is player:
        uv = values(mesh.uv_layers.active.data,'uv',2)[loops]
        uv[:, 1] = 1-uv[:, 1]
    # Preserve UV seams and material boundaries while indexing coincident corners.
    keys = np.column_stack((ids, mat, uv.view('i')))
    _, selected, remap = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    i = ids[selected]
    vertices.append(np.column_stack((p[i],n[i],uv[selected],binding[i],mat[selected])).astype('f'))
    faces.append(remap.astype('uint32').ravel()+base)
    base += len(i)
    evaluated.to_mesh_clear()
image = bpy.data.images['Image_0']
# Mirror the original pedal and beater onto the second kick drum.
def double_pedal(v, f):
    tri = f.reshape(-1, 3)
    pedal = np.isin(v[:, 8], [15,16])
    copy = v[pedal].copy()
    copy[:, 0] += .922
    copy[:, 8] += 3
    indices = np.cumsum(pedal, dtype='uint32')+len(v)-1
    extra = indices[tri[pedal[tri[:, 0]]]]
    return np.vstack((v,copy)), np.concatenate((f,extra.ravel()))



def fit_grips(v, faces):
    """Fit the curled fingers to the stick, fading the twist out at the cuff."""
    # Local frame at the centre of each grip. The source fists curl around
    # a diagonal through the knuckles instead of the axis of the prop.
    for joint, back in [(6, [-.943,.054,.328]), (9, [-.096,.370,.924])]:
        stick = v[v[:,8]==joint,:3]
        axis = np.linalg.eigh(np.cov(stick.T))[1][:,-1]
        if axis[1] > 0:
            axis *= -1
        tip = stick.mean(0)
        tip += axis*((stick-tip) @ axis).max()
        across = np.cross(back,axis)
        across /= np.linalg.norm(across)
        up = np.cross(axis,across)
        basis = np.array([across if joint==6 else -across,up,-axis])
        mask = v[:,9]==joint
        p = (v[mask,:3]-tip) @ basis.T
        q = p-[0,.012,.514]
        amount = 1.-smooth((np.linalg.norm(q,axis=1)-.064)/.073)
        # Pitch and yaw the tunnel through the fist onto the shaft.
        def turn(i,j,angle):
            a = amount*np.radians(angle)
            c,s = np.cos(a),np.sin(a)
            x,y = q[:,i].copy(),q[:,j].copy()
            q[:,i],q[:,j] = c*x-s*y,s*x+c*y
        turn(0,1,-13.)
        turn(0,2,-62.)
        r = np.linalg.norm(q[:,:2],axis=1)
        radius = np.interp(r,[0,.02,.034,.075,.12],[.015,.016,.018,.052,.095])
        q[:,:2] *= (1.+amount*(radius/np.maximum(r,.0001)-1.))[:,None]
        q[:,1] += .012*(1.-amount)
        q[:,2] += .514-.014*amount
        v[mask,:3] = q @ basis + tip
        tri = faces.reshape(-1,3)
        tri = tri[mask[tri].any(axis=1)]
        a,b,c = v[tri,:3].transpose(1,0,2)
        normals = np.zeros_like(v[:,:3])
        np.add.at(normals,tri,np.cross(b-a,c-a)[:,None,:])
        n = normals[mask]
        n /= np.maximum(1e-8,np.linalg.norm(n,axis=1,keepdims=True))
        v[mask,3:6] += (n-v[mask,3:6])*smooth(amount*2)[:,None]


v, f = double_pedal(np.vstack(vertices), np.concatenate(faces))
fit_grips(v, f)
np.savez_compressed(root/'stage_kit.npz', vertices=v, faces=f,
                    texture=np.frombuffer(image.packed_file.data, np.uint8))
print('Drummer vertices', len(v), 'triangles', len(f)//3)

"""Charlie Rose GLB. The supplied export is a static, posed mesh."""
from functools import lru_cache
import json
import struct

import numpy as np
from PySide6.QtGui import QImage

from .paths import ASSETS, MODEL

# glTF Y-up -> stage Z-up. Face the player.
AXES = np.array([[-.707107,0,-.707107],[-.707107,0,.707107],[0,1,0]],'f')


# Cabinet coordinates in the horizontal plane of the stage camera.
CAMERA_YAW = 28.
CABINET_LEFT, CABINET_FRONT = .055, -.20
CABINET_WIDTH = .775


def _yaw(angle):
    c,s = np.cos(np.radians(angle)),np.sin(np.radians(angle))
    return np.array([[c,-s,0],[s,c,0],[0,0,1]],'f')


TO_SCREEN = _yaw(CAMERA_YAW)
# The grille normal in the export is (-.9479, .3187, 0). Align it with -Y.
CABINET_ROTATION = _yaw(90.+np.degrees(np.arctan2(.3187,.9479))-CAMERA_YAW)
CABINET_SHIFT = TO_SCREEN.T @ np.array([CABINET_LEFT+.41354,CABINET_FRONT-.10374,0.],'f')


# Retain the original hairstyle if only the base GLB is installed.
ROUGE_FILE = ASSETS / "charlie" / "rouge_hair.npz"


@lru_cache(maxsize=1)
def rouge_hair():
    if not ROUGE_FILE.is_file():
        return None
    with np.load(ROUGE_FILE, allow_pickle=False) as data:
        return dict(data)


class Model:
    def __init__(self):
        raw = MODEL.read_bytes()
        length = struct.unpack_from('<I',raw,12)[0]
        self.g = json.loads(raw[20:20+length])
        self.data = memoryview(raw)[28+length:]

    def view(self,i):
        v = self.g['bufferViews'][i]
        offset = v.get('byteOffset',0)
        return self.data[offset:offset+v['byteLength']]

    def array(self,i):
        a = self.g['accessors'][i]
        dtype = {5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']]
        return np.frombuffer(self.view(a['bufferView']),dtype).reshape(a['count'],-1)

    def material(self,i):
        if i == 17 and (hair := rouge_hair()) is not None:
            return QImage.fromData(hair["texture"].tobytes()), (1.,1.,1.)
        pbr = self.g['materials'][i]['pbrMetallicRoughness']
        if 'baseColorTexture' in pbr:
            t = self.g['textures'][pbr['baseColorTexture']['index']]
            img = self.g['images'][t['source']]
            return QImage.fromData(bytes(self.view(img['bufferView']))), (1.,1.,1.)
        return None, tuple(v**(1/2.2) for v in pbr['baseColorFactor'][:3])

    def meshes(self):
        hair = rouge_hair()
        for node in self.g['nodes']:
            if 'mesh' not in node:
                continue
            offset = np.array(node.get('translation',[0,0,0]),'f')
            for prim in self.g['meshes'][node['mesh']]['primitives']:
                # Replace the cap, twin tails and accessories with one draw call.
                if hair is not None and prim['material'] in (3,17,18,19,20):
                    if prim['material'] == 17:
                        yield 17,hair['xyz'],hair['normals'],hair['uv'],hair['indices']
                    continue
                attr = prim['attributes']
                pos = (self.array(attr['POSITION'])+offset) @ AXES.T
                if prim['material'] == 0:
                    yield cable(pos[0],CABINET_ROTATION @ pos[-1]+CABINET_SHIFT)
                    continue
                normals = self.array(attr['NORMAL']) @ AXES.T
                if prim['material']==21:
                    pos = pos @ CABINET_ROTATION.T + CABINET_SHIFT
                    normals = normals @ CABINET_ROTATION.T
                elif prim['material']==1:
                    # Keep both the outer feet of the cabinet and the boot on the plinth.
                    pos += TO_SCREEN.T @ np.array([.16,-.09,0.],'f')
                yield prim['material'],pos,normals,self.array(attr['TEXCOORD_0']),self.array(prim['indices']).ravel()

def stage_hardware(xyz, normals, uv, indices):
    """Collapse subpixel bevels on rigid, untextured guitar hardware only."""
    # Snap coincident seams together, retaining separate normals for hard edges.
    # Leave long faces (especially strings) and their shared endpoints intact.
    cells = np.rint(xyz / .0005).astype(np.int64)
    # Pack the three cell indices at a fixed 4.096 m stride per axis.
    keys = cells @ [1,8192,8192**2]
    faces = indices.reshape(-1,3)
    long_faces = faces[(np.ptp(xyz[faces],axis=1) > .012).any(axis=1)]
    fixed = np.isin(keys,np.unique(keys[long_faces]))
    points = xyz.copy()
    points[~fixed] = cells[~fixed] * .0005
    a,b,c = points[faces].transpose(1,0,2)
    keep = (a!=b).any(1) & (b!=c).any(1) & (a!=c).any(1)
    used, remap = np.unique(faces[keep].ravel(),return_inverse=True)
    return points[used], normals[used], uv[used], remap.astype(np.uint32)


def cable(plug,socket):
    """Route the display model's airborne loops to the floor between the jacks."""
    from scipy.interpolate import CubicSpline
    controls = [plug,(-.45,-.099,.71),(-.46,-.08,.31),(-.42,-.071,.102),
                (-.34,-.099,.069),(-.18,-.21,.069)]
    # Run around the left end and up to the socket on the rear panel.
    route = [(-.06,-.30,.069),(.01,-.26,.069),(.02,-.08,.069),
             (.024,.088,.069),(.15,.16,.069),(.55,.17,.069),
             (.73,.16,.13),(.75,.16,.34)]
    controls.extend(np.asarray(route) @ TO_SCREEN)
    controls.append(socket)
    t = np.linspace(0,len(controls)-1,181)
    line = CubicSpline(np.arange(len(controls)),controls,bc_type='natural')(t)
    line[:,2] = np.maximum(line[:,2],.069)
    tangent = np.gradient(line,axis=0)
    tangent /= np.linalg.norm(tangent,axis=1)[:,None]
    normal = np.cross(tangent,[0.,1.,0.])
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    angle = np.arange(10)[None,:,None]*np.pi/5
    radial = normal[:,None]*np.cos(angle)+np.cross(tangent,normal)[:,None]*np.sin(angle)
    points = line[:,None]+.004*radial
    a = np.arange((len(line)-1)*10)
    b = a-a%10+(a+1)%10
    idx = np.column_stack((a,b,b+10,a,b+10,a+10))
    return (0,points.reshape(-1,3).astype('f'),radial.reshape(-1,3),
            np.zeros((points.size//3,2),'f'),idx.ravel())

def paths(points,indices,targets):
    """Shortest paths on welded triangle edges avoid crossing to nearby limbs."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    verts,labels=np.unique(points.round(5),axis=0,return_inverse=True)
    labels=labels.ravel()
    tri=labels[indices].reshape(-1,3)
    edges=np.unique(np.sort(np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]])),axis=1),axis=0)
    a,b=edges.T
    graph=coo_matrix((np.linalg.norm(verts[a]-verts[b],axis=1),(a,b)),shape=(len(verts),)*2)
    start=cKDTree(verts).query(targets)[1]
    return dijkstra(graph,directed=False,indices=start)[:,labels]


def smooth(x,lo,hi):
    t = np.clip((x-lo)/(hi-lo),0.,1.)
    return t*t*(3.-2.*t)


# The four nail centres in the authored chord, from index to pinky.
NAILS = np.array([[.156,-.184,1.237],[.137,-.212,1.236],
                  [.123,-.196,1.220],[.111,-.178,1.204]])
LANDMARKS = [(-.013,-.176,1.18),(.145,-.20,1.19),
             (-.227,.23,.111),(.174,-.18,.625)]


def weights(kind,xyz,indices):
    if kind == 17 and (hair := rouge_hair()) is not None:
        return hair['ids'],hair['weights']
    x,y,z = xyz.T
    if kind >= 21 or kind == 1:
        # Separate the rigid instrument, cabinet and display base.
        ids = np.full((len(x),4),7 if kind>=22 else 8,'f')
        w = np.zeros_like(ids)
        w[:,0] = 1.
        return ids,w
    w = np.zeros((len(x),30),'f')

    def influence(joint,amount):
        w[:] *= (1.-amount[:,None])
        w[:,joint] += amount

    if kind == 0:
        # Follow the instrument jack along the actual cable, leaving the amp end fixed.
        distance = paths(xyz,indices,[xyz[0]])[0]
        w[:,8] = 1.
        influence(7,1.-smooth(distance,.025,.92))
    elif kind == 3 or 10 <= kind <= 20:
        w[:,4] = 1.
        if kind == 17:
            loose = smooth(abs(x+.017),.078,.155)
            tip = smooth(1.603-z,0.,.157)
            for sign,j in ((-1,5),(1,6)):
                side = loose*(sign*(x+.017)>0.)
                influence(j,side)
                influence(j+21,side*tip)
    elif kind == 9:
        w[:,12] = x<0
        w[:,15] = x>=0
    elif kind in (4,5):
        # Cuffs and rings.
        w[:,2] = z>1.27
        if kind == 4:
            w[:,23] = (x<0)&(z<1.27)
            w[:,25] = (x>0)&(z<1.27)
        else:
            w[:,9] = (x<0)&(z<1.27)
            w[:,16] = (x>0)&(z<1.27)
    else:
        w[:,0] = 1.
        influence(1,smooth(z,.981,1.123))
        influence(2,smooth(z,1.106,1.255))
        influence(3,smooth(z,1.345,1.405))
        influence(4,smooth(z,1.392,1.455))
        if kind == 6:
            # Pleats drape over the raised thigh.
            influence(10,smooth(.985-z,0.,.205)*smooth(y,-.045,.082))
            influence(13,smooth(-y,.005,.167)*smooth(1.123-z,0.,.125))
        if kind == 2:
            d = paths(xyz,indices,LANDMARKS)
            for i,(hip,knee,ankle) in enumerate(((10,11,12),(13,14,15))):
                dist = d[2+i]
                influence(hip,1.-smooth(dist,.757,.99))
                influence(knee,1.-smooth(dist,.41,.58))
                influence(ankle,1.-smooth(dist,.137,.216))
            for i,(upper,fore,hand) in enumerate(((22,23,9),(24,25,16))):
                dist = d[i]
                influence(upper,1.-smooth(dist,.428+i*.037,.571+i*.037))
                influence(fore,1.-smooth(dist,.259+i*.035,.364+i*.015))
                influence(hand,1.-smooth(dist,.081+i*.034,.14+i*.03))
            # Nails are separate islands. Seed each fingertip on the connected skin.
            from scipy.spatial import cKDTree
            skin = np.isfinite(d[0])
            nearest = cKDTree(xyz[skin]).query(NAILS)[1]
            fingers = paths(xyz,indices,xyz[skin][nearest])
            which = np.argmin(fingers,axis=0)
            for i in range(4):
                influence(17+i,(which==i)*(1.-smooth(fingers[i],.016,.057)))
            w[~skin] = 0.
            w[~skin & (x<.07),9] = 1.
            left = ~skin & (x>=.07)
            w[left,17+cKDTree(NAILS).query(xyz[left])[1]] = 1.
            w[left & (x>.17)] = 0.
            w[left & (x>.17),16] = 1.
            # Blend the thumb pad and its detached nail as a unit. The
            # opposite little finger relaxes independently of the pick grip.
            thumb = np.linalg.norm(xyz-[.1876,-.1612,1.2479],axis=1)
            pinky = np.linalg.norm(xyz-[.0182,-.1699,1.1663],axis=1)
            influence(21,(1.-smooth(thumb,.011,.036))*smooth(x,.164,.181))
            influence(29,(1.-smooth(pinky,.009,.031))*(1.-smooth(z,1.171,1.176)))
    order = np.argsort(-w,axis=1)[:,:4]
    w = np.take_along_axis(w,order,axis=1)
    w /= w.sum(axis=1,keepdims=True)
    return order.astype('f'),w

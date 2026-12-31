"""Bake Charlie's Rouge hair once from the artist's nested OBJ archive."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

FOLDER = Path(__file__).resolve().parents[1] / "assets" / "charlie"
ROTATION = Rotation.from_euler("ZYX", [11., 2.7, 11.], degrees=True).as_matrix()


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def fit(points):
    """Fit the crown in head space before rotating into Charlie's bind pose."""
    x, height, depth = points.T
    rear = smooth((.27-depth)/.64)
    loose = smooth((2.44-height)/.9)
    crown = smooth((height-2.65)/.75)
    dx = (x+.034)*(.17+.027*crown+.025*smooth((2.9-height)/.6)*(1.-loose))
    dy = -(depth+.183)*.197+rear*(.028+.013*crown)*(1.-.83*loose)+crown*.008
    dz = (height-2.67)*.159+.014*rear*smooth((height-2.4)/.78)+crown*.008

    # Smooth clearance around the scalp, leaving the fringe free.
    xyz = np.stack((dx, dy-.003, dz), axis=-1)
    radius = np.linalg.norm(xyz/[.114, .128, .139], axis=1).clip(.01)
    grow = np.logaddexp(0., (1.-radius)*17.)/17.
    xyz *= (1.+grow/radius*smooth((height-2.56)/.44))[:,None]
    dx, dy, dz = xyz.T
    dy += .003 + loose*.018*smooth((depth+.03)/.35)
    dx += np.sign(dx)*.008*smooth((2.46-height)/.4)*smooth((depth+.07)/.32)
    return xyz @ ROTATION.T + [-.018, .126, 1.535]


def rig(points):
    # Use the original strand coordinates so UV seams get identical weights.
    x, height, depth = points.T
    side = (x > -.053).astype(int)
    rear = 1.-smooth((depth+.84)/.48)
    front = smooth((depth+.34)/.54)
    fall = smooth((2.72-height)/1.14)
    ids = np.column_stack((np.full_like(side, 4), 5+side, 26+side, np.full_like(side, 28)))
    weights = np.column_stack((1.-fall, fall*front, fall*(1.-rear-front), fall*rear))
    return ids, weights


def build():
    with ZipFile(FOLDER / "girl-red-and-white-hair.zip") as outer:
        with ZipFile(BytesIO(outer.read("source/Girle Red An White Hair.zip"))) as archive:
            texture = archive.read("Rouge Vers Le Blanc Hair Texture.png")
            lines = archive.read("Girle Red An White Hair.obj").decode().splitlines()

    def attr(name):
        return np.array([s.split()[1:] for s in lines if s.startswith(name+" ")], float)

    pos, uv, normal = map(attr, ("v", "vt", "vn"))
    faces = np.array([[v.split("/") for v in s.split()[1:]] for s in lines
                      if s.startswith("f ")], int)-1
    corners, indices = np.unique(faces.reshape(-1, 3), axis=0, return_inverse=True)
    p, t, n = corners.T
    fitted = fit(pos)

    # Inverse transpose of the local deformation for each strand normal.
    step = .00005
    jac = np.stack([(fit(pos+step*e)-fitted)/step for e in np.eye(3)], axis=-1)
    normals = np.einsum("ij,ijk->ik", normal[n], np.linalg.inv(jac)[p])
    normals /= np.linalg.norm(normals, axis=1)[:,None]
    ids, weights = rig(pos[p])
    np.savez_compressed(FOLDER / "rouge_hair.npz",
                        xyz=fitted[p].astype("f"), normals=normals.astype("f"),
                        uv=(uv[t]*[1., -1.]+[0., 1.]).astype("f"),
                        indices=indices.ravel().astype("uint32"),
                        ids=ids.astype("f"), weights=weights.astype("f"),
                        texture=np.frombuffer(texture, dtype="uint8"))


if __name__ == "__main__":
    build()

"""Source data for the seated character supplied with the player."""
import json
import struct
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parents[1] / 'assets/doomer'
MODEL = FOLDER / 'doomer/source/BusStopMan2.glb'


class CharacterSource:
    def __init__(self, path=MODEL):
        self.path = path
        with self.path.open('rb') as src:
            magic, version, _, size, chunk = struct.unpack('<4sIII4s', src.read(20))
            if (magic, version, chunk) != (b'glTF', 2, b'JSON'):
                raise ValueError('Expected a GLB 2.0 character')
            self.gltf = json.loads(src.read(size))
            self.start = src.tell() + 8

    def buffer(self, index):
        view = self.gltf['bufferViews'][index]
        with self.path.open('rb') as src:
            src.seek(self.start + view.get('byteOffset', 0))
            return src.read(view['byteLength'])

    def diffuse(self):
        # The loose PNG has a different UV layout. Read the actual material.
        pbr = self.gltf['materials'][0]['pbrMetallicRoughness']
        tex = self.gltf['textures'][pbr['baseColorTexture']['index']]
        return self.buffer(self.gltf['images'][tex['source']]['bufferView'])

    def array(self, index):
        accessor = self.gltf['accessors'][index]
        dtype = {5126: '<f4', 5123: '<u2', 5125: '<u4'}[accessor['componentType']]
        return np.frombuffer(self.buffer(accessor['bufferView']), dtype,
                             offset=accessor.get('byteOffset', 0)).reshape(accessor['count'], -1)

    def geometry(self):
        mesh = self.gltf['meshes'][0]['primitives'][0]
        attrs = mesh['attributes']
        # The supplied node's +90 degree X rotation and Y-up to Z-up conversion.
        axes = np.array([1., -1., -1.], 'f')
        return (self.array(attrs['POSITION']) * axes, self.array(attrs['TEXCOORD_0']),
                self.array(mesh['indices']).reshape(-1, 3))

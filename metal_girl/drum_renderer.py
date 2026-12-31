"""Offscreen 3D pass for the concert riser, composited before the spotlights."""
import numpy as np

from PySide6.QtCore import QBuffer, QIODevice, QSize
from PySide6.QtGui import QImageReader
from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLFramebufferObject, QOpenGLShader,
                              QOpenGLShaderProgram, QOpenGLTexture, QOpenGLVertexArrayObject)

from .drum_motion import ARMS, BUTT_TO_GRIP, FULCRUM, REACH, SHAFT, STICK_SLIDE
from .paths import ASSETS, SHADERS


def fit_stick_handles(vertices):
    """Move the rounded butt caps up the straight shafts once, before upload."""
    for side, shaft in enumerate(SHAFT):
        stick = (vertices[:,11]==6) & (vertices[:,8]==6+3*side)
        axis = np.asarray(shaft.toTuple(), dtype='f')
        tip = np.asarray(ARMS[side][3].toTuple(), dtype='f')
        xyz = vertices[stick,:3]+STICK_SLIDE*axis
        distance = (tip-xyz) @ axis
        # The baked mesh has a single straight section between the neck
        # and the butt bevel. Preserve both end profiles and the tip position.
        cap = distance > distance.max()-.01
        xyz[cap] += (distance.max()-REACH-BUTT_TO_GRIP)*axis
        vertices[stick,:3] = xyz


def fit_fingers(vertices, indices):
    """Curl the loose fingertips in each mirrored hand frame before upload."""
    for side,shaft in enumerate(SHAFT):
        axis = np.array(shaft.toTuple())
        across = np.cross(ARMS[side][4].toTuple(),axis)
        across /= np.linalg.norm(across)
        frame = np.array([across*(-1 if side else 1),np.cross(axis,across),axis])
        mask = vertices[:,9]==6+3*side
        origin = np.array(ARMS[side][3].toTuple())-(.49+STICK_SLIDE)*axis
        q = (vertices[mask,:3]-origin)@frame.T
        x,y,z = q.T.copy()
        def fade(t):
            t = np.clip(t,0.,1.)
            return t*t*(3.-2.*t)
        hand = fade((z+.145)/.07)
        r = np.hypot(x,y)
        curl = fade((-y-.008)/.058)*hand
        reach = np.maximum(0.,r-.021)
        radius = .021+.014*np.tanh(reach/.014)
        scale = 1.-curl*(r-radius)/np.maximum(.001,r)
        turn = .97*curl
        q[:,0] = scale*(x*np.cos(turn)-y*np.sin(turn))
        q[:,1] = scale*(x*np.sin(turn)+y*np.cos(turn))
        # Bring the smaller fingers up to the index without shifting the wrist.
        close = hand*fade((.043-y)/.038)*fade((.061-x)/.041)
        q[:,2] += curl*.012 + close*.16*(.030-z)
        # Angle the knuckles across the handle, leaving the cuff in place.
        angle = hand*.065
        a,b = q[:,0].copy(),q[:,2]-.025
        q[:,0] = a*np.cos(angle)-b*np.sin(angle)
        q[:,2] = .025+a*np.sin(angle)+b*np.cos(angle)
        vertices[mask,:3] = q@frame+origin
        triangles = indices.reshape(-1,3)
        triangles = triangles[mask[triangles].any(1)]
        a,b,c = vertices[triangles,:3].transpose(1,0,2)
        normals = np.zeros_like(vertices[:,:3])
        np.add.at(normals,triangles,np.cross(b-a,c-a)[:,None,:])
        n = normals[mask]
        vertices[mask,3:6] = n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-8)


class DrumRenderer:
    def __init__(self, view):
        self.frame = QOpenGLFramebufferObject(980, 740, QOpenGLFramebufferObject.CombinedDepthStencil)
        if not self.frame.isValid():
            raise RuntimeError('Cannot allocate drum framebuffer')
        self.program = p = QOpenGLShaderProgram(view)
        for stage, name in [(QOpenGLShader.Vertex, 'drummer.vert'),
                            (QOpenGLShader.Fragment, 'drummer.frag')]:
            if not p.addShaderFromSourceCode(stage, (SHADERS/name).read_text('utf8')):
                raise RuntimeError(p.log())
        if not p.link() or not p.bind():
            raise RuntimeError(p.log())
        self.locations = [p.uniformLocation(f'bone[{i}]') for i in range(27)]
        self.expression = p.uniformLocation('expression')
        for side in range(2):
            p.setUniformValue(f'gripPoint[{side}]',FULCRUM[side])
            p.setUniformValue(f'shaft[{side}]',SHAFT[side])
        p.setUniformValue(p.uniformLocation('buttToGrip'), BUTT_TO_GRIP)
        p.setUniformValue(p.uniformLocation('stickReach'), REACH)
        self.kicks = p.uniformLocation('kicks')
        view.gl.glUniform1i(p.uniformLocation('skin'), 0)
        with np.load(ASSETS/'drums'/'stage_kit.npz') as data:
            vertices, indices = data['vertices'], data['faces']
            buffer = QBuffer()
            buffer.setData(data['texture'].tobytes())
        buffer.open(QIODevice.ReadOnly)
        reader = QImageReader(buffer)
        reader.setScaledSize(QSize(2048,2048))
        image = reader.read()
        if image.isNull():
            raise RuntimeError(reader.errorString())
        self.texture = QOpenGLTexture(image)
        self.texture.setMinificationFilter(QOpenGLTexture.LinearMipMapLinear)
        self.texture.setMagnificationFilter(QOpenGLTexture.Linear)
        self.vao = QOpenGLVertexArrayObject(view)
        self.vao.create()
        self.vao.bind()
        self.vertices = QOpenGLBuffer()
        self.vertices.create()
        self.vertices.bind()
        fit_stick_handles(vertices)
        fit_fingers(vertices,indices)
        self.vertices.allocate(vertices.tobytes(), vertices.nbytes)
        for i, (start, width) in enumerate([(0,3),(3,3),(6,2),(8,3),(11,1)]):
            p.enableAttributeArray(i)
            p.setAttributeBuffer(i, 0x1406, start*4, width, 48)
        self.indices = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        self.indices.create()
        self.indices.bind()
        self.indices.allocate(indices.tobytes(), indices.nbytes)
        self.count = len(indices)
        self.vao.release()
        self.indices.release()
        self.vertices.release()
        p.release()
        self.key = None

    def draw(self, view, track, t, phase, activity, heavy):
        key = (track,t,phase,activity,heavy)
        if self.key == key:
            return
        gl = view.gl
        matrices, kicks = track.pose(t,phase,activity,heavy)
        self.frame.bind()
        gl.glViewport(0,0,self.frame.width(),self.frame.height())
        gl.glClearColor(0.,0.,0.,0.)
        gl.glClear(0x4100)
        self.program.bind()
        self.vao.bind()
        self.texture.bind(0)
        for loc, matrix in zip(self.locations,matrices):
            self.program.setUniformValue(loc,matrix)
        self.program.setUniformValue(self.kicks,*kicks)
        self.program.setUniformValue(self.expression,*track.expression(t))
        view.draw_elements(4,self.count,0x1405,0)
        self.texture.release(0)
        self.vao.release()
        self.program.release()
        gl.glBindFramebuffer(0x8D40,view.defaultFramebufferObject())
        scale = view.devicePixelRatioF()
        gl.glViewport(0,0,round(view.width()*scale),round(view.height()*scale))
        gl.glClearColor(.031,.043,.043,1.)
        gl.glBindTexture(0x0DE1, self.frame.texture())
        gl.glTexParameteri(0x0DE1, 0x2801, 0x2703)  # trilinear minification
        gl.glGenerateMipmap(0x0DE1)
        gl.glBindTexture(0x0DE1, 0)
        self.key = key

    def bind(self, gl):
        gl.glActiveTexture(0x84C1)  # GL_TEXTURE1
        gl.glBindTexture(0x0DE1,self.frame.texture())

    def release(self, gl):
        gl.glBindTexture(0x0DE1,0)
        gl.glActiveTexture(0x84C0)

    def destroy(self):
        self.frame = None
        self.texture.destroy()
        self.indices.destroy()
        self.vertices.destroy()
        self.vao.destroy()
        self.program.removeAllShaders()
        self.program.deleteLater()

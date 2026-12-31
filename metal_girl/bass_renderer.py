"""Transparent Scarlet pass, composited by the concert shader."""
import numpy as np
from PySide6.QtCore import QSize,QBuffer,QIODevice
from PySide6.QtGui import QImageReader, QMatrix4x4
from PySide6.QtOpenGL import (QOpenGLBuffer,QOpenGLFramebufferObject,QOpenGLShader,
                              QOpenGLShaderProgram,QOpenGLTexture,QOpenGLVertexArrayObject)
from .paths import ASSETS, SHADERS


class BassRenderer:
    def __init__(self,view):
        self.frame = QOpenGLFramebufferObject(552,600,QOpenGLFramebufferObject.CombinedDepthStencil)
        self.program = p = QOpenGLShaderProgram(view)
        for stage,name in ((QOpenGLShader.Vertex,'scarlet.vert'),(QOpenGLShader.Fragment,'scarlet.frag')):
            if not p.addShaderFromSourceCode(stage,(SHADERS/name).read_text('utf8')):
                raise RuntimeError(p.log())
        if not self.frame.isValid() or not p.link() or not p.bind():
            raise RuntimeError(p.log())
        # The front-line projection can magnify the transparent pass.
        view.gl.glBindTexture(0x0DE1,self.frame.texture())
        view.gl.glTexParameteri(0x0DE1,0x2800,0x2601)  # GL_TEXTURE_MAG_FILTER, GL_LINEAR
        view.gl.glTexParameteri(0x0DE1,0x2801,0x2601)  # GL_TEXTURE_MIN_FILTER, GL_LINEAR
        view.gl.glBindTexture(0x0DE1,0)
        self.locations = [p.uniformLocation(f'bone[{i}]') for i in range(19)]
        buf = QBuffer()
        with np.load(ASSETS/'bass'/'scarlet.npz') as data:
            buf.setData(data['texture'].tobytes())
        buf.open(QIODevice.ReadOnly)
        reader = QImageReader(buf)
        reader.setScaledSize(QSize(2048,2048))
        image = reader.read()
        if image.isNull():
            raise RuntimeError(reader.errorString())
        self.texture = QOpenGLTexture(image)
        self.vao = QOpenGLVertexArrayObject(view)
        self.vao.create()
        self.vao.bind()
        with np.load(ASSETS/'bass'/'scarlet.npz') as data:
            vertices,indices = data['vertices'],data['indices']
        # The source mesh shares the boot joint. Give the second shin its
        # own ankle target, preserving all authored skin weights.
        vertices[(vertices[:,8]==10)&(vertices[:,9]==0),9] = 18
        self.vertices = QOpenGLBuffer()
        self.vertices.create()
        self.vertices.bind()
        self.vertices.allocate(vertices.tobytes(),vertices.nbytes)
        for i,(start,width) in enumerate(((0,3),(3,3),(6,2),(8,3),(11,2),(13,3))):
            p.enableAttributeArray(i)
            p.setAttributeBuffer(i,0x1406,start*4,width,64)
        self.indices = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        self.indices.create()
        self.indices.bind()
        self.indices.allocate(indices.tobytes(),indices.nbytes)
        self.count = indices.size
        self.vao.release()
        self.indices.release()
        self.vertices.release()
        p.release()
        self.key = None
        self.angle = 9.
        self.zoom = 1.
        self.center = (.06,0.,.505)

    def draw(self,view,track,t,beat,activity,heavy,phrase=(0.,0.,0.,0.)):
        key = (track,t,beat,activity,heavy,phrase,self.angle,self.zoom,self.center)
        if key==self.key:
            return
        bones,pluck,note = track.pose(t,beat,activity,heavy,phrase)
        camera = QMatrix4x4()
        h = .545/self.zoom
        camera.ortho(-.92*h,.92*h,-h,h,-3.,3.)
        camera.rotate(-83.,1.,0.,0.)
        camera.rotate(self.angle,0.,0.,1.)
        camera.translate(*(-v for v in self.center))
        gl = view.gl
        self.frame.bind()
        gl.glViewport(0,0,self.frame.width(),self.frame.height())
        gl.glClearColor(0.,0.,0.,0.)
        gl.glClear(0x4100)
        self.program.bind()
        self.vao.bind()
        self.texture.bind(0)
        for location,m in zip(self.locations,bones):
            self.program.setUniformValue(location,m)
        self.program.setUniformValue('camera',camera)
        self.program.setUniformValue('pluck',*pluck)
        self.program.setUniformValue('note',*note)
        view.draw_elements(4,self.count,0x1405,0)
        self.texture.release(0)
        self.vao.release()
        self.program.release()
        gl.glBindFramebuffer(0x8D40,view.defaultFramebufferObject())
        scale = view.devicePixelRatioF()
        gl.glViewport(0,0,round(view.width()*scale),round(view.height()*scale))
        gl.glClearColor(.031,.043,.043,1.)
        self.key = key

    def destroy(self):
        self.frame = None
        self.texture.destroy()
        self.indices.destroy()
        self.vertices.destroy()
        self.vao.destroy()
        self.program.removeAllShaders()
        self.program.deleteLater()

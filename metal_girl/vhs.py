"""Composite the live Qt controls and Doomer in one OpenGL video frame."""
import time

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtOpenGL import (QOpenGLFramebufferObject, QOpenGLShader,
                              QOpenGLShaderProgram, QOpenGLTexture, QOpenGLTextureBlitter)
from PySide6.QtWidgets import QGraphicsEffect

from .paths import SHADERS
from .stage import Matrix

DEPTH_TEST, BLEND = 0x0B71, 0x0BE2
FRAMEBUFFER, READ_FRAMEBUFFER, DRAW_FRAMEBUFFER = 0x8D40, 0x8CA8, 0x8CA9
TEXTURE_2D, RGBA, UNSIGNED_BYTE = 0x0DE1, 0x1908, 0x1401


class PanelCapture(QGraphicsEffect):
    """Keep normal Qt event routing, and paint the panel in the scene only."""
    def __init__(self, panel, view):
        super().__init__(panel)
        self.panel = panel
        self.view = view
        self.pixels = None

    def draw(self, painter):
        # Only the small cabinet is rasterised by Qt. Never read the scene
        # back from the GPU. Qt also caches the pixmap across unchanged paints.
        pix = self.sourcePixmap(Qt.LogicalCoordinates, QPoint(), self.PixmapPadMode.NoPad)
        if not pix.isNull() and (self.pixels is None or pix.cacheKey() != self.pixels.cacheKey()):
            self.pixels = pix
            self.view.update()


# Decorative camcorder imprint from the reference, separate from the clock.
TAPE_DATE = " 1. 07.2005"


def date_texture():
    image = QImage(152, 32, QImage.Format_RGBA8888)
    image.fill(Qt.transparent)
    font = QFont("Consolas")
    font.setPixelSize(23)
    font.setBold(True)
    font.setStyleStrategy(QFont.NoAntialias)
    with QPainter(image) as p:
        p.setFont(font)
        p.setPen(QColor(13, 11, 19, 185))
        p.drawText(4, 25, TAPE_DATE)
        p.setPen(QColor(255, 254, 241, 238))
        p.drawText(3, 23, TAPE_DATE)
    texture = QOpenGLTexture(image, QOpenGLTexture.DontGenerateMipMaps)
    texture.setMinMagFilters(QOpenGLTexture.Linear, QOpenGLTexture.Linear)
    return texture


class Tape:
    def __init__(self, view):
        self.gl = view.context().extraFunctions()
        self.frame = self.panel_texture = None
        self.panel_key = None
        self.date = date_texture()
        self.program = program = QOpenGLShaderProgram(view)
        for kind, file in ((QOpenGLShader.Vertex, 'vhs.vert'), (QOpenGLShader.Fragment, 'vhs.frag')):
            if not program.addShaderFromSourceCode(kind, (SHADERS/file).read_text(encoding='utf8')):
                raise RuntimeError(program.log())
        if not program.link():
            raise RuntimeError(program.log())
        self.locations = {k: program.uniformLocation(k) for k in ('source','yard','aspect','stage','tick','cabinet','coal','eyes')}

    def draw(self, view, texture, yard):
        gl = self.gl
        gl.glDisable(DEPTH_TEST)
        view.vao.bind()
        program = self.program
        program.bind()
        gl.glActiveTexture(0x84C0)
        gl.glBindTexture(TEXTURE_2D, texture)
        ratio = view.width()/view.height()
        height, x, y = view.framing(ratio)
        program.setUniformValue(self.locations['source'], 0)
        program.setUniformValue(self.locations['yard'], int(yard))
        gl.glUniform1f(self.locations['aspect'], float(ratio))
        program.setUniformValue(self.locations['stage'], float(height), float(x), float(y))
        if not yard:
            head = view.projection*view.joints[view.head_index]
            tip = head.map(view.tip)
            eyes = head.map(view.eye_center)
            program.setUniformValue(self.locations['eyes'], .5+.5*eyes.x(), .5+.5*eyes.y())
            program.setUniformValue(self.locations['coal'], .5+.5*tip.x(), .5+.5*tip.y(), float(view.glow))
        if yard and view.panel_capture is not None:
            panel = view.panel_capture.panel.geometry()
            half = .5*panel.width()/view.width()
            program.setUniformValue(self.locations['cabinet'], panel.x()/view.width()+half, half)
        gl.glUniform1f(self.locations['tick'], float(int(time.monotonic()*25) % 60000))
        gl.glDrawArrays(4, 0, 3)
        gl.glBindTexture(TEXTURE_2D, 0)
        program.release()
        view.vao.release()
        gl.glEnable(DEPTH_TEST)

    def cabinet(self, view, capture):
        if capture is None or capture.pixels is None:
            return
        gl = self.gl
        pix = capture.pixels
        if self.panel_key != pix.cacheKey():
            img = pix.toImage().convertToFormat(QImage.Format_RGBA8888_Premultiplied)
            texture = self.panel_texture
            if texture is None or (texture.width(),texture.height()) != (img.width(),img.height()):
                if texture is not None:
                    texture.destroy()
                texture = self.panel_texture = QOpenGLTexture(QOpenGLTexture.Target2D)
                texture.setSize(img.width(),img.height())
                texture.setFormat(QOpenGLTexture.RGBA8_UNorm)
                texture.setMipLevels(1)
                texture.allocateStorage()
                texture.setMinMagFilters(QOpenGLTexture.Linear, QOpenGLTexture.Linear)
                texture.setWrapMode(QOpenGLTexture.ClampToEdge)
            texture.bind(0)
            gl.glTexSubImage2D(TEXTURE_2D, 0, 0, 0, img.width(), img.height(),
                               RGBA, UNSIGNED_BYTE, img.constBits())
            texture.release()
            self.panel_key = pix.cacheKey()

        panel = capture.panel.geometry()
        target = Matrix()
        target.translate((2*panel.x()+panel.width())/view.width()-1,
                         1-(2*panel.y()+panel.height())/view.height(), 0.)
        target.scale(panel.width()/view.width(), panel.height()/view.height(), 1.)
        gl.glDisable(DEPTH_TEST)
        gl.glEnable(BLEND)
        gl.glBlendFunc(1, 0x0303)  # premultiplied alpha, one minus source alpha
        view.blitter.bind()
        view.blitter.blit(self.panel_texture.textureId(), target, QOpenGLTextureBlitter.OriginTopLeft)
        # The date is part of the recording, so it passes through the same filter.
        stamp = Matrix()
        w = .21*view.height()/view.width()
        stamp.translate(-.93+w, -.868, 0.)
        stamp.scale(w, .21*self.date.height()/self.date.width(), 1.)
        gl.glBlendFunc(0x0302, 0x0303)
        view.blitter.blit(self.date.textureId(), stamp, QOpenGLTextureBlitter.OriginTopLeft)
        view.blitter.release()
        gl.glDisable(BLEND)
        gl.glEnable(DEPTH_TEST)

    def finish(self, view, capture):
        self.cabinet(view, capture)
        # Resolve Qt's multisampled colour buffer before sampling it. Its
        # actual framebuffer size includes the screen's fractional scaling.
        size = view.size()*view.devicePixelRatioF()
        if self.frame is None or self.frame.size() != size:
            self.frame = QOpenGLFramebufferObject(size)
        gl = self.gl
        output = view.defaultFramebufferObject()
        gl.glBindFramebuffer(READ_FRAMEBUFFER, output)
        gl.glBindFramebuffer(DRAW_FRAMEBUFFER, self.frame.handle())
        w, h = size.width(), size.height()
        gl.glBlitFramebuffer(0,0,w,h,0,0,w,h,0x4000,0x2600)
        gl.glBindFramebuffer(FRAMEBUFFER, output)
        self.draw(view, self.frame.texture(), False)

    def destroy(self):
        self.date.destroy()
        if self.panel_texture is not None:
            self.panel_texture.destroy()
        self.frame = None
        self.program.removeAllShaders()
        self.program.deleteLater()

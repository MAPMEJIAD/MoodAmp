"""Interactive front panel in the original cabinet artwork's 1672 x 941 space."""

from PySide6.QtCore import Qt, QRectF, QPointF, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QWidget, QSlider, QPushButton, QDial, QToolTip

from .paths import AMPLIFIER, RHYTHM_AMP


class Track(QSlider):
    committed = Signal(int)

    def __init__(self,parent):
        super().__init__(Qt.Horizontal,parent)
        self.setRange(0,1000)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName("Позиция трека")
        self.setToolTip("Перемотка · нажмите или перетащите")
        self.setEnabled(False)

    def locate(self,e):
        self.setValue(round(1000*(e.position().x()-4)/max(1,self.width()-8)))

    def mousePressEvent(self,e):
        if e.button()==Qt.LeftButton:
            self.setSliderDown(True)
            self.locate(e)

    def mouseMoveEvent(self,e):
        if self.isSliderDown():
            self.locate(e)

    def mouseReleaseEvent(self,e):
        if self.isSliderDown() and e.button()==Qt.LeftButton:
            self.locate(e)
            self.setSliderDown(False)
            self.committed.emit(self.value())

    def keyPressEvent(self,e):
        old = self.value()
        super().keyPressEvent(e)
        if old != self.value():
            self.committed.emit(self.value())

    def wheelEvent(self,e):
        e.ignore()

    def paintEvent(self,e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        y = self.height()/2
        x = 4+(self.width()-8)*self.value()/1000
        p.setPen(QPen(QColor('#56494a'),3))
        p.drawLine(QPointF(4,y),QPointF(self.width()-4,y))
        p.setPen(QPen(QColor('#ffc35b' if self.parent().doomer else '#fa1544'),3))
        p.drawLine(QPointF(4,y),QPointF(x,y))
        p.setBrush(QColor('#ffe48c' if self.parent().doomer else '#ffd0ca'))
        p.drawEllipse(QPointF(x,y),3,3)


class Fader(QSlider):
    def __init__(self,parent,frequency):
        super().__init__(Qt.Vertical,parent)
        self.setRange(-12,12)
        self.setAccessibleName(f'{frequency} Гц')
        self.setCursor(Qt.SizeVerCursor)
        self.valueChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        self.setToolTip(f'{self.accessibleName()}   {self.value():+d} dB')
        self.update()

    def locate(self,e):
        self.setValue(round(12-24*(e.position().y()/self.height()*196-20)/156))
        QToolTip.showText(e.globalPosition().toPoint(),self.toolTip(),self)

    def mousePressEvent(self,e):
        if e.button()==Qt.LeftButton:
            self.setSliderDown(True)
            self.locate(e)
        elif e.button()==Qt.RightButton:
            self.setValue(0)

    def mouseMoveEvent(self,e):
        if self.isSliderDown():
            self.locate(e)

    def mouseReleaseEvent(self,e):
        self.setSliderDown(False)
        QToolTip.hideText()

    def paintEvent(self,e):
        p=QPainter(self)
        p.setRenderHints(QPainter.Antialiasing|QPainter.SmoothPixmapTransform)
        p.scale(self.width()/112,self.height()/196)
        p.setPen(QPen(QColor('#70605a'),2))
        p.setBrush(QColor('#070506'))
        p.drawRoundedRect(QRectF(47,2,18,192),9,9)
        for k in range(-8,9):
            y=98+k*9.75
            width=21 if k%4==0 else 11
            if self.parent().doomer:
                p.setPen(QPen(QColor('#261a10' if k%4==0 else '#544436'),3))
            else:
                p.setPen(QPen(QColor('#e0cbba' if k%4==0 else '#968378'),2))
            p.drawLine(QPointF(39-width,y),QPointF(39,y))
            p.drawLine(QPointF(73,y),QPointF(73+width,y))
        y=98-6.5*self.value()
        amp=self.parent()
        cap=QRectF(212,397,70,38) if amp.doomer else QRectF(209,390,70,38)
        p.drawPixmap(QRectF(21,y-19,70,38),amp.art,cap)
        if self.hasFocus() or self.underMouse():
            p.fillRect(QRectF(33,y-2,46,5),QColor('#fff2ea'))


class Volume(QDial):
    def __init__(self,parent):
        super().__init__(parent)
        self.setRange(0,100)
        self.setValue(80)
        self.setAccessibleName("Громкость")
        self.setCursor(Qt.PointingHandCursor)
        self.valueChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        self.setToolTip(f'Громкость · {self.value()}%')
        self.update()

    def paintEvent(self,e):
        p=QPainter(self)
        p.setRenderHints(QPainter.Antialiasing|QPainter.SmoothPixmapTransform)
        p.scale(self.width()/204,self.height()/204)
        p.translate(102,102)
        path=QPainterPath()
        path.addEllipse(QRectF(-99,-99,198,198))
        p.setClipPath(path)
        p.rotate(-135+2.7*self.value()-35)
        amp=self.parent()
        p.drawPixmap(QRectF(-102,-102,204,204),amp.art,QRectF(*amp.dial_rect))


class Amp(QWidget):
    def __init__(self,parent,bands,doomer=False):
        super().__init__(parent)
        self.doomer=doomer
        self.art = QPixmap(str(RHYTHM_AMP if doomer else AMPLIFIER))
        self.title='РИТМ' if doomer else 'Metal Girl'
        self.subtitle='Открыть аудиофайл'
        self.time='00:00'
        self.end='--:--'
        self.state='READY'
        self.levels=[0.]*32
        self.controls=[]
        self.track=Track(self)
        self.place(self.track,376 if doomer else 370,207 if doomer else 199,800,54)
        self.volume=Volume(self)
        self.dial_rect=(1352,144,186,186) if doomer else (1348,120,204,204)
        self.place(self.volume,*self.dial_rect)
        self.buttons=[]
        positions=(305,467,629,790,952,1113) if doomer else (305,466,627,785,944,1103)
        self.key_positions=positions
        self.extra_row = 74
        self.key_y = 270 if doomer else 259
        self.panel_height = 941 + self.extra_row
        self.gear = self.button('Настройки',positions[0],self.key_y+self.extra_row,138,68)
        for x,label in zip(positions,
                           ('Открыть','Предыдущий','Воспроизвести','Пауза','Стоп','Следующий')):
            self.buttons.append(self.button(label,x,self.key_y,138,68))
        self.mute=self.button('Выключить звук',124,202,105,116)
        self.faders=[]
        centres=((247,387,520,652,782,910,1040,1171,1305,1441) if doomer else
                 (244,384,519,652,782,912,1040,1172,1305,1443))
        for x,f in zip(centres,bands):
            slider=Fader(self,f)
            self.place(slider,x-56,(366 if doomer else 356)+self.extra_row,112,196)
            self.faders.append(slider)
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.decay)
        self.timer.start(45)

    def button(self,label,*rect):
        btn=QPushButton(self)
        btn.setAccessibleName(label)
        btn.setToolTip(label)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setStyleSheet('QPushButton{background:transparent;border:0;border-radius:4px}'
            'QPushButton:hover,QPushButton:focus{background:rgba(255,195,169,32);border:1px solid #d7897b}'
            'QPushButton:pressed{background:rgba(0,0,0,150)}')
        self.place(btn,*rect)
        return btn

    def place(self,widget,*coords):
        self.controls.append((widget,coords))

    def resizeEvent(self,event):
        sx,sy=self.width()/1672,self.height()/self.panel_height
        for widget,(x,y,w,h) in self.controls:
            widget.setGeometry(round(x*sx),round(y*sy),round(w*sx),round(h*sy))

    def set_levels(self,levels):
        if len(levels):
            self.levels=[max(v*.72,float(levels[i*len(levels)//32])) for i,v in enumerate(self.levels)]

    def decay(self):
        if max(self.levels)>.002:
            self.levels=[v*.84 for v in self.levels]
            self.update(int(self.width()*.43),int(self.height()*.11),
                        int(self.width()*.32),int(self.height()*.11))

    def paint_switch(self, p):
        if self.volume.value():
            return
        # The lever is baked into the panel. Rotate around its mounting nut,
        # covering both lever positions without touching the lamp or screws.
        x,y = (184,284) if self.doomer else (178,267)
        p.save()
        p.translate(x,y)
        # Fill the vacated tip with adjacent panel grain, not the nut's shadow.
        p.drawPixmap(QRectF(-15,-60,30,36),self.art,QRectF(x+23,y-60,30,36))
        p.rotate(180)
        mask=QPainterPath()
        mask.setFillRule(Qt.WindingFill)
        mask.addEllipse(QPointF(0,0),35,35)
        mask.addRoundedRect(QRectF(-15,-60,30,72),14,14)
        p.setClipPath(mask,Qt.IntersectClip)
        p.drawPixmap(-x,-y,self.art)
        p.restore()

    light_shade = 0

    def set_lighting(self, shade):
        if self.light_shade != shade:
            self.light_shade = shade
            self.update()

    def paint_extended_panel(self,p):
        # Insert a new strip below the transport. All original artwork
        # above and below it keeps its native pixel scale.
        split = self.key_y+70
        p.drawPixmap(QRectF(0,0,1672,split),self.art,QRectF(0,0,1672,split))
        if self.doomer:
            for x in (0,1576):
                p.drawPixmap(QRectF(x,split,96,self.extra_row),self.art,QRectF(x,177,96,self.extra_row))
            p.drawPixmap(QRectF(96,split,1480,self.extra_row),self.art,QRectF(1260,262,62,self.extra_row))
        else:
            for x in (0,1596):
                p.drawPixmap(QRectF(x,split,76,self.extra_row),self.art,QRectF(x,189,76,self.extra_row))
            # Continue the brushed faceplate with full-height, unprinted strips.
            for x in range(76,1596,76):
                p.drawPixmap(QRectF(x,split,76,self.extra_row),self.art,QRectF(1260,258,52,self.extra_row))
            p.fillRect(QRectF(76,split,1520,self.extra_row),QColor(0,0,0,75))
        p.drawPixmap(QRectF(0,split+self.extra_row,1672,941-split),
                     self.art,QRectF(0,split,1672,941-split))
        key = self.key_positions[4]
        for x in self.key_positions:
            # Left / unmarked face / right from the same metal key.
            for offset,width,source,span in ((0,44,key,44),(44,50,key+25,18),(94,44,key+94,44)):
                p.drawPixmap(QRectF(x+offset,self.key_y+self.extra_row,width,68),self.art,QRectF(source,self.key_y,span,68))

        font=QFont("Segoe UI Symbol")
        font.setPixelSize(46)
        p.setFont(font)
        p.setPen(QColor("#e5d6c7"))
        p.drawText(QRectF(self.key_positions[0],self.key_y-2+self.extra_row,138,68),Qt.AlignCenter,"⚙")

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHints(QPainter.Antialiasing|QPainter.SmoothPixmapTransform)
        sx,sy=self.width()/1672,self.height()/self.panel_height
        p.scale(sx,sy)
        if self.doomer:
            self.paint_rhythm(p,sx,sy)
            return
        outline=QPainterPath()
        outline.addRoundedRect(QRectF(6,23,1660,895+self.extra_row),48,48)
        outline.setFillRule(Qt.WindingFill)
        outline.addRoundedRect(QRectF(563,0,550,44),20,20)
        for x in (10,1534):
            outline.addRoundedRect(QRectF(x,13,127,909+self.extra_row),40,40)
            outline.addRect(QRectF(x+34,908+self.extra_row,79,31))
        p.setClipPath(outline)
        self.paint_extended_panel(p)
        self.paint_switch(p)
        p.setClipping(False)
        # Reuse an unoccupied strip of the brushed steel behind each live fader.
        for _,(x,y,w,h) in self.controls[-10:]:
            p.drawPixmap(QRectF(x,y,w,h),self.art,QRectF(125,356,56,196))
        p.fillRect(QRectF(279,106,980,136),QColor('#090708'))
        for i,v in enumerate(self.levels):
            height=round(v*12)
            for k in range(max(1,height)):
                p.fillRect(QRectF(735+15.6*i,189-k*6.5,12,4.6),
                           QColor('#ff3156' if k<9 else '#ffac90') if height else QColor('#842036'))
        if self.volume.value()==0:
            p.setBrush(QColor(5,0,0,200))
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(177,161),29,29)
        if self.state!='PLAY':
            p.fillRect(QRectF(635,269,119,44),QColor(0,0,0,85))
        if self.state in ('PLAY','PAUSE','STOP'):
            x={'PLAY':628,'PAUSE':786,'STOP':944}[self.state]
            p.fillRect(QRectF(x+8,269,119,44),QColor(255,15,37,65))
        if self.light_shade:
            # The LED readout and the faders remain legible in the blackout.
            display_mask = QPainterPath()
            display_mask.addRoundedRect(QRectF(261,96,1014,153),18,18)
            shade = self.light_shade
            p.fillPath(outline.subtracted(display_mask),QColor(3,6,18,shade) if shade>0 else QColor(186,212,255,-shade))
        p.resetTransform()
        def text(x,y,w,h,value,size,align=Qt.AlignLeft):
            font=QFont('Georgia' if size>30 else 'Consolas')
            font.setPixelSize(max(10,round(size*sy)))
            p.setFont(font)
            p.setPen(QColor('#fff1dc'))
            box=QRectF(x*sx,y*sy,w*sx,h*sy)
            p.drawText(box,align|Qt.AlignVCenter,p.fontMetrics().elidedText(value,Qt.ElideRight,int(box.width())))
        text(298,107,425,52,self.title,43)
        text(298,157,425,45,self.subtitle,32)
        text(274,202,94,46,self.time,27,Qt.AlignCenter)
        text(1171,202,94,46,self.end,27,Qt.AlignCenter)

    def paint_rhythm(self,p,sx,sy):
        # The supplied cabinet already has alpha. Replace only the printed
        # display and sliders, retaining its trim, scale labels and grille.
        self.paint_extended_panel(p)
        self.paint_switch(p)
        for _,(x,y,w,h) in self.controls[-10:]:
            # Sample blank brushed metal alongside each slot so the original
            # light gradient continues across the entire bank of faders.
            p.drawPixmap(QRectF(x,y,w,h),self.art,QRectF(x-13,y-self.extra_row,26,h))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor('#110c08'))
        p.drawRoundedRect(QRectF(273,123,993,130),12,12)
        for i,v in enumerate(self.levels):
            bars=min(12,round(v*12))
            for k in range(max(1,bars)):
                p.fillRect(QRectF(718+16*i,207-k*6.6,12,4.6),
                           QColor('#ffbb50' if k<9 else '#ffe49b') if bars else QColor('#84481c'))
        if not self.volume.value():
            p.setBrush(QColor(12,6,3,200))
            p.drawEllipse(QPointF(184,178),29,29)
        if self.state in ('PLAY','PAUSE','STOP'):
            x={'PLAY':629,'PAUSE':790,'STOP':952}[self.state]
            p.setBrush(QColor(255,176,68,70))
            p.drawRoundedRect(QRectF(x+7,280,124,47),6,6)
        p.resetTransform()
        def display(x,y,w,h,label,size,center=False):
            font=QFont('Consolas')
            font.setPixelSize(max(10,round(size*sy)))
            font.setBold(size>40)
            p.setFont(font)
            p.setPen(QColor('#ffc568'))
            box=QRectF(x*sx,y*sy,w*sx,h*sy)
            p.drawText(box,Qt.AlignCenter if center else Qt.AlignVCenter|Qt.AlignLeft,
                       p.fontMetrics().elidedText(label,Qt.ElideRight,int(box.width())))
        display(304,122,397,54,self.title,45)
        display(304,170,397,42,self.subtitle,33)
        display(277,213,101,41,self.time,29,True)
        display(1169,213,99,41,self.end,29,True)

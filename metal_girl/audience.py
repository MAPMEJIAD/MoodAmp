"""Seekable eye contact for orthographic stage cameras."""
from math import atan2, cos, degrees, radians, sin
from PySide6.QtGui import QVector3D


def contact(t, period, offset, hold):
    elapsed = (t + offset) % period
    x = max(0., min(1., elapsed/.44, (hold+.98-elapsed)/.54))
    return x*x*(3.-2.*x)


def sightline(torso, yaw, elevation):
    """Direction to the viewer in the moving chest frame."""
    y, e = radians(yaw), radians(elevation)
    ray = QVector3D(-sin(y)*cos(e), -cos(y)*cos(e), sin(e))
    v = torso.transposed().mapVector(ray)
    return degrees(atan2(-v.z(), -v.y())), degrees(atan2(v.x(), (v.y()**2+v.z()**2)**.5))

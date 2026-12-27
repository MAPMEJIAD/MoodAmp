"""Track-position-driven animation of the seated guitarist."""
import math

from PySide6.QtGui import QQuaternion

from .stage import Matrix, V, ease, limb, turn


# Measured fret positions on the supplied guitar, in guitar-local metres.
# Strings 6..1 run from the low E at the top to the high E at the bottom.
FRETS = (.609, .569, .534, .501, .469, .439, .412, .385)
# Palm centre, then index through little finger (fret, string). None is lifted.
# These are visual chord shapes. The audio analyser supplies timing, not pitch.
CHORDS = {
    'Am': (.555, ((1, 2), (2, 4), (2, 3), None)),
    'G':  (.538, ((2, 5), (3, 6), (3, 2), (3, 1))),
    'F':  (.543, ((1, 6), (2, 3), (3, 5), (3, 4))),
    'C5': (.493, ((3, 5), None, (5, 4), (5, 3))),
    'D5': (.437, ((5, 5), None, (7, 4), (7, 3))),
}
PROGRESSION = ('Am', 'G', 'F', 'C5', 'D5', 'F', 'G', 'Am')
FINGERS = ('Index', 'Middle', 'Ring', 'Little')


def chord_at(beat, rate):
    """Anticipate the upcoming downbeat by about a quarter second."""
    bar = math.floor(beat / 4)
    remaining = (bar + 1) * 4 - beat
    window = min(1.15, max(.38, .31 * rate))
    a, b = PROGRESSION[bar % len(PROGRESSION)], PROGRESSION[(bar+1) % len(PROGRESSION)]
    return a, b, ease(1 - remaining / window) if a != b else 0.


def stroke_at(beat, energy, active):
    # A stroke crosses the strings on the downbeat. The return is lighter.
    phase = beat * math.tau
    wave = math.sin(phase)
    drive = active * (.68 + .32 * min(1., energy))
    return drive * wave * (1.32 - .32 * wave * wave)


def glance(beat, rate):
    """Look at the fretboard for two bars, then out into the room."""
    cycle = (beat + 1.) % 24.
    span = min(2., max(.65, rate * .71))
    return ease(cycle / span) * ease((9.-cycle) / span)


def segment(start, end, new_start, new_end):
    """Map two bone endpoints exactly, scaling only along the bone."""
    d, q = end-start, new_end-new_start
    unit = d.normalized()
    stretch = q.length() / d.length() - 1.
    x, y, z = unit.toTuple()
    along = Matrix(1+stretch*x*x, stretch*x*y, stretch*x*z, 0.,
                   stretch*y*x, 1+stretch*y*y, stretch*y*z, 0.,
                   stretch*z*x, stretch*z*y, 1+stretch*z*z, 0.,
                   0., 0., 0., 1.)
    m = Matrix()
    m.translate(new_start)
    m.rotate(QQuaternion.rotationTo(unit, q.normalized()))
    m *= along
    m.translate(-start)
    return m


def translate(delta):
    m = Matrix()
    m.translate(delta)
    return m


def pivot_turn(point, axis, degrees):
    m = translate(point)
    m.rotate(degrees, axis)
    m.translate(-point)
    return m


class SeatedRig:
    def __init__(self, data):
        self.bones = list(data['names'])
        self.p = {k: V(*p) for k, p in zip(self.bones, data['pivot'])}
        self.tails = {k: V(*p) for k, p in zip(self.bones, data['tail'])}
        self.x, self.y, self.z = (V(*vec) for vec in data['guitar_basis'].T)
        self.ember = V(*data['ember'])
        self.eyes = [V(*pt) for pt in data['eyes']]
        self.shapes = {k: self.shape(k) for k in CHORDS}

    def shape(self, name):
        center, notes = CHORDS[name]
        dx = self.x * (center - .507)
        shape = {}
        for i, (finger, note) in enumerate(zip(FINGERS, notes)):
            start = self.p[finger+'1.L'] + dx
            if note is None:
                # The unused finger floats in front of the strings.
                tip = start - self.y*.046 + self.z*.043
            else:
                fret, string = note
                same = [j for j, other in enumerate(notes) if other and other[0] == fret]
                # Spread fingers stacked on the same fret without changing frets.
                spread = (sum(same)/len(same) - i) * .010
                x = min(FRETS[fret-1]-.004, max(FRETS[fret]+.004, FRETS[fret]+.014+spread))
                z = (string-3.5)*.0074
                tip = self.p['Guitar'] + self.x*x - self.y*.032 + self.z*z
            # Bend the finger outwards at the knuckles, then back to the board.
            delta = tip-start
            bow = .018 if name == 'F' and i == 0 else .025
            p1 = start + delta*.36 - self.y*bow + self.z*.006
            p2 = start + delta*.81 - self.y*(bow*.65) + self.z*.007
            shape[finger] = start, p1, p2, tip
        return dx, shape

    def fret(self, pose, beat, rate):
        prev, nxt, u = chord_at(beat, rate)
        dx0, a = self.shapes[prev]
        dx1, b = self.shapes[nxt]
        dx = dx0*(1.-u) + dx1*u
        elbow, wrist = self.p['Forearm.L'], self.p['Hand.L']
        shoulder = self.p['UpperArm.L']
        # Move the hand along the fretboard without stretching either arm bone.
        pose['Hand.L'] = translate(dx)
        pose['UpperArm.L'], pose['Forearm.L'] = limb(
            shoulder, elbow, wrist, Matrix(), pose['Hand.L'])
        for i in range(1, 4):
            pose[f'Thumb{i}.L'] = pose['Hand.L']
        for finger in FINGERS:
            targets = [p*(1.-u) + q*u - self.y*(.009*math.sin(math.pi*u)*j/3)
                       for j, (p, q) in enumerate(zip(a[finger], b[finger]))]
            for i in range(3):
                key = f'{finger}{i+1}.L'
                pose[key] = segment(self.p[key], self.tails[key], targets[i], targets[i+1])
        return prev if u < .5 else nxt

    def sample(self, seconds, beat, rate, energy, active, *, idle=False):
        breath = math.sin(seconds * 1.75)
        look = glance(beat, rate)
        nod = active * (1.25 + energy) * math.cos(beat * math.tau)
        spine = turn(Matrix(), self.p['Spine.4'].toTuple(), .48*breath)
        # Nodding pivots at the skull, leaving the vertical neck and the
        # independently skinned collar on the breathing torso.
        head = turn(spine, self.p['Head'].toTuple(), -1.5+17.*look+.4*breath+nod,
                    -.45*breath, -4.+18.*look+.85*math.sin(.63*seconds))
        pose = {'Spine.4': spine, 'Spine.5': spine, 'Neck': spine, 'Head': head, 'Jaw': head}
        chord = self.fret(pose, 0. if idle else beat, rate)
        # The picking forearm rests against the guitar. Rotate only the
        # hand about the fixed wrist in a plane parallel to the soundboard.
        stroke = stroke_at(beat, energy, active)
        pose['Hand.R'] = pivot_turn(self.p['Hand.R'], self.y, stroke*20.)
        identity = Matrix()
        return [pose.get(k, identity) for k in self.bones], head.map(self.ember), chord, look

"""Ready-made gym equipment, built from the simple parts in gear.py. Metres; the lifter usually faces +z."""
import numpy as np

from body import FORWARD, LEFT, UP, UPRIGHT
from gear import Group, turn_to, vec
from rig import rx, ry, rz, unit

PLATES = {25: (0.225, 0.058), 20: (0.225, 0.052), 15: (0.200, 0.046), 10: (0.1625, 0.038), 5: (0.115, 0.030), 2.5: (0.095, 0.022)}


class Placed:
    """Adds parts to a group in a local frame: origin plus rotation."""

    def __init__(self, group, at=(0, 0, 0), R=UPRIGHT):
        self.group, self.at, self.R = group, vec(at), R

    def go(self, p):
        return self.at + self.R @ vec(p)

    def box(self, size, at, rot=None, **o):
        self.group.box(size, self.go(at), self.R @ (UPRIGHT if rot is None else rot), **o)

    def beam(self, a, b, *r, **o):
        up = o.pop('up', (0, 1, 0))
        self.group.beam(self.go(a), self.go(b), *r, up=self.R @ vec(up), **o)

    def rod(self, a, b, *r, **o):
        self.group.rod(self.go(a), self.go(b), *r, **o)

    def tube(self, points, *r, **o):
        self.group.tube([self.go(p) for p in points], *r, **o)

    def lathe(self, profile, at, axis=(0, 1, 0), **o):
        self.group.lathe(profile, self.go(at), self.R @ vec(axis), **o)

    def plate(self, at, axis, **o):
        self.group.plate(self.go(at), self.R @ vec(axis), **o)

    def prism(self, at, axis, *r, **o):
        self.group.prism(self.go(at), self.R @ vec(axis), *r, **o)


# ---------------------------------------------------------------- free weights

def barbell(group, plates=(20, 20), grip=0.0145, shaft=0.655, sleeve=0.40, text=True):
    """A straight bar along x, centred on the group's origin, loaded the same on both sides."""
    group.rod((-shaft, 0, 0), (shaft, 0, 0), grip, 'steel', ghost=False)
    for side in (1, -1):
        x = shaft
        group.rod((side * x, 0, 0), (side * (x + 0.022), 0, 0), 0.034, 'chrome')
        group.rod((side * (x + 0.022), 0, 0), (side * (x + 0.022 + sleeve), 0, 0), 0.025, 'chrome')
        at = x + 0.028
        for i, kg in enumerate(plates):
            r, t = PLATES[kg]
            last = i == len(plates) - 1
            group.plate((side * (at + t / 2), 0, 0), (side, 0, 0), r=r, t=t, face=1 if last else None, text=f'{kg} KG' if last and text else None)
            at += t + 0.002
        group.lathe([(0.026, 0), (0.037, 0.002), (0.038, 0.03), (0.026, 0.034)], (side * at, 0, 0), (side, 0, 0), 'chrome')


def fixed_bar(group, plates=(10,), half=0.34):
    """A shorter bar for curls and rows."""
    barbell(group, plates, shaft=half, sleeve=0.20, text=False)


def ez_points(half=0.36):
    """The bends of a curl bar, in the x-y plane: angled grips either side of a flat middle."""
    side = [(0.055, 0.0), (0.155, 0.040), (0.225, 0.0), (half, 0.0)]
    return [(-x, y, 0) for x, y in reversed(side)] + [(x, y, 0) for x, y in side]


def ez_bar(group, plates=(10,)):
    half = 0.36
    group.tube(ez_points(half), 0.0145, 'steel', bend=0.03, ghost=False)
    for side in (1, -1):
        group.rod((side * half, 0, 0), (side * (half + 0.018), 0, 0), 0.034, 'chrome')
        group.rod((side * (half + 0.018), 0, 0), (side * (half + 0.20), 0, 0), 0.025, 'chrome')
        at = half + 0.024
        for kg in plates:
            r, t = PLATES[kg]
            group.plate((side * (at + t / 2), 0, 0), (side, 0, 0), r=r, t=t)
            at += t + 0.002
        group.lathe([(0.026, 0), (0.037, 0.002), (0.038, 0.03), (0.026, 0.034)], (side * at, 0, 0), (side, 0, 0), 'chrome')


def dumbbell(group, kg=14, axis=(0, 1, 0), at=(0, 0, 0), grip=0.0165):
    """A hex dumbbell with its handle along `axis`, centred on `at`."""
    a, at = unit(axis), vec(at)
    size = 0.050 + 0.0011 * kg
    length = 0.050 + 0.0018 * kg
    group.rod(at - a * 0.068, at + a * 0.068, grip, 'chrome', ghost=False)
    for side in (1, -1):
        group.prism(at + side * a * (0.066 + length / 2), a, size, length, 6, 'rubber', bevel=0.010)
        group.rod(at + side * a * (0.066 + length), at + side * a * (0.0675 + length), size * 0.42, 'iron', ghost=False)


def kettlebell(group, r=0.098):
    """Handle along x through the origin, bell hanging below it."""
    group.tube([(-0.060, -0.080, 0), (-0.066, -0.020, 0), (-0.048, 0, 0), (0.048, 0, 0), (0.066, -0.020, 0), (0.060, -0.080, 0)], 0.0165, 'iron', bend=0.022, ghost=False)
    profile = [(0.001, -r * 0.93), (r * 0.50, -r * 0.93)]
    profile += [(r * np.cos(a), r * np.sin(a)) for a in np.radians(np.arange(-58, 81, 9))] + [(0.001, r)]
    group.lathe(profile, (0, -0.080 - r * 0.86, 0), (0, 1, 0), 'iron', ghost=False)
    group.lathe([(0.030, 0), (0.052, 0.001), (0.052, 0.0035), (0.030, 0.0045)], (0, -0.080 - r * 0.86, r * 0.965), (0, 0, 1), 'brass', ghost=False)


# ---------------------------------------------------------------- benches

def bench(g, top=0.44, back=0.0, seat=0.0, z=0.0, width=0.29, back_length=0.86, seat_length=0.36, rollers=None, x=0.0):
    """An adjustable bench. The seat and backrest meet at (x, top, z); the backrest rises `back` degrees towards -z."""
    w = g.world
    thick = 0.065
    hinge = vec((x, top, z))
    lie = rx(back)                        # local -z runs up the backrest, local y is the pad's face
    centre = hinge + lie @ vec((0, -thick / 2, -back_length / 2 - 0.006))
    w.box((width, thick, back_length), centre, lie, 'pad', 0.022)
    tilt = rx(-seat)
    front = hinge + tilt @ vec((0, -thick / 2, seat_length / 2 + 0.006))
    w.box((width, thick, seat_length), front, tilt, 'pad', 0.022)
    # Frame
    spine_y = 0.17
    w.beam((x, spine_y, z - 0.66), (x, spine_y, z + 0.34), 0.055, 0.075)
    w.beam((x - 0.27, 0.035, z - 0.66), (x + 0.27, 0.035, z - 0.66), 0.055, 0.055)
    w.beam((x - 0.21, 0.035, z + 0.34), (x + 0.21, 0.035, z + 0.34), 0.055, 0.055)
    w.beam((x, 0.05, z - 0.66), (x, spine_y, z - 0.66), 0.055)
    w.beam((x, 0.05, z + 0.34), (x, spine_y, z + 0.34), 0.055)
    w.beam((x, spine_y, z + 0.03), (x, top - thick, z + 0.03), 0.05, 0.07)
    under = hinge + lie @ vec((0, -thick - 0.004, -back_length * 0.62))
    foot = vec((x, spine_y + 0.02, z - 0.30 if back > 12 else z - 0.48))
    w.beam(foot, under, 0.04, 0.05)
    w.beam(hinge + lie @ vec((0, -thick - 0.012, -0.06)), hinge + lie @ vec((0, -thick - 0.012, -back_length + 0.10)), 0.05, 0.022)
    for side in (1, -1):
        w.rod((x + side * 0.275, 0.022, z - 0.66), (x + side * 0.29, 0.022, z - 0.66), 0.024, 'rubber')
    return hinge, lie


def uprights(g, z, x=0.56, height=1.15, hook=0.95, foot=0.42):
    """Two posts with hooks for a bar."""
    w = g.world
    for side in (1, -1):
        w.beam((side * x, 0.03, z), (side * x, height, z), 0.06, 0.06)
        w.beam((side * x, 0.03, z - foot * 0.6), (side * x, 0.03, z + foot), 0.06, 0.05)
        w.box((0.05, 0.016, 0.075), (side * x, hook - 0.024, z + 0.062), None, 'steel', 0.005)
        w.box((0.05, 0.055, 0.014), (side * x, hook - 0.002, z + 0.095), None, 'steel', 0.005)
        w.box((0.066, 0.02, 0.066), (side * x, height + 0.008, z), None, 'brass', 0.006)
    w.beam((-x, 0.12, z), (x, 0.12, z), 0.05, 0.05)


# ---------------------------------------------------------------- cables

def stack(g, at, facing=FORWARD, height=2.15, width=0.40, lifted=4, name='stack', frame=True):
    """A weight stack between two posts. `name` is the moving group: track it straight up as the cable is pulled."""
    R = turn_to(facing)
    p = Placed(g.world, at, R)
    if frame:
        for side in (1, -1):
            p.beam((side * width / 2, 0.02, 0), (side * width / 2, height, 0), 0.055, 0.075)
            p.beam((side * width / 2, 0.025, -0.28), (side * width / 2, 0.025, 0.34), 0.055, 0.05)
        p.beam((-width / 2 - 0.028, height, 0), (width / 2 + 0.028, height, 0), 0.075, 0.07)
        p.beam((-width / 2, 0.06, 0), (width / 2, 0.06, 0), 0.06, 0.05)
    for side in (1, -1):
        p.rod((side * 0.105, 0.08, 0), (side * 0.105, height - 0.03, 0), 0.0085, 'chrome')
    plates, thick = 14, 0.030
    for i in range(plates - lifted):
        p.box((width - 0.10, thick - 0.004, 0.13), (0, 0.105 + i * thick, 0), None, m='iron', r=0.004)
    top = 0.105 + (plates - lifted) * thick
    move = Placed(g.group(name), at, R)
    for i in range(lifted):
        move.box((width - 0.10, thick - 0.004, 0.13), (0, top + i * thick, 0), None, m='iron', r=0.004)
    head = top + lifted * thick
    move.box((width - 0.13, 0.034, 0.10), (0, head + 0.006, 0), None, m='steel', r=0.006)
    move.rod((0, head, 0), (0, head + 0.06, 0), 0.013, 'chrome')
    move.rod((0.045, top + 0.0 * thick, 0.066), (0.045, top, 0.10), 0.008, 'brass')
    return {'top': p.go((0, height - 0.06, 0)), 'head': move.go((0, head + 0.06, 0)), 'frame': p}


def pulley(group, at, axle, r=0.048):
    """A grooved wheel turning on `axle`."""
    group.lathe([(0.008, -0.011), (r * 0.8, -0.011), (r, -0.009), (r, -0.006), (r * 0.9, -0.0015), (r * 0.9, 0.0015), (r, 0.006), (r, 0.009), (r * 0.8, 0.011), (0.008, 0.011)], at, axle, 'plastic')
    group.rod(vec(at) - unit(axle) * 0.018, vec(at) + unit(axle) * 0.018, 0.009, 'chrome')


def tower(g, at, facing, pulley_y, height=2.2, name='stack', lifted=4, reach=0.13):
    """A cable column with a pulley you can set to any height. Returns the point where the cable leaves the pulley."""
    info = stack(g, at, facing, height, name=name, lifted=lifted)
    p = info['frame']
    side = p.R @ LEFT
    out = p.go((0, pulley_y, reach))
    for s in (1, -1):
        p.rod((s * 0.15, 0.10, 0.055), (s * 0.15, height - 0.04, 0.055), 0.013, 'chrome')
    p.box((0.36, 0.085, 0.05), (0, pulley_y, 0.055), None, m='steel', r=0.008)
    for s in (1, -1):
        p.box((0.008, 0.075, 0.12), (s * 0.02, pulley_y, reach - 0.015), None, m='steel', r=0.003)
    pulley(g.world, out, side)
    pulley(g.world, p.go((0, height - 0.10, 0.0)), side)
    g.cable((name, info['head']), p.go((0, height - 0.10, 0.0)), r=0.0028)
    info.update(out=out, facing=unit(vec(facing)), side=side)
    return info


def straight_handle(group, half=0.23, grip=0.0145):
    """A pulldown or pushdown bar along x with a ring in the middle, cable attaching above the origin (+y)."""
    group.rod((-half, 0, 0), (half, 0, 0), grip, 'steel', ghost=False)
    for side in (1, -1):
        group.rod((side * half, 0, 0), (side * (half + 0.012), 0, 0), grip * 1.35, 'chrome', ghost=False)
    group.box((0.05, 0.034, 0.03), (0, 0.010, 0), None, 'chrome', 0.008, ghost=False)
    ring(group, (0, 0.045, 0))


def ring(group, at, normal=(1, 0, 0), r=0.018):
    """A carabiner-like link."""
    R = turn_to(normal)
    points = [vec(at) + R @ vec((np.cos(a) * r * 0.8, np.sin(a) * r * 1.3, 0)) for a in np.linspace(0, 2 * np.pi, 13)]
    group.tube(points, 0.0042, 'chrome', bend=0.0, ghost=False)


def d_handle(group, grip=0.0155, width=0.115, depth=0.11):
    """A stirrup: the hand grips the bar along y at the origin, straps meet at (0, 0, depth) towards the cable."""
    h = width / 2
    group.rod((0, -h, 0), (0, h, 0), grip, 'rubber', ghost=False)
    for side in (1, -1):
        group.tube([(0, side * h, 0), (0, side * (h + 0.004), 0.02), (0, side * 0.012, depth)], 0.0048, 'rope', bend=0.012, ghost=False)
    ring(group, (0, 0, depth + 0.018), (0, 1, 0))


def v_handle(group, apart=0.075, grip=0.0145, length=0.13, depth=0.13):
    """Two parallel grips (along y) joined towards the cable (+z)."""
    for side in (1, -1):
        x = side * apart
        group.rod((x, -length / 2, 0), (x, length / 2, 0), grip, 'steel', ghost=False)
        group.tube([(x, -length / 2, 0), (x, -length / 2, 0.02), (0, 0, depth)], 0.009, 'chrome', bend=0.015, ghost=False)
        group.tube([(x, length / 2, 0), (x, length / 2, 0.02), (0, 0, depth)], 0.009, 'chrome', bend=0.015, ghost=False)
    ring(group, (0, 0, depth + 0.016), (1, 0, 0))


# ---------------------------------------------------------------- frames to hang or push from

def pullup_station(g, height=2.18, z=0.0, half=0.62, back=0.75):
    """A bar to hang from, on two posts set behind the lifter."""
    w = g.world
    w.rod((-half, height, z), (half, height, z), 0.0155, 'steel', ghost=False)
    for side in (1, -1):
        x = side * half
        w.beam((x, 0.03, z - back), (x, height + 0.10, z - back), 0.07, 0.07)
        w.beam((x, height + 0.065, z - back), (x, height + 0.065, z + 0.04), 0.05, 0.06)
        w.beam((x, height, z), (x, height + 0.065, z), 0.04, 0.05)
        w.beam((x, 0.03, z - back - 0.30), (x, 0.03, z - back + 0.62), 0.07, 0.05)
        w.box((0.076, 0.02, 0.076), (x, height + 0.112, z - back), None, 'brass', 0.006)
    w.beam((-half, 0.30, z - back), (half, 0.30, z - back), 0.06, 0.06)
    w.beam((-half, height + 0.065, z - back), (half, height + 0.065, z - back), 0.06, 0.06)


def dip_station(g, height=1.28, apart=0.29, z=0.0, length=0.52):
    """Two parallel handles either side of the lifter, on a frame behind him."""
    w = g.world
    for side in (1, -1):
        x = side * apart
        w.rod((x, height, z - length * 0.62), (x, height, z + length * 0.38), 0.0175, 'steel', ghost=False)
        w.rod((x, height, z + length * 0.38), (x, height, z + length * 0.38 + 0.012), 0.022, 'brass', ghost=False)
        w.beam((x, 0.03, z - length * 0.62), (x, height + 0.01, z - length * 0.62), 0.065, 0.065)
        w.beam((x, 0.03, z - 0.75), (x, 0.03, z + 0.45), 0.065, 0.05)
    w.beam((-apart, 0.18, z - length * 0.62), (apart, 0.18, z - length * 0.62), 0.055, 0.055)
    w.beam((-apart, height - 0.25, z - length * 0.62), (apart, height - 0.25, z - length * 0.62), 0.055, 0.055)


def floor_mat(g, length=1.85, width=0.68, z=0.0, thick=0.012, x=0.0):
    g.world.box((width, thick, length), (x, thick / 2, z), None, 'mat', 0.005, ghost=False)
    return thick


def plyo_box(g, height=0.5, z=0.5, width=0.62, depth=0.5, x=0.0):
    w = g.world
    w.box((width, height, depth), (x, height / 2, z), None, 'wood', 0.006)
    for side in (1, -1):
        w.box((0.10, 0.032, 0.004), (x, height * 0.68, z + side * (depth / 2 + 0.0005)), None, 'iron', 0.0019)
    return height

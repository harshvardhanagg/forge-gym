"""A lifter you can pose in gym terms: plant the feet, lie on a bench, reach for a bar and hold it.

World axes: x is the lifter's left, y is up, z is where he faces when standing. Metres and degrees.
Directions given per side use (out, up, forward): "out" points away from the midline on both sides.
"""
import gzip
import json
import os

import numpy as np

from rig import Rig, align, axis_angle, blend, rx, ry, rz, to_quat, twist_about, two_bone, unit

HUMAN = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'form', 'data', 'human.bin'))
UP = np.array([0.0, 1.0, 0.0])
LEFT = np.array([1.0, 0.0, 0.0])
FORWARD = np.array([0.0, 0.0, 1.0])
SIDES = (('L', 1), ('R', -1))
UPRIGHT = np.eye(3)
SUPINE = rx(-90)   # on the back, head towards -z
PRONE = rx(90)     # face down, head towards +z


def read_bin(path):
    with open(path, 'rb') as handle:
        data = handle.read()
    if data[:2] == b'\x1f\x8b':
        data = gzip.decompress(data)
    size = int.from_bytes(data[4:8], 'little')
    return json.loads(data[8:8 + size]), data[8 + size:]


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def mix(a, b, t):
    return a + (b - a) * t


def slerp_dir(a, b, t):
    """Turn one direction into another at an even rate."""
    a, b = unit(a), unit(b)
    angle = np.arccos(np.clip(a @ b, -1, 1))
    if angle < 1e-6:
        return a
    return (np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle)


class Body(Rig):
    HAND = 0.093    # wrist to the middle of a held handle, measured along the hand
    PALM = 0.014    # palm thickness between the hand's bones and a handle's surface
    ANKLE = 0.091   # ankle height above the sole

    def __init__(self, path=HUMAN):
        header, blob = read_bin(path)
        super().__init__(header)
        self.header, self.mesh = header, {}
        for name in ('body', 'under', 'shoes', 'shorts'):
            part = header['parts'][name]
            n = part['count']
            grab = lambda key, kind, width: np.frombuffer(blob, kind, n * width, part[key]).reshape(n, width)  # noqa: E731,B023
            self.mesh[name] = {
                'position': np.array(part['min']) + grab('position', '<u2', 3) / 65535 * np.array(part['span']),
                'normal': grab('normal', 'i1', 3) / 127.0,
                'index': grab('skinIndex', 'u1', 4).astype(int), 'weight': grab('skinWeight', 'u1', 4) / 255.0,
            }
        self.flesh = {k: np.concatenate([self.mesh[m][k] for m in ('body', 'under', 'shoes')]) for k in ('position', 'normal', 'index', 'weight')}
        self.owner = self.flesh['index'][np.arange(len(self.flesh['index'])), self.flesh['weight'].argmax(axis=1)]
        self.upper = np.linalg.norm(self['lowerarm01.L'] - self['upperarm01.L'])
        self.fore = np.linalg.norm(self['wrist.L'] - self['lowerarm01.L'])
        self.thigh = np.linalg.norm(self['lowerleg01.L'] - self['upperleg01.L'])
        self.shank = np.linalg.norm(self['foot.L'] - self['lowerleg01.L'])
        self.ball = self['toe3-1.L'] - self['foot.L']
        self.grips = {}
        self.marks = {}

    # ---------------------------------------------------------------- trunk

    def trunk(self, hips, pelvis, chest=None, head=None, spread=(0.2, 0.45, 0.7, 0.9, 1.0)):
        """Start a pose. `hips` is the point midway between the hip joints; the rest are world rotations."""
        self.start(np.asarray(hips, float), pelvis)
        chest = pelvis if chest is None else chest
        self.spine(chest, head=chest if head is None else head, spread=spread)
        self.chest = chest
        self.bias = {'L': [0.0, 0.0], 'R': [0.0, 0.0]}
        self.hinges = {}
        self.missed = {}
        for s, _ in SIDES:
            self.blade(s, chest @ np.array([0.2 if s == 'L' else -0.2, -1, 0]))

    def way(self, s, out, up, forward, frame=None):
        """A direction in the chest's frame (or another one), mirrored for the right side."""
        return (self.chest if frame is None else frame) @ unit([out if s == 'L' else -out, up, forward])

    # ---------------------------------------------------------------- shoulders and arms

    def blades(self, retract=0.0, raise_=0.0):
        """Set both shoulder blades: pulled back (+) or reaching (-), and shrugged (+) or pulled down (-)."""
        for s, _ in SIDES:
            self.bias[s] = [retract, raise_]

    def blade(self, s, upper):
        """The shoulder blade follows the upper arm: about one degree for every two, once the arm passes 35 degrees."""
        sign = 1 if s == 'L' else -1
        out, up, fwd = self.chest.T @ upper
        raised = np.degrees(np.arccos(np.clip(-up, -1, 1)))
        lift = 26 * np.clip((raised - 35) / 145, 0, 1)
        reach = fwd * 16 * np.sin(np.radians(min(raised, 120))) + np.clip(-out * sign, 0, 1) * 14
        retract, extra = self.bias[s]
        clavicle = self.chest @ ry(sign * (retract - reach)) @ rz(sign * (lift + extra))
        self.set(f'clavicle.{s}', clavicle)
        self.set(f'shoulder01.{s}', clavicle @ rz(sign * lift * 0.9))
        return self.position(f'upperarm01.{s}')

    def _arm(self, s, shoulder, elbow, wrist, hand, pole):
        ru, re, rw = self[f'upperarm01.{s}'], self[f'lowerarm01.{s}'], self[f'wrist.{s}']
        bend = np.cross(elbow - shoulder, wrist - elbow)
        size = np.linalg.norm(bend)
        steady = unit(np.cross(elbow - shoulder, -(pole - unit(elbow - shoulder) * (pole @ unit(elbow - shoulder)))))
        hinge = steady if size < 1e-7 else unit(unit(bend) * min(size * 60, 1) + steady * max(1 - size * 60, 0))
        rest_hinge = np.cross(re - ru, rw - re)
        upper = align(re - ru, rest_hinge, elbow - shoulder, hinge)
        fore = align(rw - re, rest_hinge, wrist - elbow, hinge)
        self._twisted('upperarm', s, self.r(f'shoulder01.{s}'), upper, re - ru)
        spin = twist_about(fore.T @ hand, rw - re)
        self.set(f'lowerarm01.{s}', fore @ blend(np.eye(3), spin, 0.15))
        self.set(f'lowerarm02.{s}', fore @ blend(np.eye(3), spin, 0.65))
        self.set(f'wrist.{s}', hand)
        self.hinges[s] = hinge
        return elbow

    def reach(self, s, wrist, hand, elbow):
        """Place the wrist; `elbow` is the direction the elbow points, or a rule from `square`."""
        upper = wrist - self.position(f'upperarm01.{s}')
        for _ in range(5):
            shoulder = self.blade(s, unit(upper))
            pole = elbow(shoulder, wrist) if callable(elbow) else elbow
            joint = two_bone(shoulder, wrist, self.upper, self.fore, pole)
            upper = joint - shoulder
        self.missed[f'hand.{s}'] = max(0.0, np.linalg.norm(wrist - shoulder) - (self.upper + self.fore))
        return self._arm(s, shoulder, joint, wrist, hand, pole)

    def stretched(self, s, direction, soft=5.0):
        """Where the wrist ends up with the arm reaching along a direction and `soft` degrees left in the elbow."""
        direction = unit(direction)
        shoulder = self.blade(s, direction)
        return shoulder + direction * np.sqrt(self.upper ** 2 + self.fore ** 2 + 2 * self.upper * self.fore * np.cos(np.radians(soft)))

    def square(self, normal, prefer, blend=1.0):
        """A rule for `reach`: swing the elbow until the forearm has no slope along `normal`, on the side nearest `prefer`."""
        normal, prefer = unit(normal), unit(prefer)

        def rule(shoulder, wrist):
            line = wrist - shoulder
            dist = np.clip(np.linalg.norm(line), 1e-4, (self.upper + self.fore) * 0.9999)
            d = unit(line)
            along = (self.upper ** 2 - self.fore ** 2 + dist ** 2) / (2 * dist)
            out = np.sqrt(max(self.upper ** 2 - along ** 2, 1e-9))
            e1 = unit(prefer - d * (prefer @ d))
            e2 = np.cross(d, e1)
            k = (wrist - shoulder - d * along) @ normal / out
            size, base = np.hypot(e1 @ normal, e2 @ normal), np.arctan2(e2 @ normal, e1 @ normal)
            if size < 1e-6:
                return e1
            off = np.arccos(np.clip(k / size, -1, 1))
            turn = min((base + off, base - off), key=lambda a: abs((a + np.pi) % (2 * np.pi) - np.pi))
            turn = ((turn + np.pi) % (2 * np.pi) - np.pi) * blend
            return e1 * np.cos(turn) + e2 * np.sin(turn)
        return rule

    def hold(self, s, point, axis, along, palm, elbow, radius=0.0145, thumb='around', fingers=True, deep=0.0, wrist=0.0):
        """Grip a handle at `point`. `palm` is where the palm faces and `along` runs from wrist to knuckles.

        Pass along=None to let the hand turn freely round the handle and stay in line with the forearm, as it does on a bar that
        can rotate; `wrist` then bends it back by that many degrees. `deep` seats the handle nearer the wrist.
        """
        if along is None:
            axis = unit(axis)
            hint = unit(palm - axis * (palm @ axis))
            along = unit(np.cross(axis, hint)) * np.sign(np.cross(axis, hint) @ (np.asarray(point) - self.position(f'upperarm01.{s}')) or 1)
            for _ in range(6):
                fore = self._fore(s, np.asarray(point), along, palm, elbow, radius, deep)
                flat = fore - axis * (fore @ axis)
                if np.linalg.norm(flat) < 1e-3:
                    break
                flat = unit(flat)
                palm = np.cross(axis, flat)
                palm = palm if palm @ hint > 0 else -palm
                bent = axis_angle(np.cross(flat, palm), -wrist)
                along, palm = bent @ flat, bent @ palm
                hint = palm
        hand = self.hand_rotation(s, along, palm)
        along, palm = hand @ self.hand[s][0], hand @ self.hand[s][1]
        joint = self.reach(s, np.asarray(point) - along * (self.HAND - deep) - palm * (self.PALM + radius), hand, elbow)
        if fingers:
            self.wrap(s, point, axis, radius, thumb)
        return joint

    def _fore(self, s, point, along, palm, elbow, radius, deep):
        """Forearm direction this grip would give."""
        wrist = point - along * (self.HAND - deep) - palm * (self.PALM + radius)
        upper = wrist - self.position(f'upperarm01.{s}')
        for _ in range(3):
            shoulder = self.blade(s, unit(upper))
            joint = two_bone(shoulder, wrist, self.upper, self.fore, elbow(shoulder, wrist) if callable(elbow) else elbow)
            upper = joint - shoulder
        return unit(wrist - joint)

    def bend(self, s, upper, toward, elbow, turn=90, wrist=(0, 0), radius=0.0145, thumb='around', grip=True):
        """Pose an arm by angles. The upper arm points along `upper`; the elbow bends the forearm `toward` a direction.

        turn: 90 palm up (supinated), 0 thumb up (neutral), -90 palm down. wrist: (curled towards the palm, towards the thumb).
        Returns where the handle sits: its centre, its axis, and the hand's (along, palm).
        """
        sign = 1 if s == 'L' else -1
        upper = unit(upper)
        shoulder = self.blade(s, upper)
        toward = unit(toward - upper * (toward @ upper))
        hinge = np.cross(upper, toward)
        fore = upper * np.cos(np.radians(elbow)) + toward * np.sin(np.radians(elbow))
        inside = np.cross(hinge, fore)                     # flexor side of the forearm
        palm = np.cos(np.radians(turn)) * sign * hinge + np.sin(np.radians(turn)) * inside
        thumb_side = np.cross(palm, fore) * sign
        along = axis_angle(np.cross(fore, palm), wrist[0]) @ fore
        palm = axis_angle(np.cross(fore, palm), wrist[0]) @ palm
        along = axis_angle(np.cross(along, thumb_side), wrist[1]) @ along
        joint = shoulder + upper * self.upper
        hand = self.hand_rotation(s, along, palm)
        self._arm(s, shoulder, joint, joint + fore * self.fore, hand, -toward)
        return self.handle(s, radius, thumb if grip else None)

    def handle(self, s, radius=0.0145, thumb='around', slant=12):
        """Close the hand on a handle lying naturally across the palm. Returns centre, axis (towards the thumb), frame."""
        hand, (along, palm) = self.r(f'wrist.{s}'), self.hand[s]
        along, palm = hand @ along, hand @ palm
        across = np.cross(palm, along) * (1 if s == 'L' else -1)   # towards the thumb
        axis = unit(across * np.cos(np.radians(slant)) + along * np.sin(np.radians(slant)))
        point = self.position(f'wrist.{s}') + along * self.HAND + palm * (self.PALM + radius)
        if thumb:
            self.wrap(s, point, axis, radius, thumb)
        return point, axis, np.stack([np.cross(axis, palm), axis, palm], axis=1)

    def wrap(self, s, point, axis, radius, thumb='around'):
        """Close the fingers. The same hold is only solved once."""
        hand = self.r(f'wrist.{s}')
        local = hand.T @ (np.asarray(point) - self.position(f'wrist.{s}'))
        turn = hand.T @ unit(axis)
        turn = turn * np.sign(turn[np.abs(turn).argmax()])
        key = (s, thumb, round(radius, 4), *np.round(local * 500).astype(int), *np.round(turn * 50).astype(int))
        names = [f'finger{f}-{k}.{s}' for f in range(1, 6) for k in range(1, 4)]
        if key not in self.grips:
            self.grip(s, np.asarray(point, float), axis, radius, thumb=thumb)
            self.grips[key] = [hand.T @ self.r(n) for n in names]
        for n, turn in zip(names, self.grips[key]):
            self.set(n, hand @ turn)

    def flat(self, s, spot, fingers, normal, elbow, curl=0.0):
        """Palm flat on a surface at `spot` (under the middle of the palm)."""
        normal = unit(normal)
        fingers = unit(fingers - normal * (np.asarray(fingers) @ normal))
        hand = self.hand_rotation(s, fingers, -normal)
        joint = self.reach(s, np.asarray(spot) - fingers * 0.062 + normal * 0.030, hand, elbow)
        self.open(s, curl)
        return joint

    def open(self, s, curl=0.0, spread=3.0):
        """Straighten the fingers, then curl them evenly by this much."""
        hand, (along, palm) = self.r(f'wrist.{s}'), self.hand[s]
        across = np.cross(along, palm)
        for f in range(2, 6):
            fan = axis_angle(palm, spread * (3.5 - f) * (1 if s == 'L' else -1))
            for k in range(3):
                name = f'finger{f}-{k + 1}.{s}'
                tip = self[f'finger{f}-{k + 2}.{s}'] if k < 2 else self.tails[self.id[name]]
                rest = unit(tip - self[name])
                angle = np.degrees(np.arctan2(rest @ palm, rest @ along))
                self.set(name, hand @ fan @ axis_angle(across, curl * (k + 1) - angle))
        for k in range(3):
            self.set(f'finger1-{k + 1}.{s}', hand @ axis_angle(across, curl * 0.5))

    def fist(self, s):
        self.fingers(s, (62, 82, 50), thumb=((18, 8), (30, 0), (30, 0)))

    # ---------------------------------------------------------------- legs and feet

    def foot(self, s, x, z, toes=0.0, heel=0.0, y=0.0, pitch=0.0):
        """A shoe on a surface at height y. `heel` lifts the heel with the toes still flat; `pitch` tilts the whole foot toe-up.

        x and z place the ankle of the flat foot. Returns what `stand` and `leg` need.
        """
        sign = 1 if s == 'L' else -1
        turn = ry(sign * (toes - self.foot_yaw))
        ahead = ry(sign * toes) @ FORWARD
        side = np.cross(UP, ahead)
        ankle = np.array([sign * x, y + self.ANKLE, z])
        ball = self.ball * [sign, 1, 1]
        toe = turn
        if heel:
            pivot = ankle + turn @ ball
            tip = axis_angle(side, heel)
            ankle, turn = pivot + tip @ (ankle - pivot), tip @ turn
        if pitch:
            pivot = ankle - UP * self.ANKLE - ahead * 0.035
            tip = axis_angle(side, -pitch)
            ankle, turn, toe = pivot + tip @ (ankle - pivot), tip @ turn, tip @ toe
        return {'ankle': ankle, 'turn': turn, 'toe': toe, 'ahead': ahead, 'sign': sign}

    def leg_to(self, s, foot, knee=None, track=None):
        """Reach a foot placement. The knee points along `knee`, or stays in the foot's own line when `track` is given (metres inwards)."""
        pole = foot['ahead'] if knee is None else knee
        if track is not None:
            pole = self._knee_line(s, foot, track)
        self.missed[f'foot.{s}'] = max(0.0, np.linalg.norm(foot['ankle'] - self.position(f'upperleg01.{s}')) - (self.thigh + self.shank))
        joint = self.leg(s, foot['ankle'], foot['turn'], pole)
        self.set(f'toe3-1.{s}', foot['toe'])
        return joint

    def _knee_line(self, s, foot, inward=0.0):
        """Aim the knee so it travels over the foot's line, or `inward` of it."""
        hip, ankle, ahead, sign = self.position(f'upperleg01.{s}'), foot['ankle'], foot['ahead'], foot['sign']
        outward = np.cross(UP, ahead)
        aim = lambda extra: ry(sign * extra) @ ahead  # noqa: E731
        off = lambda extra: (two_bone(hip, ankle, self.thigh, self.shank, aim(extra)) - ankle) @ outward * sign + inward  # noqa: E731
        line = np.linalg.norm(ankle - hip)
        bent = 180 - np.degrees(np.arccos(np.clip((self.thigh ** 2 + self.shank ** 2 - line ** 2) / (2 * self.thigh * self.shank), -1, 1)))
        lo, hi = -40.0, 24.0 * smooth(bent / 62)
        if off(hi) < 0:
            return aim(hi)
        for _ in range(18):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if off(mid) < 0 else (lo, mid)
        return aim(mid)

    def leg_by(self, s, flex=0.0, out=0.0, turn=0.0, knee=0.0, ankle=0.0, toes=0.0, frame=None):
        """Pose a leg by joint angles in the pelvis frame. flex: thigh forward, out: away from the midline, turn: knee outwards."""
        frame = self.r('root') if frame is None else frame
        sign = 1 if s == 'L' else -1
        f, o = np.radians(flex), np.radians(out)
        down = np.array([sign * np.sin(o), -np.cos(f) * np.cos(o), np.sin(f) * np.cos(o)])
        hinge = axis_angle(down, -sign * turn) @ unit(LEFT - down * down[0])
        down, hinge = frame @ down, frame @ hinge
        hip = self.position(f'upperleg01.{s}')
        shin = down * np.cos(np.radians(knee)) + np.cross(hinge, down) * np.sin(np.radians(knee))
        joint = hip + down * self.thigh
        end = joint + shin * self.shank
        rh, rk, ra = self[f'upperleg01.{s}'], self[f'lowerleg01.{s}'], self[f'foot.{s}']
        thigh, shank = align(rk - rh, LEFT, down, hinge), align(ra - rk, LEFT, shin, hinge)
        self._twisted('upperleg', s, self.r(f'pelvis.{s}'), thigh, rk - rh)
        foot = shank @ rx(-ankle)
        self.set(f'lowerleg01.{s}', shank)
        self.set(f'lowerleg02.{s}', shank)
        self.set(f'foot.{s}', foot)
        self.set(f'toe3-1.{s}', foot @ rx(-toes))
        return joint, end

    # ---------------------------------------------------------------- whole-body set-ups

    def stand(self, feet, pelvis, chest=None, head=None, knee=6.0, z=0.0, x=0.0, track=0.0, spread=(0.2, 0.45, 0.7, 0.9, 1.0)):
        """Both feet planted, hips at the height that gives this knee bend. feet: {'L': foot(...), 'R': foot(...)}."""
        reach = np.sqrt(self.thigh ** 2 + self.shank ** 2 + 2 * self.thigh * self.shank * np.cos(np.radians(knee)))
        centre = (self['upperleg01.L'] + self['upperleg01.R']) / 2
        tops = []
        for s, _ in SIDES:
            hip = np.array([x, 0, z]) + pelvis @ (self[f'upperleg01.{s}'] - centre)
            gap = feet[s]['ankle'] - hip
            tops.append(feet[s]['ankle'][1] - (hip[1]) + np.sqrt(max(reach ** 2 - gap[0] ** 2 - gap[2] ** 2, 1e-6)))
        self.trunk((x, min(tops), z), pelvis, chest, head, spread)
        for s, _ in SIDES:
            self.leg_to(s, feet[s], track=track)

    MASS = (('head', 'neck01', 0.08), ('neck01', 'spine04', 0.30), ('spine04', 'root', 0.135),
            ('upperarm01', 'lowerarm01', 0.028), ('lowerarm01', 'wrist', 0.016), ('wrist', 'finger3-1', 0.007),
            ('upperleg01', 'lowerleg01', 0.142), ('lowerleg01', 'foot', 0.043), ('foot', 'toe3-1', 0.014))

    def centre_of_mass(self, loads=(), weight=80.0):
        """Balance point of the body plus any (mass, position) loads."""
        self.settle()
        total, moment = 0.0, np.zeros(3)
        for a, b, share in self.MASS:
            pairs = [(a, b)] if a in self.id else [(f'{a}.{s}', f'{b}.{s}') for s, _ in SIDES]
            for p, q in pairs:
                k = 0.43 if p[0] in 'ulf' or p.startswith('wrist') else 0.5
                moment += share * weight * (self.position(p) * (1 - k) + self.position(q) * k)
                total += share * weight
        for mass, at in loads:
            moment += mass * np.asarray(at)
            total += mass
        return moment / total

    def balance(self, build, z, over=0.055, rounds=4):
        """Shift the hips front to back until the balance point sits over the middle of the feet.

        build(z) poses everything with the hips at z and returns (result, loads).
        """
        for _ in range(rounds):
            result, loads = build(z)
            miss = self.centre_of_mass(loads)[2] - over
            if abs(miss) < 0.0006:
                break
            z -= miss / 0.9
        return result

    def lie(self, top, z, arch=0.0, nod=0.0, face=SUPINE, sink=0.012):
        """On the back on a pad whose surface is at height `top`, hips at z, both the seat and the upper back touching.

        arch: how far the lower back lifts, in degrees between pelvis and chest. nod: head tilt from flat.
        """
        key = ('lie', round(top, 3), round(arch, 2), round(nod, 2))
        down = -UP

        def pose(share, y):
            pelvis, chest = face @ rx(arch * share), face @ rx(-arch * (1 - share))
            self.trunk((0, y, z), pelvis, chest, head=face @ rx(nod))
            self.settle()

        if key not in self.marks:
            lo, hi = -1.2, 2.0
            for _ in range(22):
                mid = (lo + hi) / 2
                pose(mid, top + 0.1)
                gap = self.touch(self.back(), down) - self.touch(self.seat(), down)      # + when the back hangs lower
                lo, hi = (mid, hi) if gap > 0 else (lo, mid)
            pose(mid, top + 0.1)
            self.marks[key] = (mid, top + 0.1 + (top - sink + self.touch(self.seat(), down)))
        share, y = self.marks[key]
        pose(share, y)
        self.lying = (share, y)

    def press_onto(self, *pads, sink=0.014):
        """Slide the whole body (no turning) until each patch of skin rests on its pad.

        pads: (a point on the pad's surface, the direction the pad faces, skin patch). One pad moves the body straight onto it;
        two or three are solved together.
        """
        rows, gaps = [], []
        for spot, facing, patch in pads:
            n = unit(facing)
            rows.append(n)
            gaps.append(np.asarray(spot) @ n - sink + self.touch(patch, -n))
        self.shift(np.linalg.lstsq(np.array(rows), np.array(gaps), rcond=None)[0])

    def sit(self, seat, back=None, lean=0.0, arch=0.0, nod=None, seat_tilt=0.0, z=0.0, sink=0.016, x=0.0):
        """Sit on a pad whose surface is at height `seat`, optionally against a backrest.

        back: (point on the backrest, degrees it leans from upright). Without one, `z` places the hips and `lean` tilts the trunk
        (forward is +). arch: lower-back curve. nod: head tilt relative to the trunk; by default the eyes stay level.
        """
        tilt = -back[1] if back is not None else lean
        pelvis, chest = rx(tilt + arch * 0.45), rx(tilt - arch * 0.55)
        head = rx(tilt * 0.25 if nod is None else tilt + nod)
        self.trunk((x, seat + 0.10, z), pelvis, chest, head=head)
        for s, _ in SIDES:
            self.leg_by(s, flex=88 + tilt + arch * 0.45, knee=85)
        self.settle()
        face = rx(-seat_tilt) @ UP
        pads = [((x, seat, z), face, self.seat())]
        if back is not None:
            pads.append((back[0], rx(-back[1]) @ FORWARD, self.back()))
        self.press_onto(*pads, sink=sink if back is None else 0.010)
        self.seated = self.root_position.copy()

    # ---------------------------------------------------------------- measuring

    def joint(self, name):
        return self.position(name)

    def elbow_angle(self, s='L'):
        return self._between(f'upperarm01.{s}', f'lowerarm01.{s}', f'wrist.{s}')

    def knee_angle(self, s='L'):
        return self._between(f'upperleg01.{s}', f'lowerleg01.{s}', f'foot.{s}')

    def _between(self, a, b, c):
        p, q = self.position(b) - self.position(a), self.position(c) - self.position(b)
        return np.degrees(np.arccos(np.clip(unit(p) @ unit(q), -1, 1)))

    def arm_out(self, s='L'):
        """Angle between the upper arm and the side of the trunk."""
        upper = self.position(f'lowerarm01.{s}') - self.position(f'upperarm01.{s}')
        return np.degrees(np.arccos(np.clip(unit(upper) @ (self.chest @ -UP), -1, 1)))

    def hip_angle(self, s='L'):
        """0 standing straight, 90 with the thigh level in a chair."""
        thigh = self.position(f'lowerleg01.{s}') - self.position(f'upperleg01.{s}')
        return np.degrees(np.arccos(np.clip(unit(thigh) @ (self.r('root') @ -UP), -1, 1)))

    def lean(self):
        """Forward lean of the trunk from vertical."""
        line = self.position('neck01') - (self.position('upperleg01.L') + self.position('upperleg01.R')) / 2
        return np.degrees(np.arctan2(line[2], line[1]))

    def wrist_bend(self, s='L'):
        """Angle between the forearm and the hand; 0 is a straight wrist."""
        fore = unit(self.position(f'wrist.{s}') - self.position(f'lowerarm01.{s}'))
        return np.degrees(np.arccos(np.clip(fore @ (self.r(f'wrist.{s}') @ self.hand[s][0]), -1, 1)))

    def forearm_turn(self, s='L'):
        """90 palm up, 0 neutral, -90 palm down, relative to the elbow's hinge. Read with the wrist straightened, so its bend does not count."""
        sign = 1 if s == 'L' else -1
        fore = unit(self.position(f'wrist.{s}') - self.position(f'lowerarm01.{s}'))
        hinge = self.hinges[s]
        along, palm = (self.r(f'wrist.{s}') @ v for v in self.hand[s])
        palm = axis_angle(np.cross(along, fore) + 1e-9, self.wrist_bend(s)) @ palm
        return np.degrees(np.arctan2(palm @ np.cross(hinge, fore), palm @ hinge * sign))

    # ---------------------------------------------------------------- skin contact

    def skinned(self, pick=None):
        m = self.flesh
        pick = slice(None) if pick is None else pick
        return self.skin(m['position'][pick], m['index'][pick], m['weight'][pick])

    def region(self, name, bones, test=None):
        """Remember a patch of skin: vertices owned by these bones, optionally filtered by rest position and normal."""
        if name not in self.marks:
            owned = np.isin(self.owner, [self.id[b] for b in bones if b in self.id])
            if test is not None:
                owned &= test(self.flesh['position'], self.flesh['normal'])
            self.marks[name] = np.where(owned)[0]
        return self.marks[name]

    def back(self):
        return self.region('back', ('spine01', 'spine02', 'spine03', 'spine04', 'clavicle.L', 'clavicle.R', 'shoulder01.L', 'shoulder01.R'),
                           lambda p, n: (n[:, 2] < -0.5) & (np.abs(p[:, 0]) < 0.17) & (p[:, 1] < 1.46))

    def seat(self):
        return self.region('seat', ('root', 'spine05', 'pelvis.L', 'pelvis.R', 'upperleg01.L', 'upperleg01.R'), lambda p, n: (n[:, 2] < -0.1) & (p[:, 1] < 1.02))

    def front(self):
        return self.region('front', ('spine01', 'spine02', 'clavicle.L', 'clavicle.R'), lambda p, n: (n[:, 2] > 0.5) & (np.abs(p[:, 0]) < 0.17))

    def limb(self, *bones):
        return self.region(' '.join(bones), bones)

    def touch(self, pick, direction, soft=4):
        """How far this patch of skin reaches along a direction (the `soft` furthest points are averaged)."""
        reach = self.skinned(pick) @ unit(direction)
        return float(np.sort(reach)[-soft:].mean())

    def surface(self, a, b, t, direction, slab=0.02):
        """The skin point beside a bone: at fraction t from joint a to joint b, on the side facing `direction`."""
        p, q = self.position(a), self.position(b)
        centre, line = p + (q - p) * t, unit(q - p)
        direction = unit(direction - line * (np.asarray(direction) @ line))
        rel = self.skinned() - centre
        lateral = rel - (rel @ direction)[:, None] * direction
        near = np.linalg.norm(lateral, axis=1) < slab
        near &= (rel @ direction) < 0.16
        return centre + direction * (rel[near] @ direction).max()

    def shift(self, offset):
        self.root_position = self.root_position + np.asarray(offset, float)

"""Posing for the lifter: forward kinematics, limb IK, grips and skinning.

Every bone is described by its world rotation, where identity is the rest pose. x is the lifter's left,
y is up and z is forward. Angles are in degrees at the API and radians inside.
"""
import numpy as np


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def axis_angle(axis, degrees):
    x, y, z = unit(axis)
    a = np.radians(degrees)
    c, s, t = np.cos(a), np.sin(a), 1 - np.cos(a)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def rx(d): return axis_angle((1, 0, 0), d)
def ry(d): return axis_angle((0, 1, 0), d)
def rz(d): return axis_angle((0, 0, 1), d)


def frame(primary, secondary):
    a = unit(primary)
    b = unit(secondary - a * np.dot(secondary, a))
    return np.stack([a, b, np.cross(a, b)], axis=1)


def align(primary_rest, secondary_rest, primary, secondary):
    return frame(primary, secondary) @ frame(np.asarray(primary_rest, float), np.asarray(secondary_rest, float)).T


def to_quat(m):
    q = np.empty(4)
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q[:] = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
        q[i], q[j], q[k], q[3] = s / 4, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s, (m[k, j] - m[j, k]) / s
    return q / np.linalg.norm(q)


def from_quat(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def blend(a, b, t):
    """Spherical interpolation between two rotations."""
    qa, qb = to_quat(a), to_quat(b)
    d = np.dot(qa, qb)
    if d < 0:
        qb, d = -qb, -d
    if d > 0.9995:
        return from_quat(qa + t * (qb - qa))
    o = np.arccos(d)
    return from_quat((np.sin((1 - t) * o) * qa + np.sin(t * o) * qb) / np.sin(o))


def twist_about(rotation, axis):
    """The part of a rotation that spins around an axis."""
    q = to_quat(rotation)
    v = np.dot(q[:3], unit(axis)) * unit(axis)
    q = np.array([*v, q[3]])
    n = np.linalg.norm(q)
    return np.eye(3) if n < 1e-8 else from_quat(q / n)


def two_bone(root, target, upper, lower, pole):
    """Middle joint position for a two-segment limb, bending towards the pole direction."""
    line = target - root
    dist = np.clip(np.linalg.norm(line), abs(upper - lower) + 1e-5, (upper + lower) * 0.99995)
    d = unit(line)
    along = (upper ** 2 - lower ** 2 + dist ** 2) / (2 * dist)
    out = np.sqrt(max(upper ** 2 - along ** 2, 0))
    side = unit(pole - d * np.dot(pole, d))
    return root + d * along + side * out


class Rig:
    def __init__(self, meta):
        self.names, self.parents = meta['bones'], meta['parents']
        self.rest = np.array(meta['heads'], float)
        self.tails = np.array(meta['tails'], float)
        self.id = {n: i for i, n in enumerate(self.names)}
        self.hand = {s: self._hand_frame(s) for s in 'LR'}
        toe, ankle = self['toe3-1.L'], self['foot.L']
        self.foot_yaw = np.degrees(np.arctan2(toe[0] - ankle[0], toe[2] - ankle[2]))

    def __getitem__(self, name):
        return self.rest[self.id[name]]

    def _hand_frame(self, s):
        wrist, middle = self[f'wrist.{s}'], self[f'finger3-1.{s}']
        along = unit(middle - wrist)
        across = self[f'finger2-1.{s}'] - self[f'finger5-1.{s}']
        palm = unit(np.cross(along, across))
        tip = self.tails[self.id[f'finger3-3.{s}']] - middle
        return along, palm if np.dot(palm, tip - along * np.dot(tip, along)) > 0 else -palm

    def start(self, pelvis_position, pelvis_rotation):
        """A fresh pose: hip centre position and pelvis orientation."""
        self.rot = np.tile(np.eye(3), (len(self.names), 1, 1))
        self.done = np.zeros(len(self.names), bool)
        centre = (self['upperleg01.L'] + self['upperleg01.R']) / 2
        self.root_position = pelvis_position + pelvis_rotation @ (self.rest[0] - centre)
        self.set('root', pelvis_rotation)
        for s in 'LR':
            self.set(f'pelvis.{s}', pelvis_rotation)

    def set(self, name, rotation):
        self.rot[self.id[name]] = rotation
        self.done[self.id[name]] = True

    def r(self, name):
        return self.rot[self.id[name]]

    def settle(self):
        """Bones nobody posed follow their parent."""
        for i, p in enumerate(self.parents):
            if not self.done[i] and p >= 0:
                self.rot[i] = self.rot[p]

    def position(self, name):
        chain, i = [], self.id[name]
        while i > 0:
            chain.append(i)
            i = self.parents[i]
        p = self.root_position.copy()
        for i in reversed(chain):
            parent = self.parents[i]
            p = p + self.rot[parent] @ (self.rest[i] - self.rest[parent])
        return p

    def spine(self, chest, neck=None, head=None, spread=(0.2, 0.45, 0.7, 0.9, 1.0)):
        pelvis = self.r('root')
        for bone, t in zip(('spine05', 'spine04', 'spine03', 'spine02', 'spine01'), spread):
            self.set(bone, blend(pelvis, chest, t))
        head = chest if head is None else head
        for bone, t in zip(('neck01', 'neck02', 'neck03', 'head'), (0.25, 0.5, 0.78, 1.0)):
            self.set(bone, blend(chest, head, t))
        self.set('jaw', head)

    def leg(self, s, ankle, foot_rotation, knee_pole):
        hip = self.position(f'upperleg01.{s}')
        rh, rk, ra = self[f'upperleg01.{s}'], self[f'lowerleg01.{s}'], self[f'foot.{s}']
        knee = two_bone(hip, ankle, np.linalg.norm(rk - rh), np.linalg.norm(ra - rk), knee_pole)
        hinge = np.cross(knee - hip, ankle - knee)
        straight = np.cross(knee_pole, ankle - hip)
        size = np.linalg.norm(hinge)
        hinge = unit(straight) if size < 1e-6 else unit(unit(hinge) * min(size * 40, 1) + unit(straight) * max(1 - size * 40, 0))
        rest_hinge = np.array([1.0, 0, 0])
        thigh = align(rk - rh, rest_hinge, knee - hip, hinge)
        shank = align(ra - rk, rest_hinge, ankle - knee, hinge)
        self._twisted('upperleg', s, self.r(f'pelvis.{s}'), thigh, rk - rh)
        spin = twist_about(shank.T @ foot_rotation, ra - rk)
        self.set(f'lowerleg01.{s}', shank)
        self.set(f'lowerleg02.{s}', shank @ blend(np.eye(3), spin, 0.5))
        self.set(f'foot.{s}', foot_rotation)
        self.set(f'toe3-1.{s}', foot_rotation)
        return knee

    def _twisted(self, bone, s, parent, rotation, axis):
        """Spread a limb's twist over its two segments so the skin does not pinch."""
        spin = twist_about(parent.T @ rotation, axis)
        self.set(f'{bone}01.{s}', rotation @ blend(np.eye(3), spin, 0.5).T)
        self.set(f'{bone}02.{s}', rotation)

    def shoulder(self, s, chest, retract=0, elevate=0):
        sign = 1 if s == 'L' else -1
        turn = ry(sign * retract) @ rz(sign * elevate)
        self.set(f'clavicle.{s}', chest @ turn)
        self.set(f'shoulder01.{s}', chest @ turn)

    def arm(self, s, wrist, hand_rotation, elbow_pole):
        shoulder = self.position(f'upperarm01.{s}')
        ru, re, rw = self[f'upperarm01.{s}'], self[f'lowerarm01.{s}'], self[f'wrist.{s}']
        elbow = two_bone(shoulder, wrist, np.linalg.norm(re - ru), np.linalg.norm(rw - re), elbow_pole)
        rest_hinge = np.cross(re - ru, rw - re)
        hinge = np.cross(elbow - shoulder, wrist - elbow)
        upper = align(re - ru, rest_hinge, elbow - shoulder, hinge)
        fore = align(rw - re, rest_hinge, wrist - elbow, hinge)
        self._twisted('upperarm', s, self.r(f'shoulder01.{s}'), upper, re - ru)
        spin = twist_about(fore.T @ hand_rotation, rw - re)
        self.set(f'lowerarm01.{s}', fore @ blend(np.eye(3), spin, 0.15))
        self.set(f'lowerarm02.{s}', fore @ blend(np.eye(3), spin, 0.65))
        self.set(f'wrist.{s}', hand_rotation)
        return elbow

    def hand_rotation(self, s, along, palm):
        rest_along, rest_palm = self.hand[s]
        return align(rest_along, rest_palm, along, palm)

    def fingers(self, s, curl, spread=0, thumb=((0, 0), (0, 0), (0, 0))):
        """Curl is three angles (knuckle, middle, tip) for all fingers or a dict per finger."""
        hand, (along, palm) = self.r(f'wrist.{s}'), self.hand[s]
        across = np.cross(along, palm)
        for f in range(2, 6):
            angles = curl[f] if isinstance(curl, dict) else curl
            total = 0
            for k in range(3):
                total += angles[k]
                fan = axis_angle(palm, spread * (3.5 - f) * (1 if s == 'L' else -1)) if k == 0 else fan  # noqa: F821
                self.set(f'finger{f}-{k + 1}.{s}', hand @ fan @ axis_angle(across, total))
        base = np.eye(3)
        for k in range(3):
            bend, swing = thumb[k]
            base = base @ axis_angle(along, swing * (1 if s == 'L' else -1)) @ axis_angle(across, bend)
            self.set(f'finger1-{k + 1}.{s}', hand @ base)

    def grip(self, s, point, axis, radius, thickness=(0.0092, 0.0082, 0.0074), limits=(100, 108, 78), thumb='around'):
        """Close each finger joint until the bone rests on a bar of this radius."""
        hand, (along, palm) = self.r(f'wrist.{s}'), self.hand[s]
        across, axis = np.cross(along, palm), unit(axis)

        def clearance(a, b):
            """Smallest distance from segment a-b to the bar's centre line."""
            t = np.linspace(0.15, 1, 8)[:, None]
            rel = a + (b - a) * t - point
            return np.linalg.norm(rel - (rel @ axis)[:, None] * axis, axis=1).min()

        for f in range(2, 6):
            total, joint = 0.0, self.position(f'finger{f}-1.{s}')
            for k in range(3):
                name = f'finger{f}-{k + 1}.{s}'
                tip = self[f'finger{f}-{k + 2}.{s}'] if k < 2 else self.tails[self.id[name]]
                bone = tip - self[name]
                need = radius + thickness[k] * (0.9 if f == 5 else 1.0)
                best = limits[k]
                for angle in np.arange(0, limits[k] + 1, 2.0):
                    end = joint + hand @ axis_angle(across, total + angle) @ bone
                    if clearance(joint, end) < need:
                        best = max(angle - 2, 0)
                        break
                total += best
                self.set(name, hand @ axis_angle(across, total))
                joint = joint + self.r(name) @ bone
        if thumb:
            self._thumb(s, hand, along, palm, point, axis, radius, thumb)

    def _thumb(self, s, hand, along, palm, point, axis, radius, style):
        """Wrap the thumb round the bar from the other side and over the index finger, or lay it alongside the fingers."""
        radial = unit(self[f'finger2-1.{s}'] - self[f'finger5-1.{s}'])
        radial = unit(radial - along * (radial @ along))
        centre, line = hand.T @ (point - self.position(f'wrist.{s}')), hand.T @ axis
        line = line / (line @ radial) if abs(line @ radial) > 0.4 else radial
        # Where each bone of the thumb ends: degrees round the bar from the wrist side, gap to the bar, distance towards the thumb side.
        around = ((2, 0.0125, 0.0505), (92, 0.0170, 0.0525), (106, 0.0215, 0.0220))
        beside = ((0.80, 0.35, 0.48), (0.95, 0.25, 0.20), (0.90, 0.42, 0.05))
        joint = self[f'finger1-1.{s}'] - self[f'wrist.{s}']
        for k in range(3):
            name = f'finger1-{k + 1}.{s}'
            bone = (self[f'finger1-{k + 2}.{s}'] if k < 2 else self.tails[self.id[name]]) - self[name]
            if style == 'around':
                angle, gap, out = around[k]
                want = centre + line * (out - centre @ radial) + axis_angle(np.cross(palm, along), angle) @ -along * (radius + gap) - joint
            else:
                want = np.array(beside[k]) @ [along, palm, radial]
            turn = np.cross(unit(bone), unit(want))
            turn = axis_angle(turn, np.degrees(np.arctan2(np.linalg.norm(turn), unit(bone) @ unit(want))))
            self.set(name, hand @ turn)
            joint = joint + turn @ bone

    def matrices(self):
        """World position and rotation of every bone."""
        self.settle()
        pos = np.empty_like(self.rest)
        pos[0] = self.root_position
        for i in range(1, len(self.names)):
            p = self.parents[i]
            pos[i] = pos[p] + self.rot[p] @ (self.rest[i] - self.rest[p])
        return pos, self.rot.copy()

    def locals(self):
        self.settle()
        out = []
        for i, p in enumerate(self.parents):
            out.append(to_quat(self.rot[i] if p < 0 else self.rot[p].T @ self.rot[i]))
        return np.array(out), self.root_position.copy()

    def skin(self, verts, index, weight):
        pos, rot = self.matrices()
        local = verts[:, None, :] - self.rest[index]
        world = np.einsum('vkij,vkj->vki', rot[index], local) + pos[index]
        return (world * weight[..., None]).sum(axis=1)

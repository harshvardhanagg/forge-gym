"""Reads MakeHuman CC0 assets: base mesh, body-shape targets, skeleton, weights and fitted clothes."""
import json
import os

import numpy as np

ASSETS = os.environ.get('FORGE_ASSETS', os.path.expanduser('~/Developer/ForgeAssets'))


def path(*parts):
    return os.path.join(ASSETS, *parts)


def read_obj(filename):
    verts, uvs, groups, current = [], [], {}, 'default'
    with open(filename) as handle:
        for line in handle:
            if line.startswith('v '):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('vt '):
                uvs.append([float(x) for x in line.split()[1:3]])
            elif line.startswith('g '):
                current = line[2:].strip()
            elif line.startswith('f '):
                corner = [c.split('/') for c in line.split()[1:]]
                vi = [int(c[0]) - 1 for c in corner]
                ti = [int(c[1]) - 1 if len(c) > 1 and c[1] else 0 for c in corner]
                if len(vi) == 3:
                    vi.append(vi[2])
                    ti.append(ti[2])
                groups.setdefault(current, []).append((vi, ti))
    faces = {k: (np.array([f[0] for f in v]), np.array([f[1] for f in v])) for k, v in groups.items()}
    return np.array(verts), np.array(uvs) if uvs else np.zeros((1, 2)), faces


def read_target(name):
    index, delta = [], []
    with open(path('targets', name + '.target')) as handle:
        for line in handle:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.split()
            index.append(int(parts[0]))
            delta.append([float(x) for x in parts[1:4]])
    return np.array(index, dtype=int), np.array(delta).reshape(-1, 3)


class Human:
    def __init__(self, shape):
        self.verts, self.uvs, self.faces = read_obj(path('base', 'base.obj'))
        for name, weight in shape.items():
            index, delta = read_target(name)
            self.verts[index] += weight * delta
        skeleton = json.load(open(path('base', 'default.mhskel')))
        self.bones, self.joint_verts = skeleton['bones'], skeleton['joints']
        self.weights = json.load(open(path('base', 'default_weights.mhw')))['weights']

    def joint(self, name):
        return self.verts[self.joint_verts[name]].mean(axis=0)

    def head(self, bone):
        return self.joint(self.bones[bone]['head'])

    def tail(self, bone):
        return self.joint(self.bones[bone]['tail'])

    def weight_matrix(self, order, merge):
        """Dense vertex x bone weights with small bones merged into the ones we animate."""
        column = {b: i for i, b in enumerate(order)}
        out = np.zeros((len(self.verts), len(order)))
        for bone, pairs in self.weights.items():
            target = bone
            while target not in column:
                target = merge.get(target) or self.bones[target]['parent']
            for vertex, weight in pairs:
                out[vertex, column[target]] += weight
        return out


class Fitted:
    """A .mhclo asset (hair, shoes, eyes) fitted to the shaped body."""

    def __init__(self, human, folder, name):
        base = path('assets', folder, name)
        verts, self.uvs, faces = read_obj(os.path.join(base, name + '.obj'))
        self.faces = (np.concatenate([f[0] for f in faces.values()]), np.concatenate([f[1] for f in faces.values()]))
        scale, rows, self.deleted, mode = np.ones(3), [], set(), None
        recipe = os.path.join(base, name + '.mhclo')
        for line in open(recipe if os.path.exists(recipe) else recipe.replace('.mhclo', '.proxy')):
            parts = line.split()
            if not parts or parts[0].startswith('#'):
                continue
            if parts[0] in ('x_scale', 'y_scale', 'z_scale'):
                axis = 'xyz'.index(parts[0][0])
                a, b, rest = int(parts[1]), int(parts[2]), float(parts[3])
                scale[axis] = abs(human.verts[a, axis] - human.verts[b, axis]) / rest
            elif parts[0] == 'verts':
                mode = 'verts'
            elif parts[0] == 'delete_verts':
                mode = 'delete'
            elif mode == 'verts' and parts[0].lstrip('-').isdigit():
                if len(parts) == 1:
                    rows.append((int(parts[0]), int(parts[0]), int(parts[0]), 1, 0, 0, 0, 0, 0))
                else:
                    values = [float(x) for x in parts]
                    offset = values[6:9] if len(values) >= 9 else [0, 0, 0]
                    rows.append((int(parts[0]), int(parts[1]), int(parts[2]), *values[3:6], *offset))
            elif mode == 'delete':
                tokens, k = parts, 0
                while k < len(tokens):
                    if k + 2 < len(tokens) and tokens[k + 1] == '-':
                        self.deleted.update(range(int(tokens[k]), int(tokens[k + 2]) + 1))
                        k += 3
                    else:
                        self.deleted.add(int(tokens[k]))
                        k += 1
        data = np.array(rows)
        self.index, self.bary = data[:, :3].astype(int), data[:, 3:6]
        self.verts = np.einsum('ij,ijk->ik', self.bary, human.verts[self.index]) + data[:, 6:9] * scale
        assert len(self.verts) == len(verts), (name, len(self.verts), len(verts))

    def transfer(self, matrix):
        return np.einsum('ij,ijk->ik', self.bary, matrix[self.index])

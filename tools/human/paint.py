"""The anatomy-chart pose used to paint muscles: arms out and palms forward, so front and back views show everything."""
import numpy as np
from scipy import ndimage

import muscles
from rig import Rig, unit


def chart_pose(rig):
    centre = (rig['upperleg01.L'] + rig['upperleg01.R']) / 2
    rig.start(centre, np.eye(3))
    rig.spine(np.eye(3))
    for s in 'LR':
        sign = 1 if s == 'L' else -1
        rig.shoulder(s, np.eye(3))
        out = unit([sign * np.sin(np.radians(38)), -np.cos(np.radians(38)), 0])
        reach = np.linalg.norm(rig[f'lowerarm01.{s}'] - rig[f'upperarm01.{s}']) + np.linalg.norm(rig[f'wrist.{s}'] - rig[f'lowerarm01.{s}'])
        rig.arm(s, rig.position(f'upperarm01.{s}') + out * reach * 0.997, rig.hand_rotation(s, out, (0, 0, 1)), np.array([0, 0, -1.0]))
    return rig


def chart_mesh(rig, part):
    chart_pose(rig)
    verts = rig.skin(part['position'], part['skinIndex'], part['skinWeight'])
    _, rot = rig.matrices()
    normals = (np.einsum('vkij,vj->vki', rot[part['skinIndex']], part['normal']) * part['skinWeight'][..., None]).sum(axis=1)
    return verts, normals / np.linalg.norm(normals, axis=1, keepdims=True)


def muscle_anchors(meta, skin):
    """One skin point per muscle head, at its fullest part, so names can be pinned to the moving body."""
    verts, normals = chart_mesh(Rig(meta), skin)
    out = {name: [] for name in muscles.PARTS}
    for name, view, _, outline in muscles.HEADS:
        mask = muscles.inside(muscles.chaikin(outline))
        depth = ndimage.distance_transform_edt(mask)
        row, col = np.unravel_index(ndimage.gaussian_filter(depth, 6).argmax(), depth.shape)
        spot = np.array([muscles.X0 + (col + 0.5) * muscles.RES, muscles.Y0 + (row + 0.5) * muscles.RES])
        facing = normals[:, 2] * (1 if view == muscles.FRONT else -1)
        for side in (1, -1):
            away = np.linalg.norm(verts[:, :2] - spot * [side, 1], axis=1) + np.where(facing > 0.2, 0, 1)
            i = int(away.argmin())
            out[name].append({'p': skin['position'][i].round(4).tolist(), 'n': skin['normal'][i].round(3).tolist(),
                              'b': skin['skinIndex'][i].tolist(), 'w': skin['skinWeight'][i].round(3).tolist(), 'size': round(float(depth.max()) * muscles.RES, 4)})
    return [{'id': name, 'group': muscles.PARTS[name], 'at': spots} for name, spots in out.items()]

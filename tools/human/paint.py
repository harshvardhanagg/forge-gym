"""The anatomy-chart pose used to paint muscles: arms out and palms forward, so front and back views show everything."""
import numpy as np

from rig import unit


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

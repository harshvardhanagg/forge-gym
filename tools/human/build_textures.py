"""Bakes the lifter's textures: skin, muscle relief, muscle map, hair, eyes and unbranded shoes."""
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(__file__))
import muscles  # noqa: E402
from build_human import OUT, build  # noqa: E402
from mh import path  # noqa: E402
from paint import chart_mesh  # noqa: E402
from rig import Rig  # noqa: E402

SIZE = 2048
SKIN = 'young_caucasian_male/young_lightskinned_male_diffuse.png'


def save(image, name, quality=84, lossless=False, alpha=False):
    os.makedirs(OUT, exist_ok=True)
    target = os.path.join(OUT, name)
    temp = target + '.png'
    image.save(temp)
    args = ['cwebp', '-quiet', '-mt', '-m', '6']
    args += ['-lossless', '-exact'] if lossless else ['-q', str(quality), '-sharp_yuv']
    args += ['-alpha_q', '90', '-exact'] if alpha else []
    subprocess.run([*args, temp, '-o', target], check=True)
    os.remove(temp)
    print(f'  {name:18s} {image.size[0]:5d}px {os.path.getsize(target) / 1024:7.0f} KB')


def relief_normals(height, surface, cover, size):
    """Tangent-space normals that match three.js's derivative-based tangent frame."""
    pos = muscles.spread(surface[..., :3], cover)
    hu, hv = np.gradient(height, axis=1) * size, -np.gradient(height, axis=0) * size
    pu, pv = np.gradient(pos, axis=1) * size, -np.gradient(pos, axis=0) * size
    guu, gvv, guv = (pu * pu).sum(-1), (pv * pv).sum(-1), (pu * pv).sum(-1)
    det = np.maximum(guu * gvv - guv ** 2, 1e-6)
    reach = np.sqrt(np.maximum(gvv, guu) / det)
    limit = np.percentile(reach[cover], 99)
    reach = np.minimum(reach, limit)
    n = np.stack([-hu * reach, -hv * reach, np.ones_like(hu)], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def build_skin(part):
    """Evens out the skin tone and keeps only the areas this body uses."""
    skin = np.asarray(Image.open(path('assets', 'skins', SKIN)).convert('RGB'), np.float32) / 255
    size = skin.shape[0]
    _, cover = muscles.raster(part['uv'], part['index'], part['position'], size)
    far = ndimage.distance_transform_edt(~cover) > 24
    skin = muscles.spread(skin, cover)
    skin[far] = np.median(skin[cover], axis=0)
    linear = skin ** 2.2
    linear *= np.array([0.80, 0.665, 0.565])
    mean = linear.mean(axis=(0, 1))
    linear = np.clip(mean + (linear - mean) * 1.06, 0, 1)
    save(Image.fromarray((linear ** (1 / 2.2) * 255).astype(np.uint8)), 'skin.webp', 82)


def build_shoes(part, meta):
    """Plain trainers: knit upper, light sole, dark sock. No maker's marks."""
    size = 1024
    values = np.concatenate([part['position'], part['normal']], axis=1)
    surface, cover = muscles.raster(part['uv'], part['index'], values, size)
    x, y, z, facing = surface[..., 0], surface[..., 1], surface[..., 2], surface[..., 4]
    ankle = np.array(meta['heads'][meta['bones'].index('foot.L')])
    toe = np.array(meta['heads'][meta['bones'].index('toe3-1.L')])
    yaw = np.arctan2(toe[0] - ankle[0], toe[2] - ankle[2])
    dx, dz = np.abs(x) - ankle[0], z - ankle[2]
    along, across = dx * np.sin(yaw) + dz * np.cos(yaw), dx * np.cos(yaw) - dz * np.sin(yaw)
    rng = np.random.RandomState(2)
    knit = ndimage.gaussian_filter(rng.rand(size, size), 0.7) - 0.5 + 0.10 * np.sin(x * 2400) * np.sin((y + z) * 2400)
    upper, cap, sole, sock, trim, lace, tongue = (np.array(c, float) for c in (
        (58, 56, 52), (44, 43, 40), (214, 207, 193), (34, 34, 32), (150, 126, 84), (205, 198, 184), (40, 39, 36)))
    out = np.empty((size, size, 3))
    out[:] = upper
    out[(along > 0.148 + 0.5 * across ** 2 * 30) | (along < -0.032)] = cap
    throat = (np.abs(across) < 0.021 - 0.05 * np.clip(along - 0.07, 0, 1)) & (along > 0.022) & (along < 0.128) & (facing > 0.15)
    out[throat] = tongue
    band = (along - 0.040) / 0.0155
    laced = (np.abs(across) < 0.025) & (along > 0.040) & (along < 0.118) & (facing > 0.1) & (np.abs(band % 1 - 0.5) < 0.19)
    out[laced] = lace
    out += knit[..., None] * np.where(laced, 10, 34)[..., None]
    sole_line = 0.022 + 0.007 * np.clip((0.03 - z) / 0.1, 0, 1)
    out[y < sole_line] = sole
    out[(y >= sole_line) & (y < sole_line + 0.0026)] = trim
    collar = 0.090 + 0.010 * np.clip((0.0 - along) / 0.04, 0, 1) + 0.034 * np.clip((along - 0.012) / 0.02, 0, 1)
    out[y > collar] = sock + knit[y > collar][:, None] * 14
    out = muscles.spread(out, cover)
    save(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), 'shoes.webp', 88)


def build_hair(part):
    """Dark hair. Each half is padded past the parting, or its mipmaps let the scalp show through."""
    size = 1024
    source = Image.open(path('assets', 'hair', 'short02', 'short02_diffuse.png')).convert('RGBA')
    tone = np.asarray(source.resize((size, size), Image.LANCZOS), np.float32)
    grey = tone[..., :3].mean(axis=-1, keepdims=True)
    tone[..., :3] = (grey * 0.72 + tone[..., :3] * 0.28) * np.array([0.62, 0.50, 0.41])
    _, cover = muscles.raster(part['uv'], part['index'], part['position'], size)
    inside = ndimage.binary_erosion(cover, iterations=2)
    out = muscles.spread(tone, inside)
    out[..., :3] = muscles.spread(out[..., :3], out[..., 3] > 150)
    out[ndimage.distance_transform_edt(~cover) > 40] = 0
    save(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), 'hair.webp', 84, alpha=True)


def main():
    _, _, parts, meta, _ = build()
    rig, body = Rig(meta), parts['_skin']
    verts, normals = chart_mesh(rig, body)
    baked = muscles.bake(body['uv'], body['index'], verts, normals, SIZE)
    cover = baked['cover']

    for name, height, blur in (('relief', baked['belly'] * 0.0044 + baked['edge'] * 0.0009, 3.0), ('relief-skin', baked['skin'], 5.0)):
        soft = ndimage.gaussian_filter(muscles.spread(height.astype(np.float32), cover), blur)
        normal = muscles.spread(relief_normals(soft, baked['surface'], cover, SIZE), cover) * 0.5 + 0.5
        image = Image.fromarray((normal * 255).round().astype(np.uint8)).resize((1024, 1024), Image.LANCZOS)
        save(image, f'{name}.webp', 90)

    packed = np.stack([baked['edge'], baked['belly'], baked['grain'] * 0.5 + 0.5], axis=-1)
    packed = muscles.spread(packed.astype(np.float32), cover)
    save(Image.fromarray((np.clip(packed, 0, 1) * 255).round().astype(np.uint8)), 'muscles.webp', 80)
    ident = muscles.spread(baked['ident'], cover)[::2, ::2]
    save(Image.fromarray((ident * 6).astype(np.uint8)).convert('RGB'), 'muscle-id.webp', lossless=True)

    build_skin(body)
    build_shoes(parts['shoes'], meta)
    build_hair(parts['hair'])
    save(Image.open(path('assets', 'eyes', 'materials', 'brown_eye.png')).convert('RGB').resize((512, 512), Image.LANCZOS), 'eyes.webp', 88)
    save(Image.open(path('assets', 'eyebrows', 'eyebrow001', 'eyebrow001.png')).convert('RGBA').resize((256, 256), Image.LANCZOS), 'brows.webp', 88, alpha=True)
    save(Image.open(path('assets', 'eyelashes', 'eyelashes01', 'eyelashes01.png')).convert('RGBA').resize((256, 256), Image.LANCZOS), 'lashes.webp', 88, alpha=True)


if __name__ == '__main__':
    main()

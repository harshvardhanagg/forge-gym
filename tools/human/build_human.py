"""Builds the lifter used by the form guides: one skinned body with shorts, shoes, hair and eyes.

Run: uv run --no-project --with numpy --with scipy --with pillow python tools/human/build_human.py
"""
import gzip
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from mh import Fitted, Human, path  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.join(ROOT, 'form', 'data')
HEIGHT = 1.78
BODY_VERTS = 13380

MUSCLE, LEAN = 0.88, 0.36
M, A = MUSCLE, 1 - MUSCLE
SHAPE = {
    'macrodetails/caucasian-male-young': 0.7,
    'macrodetails/asian-male-young': 0.15,
    'macrodetails/african-male-young': 0.15,
    'macrodetails/universal-male-young-maxmuscle-averageweight': M * (1 - LEAN),
    'macrodetails/universal-male-young-averagemuscle-averageweight': A * (1 - LEAN),
    'macrodetails/universal-male-young-maxmuscle-minweight': M * LEAN,
    'macrodetails/universal-male-young-averagemuscle-minweight': A * LEAN,
    'macrodetails/proportions/male-young-maxmuscle-averageweight-idealproportions': M * 0.7,
    'macrodetails/proportions/male-young-averagemuscle-averageweight-idealproportions': A * 0.7,
    'torso/torso-vshape-incr': 0.15,
    'torso/torso-muscle-pectoral-incr': 0.2,
    'torso/torso-muscle-dorsi-incr': 0.2,
    'stomach/stomach-tone-incr': 0.6,
    'armslegs/l-upperleg-muscle-incr': 0.25,
    'armslegs/r-upperleg-muscle-incr': 0.25,
    'armslegs/l-lowerleg-muscle-incr': 0.25,
    'armslegs/r-lowerleg-muscle-incr': 0.25,
}

SIDES = ('L', 'R')
LIMBS = ['pelvis', 'upperleg01', 'upperleg02', 'lowerleg01', 'lowerleg02', 'foot', 'toe3-1',
         'clavicle', 'shoulder01', 'upperarm01', 'upperarm02', 'lowerarm01', 'lowerarm02', 'wrist',
         *[f'finger{f}-{s}' for f in range(1, 6) for s in range(1, 4)], 'eye', 'orbicularis03', 'orbicularis04']
CORE = ['root', 'spine05', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01', 'neck02', 'neck03', 'head', 'jaw']
MERGE = {f'toe{t}-1.{s}': f'toe3-1.{s}' for t in (1, 2, 4, 5) for s in SIDES}


def bone_order(human):
    wanted = set(CORE) | {f'{b}.{s}' for b in LIMBS for s in SIDES}
    order, parents = [], []

    def kept_parent(bone):
        p = human.bones[bone]['parent']
        while p is not None and p not in wanted:
            p = human.bones[p]['parent']
        return p

    pending = [b for b in human.bones if b in wanted]
    while pending:
        for bone in list(pending):
            parent = kept_parent(bone)
            if parent is None or parent in order:
                order.append(bone)
                parents.append(-1 if parent is None else order.index(parent))
                pending.remove(bone)
    return order, parents


def vertex_normals(verts, quads):
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    face = np.cross(b - a, c - a)
    out = np.zeros_like(verts)
    for k in range(3):
        np.add.at(out, tris[:, k], face)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(length > 1e-12, length, 1)


def soft_step(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def top4(weights):
    index = np.argsort(-weights, axis=1)[:, :4]
    value = np.take_along_axis(weights, index, axis=1)
    total = value.sum(axis=1, keepdims=True)
    value = np.where(total > 0, value / np.where(total > 0, total, 1), np.array([[1, 0, 0, 0]]))
    return index.astype(np.uint8), value


def pack(verts, normals, uvs, weights, quads, uv_quads, extra=None):
    """Splits vertices on UV seams and triangulates."""
    pairs = np.stack([quads.reshape(-1), uv_quads.reshape(-1)], axis=1)
    unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
    corner = inverse.reshape(-1, 4)
    tris = np.concatenate([corner[:, [0, 1, 2]], corner[:, [0, 2, 3]]])
    tris = tris[(tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])]
    v, t = unique[:, 0], unique[:, 1]
    index, value = top4(weights[v])
    part = {'position': verts[v], 'normal': normals[v], 'uv': uvs[t], 'skinIndex': index, 'skinWeight': value,
            'index': tris, 'source': v}
    if extra:
        part.update({k: data[v] for k, data in extra.items()})
    return part


def body_weights_at(points, body, weights, k=10):
    """Smoothly sample skin weights from the nearest body vertices so cloth moves exactly with the skin."""
    dist, near = cKDTree(body).query(points, k=k)
    soft = np.exp(-(dist / (dist[:, :1] + 0.12)) ** 2)
    soft /= soft.sum(axis=1, keepdims=True)
    return np.einsum('ij,ijk->ik', soft, weights[near])


def keep_clear(points, body, normals, gap):
    """Push cloth out until it sits at least `gap` above the skin."""
    tree = cKDTree(body)
    for _ in range(4):
        dist, near = tree.query(points, k=6)
        above = np.einsum('ijk,ijk->ij', points[:, None] - body[near], normals[near])
        height = (above / (dist + 1e-6)).sum(axis=1) / (1 / (dist + 1e-6)).sum(axis=1)
        height = np.minimum(height, above[:, 0])
        points = points + normals[near[:, 0]] * np.clip(gap - height, 0, None)[:, None]
    return points


def soften_shoulders(metres, weights, quads, centre=(0.205, 1.43, 0.015), radius=0.22):
    """Blend skin weights around the shoulder, so the chest and deltoid do not crease when the arm goes behind the body."""
    reach = np.linalg.norm(np.stack([np.abs(metres[:, 0]), metres[:, 1], metres[:, 2]], axis=1) - centre, axis=1)
    near = np.clip(1.6 * (1 - reach / radius), 0, 1)[:, None]
    return weights + (relax(weights, quads, 30) - weights) * near


def shoe_weights(metres, weights, order, heads):
    """A shoe is stiff: the sole and heel follow the foot, the front bends at the ball, and only the collar gives with the shin."""
    out = np.zeros_like(weights)
    for side, sign in (('L', 1), ('R', -1)):
        ankle, ball = heads[f'foot.{side}'], heads[f'toe3-1.{side}']
        ahead = (ball - ankle) * [1, 0, 1]
        reach = np.linalg.norm(ahead)
        toe = soft_step(((metres - ankle) @ (ahead / reach) - reach + 0.030) / 0.045)
        shin = soft_step((metres[:, 1] - 0.088) / 0.080)
        new = np.zeros_like(weights)
        new[:, order.index(f'lowerleg02.{side}')] = shin
        new[:, order.index(f'toe3-1.{side}')] = (1 - shin) * toe
        new[:, order.index(f'foot.{side}')] = (1 - shin) * (1 - toe)
        sock = soft_step((metres[:, 1] - 0.165) / 0.06)[:, None]      # the top of the sock keeps meeting the leg
        mine = metres[:, 0] * sign > 0
        out[mine] = (new * (1 - sock) + weights * sock)[mine]
    return out


def build_shorts(human, body, body_normals, body_weights, scale):
    """Training shorts cut from MakeHuman's clothing helper, smoothed, offset and slightly flared."""
    quads = human.faces['helper-tights'][0]
    verts = human.verts.copy()
    crotch = human.joint('upperleg01.L____head')[1] - 0.75
    waist = human.joint('spine04____head')[1] - 0.12
    knee = human.joint('lowerleg01.L____head')[1]
    hem = crotch + (knee - crotch) * 0.46
    centre = verts[quads].mean(axis=1)
    near_arm = np.abs(centre[:, 0]) > 2.6
    quads = quads[(centre[:, 1] < waist) & (centre[:, 1] > hem) & ~near_arm]

    used, compact = np.unique(quads, return_inverse=True)
    v, q = verts[used], compact.reshape(-1, 4)
    v = relax(v, q, 6)
    v, _, q = subdivide(v, np.zeros((len(v), 1)), q)
    w = body_weights_at(v, body, body_weights)

    edges = {}
    for face in q:
        for a, b in zip(face, np.roll(face, -1)):
            edges[(min(a, b), max(a, b))] = edges.get((min(a, b), max(a, b)), 0) + 1
    rim = {i for e, n in edges.items() if n == 1 for i in e}
    top = np.array([i in rim and v[i, 1] > (waist + hem) / 2 for i in range(len(v))])
    bottom = np.array([i in rim and v[i, 1] <= (waist + hem) / 2 for i in range(len(v))])
    v[top, 1] = v[top, 1].mean()
    for side in (1, -1):
        pick = bottom & (np.sign(v[:, 0]) == side)
        v[pick, 1] = v[pick, 1].mean() + 0.16 * np.clip((np.abs(v[pick, 0]) - 1.1) / 0.9, -1, 1)

    normals = vertex_normals(v, q)
    drop = np.clip((v[:, 1].max() - v[:, 1]) / (v[:, 1].max() - v[:, 1].min()), 0, 1)
    v = v + normals * (0.05 + 0.035 * drop[:, None] ** 1.6)
    v = keep_clear(v, body, body_normals, 0.085 + 0.005 * drop)
    v = relax(v, q, 2)
    v = keep_clear(v, body, body_normals, 0.072 + 0.008 * drop)
    # In a deep squat the centre panel would hang in a point, so it is cut slightly higher.
    middle = soft_step(1 - np.abs(v[:, 0]) / 0.38) * soft_step((drop - 0.10) / 0.16) * soft_step((v[:, 2] + 0.5) / 0.3)
    v = v + middle[:, None] * 0.18 * np.array([0, 0.87, -0.48])
    angle = np.arctan2(v[:, 0] - np.sign(v[:, 0]) * 1.15 * np.clip(drop * 2 - 0.5, 0, 1), v[:, 2] - 0.1)
    uv = np.stack([angle / (2 * np.pi) + 0.5, drop], axis=1)
    inseam = np.clip(1 - np.abs(v[:, 0]) / 0.75, 0, 1) * np.clip((drop - 0.18) / 0.15, 0, 1)
    even = relax(w, q, 24)
    w = w + (even - w) * np.clip(inseam * 1.6, 0, 1)[:, None]
    normals = vertex_normals(v, q)

    inner = v - normals * 0.022
    hem_edges = [e for e, n in edges.items() if n == 1]
    n0 = len(v)
    rim_quads = np.array([[a, b, b + n0, a + n0] for a, b in hem_edges])
    flip = []
    for a, b, *_ in rim_quads:
        flip.append(any((face == a).any() and np.roll(face, -1)[np.where(face == a)[0][0]] == b
                        for face in q[np.isin(q, a).any(axis=1)]))
    rim_quads[np.array(flip)] = rim_quads[np.array(flip)][:, [1, 0, 3, 2]]
    v2, n2 = np.concatenate([v, inner]), np.concatenate([normals, -normals])
    lining = (drop[q].min(axis=1) < 0.12) | (drop[q].max(axis=1) > 0.80)
    q2 = np.concatenate([q, q[lining][:, ::-1] + n0, rim_quads])
    return pack(v2 * scale, n2, np.concatenate([uv, uv]), np.concatenate([w, w]), q2, q2), waist, hem


def relax(v, q, rounds):
    """Laplacian smoothing. Open edges only slide along themselves, so hems stay crisp."""
    edges, count = np.unique(np.sort(np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)]), axis=1), axis=0, return_counts=True)
    rim = np.zeros(len(v), bool)
    rim[edges[count == 1]] = True
    for _ in range(rounds):
        total, n = np.zeros_like(v), np.zeros(len(v))
        for a, b, c in np.column_stack([edges, count]):
            if not rim[a] or (c == 1):
                total[a] += v[b]
                n[a] += 1
            if not rim[b] or (c == 1):
                total[b] += v[a]
                n[b] += 1
        v = v + 0.5 * (total / n[:, None] - v)
    return v


def subdivide(v, w, q):
    """One Catmull-Clark step that also interpolates skin weights."""
    edge_id, edge_faces = {}, {}
    fe = np.zeros_like(q)
    for f, face in enumerate(q):
        for k in range(4):
            a, b = int(face[k]), int(face[(k + 1) % 4])
            key = (min(a, b), max(a, b))
            fe[f, k] = edge_id.setdefault(key, len(edge_id))
            edge_faces.setdefault(key, []).append(f)
    fp, fw = v[q].mean(axis=1), w[q].mean(axis=1)
    keys = np.array(list(edge_id))
    counts = np.array([len(edge_faces[tuple(k)]) for k in keys])
    ep, ew = v[keys].mean(axis=1), w[keys].mean(axis=1)
    for i, key in enumerate(map(tuple, keys)):
        if counts[i] == 2:
            ep[i] = (v[key[0]] + v[key[1]] + fp[edge_faces[key][0]] + fp[edge_faces[key][1]]) / 4
    new, valence = np.zeros_like(v), np.zeros(len(v))
    fsum, esum, rim = np.zeros_like(v), np.zeros_like(v), np.zeros(len(v), bool)
    for f, face in enumerate(q):
        fsum[face] += fp[f]
        valence[face] += 1
    mids = v[keys].mean(axis=1)
    edge_n, rim_sum = np.zeros(len(v)), np.zeros_like(v)
    for i, (a, b) in enumerate(keys):
        for x in (a, b):
            esum[x] += mids[i]
            edge_n[x] += 1
            if counts[i] == 1:
                rim[x] = True
                rim_sum[x] += mids[i]
    n = valence[:, None]
    new = (fsum / n + 2 * esum / edge_n[:, None] + (n - 3) * v) / n
    new[rim] = (rim_sum[rim] / 2 + v[rim]) / 2
    nv, ne = len(v), len(keys)
    out = []
    for f, face in enumerate(q):
        for k in range(4):
            out.append([face[k], nv + fe[f, k], nv + ne + f, nv + fe[f, k - 1]])
    return np.concatenate([new, ep, fp]), np.concatenate([w, ew, fw]), np.array(out)


def write_bin(name, parts, meta):
    """Little-endian attribute blocks plus a JSON header that says where each one starts."""
    blob, header = bytearray(), {**meta, 'parts': {}}

    def put(array):
        while len(blob) % 4:
            blob.append(0)
        start = len(blob)
        blob.extend(array.tobytes())
        return start

    for part_name, part in parts.items():
        lo, hi = part['position'].min(axis=0), part['position'].max(axis=0)
        span = np.where(hi - lo > 0, hi - lo, 1)
        q = np.round((part['position'] - lo) / span * 65535).astype('<u2')
        weights = np.round(part['skinWeight'] * 255).astype(int)
        weights[:, 0] += 255 - weights.sum(axis=1)
        entry = {
            'count': len(part['position']), 'triangles': len(part['index']),
            'min': lo.round(6).tolist(), 'span': span.round(6).tolist(),
            'position': put(q),
            'normal': put(np.round(np.clip(part['normal'], -1, 1) * 127).astype('i1')),
            'uv': put(np.round(np.clip(part['uv'], 0, 1) * 65535).astype('<u2')),
            'skinIndex': put(part['skinIndex'].astype('u1')),
            'skinWeight': put(weights.astype('u1')),
            'index': put(part['index'].astype('<u2' if len(part['position']) < 65536 else '<u4')),
        }
        for key in part.get('morphs', {}):
            delta = part['morphs'][key]
            peak = float(np.abs(delta).max()) or 1.0
            entry.setdefault('morphs', {})[key] = {'peak': round(peak, 6), 'at': put(np.round(delta / peak * 32767).astype('<i2'))}
        header['parts'][part_name] = entry
    os.makedirs(OUT, exist_ok=True)
    text = json.dumps(header, separators=(',', ':')).encode()
    text += b' ' * (-(len(text) + 8) % 4)
    target = os.path.join(OUT, name)
    with open(target + '.part', 'wb') as handle:
        handle.write(gzip.compress(b'FRG1' + len(text).to_bytes(4, 'little') + text + bytes(blob), 9, mtime=0))
    os.replace(target + '.part', target)
    return os.path.getsize(target)


def build():
    human = Human(SHAPE)
    order, parents = bone_order(human)
    weights = human.weight_matrix(order, MERGE)
    body_v = human.verts[:BODY_VERTS]
    shoes = Fitted(human, 'clothes', 'shoes05')
    floor = shoes.verts[:, 1].min()
    top = body_v[:, 1].max()
    scale = HEIGHT / (top - body_v[:, 1].min())
    human.verts[:, 1] -= floor
    shoes.verts[:, 1] -= floor

    body = Fitted(human, 'proxymeshes', 'male_muscle_13290')
    quads, uv_quads = body.faces
    skin = soften_shoulders(body.verts * scale, body.transfer(weights), quads)
    normals = vertex_normals(body.verts, quads)
    shorts, waist, hem = build_shorts(human, body.verts, normals, skin, scale)
    under_shoe = np.isin(body.index, list(shoes.deleted)).all(axis=1)
    y, x = body.verts[:, 1], np.abs(body.verts[:, 0])
    under_shorts = (y < waist - 0.16) & (y > hem + 0.95) & (x < 2.6)
    under_sock = y * scale < 0.212          # the sock reaches 0.24 m, so they still overlap at its top
    hidden = (under_shoe | under_sock)[quads].all(axis=1) | under_shorts[quads].all(axis=1)
    parts = {'body': pack(body.verts * scale, normals, body.uvs, skin, quads[~hidden], uv_quads[~hidden])}
    parts['_skin'] = pack(body.verts * scale, normals, body.uvs, skin, quads, uv_quads)
    parts['under'] = pack(body.verts * scale, normals, body.uvs, skin, quads[under_shorts[quads].all(axis=1)],
                          uv_quads[under_shorts[quads].all(axis=1)])

    sq, suv = shoes.faces
    soles = shoe_weights(shoes.verts * scale, shoes.transfer(weights), order, {b: human.head(b) * scale for b in order})
    parts['shoes'] = pack(shoes.verts * scale, vertex_normals(shoes.verts, sq), shoes.uvs, soles, sq, suv)
    for key, folder, name in (('hair', 'hair', 'short02'), ('eyes', 'eyes', 'high-poly'),
                              ('brows', 'eyebrows', 'eyebrow001'), ('lashes', 'eyelashes', 'eyelashes01')):
        item = Fitted(human, folder, name)
        fq, fuv = item.faces
        if key == 'eyes':
            alpha = np.array(Image.open(path('assets', 'eyes', 'materials', 'brown_eye.png')).convert('RGBA'))[..., 3]
            size = alpha.shape[0]
            at = item.uvs[fuv].mean(axis=1)
            solid = alpha[np.clip(((1 - at[:, 1]) * size).astype(int), 0, size - 1), np.clip((at[:, 0] * size).astype(int), 0, size - 1)] > 128
            fq, fuv = fq[solid], fuv[solid]
        parts[key] = pack(item.verts * scale, vertex_normals(item.verts, fq), item.uvs, item.transfer(weights), fq, fuv)
    parts['shorts'] = shorts

    heads = {b: human.head(b) * scale for b in order}
    for side in SIDES:
        for mid, a, b in (('upperleg02', 'upperleg01', 'lowerleg01'), ('lowerleg02', 'lowerleg01', 'foot'),
                          ('upperarm02', 'upperarm01', 'lowerarm01'), ('lowerarm02', 'lowerarm01', 'wrist')):
            start, line = heads[f'{a}.{side}'], heads[f'{b}.{side}'] - heads[f'{a}.{side}']
            t = np.dot(heads[f'{mid}.{side}'] - start, line) / np.dot(line, line)
            heads[f'{mid}.{side}'] = start + line * t
    heads = [heads[b].round(6).tolist() for b in order]
    tails = [(human.tail(b) * scale).round(5).tolist() for b in order]
    meta = {'bones': order, 'parents': parents, 'heads': heads, 'tails': tails, 'height': HEIGHT}
    from paint import muscle_anchors
    meta['muscles'] = muscle_anchors(meta, parts['_skin'])
    return human, weights, parts, meta, scale


if __name__ == '__main__':
    _, _, parts, meta, scale = build()
    parts = {k: v for k, v in parts.items() if not k.startswith('_')}
    size = write_bin('human.bin', parts, meta)
    print(f'{size / 1e6:.2f} MB, scale {scale:.5f} m per unit, {len(meta["bones"])} bones')
    for name, part in parts.items():
        print(f'  {name:7s} {len(part["position"]):6d} verts {len(part["index"]):6d} tris')

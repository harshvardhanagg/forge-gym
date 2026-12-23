"""Muscle chart for the lifter.

Each muscle head is an outline drawn on the front or back view of the chart pose (metres, lifter's left side),
with a fibre direction. They are mirrored and baked into the skin's UV space as:
  - an id map: which muscle a texel belongs to
  - a relief map: belly height, grooves between heads and fibre grain
"""
import numpy as np
from scipy import ndimage

# Every part you can see from outside, in id-map order (0 is bare tissue), and the everyday group it belongs to.
PARTS = {
    'neck': 'neck', 'upperTraps': 'traps', 'midTraps': 'traps', 'lowerTraps': 'traps', 'upperChest': 'chest', 'lowerChest': 'chest',
    'frontDelts': 'frontDelts', 'sideDelts': 'sideDelts', 'rearDelts': 'rearDelts', 'rotatorCuff': 'rotatorCuff', 'teresMajor': 'teresMajor',
    'biceps': 'biceps', 'brachialis': 'brachialis', 'tricepsLong': 'triceps', 'tricepsLateral': 'triceps',
    'brachioradialis': 'forearms', 'forearmFlexors': 'forearms', 'forearmExtensors': 'forearms',
    'lats': 'lats', 'serratus': 'serratus', 'obliques': 'obliques', 'abs': 'abs', 'erectors': 'erectors',
    'sideGlutes': 'sideGlutes', 'tfl': 'sideGlutes', 'glutes': 'glutes', 'hipFlexors': 'hipFlexors', 'adductors': 'adductors',
    'rectusFemoris': 'quads', 'vastusLateralis': 'quads', 'vastusMedialis': 'quads', 'bicepsFemoris': 'hamstrings', 'semitendinosus': 'hamstrings',
    'shins': 'shins', 'peroneals': 'calves', 'gastrocnemius': 'calves', 'soleus': 'calves',
}
IDS = ['none', *PARTS]

FRONT, BACK = 'front', 'back'

# part, view, fibre direction (dx, dy), outline
HEADS = [
    # Neck and shoulders, front
    ('neck', FRONT, (0.35, 1), [(.008, 1.487), (.022, 1.482), (.045, 1.545), (.066, 1.62), (.052, 1.63), (.03, 1.56)]),
    ('upperTraps', FRONT, (1, -0.3), [(.058, 1.565), (.075, 1.545), (.11, 1.54), (.20, 1.515), (.185, 1.497), (.12, 1.503), (.065, 1.512)]),
    ('upperChest', FRONT, (1, 0.22), [(.010, 1.468), (.05, 1.484), (.12, 1.483), (.162, 1.472), (.195, 1.444), (.222, 1.412), (.19, 1.413), (.12, 1.424), (.05, 1.436), (.010, 1.440)]),
    ('lowerChest', FRONT, (1, -0.12), [(.010, 1.434), (.05, 1.430), (.12, 1.418), (.185, 1.407), (.222, 1.405), (.206, 1.380), (.18, 1.345), (.145, 1.312), (.10, 1.292), (.05, 1.290), (.018, 1.304), (.010, 1.33)]),
    ('frontDelts', FRONT, (0.62, -1), [(.150, 1.490), (.200, 1.503), (.226, 1.492), (.252, 1.445), (.276, 1.385), (.303, 1.330), (.280, 1.345), (.246, 1.385), (.220, 1.425), (.185, 1.468)]),
    ('sideDelts', FRONT, (0.62, -1), [(.210, 1.505), (.250, 1.53), (.33, 1.47), (.35, 1.36), (.318, 1.322), (.306, 1.333), (.282, 1.388), (.258, 1.447), (.232, 1.494)]),
    # Arm, front
    ('biceps', FRONT, (0.62, -0.79), [(.232, 1.400), (.262, 1.382), (.300, 1.345), (.335, 1.302), (.360, 1.262), (.366, 1.232), (.350, 1.232), (.318, 1.255), (.280, 1.292), (.246, 1.345)]),
    ('brachialis', FRONT, (0.62, -0.79), [(.312, 1.345), (.335, 1.352), (.372, 1.305), (.392, 1.268), (.380, 1.262), (.352, 1.292)]),
    ('tricepsLong', FRONT, (0.62, -0.79), [(.205, 1.375), (.232, 1.372), (.270, 1.292), (.312, 1.250), (.340, 1.225), (.32, 1.20), (.24, 1.27), (.195, 1.34)]),
    ('brachioradialis', FRONT, (0.6, -0.8), [(.398, 1.272), (.425, 1.270), (.47, 1.19), (.505, 1.115), (.545, 1.045), (.528, 1.045), (.480, 1.118), (.440, 1.180), (.402, 1.232)]),
    ('forearmFlexors', FRONT, (0.6, -0.8), [(.352, 1.222), (.385, 1.226), (.425, 1.182), (.470, 1.115), (.520, 1.045), (.505, 1.035), (.450, 1.085), (.395, 1.145), (.345, 1.20)]),
    ('forearmFlexors', FRONT, (0.6, -0.8), [(.340, 1.195), (.39, 1.140), (.445, 1.080), (.500, 1.030), (.47, 1.02), (.38, 1.09), (.31, 1.17)]),
    # Trunk, front
    ('lats', FRONT, (-0.3, 1), [(.178, 1.345), (.205, 1.375), (.225, 1.34), (.19, 1.24), (.155, 1.175), (.146, 1.20), (.158, 1.26), (.170, 1.31)]),
    ('serratus', FRONT, (1, 0.45), [(.128, 1.303), (.150, 1.312), (.168, 1.300), (.156, 1.268), (.122, 1.272)]),
    ('serratus', FRONT, (1, 0.45), [(.110, 1.272), (.152, 1.262), (.150, 1.232), (.108, 1.243)]),
    ('obliques', FRONT, (0.75, 1), [(.070, 1.262), (.100, 1.268), (.102, 1.238), (.150, 1.225), (.165, 1.15), (.175, 1.06), (.145, 1.043), (.108, 1.043), (.082, 1.075), (.070, 1.13), (.068, 1.20)]),
    ('abs', FRONT, (0, 1), [(.006, 1.283), (.040, 1.287), (.064, 1.272), (.062, 1.226), (.006, 1.222)]),
    ('abs', FRONT, (0, 1), [(.006, 1.214), (.061, 1.218), (.061, 1.163), (.006, 1.160)]),
    ('abs', FRONT, (0, 1), [(.006, 1.152), (.061, 1.155), (.062, 1.100), (.010, 1.098)]),
    ('abs', FRONT, (0, 1), [(.006, 1.086), (.062, 1.092), (.066, 1.055), (.052, 1.000), (.030, .955), (.006, .940)]),
    # Hip and thigh, front
    ('tfl', FRONT, (0.2, -1), [(.128, 1.035), (.152, 1.035), (.185, .98), (.195, .90), (.172, .875), (.160, .915), (.146, .965)]),
    ('hipFlexors', FRONT, (-0.2, -1), [(.118, 1.025), (.128, 1.020), (.112, .945), (.092, .860), (.076, .770), (.078, .690), (.090, .610), (.100, .545), (.092, .545), (.078, .615), (.064, .700), (.064, .775), (.078, .860), (.098, .945)]),
    ('adductors', FRONT, (-0.45, 1), [(.040, .975), (.088, .955), (.074, .880), (.060, .790), (.056, .715), (.040, .715), (.022, .780), (.006, .880), (.014, .935)]),
    ('adductors', FRONT, (-0.3, 1), [(.012, .775), (.030, .745), (.056, .705), (.070, .640), (.084, .560), (.092, .515), (.070, .50), (.035, .62), (.005, .72)]),
    ('rectusFemoris', FRONT, (0.09, -1), [(.112, .985), (.132, .972), (.150, .900), (.158, .800), (.160, .700), (.160, .615), (.148, .592), (.138, .612), (.126, .690), (.112, .780), (.102, .870), (.104, .945)]),
    ('vastusLateralis', FRONT, (-0.12, -1), [(.158, .900), (.195, .925), (.24, .90), (.24, .65), (.205, .555), (.188, .548), (.172, .580), (.167, .640), (.166, .740), (.160, .830)]),
    ('vastusMedialis', FRONT, (-0.25, -1), [(.108, .765), (.120, .700), (.132, .630), (.140, .585), (.134, .545), (.118, .520), (.098, .535), (.090, .590), (.086, .660), (.092, .725)]),
    # Lower leg, front
    ('shins', FRONT, (0.08, -1), [(.178, .480), (.198, .475), (.209, .420), (.210, .320), (.203, .220), (.201, .165), (.193, .165), (.192, .250), (.188, .360), (.178, .440)]),
    ('peroneals', FRONT, (0.05, -1), [(.206, .480), (.245, .46), (.27, .36), (.255, .20), (.215, .165), (.209, .200), (.216, .310), (.215, .410)]),
    ('gastrocnemius', FRONT, (0.15, -1), [(.100, .470), (.138, .472), (.150, .420), (.150, .360), (.140, .318), (.115, .33), (.085, .41)]),
    ('soleus', FRONT, (0.2, -1), [(.146, .340), (.158, .360), (.174, .290), (.184, .200), (.184, .165), (.165, .165), (.14, .28)]),

    # Back
    ('upperTraps', BACK, (0.75, -0.62), [(.004, 1.615), (.030, 1.605), (.048, 1.565), (.078, 1.540), (.14, 1.527), (.215, 1.513), (.196, 1.482), (.130, 1.466), (.060, 1.462), (.004, 1.470)]),
    ('midTraps', BACK, (1, 0.05), [(.004, 1.463), (.060, 1.455), (.125, 1.458), (.165, 1.464), (.122, 1.432), (.080, 1.405), (.040, 1.390), (.004, 1.385)]),
    ('lowerTraps', BACK, (0.55, 1), [(.004, 1.378), (.038, 1.383), (.078, 1.398), (.062, 1.345), (.036, 1.285), (.012, 1.225), (.004, 1.21)]),
    ('rearDelts', BACK, (0.8, -0.6), [(.160, 1.462), (.196, 1.474), (.225, 1.487), (.250, 1.462), (.276, 1.405), (.300, 1.340), (.272, 1.372), (.235, 1.415), (.200, 1.438)]),
    ('sideDelts', BACK, (0.62, -1), [(.215, 1.515), (.26, 1.53), (.34, 1.46), (.35, 1.36), (.318, 1.322), (.305, 1.335), (.283, 1.405), (.258, 1.466), (.232, 1.494)]),
    ('rotatorCuff', BACK, (1, 0.35), [(.088, 1.398), (.128, 1.425), (.170, 1.450), (.205, 1.428), (.218, 1.402), (.178, 1.388), (.130, 1.372), (.084, 1.362)]),
    ('teresMajor', BACK, (1, 0.4), [(.082, 1.352), (.130, 1.364), (.180, 1.380), (.212, 1.392), (.210, 1.368), (.165, 1.352), (.115, 1.335), (.078, 1.325)]),
    ('lats', BACK, (0.72, 1), [(.046, 1.278), (.070, 1.318), (.115, 1.327), (.165, 1.344), (.215, 1.365), (.225, 1.33), (.19, 1.25), (.155, 1.175), (.125, 1.145), (.092, 1.120), (.068, 1.130), (.060, 1.190), (.050, 1.240)]),
    ('erectors', BACK, (0.06, 1), [(.005, 1.205), (.016, 1.222), (.034, 1.262), (.043, 1.235), (.053, 1.180), (.058, 1.120), (.050, 1.075), (.026, 1.040), (.005, 1.025)]),
    ('obliques', BACK, (0.7, 1), [(.072, 1.118), (.095, 1.110), (.128, 1.137), (.160, 1.175), (.18, 1.10), (.17, 1.045), (.135, 1.062), (.100, 1.082), (.070, 1.092)]),
    ('sideGlutes', BACK, (0.35, -1), [(.078, 1.078), (.105, 1.070), (.140, 1.048), (.172, 1.030), (.195, .96), (.182, .895), (.166, .920), (.144, .970), (.112, 1.025)]),
    ('glutes', BACK, (0.85, -0.62), [(.006, 1.040), (.034, 1.070), (.068, 1.072), (.102, 1.026), (.136, .966), (.162, .905), (.180, .862), (.168, .842), (.140, .872), (.100, .893), (.050, .893), (.020, .905), (.005, .940), (.004, .99)]),
    # Thigh, back
    ('bicepsFemoris', BACK, (0.18, -1), [(.098, .880), (.128, .874), (.150, .850), (.164, .780), (.166, .690), (.176, .600), (.190, .520), (.178, .508), (.160, .565), (.140, .640), (.120, .720), (.106, .800)]),
    ('semitendinosus', BACK, (0.12, -1), [(.054, .882), (.092, .882), (.101, .800), (.115, .715), (.134, .635), (.146, .580), (.128, .548), (.112, .505), (.098, .520), (.088, .600), (.068, .690), (.054, .780)]),
    ('adductors', BACK, (0.25, -1), [(.012, .888), (.048, .882), (.048, .780), (.062, .690), (.075, .625), (.06, .625), (.03, .72), (.008, .84)]),
    ('adductors', BACK, (0.3, -1), [(.030, .700), (.068, .612), (.084, .565), (.092, .505), (.070, .495), (.035, .61)]),
    ('vastusLateralis', BACK, (-0.02, -1), [(.172, .838), (.186, .862), (.24, .88), (.24, .62), (.208, .540), (.194, .540), (.182, .610), (.172, .700), (.171, .780)]),
    # Lower leg, back
    ('gastrocnemius', BACK, (0.1, -1), [(.100, .490), (.122, .498), (.158, .502), (.169, .470), (.172, .400), (.164, .345), (.145, .316), (.120, .322), (.085, .40)]),
    ('gastrocnemius', BACK, (0.05, -1), [(.174, .500), (.205, .500), (.240, .47), (.27, .38), (.245, .326), (.212, .322), (.186, .345), (.178, .400), (.176, .460)]),
    ('soleus', BACK, (0.1, -1), [(.128, .310), (.148, .306), (.170, .338), (.190, .330), (.216, .312), (.26, .32), (.25, .22), (.215, .165), (.200, .150), (.186, .165), (.15, .25)]),
    # Arm, back
    ('tricepsLong', BACK, (0.62, -0.79), [(.205, 1.395), (.238, 1.398), (.262, 1.372), (.292, 1.330), (.322, 1.284), (.345, 1.262), (.330, 1.240), (.27, 1.255), (.195, 1.34)]),
    ('tricepsLateral', BACK, (0.62, -0.79), [(.268, 1.383), (.294, 1.372), (.34, 1.345), (.375, 1.30), (.372, 1.278), (.355, 1.268), (.330, 1.290), (.298, 1.335)]),
    ('brachioradialis', BACK, (0.6, -0.8), [(.378, 1.272), (.41, 1.285), (.46, 1.23), (.51, 1.13), (.55, 1.05), (.530, 1.045), (.480, 1.110), (.428, 1.185), (.386, 1.240)]),
    ('forearmExtensors', BACK, (0.6, -0.8), [(.350, 1.240), (.376, 1.236), (.420, 1.182), (.472, 1.108), (.522, 1.045), (.50, 1.02), (.43, 1.07), (.33, 1.17)]),
]

# On bare skin these read as one smooth shape, so their inner divisions only show in the muscle view.
SMOOTH_ON_SKIN = (('chest',), ('traps',), ('rotatorCuff', 'teresMajor'), ('lats',), ('forearms',), ('erectors',), ('obliques', 'serratus'))

RES = 0.001
GROW = 0.0115  # outlines swell by this much until they meet a neighbour
X0, Y0, NX, NY = -0.05, 0.10, 660, 1600


def chaikin(points, rounds=3):
    p = np.asarray(points, float)
    for _ in range(rounds):
        q = np.roll(p, -1, axis=0)
        p = np.stack([0.75 * p + 0.25 * q, 0.25 * p + 0.75 * q], axis=1).reshape(-1, 2)
    return p


def inside(poly):
    """Even-odd fill on the millimetre grid."""
    xs = X0 + (np.arange(NX) + 0.5) * RES
    ys = Y0 + (np.arange(NY) + 0.5) * RES
    mask = np.zeros((NY, NX), bool)
    a, b = poly, np.roll(poly, -1, axis=0)
    for (x1, y1), (x2, y2) in zip(a, b):
        rows = np.where((ys >= min(y1, y2)) & (ys < max(y1, y2)))[0]
        if len(rows) == 0:
            continue
        cross = x1 + (ys[rows] - y1) / (y2 - y1) * (x2 - x1)
        mask[rows] ^= xs[None, :] > cross[:, None]
    return mask


def charts():
    """Front and back sheets: group id, distance inside the outline and fibre phase, in millimetre pixels."""
    sheets = {}
    for view in (FRONT, BACK):
        ident = np.zeros((NY, NX), np.uint8)
        phase = np.zeros((NY, NX), np.float32)
        best = np.full((NY, NX), -1.0, np.float32)
        second = np.full((NY, NX), -1.0, np.float32)
        ys, xs = np.mgrid[0:NY, 0:NX] * RES
        for group, where, fibre, outline in HEADS:
            if where != view:
                continue
            mask = inside(chaikin(outline))
            d = (ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)).astype(np.float32) * RES
            take = d > best
            second = np.where(take, best, np.maximum(second, d))
            best = np.where(take, d, best)
            ident[take] = IDS.index(group)
            fx, fy = np.array(fibre, float) / np.hypot(*fibre)
            phase[take] = (xs * -fy + ys * fx)[take]
        depth = np.maximum(np.minimum(best + GROW, (best - second) / 2), 0)
        soft = depth.copy()
        for name in SMOOTH_ON_SKIN:
            own = np.isin(ident, [IDS.index(p) for p, g in PARTS.items() if g in name])
            whole = ndimage.binary_closing(np.pad(own & (depth > 0), 20), iterations=14)[20:-20, 20:-20]
            soft = np.where(whole, np.maximum(soft, ndimage.distance_transform_edt(whole).astype(np.float32) * RES), soft)
        sheets[view] = (ident, depth, phase, soft)
    return sheets


def sample(sheet, x, y, order=1):
    coords = np.stack([(y - Y0) / RES - 0.5, (x - X0) / RES - 0.5])
    return ndimage.map_coordinates(sheet, coords, order=order, mode='nearest')


def raster(uv, tris, values, size):
    """Interpolates per-corner values over the UV layout. Returns the image and a coverage mask."""
    out = np.zeros((size, size, values.shape[-1]), np.float32)
    cover = np.zeros((size, size), bool)
    pts = np.stack([uv[:, 0] * size - 0.5, (1 - uv[:, 1]) * size - 0.5], axis=1)
    for tri in tris:
        p = pts[tri]
        lo = np.maximum(np.floor(p.min(axis=0) - 1).astype(int), 0)
        hi = np.minimum(np.ceil(p.max(axis=0) + 1).astype(int), size - 1)
        if (hi < lo).any():
            continue
        gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        (ax, ay), (bx, by), (cx, cy) = p
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(area) < 1e-9:
            continue
        w1 = ((gx - ax) * (cy - ay) - (cx - ax) * (gy - ay)) / area
        w2 = ((bx - ax) * (gy - ay) - (gx - ax) * (by - ay)) / area
        w0 = 1 - w1 - w2
        hit = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not hit.any():
            continue
        w = np.stack([w0[hit], w1[hit], w2[hit]], axis=1)
        out[gy[hit], gx[hit]] = w @ values[tri]
        cover[gy[hit], gx[hit]] = True
    return out, cover


def spread(image, cover):
    """Extends the painted area past UV seams."""
    near = ndimage.distance_transform_edt(~cover, return_distances=False, return_indices=True)
    return image[tuple(near)]


def bake(uv, tris, chart_pos, chart_normal, size=2048):
    surface, cover = raster(uv, tris, np.concatenate([chart_pos, chart_normal], axis=1), size)
    x, y, nz = np.abs(surface[..., 0]), surface[..., 1], surface[..., 5]
    sheets = charts()
    front = np.clip(nz / 0.30 * 0.5 + 0.5, 0, 1)
    ident = np.zeros((size, size), np.uint8)
    depth, grain, soft = (np.zeros((size, size), np.float32) for _ in range(3))
    layers = {}
    for view in (FRONT, BACK):
        sid, sdepth, sphase, ssoft = sheets[view]
        d = sample(sdepth, x, y)
        g = sample(sid, x, y, order=0)
        wave = np.sin(sample(sphase, x, y, order=0) * 2 * np.pi / 0.0042 + 0.7 * np.sin(y * 90) + 0.5 * np.sin(x * 140))
        layers[view] = (d, g, wave, sample(ssoft, x, y))
    use_front = front >= 0.5
    for view, pick in ((FRONT, use_front), (BACK, ~use_front)):
        d, g, wave, u = layers[view]
        ident[pick], depth[pick], grain[pick], soft[pick] = g[pick], d[pick], wave[pick], u[pick]
    edge = np.clip(depth / 0.0034, 0, 1)
    edge = edge * edge * (3 - 2 * edge)
    belly = 1 - (1 - np.clip(depth / 0.026, 0, 1)) ** 2
    skin = 0.0046 * (1 - (1 - np.clip(soft / 0.030, 0, 1)) ** 2) + 0.0006 * np.clip(soft / 0.006, 0, 1)
    ident[(depth <= 0) | ~cover] = 0
    return {'surface': surface, 'cover': cover, 'ident': ident, 'edge': edge * cover, 'belly': belly * cover, 'grain': grain * edge, 'skin': skin * cover}

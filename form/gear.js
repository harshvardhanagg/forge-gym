import {
  BufferGeometry, CanvasTexture, CylinderGeometry, Group, LatheGeometry, Matrix4, Mesh, MeshStandardMaterial, Quaternion, RepeatWrapping,
  RingGeometry, RoundedBoxGeometry, SRGBColorSpace, Vector2, Vector3, Vector4, Float32BufferAttribute, mergeGeometries,
} from '../js/vendor/three.js'

const Y = new Vector3(0, 1, 0)
const Z = new Vector3(0, 0, 1)

const FINISH = {
  pad: { color: '#4a3223', roughness: 0.52, metalness: 0, envMapIntensity: 1.5 },
  frame: { color: '#3d3b37', roughness: 0.5, metalness: 0.35, envMapIntensity: 1.7 },
  steel: { color: '#c9c6bd', roughness: 0.3, metalness: 1, envMapIntensity: 4 },
  chrome: { color: '#b9b5aa', roughness: 0.22, metalness: 1, envMapIntensity: 4 },
  iron: { color: '#2f2e2b', roughness: 0.55, metalness: 0.5, envMapIntensity: 1.8 },
  rubber: { color: '#1f1f1d', roughness: 0.66, metalness: 0, envMapIntensity: 1.5 },
  plastic: { color: '#34322e', roughness: 0.6, metalness: 0, envMapIntensity: 1.2 },
  brass: { color: '#c4a46c', roughness: 0.34, metalness: 1, envMapIntensity: 3 },
  wood: { color: '#7a5a3a', roughness: 0.68, metalness: 0, envMapIntensity: 0.9 },
  mat: { color: '#34373a', roughness: 0.92, metalness: 0, envMapIntensity: 0.7 },
  belt: { color: '#26251f', roughness: 0.9, metalness: 0, envMapIntensity: 0.6 },
  cable: { color: '#8d8a82', roughness: 0.42, metalness: 0.8, envMapIntensity: 2.4 },
  rope: { color: '#a3957b', roughness: 0.92, metalness: 0, envMapIntensity: 0.8 },
  screen: { color: '#171716', roughness: 0.25, metalness: 0, envMapIntensity: 2 },
}
const FOCUS = 12

/** Gear between the camera and the lifter turns to glass, but only where it would hide him. */
export function cutaway(material, shared) {
  material.transparent = true
  material.onBeforeCompile = shader => {
    shader.uniforms.uFocus = shared.uFocus
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\nuniform vec4 uFocus[${FOCUS}];`)
      .replace('#include <opaque_fragment>', `
        float solid = 1.0;
        for (int i = 0; i < ${FOCUS}; i++) {
          vec3 line = normalize(uFocus[i].xyz);
          vec3 at = -vViewPosition;
          float along = dot(at, line);
          float beside = length(at - line * along);
          float before = length(uFocus[i].xyz) - along;
          float open = (1.0 - smoothstep(uFocus[i].w * 0.72, uFocus[i].w * 1.15, beside)) * smoothstep(0.16, 0.34, before);
          solid = min(solid, 1.0 - open);
        }
        diffuseColor.a *= mix(0.05, 1.0, solid);
        #include <opaque_fragment>`)
  }
  return material
}

export function sharedFocus() {
  return { uFocus: { value: Array.from({ length: FOCUS }, () => new Vector4(0, 0, -100, 0.001)) } }
}

export class Gear {
  constructor(spec, shared) {
    this.root = new Group()
    this.groups = {}
    this.shared = shared
    this.materials = new Map()
    this.textures = []
    for (const [name, parts] of Object.entries(spec.groups)) {
      const group = new Group()
      this.groups[name] = group
      this.root.add(group)
      this.fill(group, parts)
    }
    this.cables = spec.cables.map(c => this.makeCable(c))
    this.belts = (spec.belts || []).map(b => this.makeBelt(b))
    this.ropes = (spec.ropes || []).map(r => this.makeRope(r))
  }

  material(name, through, map) {
    const key = `${name}|${through}|${map ? map.id : ''}`
    if (!this.materials.has(key)) {
      const base = new MeshStandardMaterial({ ...FINISH[name], ...(map ? { map, color: '#ffffff' } : {}) })
      this.materials.set(key, through ? cutaway(base, this.shared) : base)
    }
    return this.materials.get(key)
  }

  fill(group, parts) {
    const piles = new Map()
    const put = (geometry, material, through, map) => {
      const key = `${material}|${through}|${map ? map.id : ''}`
      if (!piles.has(key)) piles.set(key, { material: this.material(material, through, map), list: [] })
      const plain = geometry.index ? geometry.toNonIndexed() : geometry
      for (const name of Object.keys(plain.attributes)) if (!['position', 'normal', 'uv'].includes(name)) plain.deleteAttribute(name)
      piles.get(key).list.push(plain)
    }
    for (const part of parts) {
      const through = part.g !== 0
      if (part.k === 'plate') {
        put(aim(plateShape(part.r, part.t), part.a, part.p), part.m, through)
        put(aim(plateHub(part.r, part.t), part.a, part.p), 'iron', through)
        if (part.f && part.x) {
          const outward = part.a.map(v => v * part.f)
          const ring = new RingGeometry(part.r * 0.25, part.r * 0.868, 64)
          ring.applyMatrix4(new Matrix4().compose(
            new Vector3(...part.p).addScaledVector(new Vector3(...outward), part.t * 0.322),
            facing(outward), new Vector3(1, 1, 1)))
          put(ring, 'rubber', through, this.print(part.x))
        }
      } else put(shape(part), part.m, through)
    }
    for (const { material, list } of piles.values()) {
      const mesh = new Mesh(list.length > 1 ? mergeGeometries(list) : list[0], material)
      mesh.castShadow = mesh.receiveShadow = true
      if (material.transparent) mesh.renderOrder = 5
      group.add(mesh)
    }
  }

  print(text) {
    this.prints ??= {}
    if (!this.prints[text]) {
      this.prints[text] = plateText(text)
      this.textures.push(this.prints[text])
    }
    return this.prints[text]
  }

  makeCable(spec) {
    const mesh = () => {
      const m = new Mesh(new CylinderGeometry(spec.r, spec.r, 1, 8), this.material(spec.m, false))
      m.castShadow = true
      this.root.add(m)
      return m
    }
    const stops = spec.stops.map(([group, p]) => ({ group, local: new Vector3(...p), world: new Vector3() }))
    return { stops, parts: stops.slice(1).map(mesh) }
  }

  makeBelt(spec) {
    const texture = beltTexture()
    texture.repeat.set(1, spec.s[2] / 0.9)
    this.textures.push(texture)
    const mesh = new Mesh(new RoundedBoxGeometry(...spec.s, 2, Math.min(...spec.s) / 2.05), new MeshStandardMaterial({ ...FINISH.belt, map: texture, color: '#ffffff' }))
    this.materials.set(mesh.uuid, mesh.material)
    mesh.position.set(...spec.p)
    if (spec.R) mesh.quaternion.setFromRotationMatrix(columns(spec.R))
    mesh.receiveShadow = true
    this.root.add(mesh)
    return { mesh, texture, speed: spec.v }
  }

  /** A skipping rope: a loop hanging between two hands, swung round by `spin` turns per loop of the clip. */
  makeRope(spec) {
    const count = 40
    const mesh = new Mesh(new BufferGeometry(), this.material(spec.m || 'rope', false))
    mesh.castShadow = true
    mesh.frustumCulled = false
    this.root.add(mesh)
    const ends = [spec.a, spec.b].map(([group, p]) => ({ group, local: new Vector3(...p), world: new Vector3() }))
    return { spec, mesh, ends, count, points: Array.from({ length: count + 1 }, () => new Vector3()) }
  }

  at(stop) {
    stop.world.copy(stop.local)
    const group = stop.group === 'world' ? null : this.groups[stop.group]
    return group ? stop.world.applyQuaternion(group.quaternion).add(group.position) : stop.world
  }

  update(time, metric) {
    for (const { stops, parts } of this.cables) {
      stops.forEach(s => this.at(s))
      parts.forEach((mesh, i) => stretch(mesh, stops[i].world, stops[i + 1].world))
    }
    for (const { texture, speed } of this.belts) texture.offset.y = (time * speed / 0.9) % 1
    for (const rope of this.ropes) this.swing(rope, metric(rope.spec.spin))
  }

  swing({ spec, mesh, ends, count, points }, turns) {
    const [a, b] = ends.map(e => this.at(e))
    const across = b.clone().sub(a)
    const width = across.length()
    const sag = Math.sqrt(Math.max((spec.length * spec.length - width * width) * 0.19, 0.01))
    const angle = turns * Math.PI * 2
    const away = new Vector3(0, -Math.cos(angle), Math.sin(angle))
    for (let i = 0; i <= count; i++) {
      const s = i / count
      const belly = Math.pow(Math.sin(Math.PI * s), 0.72) * sag
      points[i].copy(a).addScaledVector(across, s).addScaledVector(away, belly)
      if (spec.floor !== undefined) points[i].y = Math.max(points[i].y, spec.floor)
    }
    mesh.geometry.dispose()
    mesh.geometry = sweep(points, spec.r || 0.0035, 6)
  }

  dispose() {
    this.root.traverse(o => o.geometry?.dispose())
    this.materials.forEach(m => m.dispose())
    this.textures.forEach(t => t.dispose())
    this.root.removeFromParent()
  }
}

// Shapes

const columns = r => new Matrix4().set(r[0], r[3], r[6], 0, r[1], r[4], r[7], 0, r[2], r[5], r[8], 0, 0, 0, 0, 1)

function facing(axis) {
  const n = new Vector3(...axis).normalize()
  const q = new Quaternion().setFromUnitVectors(Z, n)
  // Keep lettering the right way up.
  const up = Y.clone().applyQuaternion(q)
  const want = Math.abs(n.y) > 0.9 ? Z.clone() : Y.clone().addScaledVector(n, -n.y).normalize()
  const angle = Math.atan2(up.clone().cross(want).dot(n), up.dot(want))
  return new Quaternion().setFromAxisAngle(n, angle).multiply(q)
}

function aim(geometry, axis, at) {
  return geometry.applyMatrix4(new Matrix4().compose(new Vector3(...at), new Quaternion().setFromUnitVectors(Y, new Vector3(...axis).normalize()), new Vector3(1, 1, 1)))
}

function shape(part) {
  switch (part.k) {
    case 'box': {
      const geometry = new RoundedBoxGeometry(...part.s, part.r > 0.012 ? 4 : 2, part.r)
      const m = part.R ? columns(part.R) : new Matrix4()
      return geometry.applyMatrix4(m.setPosition(...part.p))
    }
    case 'rod': {
      const a = new Vector3(...part.a)
      const b = new Vector3(...part.b)
      const length = a.distanceTo(b)
      const r = part.r
      const e = part.cap ? Math.min(r * 0.55, length / 3) : Math.min(0.0018, r * 0.2)
      const profile = part.cap
        ? [[0, 0], [r * 0.45, 0], [r * 0.78, e * 0.2], [r * 0.95, e * 0.58], [r, e], [r, length - e], [r * 0.95, length - e * 0.58], [r * 0.78, length - e * 0.2], [r * 0.45, length], [0, length]]
        : [[0, 0], [r - e, 0], [r, e], [r, length - e], [r - e, length], [0, length]]
      return aim(turned(profile, part.n || 24), b.sub(a).toArray(), part.a)
    }
    case 'tube': return sweep(rounded(part.pts.map(p => new Vector3(...p)), part.bend), part.r, 14)
    case 'lathe': return aim(turned(part.pts, 48), part.a, part.p)
    case 'prism': {
      const { r, l, n, e } = part
      const body = turned([[0, -l / 2], [r - e, -l / 2], [r, -l / 2 + e], [r, l / 2 - e], [r - e, l / 2], [0, l / 2]], n)
      const flat = body.toNonIndexed()
      flat.computeVertexNormals()
      flat.rotateY((part.o || 0) * Math.PI / 180)
      return aim(flat, part.a, part.p)
    }
    default: throw new Error(`unknown part ${part.k}`)
  }
}

/** A lathe with crisp edges where the outline turns sharply. */
function turned(profile, segments) {
  const points = []
  profile.forEach(([r, y], i) => {
    const before = profile[i - 1]
    const after = profile[i + 1]
    points.push(new Vector2(Math.max(r, 0), y))
    if (before && after) {
      const a = Math.atan2(y - before[1], r - before[0])
      const b = Math.atan2(after[1] - y, after[0] - r)
      const bend = Math.abs(Math.atan2(Math.sin(b - a), Math.cos(b - a)))
      if (bend > 0.6) points.push(new Vector2(Math.max(r, 0), y))
    }
  })
  return new LatheGeometry(points, segments)
}

/** Rounds the corners of a polyline. */
function rounded(points, bend) {
  if (!bend) return points
  const out = [points[0]]
  for (let i = 1; i < points.length - 1; i++) {
    const [a, b, c] = [points[i - 1], points[i], points[i + 1]]
    const cut = Math.min(bend, a.distanceTo(b) * 0.48, b.distanceTo(c) * 0.48)
    const from = b.clone().addScaledVector(a.clone().sub(b).normalize(), cut)
    const to = b.clone().addScaledVector(c.clone().sub(b).normalize(), cut)
    for (let k = 0; k <= 6; k++) {
      const t = k / 6
      out.push(from.clone().multiplyScalar((1 - t) ** 2).addScaledVector(b, 2 * t * (1 - t)).addScaledVector(to, t * t))
    }
  }
  out.push(points.at(-1))
  return out
}

/** A round tube along a polyline, closed at both ends. */
function sweep(points, radius, sides) {
  const n = points.length
  const position = []
  const normal = []
  const uv = []
  const index = []
  let up = null
  const ahead = new Vector3()
  for (let i = 0; i < n; i++) {
    ahead.copy(points[Math.min(i + 1, n - 1)]).sub(points[Math.max(i - 1, 0)]).normalize()
    if (!up) up = Math.abs(ahead.y) > 0.9 ? new Vector3(1, 0, 0) : new Vector3(0, 1, 0)
    up.addScaledVector(ahead, -up.dot(ahead)).normalize()
    const side = ahead.clone().cross(up)
    for (let k = 0; k <= sides; k++) {
      const a = (k / sides) * Math.PI * 2
      const d = up.clone().multiplyScalar(Math.cos(a)).addScaledVector(side, Math.sin(a))
      position.push(points[i].x + d.x * radius, points[i].y + d.y * radius, points[i].z + d.z * radius)
      normal.push(d.x, d.y, d.z)
      uv.push(k / sides, i / n)
    }
  }
  const ring = sides + 1
  for (let i = 0; i < n - 1; i++) {
    for (let k = 0; k < sides; k++) {
      const a = i * ring + k
      index.push(a, a + 1, a + ring, a + 1, a + ring + 1, a + ring)
    }
  }
  for (const [i, flip] of [[0, 1], [n - 1, -1]]) {
    const d = points[i].clone().sub(points[i + flip]).normalize()
    const centre = position.length / 3
    position.push(points[i].x, points[i].y, points[i].z)
    normal.push(d.x, d.y, d.z)
    uv.push(0.5, 0.5)
    for (let k = 0; k <= sides; k++) {
      const j = (i * ring + k) * 3
      position.push(position[j], position[j + 1], position[j + 2])
      normal.push(d.x, d.y, d.z)
      uv.push(0.5, 0.5)
    }
    for (let k = 0; k < sides; k++) {
      if (flip > 0) index.push(centre, centre + k + 2, centre + k + 1)
      else index.push(centre, centre + k + 1, centre + k + 2)
    }
  }
  const geometry = new BufferGeometry()
  geometry.setAttribute('position', new Float32BufferAttribute(position, 3))
  geometry.setAttribute('normal', new Float32BufferAttribute(normal, 3))
  geometry.setAttribute('uv', new Float32BufferAttribute(uv, 2))
  geometry.setIndex(index)
  return geometry
}

function stretch(mesh, a, b) {
  const d = b.clone().sub(a)
  const length = d.length()
  mesh.position.copy(a).addScaledVector(d, 0.5)
  mesh.scale.set(1, Math.max(length, 1e-4), 1)
  mesh.quaternion.setFromUnitVectors(Y, d.divideScalar(length || 1))
}

function plateShape(r, t) {
  const h = t / 2
  const k = r / 0.225
  const ring = (x, y) => [x * k, y * h]
  return turned([
    ring(0.026, -0.9), ring(0.05, -0.9), ring(0.054, -0.62), ring(0.19, -0.62), ring(0.197, -1), ring(0.216, -1), ring(0.2235, -0.72), ring(0.225, -0.4),
    ring(0.225, 0.4), ring(0.2235, 0.72), ring(0.216, 1), ring(0.197, 1), ring(0.19, 0.62), ring(0.054, 0.62), ring(0.05, 0.9), ring(0.026, 0.9),
  ], 72)
}

function plateHub(r, t) {
  const k = Math.max(r / 0.225, 0.62)
  const h = t / 2 + 0.0015
  return turned([[0.0255, -h], [0.046 * k, -h], [0.046 * k, h], [0.0255, h]], 40)
}

// Prints

function canvas(width, height, draw) {
  const c = document.createElement('canvas')
  c.width = width
  c.height = height
  draw(c.getContext('2d'), width, height)
  const texture = new CanvasTexture(c)
  texture.colorSpace = SRGBColorSpace
  texture.anisotropy = 8
  return texture
}

function plateText(text) {
  return canvas(1024, 1024, (g, w) => {
    const c = w / 2
    g.fillStyle = '#1f1f1d'
    g.fillRect(0, 0, w, w)
    g.strokeStyle = 'rgba(196,164,108,0.9)'
    g.lineWidth = 5
    g.beginPath()
    g.arc(c, c, w * 0.465, 0, Math.PI * 2)
    g.stroke()
    g.fillStyle = '#e4ded2'
    g.textAlign = 'center'
    g.textBaseline = 'middle'
    const arc = (word, radius, centre, size, spacing) => {
      g.font = `600 ${size}px Georgia, 'Times New Roman', serif`
      const step = spacing / radius
      ;[...word].forEach((ch, i) => {
        const a = centre + (i - (word.length - 1) / 2) * step
        g.save()
        g.translate(c + Math.cos(a) * radius, c + Math.sin(a) * radius)
        g.rotate(a + Math.PI / 2)
        g.fillText(ch, 0, 0)
        g.restore()
      })
    }
    arc('FORGE', w * 0.33, -Math.PI / 2, 118, 112)
    arc(text, w * 0.33, Math.PI / 2, 92, 74)
  })
}

function beltTexture() {
  const texture = canvas(256, 512, (g, w, h) => {
    g.fillStyle = '#26251f'
    g.fillRect(0, 0, w, h)
    for (let i = 0; i < 5200; i++) {
      g.fillStyle = `rgba(236,231,220,${Math.random() * 0.09})`
      g.fillRect(Math.random() * w, Math.random() * h, 1.6, 1.6)
    }
    g.fillStyle = 'rgba(196,164,108,0.55)'
    g.fillRect(w * 0.06, 0, 3, h)
    g.fillRect(w * 0.94 - 3, 0, 3, h)
    g.fillStyle = 'rgba(236,231,220,0.16)'
    for (let i = 0; i < 2; i++) g.fillRect(w * 0.3, (i + 0.25) * h / 2, w * 0.4, 7)
  })
  texture.wrapS = texture.wrapT = RepeatWrapping
  return texture
}

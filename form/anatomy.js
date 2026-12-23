import { Quaternion, Vector3 } from '../js/vendor/three.js'

/** Everyday name, anatomical name, and what the muscle does, for groups and for single parts. */
export const MUSCLES = {
  quads: ['Quads', 'Quadriceps', 'Straighten your knees.'],
  hamstrings: ['Hamstrings', 'Biceps femoris, semitendinosus, semimembranosus', 'Bend your knees and pull your hips straight.'],
  glutes: ['Glutes', 'Gluteus maximus', 'Drive your hips forward.'],
  sideGlutes: ['Side glutes', 'Gluteus medius and minimus', 'Move your leg out and keep your hips level.'],
  adductors: ['Inner thighs', 'Adductors', 'Pull your legs together and help your hips straighten.'],
  hipFlexors: ['Hip flexors', 'Iliopsoas and sartorius', 'Lift your thighs.'],
  calves: ['Calves', 'Gastrocnemius and soleus', 'Push up onto your toes.'],
  shins: ['Shins', 'Tibialis anterior', 'Lift your toes.'],
  abs: ['Abs', 'Rectus abdominis', 'Curl your trunk and stop your back from arching.'],
  obliques: ['Obliques', 'External and internal obliques', 'Turn your trunk and stop it from twisting.'],
  erectors: ['Lower back', 'Erector spinae', 'Hold your back straight.'],
  lats: ['Lats', 'Latissimus dorsi', 'Pull your arms down and back.'],
  traps: ['Traps', 'Trapezius', 'Move and steady your shoulder blades.'],
  chest: ['Chest', 'Pectoralis major', 'Push your arms forward and together.'],
  frontDelts: ['Front delts', 'Anterior deltoid', 'Raise your arms in front of you.'],
  sideDelts: ['Side delts', 'Lateral deltoid', 'Raise your arms out to the sides.'],
  rearDelts: ['Rear delts', 'Posterior deltoid', 'Pull your arms back.'],
  biceps: ['Biceps', 'Biceps brachii', 'Bend your elbows and turn your palms up.'],
  triceps: ['Triceps', 'Triceps brachii', 'Straighten your elbows.'],
  forearms: ['Forearms', 'Wrist and finger flexors and extensors', 'Grip, and steady your wrists.'],
  rotatorCuff: ['Rotator cuff', 'Infraspinatus and teres minor', 'Keeps your shoulder joint centred.'],
  serratus: ['Serratus', 'Serratus anterior', 'Holds your shoulder blades against your ribs.'],
  neck: ['Neck', 'Sternocleidomastoid', 'Turns and steadies your head.'],
  upperChest: ['Upper chest', 'Pectoralis major, upper part', 'Pushes your arms up and forward.'],
  lowerChest: ['Mid and lower chest', 'Pectoralis major, main part', 'Pushes your arms forward and together.'],
  upperTraps: ['Upper traps', 'Upper trapezius', 'Lifts your shoulders.'],
  midTraps: ['Mid back', 'Middle trapezius and rhomboids', 'Pulls your shoulder blades together.'],
  lowerTraps: ['Lower traps', 'Lower trapezius', 'Pulls your shoulder blades down.'],
  teresMajor: ['Teres major', 'Teres major', 'Helps the lats pull your arms down.'],
  brachialis: ['Brachialis', 'Brachialis', 'Bends your elbow, whichever way your palm faces.'],
  brachioradialis: ['Brachioradialis', 'Brachioradialis', 'Bends your elbow when your thumb points up.'],
  rectusFemoris: ['Front quad', 'Rectus femoris', 'Straightens your knee and lifts your thigh.'],
  vastusLateralis: ['Outer quad', 'Vastus lateralis', 'Straightens your knee.'],
  vastusMedialis: ['Inner quad', 'Vastus medialis', 'Straightens your knee and steadies your kneecap.'],
  gastrocnemius: ['Upper calf', 'Gastrocnemius', 'Lifts your heels, most with straight knees.'],
  soleus: ['Lower calf', 'Soleus', 'Lifts your heels, most with bent knees.'],
  tricepsLong: ['Long head', 'Triceps, long head', 'Straightens your elbow; stretched when your arm is overhead.'],
  tricepsLateral: ['Outer triceps', 'Triceps, lateral head', 'Straightens your elbow.'],
  forearmFlexors: ['Inner forearm', 'Wrist and finger flexors', 'Grip and curl your wrist.'],
  forearmExtensors: ['Outer forearm', 'Wrist and finger extensors', 'Keep your wrist straight.'],
  bicepsFemoris: ['Outer hamstring', 'Biceps femoris', 'Bends your knee and straightens your hip.'],
  semitendinosus: ['Inner hamstring', 'Semitendinosus and semimembranosus', 'Bends your knee and straightens your hip.'],
  tfl: ['Front of the hip', 'Tensor fasciae latae', 'Lifts your leg forward and out.'],
  peroneals: ['Outer shin', 'Fibularis muscles', 'Steady your ankle.'],
}

/** Rough body shape, used to tell whether a muscle is hidden behind an arm or a leg. */
const LIMBS = [
  ['root', 'spine01', 0.125], ['neck01', 'head', 0.07], ['head', 'head', 0.10],
  ...['L', 'R'].flatMap(s => [
    [`upperarm01.${s}`, `lowerarm01.${s}`, 0.052], [`lowerarm01.${s}`, `wrist.${s}`, 0.042], [`wrist.${s}`, `finger3-1.${s}`, 0.045],
    [`upperleg01.${s}`, `lowerleg01.${s}`, 0.078], [`lowerleg01.${s}`, `foot.${s}`, 0.055],
  ]),
]

/** The same for his outline on screen, which labels keep clear of. */
const OUTLINE = [
  ...LIMBS, ['spine05', 'spine01', 0.145], ['upperarm01.L', 'upperarm01.R', 0.07], ['upperleg01.L', 'upperleg01.R', 0.11],
  ...['L', 'R'].map(s => [`foot.${s}`, `toe3-1.${s}`, 0.04]),
]

const a = new Vector3()
const b = new Vector3()
const c = new Vector3()
const q = new Quaternion()

/** Keeps track of where each named muscle is on the moving body. */
export class Anatomy {
  constructor(muscles, rig) {
    this.rig = rig
    this.ids = ['none', ...muscles.map(m => m.id)]
    this.group = Object.fromEntries(muscles.map(m => [m.id, m.group]))
    this.spots = Object.fromEntries(muscles.map(m => [m.id, m.at.map(s => ({
      part: m.id, size: s.size, rest: new Vector3(...s.p), normal: new Vector3(...s.n), bones: s.b, weights: s.w, at: new Vector3(), out: new Vector3(),
    }))]))
  }

  /** The id-map entries that a group or a part covers. */
  parts(id) {
    return id in this.group ? [id] : Object.keys(this.group).filter(p => this.group[p] === id)
  }

  /** What a tapped part belongs to in this exercise: the part itself if it is listed, else its group. */
  owner(part, listed) {
    return listed.has(part) ? part : listed.has(this.group[part]) ? this.group[part] : null
  }

  /** Current world position and outward direction of a muscle's pin. */
  locate(spot) {
    spot.at.set(0, 0, 0)
    spot.out.set(0, 0, 0)
    const { bones, skeleton } = this.rig
    for (let i = 0; i < 4; i++) {
      const w = spot.weights[i]
      if (!w) continue
      const bone = bones[spot.bones[i]]
      spot.at.addScaledVector(a.copy(spot.rest).applyMatrix4(skeleton.boneInverses[spot.bones[i]]).applyMatrix4(bone.matrixWorld), w)
      spot.out.addScaledVector(b.copy(spot.normal).applyQuaternion(bone.getWorldQuaternion(q)), w)
    }
    spot.out.normalize()
    return spot
  }

  /** 0 when a spot faces away or something is in front of it, up to 1 when it faces the camera. */
  visible(spot, eye, joints) {
    const towards = a.copy(eye).sub(spot.at).normalize()
    const facing = towards.dot(spot.out)
    if (facing < 0.12) return 0
    for (const [from, to, r] of LIMBS) {
      const p = joints[from]
      const d = joints[to]
      if (near(spot.at, p, d) < r * 1.5) continue
      if (between(spot.at, eye, p, d) < r * 0.9) return 0
    }
    return Math.min(1, (facing - 0.12) * 1.6)
  }

  /** The lifter as overlapping circles on screen, in CSS pixels. */
  outline({ camera, size }) {
    const { byName } = this.rig
    const zoom = size.y / 2 / Math.tan(camera.fov * Math.PI / 360)
    const circles = []
    const add = (point, r) => {
      const { x, y, z } = point.applyMatrix4(camera.matrixWorldInverse)
      if (z < -0.2) circles.push({ x: size.x / 2 - (x / z) * zoom, y: size.y / 2 + (y / z) * zoom, r: (r / -z) * zoom })
    }
    for (const [from, to, r] of OUTLINE) {
      const p = byName[from].getWorldPosition(a)
      const d = byName[to].getWorldPosition(b)
      const n = Math.max(1, Math.ceil(p.distanceTo(d) / r))
      for (let i = 0; i <= n; i++) add(c.copy(p).lerp(d, i / n), r)
    }
    add(c.set(0, 0.085, 0.02).applyQuaternion(byName.head.getWorldQuaternion(q)).add(byName.head.getWorldPosition(a)), 0.115)
    return circles
  }

  joints() {
    const out = {}
    for (const [from, to] of LIMBS) for (const name of [from, to]) out[name] ??= this.rig.byName[name].getWorldPosition(new Vector3())
    return out
  }
}

function near(p, from, to) {
  c.copy(to).sub(from)
  const t = Math.min(Math.max(b.copy(p).sub(from).dot(c) / Math.max(c.lengthSq(), 1e-9), 0), 1)
  return b.copy(from).addScaledVector(c, t).distanceTo(p)
}

/** Smallest distance between a line of sight and a limb. */
function between(p, eye, from, to) {
  let best = 1
  for (let i = 0; i <= 4; i++) {
    const s = b.copy(from).lerp(to, i / 4)
    const line = c.copy(eye).sub(p)
    const t = Math.min(Math.max(s.clone().sub(p).dot(line) / line.lengthSq(), 0), 1)
    best = Math.min(best, s.distanceTo(line.multiplyScalar(t).add(p)))
  }
  return best
}

/** Finds the muscle under a ray: skins the body on the CPU once, then tests every triangle. */
export function pickMuscle(mesh, ray, idMap) {
  const { position, uv, skinIndex, skinWeight } = mesh.geometry.attributes
  const index = mesh.geometry.index.array
  const m = mesh.skeleton.boneMatrices
  const n = position.count
  const world = new Float32Array(n * 3)
  for (let i = 0; i < n; i++) {
    const x = position.getX(i), y = position.getY(i), z = position.getZ(i)
    let X = 0, Y = 0, Z = 0
    for (let k = 0; k < 4; k++) {
      const w = skinWeight.getComponent(i, k)
      if (!w) continue
      const o = skinIndex.getComponent(i, k) * 16
      X += w * (m[o] * x + m[o + 4] * y + m[o + 8] * z + m[o + 12])
      Y += w * (m[o + 1] * x + m[o + 5] * y + m[o + 9] * z + m[o + 13])
      Z += w * (m[o + 2] * x + m[o + 6] * y + m[o + 10] * z + m[o + 14])
    }
    world[i * 3] = X; world[i * 3 + 1] = Y; world[i * 3 + 2] = Z
  }
  const { origin: o, direction: d } = ray
  let best = null
  for (let f = 0; f < index.length; f += 3) {
    const i = index[f] * 3, j = index[f + 1] * 3, k = index[f + 2] * 3
    const e1x = world[j] - world[i], e1y = world[j + 1] - world[i + 1], e1z = world[j + 2] - world[i + 2]
    const e2x = world[k] - world[i], e2y = world[k + 1] - world[i + 1], e2z = world[k + 2] - world[i + 2]
    const px = d.y * e2z - d.z * e2y, py = d.z * e2x - d.x * e2z, pz = d.x * e2y - d.y * e2x
    const det = e1x * px + e1y * py + e1z * pz
    if (det < 1e-12) continue
    const tx = o.x - world[i], ty = o.y - world[i + 1], tz = o.z - world[i + 2]
    const u = (tx * px + ty * py + tz * pz) / det
    if (u < 0 || u > 1) continue
    const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x
    const v = (d.x * qx + d.y * qy + d.z * qz) / det
    if (v < 0 || u + v > 1) continue
    const t = (e2x * qx + e2y * qy + e2z * qz) / det
    if (t > 0 && (!best || t < best.t)) best = { t, u, v, f }
  }
  if (!best) return null
  const { u, v, f, t } = best
  const w = 1 - u - v
  const at = k => uv.getX(index[f]) * (k ? 0 : w) + uv.getX(index[f + 1]) * (k ? 0 : u) + uv.getX(index[f + 2]) * (k ? 0 : v)
    + uv.getY(index[f]) * (k ? w : 0) + uv.getY(index[f + 1]) * (k ? u : 0) + uv.getY(index[f + 2]) * (k ? v : 0)
  const size = idMap.width
  const px = Math.min(size - 1, Math.floor(at(0) * size))
  const py = Math.min(size - 1, Math.floor((1 - at(1)) * size))
  // Grooves between muscles are thin, so look around a little for the nearest one.
  for (const r of [0, 2, 4, 7, 11]) {
    for (let k = 0; k < (r ? 12 : 1); k++) {
      const x = Math.round(px + r * Math.cos(k * Math.PI / 6))
      const y = Math.round(py + r * Math.sin(k * Math.PI / 6))
      const id = Math.round((idMap.data[(Math.min(Math.max(y, 0), size - 1) * size + Math.min(Math.max(x, 0), size - 1)) * 4] || 0) / 6)
      if (id) return { id, t }
    }
  }
  return { id: 0, t }
}

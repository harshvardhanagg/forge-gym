import { Quaternion, Vector3 } from '../js/vendor/three.js'

/** Reads a motion file: the lifter's pose, the moving gear and the numbers, for every take and moment. */
export class Motion {
  constructor(file) {
    const { header } = file
    this.header = header
    this.takes = header.v === 3 ? unpack(file) : plain(file)
    this.qa = new Quaternion()
    this.qb = new Quaternion()
    this.qc = new Quaternion()
    this.point = new Vector3()
  }

  at(take, time) {
    const f = Math.min(Math.max(time * this.header.fps, 0), take.frames - 1)
    const i = Math.min(Math.floor(f), Math.max(take.frames - 2, 0))
    return [i, f - i]
  }

  vec(array, i, k, out) {
    const j = i * 3
    return out.set(array[j] + (array[j + 3] - array[j]) * k, array[j + 1] + (array[j + 4] - array[j + 1]) * k, array[j + 2] + (array[j + 5] - array[j + 2]) * k)
  }

  quat(array, stride, i, k, slot, out) {
    this.qa.fromArray(array, (i * stride + slot) * 4).normalize()
    this.qb.fromArray(array, ((i + 1) * stride + slot) * 4).normalize()
    return out.copy(this.qa).slerp(this.qb, k)
  }

  /** Bones that never move in this exercise. Call once after loading. */
  settle(bones) {
    this.header.still.forEach((q, b) => bones[b].quaternion.fromArray(q))
  }

  pose(name, time, bones) {
    const take = this.takes[name]
    const [i, k] = this.at(take, time)
    const { moving } = this.header
    for (let m = 0; m < moving.length; m++) this.quat(take.quats, moving.length, i, k, m, bones[moving[m]].quaternion)
    this.vec(take.root, i, k, bones[0].position)
  }

  /** Eases out of another take so switching between wrong and right is smooth. */
  blend(name, time, bones, amount) {
    const take = this.takes[name]
    const [i, k] = this.at(take, time)
    const { moving } = this.header
    for (let m = 0; m < moving.length; m++) bones[moving[m]].quaternion.slerp(this.quat(take.quats, moving.length, i, k, m, this.qc), amount)
    bones[0].position.lerp(this.vec(take.root, i, k, this.point), amount)
  }

  track(name, key, time, position, quaternion, from, amount = 0) {
    const take = this.takes[name]
    const [i, k] = this.at(take, time)
    const t = take.tracks[key]
    this.vec(t.p, i, k, position)
    this.quat(t.q, 1, i, k, 0, quaternion)
    if (from && amount > 0) {
      const other = this.takes[from]
      const [j, f] = this.at(other, time)
      position.lerp(this.vec(other.tracks[key].p, j, f, this.point), amount)
      quaternion.slerp(this.quat(other.tracks[key].q, 1, j, f, 0, this.qc), amount)
    }
  }

  metric(name, key, time) {
    const take = this.takes[name]
    const m = take.metrics[key]
    if (!m) return 0
    const [i, k] = this.at(take, time)
    return m[i] + (m[Math.min(i + 1, m.length - 1)] - m[i]) * k
  }

  /** Where a point on a piece of gear goes over the whole take. */
  path(name, key, offset) {
    const take = this.takes[name]
    const t = take.tracks[key]
    const out = []
    for (let i = 0; i < take.frames; i++) {
      this.qa.fromArray(t.q, i * 4).normalize()
      out.push(new Vector3(...offset).applyQuaternion(this.qa).add(this.point.fromArray(t.p, i * 3)))
    }
    return out
  }
}

/** Every channel is stored as the change from the frame before, low bytes first and then high bytes, which packs far smaller. */
function unpack({ header, buffer, base }) {
  const bytes = new Uint8Array(buffer, base)
  const takes = {}
  let at = 0
  for (const [name, take] of Object.entries(header.takes)) {
    const n = take.frames
    const channels = header.moving.length * 4 + 3 + header.tracks.length * 7 + take.metrics.length
    const size = channels * n
    const column = (c, put) => {
      let value = 0
      for (let i = 0; i < n; i++) {
        const k = at + c * n + i
        value = (value + bytes[k] + (bytes[k + size] << 8)) & 0xffff
        put(i, value > 32767 ? value - 65536 : value)
      }
    }
    let c = 0
    const block = (Kind, width, scale) => {
      const out = new Kind(n * width)
      for (let w = 0; w < width; w++) column(c++, (i, v) => { out[i * width + w] = v * scale })
      return out
    }
    const quats = block(Int16Array, header.moving.length * 4, 1)
    const root = block(Float32Array, 3, 1e-4)
    const tracks = {}
    for (const key of header.tracks) tracks[key] = { p: block(Float32Array, 3, 1e-4), q: block(Int16Array, 4, 1) }
    const metrics = {}
    for (const [key, peak] of take.metrics) metrics[key] = block(Float32Array, 1, peak / 32767)
    takes[name] = { frames: n, quats, root, tracks, metrics }
    at += size * 2
  }
  return takes
}

function plain({ header, buffer, base }) {
  const view = (Kind, at, count) => new Kind(buffer.slice(base + at, base + at + count * Kind.BYTES_PER_ELEMENT))
  return Object.fromEntries(Object.entries(header.takes).map(([name, take]) => [name, {
    frames: take.frames,
    quats: view(Int16Array, take.quats, take.frames * header.moving.length * 4),
    root: view(Float32Array, take.root, take.frames * 3),
    tracks: Object.fromEntries(Object.entries(take.tracks).map(([k, t]) => [k, { p: view(Float32Array, t.p, take.frames * 3), q: view(Int16Array, t.q, take.frames * 4) }])),
    metrics: Object.fromEntries(Object.entries(take.metrics).map(([k, at]) => [k, view(Float32Array, at, take.frames)])),
  }]))
}

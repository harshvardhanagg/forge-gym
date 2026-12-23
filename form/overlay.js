const BRASS = '#c4a46c'
const IVORY = '#ece7dc'
const FAULT = '#dd8478'
const INK = 'rgba(18, 18, 17, 0.8)'
const FONT = "600 12px -apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Helvetica Neue', system-ui, sans-serif"
const TOP = 66            // room for the caption on the left
const RIGHT_TOP = 104     // and for the buttons on the right
const ROW = 27            // height of one muscle name

/** Everything drawn over the 3D picture: guide lines with their numbers, and muscle names. */
export class Overlay {
  constructor(host, onName) {
    this.canvas = document.createElement('canvas')
    this.canvas.className = 'fg-lines'
    this.g = this.canvas.getContext('2d')
    this.names = document.createElement('div')
    this.names.className = 'fg-names'
    host.append(this.canvas, this.names)
    this.onName = onName
    this.tags = new Map()
    this.order = {}
    this.crowd = { l: 0, r: 0 }      // how far he has lately come into each column of names
    this.free = null         // the column that holds every name when he keeps coming into the other
    this.boxes = []
    this.marks = []          // points drawn this frame, which a tag's line can lead to
    this.body = []           // the lifter as circles on screen
    this.spots = new Map()   // where each tag stands now
    this.frame = 0
    this.floor = 10          // space to keep clear at the bottom
  }

  resize(w, h, dpr) {
    this.w = w
    this.h = h
    this.dpr = dpr
    this.canvas.width = Math.round(w * dpr)
    this.canvas.height = Math.round(h * dpr)
    this.canvas.style.width = `${w}px`
    this.canvas.style.height = `${h}px`
  }

  clear() {
    this.g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0)
    this.g.clearRect(0, 0, this.w, this.h)
    this.g.lineCap = this.g.lineJoin = 'round'
    this.boxes = []
    this.marks = []
    this.frame++
  }

  line(points, color, width = 2.4, dash = null, alpha = 1) {
    const { g } = this
    g.globalAlpha = alpha
    g.strokeStyle = color
    g.lineWidth = width
    g.setLineDash(dash || [])
    g.beginPath()
    points.forEach((p, i) => (i ? g.lineTo(p.x, p.y) : g.moveTo(p.x, p.y)))
    g.stroke()
    g.setLineDash([])
    g.globalAlpha = 1
  }

  dot(p, r, fill, edge) {
    const { g } = this
    this.marks.push(p)
    g.beginPath()
    g.arc(p.x, p.y, r, 0, Math.PI * 2)
    g.fillStyle = fill
    g.fill()
    if (edge) {
      g.lineWidth = 1.2
      g.strokeStyle = edge
      g.stroke()
    }
  }

  /** A number or short phrase beside a point. When it has to stand further off, a thin line leads back, if there is something to see at the point. */
  tag(text, at, side, tone, gap = 16, key = text, k = 1) {
    const { g } = this
    g.font = FONT
    const w = Math.ceil(g.measureText(text).width) + 16
    const h = 22
    const last = this.spots.get(key)
    const goal = this.place(at, w, h, side, gap, last)
    // Glides to a better place instead of jumping there.
    const glide = last && last.frame >= this.frame - 1 ? k : 1
    const x = Math.min(Math.max(glide < 1 ? at.x + last.x + (goal.x + w / 2 - at.x - last.x) * glide - w / 2 : goal.x, 8), this.w - w - 8)
    const y = glide < 1 ? at.y + last.y + (goal.y - at.y - last.y) * glide : goal.y
    this.spots.set(key, { x: x + w / 2 - at.x, y: y - at.y, frame: this.frame })
    this.boxes.push({ x, y, w, h })
    const edge = { x: Math.min(Math.max(at.x, x), x + w), y: Math.min(Math.max(at.y, y), y + h) }
    const seen = this.marks.some(p => Math.hypot(p.x - at.x, p.y - at.y) < 10) || this.body.some(c => Math.hypot(c.x - at.x, c.y - at.y) < c.r)
    if (seen && Math.hypot(edge.x - at.x, edge.y - at.y) > gap + 14) this.line([edge, at], tone, 1.2, null, 0.6)
    g.beginPath()
    g.roundRect(x, y, w, h, 6)
    g.fillStyle = INK
    g.fill()
    g.lineWidth = 1
    g.strokeStyle = tone === BRASS ? 'rgba(196,164,108,0.6)' : tone === FAULT ? 'rgba(221,132,120,0.65)' : 'rgba(236,231,220,0.22)'
    g.stroke()
    g.fillStyle = tone
    g.textBaseline = 'middle'
    g.fillText(text, x + 8, y + h / 2 + 0.5)
  }

  /** The nearest place for a tag that is on screen and clear of the lifter, the other tags, the caption and the buttons. */
  place(at, w, h, side, gap, last) {
    const first = side < 0 ? -1 : 1
    const [from, to] = [8, this.w - w - 8]
    const inside = x => Math.min(Math.max(x, from), to)
    let best = null
    for (const dir of [first, -first]) {
      for (const dy of [0, -14, 14, -28, 28, -44, 44, -62, 62, -84, 84, -110, 110]) {
        const y = Math.min(Math.max(at.y - h / 2 + dy, TOP), this.h - h - 8)
        let x = dir < 0 ? at.x - gap - w : at.x + gap
        let free = false
        for (let i = 0; i < 14 && !free; i++) {
          const hit = this.inTheWay(x, y, w, h)
          if (!hit) free = x >= from && x <= to
          if (free || !hit) break
          x = dir < 0 ? hit.left - w - 5 : hit.right + 5
        }
        if (!free) {
          x = inside(x)
          if (this.inTheWay(x, y, w, h)) continue
        }
        const cost = Math.abs(x + w / 2 - at.x - dir * (gap + w / 2)) + Math.abs(y + h / 2 - at.y) * 1.3 + (dir === first ? 0 : 24)
          - (last && Math.hypot(x + w / 2 - at.x - last.x, y - at.y - last.y) < 14 ? 20 : 0)
        if (!best || cost < best.cost) best = { x, y, cost }
        if (!dy && dir === first && cost < 1) return best
      }
    }
    if (best) return best
    const y = Math.min(Math.max(at.y - h / 2, TOP), this.h - h - 8)
    return { x: inside(first < 0 ? at.x - gap - w : at.x + gap), y }
  }

  /** What a tag at this place would cover, as { left, right }, or null. */
  inTheWay(x, y, w, h) {
    for (const b of this.boxes) if (x < b.x + b.w + 4 && b.x < x + w + 4 && y < b.y + h + 4 && b.y < y + h + 4) return { left: b.x, right: b.x + b.w }
    if (x + w > this.w - 108 && y < RIGHT_TOP - 4) return { left: this.w - 108, right: this.w }
    for (const c of this.body) {
      const dy = Math.max(y - c.y, 0, c.y - y - h)
      if (dy >= c.r) continue
      const reach = Math.sqrt(c.r * c.r - dy * dy)
      if (c.x + reach > x && c.x - reach < x + w) return { left: c.x - reach, right: c.x + reach }
    }
    return null
  }

  // Guides

  /** Draws the exercise's guide list. See `guides` in tools/human/moves for the vocabulary. */
  guides(v, dt = 1) {
    const { motion, take, time } = v
    this.body = v.anatomy.outline(v)
    const settle = Math.min(1, dt * 6)
    const look = v.camera.position.clone().sub(v.controls.target).normalize()
    const near = look.x >= 0 ? 'L' : 'R'
    const view = Math.abs(look.x) >= 0.62 ? 'side' : 'front'
    const wrong = take !== 'good'
    const P = p => v.project(p)
    const sides = item => (item.both && view === 'front' ? ['L', 'R'] : [near])
    const at = (ref, s) => v.point(ref, s)
    const metric = (key, s) => motion.metric(take, key.replace('*', s), time)
    const state = (item, s) => {
      if (!item.good) return IVORY
      const value = metric(item.metric, s)
      return value >= item.good[0] && value <= item.good[1] ? BRASS : wrong ? FAULT : IVORY
    }
    const u = motion.metric(take, 'u', time)
    // Labels last, so no line runs over them.
    const label = ([, item]) => item.t === 'tag' || item.t === 'arc'
    const all = [...motion.header.guides.entries()]
    for (const [i, item] of [...all.filter(g => !label(g)), ...all.filter(label)]) {
      if (item.view && item.view !== view) continue
      if (item.take && item.take !== take) continue
      if (item.from !== undefined && u < item.from) continue
      if (item.to !== undefined && u > item.to) continue
      if (item.t === 'bones') {
        for (const s of sides(item)) {
          const points = item.ids.map(id => P(at(id, s)))
          const color = item.good ? state(item, s) : wrong && item.fault?.includes(take) ? FAULT : IVORY
          this.line(points, 'rgba(18,18,17,0.5)', 5.2)
          this.line(points, color, 2.8, null, 0.95)
          points.forEach(p => this.dot(p, 3.8, color, INK))
        }
      } else if (item.t === 'line') {
        for (const s of item.both ? ['L', 'R'] : [near]) this.line([P(at(item.a, s)), P(at(item.b, s))], item.tone === 'ivory' ? IVORY : BRASS, 1.8, [6, 5], 0.95)
      } else if (item.t === 'path') {
        const trace = name => motion.path(name, item.group, item.p || [0, 0, 0]).map(P)
        if (wrong) this.line(trace('good'), BRASS, 1.6, [5, 5], 0.6)
        this.line(trace(take), wrong ? FAULT : BRASS, 2.4, null, 0.95)
        this.dot(P(at({ group: item.group, p: item.p || [0, 0, 0] }, near)), 4.6, wrong ? FAULT : BRASS, INK)
      } else if (item.t === 'arc') {
        for (const s of sides(item)) this.arc(P, at(item.o, s), at(item.a, s), at(item.b, s), item, metric(item.metric, s), state(item, s), `${i}${s}`, settle)
      } else if (item.t === 'tag') {
        for (const s of item.both ? ['L', 'R'] : [near]) {
          const p = P(at(item.at, s))
          const text = item.text.replace(/\{([\w*]+)\}/g, (_, key) => Math.abs(Math.round(metric(key, s))))
          const value = item.good && item.metric ? state(item, s) : wrong && item.wrong?.[take] ? FAULT : item.tone === 'brass' ? BRASS : IVORY
          const words = wrong && item.wrong?.[take] ? item.wrong[take] : text
          if (words) this.tag(words, p, (item.side || 1) * (view === 'side' ? (near === 'L' ? -1 : 1) : p.x < this.w / 2 ? -1 : 1), value, 16, `${i}${s}`, settle)
        }
      }
    }
  }

  /** Pulsing rings on the joints a mistake is about, around the moment it shows most. */
  rings(v, now) {
    const where = v.take !== 'good' && v.motion.header.mistakes?.[v.take]
    if (!where) return
    const away = Math.abs(v.time - where.at) / v.duration
    const near = Math.min(away, 1 - away)
    const fade = Math.min(1, Math.max(0, (0.30 - near) / 0.08))
    if (!fade) return
    const beat = (now / 1100) % 1
    for (const joint of where.mark) {
      const p = v.project(joint)
      this.g.globalAlpha = fade * (1 - beat)
      this.g.beginPath()
      this.g.arc(p.x, p.y, 10 + beat * 14, 0, Math.PI * 2)
      this.g.lineWidth = 2
      this.g.strokeStyle = FAULT
      this.g.stroke()
    }
    this.g.globalAlpha = 1
  }

  arc(P, o, a, b, item, value, color, key, settle) {
    const da = a.clone().sub(o).normalize()
    const db = b.clone().sub(o).normalize()
    const angle = Math.acos(Math.min(1, Math.max(-1, da.dot(db))))
    if (angle < 0.05) return
    const r = item.r || 0.085
    const points = []
    for (let i = 0; i <= 18; i++) {
      const t = i / 18
      const d = da.clone().multiplyScalar(Math.sin((1 - t) * angle)).addScaledVector(db, Math.sin(t * angle)).divideScalar(Math.sin(angle) || 1)
      points.push(P(d.multiplyScalar(r).add(o)))
    }
    this.line(points, color, 2.2)
    const middle = points[9]
    this.marks.push(middle)
    const c = P(o)
    const out = Math.hypot(middle.x - c.x, middle.y - c.y) || 1
    const spot = { x: middle.x + ((middle.x - c.x) / out) * 6, y: middle.y + ((middle.y - c.y) / out) * 8 }
    this.tag(`${item.label ? `${item.label} ` : ''}${Math.abs(Math.round(value))}°`, spot, (item.flip || 1) * (middle.x >= c.x ? 1 : -1), color, 8, key, settle)
  }

  // Muscle names

  /** Pins names to the muscles this exercise trains, in columns on each side, with a line to the muscle. */
  muscles(v, dt) {
    const { anatomy } = v
    const joints = anatomy.joints()
    const eye = v.camera.position
    const middle = v.project(joints.root).x * 0.4 + v.project(joints.spine01).x * 0.6
    const columns = { l: [], r: [] }
    const shown = []
    for (const target of v.targets) {
      // The clearest place to point at on each side of the body.
      const best = { l: null, r: null }
      for (const spot of target.spots) {
        anatomy.locate(spot)
        let score = anatomy.visible(spot, eye, joints) * (0.6 + 12 * spot.size)
        if (spot === target.pin) score *= 1.45          // stay put unless another place is clearly better
        if (score < 0.02) continue
        const dot = v.project(spot.at)
        const side = dot.x < middle - (target.side === 'r' ? 12 : -12) ? 'l' : 'r'
        if (!best[side] || score > best[side].score) best[side] = { spot, score, dot }
      }
      target.hidden = !best.l && !best.r
      if (target.hidden && target.main) {
        // A main muscle on the far side keeps its name, with a broken line to the part that is nearest to showing.
        const reach = spot => (1.2 + eye.clone().sub(spot.at).normalize().dot(spot.out)) * spot.size * (spot === target.pin ? 1.45 : 1)
        const spot = target.spots.reduce((p, q) => (reach(q) > reach(p) ? q : p))
        const dot = v.project(spot.at)
        best.l = best.r = { spot, score: 0.1, dot }         // it can stand on either side
      }
      const shows = best.l || best.r
      target.fade = Math.min(1, Math.max(0, (target.fade || 0) + (shows ? dt * 5 : -dt * 5)))
      if (!shows) {
        if (!target.pin || target.fade <= 0) { this.name(target, null); continue }
        best[target.side] = { spot: target.pin, score: 0, dot: v.project(target.pin.at) }
      }
      target.best = best
      target.free = Boolean(best.l && best.r && Math.min(best.l.score, best.r.score) > 0.45 * Math.max(best.l.score, best.r.score))
      if (!target.free) target.side = !best.r || (best.l && best.l.score > best.r.score) ? 'l' : 'r'
      else if (!target.side) target.side = null
      shown.push(target)
    }
    for (const t of shown) if (t.side) columns[t.side].push(t)
    for (const t of shown) if (!t.side) columns[(t.side = columns.l.length <= columns.r.length ? 'l' : 'r')].push(t)
    for (const [from, to] of [['l', 'r'], ['r', 'l']]) {
      while (columns[from].length - columns[to].length > 1) {
        const i = columns[from].findIndex(t => t.free)
        if (i < 0) break
        const [t] = columns[from].splice(i, 1)
        t.side = to
        columns[to].push(t)
      }
    }
    const room = key => Math.max(2, Math.floor((this.h - this.floor - (key === 'r' ? RIGHT_TOP : TOP)) / ROW))
    const move = (from, to, keep) => {
      while (columns[from].length > keep && columns[to].length < room(to)) columns[to].push(columns[from].pop())
    }
    this.body = anatomy.outline(v)
    for (const key of ['l', 'r']) this.crowd[key] = Math.max(this.crowding(key), this.crowd[key] - dt * 5)
    const bias = this.crowd.r - this.crowd.l
    this.free = Math.abs(bias) < (this.free ? 6 : 14) ? null : bias > 0 ? 'l' : 'r'
    if (this.free) move(this.free === 'l' ? 'r' : 'l', this.free, 0)
    move('l', 'r', room('l'))
    move('r', 'l', room('r'))
    for (const key of ['l', 'r']) {
      for (const t of columns[key]) {
        const { spot, dot } = t.best[key] || t.best.l || t.best.r
        // When the pin moves to another part of the muscle, it glides there.
        const was = t.pin !== spot && t.fade > 0 && t.pin ? v.project(t.pin.at) : null
        const slide = was ? { x: was.x + t.slide.x - dot.x, y: was.y + t.slide.y - dot.y } : t.slide || { x: 0, y: 0 }
        const k = Math.exp(-dt * 9)
        t.slide = { x: slide.x * k, y: slide.y * k }
        t.pin = spot
        t.dot = { x: dot.x + t.slide.x, y: dot.y + t.slide.y }
      }
      this.column(columns[key], key, dt)
    }
  }

  /** How far he reaches into a column of names, in pixels, averaged over its height. */
  crowding(key) {
    const rows = new Array(12).fill(0)
    const row = y => Math.min(Math.max(Math.floor(((y - TOP) / (this.h - TOP)) * 12), 0), 11)
    for (const c of this.body) {
      const deep = Math.min(key === 'l' ? 92 - c.x + c.r : c.x + c.r - this.w + 92, 92)
      if (deep > 0) for (let i = row(c.y - c.r * 0.7); i <= row(c.y + c.r * 0.7); i++) rows[i] = Math.max(rows[i], deep)
    }
    return rows.reduce((sum, deep) => sum + deep, 0) / 12
  }

  column(targets, key, dt) {
    const top = key === 'r' ? RIGHT_TOP : TOP
    const bottom = this.h - ROW - this.floor
    const list = this.inOrder(targets, key)
    const want = list.map(t => t.dot.y - ROW / 2)
    for (let round = 0; round < 12 && want.length; round++) {
      for (let i = 1; i < want.length; i++) {
        const overlap = want[i - 1] + ROW - want[i]
        if (overlap > 0) { want[i - 1] -= overlap / 2; want[i] += overlap / 2 }
      }
      want[0] = Math.max(want[0], top)
      want[want.length - 1] = Math.min(want.at(-1), bottom)
    }
    for (let i = 1; i < want.length; i++) want[i] = Math.max(want[i], want[i - 1] + ROW)
    list.forEach((t, i) => {
      t.y = t.y === null ? want[i] : t.y + (want[i] - t.y) * Math.min(1, dt * 7)
      if (i) t.y = Math.max(t.y, list[i - 1].y + ROW)
      const el = this.name(t, key)
      const width = el.offsetWidth
      const x = key === 'l' ? 10 : this.w - width - 10
      el.style.transform = `translate(${x}px, ${t.y}px)`
      el.style.opacity = t.fade
      const edge = { x: key === 'l' ? x + width + 3 : x - 3, y: t.y + ROW / 2 - 1 }
      const tone = t.main ? BRASS : IVORY
      const knee = { x: edge.x + (key === 'l' ? 9 : -9), y: edge.y }
      if (!t.hidden) this.line([edge, knee, t.dot], 'rgba(18,18,17,0.55)', 3, null, t.fade)
      this.line([edge, knee, t.dot], tone, 1.2, t.hidden ? [3, 4] : null, (t.dimmed ? 0.3 : 0.85) * t.fade)
      this.g.globalAlpha = t.fade * (t.dimmed ? 0.4 : 1)
      if (t.hidden) this.dot(t.dot, 3.2, INK, tone)
      else this.dot(t.dot, 3.4, tone, INK)
      this.g.globalAlpha = 1
    })
  }

  /** Top to bottom, as last time unless a muscle has clearly passed its neighbour. A name that changes place fades in there. */
  inOrder(targets, key) {
    const settle = t => { t.y = null; t.fade = 0 }
    const list = (this.order[key] || []).filter(t => targets.includes(t))
    for (const t of targets.filter(t => !list.includes(t)).sort((a, b) => a.dot.y - b.dot.y)) {
      const i = list.findIndex(o => o.dot.y > t.dot.y)
      list.splice(i < 0 ? list.length : i, 0, t)
      settle(t)
    }
    for (let i = 1; i < list.length; i++) {
      if (list[i - 1].dot.y - list[i].dot.y < 20) continue
      [list[i - 1], list[i]] = [list[i], list[i - 1]]
      settle(list[i - 1])
      settle(list[i])
    }
    this.order[key] = list
    return list
  }

  name(target, key) {
    let el = this.tags.get(target.id)
    if (!key) {
      if (el) el.style.display = 'none'
      return el
    }
    if (!el) {
      el = document.createElement('button')
      el.className = `fg-name ${target.main ? 'main' : ''}`
      el.textContent = target.name
      el.addEventListener('click', () => this.onName(target.id))
      this.names.append(el)
      this.tags.set(target.id, el)
    }
    el.style.display = ''
    el.classList.toggle('dim', Boolean(target.dimmed))
    el.classList.toggle('on', Boolean(target.chosen))
    return el
  }

  hideNames() {
    this.order = {}
    this.crowd = { l: 0, r: 0 }
    this.free = null
    this.tags.forEach(el => { el.style.display = 'none' })
  }

  resetNames() {
    this.order = {}
    this.tags.forEach(el => el.remove())
    this.tags.clear()
  }

  dispose() {
    this.canvas.remove()
    this.names.remove()
  }
}

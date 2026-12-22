import {
  ACESFilmicToneMapping, AdditiveBlending, BufferGeometry, CanvasTexture, CircleGeometry, Color, CylinderGeometry, DirectionalLight,
  DoubleSide, Float32BufferAttribute, Group, HemisphereLight, LatheGeometry, Line, LineDashedMaterial, LinearFilter, MathUtils, Mesh,
  MeshBasicMaterial, MeshPhysicalMaterial, MeshStandardMaterial, NoColorSpace, OrbitControls, PCFShadowMap, PMREMGenerator,
  PerspectiveCamera, Quaternion, RepeatWrapping, RoomEnvironment, RingGeometry, SRGBColorSpace, Scene, ShaderChunk, TextureLoader, Vector2, Vector3,
  WebGLRenderer,
} from '../js/vendor/three.js'
import { buildSkeleton, fetchBin, skinned } from './model.js'

export const MUSCLE_IDS = ['none', 'quads', 'glutes', 'hamstrings', 'adductors', 'abductors', 'calves', 'shins', 'abs', 'obliques',
  'erectors', 'lats', 'traps', 'upperBack', 'chest', 'frontDelts', 'sideDelts', 'rearDelts', 'biceps', 'triceps', 'forearms',
  'hipFlexors', 'neck']

const BRASS = '#c4a46c'
const IVORY = '#ece7dc'
const FAULT = '#c8685c'
const VIEWS = {
  front: { azimuth: 0, polar: 84, distance: 4.5 },
  quarter: { azimuth: 38, polar: 80, distance: 4.5 },
  side: { azimuth: 90, polar: 87, distance: 4.5 },
  back: { azimuth: 180, polar: 82, distance: 4.5 },
}
const NEAREST = 1.6
const SPINE = ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01']
const DEG = Math.PI / 180
const ease = x => (x < 0 ? 0 : x > 1 ? 1 : x * x * (3 - 2 * x))

export class FormViewer {
  constructor(host, base = new URL('./data/', import.meta.url).href) {
    this.host = host
    this.base = base
    this.time = 0
    this.speed = 1
    this.playing = false
    this.take = 'good'
    this.blend = null
    this.listeners = new Set()
    this.muscle = { value: 0, target: 0 }
    this.guides = false
    this.levels = new Float32Array(24)
    this.blinkAt = 1.2
    this.fault = null
  }

  async load(animation, onProgress = () => {}) {
    const names = ['skin', 'relief', 'relief-skin', 'muscles', 'muscle-id', 'shoes', 'hair', 'eyes', 'brows', 'lashes']
    let done = 0
    const tick = promise => promise.then(value => { onProgress(++done / (names.length + 2)); return value })
    const loader = new TextureLoader()
    const [human, motion, ...images] = await Promise.all([
      tick(fetchBin(`${this.base}human.bin`)),
      tick(fetchBin(`${this.base}${animation}.bin`)),
      ...names.map(n => tick(loader.loadAsync(`${this.base}${n}.webp`))),
    ])
    this.textures = Object.fromEntries(names.map((n, i) => [n, images[i]]))
    this.motion = readMotion(motion)
    this.duration = this.motion.header.duration
    this.phases = this.motion.header.phases
    this.setupStage()
    this.setupHuman(human)
    this.setupBar()
    this.setupGuides()
    this.resize()
    this.observer = new ResizeObserver(() => this.resize())
    this.observer.observe(this.host)
    this.setView('quarter', true)
    this.apply(0)
    this.renderer.compile(this.scene, this.camera)
    this.frame = this.frame.bind(this)
    this.last = performance.now()
    this.raf = requestAnimationFrame(this.frame)
  }

  // Stage

  setupStage() {
    const renderer = new WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' })
    renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2))
    renderer.toneMapping = ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.12
    renderer.shadowMap.enabled = true
    renderer.shadowMap.type = PCFShadowMap
    this.host.prepend(renderer.domElement)
    this.renderer = renderer

    const scene = new Scene()
    const pmrem = new PMREMGenerator(renderer)
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.05).texture
    scene.environmentIntensity = 0.22
    pmrem.dispose()

    const key = new DirectionalLight('#fff1df', 3.1)
    key.position.set(2.4, 3.9, 2.6)
    key.castShadow = true
    key.shadow.mapSize.set(2048, 2048)
    Object.assign(key.shadow.camera, { left: -1.5, right: 1.5, top: 1.9, bottom: -1.3, near: 1, far: 9 })
    key.shadow.bias = -0.0004
    key.shadow.normalBias = 0.012
    key.shadow.radius = 5
    key.target.position.set(0, 0.8, 0)
    const rim = new DirectionalLight('#f3efe6', 1.9)
    rim.position.set(-2.8, 2.6, -3)
    const kick = new DirectionalLight('#ffd9ad', 0.8)
    kick.position.set(-3, 1.2, 2.2)
    scene.add(key, key.target, rim, kick, new HemisphereLight('#d9d5cb', '#2a2823', 0.55))
    this.lights = { key, rim, kick }

    const floor = new Mesh(new CircleGeometry(2.35, 96), new MeshStandardMaterial({
      map: platformTexture(), color: '#a89c8c', roughness: 0.74, metalness: 0, transparent: true, envMapIntensity: 0.5,
    }))
    floor.rotation.x = -Math.PI / 2
    floor.receiveShadow = true
    floor.renderOrder = -2
    scene.add(floor)

    this.scene = scene
    this.camera = new PerspectiveCamera(27, 1, 0.1, 30)
    this.target = new Vector3(0, 0.96, 0.03)
    const controls = new OrbitControls(this.camera, renderer.domElement)
    Object.assign(controls, {
      enableDamping: true, dampingFactor: 0.08, minDistance: NEAREST, maxDistance: 6.4, zoomToCursor: true,
      minPolarAngle: 42 * DEG, maxPolarAngle: 91 * DEG, rotateSpeed: 0.75,
    })
    controls.target.copy(this.target)
    controls.cursor.copy(this.target)
    this.controls = controls
    this.setupTouch(renderer.domElement)
  }

  /** Dragging sideways turns the lifter, swiping up or down scrolls the page, and a tap plays or pauses. */
  setupTouch(canvas) {
    let press = null
    const release = () => {
      if (!this.view && !this.tween) return
      this.view = this.tween = null
      this.emit()
    }
    canvas.style.touchAction = 'pan-y'
    canvas.addEventListener('pointerdown', e => {
      press = e.isPrimary ? { x: e.clientX, y: e.clientY, at: e.timeStamp, view: this.view, from: this.tween?.to || this.spherical() } : null
      if (!press) release()
    })
    canvas.addEventListener('pointermove', e => {
      if (!press || press.moved) return
      const across = Math.abs(e.clientX - press.x)
      const along = Math.abs(e.clientY - press.y)
      press.moved = across > 6 && across > along || along > 24
      if (press.moved) release()
    })
    canvas.addEventListener('pointerup', e => {
      if (press && !press.moved && e.timeStamp - press.at < 350) this.onTap?.()
      press = null
    })
    // The browser took the touch for scrolling, so undo the little turn it caused.
    canvas.addEventListener('pointercancel', () => {
      if (!press) return
      this.view = press.view
      this.tween = { from: this.spherical(), to: press.from, start: performance.now(), length: 400 }
      press = null
      this.emit()
    })
    canvas.addEventListener('wheel', release, { passive: true })
  }

  // Lifter

  setupHuman(file) {
    const t = this.textures
    for (const name of ['skin', 'shoes', 'hair', 'eyes', 'brows', 'lashes']) t[name].colorSpace = SRGBColorSpace
    for (const name of ['relief', 'relief-skin', 'muscles', 'muscle-id']) t[name].colorSpace = NoColorSpace
    for (const name in t) t[name].anisotropy = 8
    t['muscle-id'].generateMipmaps = false
    t['muscle-id'].minFilter = t['muscle-id'].magFilter = 1003

    const shared = {
      uWipe: { value: 0 }, uBreath: { value: 0 }, uLevels: { value: this.levels }, tMuscles: { value: t.muscles }, tMuscleId: { value: t['muscle-id'] }, tSkinRelief: { value: t['relief-skin'] },
    }
    this.shared = shared
    const rig = buildSkeleton(file.header)
    this.rig = rig
    this.bone = Object.fromEntries(rig.bones.map(b => [b.name, b]))
    this.scene.add(rig.root)

    const skin = bodyMaterial(t, shared)
    const parts = {
      body: skin,
      under: skin,
      shorts: wiped(new MeshStandardMaterial({ color: '#262624', roughness: 0.86, side: DoubleSide }), shared),
      shoes: new MeshStandardMaterial({ map: t.shoes, roughness: 0.8 }),
      hair: new MeshStandardMaterial({ map: t.hair, roughness: 0.72, alphaTest: 0.42, side: DoubleSide, alphaToCoverage: true }),
      eyes: new MeshPhysicalMaterial({ map: t.eyes, roughness: 0.35, clearcoat: 1, clearcoatRoughness: 0.06 }),
      brows: new MeshStandardMaterial({ map: t.brows, roughness: 0.9, transparent: true, depthWrite: false }),
      lashes: new MeshStandardMaterial({ map: t.lashes, roughness: 0.9, transparent: true, depthWrite: false, side: DoubleSide }),
    }
    this.parts = {}
    for (const [name, material] of Object.entries(parts)) {
      const mesh = skinned(file, name, material, rig)
      if (['brows', 'lashes', 'eyes'].includes(name)) mesh.castShadow = false
      this.parts[name] = mesh
      this.scene.add(mesh)
    }
    this.parts.under.visible = false
  }

  // Barbell

  setupBar() {
    const bar = new Group()
    const steel = new MeshStandardMaterial({ color: '#c9c6bd', metalness: 1, roughness: 0.3, envMapIntensity: 4 })
    const tube = (radius, length, x, material) => {
      const mesh = new Mesh(new CylinderGeometry(radius, radius, length, 36), material)
      mesh.rotation.z = Math.PI / 2
      mesh.position.x = x
      mesh.castShadow = mesh.receiveShadow = true
      return mesh
    }
    bar.add(tube(0.0145, 1.31, 0, steel))
    this.plates = []
    const print = plateTexture()
    for (const side of [1, -1]) {
      const end = new Group()
      const sleeve = new MeshStandardMaterial({ color: '#b9b5aa', metalness: 1, roughness: 0.22, envMapIntensity: 4, transparent: true })
      end.add(tube(0.034, 0.022, side * 0.666, sleeve), tube(0.025, 0.4, side * 0.87, sleeve))
      const rubber = new MeshStandardMaterial({ color: '#1d1d1b', roughness: 0.62, transparent: true, envMapIntensity: 1.4 })
      const face = new MeshStandardMaterial({ map: print, roughness: 0.6, transparent: true, envMapIntensity: 1.2 })
      const hub = new MeshStandardMaterial({ color: '#a9a498', metalness: 1, roughness: 0.35, transparent: true, envMapIntensity: 3 })
      for (const at of [0.708, 0.766]) {
        const plate = new Mesh(plateGeometry(0.052), rubber)
        plate.rotation.z = -side * Math.PI / 2
        plate.position.x = side * at
        plate.castShadow = plate.receiveShadow = true
        end.add(plate)
      }
      const label = new Mesh(new RingGeometry(0.052, 0.196, 72), face)
      label.rotation.y = side * Math.PI / 2
      label.position.x = side * 0.7935
      end.add(label)
      end.add(tube(0.046, 0.006, side * 0.7925, hub), tube(0.036, 0.034, side * 0.812, hub))
      bar.add(end)
      this.plates.push({ side, materials: [rubber, sleeve, face, hub], meshes: end })
    }
    this.barbell = bar
    this.scene.add(bar)
  }

  // Guides

  setupGuides() {
    const group = new Group()
    const bone = (color, opacity) => new MeshBasicMaterial({ color, transparent: true, opacity, depthTest: false, depthWrite: false })
    const stick = () => {
      const mesh = new Mesh(new CylinderGeometry(0.0062, 0.0062, 1, 12), bone(IVORY, 0.92))
      mesh.renderOrder = 20
      group.add(mesh)
      return mesh
    }
    const dot = color => {
      const mesh = new Mesh(new CircleGeometry(0.017, 28), bone(color, 1))
      mesh.renderOrder = 22
      group.add(mesh)
      return mesh
    }
    this.legs = ['L', 'R'].map(side => ({
      side, shin: stick(), thigh: stick(), ankle: dot(IVORY), knee: dot(IVORY), hip: dot(BRASS),
    }))
    this.spine = Array.from({ length: SPINE.length - 1 }, stick)
    this.barDot = dot(BRASS)

    const plumb = new Line(new BufferGeometry().setAttribute('position', new Float32BufferAttribute([0, 0.004, 0, 0, 1.75, 0], 3)),
      new LineDashedMaterial({ color: BRASS, dashSize: 0.035, gapSize: 0.025, transparent: true, opacity: 0.95, depthTest: false }))
    plumb.computeLineDistances()
    plumb.renderOrder = 19
    plumb.position.z = this.motion.header.midFoot[1] * Math.cos(this.motion.header.midFoot[2] * DEG)
    group.add(plumb)
    const spot = new Mesh(new RingGeometry(0.03, 0.037, 40), bone(BRASS, 0.9))
    spot.rotation.x = -Math.PI / 2
    spot.position.set(0, 0.006, plumb.position.z)
    group.add(spot)
    this.plumb = plumb
    this.spot = spot

    const [stance, , toes] = this.motion.header.midFoot
    this.toeLines = [1, -1].map(side => {
      const line = new Line(new BufferGeometry().setAttribute('position', new Float32BufferAttribute([0, 0.01, 0, 0, 0.66, 0], 3)),
        new LineDashedMaterial({ color: BRASS, dashSize: 0.028, gapSize: 0.02, transparent: true, opacity: 0.95, depthTest: false }))
      line.computeLineDistances()
      line.renderOrder = 19
      line.position.set(side * (stance + 0.215 * Math.sin(toes * DEG)), 0, 0.215 * Math.cos(toes * DEG))
      group.add(line)
      return line
    })

    this.trail = new Line(new BufferGeometry(), new LineDashedMaterial({ color: FAULT, dashSize: 1, gapSize: 0, transparent: true, opacity: 0.95, depthTest: false }))
    this.trail.renderOrder = 21
    group.add(this.trail)
    group.visible = false
    this.guideGroup = group
    this.scene.add(group)
  }

  // Controls used by the page

  play(on = !this.playing) { this.playing = on; this.last = performance.now(); this.emit() }
  seek(time) { this.time = MathUtils.clamp(time, 0, this.duration); this.apply(this.time); this.emit() }
  setSpeed(speed) { this.speed = speed; this.emit() }
  setMuscles(on) { this.muscle.target = on ? 1 : 0; this.emit() }
  setGuides(on) { this.guides = on; this.guideGroup.visible = on; this.emit() }

  setTake(name) {
    if (name === this.take) return
    this.blend = { from: this.take, start: performance.now() }
    this.take = name
    this.drawTrail()
    this.emit()
  }

  setView(name, instant = false) {
    const view = typeof name === 'string' ? VIEWS[name] : name
    this.view = typeof name === 'string' ? name : null
    const fit = this.fit()
    const now = this.spherical()
    let turn = view.azimuth * DEG - now.azimuth
    turn = ((turn + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI
    const to = { azimuth: now.azimuth + turn, polar: view.polar * DEG, distance: view.distance * fit }
    if (instant) this.place(to)
    else this.tween = { from: now, to, start: performance.now(), length: 900 }
    this.emit()
  }

  /** Which muscles glow and how strongly: [[name, 0..1], ...]. */
  setMuscleLevels(list) {
    this.wanted = Object.fromEntries(list)
  }

  on(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn) }
  emit() { this.listeners.forEach(fn => fn(this)) }

  phase() {
    return this.phases.find(([, a, b]) => this.time >= a && this.time < b) || this.phases.at(-1)
  }

  metric(name) { return this.motion.metric(this.take, name, this.time) }

  dispose() {
    cancelAnimationFrame(this.raf)
    this.observer?.disconnect()
    this.renderer?.dispose()
    this.renderer?.domElement.remove()
  }

  // Frame loop

  frame(now) {
    this.raf = requestAnimationFrame(this.frame)
    const dt = Math.min((now - this.last) / 1000, 0.1)
    this.last = now
    if (this.playing) {
      this.time += dt * this.speed
      if (this.time >= this.duration) this.time -= this.duration
    }
    this.apply(this.time, now)

    const step = dt / 0.9
    const { muscle } = this
    muscle.value = muscle.value < muscle.target ? Math.min(muscle.value + step, muscle.target) : Math.max(muscle.value - step, muscle.target)
    this.shared.uWipe.value = muscle.value
    this.parts.under.visible = muscle.value > 0
    this.parts.shorts.visible = muscle.value < 1
    const dim = 1 - muscle.value * 0.42
    this.lights.key.intensity = 3.1 * dim
    this.lights.rim.intensity = 1.9 + muscle.value * 0.6

    if (this.tween) {
      const k = ease((now - this.tween.start) / this.tween.length)
      const mix = key => MathUtils.lerp(this.tween.from[key], this.tween.to[key], k)
      const target = this.tween.from.target.clone().lerp(this.tween.to.target || this.target, k)
      this.place({ azimuth: mix('azimuth'), polar: mix('polar'), distance: mix('distance'), target })
      if (k >= 1) this.tween = null
    } else {
      // The closer you are, the further you can wander from the middle of the lifter.
      const home = VIEWS.quarter.distance * this.fit()
      this.controls.maxTargetRadius = 0.85 * MathUtils.clamp((home - this.controls.getDistance()) / (home - NEAREST), 0, 1)
      this.controls.update()
    }
    this.ghostPlates()
    if (this.guides) this.updateGuides()
    this.renderer.render(this.scene, this.camera)
    if (this.playing || this.guides) this.listeners.forEach(fn => fn(this, true))
  }

  apply(time, now = performance.now()) {
    const { motion, rig } = this
    motion.pose(this.take, time, rig, this.barbell.position)
    if (this.blend) {
      const k = ease((now - this.blend.start) / 450)
      if (k < 1) motion.mixFrom(this.blend.from, time, rig, this.barbell.position, 1 - k)
      else this.blend = null
    }
    this.shared.uBreath.value = motion.metric(this.take, 'breath', time)
    this.animateEyes(now / 1000)
    if (this.wanted) {
      MUSCLE_IDS.forEach((name, id) => {
        const share = motion.metric(this.take, ['quads', 'glutes', 'adductors', 'erectors'].includes(name) ? name : 'other', time)
        const goal = (this.wanted[name] || 0) * (0.5 + 0.5 * share)
        this.levels[id] += (goal - this.levels[id]) * 0.14
      })
    }
    rig.root.updateMatrixWorld(true)
  }

  animateEyes(seconds) {
    if (seconds > this.blinkAt + 0.16) this.blinkAt = seconds + 2.4 + Math.random() * 3.2
    const closing = Math.max(0, 1 - Math.abs(seconds - this.blinkAt - 0.08) / 0.08)
    const head = this.bone.head.getWorldQuaternion(new Quaternion())
    const forward = new Vector3(0, 0, 1).applyQuaternion(head)
    const pitch = Math.asin(MathUtils.clamp(-forward.y, -1, 1))
    const look = MathUtils.clamp(-(pitch + 0.02), -0.40, 0.2)
    for (const side of ['L', 'R']) {
      this.bone[`eye.${side}`].rotation.set(look, 0, 0)
      this.bone[`orbicularis03.${side}`].rotation.set(look * 0.45 + closing * 0.62, 0, 0)
      this.bone[`orbicularis04.${side}`].rotation.set(look * 0.2 - closing * 0.1, 0, 0)
    }
  }

  ghostPlates() {
    const toCamera = this.camera.position.clone().sub(this.barbell.position)
    toCamera.y = 0
    const across = toCamera.normalize().x
    for (const { side, materials, meshes } of this.plates) {
      const facing = across * side
      const gone = ease((facing - 0.70) / 0.22)
      materials.forEach((m, i) => {
        m.opacity = 1 - gone * (i < 2 ? 0.93 : 1)
        m.visible = m.opacity > 0.01
        m.depthWrite = gone < 0.02
      })
      meshes.renderOrder = gone < 0.02 ? 0 : 10
    }
  }

  // Guide lines follow the leg nearest the camera

  updateGuides() {
    const at = name => this.bone[name].getWorldPosition(new Vector3())
    const facing = this.camera.position.clone().sub(this.controls.target).normalize().x
    const near = facing >= 0 ? 'L' : 'R'
    const sideOn = Math.abs(facing) >= 0.62
    this.sideOn = sideOn
    this.plumb.visible = this.spot.visible = this.barDot.visible = sideOn
    this.spine.forEach(mesh => { mesh.visible = sideOn })
    this.toeLines.forEach(line => { line.visible = !sideOn })
    this.trail.visible = sideOn && this.faulty
    const face = (mesh, point) => { mesh.position.copy(point); mesh.quaternion.copy(this.camera.quaternion) }
    for (const leg of this.legs) {
      const shown = leg.side === near || !sideOn
      const p = { ankle: at(`foot.${leg.side}`), knee: at(`lowerleg01.${leg.side}`), hip: at(`upperleg01.${leg.side}`) }
      span(leg.shin, p.ankle, p.knee)
      span(leg.thigh, p.knee, p.hip)
      leg.thigh.material.color.set(p.hip.y < p.knee.y + 0.004 ? BRASS : IVORY)
      for (const key of ['ankle', 'knee', 'hip']) face(leg[key], p[key])
      for (const key of ['ankle', 'knee', 'hip', 'shin', 'thigh']) leg[key].visible = shown
      if (leg.side === near) {
        this.points = p
        const sign = leg.side === 'L' ? 1 : -1
        const toes = this.motion.header.midFoot[2] * DEG
        this.caving = ((p.knee.x - p.ankle.x) * sign * Math.cos(toes) - (p.knee.z - p.ankle.z) * Math.sin(toes)) < -0.03
      }
    }
    const spine = SPINE.map(at)
    this.spine.forEach((mesh, i) => span(mesh, spine[i], spine[i + 1]))
    const bent = this.take === 'back' && this.metric('depth') > 0.5
    this.spine.forEach(mesh => mesh.material.color.set(bent ? FAULT : IVORY))
    this.points.neck = spine.at(-1)
    this.points.elbow = at(`lowerarm01.${near}`)
    this.faces = facing >= 0 ? -1 : 1
    this.points.bar = this.barbell.position.clone()
    face(this.barDot, this.points.bar)
  }

  drawTrail() {
    const faulty = this.take === 'hips' || this.take === 'heels' || this.take === 'back'
    this.faulty = faulty
    this.trail.visible = faulty
    if (faulty) this.trail.geometry.setAttribute('position', new Float32BufferAttribute(this.motion.path(this.take), 3))
  }

  /** Screen position of a world point or bone, in CSS pixels. */
  project(point) {
    const v = typeof point === 'string' ? this.bone[point].getWorldPosition(new Vector3()) : point.clone()
    v.project(this.camera)
    return { x: (v.x * 0.5 + 0.5) * this.size.x, y: (0.5 - v.y * 0.5) * this.size.y }
  }

  // Camera helpers

  fit() {
    const aspect = this.size ? this.size.x / this.size.y : 1
    return MathUtils.clamp(1.06 / Math.min(aspect, 1.0), 1.06, 1.45)
  }

  spherical() {
    const target = this.controls.target.clone()
    const v = this.camera.position.clone().sub(target)
    const distance = v.length() || 5
    return { azimuth: Math.atan2(v.x, v.z), polar: Math.acos(MathUtils.clamp(v.y / distance, -1, 1)), distance, target }
  }

  place({ azimuth, polar, distance, target = this.target }) {
    // Updating without damping first spends any spin left over from a drag.
    this.controls.enableDamping = false
    this.controls.maxTargetRadius = Infinity
    this.controls.update()
    this.camera.position.set(
      target.x + distance * Math.sin(polar) * Math.sin(azimuth),
      target.y + distance * Math.cos(polar),
      target.z + distance * Math.sin(polar) * Math.cos(azimuth),
    )
    this.camera.lookAt(target)
    this.controls.target.copy(target)
    this.controls.update()
    this.controls.enableDamping = true
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.host
    if (!w || !h) return
    this.size = new Vector2(w, h)
    this.camera.aspect = w / h
    this.camera.updateProjectionMatrix()
    this.renderer.setSize(w, h)
    if (this.view) this.setView(this.view, true)
  }
}

// Motion file

function readMotion({ header, buffer, base }) {
  const { moving, still, fps } = header
  const takes = {}
  for (const [name, take] of Object.entries(header.takes)) {
    const metrics = {}
    for (const [key, at] of Object.entries(take.metrics)) metrics[key] = new Float32Array(buffer.slice(base + at, base + at + take.frames * 4))
    takes[name] = {
      frames: take.frames,
      quats: new Int16Array(buffer.slice(base + take.quats, base + take.quats + take.frames * moving.length * 8)),
      root: new Float32Array(buffer.slice(base + take.root, base + take.root + take.frames * 12)),
      bar: new Float32Array(buffer.slice(base + take.bar, base + take.bar + take.frames * 12)),
      metrics,
    }
  }
  const qa = new Quaternion()
  const qb = new Quaternion()
  const at = (take, time) => {
    const f = Math.min(Math.max(time * fps, 0), take.frames - 1)
    const i = Math.min(Math.floor(f), take.frames - 2)
    return [i, f - i]
  }
  const vec = (array, i, k, out) => out.set(
    array[i * 3] + (array[i * 3 + 3] - array[i * 3]) * k,
    array[i * 3 + 1] + (array[i * 3 + 4] - array[i * 3 + 1]) * k,
    array[i * 3 + 2] + (array[i * 3 + 5] - array[i * 3 + 2]) * k,
  )
  const quat = (take, i, k, b, out) => {
    const n = moving.length
    qa.fromArray(take.quats, (i * n + b) * 4).normalize()
    qb.fromArray(take.quats, ((i + 1) * n + b) * 4).normalize()
    return out.copy(qa).slerp(qb, k)
  }
  const temp = new Quaternion()
  const point = new Vector3()
  let settled = null
  return {
    header,
    pose(name, time, rig, bar) {
      const take = takes[name]
      const [i, k] = at(take, time)
      if (settled !== rig) {
        still.forEach((q, b) => rig.bones[b].quaternion.fromArray(q))
        settled = rig
      }
      moving.forEach((b, m) => quat(take, i, k, m, rig.bones[b].quaternion))
      vec(take.root, i, k, rig.bones[0].position)
      vec(take.bar, i, k, bar)
    },
    mixFrom(name, time, rig, bar, amount) {
      const take = takes[name]
      const [i, k] = at(take, time)
      moving.forEach((b, m) => rig.bones[b].quaternion.slerp(quat(take, i, k, m, temp), amount))
      rig.bones[0].position.lerp(vec(take.root, i, k, point), amount)
      bar.lerp(vec(take.bar, i, k, point), amount)
    },
    metric(name, key, time) {
      const take = takes[name]
      const [i, k] = at(take, time)
      const m = take.metrics[key]
      return m[i] + (m[i + 1] - m[i]) * k
    },
    path: name => takes[name].bar.slice(),
  }
}

// Materials and props

const WIPE = 'clamp((uWipe * 2.25 - vRest.y + 0.02 * sin(vRest.x * 38.0)) / 0.16, 0.0, 1.0)'

function bodyMaterial(t, shared) {
  const material = new MeshPhysicalMaterial({
    map: t.skin, roughness: 0.56, normalMap: t.relief, normalScale: new Vector2(0.95, 0.95), sheen: 0.25, sheenRoughness: 0.5,
    sheenColor: new Color('#a05a44'), envMapIntensity: 1.1,
  })
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, shared)
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vRest;\nuniform float uBreath;')
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        vRest = position;
        float ribs = exp(-pow((position.y - 1.33) / 0.11, 2.0)) * smoothstep(-0.03, 0.07, position.z) * (1.0 - smoothstep(0.13, 0.20, abs(position.x)));
        float belly = exp(-pow((position.y - 1.13) / 0.08, 2.0)) * smoothstep(0.0, 0.08, position.z) * (1.0 - smoothstep(0.09, 0.15, abs(position.x)));
        transformed += normalize(objectNormal) * uBreath * (ribs * 0.011 + belly * 0.008);`)
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        varying vec3 vRest;
        uniform float uWipe;
        uniform float uLevels[24];
        uniform sampler2D tMuscles;
        uniform sampler2D tMuscleId;
        uniform sampler2D tSkinRelief;
        float gWipe;
        float gHeat;`)
      .replace('#include <map_fragment>', `#include <map_fragment>
        gWipe = ${WIPE};
        vec3 fibre = texture2D(tMuscles, vMapUv).rgb;
        int muscle = int(texture2D(tMuscleId, vMapUv).r * 255.0 / 8.0 + 0.5);
        gHeat = uLevels[muscle] * fibre.r;
        float grain = 1.0 + (fibre.b - 0.5) * 0.26;
        vec3 tissue = mix(vec3(0.020, 0.019, 0.017), vec3(0.150, 0.139, 0.122), fibre.r) * (0.62 + 0.38 * fibre.g) * grain;
        vec3 brass = mix(vec3(0.128, 0.086, 0.042), vec3(0.540, 0.318, 0.092), smoothstep(0.12, 0.95, gHeat)) * (0.66 + 0.34 * fibre.g) * grain;
        tissue = mix(tissue, brass, smoothstep(0.02, 0.22, gHeat));
        diffuseColor.rgb = mix(diffuseColor.rgb, tissue, gWipe);`)
      .replace('#include <normal_fragment_maps>', ShaderChunk.normal_fragment_maps.replace('mapN.xy *= normalScale;',
        'mapN = mix(texture2D(tSkinRelief, vNormalMapUv).xyz * 2.0 - 1.0, mapN, gWipe);\n\tmapN.xy *= normalScale * mix(0.42, 1.0, gWipe);'))
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor, 0.46, gWipe);')
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
        float band = gWipe * (1.0 - gWipe) * 4.0;
        totalEmissiveRadiance += vec3(0.62, 0.42, 0.18) * (band * 0.9 + gHeat * gHeat * gWipe * 0.07);`)
  }
  return material
}

function wiped(material, shared) {
  material.onBeforeCompile = shader => {
    Object.assign(shader.uniforms, { uWipe: shared.uWipe })
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vRest;\nvarying vec2 vCloth;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvRest = position;\nvCloth = uv;')
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vRest;\nvarying vec2 vCloth;\nuniform float uWipe;')
      .replace('#include <map_fragment>', `#include <map_fragment>
        float wipe = ${WIPE};
        if (wipe > 0.5) discard;
        float weave = sin(vRest.y * 2600.0) * sin((vRest.x + vRest.z) * 2600.0);
        diffuseColor.rgb *= 1.0 + weave * 0.10;
        float side = vRest.x > 0.0 ? 0.75 : 0.25;
        float seam = smoothstep(0.0075, 0.0050, abs(vCloth.x - side)) * step(0.10, vCloth.y);
        float slope = (abs(dFdx(vCloth.x)) + abs(dFdy(vCloth.x))) / max(length(dFdx(vRest)) + length(dFdy(vRest)), 1e-6);
        seam *= step(slope, 8.0);
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.552, 0.371, 0.150), seam * 0.85);`)
  }
  return material
}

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

function platformTexture() {
  let seed = 7
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  return canvas(2048, 2048, (g, w) => {
    g.fillStyle = '#1b1b19'
    g.fillRect(0, 0, w, w)
    for (let i = 0; i < 26000; i++) {
      const tone = rand()
      g.fillStyle = tone > 0.86 ? `rgba(196,164,108,${0.10 + rand() * 0.2})` : `rgba(236,231,220,${0.03 + rand() * 0.09})`
      const size = 0.8 + rand() * 2.2
      g.fillRect(rand() * w, rand() * w, size, size)
    }
    const left = w * 0.27
    const width = w * 0.46
    const plank = width / 9
    for (let i = 0; i < 9; i++) {
      const x = left + i * plank
      const light = 17 + rand() * 6
      g.fillStyle = `hsl(31 ${26 + rand() * 6}% ${light}%)`
      g.fillRect(x, 0, plank, w)
      for (let k = 0; k < 46; k++) {
        const gx = x + rand() * plank
        g.strokeStyle = rand() > 0.5 ? `rgba(0,0,0,${0.06 + rand() * 0.12})` : `rgba(226,190,132,${0.02 + rand() * 0.055})`
        g.lineWidth = 0.6 + rand() * 1.6
        g.beginPath()
        g.moveTo(gx, 0)
        const bend = (rand() - 0.5) * 10
        g.bezierCurveTo(gx + bend, w * 0.3, gx - bend, w * 0.6, gx + bend * 0.4, w)
        g.stroke()
      }
      g.fillStyle = 'rgba(0,0,0,0.5)'
      g.fillRect(x - 0.8, 0, 1.6, w)
      g.fillRect(x, (0.15 + ((i * 0.37) % 0.7)) * w, plank, 1.6)
    }
    g.fillStyle = 'rgba(196,164,108,0.55)'
    g.fillRect(left - 3, 0, 3, w)
    g.fillRect(left + width, 0, 3, w)
    const fade = g.createRadialGradient(w / 2, w / 2, w * 0.17, w / 2, w / 2, w * 0.5)
    fade.addColorStop(0, 'rgba(0,0,0,1)')
    fade.addColorStop(0.55, 'rgba(0,0,0,0.75)')
    fade.addColorStop(1, 'rgba(0,0,0,0)')
    g.globalCompositeOperation = 'destination-in'
    g.fillStyle = fade
    g.fillRect(0, 0, w, w)
  })
}

function plateGeometry(thickness) {
  const h = thickness / 2
  const outline = [
    [0.026, -h * 0.9], [0.05, -h * 0.9], [0.054, -h * 0.62], [0.19, -h * 0.62], [0.197, -h], [0.216, -h], [0.2235, -h * 0.72], [0.225, -h * 0.4],
    [0.225, h * 0.4], [0.2235, h * 0.72], [0.216, h], [0.197, h], [0.19, h * 0.62], [0.054, h * 0.62], [0.05, h * 0.9], [0.026, h * 0.9],
  ]
  return new LatheGeometry(outline.map(([r, y]) => new Vector2(r, y)), 96)
}

function plateTexture() {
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
    const arc = (text, radius, centre, size, spacing) => {
      g.font = `600 ${size}px Georgia, 'Times New Roman', serif`
      const step = spacing / radius
      ;[...text].forEach((ch, i) => {
        const a = centre + (i - (text.length - 1) / 2) * step
        g.save()
        g.translate(c + Math.cos(a) * radius, c + Math.sin(a) * radius)
        g.rotate(a + Math.PI / 2)
        g.fillText(ch, 0, 0)
        g.restore()
      })
    }
    arc('FORGE', w * 0.33, -Math.PI / 2, 118, 112)
    arc('20 KG', w * 0.33, Math.PI / 2, 92, 74)
  })
}

const UP = new Vector3(0, 1, 0)
function span(mesh, a, b) {
  const d = b.clone().sub(a)
  mesh.position.copy(a).addScaledVector(d, 0.5)
  mesh.scale.set(1, d.length(), 1)
  mesh.quaternion.setFromUnitVectors(UP, d.normalize())
}

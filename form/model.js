import {
  Bone, BufferAttribute, BufferGeometry, Float32BufferAttribute, Matrix4, Skeleton, SkinnedMesh, Vector3,
} from '../js/vendor/three.js'

export async function fetchBin(url) {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`${url}: ${response.status}`)
  let buffer = await response.arrayBuffer()
  if (new DataView(buffer).getUint16(0) === 0x1f8b) {
    buffer = await new Response(new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
  }
  const view = new DataView(buffer)
  if (view.getUint32(0) !== 0x46524731) throw new Error(`${url} is not a form file`)
  const length = view.getUint32(4, true)
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, length)))
  return { header, buffer, base: 8 + length }
}

export function buildSkeleton(header) {
  const bones = header.bones.map((name, i) => {
    const bone = new Bone()
    bone.name = name
    const parent = header.parents[i]
    const head = new Vector3(...header.heads[i])
    bone.position.copy(parent < 0 ? head : head.clone().sub(new Vector3(...header.heads[parent])))
    return bone
  })
  header.parents.forEach((parent, i) => { if (parent >= 0) bones[parent].add(bones[i]) })
  const inverses = header.heads.map(h => new Matrix4().makeTranslation(-h[0], -h[1], -h[2]))
  return { root: bones[0], bones, skeleton: new Skeleton(bones, inverses) }
}

export function buildGeometry({ buffer, base }, part) {
  const geometry = new BufferGeometry()
  const n = part.count
  const packed = new Uint16Array(buffer, base + part.position, n * 3)
  const position = new Float32Array(n * 3)
  for (let i = 0; i < n * 3; i++) position[i] = part.min[i % 3] + (packed[i] / 65535) * part.span[i % 3]
  geometry.setAttribute('position', new Float32BufferAttribute(position, 3))
  geometry.setAttribute('normal', new BufferAttribute(new Int8Array(buffer, base + part.normal, n * 3), 3, true))
  geometry.setAttribute('uv', new BufferAttribute(new Uint16Array(buffer, base + part.uv, n * 2), 2, true))
  geometry.setAttribute('skinIndex', new BufferAttribute(new Uint8Array(buffer, base + part.skinIndex, n * 4), 4))
  geometry.setAttribute('skinWeight', new BufferAttribute(new Uint8Array(buffer, base + part.skinWeight, n * 4), 4, true))
  const Index = n < 65536 ? Uint16Array : Uint32Array
  geometry.setIndex(new BufferAttribute(new Index(buffer, base + part.index, part.triangles * 3), 1))
  return geometry
}

export function skinned(file, name, material, rig) {
  const mesh = new SkinnedMesh(buildGeometry(file, file.header.parts[name]), material)
  mesh.name = name
  mesh.bind(rig.skeleton, new Matrix4())
  mesh.frustumCulled = false
  mesh.castShadow = true
  mesh.receiveShadow = true
  return mesh
}

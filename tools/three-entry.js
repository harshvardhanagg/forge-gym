// Rebuild: copy this to a folder with three and esbuild installed as entry.js, then
//   npx esbuild entry.js --bundle --format=esm --minify --target=es2021 --legal-comments=none \
//     --banner:js="/* three.js r188 - MIT License - https://threejs.org/license */" --outfile=js/vendor/three.js
export {
  ACESFilmicToneMapping, Bone, BufferAttribute, BufferGeometry, CanvasTexture, CircleGeometry, Color, CylinderGeometry, DirectionalLight,
  DoubleSide, Euler, Float32BufferAttribute, Group, HemisphereLight, LatheGeometry, LinearFilter, MathUtils, Matrix4, Mesh, MeshBasicMaterial,
  MeshPhysicalMaterial, MeshStandardMaterial, NoColorSpace, PCFShadowMap, PMREMGenerator, PerspectiveCamera, Quaternion, Raycaster,
  RepeatWrapping, RingGeometry, SRGBColorSpace, Scene, ShaderChunk, Skeleton, SkinnedMesh, SphereGeometry, TextureLoader, Triangle, Vector2, Vector3,
  Vector4, WebGLRenderer, REVISION,
} from 'three'
export { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
export { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
export { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js'
export { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js'

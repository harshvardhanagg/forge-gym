import { Color, MeshPhysicalMaterial, MeshStandardMaterial, DoubleSide, ShaderChunk, Vector2 } from '../js/vendor/three.js'

export const PARTS = 48        // room for every muscle in the id map
const ID_STEP = 6              // the id map stores muscle numbers in steps of this
const WIPE = 'clamp((uWipe * 2.25 - vRest.y + 0.02 * sin(vRest.x * 38.0)) / 0.16, 0.0, 1.0)'

/** Skin that peels away to show muscle. `shared` holds the uniforms every body part uses. */
export function bodyMaterial(t, shared) {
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
        uniform vec4 uLevels[${PARTS / 4}];
        uniform float uPicked;
        uniform float uGlow;
        uniform sampler2D tMuscles;
        uniform sampler2D tMuscleId;
        uniform sampler2D tSkinRelief;
        float gWipe;
        float gHeat;
        float gPick;`)
      .replace('#include <map_fragment>', `#include <map_fragment>
        gWipe = ${WIPE};
        vec3 fibre = texture2D(tMuscles, vMapUv).rgb;
        int muscle = int(texture2D(tMuscleId, vMapUv).r * 255.0 / ${ID_STEP}.0 + 0.5);
        gHeat = uLevels[muscle / 4][muscle % 4] * fibre.r;
        gPick = (uPicked > 0.5 && abs(float(muscle) - uPicked) < 0.5) ? fibre.r : 0.0;
        float grain = 1.0 + (fibre.b - 0.5) * 0.26;
        vec3 tissue = mix(vec3(0.020, 0.019, 0.017), vec3(0.150, 0.139, 0.122), fibre.r) * (0.62 + 0.38 * fibre.g) * grain;
        vec3 brass = mix(vec3(0.128, 0.086, 0.042), vec3(0.540, 0.318, 0.092), smoothstep(0.12, 0.95, gHeat)) * (0.66 + 0.34 * fibre.g) * grain;
        tissue = mix(tissue, brass, smoothstep(0.02, 0.22, gHeat));
        tissue = mix(tissue, vec3(0.62, 0.56, 0.46) * (0.66 + 0.34 * fibre.g) * grain, gPick * 0.85 * (1.0 - smoothstep(0.02, 0.22, gHeat)));
        diffuseColor.rgb = mix(diffuseColor.rgb, tissue, gWipe);`)
      .replace('#include <normal_fragment_maps>', ShaderChunk.normal_fragment_maps.replace('mapN.xy *= normalScale;',
        'mapN = mix(texture2D(tSkinRelief, vNormalMapUv).xyz * 2.0 - 1.0, mapN, gWipe);\n\tmapN.xy *= normalScale * mix(0.42, 1.0, gWipe);'))
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor, 0.46, gWipe);')
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
        float band = gWipe * (1.0 - gWipe) * 4.0;
        totalEmissiveRadiance += vec3(0.62, 0.42, 0.18) * (band * 0.9 + gHeat * gHeat * gWipe * 0.07 + gPick * gWipe * uGlow * 0.16);`)
  }
  return material
}

/** Clothing that disappears with the skin, with a woven finish and a brass side seam. */
export function clothMaterial(shared) {
  const material = new MeshStandardMaterial({ color: '#262624', roughness: 0.86, side: DoubleSide })
  material.onBeforeCompile = shader => {
    shader.uniforms.uWipe = shared.uWipe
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

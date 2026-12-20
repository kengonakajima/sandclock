// Deterministic Zero-Noise 3D Ray Tracer for Double-Walled Glass Hourglass & Faceted Polyhedral Crystal Sand
// Optimized with quality tiers, 4-tap tetrahedron gradients, shadow AABB culling, and dynamic neck width.
// Note: common.wgsl is prepended before compilation.

struct RenderUniforms {
  camPos: vec3<f32>,
  fovY: f32,
  camForward: vec3<f32>,
  aperture: f32,
  camRight: vec3<f32>,
  focusDist: f32,
  camUp: vec3<f32>,
  flipAngle: f32,

  sandAbsorption: vec3<f32>,
  sandIOR: f32,

  sandDispersion: f32,
  sandRoughness: f32,
  glassIOR: f32,
  tintStrength: f32,

  width: u32,
  height: u32,
  frameIndex: u32,
  accumCount: u32,

  temporalSmooth: f32,
  aaSamples: u32,
  maxDepth: u32,
  envPreset: u32,

  grainShape: u32,
  neckRadius: f32,
  rayBudget: u32,
  qualityLevel: u32,

  sandTransparency: f32,
  sandCloudiness: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> cellCounts: array<u32>;
@group(0) @binding(3) var<storage, read> cellParticles: array<u32>;
@group(0) @binding(4) var<storage, read_write> accumBuffer: array<vec4<f32>>;

const MAT_NONE: u32 = 0u;
const MAT_FLOOR: u32 = 1u;
const MAT_BRASS: u32 = 2u;
const MAT_GLASS: u32 = 3u;
const MAT_SAND: u32 = 4u;

const DODEC_C: f32 = 0.525731112;
const DODEC_S: f32 = 0.850650808;
const INV_SQRT3: f32 = 0.577350269;

struct HitInfo {
  t: f32,
  mat: u32,
  normal: vec3<f32>,
  inside: bool,
  seed: f32,
};

struct PolyHit {
  t: f32,
  localOutNormal: vec3<f32>,
  inside: bool,
};

struct RayTask {
  ro: vec3<f32>,
  rd: vec3<f32>,
  weight: vec3<f32>,
  depth: u32,
  inGlass: u32,
  inSand: u32,
};

fn rotZ(p: vec3<f32>, a: f32) -> vec3<f32> {
  let c = cos(a);
  let s = sin(a);
  return vec3<f32>(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
  let h = max(k - abs(a - b), 0.0) / k;
  return min(a, b) - h * h * k * 0.25;
}

fn sdCappedCylinder(p: vec3<f32>, h: f32, r: f32) -> f32 {
  let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);
  return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}

fn sdTorus(p: vec3<f32>, t: vec2<f32>) -> f32 {
  let q = vec2<f32>(length(p.xz) - t.x, p.y);
  return length(q) - t.y;
}

fn sdfBrassFrame(p: vec3<f32>) -> f32 {
  let ap = vec3<f32>(p.x, abs(p.y), p.z);

  let plate = sdCappedCylinder(ap - vec3<f32>(0.0, 1.215, 0.0), 0.032, 0.67) - 0.014;
  let bezel = sdCappedCylinder(ap - vec3<f32>(0.0, 1.155, 0.0), 0.028, 0.515) - 0.008;
  let rim = sdTorus(ap - vec3<f32>(0.0, 1.215, 0.0), vec2<f32>(0.682, 0.012));

  var d = smin(plate, bezel, 0.015);
  d = min(d, rim);

  let rPillar = 0.605;
  let c0 = vec2<f32>(0.8660254, 0.5) * rPillar;
  let c1 = vec2<f32>(-0.8660254, 0.5) * rPillar;
  let c2 = vec2<f32>(0.0, -1.0) * rPillar;

  let dp0 = length(p.xz - c0);
  let dp1 = length(p.xz - c1);
  let dp2 = length(p.xz - c2);
  let dpMin = min(dp0, min(dp1, dp2));

  let ringBump = 0.009 * exp(-pow((abs(p.y) - 1.11) / 0.025, 2.0));
  let pillarRad = 0.021 + ringBump;
  let dPillar = max(dpMin - pillarRad, abs(p.y) - 1.20);

  return min(d, dPillar);
}

// Fast 4-tap tetrahedron gradients
fn gradBrassFrame(p: vec3<f32>) -> vec3<f32> {
  let e = 0.0007;
  let k0 = vec3<f32>(1.0, -1.0, -1.0);
  let k1 = vec3<f32>(-1.0, -1.0, 1.0);
  let k2 = vec3<f32>(-1.0, 1.0, -1.0);
  let k3 = vec3<f32>(1.0, 1.0, 1.0);
  return normalize(
    k0 * sdfBrassFrame(p + k0 * e) +
    k1 * sdfBrassFrame(p + k1 * e) +
    k2 * sdfBrassFrame(p + k2 * e) +
    k3 * sdfBrassFrame(p + k3 * e)
  );
}

fn gradGlassShell(p: vec3<f32>) -> vec3<f32> {
  let e = 0.0007;
  let nr = u.neckRadius;
  let k0 = vec3<f32>(1.0, -1.0, -1.0);
  let k1 = vec3<f32>(-1.0, -1.0, 1.0);
  let k2 = vec3<f32>(-1.0, 1.0, -1.0);
  let k3 = vec3<f32>(1.0, 1.0, 1.0);
  return normalize(
    k0 * sdfGlassShell(p + k0 * e, nr) +
    k1 * sdfGlassShell(p + k1 * e, nr) +
    k2 * sdfGlassShell(p + k2 * e, nr) +
    k3 * sdfGlassShell(p + k3 * e, nr)
  );
}

fn intersectAABB(ro: vec3<f32>, invRd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
  let t0 = (bmin - ro) * invRd;
  let t1 = (bmax - ro) * invRd;
  let tmin = min(t0, t1);
  let tmax = max(t0, t1);
  let enter = max(max(tmin.x, tmin.y), tmin.z);
  let exit = min(min(tmax.x, tmax.y), tmax.z);
  return vec2<f32>(enter, exit);
}

fn hitBoundingSphere(ro: vec3<f32>, rd: vec3<f32>, center: vec3<f32>, radius: f32, tMax: f32) -> bool {
  let oc = ro - center;
  let b = dot(oc, rd);
  let c = dot(oc, oc) - radius * radius;
  if (c > 0.0 && b > 0.0) {
    return false;
  }
  let disc = b * b - c;
  if (disc < 0.0) {
    return false;
  }
  let tNear = -b - sqrt(disc);
  return tNear < tMax;
}

fn clipSlab(
  ro: vec3<f32>,
  rd: vec3<f32>,
  axis: vec3<f32>,
  dPos: f32,
  dNeg: f32,
  tEnter: ptr<function, f32>,
  tExit: ptr<function, f32>,
  nEnter: ptr<function, vec3<f32>>,
  nExit: ptr<function, vec3<f32>>
) -> bool {
  let denom = dot(axis, rd);
  let orig = dot(axis, ro);

  if (abs(denom) < 1e-7) {
    return (orig >= -dNeg && orig <= dPos);
  }

  let invD = 1.0 / denom;
  let tP = (dPos - orig) * invD;
  let tN = (-dNeg - orig) * invD;

  var t0: f32;
  var t1: f32;
  var n0: vec3<f32>;
  var n1: vec3<f32>;

  if (denom > 0.0) {
    t0 = tN;
    n0 = -axis;
    t1 = tP;
    n1 = axis;
  } else {
    t0 = tP;
    n0 = axis;
    t1 = tN;
    n1 = -axis;
  }

  if (t0 > *tEnter) {
    *tEnter = t0;
    *nEnter = n0;
  }
  if (t1 < *tExit) {
    *tExit = t1;
    *nExit = n1;
  }

  return *tEnter <= *tExit;
}

fn intersectPolyhedron(
  ro: vec3<f32>,
  rd: vec3<f32>,
  pt: Particle,
  tMin: f32,
  tMax: f32
) -> PolyHit {
  var res: PolyHit;
  res.t = -1.0;
  res.localOutNormal = vec3<f32>(0.0, 1.0, 0.0);
  res.inside = false;

  let boundR = pt.radius * 1.14;
  if (!hitBoundingSphere(ro, rd, pt.pos, boundR, tMax)) {
    return res;
  }

  let lRo = quatInvRotate(pt.quat, ro - pt.pos);
  let lRd = quatInvRotate(pt.quat, rd);

  var tEnter = -1e9;
  var tExit = 1e9;
  var nEnter = vec3<f32>(0.0, 1.0, 0.0);
  var nExit = vec3<f32>(0.0, -1.0, 0.0);

  let r = pt.radius;
  let shape = u.grainShape;

  if (shape == 3u) {
    let d = r * 0.65;
    if (!clipSlab(lRo, lRd, vec3<f32>(INV_SQRT3, INV_SQRT3, INV_SQRT3), d, d, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(INV_SQRT3, INV_SQRT3, -INV_SQRT3), d, d, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(INV_SQRT3, -INV_SQRT3, INV_SQRT3), d, d, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(INV_SQRT3, -INV_SQRT3, -INV_SQRT3), d, d, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
  } else if (shape == 2u) {
    let dCube = r * 0.85;
    let dOct = r * 0.77;
    if (!clipSlab(lRo, lRd, vec3<f32>(1.0, 0.0, 0.0), dCube, dCube, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(0.0, 1.0, 0.0), dCube, dCube, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(0.0, 0.0, 1.0), dCube, dCube, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(INV_SQRT3, INV_SQRT3, INV_SQRT3), dOct, dOct, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(INV_SQRT3, INV_SQRT3, -INV_SQRT3), dOct, dOct, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(INV_SQRT3, -INV_SQRT3, INV_SQRT3), dOct, dOct, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(INV_SQRT3, -INV_SQRT3, -INV_SQRT3), dOct, dOct, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
  } else {
    let asym = select(0.0, 0.16, shape == 0u);
    let s = pt.seed;
    let baseD = r * 0.82;

    let d0p = baseD * (1.0 + asym * (fract(s * 17.13) - 0.5) * 2.0);
    let d0n = baseD * (1.0 + asym * (fract(s * 31.71) - 0.5) * 2.0);
    let d1p = baseD * (1.0 + asym * (fract(s * 43.29) - 0.5) * 2.0);
    let d1n = baseD * (1.0 + asym * (fract(s * 59.83) - 0.5) * 2.0);
    let d2p = baseD * (1.0 + asym * (fract(s * 71.41) - 0.5) * 2.0);
    let d2n = baseD * (1.0 + asym * (fract(s * 89.17) - 0.5) * 2.0);
    let d3p = baseD * (1.0 + asym * (fract(s * 101.6) - 0.5) * 2.0);
    let d3n = baseD * (1.0 + asym * (fract(s * 113.9) - 0.5) * 2.0);
    let d4p = baseD * (1.0 + asym * (fract(s * 127.3) - 0.5) * 2.0);
    let d4n = baseD * (1.0 + asym * (fract(s * 139.7) - 0.5) * 2.0);
    let d5p = baseD * (1.0 + asym * (fract(s * 151.1) - 0.5) * 2.0);
    let d5n = baseD * (1.0 + asym * (fract(s * 167.5) - 0.5) * 2.0);

    if (!clipSlab(lRo, lRd, vec3<f32>(0.0, DODEC_C, DODEC_S), d0p, d0n, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(0.0, DODEC_C, -DODEC_S), d1p, d1n, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(DODEC_C, DODEC_S, 0.0), d2p, d2n, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(-DODEC_C, DODEC_S, 0.0), d3p, d3n, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(DODEC_S, 0.0, DODEC_C), d4p, d4n, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
    if (!clipSlab(lRo, lRd, vec3<f32>(DODEC_S, 0.0, -DODEC_C), d5p, d5n, &tEnter, &tExit, &nEnter, &nExit)) { return res; }
  }

  if (tEnter > tMin && tEnter < tMax) {
    res.t = tEnter;
    res.localOutNormal = nEnter;
    res.inside = false;
    return res;
  }
  if (tExit > tMin && tExit < tMax && tEnter <= tMin) {
    res.t = tExit;
    res.localOutNormal = nExit;
    res.inside = true;
    return res;
  }

  return res;
}

fn traceSandParticles(ro: vec3<f32>, rd: vec3<f32>, maxT: f32, hit: ptr<function, HitInfo>) {
  let invRd = 1.0 / select(rd, vec3<f32>(1e-8), abs(rd) < vec3<f32>(1e-8));
  let bounds = intersectAABB(ro, invRd, GRID_MIN, GRID_MAX);
  let tStart = max(bounds.x, 0.00035);
  let tEnd = min(bounds.y, maxT);

  if (tStart >= tEnd) {
    return;
  }

  let cellSize = GRID_SIZE / vec3<f32>(f32(GRID_DIM_X), f32(GRID_DIM_Y), f32(GRID_DIM_Z));
  let pStart = ro + rd * (tStart + 1e-5);
  var cell = worldToGridCoord(pStart);

  let stepDir = vec3<i32>(
    select(-1, 1, rd.x >= 0.0),
    select(-1, 1, rd.y >= 0.0),
    select(-1, 1, rd.z >= 0.0)
  );

  let nextBoundary = GRID_MIN + (vec3<f32>(cell) + vec3<f32>(
    select(0.0, 1.0, rd.x >= 0.0),
    select(0.0, 1.0, rd.y >= 0.0),
    select(0.0, 1.0, rd.z >= 0.0)
  )) * cellSize;

  var tMaxAxis = (nextBoundary - ro) * invRd;
  let tDelta = abs(cellSize * invRd);

  var bestT = tEnd;
  var bestIdx: i32 = -1;
  var bestLocalN = vec3<f32>(0.0, 1.0, 0.0);
  var bestInside = false;

  let maxSteps = select(96, 68, u.qualityLevel == 0u);

  for (var iter = 0; iter < maxSteps; iter = iter + 1) {
    if (cell.x < 0 || cell.x >= i32(GRID_DIM_X) ||
        cell.y < 0 || cell.y >= i32(GRID_DIM_Y) ||
        cell.z < 0 || cell.z >= i32(GRID_DIM_Z)) {
      break;
    }

    let cellIdx = cellIndexFromCoord(cell);
    let count = min(cellCounts[cellIdx], MAX_PER_CELL);
    let base = cellIdx * MAX_PER_CELL;

    for (var s = 0u; s < count; s = s + 1u) {
      let pIdx = cellParticles[base + s];
      let pt = particles[pIdx];
      let ph = intersectPolyhedron(ro, rd, pt, 0.00035, bestT);
      if (ph.t > 0.0) {
        bestT = ph.t;
        bestIdx = i32(pIdx);
        bestLocalN = ph.localOutNormal;
        bestInside = ph.inside;
      }
    }

    let tNextCell = min(tMaxAxis.x, min(tMaxAxis.y, tMaxAxis.z));
    if (bestIdx >= 0 && bestT <= tNextCell + 1e-4) {
      break;
    }
    if (tNextCell > tEnd) {
      break;
    }

    if (tMaxAxis.x < tMaxAxis.y) {
      if (tMaxAxis.x < tMaxAxis.z) {
        cell.x += stepDir.x;
        tMaxAxis.x += tDelta.x;
      } else {
        cell.z += stepDir.z;
        tMaxAxis.z += tDelta.z;
      }
    } else {
      if (tMaxAxis.y < tMaxAxis.z) {
        cell.y += stepDir.y;
        tMaxAxis.y += tDelta.y;
      } else {
        cell.z += stepDir.z;
        tMaxAxis.z += tDelta.z;
      }
    }
  }

  if (bestIdx >= 0 && bestT < (*hit).t) {
    let pt = particles[u32(bestIdx)];
    let outN = normalize(quatRotate(pt.quat, bestLocalN));
    (*hit).t = bestT;
    (*hit).mat = MAT_SAND;
    (*hit).normal = select(outN, -outN, bestInside);
    (*hit).inside = bestInside;
    (*hit).seed = pt.seed;
  }
}

fn traceHourglassSDF(ro: vec3<f32>, rd: vec3<f32>, maxT: f32, hit: ptr<function, HitInfo>) {
  let invRd = 1.0 / select(rd, vec3<f32>(1e-8), abs(rd) < vec3<f32>(1e-8));
  let bounds = intersectAABB(ro, invRd, vec3<f32>(-0.74, -1.30, -0.74), vec3<f32>(0.74, 1.30, 0.74));
  let tStart = max(bounds.x, 0.0004);
  let tEnd = min(bounds.y, maxT);

  if (tStart >= tEnd) {
    return;
  }

  let nr = u.neckRadius;
  var t = tStart;
  let p0 = ro + rd * t;
  let glassSign = select(1.0, -1.0, sdfGlassShell(p0, nr) < 0.0);

  let maxIter = select(select(92, 68, u.qualityLevel == 1u), 52, u.qualityLevel == 0u);
  let epsHit = select(select(0.00035, 0.00048, u.qualityLevel == 1u), 0.00065, u.qualityLevel == 0u);

  for (var i = 0; i < maxIter; i = i + 1) {
    let p = ro + rd * t;
    let dGlass = sdfGlassShell(p, nr) * glassSign;
    let dBrass = sdfBrassFrame(p);
    let d = min(dGlass, dBrass);

    if (d < epsHit) {
      if (t < (*hit).t) {
        if (dGlass <= dBrass) {
          let outN = gradGlassShell(p);
          let isInside = dot(rd, outN) > 0.0;
          (*hit).t = t;
          (*hit).mat = MAT_GLASS;
          (*hit).normal = select(outN, -outN, isInside);
          (*hit).inside = isInside;
          (*hit).seed = 0.0;
        } else {
          let outN = gradBrassFrame(p);
          (*hit).t = t;
          (*hit).mat = MAT_BRASS;
          (*hit).normal = select(outN, -outN, dot(rd, outN) > 0.0);
          (*hit).inside = false;
          (*hit).seed = 0.0;
        }
      }
      return;
    }

    t += max(d * 0.94, epsHit);
    if (t > tEnd) {
      return;
    }
  }
}

fn traceScene(ro: vec3<f32>, rd: vec3<f32>) -> HitInfo {
  var hit: HitInfo;
  hit.t = 1e9;
  hit.mat = MAT_NONE;
  hit.normal = vec3<f32>(0.0, 1.0, 0.0);
  hit.inside = false;
  hit.seed = 0.0;

  let floorY = -1.275;
  if (abs(rd.y) > 1e-6) {
    let tFloor = (floorY - ro.y) / rd.y;
    if (tFloor > 0.0004 && tFloor < hit.t) {
      let hp = ro + rd * tFloor;
      if (length(hp.xz) < 24.0) {
        hit.t = tFloor;
        hit.mat = MAT_FLOOR;
        hit.normal = vec3<f32>(0.0, select(-1.0, 1.0, rd.y < 0.0), 0.0);
        hit.inside = false;
      }
    }
  }

  let localRo = rotZ(ro, -u.flipAngle);
  let localRd = rotZ(rd, -u.flipAngle);

  var localHit = hit;
  traceHourglassSDF(localRo, localRd, localHit.t, &localHit);
  traceSandParticles(localRo, localRd, localHit.t, &localHit);

  if (localHit.t < hit.t) {
    hit = localHit;
    hit.normal = normalize(rotZ(localHit.normal, u.flipAngle));
  }

  return hit;
}

// Fast AABB-culled light transmission shadow / caustic trace for floor illumination
fn traceLightTransmission(ro: vec3<f32>, lightDir: vec3<f32>) -> vec3<f32> {
  // Quick world-space bounding sphere/box check around hourglass so distant floor pixels cost ZERO
  let localRo0 = rotZ(ro + vec3<f32>(0.0, 0.002, 0.0), -u.flipAngle);
  let localRd0 = rotZ(lightDir, -u.flipAngle);
  let invRd = 1.0 / select(localRd0, vec3<f32>(1e-8), abs(localRd0) < vec3<f32>(1e-8));
  let bounds = intersectAABB(localRo0, invRd, vec3<f32>(-0.74, -1.30, -0.74), vec3<f32>(0.74, 1.30, 0.74));
  if (bounds.y <= 0.0 || bounds.x >= bounds.y) {
    return vec3<f32>(1.0);
  }

  var currRo = ro + vec3<f32>(0.0, 0.002, 0.0);
  var trans = vec3<f32>(1.0);
  let absCoeff = u.sandAbsorption * u.tintStrength;
  let maxShadowSteps = select(select(5, 3, u.qualityLevel == 1u), 2, u.qualityLevel == 0u);

  for (var step = 0; step < maxShadowSteps; step = step + 1) {
    let h = traceScene(currRo, lightDir);
    if (h.mat == MAT_NONE || h.mat == MAT_FLOOR) {
      break;
    }
    if (h.mat == MAT_BRASS) {
      return vec3<f32>(0.0);
    }
    let hitPos = currRo + lightDir * h.t;
    let cosTheta = abs(dot(lightDir, h.normal));
    if (h.mat == MAT_GLASS) {
      let focus = mix(0.62, 1.38, pow(cosTheta, 3.0));
      trans *= vec3<f32>(0.96, 0.98, 0.97) * focus;
    } else if (h.mat == MAT_SAND) {
      let lens = mix(0.32, 1.95, pow(cosTheta, 2.2));
      let tint = exp(-absCoeff * 0.055);
      let clarity = u.sandTransparency * exp(-u.sandCloudiness * 2.2);
      trans *= tint * lens * clarity;
    }
    currRo = hitPos + lightDir * 0.002;
  }

  return clamp(trans, vec3<f32>(0.0), vec3<f32>(2.4));
}

fn buildONB(n: vec3<f32>) -> mat3x3<f32> {
  let signVal = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (signVal + n.z);
  let b = n.x * n.y * a;
  let t = vec3<f32>(1.0 + signVal * n.x * n.x * a, signVal * b, -signVal * n.x);
  let bi = vec3<f32>(b, signVal + n.y * n.y * a, -n.y);
  return mat3x3<f32>(t, bi, n);
}

fn sampleGGXHalfVector(n: vec3<f32>, roughness: f32, rng: ptr<function, u32>) -> vec3<f32> {
  let a = max(roughness * roughness, 0.0005);
  let u1 = randFloat(rng);
  let u2 = randFloat(rng);
  let phi = TWO_PI * u2;
  let cosTheta = sqrt((1.0 - u1) / (1.0 + (a * a - 1.0) * u1));
  let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  let hLocal = vec3<f32>(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
  return normalize(buildONB(n) * hLocal);
}

fn fresnelDielectric(cosIIn: f32, etaI: f32, etaT: f32) -> f32 {
  let cosI = clamp(cosIIn, 0.0, 1.0);
  let sinT2 = (etaI / etaT) * (etaI / etaT) * max(0.0, 1.0 - cosI * cosI);
  if (sinT2 >= 1.0) {
    return 1.0;
  }
  let cosT = sqrt(max(0.0, 1.0 - sinT2));
  let rPar = ((etaT * cosI) - (etaI * cosT)) / ((etaT * cosI) + (etaI * cosT));
  let rPerp = ((etaI * cosI) - (etaT * cosT)) / ((etaI * cosI) + (etaT * cosT));
  return clamp(0.5 * (rPar * rPar + rPerp * rPerp), 0.0, 1.0);
}

fn hash21(p: vec2<f32>) -> f32 {
  var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn valueNoise2D(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let s = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn fbm2D(pIn: vec2<f32>) -> f32 {
  var p = pIn;
  var v = 0.0;
  var amp = 0.5;
  for (var i = 0; i < 4; i = i + 1) {
    v += amp * valueNoise2D(p);
    p = p * 2.04 + vec2<f32>(17.3, 9.2);
    amp *= 0.5;
  }
  return v;
}

fn evalEnvironment(rd: vec3<f32>) -> vec3<f32> {
  if (u.envPreset == 2u) {
    let az = atan2(rd.z, rd.x);
    let el = asin(clamp(rd.y, -1.0, 1.0));
    let gx = abs(fract(az * (12.0 / PI)) - 0.5);
    let gy = abs(fract(el * (12.0 / PI)) - 0.5);
    let line = 1.0 - smoothstep(0.015, 0.032, min(gx, gy));
    let check = (i32(floor(az * (6.0 / PI))) + i32(floor(el * (6.0 / PI)))) & 1;
    var base = select(vec3<f32>(0.06, 0.075, 0.10), vec3<f32>(0.16, 0.19, 0.24), check == 0);
    base = mix(base, vec3<f32>(0.75, 0.85, 1.0), line * 0.55);

    let keyDir = normalize(vec3<f32>(0.65, 0.55, 0.52));
    base += vec3<f32>(2.4, 2.3, 2.1) * smoothstep(0.93, 0.975, max(dot(rd, keyDir), 0.0));
    let rimDir = normalize(vec3<f32>(-0.78, 0.36, -0.51));
    base += vec3<f32>(1.8, 2.1, 2.6) * smoothstep(0.92, 0.97, max(dot(rd, rimDir), 0.0));
    return base;
  }

  if (u.envPreset == 1u) {
    let up = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
    var col = mix(vec3<f32>(0.16, 0.18, 0.21), vec3<f32>(0.56, 0.64, 0.74), up);
    let winDir = normalize(vec3<f32>(0.72, 0.45, 0.52));
    col += vec3<f32>(2.6, 2.5, 2.35) * smoothstep(0.86, 0.95, max(dot(rd, winDir), 0.0));
    let fillDir = normalize(vec3<f32>(-0.76, 0.50, -0.40));
    col += vec3<f32>(1.3, 1.6, 2.1) * smoothstep(0.76, 0.94, max(dot(rd, fillDir), 0.0));
    let topDir = normalize(vec3<f32>(0.04, 0.98, -0.18));
    col += vec3<f32>(3.0, 2.9, 2.75) * smoothstep(0.94, 0.985, max(dot(rd, topDir), 0.0));
    return col;
  }

  let up = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
  var col = mix(vec3<f32>(0.015, 0.018, 0.026), vec3<f32>(0.055, 0.068, 0.098), pow(up, 1.3));

  let keyDir = normalize(vec3<f32>(0.68, 0.52, 0.52));
  let kDot = max(dot(rd, keyDir), 0.0);
  col += vec3<f32>(2.8, 2.45, 2.0) * smoothstep(0.92, 0.965, kDot);
  col += vec3<f32>(0.32, 0.26, 0.19) * pow(kDot, 8.0);

  let rimDir = normalize(vec3<f32>(-0.78, 0.36, -0.51));
  let rDot = max(dot(rd, rimDir), 0.0);
  col += vec3<f32>(1.9, 2.45, 3.2) * smoothstep(0.91, 0.96, rDot);
  col += vec3<f32>(0.16, 0.24, 0.38) * pow(rDot, 6.0);

  let spotDir = normalize(vec3<f32>(-0.06, 0.96, -0.26));
  let sDot = max(dot(rd, spotDir), 0.0);
  col += vec3<f32>(3.8, 3.55, 3.15) * smoothstep(0.965, 0.988, sDot);
  col += vec3<f32>(0.45, 0.42, 0.36) * pow(sDot, 18.0);

  let stripDir = normalize(vec3<f32>(0.86, 0.06, -0.50));
  let stDot = max(dot(rd, stripDir), 0.0);
  col += vec3<f32>(1.6, 1.25, 0.85) * smoothstep(0.94, 0.98, stDot);

  return col;
}

fn shadeDirectOpaque(
  hitPos: vec3<f32>,
  n: vec3<f32>,
  viewDir: vec3<f32>,
  albedo: vec3<f32>,
  specColor: vec3<f32>,
  shininess: f32,
  isFloor: bool
) -> vec3<f32> {
  let keyDir = normalize(vec3<f32>(0.68, 0.52, 0.52));
  let spotDir = normalize(vec3<f32>(-0.06, 0.96, -0.26));
  let rimDir = normalize(vec3<f32>(-0.78, 0.36, -0.51));

  var col = albedo * select(vec3<f32>(0.12, 0.14, 0.18), vec3<f32>(0.38, 0.42, 0.48), u.envPreset == 1u);

  let ndl1 = max(dot(n, keyDir), 0.0);
  if (ndl1 > 0.0) {
    let trans1 = select(vec3<f32>(1.0), traceLightTransmission(hitPos, keyDir), isFloor);
    let h1 = normalize(keyDir + viewDir);
    let spec1 = pow(max(dot(n, h1), 0.0), shininess);
    col += (albedo * ndl1 + specColor * spec1) * vec3<f32>(1.15, 1.02, 0.86) * trans1;
  }

  let ndl2 = max(dot(n, spotDir), 0.0);
  if (ndl2 > 0.0) {
    let trans2 = select(vec3<f32>(1.0), traceLightTransmission(hitPos, spotDir), isFloor && u.qualityLevel > 0u);
    let h2 = normalize(spotDir + viewDir);
    let spec2 = pow(max(dot(n, h2), 0.0), shininess * 1.4);
    col += (albedo * ndl2 + specColor * spec2) * vec3<f32>(1.45, 1.36, 1.22) * trans2;
  }

  let ndl3 = max(dot(n, rimDir), 0.0);
  if (ndl3 > 0.0) {
    let h3 = normalize(rimDir + viewDir);
    let spec3 = pow(max(dot(n, h3), 0.0), shininess);
    col += (albedo * ndl3 + specColor * spec3) * vec3<f32>(0.45, 0.62, 0.85);
  }

  return col;
}

fn traceDeterministic(
  initRo: vec3<f32>,
  initRd: vec3<f32>,
  dispOffset: f32,
  rng: ptr<function, u32>
) -> vec3<f32> {
  var stack: array<RayTask, 8>;
  var sp: i32 = 0;

  stack[0] = RayTask(initRo, initRd, vec3<f32>(1.0), 0u, 0u, 0u);
  sp = 1;

  var totalColor = vec3<f32>(0.0);
  var rayBudget: u32 = max(u.rayBudget, 6u);
  let absCoeff = u.sandAbsorption * u.tintStrength;
  let reflThresh = select(select(0.022, 0.048, u.qualityLevel == 1u), 0.085, u.qualityLevel == 0u);

  while (sp > 0 && rayBudget > 0u) {
    sp -= 1;
    rayBudget -= 1u;
    let task = stack[sp];

    if (task.depth >= u.maxDepth) {
      totalColor += task.weight * evalEnvironment(task.rd);
      continue;
    }

    let hit = traceScene(task.ro, task.rd);
    if (hit.mat == MAT_NONE) {
      totalColor += task.weight * evalEnvironment(task.rd);
      continue;
    }

    var w = task.weight;
    if (task.inSand != 0u) {
      if (u.tintStrength > 0.0001) {
        w *= exp(-absCoeff * hit.t);
      }
      // Volumetric internal cloudiness / milky turbidity (zero-noise analytical single/multi-scatter)
      if (u.sandCloudiness > 0.0005) {
        let sigmaS = u.sandCloudiness * 38.0;
        let scatTrans = exp(-sigmaS * hit.t);
        let grainTint = select(vec3<f32>(1.0), exp(-absCoeff * 0.12), u.tintStrength > 0.0001);
        // Soft studio ambient + top-down illuminated milky glow inside the crystal
        let milkyLight = select(vec3<f32>(0.68, 0.72, 0.78), vec3<f32>(0.92, 0.94, 0.96), u.envPreset == 1u);
        totalColor += w * (1.0 - scatTrans) * milkyLight * grainTint;
        w *= scatTrans;
      }
    } else if (task.inGlass != 0u && u.tintStrength > 0.0001) {
      let glassAbs = vec3<f32>(0.06, 0.035, 0.045) * u.tintStrength;
      w *= exp(-glassAbs * hit.t);
    }

    if (max(w.x, max(w.y, w.z)) < 0.008) {
      continue;
    }

    let hitPos = task.ro + task.rd * hit.t;
    let n = hit.normal;
    let viewDir = -task.rd;

    if (hit.mat == MAT_FLOOR) {
      var floorAlbedo: vec3<f32>;
      if (u.envPreset == 2u) {
        let gx = abs(fract(hitPos.x * 2.0) - 0.5);
        let gz = abs(fract(hitPos.z * 2.0) - 0.5);
        let line = 1.0 - smoothstep(0.015, 0.03, min(gx, gz));
        floorAlbedo = mix(vec3<f32>(0.05, 0.06, 0.08), vec3<f32>(0.32, 0.38, 0.46), line);
      } else {
        let mCoord = hitPos.xz * 1.15;
        let warp = fbm2D(mCoord * 1.6);
        let vein = abs(sin((mCoord.x * 2.2 + mCoord.y * 1.1) + warp * 5.2));
        let veinSharp = pow(1.0 - vein, 7.0);
        floorAlbedo = mix(vec3<f32>(0.035, 0.038, 0.046), vec3<f32>(0.15, 0.135, 0.11), veinSharp * 0.42);
      }

      let cosTheta = max(dot(viewDir, n), 0.0);
      let reflF = fresnelDielectric(cosTheta, 1.0, 1.52);

      let direct = shadeDirectOpaque(hitPos, n, viewDir, floorAlbedo, vec3<f32>(0.25), 96.0, true);
      totalColor += w * (1.0 - reflF) * direct;

      let reflWeight = w * reflF * 0.85;
      let reflDir = normalize(reflect(task.rd, n));
      if (sp < 8 && max(reflWeight.x, max(reflWeight.y, reflWeight.z)) > reflThresh && task.depth + 1u < u.maxDepth) {
        stack[sp] = RayTask(hitPos + n * 0.0008, reflDir, reflWeight, task.depth + 1u, 0u, 0u);
        sp += 1;
      } else {
        totalColor += reflWeight * evalEnvironment(reflDir);
      }
    } else if (hit.mat == MAT_BRASS) {
      let brassF0 = vec3<f32>(0.90, 0.70, 0.35);
      let cosV = max(dot(viewDir, n), 0.0);
      let m = clamp(1.0 - cosV, 0.0, 1.0);
      let fresnel = brassF0 + (vec3<f32>(1.0) - brassF0) * (m * m * m * m * m);

      let direct = shadeDirectOpaque(hitPos, n, viewDir, brassF0 * 0.16, brassF0 * 0.75, 72.0, false);
      totalColor += w * direct * 0.45;

      var reflN = n;
      if (u.sandRoughness > 0.001) {
        reflN = sampleGGXHalfVector(n, u.sandRoughness * 0.7, rng);
      }
      let reflDir = normalize(reflect(task.rd, reflN));
      let reflWeight = w * fresnel * 0.82;
      if (dot(reflDir, n) > 0.0 && sp < 8 && max(reflWeight.x, max(reflWeight.y, reflWeight.z)) > reflThresh && task.depth + 1u < u.maxDepth) {
        stack[sp] = RayTask(hitPos + n * 0.0008, reflDir, reflWeight, task.depth + 1u, 0u, 0u);
        sp += 1;
      } else {
        totalColor += reflWeight * evalEnvironment(reflDir);
      }
    } else if (hit.mat == MAT_GLASS || hit.mat == MAT_SAND) {
      let isSand = (hit.mat == MAT_SAND);
      let baseIOR = select(u.glassIOR, u.sandIOR, isSand);
      let dispScale = select(u.sandDispersion * 0.5, u.sandDispersion, isSand);
      let ior = max(baseIOR + dispOffset * dispScale, 1.02);

      var surfN = n;
      if (isSand && u.sandRoughness > 0.0005) {
        surfN = sampleGGXHalfVector(n, u.sandRoughness, rng);
      }

      let etaI = select(1.0, ior, hit.inside);
      let etaT = select(ior, 1.0, hit.inside);
      let eta = etaI / etaT;

      let cosI = clamp(dot(viewDir, surfN), 0.0, 1.0);
      let sinT2 = eta * eta * max(0.0, 1.0 - cosI * cosI);
      let fresnel = fresnelDielectric(cosI, etaI, etaT);

      let reflDir = normalize(reflect(task.rd, surfN));
      let reflWeight = w * fresnel;

      if (sinT2 >= 1.0) {
        if (sp < 8) {
          stack[sp] = RayTask(hitPos + n * 0.0006, reflDir, w, task.depth + 1u, task.inGlass, task.inSand);
          sp += 1;
        }
      } else {
        let cosT = sqrt(max(0.0, 1.0 - sinT2));
        let refrDir = normalize(eta * task.rd + (eta * cosI - cosT) * surfN);

        // For sand grains, allow continuous transparency control (1.0 = crystal clear, 0.0 = glossy opaque mineral)
        let transFrac = select(1.0, clamp(u.sandTransparency, 0.0, 1.0), isSand && !hit.inside);
        let refrWeight = w * (1.0 - fresnel) * transFrac;

        if (isSand && !hit.inside && transFrac < 0.999) {
          let opaqueFrac = 1.0 - transFrac;
          let bodyTint = select(vec3<f32>(0.78, 0.81, 0.85), exp(-absCoeff * 0.22), u.tintStrength > 0.0001);
          let bodyShade = shadeDirectOpaque(hitPos, surfN, viewDir, bodyTint * 0.65, vec3<f32>(0.18), 48.0, false);
          totalColor += w * (1.0 - fresnel) * opaqueFrac * bodyShade;
        }

        let nextGlass = select(task.inGlass, select(1u, 0u, hit.inside), !isSand);
        let nextSand = select(task.inSand, select(1u, 0u, hit.inside), isSand);

        let reflMax = max(reflWeight.x, max(reflWeight.y, reflWeight.z));
        if (reflMax > reflThresh && sp < 7 && task.depth + 2u < u.maxDepth) {
          stack[sp] = RayTask(hitPos + n * 0.0006, reflDir, reflWeight, task.depth + 1u, task.inGlass, task.inSand);
          sp += 1;
        } else if (reflMax > 0.005) {
          totalColor += reflWeight * evalEnvironment(reflDir);
        }

        let refrMax = max(refrWeight.x, max(refrWeight.y, refrWeight.z));
        if (refrMax > 0.01 && sp < 8) {
          stack[sp] = RayTask(hitPos - n * 0.0006, refrDir, refrWeight, task.depth + 1u, nextGlass, nextSand);
          sp += 1;
        }
      }
    }
  }

  return totalColor;
}

@compute @workgroup_size(8, 8)
fn traceMain(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= u.width || id.y >= u.height) {
    return;
  }

  let pixelIdx = id.y * u.width + id.x;
  var rng = pcgHash(pixelIdx * 719393u + u.frameIndex * 91815541u + 17u);

  let aspect = f32(u.width) / f32(u.height);
  let tanHalfFov = tan(u.fovY * 0.5);

  let useStochastic = (u.aperture > 0.0001) || (u.sandRoughness > 0.0005);
  let aaGrid = select(1u, 2u, u.aaSamples >= 4u);
  let totalSamples = aaGrid * aaGrid;

  var colorSum = vec3<f32>(0.0);

  for (var sy = 0u; sy < aaGrid; sy = sy + 1u) {
    for (var sx = 0u; sx < aaGrid; sx = sx + 1u) {
      var ox = (f32(sx) + 0.5) / f32(aaGrid);
      var oy = (f32(sy) + 0.5) / f32(aaGrid);
      if (useStochastic) {
        ox = (f32(sx) + randFloat(&rng)) / f32(aaGrid);
        oy = (f32(sy) + randFloat(&rng)) / f32(aaGrid);
      }

      let uv = vec2<f32>(
        ((f32(id.x) + ox) / f32(u.width)) * 2.0 - 1.0,
        1.0 - ((f32(id.y) + oy) / f32(u.height)) * 2.0
      );

      var rd = normalize(
        u.camForward +
        u.camRight * (uv.x * aspect * tanHalfFov) +
        u.camUp * (uv.y * tanHalfFov)
      );
      var ro = u.camPos;

      if (u.aperture > 0.0001) {
        let focalPoint = ro + rd * u.focusDist;
        let rLens = sqrt(randFloat(&rng)) * u.aperture;
        let thetaLens = TWO_PI * randFloat(&rng);
        let lensOffset = u.camRight * (rLens * cos(thetaLens)) + u.camUp * (rLens * sin(thetaLens));
        ro += lensOffset;
        rd = normalize(focalPoint - ro);
      }

      var sampleCol: vec3<f32>;
      if (u.sandDispersion > 0.0005) {
        let colR = traceDeterministic(ro, rd, -1.0, &rng);
        let colG = traceDeterministic(ro, rd, 0.0, &rng);
        let colB = traceDeterministic(ro, rd, 1.0, &rng);
        sampleCol = vec3<f32>(colR.r, colG.g, colB.b);
      } else {
        sampleCol = traceDeterministic(ro, rd, 0.0, &rng);
      }

      if (!any(sampleCol != sampleCol)) {
        colorSum += sampleCol;
      }
    }
  }

  let currentColor = colorSum / f32(totalSamples);

  let prev = accumBuffer[pixelIdx].rgb;
  var outColor = currentColor;
  if (u.accumCount > 1u && u.temporalSmooth > 0.001) {
    outColor = mix(currentColor, prev, clamp(u.temporalSmooth, 0.0, 0.96));
  }

  accumBuffer[pixelIdx] = vec4<f32>(outColor, 1.0);
}

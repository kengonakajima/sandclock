// GPU 3D Rigid Granular Physics with Rolling Torque, Crisp Bouncing & Rock-Solid Static Settling
// Note: common.wgsl is prepended before compilation.

struct SimUniforms {
  gravity: vec3<f32>,
  dt: f32,
  numParticles: u32,
  frameCount: u32,
  neckJitter: f32,
  bounciness: f32,
  neckRadius: f32,
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> sim: SimUniforms;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> cellCounts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> cellParticles: array<u32>;

@compute @workgroup_size(64)
fn clearGrid(@builtin(global_invocation_id) id: vec3<u32>) {
  let idx = id.x;
  let total = GRID_DIM_X * GRID_DIM_Y * GRID_DIM_Z;
  if (idx >= total) {
    return;
  }
  atomicStore(&cellCounts[idx], 0u);
}

@compute @workgroup_size(64)
fn buildPhysicsGrid(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= sim.numParticles) {
    return;
  }
  let p = particles[i];
  let c = worldToGridCoord(p.pos);
  let cellIdx = cellIndexFromCoord(c);
  let slot = atomicAdd(&cellCounts[cellIdx], 1u);
  if (slot < MAX_PER_CELL) {
    cellParticles[cellIdx * MAX_PER_CELL + slot] = i;
  }
}

@compute @workgroup_size(64)
fn buildRenderGrid(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= sim.numParticles) {
    return;
  }
  let p = particles[i];
  let r = vec3<f32>(p.radius * 1.12 + 0.002);
  let cMin = worldToGridCoord(p.pos - r);
  let cMax = worldToGridCoord(p.pos + r);

  for (var z = cMin.z; z <= cMax.z; z = z + 1) {
    for (var y = cMin.y; y <= cMax.y; y = y + 1) {
      for (var x = cMin.x; x <= cMax.x; x = x + 1) {
        let cellIdx = cellIndexFromCoord(vec3<i32>(x, y, z));
        let slot = atomicAdd(&cellCounts[cellIdx], 1u);
        if (slot < MAX_PER_CELL) {
          cellParticles[cellIdx * MAX_PER_CELL + slot] = i;
        }
      }
    }
  }
}

fn polyCornerOffset(localN: vec3<f32>, seed: f32) -> vec3<f32> {
  let s = sign(localN + vec3<f32>(1e-5));
  let corner = normalize(vec3<f32>(
    s.x * (0.85 + 0.3 * fract(seed * 13.7)),
    s.y * (0.85 + 0.3 * fract(seed * 29.3)),
    s.z * (0.85 + 0.3 * fract(seed * 47.1))
  ));
  return corner - localN * dot(corner, localN);
}

@compute @workgroup_size(64)
fn stepPhysics(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= sim.numParticles) {
    return;
  }

  var p = particles[i];
  var pos = p.pos;
  var vel = p.vel;
  var quat = p.quat;
  var angVel = p.angVel;
  let r = p.radius;
  let collR = r * 0.87;
  let dt = sim.dt;
  let neckR = sim.neckRadius;

  let gravLen = length(sim.gravity);
  let gravDir = select(vec3<f32>(0.0, -1.0, 0.0), sim.gravity / gravLen, gravLen > 1e-5);
  // Upward coordinate along -gravity (positive = upper bulb, negative = lower bulb)
  let upHeight = -dot(pos, gravDir);

  // Apply gravity in hourglass local space
  vel += sim.gravity * dt;

  // Anti-arching micro-vibration ONLY on the upper funnel approaching the waist (never shakes the settled bottom pile!)
  let distToNeck = length(pos);
  if (upHeight > 0.0 && upHeight < 0.28 && distToNeck < 0.25 && length(vel) < 0.16) {
    var rng = pcgHash(i * 1973u + sim.frameCount * 9277u + 13u);
    let jx = (randFloat(&rng) - 0.5) * sim.neckJitter;
    let jz = (randFloat(&rng) - 0.5) * sim.neckJitter;
    let jy = (randFloat(&rng) - 0.5) * sim.neckJitter * 0.35;
    vel += vec3<f32>(jx, jy, jz) * dt;
    angVel += vec3<f32>((randFloat(&rng) - 0.5) * 4.5, 0.0, (randFloat(&rng) - 0.5) * 4.5) * dt;
  }

  let speed0 = length(vel);
  if (speed0 > 5.5) {
    vel *= 5.5 / speed0;
  }
  let angSpeed0 = length(angVel);
  if (angSpeed0 > 38.0) {
    angVel *= 38.0 / angSpeed0;
  }

  pos += vel * dt;

  // Only integrate orientation when spinning above static deadzone (prevents facet shimmer when settled)
  if (angSpeed0 > 0.035) {
    let halfAngle = 0.5 * angSpeed0 * dt;
    let axis = angVel / angSpeed0;
    let dq = vec4<f32>(axis * sin(halfAngle), cos(halfAngle));
    quat = quatNormalize(quatMul(dq, quat));
  }

  let invI = 1.0 / max(0.4 * collR * collR, 1e-5);
  let bounceBase = sim.bounciness;
  // Baumgarte penetration slop eliminates micro-oscillation between stacked resting grains
  let posSlop: f32 = 0.00055;

  // Particle-particle collisions via 3x3x3 neighbor grid
  let c = worldToGridCoord(pos);
  var posCorr = vec3<f32>(0.0);
  var velCorr = vec3<f32>(0.0);
  var angCorr = vec3<f32>(0.0);
  var contactCount: f32 = 0.0;
  var supportCount: f32 = 0.0;
  var maxImpactSpeed: f32 = 0.0;

  let cMin = max(c - vec3<i32>(1), vec3<i32>(0));
  let cMax = min(c + vec3<i32>(1), vec3<i32>(i32(GRID_DIM_X) - 1, i32(GRID_DIM_Y) - 1, i32(GRID_DIM_Z) - 1));

  for (var gz = cMin.z; gz <= cMax.z; gz = gz + 1) {
    for (var gy = cMin.y; gy <= cMax.y; gy = gy + 1) {
      for (var gx = cMin.x; gx <= cMax.x; gx = gx + 1) {
        let cellIdx = cellIndexFromCoord(vec3<i32>(gx, gy, gz));
        let count = min(atomicLoad(&cellCounts[cellIdx]), MAX_PER_CELL);
        let base = cellIdx * MAX_PER_CELL;

        for (var s = 0u; s < count; s = s + 1u) {
          let j = cellParticles[base + s];
          if (j == i) {
            continue;
          }
          let other = particles[j];
          let otherCollR = other.radius * 0.87;
          let delta = pos - other.pos;
          let minDist = collR + otherCollR;
          let distSq = dot(delta, delta);

          if (distSq < minDist * minDist && distSq > 1e-10) {
            let dist = sqrt(distSq);
            let n = delta / dist; // normal from other -> self
            let rawOverlap = minDist - dist;
            let overlap = max(rawOverlap - posSlop, 0.0);

            if (overlap > 0.0) {
              posCorr += n * (overlap * 0.44);
            }

            // Check if this contact supports the grain against gravity
            if (dot(n, -gravDir) > 0.30) {
              supportCount += 1.0;
            }

            let rSelf = -n * collR;
            let rOther = n * otherCollR;

            let vSelfC = vel + cross(angVel, rSelf);
            let vOtherC = other.vel + cross(other.angVel, rOther);
            let relVel = vSelfC - vOtherC;
            let vn = dot(relVel, n);

            if (vn < 0.0) {
              maxImpactSpeed = max(maxImpactSpeed, -vn);
              let bounceRamp = smoothstep(0.14, 0.42, -vn);
              let restitution = bounceBase * 0.85 * bounceRamp;
              let jN = -(1.0 + restitution) * vn * 0.5;
              velCorr += n * jN;

              let vt = relVel - n * vn;
              let vtLen = length(vt);
              if (vtLen > 1e-5) {
                let tDir = vt / vtLen;
                // Higher static friction at low slip speeds helps piles lock cleanly
                let mu = select(0.30, 0.55, vtLen < 0.12);
                let jT = min(vtLen / 3.5, mu * abs(jN));
                let impT = -tDir * jT;
                velCorr += impT;
                angCorr += cross(rSelf, impT) * invI;
              }

              // Facet corner tumble kick only on energetic impacts
              if (-vn > 0.28) {
                let localN = quatInvRotate(quat, -n);
                let cornerOff = quatRotate(quat, polyCornerOffset(localN, p.seed)) * (collR * 0.34);
                angCorr += cross(cornerOff, n * jN) * invI * 0.55;
                velCorr += normalize(cornerOff + vec3<f32>(1e-5)) * (jN * 0.14);
              }
            }
            contactCount += 1.0;
          }
        }
      }
    }
  }

  if (contactCount > 0.0) {
    let relax = 1.0 / (1.0 + 0.18 * max(contactCount - 1.5, 0.0));
    pos += posCorr * relax;
    vel += velCorr * relax;
    angVel += angCorr * relax;
  }

  // Hourglass inner glass wall collision (SDF)
  let dWallRaw = sdfHourglassInner(pos, neckR) + collR;
  if (dWallRaw > 0.0) {
    let nOut = gradHourglassInner(pos, neckR);
    let wallPen = max(dWallRaw - posSlop * 0.5, 0.0);
    pos -= nOut * wallPen;

    // Wall supports grain if inward normal (-nOut) opposes gravity
    if (dot(-nOut, -gravDir) > 0.35) {
      supportCount += 1.5;
    }
    contactCount += 1.0;

    let rArm = nOut * collR;
    let vContact = vel + cross(angVel, rArm);
    let vn = dot(vContact, nOut);

    if (vn > 0.0) {
      maxImpactSpeed = max(maxImpactSpeed, vn);
      let bounceRamp = smoothstep(0.12, 0.36, vn);
      let wallRestitution = bounceBase * 1.05 * bounceRamp;
      let jN = -(1.0 + wallRestitution) * vn;
      vel += nOut * jN;

      let vt = vContact - nOut * vn;
      let vtLen = length(vt);
      if (vtLen > 1e-5) {
        let tDir = vt / vtLen;
        let wallMu = select(0.24, 0.48, vtLen < 0.10);
        let jT = min(vtLen / 3.5, wallMu * abs(jN));
        let impT = -tDir * jT;
        vel += impT;
        angVel += cross(rArm, impT) * invI;
      }

      if (vn > 0.28) {
        let localN = quatInvRotate(quat, nOut);
        let cornerOff = quatRotate(quat, polyCornerOffset(localN, p.seed)) * (collR * 0.42);
        angVel += cross(cornerOff, nOut * jN) * invI * 0.65;
        vel -= normalize(cornerOff + vec3<f32>(1e-5)) * (abs(jN) * 0.16);
      }
    }
  }

  // Progressive static friction & rock-solid settling sleep for supported grains in the lower pile
  let curSpeed = length(vel);
  let curAng = length(angVel);

  if (supportCount >= 1.0 && maxImpactSpeed < 0.14) {
    // Supported grain without active high-speed collisions: bleed off residual micro-energy cleanly
    if (curSpeed < 0.09) {
      vel *= 0.86;
    }
    if (curAng < 1.8) {
      angVel *= 0.82;
    }
    // Strong settling lock in lower bulb (or well-supported multi-contact bed) so resting piles never wobble
    let inLowerBulb = upHeight < -0.08;
    if ((inLowerBulb || contactCount >= 3.0) && curSpeed < 0.032 && curAng < 0.45) {
      vel *= 0.55;
      angVel *= 0.45;
      if (curSpeed < 0.016 && curAng < 0.16) {
        vel = vec3<f32>(0.0);
        angVel = vec3<f32>(0.0);
      }
    }
  } else {
    // Free-falling or bouncing crystal: virtually zero air drag
    vel *= 0.9994;
    angVel *= 0.9985;
  }

  p.pos = pos;
  p.vel = vel;
  p.quat = quat;
  p.angVel = angVel;
  particles[i] = p;
}

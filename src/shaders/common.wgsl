// Shared constants, structs, quaternion math, RNG, and parameterized hourglass geometry SDF

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;

const GRID_DIM_X: u32 = 24u;
const GRID_DIM_Y: u32 = 44u;
const GRID_DIM_Z: u32 = 24u;
const MAX_PER_CELL: u32 = 12u;

const GRID_MIN: vec3<f32> = vec3<f32>(-0.64, -1.18, -0.64);
const GRID_MAX: vec3<f32> = vec3<f32>(0.64, 1.18, 0.64);
const GRID_SIZE: vec3<f32> = vec3<f32>(1.28, 2.36, 1.28);

const BULB_HALF_H: f32 = 1.12;
const GLASS_THICKNESS: f32 = 0.036;

// 64-byte rigid crystal grain with orientation quaternion & angular velocity
struct Particle {
  pos: vec3<f32>,
  radius: f32,
  vel: vec3<f32>,
  seed: f32,
  quat: vec4<f32>,    // (x, y, z, w) unit quaternion (local -> hourglass space)
  angVel: vec3<f32>,  // angular velocity in rad/s
  _pad: f32,
};

fn quatNormalize(q: vec4<f32>) -> vec4<f32> {
  let l = length(q);
  if (l < 1e-7) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }
  return q / l;
}

fn quatMul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
  );
}

fn quatRotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

fn quatInvRotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let iq = vec3<f32>(-q.x, -q.y, -q.z);
  let t = 2.0 * cross(iq, v);
  return v + q.w * t + cross(iq, t);
}

fn smax(a: f32, b: f32, k: f32) -> f32 {
  let h = max(k - abs(a - b), 0.0) / k;
  return max(a, b) + h * h * k * 0.25;
}

// Parameterized inner radius of the glass hourglass bulb with adjustable narrow waist (neckRadius)
fn bulbInnerRadius(y: f32, neckRadius: f32) -> f32 {
  let ay = abs(y);
  let t = clamp(ay / BULB_HALF_H, 0.0, 1.0);
  // Slightly steeper funnel profile so narrow necks still drain cleanly
  let u = clamp(t / 0.74, 0.0, 1.0);
  let funnel = u * u * (3.0 - 2.0 * u);
  let v = clamp((t - 0.64) / 0.36, 0.0, 1.0);
  let taper = 1.0 - 0.14 * (v * v * (3.0 - 2.0 * v));
  let maxRadius = 0.548;
  return (neckRadius + (maxRadius - neckRadius) * funnel) * taper;
}

fn sdfHourglassInner(p: vec3<f32>, neckRadius: f32) -> f32 {
  let r_xz = length(p.xz);
  let r_wall = bulbInnerRadius(p.y, neckRadius);
  let d_radial = r_xz - r_wall;
  let d_cap = abs(p.y) - BULB_HALF_H;
  return smax(d_radial * 0.78, d_cap, 0.075);
}

// Fast 4-tap tetrahedron gradient (33% fewer SDF evaluations than central differences)
fn gradHourglassInner(p: vec3<f32>, neckRadius: f32) -> vec3<f32> {
  let e = 0.0014;
  let k0 = vec3<f32>(1.0, -1.0, -1.0);
  let k1 = vec3<f32>(-1.0, -1.0, 1.0);
  let k2 = vec3<f32>(-1.0, 1.0, -1.0);
  let k3 = vec3<f32>(1.0, 1.0, 1.0);
  let g =
    k0 * sdfHourglassInner(p + k0 * e, neckRadius) +
    k1 * sdfHourglassInner(p + k1 * e, neckRadius) +
    k2 * sdfHourglassInner(p + k2 * e, neckRadius) +
    k3 * sdfHourglassInner(p + k3 * e, neckRadius);
  let l = length(g);
  if (l < 1e-6) {
    return vec3<f32>(0.0, 1.0, 0.0);
  }
  return g / l;
}

fn sdfGlassShell(p: vec3<f32>, neckRadius: f32) -> f32 {
  let d_in = sdfHourglassInner(p, neckRadius);
  let half_t = GLASS_THICKNESS * 0.5;
  return abs(d_in - half_t) - half_t;
}

fn cellIndexFromCoord(c: vec3<i32>) -> u32 {
  return u32(c.x) + u32(c.y) * GRID_DIM_X + u32(c.z) * GRID_DIM_X * GRID_DIM_Y;
}

fn worldToGridCoord(p: vec3<f32>) -> vec3<i32> {
  let norm = (p - GRID_MIN) / GRID_SIZE;
  let cx = clamp(i32(floor(norm.x * f32(GRID_DIM_X))), 0, i32(GRID_DIM_X) - 1);
  let cy = clamp(i32(floor(norm.y * f32(GRID_DIM_Y))), 0, i32(GRID_DIM_Y) - 1);
  let cz = clamp(i32(floor(norm.z * f32(GRID_DIM_Z))), 0, i32(GRID_DIM_Z) - 1);
  return vec3<i32>(cx, cy, cz);
}

fn pcgHash(input: u32) -> u32 {
  let state = input * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn randFloat(seed: ptr<function, u32>) -> f32 {
  *seed = pcgHash(*seed);
  return f32(*seed) * (1.0 / 4294967296.0);
}

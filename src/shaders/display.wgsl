// Fullscreen Display Shader — Pure Linear Optical Output by Default
// All artistic post-processing (Bloom, Vignette, Filmic Tone Map) are individually parameterized and default to 0 (OFF).

struct DisplayUniforms {
  width: u32,
  height: u32,
  exposure: f32,
  bloomStrength: f32,
  vignetteStrength: f32,
  toneMapMix: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> disp: DisplayUniforms;
@group(0) @binding(1) var<storage, read> accumBuffer: array<vec4<f32>>;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VSOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  var out: VSOut;
  let p = positions[vid];
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn sampleAccum(ix: i32, iy: i32) -> vec3<f32> {
  let x = clamp(ix, 0, i32(disp.width) - 1);
  let y = clamp(iy, 0, i32(disp.height) - 1);
  return accumBuffer[u32(y) * disp.width + u32(x)].rgb;
}

fn acesToneMap(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4<f32> {
  let ix = i32(clamp(floor(in.uv.x * f32(disp.width)), 0.0, f32(disp.width - 1u)));
  let iy = i32(clamp(floor(in.uv.y * f32(disp.height)), 0.0, f32(disp.height - 1u)));

  var hdr = sampleAccum(ix, iy);

  // Optional Optical Bloom / Glare (Default OFF = 0.0)
  if (disp.bloomStrength > 0.001) {
    var glow = vec3<f32>(0.0);
    let offsets = array<vec2<i32>, 12>(
      vec2<i32>(2, 0), vec2<i32>(-2, 0), vec2<i32>(0, 2), vec2<i32>(0, -2),
      vec2<i32>(4, 4), vec2<i32>(-4, 4), vec2<i32>(4, -4), vec2<i32>(-4, -4),
      vec2<i32>(7, 0), vec2<i32>(-7, 0), vec2<i32>(0, 7), vec2<i32>(0, -7)
    );
    for (var i = 0; i < 12; i = i + 1) {
      let c = sampleAccum(ix + offsets[i].x, iy + offsets[i].y);
      let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
      let bright = max(lum - 1.15, 0.0) / max(lum, 1e-4);
      glow += c * bright;
    }
    hdr += (glow / 12.0) * disp.bloomStrength;
  }

  hdr *= disp.exposure;

  // Pure linear optical clamp vs optional ACES Filmic Tone Mapping (Default OFF = 0.0)
  let rawClamped = clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0));
  var color = rawClamped;
  if (disp.toneMapMix > 0.001) {
    color = mix(rawClamped, acesToneMap(hdr), clamp(disp.toneMapMix, 0.0, 1.0));
  }

  // Optional Vignette (Default OFF = 0.0)
  if (disp.vignetteStrength > 0.001) {
    let d = in.uv - vec2<f32>(0.5, 0.5);
    let vig = 1.0 - dot(d, d) * (1.2 * disp.vignetteStrength);
    color *= clamp(vig, 0.35, 1.0);
  }

  // Standard sRGB gamma encoding
  color = pow(max(color, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(color, 1.0);
}

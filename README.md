# Lumina — Raytraced Crystal Hourglass

A real-time WebGPU 3D physics-based hourglass with deterministic ray tracing of a double-walled glass vessel and transparent polyhedral crystal grains.

## Features

- **Zero-Copy GPU 3D Rigid Granular Physics** (`src/shaders/physics.wgsl`)
  - Rigid-body orientation quaternions, angular velocity, rolling torque, velocity-ramped elastic bouncing, and polyhedral corner tumble kicks
  - Baumgarte penetration slop & static settling sleep lock for rock-solid resting piles
  - Shared 3D uniform spatial grid reused directly as a 3D DDA raytracing acceleration structure
- **Deterministic Zero-Noise 3D Ray Tracer** (`src/shaders/raytrace.wgsl`)
  - Analytical convex polyhedron slab intersection (Natural Quartz 12-face, Regular Dodecahedron, 14-face Cut Gem, Octahedron)
  - Double-walled optical glass vessel SDF with dynamic neck width and brushed brass frame
  - Explicit Fresnel reflection/refraction ray stack (Whitted-style) with zero Monte Carlo grain noise
  - Adjustable grain transparency, volumetric cloudiness (turbidity), IOR, ray depth, and all artistic effects parameterized (default all off)
- **Interactive Controls & Power Saving**
  - Drag to orbit, scroll to zoom, `F` to flip 180°, `Space` for **Stop (Idle)** (halts animation loop for ~0% CPU/GPU load with on-demand rendering)
  - Performance tiers (`Fast` / `Balanced` / `Ultra`), grain count slider (`100–1800`), neck width slider, and PNG capture

## Getting Started

Requires a browser with WebGPU enabled (Chrome, Edge, or Safari).

```bash
npm install
npm run dev
```

## Build

```bash
npm run build
```

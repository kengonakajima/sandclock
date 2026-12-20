import {
  DEFAULT_NECK_RADIUS,
  DEFAULT_PARTICLES,
  GRID_TOTAL_CELLS,
  MAX_PARTICLES,
  MAX_PARTICLES_PER_CELL,
} from './constants';
import type { GPUContext } from './context';

import commonWGSL from '../shaders/common.wgsl?raw';
import physicsWGSL from '../shaders/physics.wgsl?raw';
import raytraceWGSL from '../shaders/raytrace.wgsl?raw';
import displayWGSL from '../shaders/display.wgsl?raw';

export interface RenderParams {
  camPos: [number, number, number];
  camForward: [number, number, number];
  camRight: [number, number, number];
  camUp: [number, number, number];
  fovY: number;
  aperture: number;
  focusDist: number;
  flipAngle: number;
  sandAbsorption: [number, number, number];
  sandIOR: number;
  sandDispersion: number;
  sandRoughness: number;
  glassIOR: number;
  tintStrength: number;
  exposure: number;
  bloomStrength: number;
  vignetteStrength: number;
  toneMapMix: number;
  temporalSmooth: number;
  aaSamples: number;
  maxDepth: number;
  envPreset: number;
  grainShape: number;
  neckRadius: number;
  rayBudget: number;
  qualityLevel: number;
  sandTransparency: number;
  sandCloudiness: number;
}

function bulbInnerRadiusJS(y: number, neckRadius: number): number {
  const ay = Math.abs(y);
  const t = Math.min(Math.max(ay / 1.12, 0), 1);
  const u = Math.min(Math.max(t / 0.74, 0), 1);
  const funnel = u * u * (3 - 2 * u);
  const v = Math.min(Math.max((t - 0.64) / 0.36, 0), 1);
  const taper = 1 - 0.14 * (v * v * (3 - 2 * v));
  const maxRadius = 0.548;
  return (neckRadius + (maxRadius - neckRadius) * funnel) * taper;
}

export class SandclockPipeline {
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private format: GPUTextureFormat;

  private clearGridPipeline: GPUComputePipeline;
  private buildPhysGridPipeline: GPUComputePipeline;
  private buildRenderGridPipeline: GPUComputePipeline;
  private stepPhysicsPipeline: GPUComputePipeline;

  private raytracePipeline: GPUComputePipeline;
  private displayPipeline: GPURenderPipeline;

  private particleBuffer: GPUBuffer;
  private cellCountBuffer: GPUBuffer;
  private cellParticleBuffer: GPUBuffer;
  private simUniformBuffer: GPUBuffer;
  private renderUniformBuffer: GPUBuffer;
  private displayUniformBuffer: GPUBuffer;
  private accumBuffer!: GPUBuffer;

  private physicsBindGroup: GPUBindGroup;
  private raytraceBindGroup!: GPUBindGroup;
  private displayBindGroup!: GPUBindGroup;

  public activeParticles = DEFAULT_PARTICLES;
  public renderWidth = 0;
  public renderHeight = 0;
  public frameIndex = 0;
  public accumCount = 0;

  constructor(gpu: GPUContext) {
    this.device = gpu.device;
    this.context = gpu.context;
    this.format = gpu.format;

    const physicsModule = this.device.createShaderModule({
      label: 'physics-shader',
      code: `${commonWGSL}\n${physicsWGSL}`,
    });

    const raytraceModule = this.device.createShaderModule({
      label: 'raytrace-shader',
      code: `${commonWGSL}\n${raytraceWGSL}`,
    });

    const displayModule = this.device.createShaderModule({
      label: 'display-shader',
      code: displayWGSL,
    });

    const physicsBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const physicsLayout = this.device.createPipelineLayout({ bindGroupLayouts: [physicsBGL] });

    this.clearGridPipeline = this.device.createComputePipeline({
      layout: physicsLayout,
      compute: { module: physicsModule, entryPoint: 'clearGrid' },
    });
    this.buildPhysGridPipeline = this.device.createComputePipeline({
      layout: physicsLayout,
      compute: { module: physicsModule, entryPoint: 'buildPhysicsGrid' },
    });
    this.buildRenderGridPipeline = this.device.createComputePipeline({
      layout: physicsLayout,
      compute: { module: physicsModule, entryPoint: 'buildRenderGrid' },
    });
    this.stepPhysicsPipeline = this.device.createComputePipeline({
      layout: physicsLayout,
      compute: { module: physicsModule, entryPoint: 'stepPhysics' },
    });

    const raytraceBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.raytracePipeline = this.device.createComputePipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [raytraceBGL] }),
      compute: { module: raytraceModule, entryPoint: 'traceMain' },
    });

    const displayBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.displayPipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [displayBGL] }),
      vertex: { module: displayModule, entryPoint: 'vsMain' },
      fragment: {
        module: displayModule,
        entryPoint: 'fsMain',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.particleBuffer = this.device.createBuffer({
      size: MAX_PARTICLES * 64,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.cellCountBuffer = this.device.createBuffer({
      size: GRID_TOTAL_CELLS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.cellParticleBuffer = this.device.createBuffer({
      size: GRID_TOTAL_CELLS * MAX_PARTICLES_PER_CELL * 4,
      usage: GPUBufferUsage.STORAGE,
    });

    this.simUniformBuffer = this.device.createBuffer({
      size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.renderUniformBuffer = this.device.createBuffer({
      size: 160,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.displayUniformBuffer = this.device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.physicsBindGroup = this.device.createBindGroup({
      layout: physicsBGL,
      entries: [
        { binding: 0, resource: { buffer: this.simUniformBuffer } },
        { binding: 1, resource: { buffer: this.particleBuffer } },
        { binding: 2, resource: { buffer: this.cellCountBuffer } },
        { binding: 3, resource: { buffer: this.cellParticleBuffer } },
      ],
    });

    this.resetParticles(DEFAULT_PARTICLES, DEFAULT_NECK_RADIUS);
  }

  public resetParticles(count: number = this.activeParticles, neckRadius: number = DEFAULT_NECK_RADIUS): void {
    const n = Math.max(50, Math.min(MAX_PARTICLES, Math.floor(count)));
    this.activeParticles = n;

    const data = new Float32Array(MAX_PARTICLES * 16);
    let placed = 0;

    const spacing = 0.052;
    let seed = 2026;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };

    const writeGrain = (idx: number, px: number, py: number, pz: number) => {
      const u1 = rand();
      const u2 = rand() * Math.PI * 2;
      const u3 = rand() * Math.PI * 2;
      const sq1 = Math.sqrt(1 - u1);
      const sq2 = Math.sqrt(u1);

      const base = idx * 16;
      data[base + 0] = px;
      data[base + 1] = py;
      data[base + 2] = pz;
      // Crisp polyhedral size tuned to trickle cleanly through narrow necks
      data[base + 3] = 0.0235 + rand() * 0.0052;
      data[base + 4] = 0;
      data[base + 5] = 0;
      data[base + 6] = 0;
      data[base + 7] = rand();
      data[base + 8] = sq1 * Math.sin(u2);
      data[base + 9] = sq1 * Math.cos(u2);
      data[base + 10] = sq2 * Math.sin(u3);
      data[base + 11] = sq2 * Math.cos(u3);
      data[base + 12] = (rand() - 0.5) * 1.4;
      data[base + 13] = (rand() - 0.5) * 1.4;
      data[base + 14] = (rand() - 0.5) * 1.4;
      data[base + 15] = 0;
    };

    for (let layer = 0; layer < 24 && placed < n; layer++) {
      const y = 0.16 + layer * (spacing * 0.85);
      if (y > 1.04) break;
      const maxR = Math.max(bulbInnerRadiusJS(y, neckRadius) - 0.038, 0.015);
      const rings = Math.max(1, Math.floor(maxR / spacing));

      for (let rIdx = 0; rIdx <= rings && placed < n; rIdx++) {
        const ringR = rIdx === 0 ? 0 : (rIdx / rings) * maxR;
        const ringCount = rIdx === 0 ? 1 : Math.max(6, Math.floor((2 * Math.PI * ringR) / spacing));
        const angleOff = (layer * 0.618 + rIdx * 0.37) * Math.PI * 2;

        for (let k = 0; k < ringCount && placed < n; k++) {
          const a = angleOff + (k / ringCount) * Math.PI * 2;
          const jitter = 0.005;
          const px = Math.cos(a) * ringR + (rand() - 0.5) * jitter;
          const pz = Math.sin(a) * ringR + (rand() - 0.5) * jitter;
          const py = y + (rand() - 0.5) * jitter;
          writeGrain(placed, px, py, pz);
          placed++;
        }
      }
    }

    while (placed < n) {
      const a = rand() * Math.PI * 2;
      const r = Math.sqrt(rand()) * 0.34;
      const y = 0.65 + rand() * 0.36;
      writeGrain(placed, Math.cos(a) * r, y, Math.sin(a) * r);
      placed++;
    }

    this.device.queue.writeBuffer(this.particleBuffer, 0, data);
    this.resetAccumulation();
    this.rebuildRenderGridOnly(neckRadius);
  }

  public resize(width: number, height: number): void {
    const w = Math.max(64, Math.floor(width));
    const h = Math.max(64, Math.floor(height));
    if (w === this.renderWidth && h === this.renderHeight && this.accumBuffer) {
      return;
    }

    this.renderWidth = w;
    this.renderHeight = h;

    if (this.accumBuffer) {
      this.accumBuffer.destroy();
    }

    this.accumBuffer = this.device.createBuffer({
      size: w * h * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.raytraceBindGroup = this.device.createBindGroup({
      layout: this.raytracePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.renderUniformBuffer } },
        { binding: 1, resource: { buffer: this.particleBuffer } },
        { binding: 2, resource: { buffer: this.cellCountBuffer } },
        { binding: 3, resource: { buffer: this.cellParticleBuffer } },
        { binding: 4, resource: { buffer: this.accumBuffer } },
      ],
    });

    this.displayBindGroup = this.device.createBindGroup({
      layout: this.displayPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.displayUniformBuffer } },
        { binding: 1, resource: { buffer: this.accumBuffer } },
      ],
    });

    this.resetAccumulation();
  }

  public resetAccumulation(): void {
    this.accumCount = 0;
  }

  private rebuildRenderGridOnly(neckRadius: number): void {
    const simData = new ArrayBuffer(48);
    const u32 = new Uint32Array(simData);
    const f32 = new Float32Array(simData);
    u32[4] = this.activeParticles;
    f32[8] = neckRadius;
    this.device.queue.writeBuffer(this.simUniformBuffer, 0, simData);

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setBindGroup(0, this.physicsBindGroup);
    pass.setPipeline(this.clearGridPipeline);
    pass.dispatchWorkgroups(Math.ceil(GRID_TOTAL_CELLS / 64));
    pass.setPipeline(this.buildRenderGridPipeline);
    pass.dispatchWorkgroups(Math.ceil(this.activeParticles / 64));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  public stepAndRender(
    runPhysics: boolean,
    flipAngle: number,
    gravityStrength: number,
    bounciness: number,
    params: RenderParams
  ): void {
    if (!this.accumBuffer) return;

    this.frameIndex++;
    this.accumCount++;

    const encoder = this.device.createCommandEncoder();

    if (runPhysics) {
      const gx = -Math.sin(flipAngle) * gravityStrength;
      const gy = -Math.cos(flipAngle) * gravityStrength;
      const gz = 0;

      const substeps = params.qualityLevel === 0 ? 4 : 5;
      const dt = (1 / 60) / substeps;

      const simBuf = new ArrayBuffer(48);
      const f32 = new Float32Array(simBuf);
      const u32 = new Uint32Array(simBuf);
      f32[0] = gx;
      f32[1] = gy;
      f32[2] = gz;
      f32[3] = dt;
      u32[4] = this.activeParticles;
      u32[5] = this.frameIndex;
      f32[6] = 2.6; // Anti-arching trickle assist for narrow necks
      f32[7] = bounciness;
      f32[8] = params.neckRadius;
      this.device.queue.writeBuffer(this.simUniformBuffer, 0, simBuf);

      const physPass = encoder.beginComputePass();
      physPass.setBindGroup(0, this.physicsBindGroup);

      const gridGroups = Math.ceil(GRID_TOTAL_CELLS / 64);
      const partGroups = Math.ceil(this.activeParticles / 64);

      for (let s = 0; s < substeps; s++) {
        physPass.setPipeline(this.clearGridPipeline);
        physPass.dispatchWorkgroups(gridGroups);

        physPass.setPipeline(this.buildPhysGridPipeline);
        physPass.dispatchWorkgroups(partGroups);

        physPass.setPipeline(this.stepPhysicsPipeline);
        physPass.dispatchWorkgroups(partGroups);
      }

      physPass.setPipeline(this.clearGridPipeline);
      physPass.dispatchWorkgroups(gridGroups);

      physPass.setPipeline(this.buildRenderGridPipeline);
      physPass.dispatchWorkgroups(partGroups);

      physPass.end();
    }

    const renderBuf = new ArrayBuffer(160);
    const rf = new Float32Array(renderBuf);
    const ru = new Uint32Array(renderBuf);

    rf[0] = params.camPos[0];
    rf[1] = params.camPos[1];
    rf[2] = params.camPos[2];
    rf[3] = params.fovY;

    rf[4] = params.camForward[0];
    rf[5] = params.camForward[1];
    rf[6] = params.camForward[2];
    rf[7] = params.aperture;

    rf[8] = params.camRight[0];
    rf[9] = params.camRight[1];
    rf[10] = params.camRight[2];
    rf[11] = params.focusDist;

    rf[12] = params.camUp[0];
    rf[13] = params.camUp[1];
    rf[14] = params.camUp[2];
    rf[15] = params.flipAngle;

    rf[16] = params.sandAbsorption[0];
    rf[17] = params.sandAbsorption[1];
    rf[18] = params.sandAbsorption[2];
    rf[19] = params.sandIOR;

    rf[20] = params.sandDispersion;
    rf[21] = params.sandRoughness;
    rf[22] = params.glassIOR;
    rf[23] = params.tintStrength;

    ru[24] = this.renderWidth;
    ru[25] = this.renderHeight;
    ru[26] = this.frameIndex;
    ru[27] = this.accumCount;

    rf[28] = params.temporalSmooth;
    ru[29] = params.aaSamples;
    ru[30] = params.maxDepth;
    ru[31] = params.envPreset;

    ru[32] = params.grainShape;
    rf[33] = params.neckRadius;
    ru[34] = params.rayBudget;
    ru[35] = params.qualityLevel;

    rf[36] = params.sandTransparency;
    rf[37] = params.sandCloudiness;
    rf[38] = 0;
    rf[39] = 0;

    this.device.queue.writeBuffer(this.renderUniformBuffer, 0, renderBuf);

    const rtPass = encoder.beginComputePass();
    rtPass.setPipeline(this.raytracePipeline);
    rtPass.setBindGroup(0, this.raytraceBindGroup);
    rtPass.dispatchWorkgroups(
      Math.ceil(this.renderWidth / 8),
      Math.ceil(this.renderHeight / 8)
    );
    rtPass.end();

    const dispBuf = new ArrayBuffer(32);
    const du = new Uint32Array(dispBuf);
    const df = new Float32Array(dispBuf);
    du[0] = this.renderWidth;
    du[1] = this.renderHeight;
    df[2] = params.exposure;
    df[3] = params.bloomStrength;
    df[4] = params.vignetteStrength;
    df[5] = params.toneMapMix;
    df[6] = 0;
    df[7] = 0;
    this.device.queue.writeBuffer(this.displayUniformBuffer, 0, dispBuf);

    const view = this.context.getCurrentTexture().createView();
    const renderPass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.01, g: 0.01, b: 0.015, a: 1.0 },
        },
      ],
    });
    renderPass.setPipeline(this.displayPipeline);
    renderPass.setBindGroup(0, this.displayBindGroup);
    renderPass.draw(3);
    renderPass.end();

    this.device.queue.submit([encoder.finish()]);
  }
}

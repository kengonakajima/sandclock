import './style.css';
import { DEFAULT_NECK_RADIUS, DEFAULT_PARTICLES, SAND_PRESETS } from './gpu/constants';
import { initWebGPU } from './gpu/context';
import { SandclockPipeline } from './gpu/pipeline';
import { OrbitCamera } from './ui/camera';
import { StudioUI, type AppState } from './ui/controls';

const QUALITY_CONFIG = [
  { maxDpr: 1.0, maxDepth: 7, rayBudget: 10 }, // 0: Fast
  { maxDpr: 1.25, maxDepth: 10, rayBudget: 14 }, // 1: Balanced
  { maxDpr: 2.0, maxDepth: 14, rayBudget: 22 }, // 2: Ultra
] as const;

async function bootstrap() {
  const canvas = document.getElementById('gpu-canvas') as HTMLCanvasElement;
  const uiRoot = document.getElementById('ui-root') as HTMLElement;

  let gpu;
  try {
    gpu = await initWebGPU(canvas);
  } catch (err) {
    uiRoot.innerHTML = `
      <div class="error-banner">
        <div class="error-card">
          <h2>WebGPU Required</h2>
          <p>${err instanceof Error ? err.message : String(err)}</p>
        </div>
      </div>
    `;
    return;
  }

  const defaultPreset = SAND_PRESETS[0];

  const state: AppState = {
    paused: false,
    presetId: defaultPreset.id,
    qualityLevel: 1, // Balanced default (crisp + smooth)
    maxDepth: QUALITY_CONFIG[1].maxDepth,
    grainCount: DEFAULT_PARTICLES,
    neckRadius: DEFAULT_NECK_RADIUS,
    grainShape: 0, // Natural Faceted Quartz
    bounciness: 0.50,
    sandTransparency: 1.0, // 100% transparent by default
    sandCloudiness: 0.0, // 0% turbidity (crystal clear) by default
    sandIOR: 1.54,
    glassIOR: 1.50,
    sandAbsorption: [...defaultPreset.absorption],
    envPreset: 0,
    gravity: 3.8,
    exposure: 1.0,
    renderScale: 1.0,
    aaSamples: 1,
    // All artistic effects default to OFF (0.0)
    tintStrength: 0.0,
    sandDispersion: 0.0,
    sandRoughness: 0.0,
    aperture: 0.0,
    bloomStrength: 0.0,
    vignetteStrength: 0.0,
    toneMapMix: 0.0,
    temporalSmooth: 0.0,
  };

  const pipeline = new SandclockPipeline(gpu);

  let rafId: number | null = null;
  let currentFlipAngle = 0;
  let targetFlipAngle = 0;
  let lastTime = performance.now();
  let smoothedFps = 60;
  let metricTimer = 0;

  const scheduleFrame = () => {
    if (rafId === null) {
      lastTime = performance.now();
      rafId = requestAnimationFrame(loop);
    }
  };

  const stopLoopIfIdle = () => {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  };

  const camera = new OrbitCamera(canvas, () => {
    // Wake up on demand when orbiting/zooming during Idle Stop mode
    scheduleFrame();
  });

  const updateCanvasSize = (triggerRender = true) => {
    const q = QUALITY_CONFIG[state.qualityLevel] ?? QUALITY_CONFIG[1];
    const dpr = Math.min(window.devicePixelRatio || 1, q.maxDpr);
    const displayW = Math.floor(window.innerWidth * dpr * state.renderScale);
    const displayH = Math.floor(window.innerHeight * dpr * state.renderScale);
    canvas.width = displayW;
    canvas.height = displayH;
    pipeline.resize(displayW, displayH);
    if (triggerRender) {
      scheduleFrame();
    }
  };

  updateCanvasSize(false);
  window.addEventListener('resize', () => updateCanvasSize(true));

  const ui = new StudioUI(uiRoot, state, {
    onFlip: () => {
      targetFlipAngle += Math.PI;
      if (state.paused) {
        state.paused = false;
        ui.syncPauseState(false);
      }
      pipeline.resetAccumulation();
      scheduleFrame();
    },
    onTogglePause: () => {
      state.paused = !state.paused;
      ui.syncPauseState(state.paused);
      if (state.paused) {
        stopLoopIfIdle();
      } else {
        pipeline.resetAccumulation();
        scheduleFrame();
      }
    },
    onReset: () => {
      currentFlipAngle = 0;
      targetFlipAngle = 0;
      pipeline.resetParticles(state.grainCount, state.neckRadius);
      scheduleFrame();
    },
    onCapture: () => {
      // Ensure one fresh frame is presented before capturing
      renderSingleFrame(false);
      requestAnimationFrame(() => {
        const link = document.createElement('a');
        link.download = `lumina-hourglass-${Date.now()}.png`;
        link.href = canvas.toDataURL('image/png');
        link.click();
      });
    },
    onOpticalChange: () => {
      pipeline.resetAccumulation();
      scheduleFrame();
    },
    onScaleChange: () => {
      updateCanvasSize();
    },
    onQualityChange: () => {
      const q = QUALITY_CONFIG[state.qualityLevel] ?? QUALITY_CONFIG[1];
      state.maxDepth = q.maxDepth;
      updateCanvasSize();
    },
    onGrainCountChange: () => {
      currentFlipAngle = 0;
      targetFlipAngle = 0;
      pipeline.resetParticles(state.grainCount, state.neckRadius);
      scheduleFrame();
    },
    onAllEffectsOff: () => {
      state.tintStrength = 0.0;
      state.sandDispersion = 0.0;
      state.sandRoughness = 0.0;
      state.aperture = 0.0;
      state.bloomStrength = 0.0;
      state.vignetteStrength = 0.0;
      state.toneMapMix = 0.0;
      state.temporalSmooth = 0.0;
      pipeline.resetAccumulation();
      scheduleFrame();
    },
  });

  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space') {
      e.preventDefault();
      state.paused = !state.paused;
      ui.syncPauseState(state.paused);
      if (state.paused) {
        stopLoopIfIdle();
      } else {
        pipeline.resetAccumulation();
        scheduleFrame();
      }
    } else if (e.key === 'f' || e.key === 'F') {
      targetFlipAngle += Math.PI;
      if (state.paused) {
        state.paused = false;
        ui.syncPauseState(false);
      }
      pipeline.resetAccumulation();
      scheduleFrame();
    }
  });

  const hasAnyEffects = () =>
    state.tintStrength > 0 ||
    state.sandDispersion > 0 ||
    state.sandRoughness > 0 ||
    state.aperture > 0 ||
    state.bloomStrength > 0 ||
    state.vignetteStrength > 0 ||
    state.toneMapMix > 0 ||
    state.temporalSmooth > 0;

  const renderSingleFrame = (runPhysics: boolean) => {
    const basis = camera.getBasis();
    const rayBudget = Math.max(state.maxDepth + 4, Math.round(state.maxDepth * 1.55));

    pipeline.stepAndRender(runPhysics, currentFlipAngle, state.gravity, state.bounciness, {
      camPos: basis.pos,
      camForward: basis.forward,
      camRight: basis.right,
      camUp: basis.up,
      fovY: 0.68,
      aperture: state.aperture,
      focusDist: camera.distance,
      flipAngle: currentFlipAngle,
      sandAbsorption: state.sandAbsorption,
      sandIOR: state.sandIOR,
      sandDispersion: state.sandDispersion,
      sandRoughness: state.sandRoughness,
      glassIOR: state.glassIOR,
      tintStrength: state.tintStrength,
      exposure: state.exposure,
      bloomStrength: state.bloomStrength,
      vignetteStrength: state.vignetteStrength,
      toneMapMix: state.toneMapMix,
      temporalSmooth: state.temporalSmooth,
      aaSamples: state.aaSamples,
      maxDepth: state.maxDepth,
      envPreset: state.envPreset,
      grainShape: state.grainShape,
      neckRadius: state.neckRadius,
      rayBudget,
      qualityLevel: state.qualityLevel,
      sandTransparency: state.sandTransparency,
      sandCloudiness: state.sandCloudiness,
    });
  };

  const loop = (now: number) => {
    rafId = null;

    const dtMs = Math.max(1, now - lastTime);
    lastTime = now;
    const instantFps = 1000 / dtMs;
    smoothedFps = smoothedFps * 0.9 + instantFps * 0.1;

    const flipDiff = targetFlipAngle - currentFlipAngle;
    const isFlipping = Math.abs(flipDiff) > 0.001;
    if (isFlipping) {
      currentFlipAngle += flipDiff * 0.1;
    } else {
      currentFlipAngle = targetFlipAngle;
    }

    const camMoved = camera.update();
    if (camMoved || isFlipping) {
      pipeline.resetAccumulation();
    }

    renderSingleFrame(!state.paused);

    metricTimer += dtMs;
    if (metricTimer > 120 || state.paused) {
      metricTimer = 0;
      ui.updateMetrics(smoothedFps, hasAnyEffects(), state.paused);
    }

    // Complete Zero-CPU Idle Stop: only schedule next frame if running OR camera/flip is still easing
    if (!state.paused || camMoved || isFlipping) {
      rafId = requestAnimationFrame(loop);
    }
  };

  scheduleFrame();
}

bootstrap();

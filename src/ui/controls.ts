import { SAND_PRESETS, type SandPreset } from '../gpu/constants';

export interface AppState {
  paused: boolean; // True = complete idle stop (0% CPU/GPU loop halted)
  presetId: string;
  // Performance & Geometry
  qualityLevel: number; // 0 = Fast, 1 = Balanced, 2 = Ultra
  maxDepth: number; // Raytracing bounce depth (4..20)
  grainCount: number;
  neckRadius: number;
  grainShape: number;
  bounciness: number;
  // Core physical optics
  sandTransparency: number; // 0..1 (1 = pure transparent)
  sandCloudiness: number; // 0..1 (0 = crystal clear, 1 = milky frosted)
  sandIOR: number;
  glassIOR: number;
  sandAbsorption: [number, number, number];
  envPreset: number;
  gravity: number;
  exposure: number;
  renderScale: number;
  aaSamples: number;
  // Optional effects (ALL OFF = 0 by default)
  tintStrength: number;
  sandDispersion: number;
  sandRoughness: number;
  aperture: number;
  bloomStrength: number;
  vignetteStrength: number;
  toneMapMix: number;
  temporalSmooth: number;
}

export interface UIActions {
  onFlip: () => void;
  onTogglePause: () => void;
  onReset: () => void;
  onCapture: () => void;
  onOpticalChange: () => void;
  onScaleChange: () => void;
  onQualityChange: () => void;
  onGrainCountChange: () => void;
  onAllEffectsOff: () => void;
}

export class StudioUI {
  private modeEl!: HTMLElement;
  private fpsEl!: HTMLElement;
  private pauseBtn!: HTMLButtonElement;
  private panelEl!: HTMLElement;
  private root: HTMLElement;
  private state: AppState;

  constructor(root: HTMLElement, state: AppState, actions: UIActions) {
    this.root = root;
    this.state = state;

    root.innerHTML = `
      <header class="hud-header">
        <div class="brand">
          <h1>Lumina</h1>
          <span class="subtitle">Pure Optical Raytraced Hourglass</span>
        </div>
        <div class="metrics">
          <span class="badge" id="metric-fps">60 FPS</span>
          <span class="badge accent" id="metric-mode">PURE OPTICS</span>
        </div>
      </header>

      <aside class="inspector" id="inspector-panel">
        <div class="inspector-section">
          <div class="section-title">Performance & Load</div>
          <div class="segmented three" id="quality-toggle">
            <button data-q="0" class="${state.qualityLevel === 0 ? 'active' : ''}">Fast</button>
            <button data-q="1" class="${state.qualityLevel === 1 ? 'active' : ''}">Balanced</button>
            <button data-q="2" class="${state.qualityLevel === 2 ? 'active' : ''}">Ultra</button>
          </div>
          <label class="slider-row">
            <span>Resolution Scale <em id="val-scale">${Math.round(state.renderScale * 100)}%</em></span>
            <input type="range" id="sl-scale" min="0.35" max="1.00" step="0.05" value="${state.renderScale}" />
          </label>
          <label class="slider-row">
            <span>Ray Depth (Bounces) <em id="val-depth">${state.maxDepth}</em></span>
            <input type="range" id="sl-depth" min="4" max="20" step="1" value="${state.maxDepth}" />
          </label>
        </div>

        <div class="inspector-section">
          <div class="section-title">Crystal Geometry & Physics</div>
          <div class="segmented four" id="shape-toggle">
            <button data-shape="0" class="${state.grainShape === 0 ? 'active' : ''}">Quartz</button>
            <button data-shape="1" class="${state.grainShape === 1 ? 'active' : ''}">12-Face</button>
            <button data-shape="2" class="${state.grainShape === 2 ? 'active' : ''}">14-Cut</button>
            <button data-shape="3" class="${state.grainShape === 3 ? 'active' : ''}">Octa</button>
          </div>
          <label class="slider-row">
            <span>Grain Count <em id="val-count">${state.grainCount}</em></span>
            <input type="range" id="sl-count" min="100" max="1800" step="50" value="${state.grainCount}" />
          </label>
          <label class="slider-row">
            <span>Neck Width <em id="val-neck">${state.neckRadius.toFixed(3)}</em></span>
            <input type="range" id="sl-neck" min="0.048" max="0.125" step="0.002" value="${state.neckRadius}" />
          </label>
          <label class="slider-row">
            <span>Bounciness <em id="val-bounce">${state.bounciness.toFixed(2)}</em></span>
            <input type="range" id="sl-bounce" min="0.00" max="0.85" step="0.05" value="${state.bounciness}" />
          </label>
        </div>

        <div class="inspector-section">
          <div class="section-title">Environment & Optics</div>
          <div class="segmented three" id="env-toggle">
            <button data-env="0" class="${state.envPreset === 0 ? 'active' : ''}">Noir</button>
            <button data-env="2" class="${state.envPreset === 2 ? 'active' : ''}">Optical Grid</button>
            <button data-env="1" class="${state.envPreset === 1 ? 'active' : ''}">Daylight</button>
          </div>
          <label class="slider-row">
            <span>Grain Transparency <em id="val-trans">${Math.round(state.sandTransparency * 100)}%</em></span>
            <input type="range" id="sl-trans" min="0.00" max="1.00" step="0.02" value="${state.sandTransparency}" />
          </label>
          <label class="slider-row">
            <span>Grain Cloudiness (Turbidity) <em id="val-cloud">${Math.round(state.sandCloudiness * 100)}%</em></span>
            <input type="range" id="sl-cloud" min="0.00" max="1.00" step="0.02" value="${state.sandCloudiness}" />
          </label>
          <label class="slider-row">
            <span>Sand Crystal IOR <em id="val-ior">${state.sandIOR.toFixed(2)}</em></span>
            <input type="range" id="sl-ior" min="1.10" max="2.42" step="0.01" value="${state.sandIOR}" />
          </label>
          <label class="slider-row">
            <span>Glass Vessel IOR <em id="val-gior">${state.glassIOR.toFixed(2)}</em></span>
            <input type="range" id="sl-gior" min="1.10" max="2.00" step="0.01" value="${state.glassIOR}" />
          </label>
          <label class="slider-row">
            <span>Exposure <em id="val-exp">${state.exposure.toFixed(2)}</em></span>
            <input type="range" id="sl-exp" min="0.40" max="2.20" step="0.05" value="${state.exposure}" />
          </label>
          <div class="aa-row">
            <span>Anti-Aliasing</span>
            <div class="segmented compact" id="aa-toggle">
              <button data-aa="1" class="${state.aaSamples === 1 ? 'active' : ''}">1× Raw</button>
              <button data-aa="4" class="${state.aaSamples === 4 ? 'active' : ''}">2×2 Grid</button>
            </div>
          </div>
        </div>

        <div class="inspector-section">
          <div class="section-head">
            <span class="section-title">Effects (Default: All Off)</span>
            <button class="mini-reset" id="btn-fx-off">All Off</button>
          </div>

          <label class="slider-row">
            <span>Crystal Tint Absorption <em id="val-tint">${state.tintStrength.toFixed(2)}</em></span>
            <input type="range" id="sl-tint" min="0.00" max="1.50" step="0.05" value="${state.tintStrength}" />
          </label>
          <div class="swatch-bar" id="preset-grid"></div>

          <label class="slider-row">
            <span>Prism Dispersion <em id="val-disp">${state.sandDispersion.toFixed(3)}</em></span>
            <input type="range" id="sl-disp" min="0.000" max="0.120" step="0.005" value="${state.sandDispersion}" />
          </label>
          <label class="slider-row">
            <span>Surface Roughness <em id="val-rough">${state.sandRoughness.toFixed(3)}</em></span>
            <input type="range" id="sl-rough" min="0.000" max="0.200" step="0.005" value="${state.sandRoughness}" />
          </label>
          <label class="slider-row">
            <span>Depth of Field Blur <em id="val-dof">${state.aperture.toFixed(3)}</em></span>
            <input type="range" id="sl-dof" min="0.000" max="0.075" step="0.003" value="${state.aperture}" />
          </label>
          <label class="slider-row">
            <span>Optical Bloom <em id="val-bloom">${state.bloomStrength.toFixed(2)}</em></span>
            <input type="range" id="sl-bloom" min="0.00" max="0.80" step="0.02" value="${state.bloomStrength}" />
          </label>
          <label class="slider-row">
            <span>Vignette <em id="val-vig">${state.vignetteStrength.toFixed(2)}</em></span>
            <input type="range" id="sl-vig" min="0.00" max="1.00" step="0.05" value="${state.vignetteStrength}" />
          </label>
          <label class="slider-row">
            <span>Filmic Tone Map <em id="val-tm">${state.toneMapMix.toFixed(2)}</em></span>
            <input type="range" id="sl-tm" min="0.00" max="1.00" step="0.05" value="${state.toneMapMix}" />
          </label>
          <label class="slider-row">
            <span>Temporal Smooth <em id="val-ts">${state.temporalSmooth.toFixed(2)}</em></span>
            <input type="range" id="sl-ts" min="0.00" max="0.90" step="0.05" value="${state.temporalSmooth}" />
          </label>
        </div>

        <div class="hint-text">
          Drag to orbit · Scroll to zoom · Space to Stop (0% CPU) · F to flip
        </div>
      </aside>

      <nav class="dock">
        <button class="dock-btn primary" id="btn-flip" title="Flip Hourglass 180° (F)">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M17 2l4 4-4 4"/><path d="M3 11v-1a4 4 0 0 1 4-4h14"/>
            <path d="M7 22l-4-4 4-4"/><path d="M21 13v1a4 4 0 0 1-4 4H3"/>
          </svg>
          <span>Flip 180°</span>
        </button>
        <button class="dock-btn" id="btn-pause" title="Stop Motion & Halts Rendering Loop to Save CPU/GPU (Space)">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>
          </svg>
          <span>Stop (Idle)</span>
        </button>
        <button class="dock-btn" id="btn-reset" title="Reset Crystal Sand">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/>
          </svg>
          <span>Reset</span>
        </button>
        <button class="dock-btn" id="btn-capture" title="Save PNG">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
            <circle cx="12" cy="13" r="4"/>
          </svg>
          <span>Capture</span>
        </button>
        <button class="dock-btn icon-only" id="btn-inspector" title="Toggle Settings Panel">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>
            <line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>
            <line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>
            <line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/>
            <line x1="17" y1="16" x2="23" y2="16"/>
          </svg>
        </button>
      </nav>
    `;

    this.fpsEl = root.querySelector('#metric-fps')!;
    this.modeEl = root.querySelector('#metric-mode')!;
    this.pauseBtn = root.querySelector('#btn-pause')!;
    this.panelEl = root.querySelector('#inspector-panel')!;

    if (window.innerWidth < 960) {
      this.panelEl.classList.add('collapsed');
    }

    // Swatch bar for crystal tint color selection
    const presetGrid = root.querySelector('#preset-grid')!;
    const applyTintColor = (preset: SandPreset) => {
      state.presetId = preset.id;
      state.sandAbsorption = [...preset.absorption];
      if (state.tintStrength === 0) {
        state.tintStrength = 0.85;
        this.syncSlidersFromState();
      }
      presetGrid.querySelectorAll('.swatch-btn').forEach((el) => {
        el.classList.toggle('active', el.getAttribute('data-id') === preset.id);
      });
      actions.onOpticalChange();
    };

    for (const preset of SAND_PRESETS) {
      const btn = document.createElement('button');
      btn.className = `swatch-btn${preset.id === state.presetId ? ' active' : ''}`;
      btn.setAttribute('data-id', preset.id);
      btn.title = preset.name;
      btn.innerHTML = `<span class="swatch" style="background:${preset.swatch}"></span>`;
      btn.addEventListener('click', () => applyTintColor(preset));
      presetGrid.appendChild(btn);
    }

    // Quality / Performance toggle
    const qualityToggle = root.querySelector('#quality-toggle')!;
    qualityToggle.querySelectorAll('button').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.qualityLevel = Number(btn.getAttribute('data-q'));
        qualityToggle.querySelectorAll('button').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        actions.onQualityChange();
        this.syncSlidersFromState();
      });
    });

    // Polyhedral crystal shape toggle
    const shapeToggle = root.querySelector('#shape-toggle')!;
    shapeToggle.querySelectorAll('button').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.grainShape = Number(btn.getAttribute('data-shape'));
        shapeToggle.querySelectorAll('button').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        actions.onOpticalChange();
      });
    });

    // Environment toggle
    const envToggle = root.querySelector('#env-toggle')!;
    envToggle.querySelectorAll('button').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.envPreset = Number(btn.getAttribute('data-env'));
        envToggle.querySelectorAll('button').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        actions.onOpticalChange();
      });
    });

    // AA toggle
    const aaToggle = root.querySelector('#aa-toggle')!;
    aaToggle.querySelectorAll('button').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.aaSamples = Number(btn.getAttribute('data-aa'));
        aaToggle.querySelectorAll('button').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        actions.onOpticalChange();
      });
    });

    const bindSlider = (
      id: string,
      valId: string,
      fmt: (v: number) => string,
      onChange: (v: number) => void
    ) => {
      const input = root.querySelector<HTMLInputElement>(`#${id}`)!;
      const label = root.querySelector(`#${valId}`)!;
      input.addEventListener('input', () => {
        const v = parseFloat(input.value);
        label.textContent = fmt(v);
        onChange(v);
      });
    };

    bindSlider('sl-scale', 'val-scale', (v) => `${Math.round(v * 100)}%`, (v) => {
      state.renderScale = v;
      actions.onScaleChange();
    });
    bindSlider('sl-depth', 'val-depth', (v) => `${Math.round(v)}`, (v) => {
      state.maxDepth = Math.round(v);
      actions.onOpticalChange();
    });
    bindSlider('sl-count', 'val-count', (v) => `${Math.round(v)}`, (v) => {
      state.grainCount = Math.round(v);
      actions.onGrainCountChange();
    });
    bindSlider('sl-neck', 'val-neck', (v) => v.toFixed(3), (v) => {
      state.neckRadius = v;
      actions.onOpticalChange();
    });
    bindSlider('sl-bounce', 'val-bounce', (v) => v.toFixed(2), (v) => {
      state.bounciness = v;
    });
    bindSlider('sl-trans', 'val-trans', (v) => `${Math.round(v * 100)}%`, (v) => {
      state.sandTransparency = v;
      actions.onOpticalChange();
    });
    bindSlider('sl-cloud', 'val-cloud', (v) => `${Math.round(v * 100)}%`, (v) => {
      state.sandCloudiness = v;
      actions.onOpticalChange();
    });
    bindSlider('sl-ior', 'val-ior', (v) => v.toFixed(2), (v) => {
      state.sandIOR = v;
      actions.onOpticalChange();
    });
    bindSlider('sl-gior', 'val-gior', (v) => v.toFixed(2), (v) => {
      state.glassIOR = v;
      actions.onOpticalChange();
    });
    bindSlider('sl-exp', 'val-exp', (v) => v.toFixed(2), (v) => {
      state.exposure = v;
      actions.onOpticalChange();
    });

    // Effects sliders
    bindSlider('sl-tint', 'val-tint', (v) => v.toFixed(2), (v) => {
      state.tintStrength = v;
      actions.onOpticalChange();
    });
    bindSlider('sl-disp', 'val-disp', (v) => v.toFixed(3), (v) => {
      state.sandDispersion = v;
      actions.onOpticalChange();
    });
    bindSlider('sl-rough', 'val-rough', (v) => v.toFixed(3), (v) => {
      state.sandRoughness = v;
      actions.onOpticalChange();
    });
    bindSlider('sl-dof', 'val-dof', (v) => v.toFixed(3), (v) => {
      state.aperture = v;
      actions.onOpticalChange();
    });
    bindSlider('sl-bloom', 'val-bloom', (v) => v.toFixed(2), (v) => {
      state.bloomStrength = v;
      actions.onOpticalChange();
    });
    bindSlider('sl-vig', 'val-vig', (v) => v.toFixed(2), (v) => {
      state.vignetteStrength = v;
      actions.onOpticalChange();
    });
    bindSlider('sl-tm', 'val-tm', (v) => v.toFixed(2), (v) => {
      state.toneMapMix = v;
      actions.onOpticalChange();
    });
    bindSlider('sl-ts', 'val-ts', (v) => v.toFixed(2), (v) => {
      state.temporalSmooth = v;
      actions.onOpticalChange();
    });

    root.querySelector('#btn-fx-off')!.addEventListener('click', () => {
      actions.onAllEffectsOff();
      this.syncSlidersFromState();
    });

    // Dock buttons
    root.querySelector('#btn-flip')!.addEventListener('click', actions.onFlip);
    this.pauseBtn.addEventListener('click', () => {
      actions.onTogglePause();
      this.syncPauseState(state.paused);
    });
    root.querySelector('#btn-reset')!.addEventListener('click', actions.onReset);
    root.querySelector('#btn-capture')!.addEventListener('click', actions.onCapture);
    root.querySelector('#btn-inspector')!.addEventListener('click', () => {
      this.panelEl.classList.toggle('collapsed');
    });
  }

  public syncSlidersFromState(): void {
    const set = (id: string, valId: string, val: number, text: string) => {
      const el = this.root.querySelector<HTMLInputElement>(`#${id}`);
      const lbl = this.root.querySelector(`#${valId}`);
      if (el) el.value = String(val);
      if (lbl) lbl.textContent = text;
    };
    const s = this.state;
    set('sl-depth', 'val-depth', s.maxDepth, `${s.maxDepth}`);
    set('sl-trans', 'val-trans', s.sandTransparency, `${Math.round(s.sandTransparency * 100)}%`);
    set('sl-cloud', 'val-cloud', s.sandCloudiness, `${Math.round(s.sandCloudiness * 100)}%`);
    set('sl-tint', 'val-tint', s.tintStrength, s.tintStrength.toFixed(2));
    set('sl-disp', 'val-disp', s.sandDispersion, s.sandDispersion.toFixed(3));
    set('sl-rough', 'val-rough', s.sandRoughness, s.sandRoughness.toFixed(3));
    set('sl-dof', 'val-dof', s.aperture, s.aperture.toFixed(3));
    set('sl-bloom', 'val-bloom', s.bloomStrength, s.bloomStrength.toFixed(2));
    set('sl-vig', 'val-vig', s.vignetteStrength, s.vignetteStrength.toFixed(2));
    set('sl-tm', 'val-tm', s.toneMapMix, s.toneMapMix.toFixed(2));
    set('sl-ts', 'val-ts', s.temporalSmooth, s.temporalSmooth.toFixed(2));
  }

  public syncPauseState(paused: boolean): void {
    this.pauseBtn.classList.toggle('idle-active', paused);
    const span = this.pauseBtn.querySelector('span');
    if (span) {
      span.textContent = paused ? 'Resume' : 'Stop (Idle)';
    }
    if (paused) {
      this.fpsEl.textContent = 'IDLE';
      this.modeEl.textContent = '0% CPU · STOPPED';
      this.modeEl.classList.remove('refining');
      this.modeEl.classList.add('idle');
    } else {
      this.modeEl.classList.remove('idle');
    }
  }

  public updateMetrics(fps: number, hasEffects: boolean, paused: boolean): void {
    if (paused) {
      this.fpsEl.textContent = 'IDLE';
      this.modeEl.textContent = '0% CPU · STOPPED';
      this.modeEl.classList.remove('refining');
      this.modeEl.classList.add('idle');
      return;
    }
    this.modeEl.classList.remove('idle');
    this.fpsEl.textContent = `${Math.round(fps)} FPS`;
    if (hasEffects) {
      this.modeEl.textContent = 'FX ACTIVE';
      this.modeEl.classList.add('refining');
    } else {
      this.modeEl.textContent = 'PURE OPTICS';
      this.modeEl.classList.remove('refining');
    }
  }
}

export const MAX_PARTICLES = 1850;
export const DEFAULT_PARTICLES = 650;
export const DEFAULT_NECK_RADIUS = 0.068;

// 3D uniform grid covering the hourglass interior [-0.64, 0.64] x [-1.18, 1.18] x [-0.64, 0.64]
export const GRID_DIM_X = 24;
export const GRID_DIM_Y = 44;
export const GRID_DIM_Z = 24;
export const GRID_TOTAL_CELLS = GRID_DIM_X * GRID_DIM_Y * GRID_DIM_Z;

export const MAX_PARTICLES_PER_CELL = 12;

export const GRID_MIN = [-0.64, -1.18, -0.64] as const;
export const GRID_MAX = [0.64, 1.18, 0.64] as const;

export interface SandPreset {
  id: string;
  name: string;
  ior: number;
  dispersion: number;
  roughness: number;
  // Beer-Lambert absorption coefficients (higher = stronger color absorption of that channel)
  absorption: [number, number, number];
  swatch: string;
}

export const SAND_PRESETS: SandPreset[] = [
  {
    id: 'amber',
    name: 'Amber Quartz',
    ior: 1.56,
    dispersion: 0.045,
    roughness: 0.02,
    absorption: [0.45, 2.6, 8.5],
    swatch: 'linear-gradient(135deg, #ffe29f, #d97706)',
  },
  {
    id: 'diamond',
    name: 'Pure Crystal',
    ior: 1.72,
    dispersion: 0.075,
    roughness: 0.01,
    absorption: [0.18, 0.14, 0.10],
    swatch: 'linear-gradient(135deg, #ffffff, #cbd5e1)',
  },
  {
    id: 'aquamarine',
    name: 'Aquamarine',
    ior: 1.58,
    dispersion: 0.05,
    roughness: 0.015,
    absorption: [6.8, 1.35, 0.55],
    swatch: 'linear-gradient(135deg, #a5f3fc, #0284c7)',
  },
  {
    id: 'rose',
    name: 'Rose Morganite',
    ior: 1.59,
    dispersion: 0.055,
    roughness: 0.02,
    absorption: [0.55, 4.8, 3.2],
    swatch: 'linear-gradient(135deg, #fbcfe8, #e11d48)',
  },
  {
    id: 'emerald',
    name: 'Emerald Dew',
    ior: 1.58,
    dispersion: 0.048,
    roughness: 0.015,
    absorption: [6.2, 0.65, 4.4],
    swatch: 'linear-gradient(135deg, #a7f3d0, #059669)',
  },
];

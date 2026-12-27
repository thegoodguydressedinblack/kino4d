export type ProceduralTexType =
  | 'none'
  | 'checker'
  | 'uvgrid'
  | 'brushed_metal'
  | 'carbon'
  | 'concrete'
  | 'wood'
  | 'hex_tech';

export interface MaterialDef {
  id: string;
  name: string;
  color: string;
  colorMix: number;
  procedural: ProceduralTexType;
  colorTexDataUrl: string | null;
  roughness: number;
  metalness: number;
  specular: number;
  roughnessTexDataUrl: string | null;
  bumpTexDataUrl: string | null;
  bumpStrength: number;
  emissionColor: string;
  emissionStrength: number;
  opacity: number;
  version: number;
}

export function createDefaultMaterial(id: string, name = 'Mat'): MaterialDef {
  return {
    id,
    name,
    color: '#b8bdc6',
    colorMix: 1,
    procedural: 'none',
    colorTexDataUrl: null,
    roughness: 0.45,
    metalness: 0.05,
    specular: 0.5,
    roughnessTexDataUrl: null,
    bumpTexDataUrl: null,
    bumpStrength: 0.35,
    emissionColor: '#00d2ff',
    emissionStrength: 0,
    opacity: 1,
    version: 1,
  };
}

export function createStarterMaterials(): MaterialDef[] {
  return [
    {
      ...createDefaultMaterial('mat_clay', 'C4D Default Clay'),
      color: '#aeb4be',
      roughness: 0.52,
      metalness: 0.04,
      specular: 0.45,
    },
    {
      ...createDefaultMaterial('mat_steel', 'Brushed Aluminum'),
      color: '#cfd6df',
      procedural: 'brushed_metal',
      roughness: 0.28,
      metalness: 0.88,
      specular: 0.8,
      bumpStrength: 0.25,
    },
    {
      ...createDefaultMaterial('mat_carbon', 'Carbon Fiber'),
      color: '#434952',
      procedural: 'carbon',
      roughness: 0.32,
      metalness: 0.35,
      bumpStrength: 0.45,
    },
    {
      ...createDefaultMaterial('mat_rubber', 'Anodized Dark'),
      color: '#2d323b',
      roughness: 0.65,
      metalness: 0.22,
    },
    {
      ...createDefaultMaterial('mat_uv', 'UV Test Grid'),
      color: '#ffffff',
      procedural: 'uvgrid',
      roughness: 0.55,
      metalness: 0.0,
    },
    {
      ...createDefaultMaterial('mat_emissive', 'Cyan Panel Glow'),
      color: '#1b9aaa',
      roughness: 0.2,
      metalness: 0.1,
      emissionColor: '#22d3ee',
      emissionStrength: 1.6,
    },
  ];
}

export function hexToRgb01(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const full = clean.length === 3
    ? clean[0] + clean[0] + clean[1] + clean[1] + clean[2] + clean[2]
    : clean.padEnd(6, '0');
  const num = parseInt(full, 16);
  return [((num >> 16) & 255) / 255, ((num >> 8) & 255) / 255, (num & 255) / 255];
}

const proceduralCache = new Map<ProceduralTexType, HTMLCanvasElement>();

/** Generate crisp procedural 512x512 textures onto offscreen canvases (zero network required) */
export function getProceduralTextureCanvas(type: ProceduralTexType): HTMLCanvasElement | null {
  if (type === 'none') return null;
  const cached = proceduralCache.get(type);
  if (cached) return cached;

  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  if (type === 'checker') {
    const cells = 8;
    const step = size / cells;
    for (let y = 0; y < cells; y++) {
      for (let x = 0; x < cells; x++) {
        ctx.fillStyle = (x + y) % 2 === 0 ? '#e5e7eb' : '#374151';
        ctx.fillRect(x * step, y * step, step, step);
      }
    }
  } else if (type === 'uvgrid') {
    const cells = 8;
    const step = size / cells;
    const palette = ['#ef4444', '#f59e0b', '#10b981', '#3b82f6', '#06b6d4', '#ec4899', '#84cc16', '#f97316'];
    for (let y = 0; y < cells; y++) {
      for (let x = 0; x < cells; x++) {
        ctx.fillStyle = (x + y) % 2 === 0 ? '#2b303a' : '#3a414f';
        ctx.fillRect(x * step, y * step, step, step);
        ctx.strokeStyle = '#64748b';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x * step + 1, y * step + 1, step - 2, step - 2);
        // Colored sub-accent bar
        ctx.fillStyle = palette[(x + y) % palette.length];
        ctx.fillRect(x * step + 3, y * step + 3, 10, 10);
        // Label
        ctx.fillStyle = '#e2e8f0';
        ctx.font = 'bold 18px monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(`${String.fromCharCode(65 + x)}${y + 1}`, x * step + step / 2, y * step + step / 2 + 2);
      }
    }
    // Crosshair + circle
    ctx.strokeStyle = 'rgba(255,255,255,0.45)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(size / 2, size / 2, size * 0.38, 0, Math.PI * 2);
    ctx.stroke();
  } else if (type === 'brushed_metal') {
    ctx.fillStyle = '#c8cfd8';
    ctx.fillRect(0, 0, size, size);
    let seed = 1337;
    const rand = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };
    for (let y = 0; y < size; y++) {
      const base = 185 + Math.floor((rand() - 0.5) * 42);
      ctx.fillStyle = `rgb(${base},${base + 2},${base + 5})`;
      ctx.fillRect(0, y, size, 1);
      for (let k = 0; k < 4; k++) {
        const sx = rand() * size;
        const len = 30 + rand() * 140;
        const delta = rand() > 0.5 ? 24 : -24;
        const c = Math.max(120, Math.min(245, base + delta));
        ctx.fillStyle = `rgba(${c},${c},${c + 4},0.45)`;
        ctx.fillRect(sx, y, len, 1);
      }
    }
  } else if (type === 'carbon') {
    ctx.fillStyle = '#191c22';
    ctx.fillRect(0, 0, size, size);
    const tile = 16;
    for (let y = 0; y < size; y += tile) {
      for (let x = 0; x < size; x += tile) {
        const phase = ((x / tile) + (y / tile)) % 2 === 0;
        const g1 = ctx.createLinearGradient(x, y, x + tile, y + tile);
        if (phase) {
          g1.addColorStop(0, '#2a2f3a');
          g1.addColorStop(0.5, '#4b5563');
          g1.addColorStop(1, '#1f242c');
        } else {
          g1.addColorStop(0, '#181c24');
          g1.addColorStop(0.5, '#333b48');
          g1.addColorStop(1, '#111419');
        }
        ctx.fillStyle = g1;
        ctx.fillRect(x + 1, y + 1, tile - 2, tile - 2);
      }
    }
  } else if (type === 'concrete') {
    ctx.fillStyle = '#8b9098';
    ctx.fillRect(0, 0, size, size);
    let seed = 4242;
    const rand = () => { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; };
    for (let i = 0; i < 4500; i++) {
      const x = rand() * size, y = rand() * size;
      const r = 1 + rand() * 14;
      const v = Math.floor(110 + rand() * 60);
      ctx.fillStyle = `rgba(${v},${v},${v - 2},0.18)`;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
    }
    // Subtle architectural panel seam
    ctx.strokeStyle = 'rgba(40,42,46,0.5)';
    ctx.lineWidth = 3;
    ctx.strokeRect(2, 2, size - 4, size - 4);
    ctx.beginPath();
    ctx.moveTo(0, size / 2); ctx.lineTo(size, size / 2);
    ctx.stroke();
  } else if (type === 'wood') {
    ctx.fillStyle = '#8c5a34';
    ctx.fillRect(0, 0, size, size);
    for (let y = 0; y < size; y++) {
      const wave = Math.sin(y * 0.08) * 14 + Math.sin(y * 0.23) * 6;
      const tone = 115 + Math.floor(wave);
      ctx.fillStyle = `rgb(${tone + 26},${Math.floor(tone * 0.68)},${Math.floor(tone * 0.36)})`;
      ctx.fillRect(0, y, size, 1);
    }
    // Plank lines
    ctx.fillStyle = 'rgba(35,18,8,0.65)';
    for (let p = 0; p < 4; p++) {
      ctx.fillRect(0, p * (size / 4), size, 2);
    }
  } else if (type === 'hex_tech') {
    ctx.fillStyle = '#252a33';
    ctx.fillRect(0, 0, size, size);
    const r = 24;
    const dx = r * 1.5;
    const dy = r * Math.sqrt(3);
    ctx.strokeStyle = '#4e5b70';
    ctx.lineWidth = 2.5;
    for (let row = -1; row < size / dy + 2; row++) {
      for (let col = -1; col < size / dx + 2; col++) {
        const cx = col * dx;
        const cy = row * dy + (col % 2 === 0 ? 0 : dy / 2);
        ctx.beginPath();
        for (let i = 0; i < 6; i++) {
          const a = (i * Math.PI) / 3;
          const px = cx + (r - 2) * Math.cos(a);
          const py = cy + (r - 2) * Math.sin(a);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.closePath();
        ctx.fillStyle = (row + col) % 3 === 0 ? '#313946' : '#29303b';
        ctx.fill();
        ctx.stroke();
      }
    }
  }

  proceduralCache.set(type, canvas);
  return canvas;
}

/** Render a crisp 2D shaded sphere thumbnail for the Cinema 4D Material Manager */
export function renderMaterialPreviewDataUrl(mat: MaterialDef, size = 64): string {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;

  // Dark C4D checkerboard backing for transparency preview
  ctx.fillStyle = '#1b1d21';
  ctx.fillRect(0, 0, size, size);

  const cx = size / 2, cy = size / 2, r = size * 0.43;

  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.clip();

  // Base albedo or procedural texture
  ctx.fillStyle = mat.color;
  ctx.fillRect(cx - r, cy - r, r * 2, r * 2);

  if (mat.procedural !== 'none') {
    const pCanvas = getProceduralTextureCanvas(mat.procedural);
    if (pCanvas) {
      ctx.globalAlpha = mat.colorMix;
      ctx.drawImage(pCanvas, cx - r, cy - r, r * 2, r * 2);
      ctx.globalAlpha = 1;
    }
  }

  // Spherical studio shading gradient
  const shadeGrad = ctx.createRadialGradient(
    cx - r * 0.35, cy - r * 0.38, r * 0.08,
    cx, cy, r * 1.15
  );
  shadeGrad.addColorStop(0, `rgba(255,255,255,${0.35 + (1 - mat.roughness) * 0.3})`);
  shadeGrad.addColorStop(0.45, 'rgba(0,0,0,0.0)');
  shadeGrad.addColorStop(0.82, 'rgba(0,0,0,0.58)');
  shadeGrad.addColorStop(1, 'rgba(15,20,28,0.82)');
  ctx.fillStyle = shadeGrad;
  ctx.fillRect(cx - r, cy - r, r * 2, r * 2);

  // Specular highlight dot
  const specSize = r * (0.14 + mat.roughness * 0.42);
  const specAlpha = (1 - mat.roughness * 0.85) * (0.45 + mat.metalness * 0.5);
  const specGrad = ctx.createRadialGradient(cx - r * 0.34, cy - r * 0.36, 0, cx - r * 0.34, cy - r * 0.36, specSize);
  specGrad.addColorStop(0, `rgba(255,255,255,${specAlpha.toFixed(2)})`);
  specGrad.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = specGrad;
  ctx.fillRect(cx - r, cy - r, r * 2, r * 2);

  // Rim light
  const rimGrad = ctx.createRadialGradient(cx + r * 0.45, cy + r * 0.45, r * 0.1, cx, cy, r);
  rimGrad.addColorStop(0, `rgba(140,185,255,${0.18 + mat.metalness * 0.25})`);
  rimGrad.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = rimGrad;
  ctx.fillRect(cx - r, cy - r, r * 2, r * 2);

  // Emission glow
  if (mat.emissionStrength > 0.01) {
    const [er, eg, eb] = hexToRgb01(mat.emissionColor);
    const ea = Math.min(0.85, mat.emissionStrength * 0.35);
    ctx.fillStyle = `rgba(${Math.round(er * 255)},${Math.round(eg * 255)},${Math.round(eb * 255)},${ea})`;
    ctx.fillRect(cx - r, cy - r, r * 2, r * 2);
  }

  ctx.restore();

  // Subtle sphere outline
  ctx.strokeStyle = 'rgba(255,255,255,0.14)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.stroke();

  return canvas.toDataURL('image/png');
}

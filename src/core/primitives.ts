import { Vec2, Vec3, v3Len, v3Norm } from './math';
import { PolyMesh } from './polymesh';

export type PrimitiveType = 'cube' | 'sphere' | 'cylinder' | 'plane' | 'cone' | 'torus' | 'tube' | 'disc' | 'capsule';

export interface PrimitiveParams {
  // Cube / Plane
  sizeX: number;
  sizeY: number;
  sizeZ: number;
  segX: number;
  segY: number;
  segZ: number;
  fillet: boolean;
  filletRadius: number;
  filletSubdiv: number;
  // Curved primitives
  radius: number;
  innerRadius: number;
  topRadius: number;
  height: number;
  rotSegs: number;
  heightSegs: number;
  capSegs: number;
  caps: boolean;
  // Torus
  ringRadius: number;
  pipeRadius: number;
  ringSegs: number;
  pipeSegs: number;
}

export function defaultPrimitiveParams(type: PrimitiveType): PrimitiveParams {
  const base: PrimitiveParams = {
    sizeX: 2, sizeY: 2, sizeZ: 2,
    segX: 1, segY: 1, segZ: 1,
    fillet: false, filletRadius: 0.15, filletSubdiv: 3,
    radius: 1, innerRadius: 0.6, topRadius: 0, height: 2,
    rotSegs: 24, heightSegs: 1, capSegs: 1, caps: true,
    ringRadius: 1.2, pipeRadius: 0.35, ringSegs: 32, pipeSegs: 16,
  };
  if (type === 'plane') {
    base.sizeX = 4; base.sizeZ = 4; base.segX = 4; base.segZ = 4;
  } else if (type === 'sphere') {
    base.radius = 1; base.rotSegs = 24; base.heightSegs = 16;
  } else if (type === 'cylinder') {
    base.radius = 0.8; base.height = 2; base.rotSegs = 24; base.heightSegs = 1;
  } else if (type === 'cone') {
    base.radius = 1; base.topRadius = 0; base.height = 2; base.rotSegs = 24; base.heightSegs = 1;
  } else if (type === 'tube') {
    base.radius = 1; base.innerRadius = 0.65; base.height = 1.6; base.rotSegs = 24; base.heightSegs = 1;
  } else if (type === 'disc') {
    base.radius = 1.2; base.innerRadius = 0; base.rotSegs = 24; base.capSegs = 1;
  } else if (type === 'capsule') {
    base.radius = 0.6; base.height = 2.2; base.rotSegs = 24; base.heightSegs = 1;
  }
  return base;
}

export function generatePrimitive(type: PrimitiveType, p: PrimitiveParams): PolyMesh {
  switch (type) {
    case 'cube': return createCube(p);
    case 'sphere': return createSphere(p);
    case 'cylinder': return createCylinder(p);
    case 'plane': return createPlane(p);
    case 'cone': return createCone(p);
    case 'torus': return createTorus(p);
    case 'tube': return createTube(p);
    case 'disc': return createDisc(p);
    case 'capsule': return createCapsule(p);
  }
}

function createCube(p: PrimitiveParams): PolyMesh {
  const mesh = new PolyMesh();
  const sx = Math.max(0.01, p.sizeX);
  const sy = Math.max(0.01, p.sizeY);
  const sz = Math.max(0.01, p.sizeZ);
  const nx = Math.max(1, Math.min(32, Math.round(p.segX)));
  const ny = Math.max(1, Math.min(32, Math.round(p.segY)));
  const nz = Math.max(1, Math.min(32, Math.round(p.segZ)));

  const hx = sx / 2, hy = sy / 2, hz = sz / 2;

  if (p.fillet && p.filletRadius > 0.001) {
    const r = Math.min(p.filletRadius, hx * 0.48, hy * 0.48, hz * 0.48);
    const sub = Math.max(1, Math.min(8, Math.round(p.filletSubdiv)));
    // Build subdivided cube grid then project corners to rounded box (super clean all-quad topology!)
    const gx = nx + sub * 2;
    const gy = ny + sub * 2;
    const gz = nz + sub * 2;

    const axisCoords = (half: number, midSegs: number, subCount: number, rad: number): number[] => {
      const inner = half - rad;
      const pts: number[] = [];
      for (let i = 0; i < subCount; i++) {
        const a = (i / subCount) * (Math.PI / 2);
        pts.push(-inner - Math.cos(a) * rad);
      }
      for (let i = 0; i <= midSegs; i++) {
        pts.push(-inner + (i / midSegs) * (inner * 2));
      }
      for (let i = 1; i <= subCount; i++) {
        const a = (i / subCount) * (Math.PI / 2);
        pts.push(inner + Math.sin(a) * rad);
      }
      return pts;
    };

    const xs = axisCoords(hx, nx, sub, r);
    const ys = axisCoords(hy, ny, sub, r);
    const zs = axisCoords(hz, nz, sub, r);
    const innerX = hx - r, innerY = hy - r, innerZ = hz - r;

    const vertCache = new Map<string, number>();
    const getVert = (ix: number, iy: number, iz: number): number => {
      const key = `${ix}_${iy}_${iz}`;
      const existing = vertCache.get(key);
      if (existing !== undefined) return existing;
      const rawX = xs[ix], rawY = ys[iy], rawZ = zs[iz];
      const cx = Math.max(-innerX, Math.min(innerX, rawX));
      const cy = Math.max(-innerY, Math.min(innerY, rawY));
      const cz = Math.max(-innerZ, Math.min(innerZ, rawZ));
      const dx = rawX - cx, dy = rawY - cy, dz = rawZ - cz;
      const dLen = Math.hypot(dx, dy, dz);
      let px = rawX, py = rawY, pz = rawZ;
      if (dLen > 1e-6) {
        const s = r / dLen;
        px = cx + dx * s;
        py = cy + dy * s;
        pz = cz + dz * s;
      }
      const id = mesh.addVertex(px, py, pz);
      vertCache.set(key, id);
      return id;
    };

    const addGridFace = (
      uCount: number,
      vCount: number,
      coordFn: (u: number, v: number) => [number, number, number]
    ) => {
      for (let u = 0; u < uCount; u++) {
        for (let v = 0; v < vCount; v++) {
          const [x0, y0, z0] = coordFn(u, v);
          const [x1, y1, z1] = coordFn(u + 1, v);
          const [x2, y2, z2] = coordFn(u + 1, v + 1);
          const [x3, y3, z3] = coordFn(u, v + 1);
          mesh.addFace(
            [getVert(x0, y0, z0), getVert(x1, y1, z1), getVert(x2, y2, z2), getVert(x3, y3, z3)],
            [
              [u / uCount, v / vCount],
              [(u + 1) / uCount, v / vCount],
              [(u + 1) / uCount, (v + 1) / vCount],
              [u / uCount, (v + 1) / vCount],
            ]
          );
        }
      }
    };

    addGridFace(gx, gy, (u, v) => [u, v, gz]);                 // +Z
    addGridFace(gx, gy, (u, v) => [gx - u, v, 0]);             // -Z
    addGridFace(gz, gy, (u, v) => [gx, v, gz - u]);            // +X
    addGridFace(gz, gy, (u, v) => [0, v, u]);                  // -X
    addGridFace(gx, gz, (u, v) => [u, gy, gz - v]);            // +Y
    addGridFace(gx, gz, (u, v) => [u, 0, v]);                  // -Y
    return mesh;
  }

  // Standard clean shared-vertex subdivided cube
  const vertCache = new Map<string, number>();
  const getV = (ix: number, iy: number, iz: number): number => {
    const key = `${ix}_${iy}_${iz}`;
    const existing = vertCache.get(key);
    if (existing !== undefined) return existing;
    const x = -hx + (ix / nx) * sx;
    const y = -hy + (iy / ny) * sy;
    const z = -hz + (iz / nz) * sz;
    const id = mesh.addVertex(x, y, z);
    vertCache.set(key, id);
    return id;
  };

  const addSide = (
    uSeg: number,
    vSeg: number,
    fn: (u: number, v: number) => [number, number, number]
  ) => {
    for (let u = 0; u < uSeg; u++) {
      for (let v = 0; v < vSeg; v++) {
        const [x0, y0, z0] = fn(u, v);
        const [x1, y1, z1] = fn(u + 1, v);
        const [x2, y2, z2] = fn(u + 1, v + 1);
        const [x3, y3, z3] = fn(u, v + 1);
        mesh.addFace(
          [getV(x0, y0, z0), getV(x1, y1, z1), getV(x2, y2, z2), getV(x3, y3, z3)],
          [
            [u / uSeg, v / vSeg],
            [(u + 1) / uSeg, v / vSeg],
            [(u + 1) / uSeg, (v + 1) / vSeg],
            [u / uSeg, (v + 1) / vSeg],
          ]
        );
      }
    }
  };

  addSide(nx, ny, (u, v) => [u, v, nz]);            // Front +Z
  addSide(nx, ny, (u, v) => [nx - u, v, 0]);        // Back -Z
  addSide(nz, ny, (u, v) => [nx, v, nz - u]);       // Right +X
  addSide(nz, ny, (u, v) => [0, v, u]);             // Left -X
  addSide(nx, nz, (u, v) => [u, ny, nz - v]);       // Top +Y
  addSide(nx, nz, (u, v) => [u, 0, v]);             // Bottom -Y
  return mesh;
}

function createPlane(p: PrimitiveParams): PolyMesh {
  const mesh = new PolyMesh();
  const sx = Math.max(0.01, p.sizeX);
  const sz = Math.max(0.01, p.sizeZ);
  const nx = Math.max(1, Math.min(64, Math.round(p.segX)));
  const nz = Math.max(1, Math.min(64, Math.round(p.segZ)));
  const grid: number[][] = [];
  for (let iz = 0; iz <= nz; iz++) {
    const row: number[] = [];
    for (let ix = 0; ix <= nx; ix++) {
      row.push(mesh.addVertex(-sx / 2 + (ix / nx) * sx, 0, -sz / 2 + (iz / nz) * sz));
    }
    grid.push(row);
  }
  for (let iz = 0; iz < nz; iz++) {
    for (let ix = 0; ix < nx; ix++) {
      mesh.addFace(
        [grid[iz + 1][ix], grid[iz + 1][ix + 1], grid[iz][ix + 1], grid[iz][ix]],
        [
          [ix / nx, 1 - (iz + 1) / nz],
          [(ix + 1) / nx, 1 - (iz + 1) / nz],
          [(ix + 1) / nx, 1 - iz / nz],
          [ix / nx, 1 - iz / nz],
        ]
      );
    }
  }
  return mesh;
}

function createSphere(p: PrimitiveParams): PolyMesh {
  const mesh = new PolyMesh();
  const r = Math.max(0.01, p.radius);
  const segU = Math.max(6, Math.min(64, Math.round(p.rotSegs)));
  const segV = Math.max(4, Math.min(48, Math.round(p.heightSegs || Math.max(8, Math.round(segU * 0.66)))));

  const topPole = mesh.addVertex(0, r, 0);
  const botPole = mesh.addVertex(0, -r, 0);
  const rings: number[][] = [];

  for (let iv = 1; iv < segV; iv++) {
    const phi = (iv / segV) * Math.PI;
    const y = Math.cos(phi) * r;
    const rr = Math.sin(phi) * r;
    const ring: number[] = [];
    for (let iu = 0; iu < segU; iu++) {
      const theta = (iu / segU) * Math.PI * 2;
      ring.push(mesh.addVertex(Math.cos(theta) * rr, y, Math.sin(theta) * rr));
    }
    rings.push(ring);
  }

  // Top cap triangles
  for (let iu = 0; iu < segU; iu++) {
    const next = (iu + 1) % segU;
    mesh.addFace(
      [topPole, rings[0][next], rings[0][iu]],
      [[(iu + 0.5) / segU, 1], [(iu + 1) / segU, 1 - 1 / segV], [iu / segU, 1 - 1 / segV]]
    );
  }
  // Middle quads
  for (let iv = 0; iv < rings.length - 1; iv++) {
    const v0 = 1 - (iv + 1) / segV;
    const v1 = 1 - (iv + 2) / segV;
    for (let iu = 0; iu < segU; iu++) {
      const next = (iu + 1) % segU;
      mesh.addFace(
        [rings[iv][iu], rings[iv][next], rings[iv + 1][next], rings[iv + 1][iu]],
        [[iu / segU, v0], [(iu + 1) / segU, v0], [(iu + 1) / segU, v1], [iu / segU, v1]]
      );
    }
  }
  // Bottom cap triangles
  const last = rings[rings.length - 1];
  for (let iu = 0; iu < segU; iu++) {
    const next = (iu + 1) % segU;
    mesh.addFace(
      [last[iu], last[next], botPole],
      [[iu / segU, 1 / segV], [(iu + 1) / segU, 1 / segV], [(iu + 0.5) / segU, 0]]
    );
  }
  return mesh;
}

function createCylinder(p: PrimitiveParams): PolyMesh {
  const mesh = new PolyMesh();
  const r = Math.max(0.01, p.radius);
  const h = Math.max(0.01, p.height);
  const segR = Math.max(3, Math.min(64, Math.round(p.rotSegs)));
  const segH = Math.max(1, Math.min(32, Math.round(p.heightSegs)));
  const rings: number[][] = [];

  for (let ih = 0; ih <= segH; ih++) {
    const y = -h / 2 + (ih / segH) * h;
    const ring: number[] = [];
    for (let ir = 0; ir < segR; ir++) {
      const a = (ir / segR) * Math.PI * 2;
      ring.push(mesh.addVertex(Math.cos(a) * r, y, Math.sin(a) * r));
    }
    rings.push(ring);
  }

  for (let ih = 0; ih < segH; ih++) {
    const v0 = ih / segH, v1 = (ih + 1) / segH;
    for (let ir = 0; ir < segR; ir++) {
      const next = (ir + 1) % segR;
      mesh.addFace(
        [rings[ih][ir], rings[ih + 1][ir], rings[ih + 1][next], rings[ih][next]],
        [[ir / segR, v0], [ir / segR, v1], [(ir + 1) / segR, v1], [(ir + 1) / segR, v0]]
      );
    }
  }

  if (p.caps) {
    // Clean N-gon caps (just like Cinema 4D default caps so you can immediately Inset/Bevel them!)
    const topRing = [...rings[segH]].reverse();
    const topUVs: Vec2[] = topRing.map((_, i) => {
      const a = (i / segR) * Math.PI * 2;
      return [0.5 + 0.5 * Math.cos(a), 0.5 + 0.5 * Math.sin(a)];
    });
    mesh.addFace(topRing, topUVs);

    const botRing = [...rings[0]];
    const botUVs: Vec2[] = botRing.map((_, i) => {
      const a = (i / segR) * Math.PI * 2;
      return [0.5 + 0.5 * Math.cos(a), 0.5 + 0.5 * Math.sin(a)];
    });
    mesh.addFace(botRing, botUVs);
  }
  return mesh;
}

function createCone(p: PrimitiveParams): PolyMesh {
  const mesh = new PolyMesh();
  const rBot = Math.max(0.01, p.radius);
  const rTop = Math.max(0, p.topRadius);
  const h = Math.max(0.01, p.height);
  const segR = Math.max(3, Math.min(64, Math.round(p.rotSegs)));
  const segH = Math.max(1, Math.min(24, Math.round(p.heightSegs)));

  if (rTop < 1e-4) {
    const rings: number[][] = [];
    for (let ih = 0; ih < segH; ih++) {
      const t = ih / segH;
      const y = -h / 2 + t * h;
      const r = rBot * (1 - t);
      const ring: number[] = [];
      for (let ir = 0; ir < segR; ir++) {
        const a = (ir / segR) * Math.PI * 2;
        ring.push(mesh.addVertex(Math.cos(a) * r, y, Math.sin(a) * r));
      }
      rings.push(ring);
    }
    const apex = mesh.addVertex(0, h / 2, 0);
    for (let ih = 0; ih < segH - 1; ih++) {
      for (let ir = 0; ir < segR; ir++) {
        const next = (ir + 1) % segR;
        mesh.addFace([rings[ih][ir], rings[ih + 1][ir], rings[ih + 1][next], rings[ih][next]]);
      }
    }
    const topRing = rings[rings.length - 1];
    for (let ir = 0; ir < segR; ir++) {
      const next = (ir + 1) % segR;
      mesh.addFace([topRing[ir], apex, topRing[next]]);
    }
    if (p.caps) mesh.addFace([...rings[0]]);
    return mesh;
  }

  const rings: number[][] = [];
  for (let ih = 0; ih <= segH; ih++) {
    const t = ih / segH;
    const y = -h / 2 + t * h;
    const r = rBot + (rTop - rBot) * t;
    const ring: number[] = [];
    for (let ir = 0; ir < segR; ir++) {
      const a = (ir / segR) * Math.PI * 2;
      ring.push(mesh.addVertex(Math.cos(a) * r, y, Math.sin(a) * r));
    }
    rings.push(ring);
  }
  for (let ih = 0; ih < segH; ih++) {
    for (let ir = 0; ir < segR; ir++) {
      const next = (ir + 1) % segR;
      mesh.addFace([rings[ih][ir], rings[ih + 1][ir], rings[ih + 1][next], rings[ih][next]]);
    }
  }
  if (p.caps) {
    mesh.addFace([...rings[segH]].reverse());
    mesh.addFace([...rings[0]]);
  }
  return mesh;
}

function createTorus(p: PrimitiveParams): PolyMesh {
  const mesh = new PolyMesh();
  const R = Math.max(0.05, p.ringRadius);
  const r = Math.max(0.01, p.pipeRadius);
  const segR = Math.max(6, Math.min(64, Math.round(p.ringSegs)));
  const segP = Math.max(4, Math.min(48, Math.round(p.pipeSegs)));
  const grid: number[][] = [];

  for (let i = 0; i < segR; i++) {
    const u = (i / segR) * Math.PI * 2;
    const cu = Math.cos(u), su = Math.sin(u);
    const ring: number[] = [];
    for (let j = 0; j < segP; j++) {
      const v = (j / segP) * Math.PI * 2;
      const cv = Math.cos(v), sv = Math.sin(v);
      ring.push(mesh.addVertex((R + r * cv) * cu, r * sv, (R + r * cv) * su));
    }
    grid.push(ring);
  }

  for (let i = 0; i < segR; i++) {
    const ni = (i + 1) % segR;
    for (let j = 0; j < segP; j++) {
      const nj = (j + 1) % segP;
      mesh.addFace(
        [grid[i][j], grid[i][nj], grid[ni][nj], grid[ni][j]],
        [
          [i / segR, j / segP],
          [i / segR, (j + 1) / segP],
          [(i + 1) / segR, (j + 1) / segP],
          [(i + 1) / segR, j / segP],
        ]
      );
    }
  }
  return mesh;
}

function createTube(p: PrimitiveParams): PolyMesh {
  const mesh = new PolyMesh();
  const rOut = Math.max(0.02, p.radius);
  const rIn = Math.max(0.01, Math.min(rOut * 0.95, p.innerRadius));
  const h = Math.max(0.01, p.height);
  const segR = Math.max(4, Math.min(64, Math.round(p.rotSegs)));
  const segH = Math.max(1, Math.min(24, Math.round(p.heightSegs)));

  const outRings: number[][] = [];
  const inRings: number[][] = [];
  for (let ih = 0; ih <= segH; ih++) {
    const y = -h / 2 + (ih / segH) * h;
    const oRing: number[] = [], iRing: number[] = [];
    for (let ir = 0; ir < segR; ir++) {
      const a = (ir / segR) * Math.PI * 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      oRing.push(mesh.addVertex(ca * rOut, y, sa * rOut));
      iRing.push(mesh.addVertex(ca * rIn, y, sa * rIn));
    }
    outRings.push(oRing);
    inRings.push(iRing);
  }

  for (let ih = 0; ih < segH; ih++) {
    for (let ir = 0; ir < segR; ir++) {
      const nr = (ir + 1) % segR;
      // Outer wall
      mesh.addFace([outRings[ih][ir], outRings[ih + 1][ir], outRings[ih + 1][nr], outRings[ih][nr]]);
      // Inner wall (reversed)
      mesh.addFace([inRings[ih][nr], inRings[ih + 1][nr], inRings[ih + 1][ir], inRings[ih][ir]]);
    }
  }
  // Top & Bottom rings
  for (let ir = 0; ir < segR; ir++) {
    const nr = (ir + 1) % segR;
    mesh.addFace([outRings[segH][ir], inRings[segH][ir], inRings[segH][nr], outRings[segH][nr]]);
    mesh.addFace([outRings[0][nr], inRings[0][nr], inRings[0][ir], outRings[0][ir]]);
  }
  return mesh;
}

function createDisc(p: PrimitiveParams): PolyMesh {
  const mesh = new PolyMesh();
  const rOut = Math.max(0.05, p.radius);
  const rIn = Math.max(0, Math.min(rOut * 0.95, p.innerRadius));
  const segR = Math.max(3, Math.min(64, Math.round(p.rotSegs)));
  if (rIn < 1e-4) {
    const ring: number[] = [];
    const uvs: Vec2[] = [];
    for (let ir = 0; ir < segR; ir++) {
      const a = (ir / segR) * Math.PI * 2;
      ring.push(mesh.addVertex(Math.cos(a) * rOut, 0, Math.sin(a) * rOut));
      uvs.push([0.5 + 0.5 * Math.cos(a), 0.5 + 0.5 * Math.sin(a)]);
    }
    mesh.addFace(ring.reverse(), uvs.reverse());
  } else {
    const outer: number[] = [], inner: number[] = [];
    for (let ir = 0; ir < segR; ir++) {
      const a = (ir / segR) * Math.PI * 2;
      outer.push(mesh.addVertex(Math.cos(a) * rOut, 0, Math.sin(a) * rOut));
      inner.push(mesh.addVertex(Math.cos(a) * rIn, 0, Math.sin(a) * rIn));
    }
    for (let ir = 0; ir < segR; ir++) {
      const nr = (ir + 1) % segR;
      mesh.addFace([outer[ir], inner[ir], inner[nr], outer[nr]]);
    }
  }
  return mesh;
}

function createCapsule(p: PrimitiveParams): PolyMesh {
  const mesh = new PolyMesh();
  const r = Math.max(0.05, p.radius);
  const cylH = Math.max(0.01, p.height - r * 2);
  const segR = Math.max(6, Math.min(48, Math.round(p.rotSegs)));
  const hemiSegs = 6;
  const rings: number[][] = [];

  const topPole = mesh.addVertex(0, cylH / 2 + r, 0);
  const botPole = mesh.addVertex(0, -cylH / 2 - r, 0);

  // Top hemisphere rings
  for (let i = 1; i <= hemiSegs; i++) {
    const phi = (i / hemiSegs) * (Math.PI / 2);
    const y = cylH / 2 + Math.cos(phi) * r;
    const rr = Math.sin(phi) * r;
    const ring: number[] = [];
    for (let ir = 0; ir < segR; ir++) {
      const a = (ir / segR) * Math.PI * 2;
      ring.push(mesh.addVertex(Math.cos(a) * rr, y, Math.sin(a) * rr));
    }
    rings.push(ring);
  }
  // Bottom hemisphere rings
  for (let i = 0; i < hemiSegs; i++) {
    const phi = (i / hemiSegs) * (Math.PI / 2);
    const y = -cylH / 2 - Math.sin(phi) * r;
    const rr = Math.cos(phi) * r;
    const ring: number[] = [];
    for (let ir = 0; ir < segR; ir++) {
      const a = (ir / segR) * Math.PI * 2;
      ring.push(mesh.addVertex(Math.cos(a) * rr, y, Math.sin(a) * rr));
    }
    rings.push(ring);
  }

  for (let ir = 0; ir < segR; ir++) {
    const nr = (ir + 1) % segR;
    mesh.addFace([topPole, rings[0][nr], rings[0][ir]]);
  }
  for (let k = 0; k < rings.length - 1; k++) {
    for (let ir = 0; ir < segR; ir++) {
      const nr = (ir + 1) % segR;
      mesh.addFace([rings[k][ir], rings[k][nr], rings[k + 1][nr], rings[k + 1][ir]]);
    }
  }
  const last = rings[rings.length - 1];
  for (let ir = 0; ir < segR; ir++) {
    const nr = (ir + 1) % segR;
    mesh.addFace([last[ir], last[nr], botPole]);
  }
  return mesh;
}

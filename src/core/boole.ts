import { Vec2, Vec3, v3Add, v3Copy, v3Cross, v3Dot, v3Lerp, v3Norm, v3Sub } from './math';
import { PolyMesh } from './polymesh';

export type BooleOperation = 'subtract' | 'union' | 'intersect' | 'without';

const EPS = 1e-5;
const COPLANAR = 0;
const FRONT = 1;
const BACK = 2;
const SPANNING = 3;

interface CSGVert {
  pos: Vec3;
  uv: Vec2;
}

interface CSGPlane {
  normal: Vec3;
  w: number;
}

interface CSGPoly {
  verts: CSGVert[];
  plane: CSGPlane;
  matIndex: number;
}

function makePlane(a: Vec3, b: Vec3, c: Vec3): CSGPlane | null {
  const n = v3Cross(v3Sub(b, a), v3Sub(c, a));
  const l = Math.hypot(n[0], n[1], n[2]);
  if (l < 1e-8) return null;
  const normal: Vec3 = [n[0] / l, n[1] / l, n[2] / l];
  return { normal, w: v3Dot(normal, a) };
}

function flipPlane(p: CSGPlane): CSGPlane {
  return { normal: [-p.normal[0], -p.normal[1], -p.normal[2]], w: -p.w };
}

function flipPoly(p: CSGPoly): CSGPoly {
  return {
    verts: [...p.verts].reverse(),
    plane: flipPlane(p.plane),
    matIndex: p.matIndex,
  };
}

function splitPolygon(
  plane: CSGPlane,
  poly: CSGPoly,
  coplanarFront: CSGPoly[],
  coplanarBack: CSGPoly[],
  front: CSGPoly[],
  back: CSGPoly[]
): void {
  let polyType = 0;
  const types: number[] = [];
  for (let i = 0; i < poly.verts.length; i++) {
    const t = v3Dot(plane.normal, poly.verts[i].pos) - plane.w;
    const type = t < -EPS ? BACK : t > EPS ? FRONT : COPLANAR;
    polyType |= type;
    types.push(type);
  }

  switch (polyType) {
    case COPLANAR:
      if (v3Dot(plane.normal, poly.plane.normal) > 0) coplanarFront.push(poly);
      else coplanarBack.push(poly);
      break;
    case FRONT:
      front.push(poly);
      break;
    case BACK:
      back.push(poly);
      break;
    case SPANNING: {
      const f: CSGVert[] = [];
      const b: CSGVert[] = [];
      const n = poly.verts.length;
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        const ti = types[i], tj = types[j];
        const vi = poly.verts[i], vj = poly.verts[j];
        if (ti !== BACK) f.push(vi);
        if (ti !== FRONT) b.push(vi);
        if ((ti | tj) === SPANNING) {
          const denom = v3Dot(plane.normal, v3Sub(vj.pos, vi.pos));
          const t = Math.abs(denom) > 1e-10 ? (plane.w - v3Dot(plane.normal, vi.pos)) / denom : 0.5;
          const clamped = Math.max(0, Math.min(1, t));
          const mid: CSGVert = {
            pos: v3Lerp(vi.pos, vj.pos, clamped),
            uv: [
              vi.uv[0] + (vj.uv[0] - vi.uv[0]) * clamped,
              vi.uv[1] + (vj.uv[1] - vi.uv[1]) * clamped,
            ],
          };
          f.push(mid);
          b.push(mid);
        }
      }
      if (f.length >= 3) front.push({ verts: f, plane: poly.plane, matIndex: poly.matIndex });
      if (b.length >= 3) back.push({ verts: b, plane: poly.plane, matIndex: poly.matIndex });
      break;
    }
  }
}

class BSPNode {
  plane: CSGPlane | null = null;
  front: BSPNode | null = null;
  back: BSPNode | null = null;
  polygons: CSGPoly[] = [];

  constructor(polygons?: CSGPoly[]) {
    if (polygons && polygons.length > 0) this.build(polygons);
  }

  clone(): BSPNode {
    const n = new BSPNode();
    n.plane = this.plane ? { normal: v3Copy(this.plane.normal), w: this.plane.w } : null;
    n.polygons = this.polygons.map(p => ({
      verts: p.verts.map(v => ({ pos: v3Copy(v.pos), uv: [v.uv[0], v.uv[1]] as Vec2 })),
      plane: { normal: v3Copy(p.plane.normal), w: p.plane.w },
      matIndex: p.matIndex,
    }));
    n.front = this.front ? this.front.clone() : null;
    n.back = this.back ? this.back.clone() : null;
    return n;
  }

  invert(): void {
    for (let i = 0; i < this.polygons.length; i++) {
      this.polygons[i] = flipPoly(this.polygons[i]);
    }
    if (this.plane) this.plane = flipPlane(this.plane);
    if (this.front) this.front.invert();
    if (this.back) this.back.invert();
    const tmp = this.front;
    this.front = this.back;
    this.back = tmp;
  }

  clipPolygons(polys: CSGPoly[]): CSGPoly[] {
    if (!this.plane) return [...polys];
    let front: CSGPoly[] = [];
    let back: CSGPoly[] = [];
    for (let i = 0; i < polys.length; i++) {
      splitPolygon(this.plane, polys[i], front, back, front, back);
    }
    if (this.front) front = this.front.clipPolygons(front);
    back = this.back ? this.back.clipPolygons(back) : [];
    return front.concat(back);
  }

  clipTo(bsp: BSPNode): void {
    this.polygons = bsp.clipPolygons(this.polygons);
    if (this.front) this.front.clipTo(bsp);
    if (this.back) this.back.clipTo(bsp);
  }

  allPolygons(): CSGPoly[] {
    let list = [...this.polygons];
    if (this.front) list = list.concat(this.front.allPolygons());
    if (this.back) list = list.concat(this.back.allPolygons());
    return list;
  }

  build(polygons: CSGPoly[], depth = 0): void {
    if (polygons.length === 0) return;
    if (!this.plane) {
      // Pick median-like pivot to avoid worst-case unbalanced trees on sorted meshes
      const pivot = polygons[Math.floor(polygons.length / 2)];
      this.plane = { normal: v3Copy(pivot.plane.normal), w: pivot.plane.w };
    }
    if (depth > 80) {
      this.polygons.push(...polygons);
      return;
    }
    const front: CSGPoly[] = [];
    const back: CSGPoly[] = [];
    for (let i = 0; i < polygons.length; i++) {
      splitPolygon(this.plane, polygons[i], this.polygons, this.polygons, front, back);
    }
    if (front.length > 0) {
      if (!this.front) this.front = new BSPNode();
      this.front.build(front, depth + 1);
    }
    if (back.length > 0) {
      if (!this.back) this.back = new BSPNode();
      this.back.build(back, depth + 1);
    }
  }
}

function polyMeshToCSGPolys(mesh: PolyMesh, matOffset = 0): CSGPoly[] {
  const rd = mesh.buildRenderData(0, { projection: 'uvw', tileU: 1, tileV: 1, offsetU: 0, offsetV: 0 });
  const out: CSGPoly[] = [];
  // Triangulated polygons guarantee strict convexity & planarity for rock-solid BSP splitting!
  const pos = rd.positions;
  const uvs = rd.uvs;
  const fids = rd.faceIds;

  for (let i = 0; i < pos.length; i += 9) {
    const vIdx = i / 3;
    const p0: Vec3 = [pos[i], pos[i + 1], pos[i + 2]];
    const p1: Vec3 = [pos[i + 3], pos[i + 4], pos[i + 5]];
    const p2: Vec3 = [pos[i + 6], pos[i + 7], pos[i + 8]];
    const plane = makePlane(p0, p1, p2);
    if (!plane) continue;
    const f = mesh.getFace(fids[vIdx]);
    const matIndex = (f?.matIndex ?? 0) + matOffset;
    out.push({
      verts: [
        { pos: p0, uv: [uvs[vIdx * 2], uvs[vIdx * 2 + 1]] },
        { pos: p1, uv: [uvs[(vIdx + 1) * 2], uvs[(vIdx + 1) * 2 + 1]] },
        { pos: p2, uv: [uvs[(vIdx + 2) * 2], uvs[(vIdx + 2) * 2 + 1]] },
      ],
      plane,
      matIndex,
    });
  }
  return out;
}

function csgPolysToPolyMesh(polys: CSGPoly[], weldTol = 1e-4): PolyMesh {
  const mesh = new PolyMesh();
  const invTol = 1 / Math.max(1e-6, weldTol);
  const vertHash = new Map<string, number>();

  const getOrAddVert = (p: Vec3): number => {
    const key = `${Math.round(p[0] * invTol)}_${Math.round(p[1] * invTol)}_${Math.round(p[2] * invTol)}`;
    const existing = vertHash.get(key);
    if (existing !== undefined) return existing;
    const id = mesh.addVertex(p[0], p[1], p[2]);
    vertHash.set(key, id);
    return id;
  };

  for (const poly of polys) {
    const ids: number[] = [];
    const uvs: Vec2[] = [];
    for (const v of poly.verts) {
      const id = getOrAddVert(v.pos);
      if (ids.length === 0 || ids[ids.length - 1] !== id) {
        ids.push(id);
        uvs.push([v.uv[0], v.uv[1]]);
      }
    }
    if (ids.length > 1 && ids[0] === ids[ids.length - 1]) {
      ids.pop();
      uvs.pop();
    }
    if (new Set(ids).size >= 3) {
      mesh.addFace(ids, uvs, poly.matIndex);
    }
  }
  mesh.markDirty();
  return mesh;
}

/**
 * Cinema 4D Boole Generator (A subtract B, A union B, A intersect B, A without B).
 */
export function applyBoole(meshA: PolyMesh, meshB: PolyMesh, op: BooleOperation): PolyMesh {
  const polysA = polyMeshToCSGPolys(meshA, 0);
  const polysB = polyMeshToCSGPolys(meshB, 0);
  if (polysA.length === 0) return op === 'union' ? meshB.clone() : new PolyMesh();
  if (polysB.length === 0) return (op === 'subtract' || op === 'union' || op === 'without') ? meshA.clone() : new PolyMesh();

  const a = new BSPNode(polysA);
  const b = new BSPNode(polysB);

  if (op === 'union') {
    a.clipTo(b);
    b.clipTo(a);
    b.invert();
    b.clipTo(a);
    b.invert();
    a.build(b.allPolygons());
    return csgPolysToPolyMesh(a.allPolygons());
  }

  if (op === 'subtract') {
    a.invert();
    a.clipTo(b);
    b.clipTo(a);
    b.invert();
    b.clipTo(a);
    b.invert();
    a.build(b.allPolygons());
    a.invert();
    return csgPolysToPolyMesh(a.allPolygons());
  }

  if (op === 'intersect') {
    a.invert();
    b.clipTo(a);
    b.invert();
    a.clipTo(b);
    b.clipTo(a);
    a.build(b.allPolygons());
    a.invert();
    return csgPolysToPolyMesh(a.allPolygons());
  }

  // 'without' (C4D "A without B": removes portion of A inside B without capping with B's interior shell!)
  a.invert();
  a.clipTo(b);
  a.invert();
  return csgPolysToPolyMesh(a.allPolygons());
}

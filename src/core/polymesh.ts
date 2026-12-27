import {
  Vec2,
  Vec3,
  AABB,
  emptyAABB,
  expandAABB,
  v3,
  v3Add,
  v3Copy,
  v3Cross,
  v3Dot,
  v3Len,
  v3Norm,
  v3Scale,
  v3Sub,
  DEG2RAD,
} from './math';

export type ComponentMode = 'model' | 'point' | 'edge' | 'polygon';
export type UVProjection = 'uvw' | 'cubic' | 'spherical' | 'cylindrical' | 'flat';

export interface PolyVertex {
  id: number;
  pos: Vec3;
}

export interface PolyFace {
  id: number;
  verts: number[];
  uvs: Vec2[];
  matIndex: number;
}

export interface PolyEdge {
  key: string;
  a: number;
  b: number;
  faces: number[];
}

export interface SelectionTag {
  id: string;
  name: string;
  type: 'point' | 'edge' | 'polygon';
  items: string[];
}

export interface UVSettings {
  projection: UVProjection;
  tileU: number;
  tileV: number;
  offsetU: number;
  offsetV: number;
}

export interface MeshRenderGroup {
  matIndex: number;
  startIndex: number;
  count: number;
}

export interface MeshRenderData {
  positions: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  faceIds: Int32Array;        // per-vertex face id
  triToFaceId: Int32Array;    // per-triangle face id
  triPositions: Float32Array; // triangle vertices for fast raycasting
  groups: MeshRenderGroup[];
  wirePositions: Float32Array;
  wireEdgeKeys: string[];
  selFacePositions: Float32Array;
  selEdgePositions: Float32Array;
  pointPositions: Float32Array;
  pointIds: Int32Array;
  selPointPositions: Float32Array;
}

export function edgeKey(a: number, b: number): string {
  return a < b ? `${a}_${b}` : `${b}_${a}`;
}

export function parseEdgeKey(key: string): [number, number] {
  const i = key.indexOf('_');
  return [Number(key.slice(0, i)), Number(key.slice(i + 1))];
}

export interface SerializedPolyMesh {
  nextVertId: number;
  nextFaceId: number;
  vertices: { id: number; pos: Vec3 }[];
  faces: { id: number; verts: number[]; uvs: Vec2[]; matIndex: number }[];
  creasedEdges: string[];
  selectionTags: SelectionTag[];
}

export class PolyMesh {
  nextVertId = 1;
  nextFaceId = 1;
  vertices: PolyVertex[] = [];
  faces: PolyFace[] = [];

  selectedVerts = new Set<number>();
  selectedEdges = new Set<string>();
  selectedFaces = new Set<number>();
  creasedEdges = new Set<string>();
  selectionTags: SelectionTag[] = [];

  private _dirtyTopo = true;
  private _vertMap = new Map<number, PolyVertex>();
  private _faceMap = new Map<number, PolyFace>();
  private _edges = new Map<string, PolyEdge>();
  private _vertToFaces = new Map<number, Set<number>>();
  private _vertToEdges = new Map<number, Set<string>>();

  version = 0;

  markDirty(): void {
    this._dirtyTopo = true;
    this.version++;
  }

  addVertex(x: number, y: number, z: number): number {
    const id = this.nextVertId++;
    this.vertices.push({ id, pos: [x, y, z] });
    this._dirtyTopo = true;
    this.version++;
    return id;
  }

  addFace(verts: number[], uvs?: Vec2[], matIndex = 0): number {
    if (verts.length < 3) return -1;
    const id = this.nextFaceId++;
    const cleanUvs: Vec2[] = uvs && uvs.length === verts.length
      ? uvs.map(u => [u[0], u[1]])
      : this.defaultFaceUVs(verts.length);
    this.faces.push({ id, verts: [...verts], uvs: cleanUvs, matIndex });
    this._dirtyTopo = true;
    this.version++;
    return id;
  }

  private defaultFaceUVs(n: number): Vec2[] {
    if (n === 4) return [[0, 0], [1, 0], [1, 1], [0, 1]];
    if (n === 3) return [[0, 0], [1, 0], [0.5, 1]];
    const out: Vec2[] = [];
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2;
      out.push([0.5 + 0.5 * Math.cos(a), 0.5 + 0.5 * Math.sin(a)]);
    }
    return out;
  }

  ensureTopo(): void {
    if (!this._dirtyTopo) return;
    this._vertMap.clear();
    this._faceMap.clear();
    this._edges.clear();
    this._vertToFaces.clear();
    this._vertToEdges.clear();

    for (const v of this.vertices) {
      this._vertMap.set(v.id, v);
      this._vertToFaces.set(v.id, new Set());
      this._vertToEdges.set(v.id, new Set());
    }

    for (const f of this.faces) {
      this._faceMap.set(f.id, f);
      const n = f.verts.length;
      for (let i = 0; i < n; i++) {
        const a = f.verts[i];
        const b = f.verts[(i + 1) % n];
        this._vertToFaces.get(a)?.add(f.id);
        const k = edgeKey(a, b);
        let e = this._edges.get(k);
        if (!e) {
          e = { key: k, a: Math.min(a, b), b: Math.max(a, b), faces: [] };
          this._edges.set(k, e);
        }
        if (!e.faces.includes(f.id)) e.faces.push(f.id);
        this._vertToEdges.get(a)?.add(k);
        this._vertToEdges.get(b)?.add(k);
      }
    }
    this._dirtyTopo = false;
  }

  getVertex(id: number): PolyVertex | undefined {
    this.ensureTopo();
    return this._vertMap.get(id);
  }

  getFace(id: number): PolyFace | undefined {
    this.ensureTopo();
    return this._faceMap.get(id);
  }

  getEdges(): Map<string, PolyEdge> {
    this.ensureTopo();
    return this._edges;
  }

  getEdge(key: string): PolyEdge | undefined {
    this.ensureTopo();
    return this._edges.get(key);
  }

  getVertFaces(vid: number): Set<number> {
    this.ensureTopo();
    return this._vertToFaces.get(vid) ?? new Set();
  }

  getVertEdges(vid: number): Set<string> {
    this.ensureTopo();
    return this._vertToEdges.get(vid) ?? new Set();
  }

  computeFaceNormal(face: PolyFace): Vec3 {
    this.ensureTopo();
    let nx = 0, ny = 0, nz = 0;
    const n = face.verts.length;
    for (let i = 0; i < n; i++) {
      const a = this._vertMap.get(face.verts[i])?.pos;
      const b = this._vertMap.get(face.verts[(i + 1) % n])?.pos;
      if (!a || !b) continue;
      // Newell's method for robust N-gon normals
      nx += (a[1] - b[1]) * (a[2] + b[2]);
      ny += (a[2] - b[2]) * (a[0] + b[0]);
      nz += (a[0] - b[0]) * (a[1] + b[1]);
    }
    return v3Norm([nx, ny, nz]);
  }

  computeFaceCenter(face: PolyFace): Vec3 {
    this.ensureTopo();
    let x = 0, y = 0, z = 0, c = 0;
    for (const vid of face.verts) {
      const v = this._vertMap.get(vid);
      if (v) { x += v.pos[0]; y += v.pos[1]; z += v.pos[2]; c++; }
    }
    return c > 0 ? [x / c, y / c, z / c] : [0, 0, 0];
  }

  computeBounds(): AABB {
    const box = emptyAABB();
    for (const v of this.vertices) expandAABB(box, v.pos);
    if (this.vertices.length === 0) {
      box.min = [-1, -1, -1];
      box.max = [1, 1, 1];
    }
    return box;
  }

  /** Returns the active selection vertex IDs for any component mode */
  getSelectedVertexIds(mode: ComponentMode): Set<number> {
    this.ensureTopo();
    const out = new Set<number>();
    if (mode === 'point') {
      for (const id of this.selectedVerts) if (this._vertMap.has(id)) out.add(id);
    } else if (mode === 'edge') {
      for (const k of this.selectedEdges) {
        const e = this._edges.get(k);
        if (e) { out.add(e.a); out.add(e.b); }
      }
    } else if (mode === 'polygon') {
      for (const fid of this.selectedFaces) {
        const f = this._faceMap.get(fid);
        if (f) for (const vid of f.verts) out.add(vid);
      }
    }
    return out;
  }

  getSelectionCenter(mode: ComponentMode): Vec3 | null {
    const vids = this.getSelectedVertexIds(mode);
    if (vids.size === 0) return null;
    let x = 0, y = 0, z = 0;
    for (const vid of vids) {
      const v = this.getVertex(vid);
      if (v) { x += v.pos[0]; y += v.pos[1]; z += v.pos[2]; }
    }
    return [x / vids.size, y / vids.size, z / vids.size];
  }

  cleanupOrphanVerts(): void {
    const used = new Set<number>();
    for (const f of this.faces) {
      for (const vid of f.verts) used.add(vid);
    }
    this.vertices = this.vertices.filter(v => used.has(v.id));
    for (const id of Array.from(this.selectedVerts)) {
      if (!used.has(id)) this.selectedVerts.delete(id);
    }
    this.markDirty();
    this.pruneSelections();
  }

  pruneSelections(): void {
    this.ensureTopo();
    for (const id of Array.from(this.selectedVerts)) {
      if (!this._vertMap.has(id)) this.selectedVerts.delete(id);
    }
    for (const k of Array.from(this.selectedEdges)) {
      if (!this._edges.has(k)) this.selectedEdges.delete(k);
    }
    for (const id of Array.from(this.selectedFaces)) {
      if (!this._faceMap.has(id)) this.selectedFaces.delete(id);
    }
    for (const k of Array.from(this.creasedEdges)) {
      if (!this._edges.has(k)) this.creasedEdges.delete(k);
    }
  }

  // ---- C4D Topology Selection Traversal ----

  /** Cinema 4D Loop Selection (U~L) for Edges */
  getEdgeLoop(startKey: string): string[] {
    this.ensureTopo();
    const startEdge = this._edges.get(startKey);
    if (!startEdge) return [];
    const visited = new Set<string>([startKey]);

    const walk = (currKey: string, tipVert: number) => {
      let curK = currKey;
      let curV = tipVert;
      for (let step = 0; step < 2000; step++) {
        const incEdges = Array.from(this._vertToEdges.get(curV) ?? []);
        // Standard quad-grid pole (valence 4) or boundary valence 3
        if (incEdges.length !== 4 && incEdges.length !== 3) break;
        const curE = this._edges.get(curK);
        if (!curE) break;
        const curFaces = new Set(curE.faces);
        // Find edge at curV that shares NO face with curK
        let nextKey: string | null = null;
        if (incEdges.length === 4) {
          for (const candidate of incEdges) {
            if (candidate === curK) continue;
            const ce = this._edges.get(candidate);
            if (!ce) continue;
            if (!ce.faces.some(fid => curFaces.has(fid))) {
              nextKey = candidate;
              break;
            }
          }
        } else if (incEdges.length === 3 && curE.faces.length === 1) {
          // Boundary edge continuation
          for (const candidate of incEdges) {
            if (candidate === curK) continue;
            const ce = this._edges.get(candidate);
            if (ce && ce.faces.length === 1 && !ce.faces.some(fid => curFaces.has(fid))) {
              nextKey = candidate;
              break;
            }
          }
        }
        if (!nextKey || visited.has(nextKey)) break;
        visited.add(nextKey);
        const ne = this._edges.get(nextKey)!;
        curK = nextKey;
        curV = ne.a === curV ? ne.b : ne.a;
      }
    };

    walk(startKey, startEdge.a);
    walk(startKey, startEdge.b);
    return Array.from(visited);
  }

  /** Cinema 4D Ring Selection (U~B) for Edges */
  getEdgeRing(startKey: string): string[] {
    this.ensureTopo();
    const startEdge = this._edges.get(startKey);
    if (!startEdge) return [];
    const visited = new Set<string>([startKey]);
    const queue: string[] = [startKey];

    while (queue.length > 0) {
      const k = queue.shift()!;
      const e = this._edges.get(k);
      if (!e) continue;
      for (const fid of e.faces) {
        const f = this._faceMap.get(fid);
        if (!f || f.verts.length !== 4) continue;
        // Find index of edge (a,b) in quad
        let idx = -1;
        for (let i = 0; i < 4; i++) {
          const va = f.verts[i], vb = f.verts[(i + 1) % 4];
          if (edgeKey(va, vb) === k) { idx = i; break; }
        }
        if (idx === -1) continue;
        const oppIdx = (idx + 2) % 4;
        const oppKey = edgeKey(f.verts[oppIdx], f.verts[(oppIdx + 1) % 4]);
        if (!visited.has(oppKey)) {
          visited.add(oppKey);
          queue.push(oppKey);
        }
      }
    }
    return Array.from(visited);
  }

  /** Cinema 4D Polygon Loop Selection (U~L in Polygon Mode) */
  getPolygonLoop(faceId: number, crossedEdgeKey: string): number[] {
    this.ensureTopo();
    const ringEdges = this.getEdgeRing(crossedEdgeKey);
    const faceSet = new Set<number>([faceId]);
    for (const ek of ringEdges) {
      const e = this._edges.get(ek);
      if (!e) continue;
      for (const fid of e.faces) {
        const f = this._faceMap.get(fid);
        if (f && f.verts.length === 4) faceSet.add(fid);
      }
    }
    return Array.from(faceSet);
  }

  getConnectedFaces(seedFaceId: number): number[] {
    this.ensureTopo();
    const visited = new Set<number>([seedFaceId]);
    const queue = [seedFaceId];
    while (queue.length > 0) {
      const fid = queue.shift()!;
      const f = this._faceMap.get(fid);
      if (!f) continue;
      for (let i = 0; i < f.verts.length; i++) {
        const k = edgeKey(f.verts[i], f.verts[(i + 1) % f.verts.length]);
        const e = this._edges.get(k);
        if (!e) continue;
        for (const nf of e.faces) {
          if (!visited.has(nf)) { visited.add(nf); queue.push(nf); }
        }
      }
    }
    return Array.from(visited);
  }

  growSelection(mode: ComponentMode): void {
    this.ensureTopo();
    if (mode === 'point') {
      const add = new Set<number>();
      for (const vid of this.selectedVerts) {
        for (const ek of this.getVertEdges(vid)) {
          const e = this._edges.get(ek);
          if (e) { add.add(e.a); add.add(e.b); }
        }
      }
      add.forEach(v => this.selectedVerts.add(v));
    } else if (mode === 'edge') {
      const add = new Set<string>();
      for (const ek of this.selectedEdges) {
        const e = this._edges.get(ek);
        if (!e) continue;
        for (const k2 of this.getVertEdges(e.a)) add.add(k2);
        for (const k2 of this.getVertEdges(e.b)) add.add(k2);
      }
      add.forEach(k => this.selectedEdges.add(k));
    } else if (mode === 'polygon') {
      const add = new Set<number>();
      for (const fid of this.selectedFaces) {
        const f = this._faceMap.get(fid);
        if (!f) continue;
        for (const vid of f.verts) {
          for (const nf of this.getVertFaces(vid)) add.add(nf);
        }
      }
      add.forEach(f => this.selectedFaces.add(f));
    }
    this.version++;
  }

  shrinkSelection(mode: ComponentMode): void {
    this.ensureTopo();
    if (mode === 'point') {
      const rem = new Set<number>();
      for (const vid of this.selectedVerts) {
        for (const ek of this.getVertEdges(vid)) {
          const e = this._edges.get(ek);
          if (e && (!this.selectedVerts.has(e.a) || !this.selectedVerts.has(e.b))) {
            rem.add(vid);
            break;
          }
        }
      }
      rem.forEach(v => this.selectedVerts.delete(v));
    } else if (mode === 'edge') {
      const rem = new Set<string>();
      for (const ek of this.selectedEdges) {
        const e = this._edges.get(ek);
        if (!e) continue;
        let boundary = false;
        for (const k2 of [...this.getVertEdges(e.a), ...this.getVertEdges(e.b)]) {
          if (!this.selectedEdges.has(k2)) { boundary = true; break; }
        }
        if (boundary) rem.add(ek);
      }
      rem.forEach(k => this.selectedEdges.delete(k));
    } else if (mode === 'polygon') {
      const rem = new Set<number>();
      for (const fid of this.selectedFaces) {
        const f = this._faceMap.get(fid);
        if (!f) continue;
        let boundary = false;
        for (const vid of f.verts) {
          for (const nf of this.getVertFaces(vid)) {
            if (!this.selectedFaces.has(nf)) { boundary = true; break; }
          }
          if (boundary) break;
        }
        if (boundary) rem.add(fid);
      }
      rem.forEach(f => this.selectedFaces.delete(f));
    }
    this.version++;
  }

  invertSelection(mode: ComponentMode): void {
    this.ensureTopo();
    if (mode === 'point') {
      const next = new Set<number>();
      for (const v of this.vertices) if (!this.selectedVerts.has(v.id)) next.add(v.id);
      this.selectedVerts = next;
    } else if (mode === 'edge') {
      const next = new Set<string>();
      for (const k of this._edges.keys()) if (!this.selectedEdges.has(k)) next.add(k);
      this.selectedEdges = next;
    } else if (mode === 'polygon') {
      const next = new Set<number>();
      for (const f of this.faces) if (!this.selectedFaces.has(f.id)) next.add(f.id);
      this.selectedFaces = next;
    }
    this.version++;
  }

  selectAll(mode: ComponentMode): void {
    this.ensureTopo();
    if (mode === 'point') {
      this.selectedVerts = new Set(this.vertices.map(v => v.id));
    } else if (mode === 'edge') {
      this.selectedEdges = new Set(this._edges.keys());
    } else if (mode === 'polygon') {
      this.selectedFaces = new Set(this.faces.map(f => f.id));
    }
    this.version++;
  }

  deselectAll(mode?: ComponentMode): void {
    if (!mode || mode === 'point') this.selectedVerts.clear();
    if (!mode || mode === 'edge') this.selectedEdges.clear();
    if (!mode || mode === 'polygon') this.selectedFaces.clear();
    this.version++;
  }

  convertSelection(fromMode: ComponentMode, toMode: ComponentMode): void {
    if (fromMode === toMode || fromMode === 'model' || toMode === 'model') return;
    this.ensureTopo();
    const vids = this.getSelectedVertexIds(fromMode);
    if (toMode === 'point') {
      this.selectedVerts = new Set(vids);
    } else if (toMode === 'edge') {
      const edges = new Set<string>();
      for (const [k, e] of this._edges) {
        if (vids.has(e.a) && vids.has(e.b)) edges.add(k);
      }
      this.selectedEdges = edges;
    } else if (toMode === 'polygon') {
      const faces = new Set<number>();
      for (const f of this.faces) {
        if (f.verts.every(v => vids.has(v))) faces.add(f.id);
      }
      this.selectedFaces = faces;
    }
    this.version++;
  }

  clone(): PolyMesh {
    const m = new PolyMesh();
    m.nextVertId = this.nextVertId;
    m.nextFaceId = this.nextFaceId;
    m.vertices = this.vertices.map(v => ({ id: v.id, pos: v3Copy(v.pos) }));
    m.faces = this.faces.map(f => ({
      id: f.id,
      verts: [...f.verts],
      uvs: f.uvs.map(u => [u[0], u[1]] as Vec2),
      matIndex: f.matIndex,
    }));
    m.selectedVerts = new Set(this.selectedVerts);
    m.selectedEdges = new Set(this.selectedEdges);
    m.selectedFaces = new Set(this.selectedFaces);
    m.creasedEdges = new Set(this.creasedEdges);
    m.selectionTags = this.selectionTags.map(t => ({ ...t, items: [...t.items] }));
    m.markDirty();
    return m;
  }

  serialize(): SerializedPolyMesh {
    return {
      nextVertId: this.nextVertId,
      nextFaceId: this.nextFaceId,
      vertices: this.vertices.map(v => ({ id: v.id, pos: v3Copy(v.pos) })),
      faces: this.faces.map(f => ({
        id: f.id,
        verts: [...f.verts],
        uvs: f.uvs.map(u => [u[0], u[1]] as Vec2),
        matIndex: f.matIndex,
      })),
      creasedEdges: Array.from(this.creasedEdges),
      selectionTags: this.selectionTags.map(t => ({ ...t, items: [...t.items] })),
    };
  }

  static deserialize(data: SerializedPolyMesh): PolyMesh {
    const m = new PolyMesh();
    m.nextVertId = data.nextVertId;
    m.nextFaceId = data.nextFaceId;
    m.vertices = data.vertices.map(v => ({ id: v.id, pos: v3Copy(v.pos) }));
    m.faces = data.faces.map(f => ({
      id: f.id,
      verts: [...f.verts],
      uvs: f.uvs.map(u => [u[0], u[1]] as Vec2),
      matIndex: f.matIndex ?? 0,
    }));
    m.creasedEdges = new Set(data.creasedEdges ?? []);
    m.selectionTags = (data.selectionTags ?? []).map(t => ({ ...t, items: [...t.items] }));
    m.markDirty();
    return m;
  }

  // ---- Ear-clipping triangulation for arbitrary N-gons ----
  private triangulateFace(face: PolyFace, faceNormal: Vec3): [number, number, number][] {
    const n = face.verts.length;
    if (n === 3) return [[0, 1, 2]];
    if (n === 4) {
      // Choose shorter diagonal for cleaner quad shading
      const p0 = this._vertMap.get(face.verts[0])!.pos;
      const p1 = this._vertMap.get(face.verts[1])!.pos;
      const p2 = this._vertMap.get(face.verts[2])!.pos;
      const p3 = this._vertMap.get(face.verts[3])!.pos;
      const d02 = v3Len(v3Sub(p2, p0));
      const d13 = v3Len(v3Sub(p3, p1));
      return d02 <= d13 ? [[0, 1, 2], [0, 2, 3]] : [[0, 1, 3], [1, 2, 3]];
    }
    // Project onto 2D plane perpendicular to faceNormal for ear clipping
    const ax = Math.abs(faceNormal[0]), ay = Math.abs(faceNormal[1]), az = Math.abs(faceNormal[2]);
    let uAxis: Vec3 = ax < ay && ax < az ? [1, 0, 0] : ay < az ? [0, 1, 0] : [0, 0, 1];
    uAxis = v3Norm(v3Cross(faceNormal, uAxis));
    const vAxis = v3Cross(faceNormal, uAxis);

    const pts2: Vec2[] = face.verts.map(vid => {
      const p = this._vertMap.get(vid)!.pos;
      return [v3Dot(p, uAxis), v3Dot(p, vAxis)];
    });

    const indices = face.verts.map((_, i) => i);
    const tris: [number, number, number][] = [];

    // Ensure CCW in 2D
    let signedArea = 0;
    for (let i = 0; i < n; i++) {
      const a = pts2[i], b = pts2[(i + 1) % n];
      signedArea += a[0] * b[1] - b[0] * a[1];
    }
    const sign = signedArea >= 0 ? 1 : -1;

    const pointInTri = (p: Vec2, a: Vec2, b: Vec2, c: Vec2) => {
      const d1 = (p[0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (p[1] - b[1]);
      const d2 = (p[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (p[1] - c[1]);
      const d3 = (p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1]);
      const hasNeg = (d1 < 0) || (d2 < 0) || (d3 < 0);
      const hasPos = (d1 > 0) || (d2 > 0) || (d3 > 0);
      return !(hasNeg && hasPos);
    };

    let guard = indices.length * 4;
    while (indices.length > 3 && guard-- > 0) {
      let earFound = false;
      for (let i = 0; i < indices.length; i++) {
        const iPrev = indices[(i - 1 + indices.length) % indices.length];
        const iCurr = indices[i];
        const iNext = indices[(i + 1) % indices.length];
        const a = pts2[iPrev], b = pts2[iCurr], c = pts2[iNext];
        const cross = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * sign;
        if (cross <= 1e-7) continue;

        let contains = false;
        for (let j = 0; j < indices.length; j++) {
          const ij = indices[j];
          if (ij === iPrev || ij === iCurr || ij === iNext) continue;
          if (pointInTri(pts2[ij], a, b, c)) { contains = true; break; }
        }
        if (!contains) {
          tris.push([iPrev, iCurr, iNext]);
          indices.splice(i, 1);
          earFound = true;
          break;
        }
      }
      if (!earFound) break;
    }
    if (indices.length === 3) {
      tris.push([indices[0], indices[1], indices[2]]);
    } else if (indices.length > 3) {
      // Fallback fan
      for (let i = 1; i < indices.length - 1; i++) {
        tris.push([indices[0], indices[i], indices[i + 1]]);
      }
    }
    return tris;
  }

  private computeProjectedUV(pos: Vec3, normal: Vec3, rawUv: Vec2, bounds: AABB, uvSettings: UVSettings): Vec2 {
    const size = v3Sub(bounds.max, bounds.min);
    const sx = Math.max(size[0], 1e-4), sy = Math.max(size[1], 1e-4), sz = Math.max(size[2], 1e-4);
    const center = v3Scale(v3Add(bounds.min, bounds.max), 0.5);
    const rel = v3Sub(pos, center);
    let u = rawUv[0], v = rawUv[1];

    switch (uvSettings.projection) {
      case 'cubic': {
        const ax = Math.abs(normal[0]), ay = Math.abs(normal[1]), az = Math.abs(normal[2]);
        const s = Math.max(sx, sy, sz);
        if (ax >= ay && ax >= az) {
          u = (pos[2] - bounds.min[2]) / s;
          v = (pos[1] - bounds.min[1]) / s;
        } else if (ay >= ax && ay >= az) {
          u = (pos[0] - bounds.min[0]) / s;
          v = (pos[2] - bounds.min[2]) / s;
        } else {
          u = (pos[0] - bounds.min[0]) / s;
          v = (pos[1] - bounds.min[1]) / s;
        }
        break;
      }
      case 'spherical': {
        const d = v3Norm(rel);
        u = 0.5 + Math.atan2(d[2], d[0]) / (2 * Math.PI);
        v = 0.5 - Math.asin(Math.max(-1, Math.min(1, d[1]))) / Math.PI;
        break;
      }
      case 'cylindrical': {
        u = 0.5 + Math.atan2(rel[2], rel[0]) / (2 * Math.PI);
        v = (pos[1] - bounds.min[1]) / sy;
        break;
      }
      case 'flat': {
        u = (pos[0] - bounds.min[0]) / sx;
        v = (pos[1] - bounds.min[1]) / sy;
        break;
      }
      case 'uvw':
      default:
        break;
    }

    return [
      u * uvSettings.tileU + uvSettings.offsetU,
      v * uvSettings.tileV + uvSettings.offsetV,
    ];
  }

  /** Build WebGL2 buffers grouped by material index with C4D Phong Angle normal smoothing */
  buildRenderData(phongAngleDeg: number, uvSettings: UVSettings): MeshRenderData {
    this.ensureTopo();
    const cosLimit = Math.cos(Math.max(0, Math.min(180, phongAngleDeg)) * DEG2RAD);
    const bounds = this.computeBounds();

    // Compute per-face normals
    const faceNormals = new Map<number, Vec3>();
    for (const f of this.faces) {
      faceNormals.set(f.id, this.computeFaceNormal(f));
    }

    // Group faces by material index so we can draw multi-material meshes cleanly
    const byMat = new Map<number, PolyFace[]>();
    for (const f of this.faces) {
      const arr = byMat.get(f.matIndex);
      if (arr) arr.push(f); else byMat.set(f.matIndex, [f]);
    }
    const sortedMats = Array.from(byMat.keys()).sort((a, b) => a - b);

    const posArr: number[] = [];
    const normArr: number[] = [];
    const uvArr: number[] = [];
    const faceIdArr: number[] = [];
    const triToFace: number[] = [];
    const selFacePos: number[] = [];
    const groups: MeshRenderGroup[] = [];

    for (const matIdx of sortedMats) {
      const startVertex = posArr.length / 3;
      const faces = byMat.get(matIdx)!;
      for (const f of faces) {
        const fn = faceNormals.get(f.id)!;
        const tris = this.triangulateFace(f, fn);
        const isSelFace = this.selectedFaces.has(f.id);

        // Compute corner normals respecting Phong Angle + Creased Edges
        const cornerNormals: Vec3[] = f.verts.map((vid, idx) => {
          if (phongAngleDeg <= 0.1) return fn;
          const prevVid = f.verts[(idx - 1 + f.verts.length) % f.verts.length];
          const nextVid = f.verts[(idx + 1) % f.verts.length];
          const adjFaces = this._vertToFaces.get(vid);
          if (!adjFaces || adjFaces.size <= 1) return fn;
          let nx = fn[0], ny = fn[1], nz = fn[2];
          const creasePrev = this.creasedEdges.has(edgeKey(prevVid, vid));
          const creaseNext = this.creasedEdges.has(edgeKey(vid, nextVid));
          if (creasePrev && creaseNext) return fn;
          for (const afid of adjFaces) {
            if (afid === f.id) continue;
            const afn = faceNormals.get(afid);
            if (!afn) continue;
            if (v3Dot(fn, afn) >= cosLimit) {
              nx += afn[0]; ny += afn[1]; nz += afn[2];
            }
          }
          return v3Norm([nx, ny, nz]);
        });

        const cornerUVs: Vec2[] = f.verts.map((vid, idx) => {
          const p = this._vertMap.get(vid)!.pos;
          return this.computeProjectedUV(p, fn, f.uvs[idx] ?? [0, 0], bounds, uvSettings);
        });

        for (const [i0, i1, i2] of tris) {
          const v0 = this._vertMap.get(f.verts[i0])!.pos;
          const v1 = this._vertMap.get(f.verts[i1])!.pos;
          const v2 = this._vertMap.get(f.verts[i2])!.pos;
          const n0 = cornerNormals[i0], n1 = cornerNormals[i1], n2 = cornerNormals[i2];
          const u0 = cornerUVs[i0], u1 = cornerUVs[i1], u2 = cornerUVs[i2];

          posArr.push(v0[0], v0[1], v0[2], v1[0], v1[1], v1[2], v2[0], v2[1], v2[2]);
          normArr.push(n0[0], n0[1], n0[2], n1[0], n1[1], n1[2], n2[0], n2[1], n2[2]);
          uvArr.push(u0[0], u0[1], u1[0], u1[1], u2[0], u2[1]);
          faceIdArr.push(f.id, f.id, f.id);
          triToFace.push(f.id);

          if (isSelFace) {
            selFacePos.push(v0[0], v0[1], v0[2], v1[0], v1[1], v1[2], v2[0], v2[1], v2[2]);
          }
        }
      }
      const count = posArr.length / 3 - startVertex;
      if (count > 0) groups.push({ matIndex: matIdx, startIndex: startVertex, count });
    }

    // Wireframe edges (strictly original quad/n-gon edges, never triangulation diagonals!)
    const wirePos: number[] = [];
    const wireEdgeKeys: string[] = [];
    const selEdgePos: number[] = [];
    for (const [k, e] of this._edges) {
      const a = this._vertMap.get(e.a)?.pos;
      const b = this._vertMap.get(e.b)?.pos;
      if (!a || !b) continue;
      wirePos.push(a[0], a[1], a[2], b[0], b[1], b[2]);
      wireEdgeKeys.push(k);
      if (this.selectedEdges.has(k)) {
        selEdgePos.push(a[0], a[1], a[2], b[0], b[1], b[2]);
      }
    }

    const ptPos: number[] = [];
    const ptIds: number[] = [];
    const selPtPos: number[] = [];
    for (const v of this.vertices) {
      ptPos.push(v.pos[0], v.pos[1], v.pos[2]);
      ptIds.push(v.id);
      if (this.selectedVerts.has(v.id)) {
        selPtPos.push(v.pos[0], v.pos[1], v.pos[2]);
      }
    }

    const positions = new Float32Array(posArr);
    return {
      positions,
      normals: new Float32Array(normArr),
      uvs: new Float32Array(uvArr),
      faceIds: new Int32Array(faceIdArr),
      triToFaceId: new Int32Array(triToFace),
      triPositions: positions,
      groups,
      wirePositions: new Float32Array(wirePos),
      wireEdgeKeys,
      selFacePositions: new Float32Array(selFacePos),
      selEdgePositions: new Float32Array(selEdgePos),
      pointPositions: new Float32Array(ptPos),
      pointIds: new Int32Array(ptIds),
      selPointPositions: new Float32Array(selPtPos),
    };
  }
}

import {
  Vec2,
  Vec3,
  v3Add,
  v3Copy,
  v3Cross,
  v3Dist,
  v3Dot,
  v3Len,
  v3Lerp,
  v3Norm,
  v3Scale,
  v3Sub,
} from './math';
import { ComponentMode, PolyFace, PolyMesh, edgeKey, parseEdgeKey } from './polymesh';
import { applyCatmullClark } from './generators';

/**
 * Cinema 4D Extrude (D / M~T) for Polygons, Edges, or Points.
 */
export function extrudeSelection(
  mesh: PolyMesh,
  mode: ComponentMode,
  offset: number,
  preserveGroups = true
): boolean {
  mesh.ensureTopo();
  if (mode === 'polygon') {
    return extrudeFaces(mesh, offset, preserveGroups);
  }
  if (mode === 'edge') {
    return extrudeEdges(mesh, offset);
  }
  if (mode === 'point') {
    return bevelPoints(mesh, Math.abs(offset) || 0.15);
  }
  return false;
}

export function extrudeFaces(mesh: PolyMesh, offset: number, preserveGroups = true): boolean {
  mesh.ensureTopo();
  const selFaceIds = Array.from(mesh.selectedFaces).filter(id => mesh.getFace(id));
  if (selFaceIds.length === 0) return false;
  const selSet = new Set(selFaceIds);

  if (!preserveGroups) {
    // Extrude every selected polygon independently
    for (const fid of selFaceIds) {
      const f = mesh.getFace(fid);
      if (!f) continue;
      const n = mesh.computeFaceNormal(f);
      const oldVerts = [...f.verts];
      const newVerts: number[] = [];
      for (const vid of oldVerts) {
        const p = mesh.getVertex(vid)!.pos;
        const np = v3Add(p, v3Scale(n, offset));
        newVerts.push(mesh.addVertex(np[0], np[1], np[2]));
      }
      f.verts = newVerts;
      const cnt = oldVerts.length;
      for (let i = 0; i < cnt; i++) {
        const j = (i + 1) % cnt;
        mesh.addFace([oldVerts[i], oldVerts[j], newVerts[j], newVerts[i]], undefined, f.matIndex);
      }
    }
    mesh.markDirty();
    return true;
  }

  // Preserve Groups: find directed boundary edges of selected region
  const directedEdges = new Set<string>();
  const faceList: PolyFace[] = selFaceIds.map(id => mesh.getFace(id)!);
  for (const f of faceList) {
    const cnt = f.verts.length;
    for (let i = 0; i < cnt; i++) {
      directedEdges.add(`${f.verts[i]}->${f.verts[(i + 1) % cnt]}`);
    }
  }

  const boundaryEdges: { a: number; b: number; matIndex: number }[] = [];
  const touchedVerts = new Set<number>();
  const vertNormals = new Map<number, Vec3>();

  for (const f of faceList) {
    const fn = mesh.computeFaceNormal(f);
    const cnt = f.verts.length;
    for (let i = 0; i < cnt; i++) {
      const a = f.verts[i];
      const b = f.verts[(i + 1) % cnt];
      touchedVerts.add(a);
      const prev = vertNormals.get(a) ?? [0, 0, 0];
      vertNormals.set(a, v3Add(prev, fn));
      // If opposite directed edge is NOT in selected faces, (a->b) is an outer boundary!
      if (!directedEdges.has(`${b}->${a}`)) {
        boundaryEdges.push({ a, b, matIndex: f.matIndex });
      }
    }
  }

  // Duplicate every vertex used by the selected faces (if it has unselected incident faces, or always for clean island extrusion)
  const dupMap = new Map<number, number>();
  for (const vid of touchedVerts) {
    const v = mesh.getVertex(vid)!;
    const avgN = v3Norm(vertNormals.get(vid)!);
    const np = v3Add(v.pos, v3Scale(avgN, offset));
    dupMap.set(vid, mesh.addVertex(np[0], np[1], np[2]));
  }

  // Remap selected faces to new extruded vertices
  for (const f of faceList) {
    f.verts = f.verts.map(vid => dupMap.get(vid)!);
  }

  // Create side walls along every boundary edge
  for (const be of boundaryEdges) {
    const da = dupMap.get(be.a)!;
    const db = dupMap.get(be.b)!;
    mesh.addFace([be.a, be.b, db, da], undefined, be.matIndex);
  }

  // Clean up any orphaned interior old vertices (vertices that only belonged to selected faces)
  mesh.cleanupOrphanVerts();
  mesh.selectedFaces = selSet;
  mesh.markDirty();
  return true;
}

export function extrudeEdges(mesh: PolyMesh, offset: number): boolean {
  mesh.ensureTopo();
  const selKeys = Array.from(mesh.selectedEdges).filter(k => mesh.getEdge(k));
  if (selKeys.length === 0) return false;

  const vertDir = new Map<number, Vec3>();
  const edgeDirs: { a: number; b: number; matIndex: number }[] = [];

  for (const k of selKeys) {
    const e = mesh.getEdge(k)!;
    let avgN: Vec3 = [0, 1, 0];
    let a = e.a, b = e.b, matIndex = 0;
    if (e.faces.length > 0) {
      let sum: Vec3 = [0, 0, 0];
      const f0 = mesh.getFace(e.faces[0])!;
      matIndex = f0.matIndex;
      // Preserve orientation of first adjacent face so winding stays consistent
      for (let i = 0; i < f0.verts.length; i++) {
        const va = f0.verts[i], vb = f0.verts[(i + 1) % f0.verts.length];
        if (edgeKey(va, vb) === k) { a = vb; b = va; break; }
      }
      for (const fid of e.faces) {
        const f = mesh.getFace(fid);
        if (f) sum = v3Add(sum, mesh.computeFaceNormal(f));
      }
      avgN = v3Norm(sum);
    }
    edgeDirs.push({ a, b, matIndex });
    vertDir.set(a, v3Add(vertDir.get(a) ?? [0, 0, 0], avgN));
    vertDir.set(b, v3Add(vertDir.get(b) ?? [0, 0, 0], avgN));
  }

  const dupMap = new Map<number, number>();
  for (const [vid, dir] of vertDir) {
    const p = mesh.getVertex(vid)!.pos;
    const np = v3Add(p, v3Scale(v3Norm(dir), offset));
    dupMap.set(vid, mesh.addVertex(np[0], np[1], np[2]));
  }

  const nextEdges = new Set<string>();
  for (const ed of edgeDirs) {
    const da = dupMap.get(ed.a)!;
    const db = dupMap.get(ed.b)!;
    mesh.addFace([ed.a, ed.b, db, da], undefined, ed.matIndex);
    nextEdges.add(edgeKey(da, db));
  }

  mesh.selectedEdges = nextEdges;
  mesh.markDirty();
  return true;
}

/**
 * Cinema 4D Extrude Inner / Inset (I / M~W).
 */
export function insetFaces(mesh: PolyMesh, offset: number, preserveGroups = true): boolean {
  mesh.ensureTopo();
  const selFaceIds = Array.from(mesh.selectedFaces).filter(id => mesh.getFace(id));
  if (selFaceIds.length === 0) return false;
  const dist = Math.max(0.001, offset);

  if (!preserveGroups || selFaceIds.length === 1) {
    for (const fid of selFaceIds) {
      const f = mesh.getFace(fid);
      if (!f) continue;
      const center = mesh.computeFaceCenter(f);
      const oldVerts = [...f.verts];
      const oldUVs = f.uvs.map(u => [u[0], u[1]] as Vec2);
      const uvCenter: Vec2 = [
        oldUVs.reduce((s, u) => s + u[0], 0) / oldUVs.length,
        oldUVs.reduce((s, u) => s + u[1], 0) / oldUVs.length,
      ];

      // Determine inset factor relative to smallest distance from center to vertex so uniform distance feels intuitive
      let minDist = Infinity;
      for (const vid of oldVerts) {
        const d = v3Dist(mesh.getVertex(vid)!.pos, center);
        if (d < minDist) minDist = d;
      }
      const ratio = Math.min(0.92, dist / Math.max(minDist, 1e-4));

      const newVerts: number[] = [];
      const newUVs: Vec2[] = [];
      for (let i = 0; i < oldVerts.length; i++) {
        const p = mesh.getVertex(oldVerts[i])!.pos;
        const np = v3Lerp(p, center, ratio);
        newVerts.push(mesh.addVertex(np[0], np[1], np[2]));
        newUVs.push([
          oldUVs[i][0] + (uvCenter[0] - oldUVs[i][0]) * ratio,
          oldUVs[i][1] + (uvCenter[1] - oldUVs[i][1]) * ratio,
        ]);
      }

      f.verts = newVerts;
      f.uvs = newUVs;
      const cnt = oldVerts.length;
      for (let i = 0; i < cnt; i++) {
        const j = (i + 1) % cnt;
        mesh.addFace(
          [oldVerts[i], oldVerts[j], newVerts[j], newVerts[i]],
          [oldUVs[i], oldUVs[j], newUVs[j], newUVs[i]],
          f.matIndex
        );
      }
    }
    mesh.markDirty();
    return true;
  }

  // Preserve Groups inset: compute inward boundary offsets on selected face island
  const faceList = selFaceIds.map(id => mesh.getFace(id)!);
  const directedEdges = new Set<string>();
  for (const f of faceList) {
    for (let i = 0; i < f.verts.length; i++) {
      directedEdges.add(`${f.verts[i]}->${f.verts[(i + 1) % f.verts.length]}`);
    }
  }

  const boundaryEdges: { a: number; b: number; normal: Vec3; matIndex: number }[] = [];
  const boundaryVertInward = new Map<number, Vec3>();
  const boundaryVertCount = new Map<number, number>();
  const boundaryVerts = new Set<number>();

  for (const f of faceList) {
    const fn = mesh.computeFaceNormal(f);
    for (let i = 0; i < f.verts.length; i++) {
      const a = f.verts[i];
      const b = f.verts[(i + 1) % f.verts.length];
      if (!directedEdges.has(`${b}->${a}`)) {
        boundaryEdges.push({ a, b, normal: fn, matIndex: f.matIndex });
        boundaryVerts.add(a);
        boundaryVerts.add(b);
        const pa = mesh.getVertex(a)!.pos;
        const pb = mesh.getVertex(b)!.pos;
        const eDir = v3Norm(v3Sub(pb, pa));
        // Inward vector in polygon plane: fn x eDir
        const inward = v3Norm(v3Cross(fn, eDir));
        boundaryVertInward.set(a, v3Add(boundaryVertInward.get(a) ?? [0, 0, 0], inward));
        boundaryVertInward.set(b, v3Add(boundaryVertInward.get(b) ?? [0, 0, 0], inward));
        boundaryVertCount.set(a, (boundaryVertCount.get(a) ?? 0) + 1);
        boundaryVertCount.set(b, (boundaryVertCount.get(b) ?? 0) + 1);
      }
    }
  }

  if (boundaryEdges.length === 0) return false;

  const dupMap = new Map<number, number>();
  for (const vid of boundaryVerts) {
    const p = mesh.getVertex(vid)!.pos;
    const sumDir = boundaryVertInward.get(vid)!;
    const count = boundaryVertCount.get(vid) ?? 1;
    const avg = v3Scale(sumDir, 1 / count);
    const avgLen = v3Len(avg);
    // Miter compensation (clamped to avoid spikes)
    const miterScale = avgLen > 0.25 ? Math.min(2.0, 1 / avgLen) : 1.0;
    const dir = v3Norm(avg);
    const np = v3Add(p, v3Scale(dir, dist * miterScale));
    dupMap.set(vid, mesh.addVertex(np[0], np[1], np[2]));
  }

  for (const f of faceList) {
    f.verts = f.verts.map(vid => dupMap.get(vid) ?? vid);
  }

  for (const be of boundaryEdges) {
    const da = dupMap.get(be.a)!;
    const db = dupMap.get(be.b)!;
    mesh.addFace([be.a, be.b, db, da], undefined, be.matIndex);
  }

  mesh.markDirty();
  return true;
}

/**
 * Cinema 4D Bevel (M~S) for Edges (with Subdivisions & Rounding Depth), Points, and Polygons.
 */
export function bevelSelection(
  mesh: PolyMesh,
  mode: ComponentMode,
  offset: number,
  subdivisions = 1,
  depth = 1.0
): boolean {
  mesh.ensureTopo();
  if (mode === 'edge') return bevelEdges(mesh, offset, subdivisions, depth);
  if (mode === 'point') return bevelPoints(mesh, offset);
  if (mode === 'polygon') {
    const ok = insetFaces(mesh, Math.abs(offset), true);
    if (ok && Math.abs(depth) > 1e-4) {
      extrudeFaces(mesh, offset * depth * 0.5, true);
    }
    return ok;
  }
  return false;
}

export function bevelPoints(mesh: PolyMesh, offset: number): boolean {
  mesh.ensureTopo();
  const selVerts = Array.from(mesh.selectedVerts).filter(id => mesh.getVertex(id));
  if (selVerts.length === 0) return false;
  const dist = Math.max(0.005, offset);

  const newFaceIds = new Set<number>();
  for (const vid of selVerts) {
    const v = mesh.getVertex(vid);
    if (!v) continue;
    const incEdges = Array.from(mesh.getVertEdges(vid));
    const incFaces = Array.from(mesh.getVertFaces(vid));
    if (incEdges.length < 3 || incFaces.length < 2) continue;

    // Create a split vertex along each incident edge
    const edgeToNewV = new Map<string, number>();
    for (const ek of incEdges) {
      const e = mesh.getEdge(ek)!;
      const otherId = e.a === vid ? e.b : e.a;
      const otherPos = mesh.getVertex(otherId)!.pos;
      const d = v3Dist(v.pos, otherPos);
      const t = Math.min(0.45, dist / Math.max(d, 1e-5));
      const np = v3Lerp(v.pos, otherPos, t);
      edgeToNewV.set(ek, mesh.addVertex(np[0], np[1], np[2]));
    }

    // Update each incident face: replace vid with (prevEdgeVert, nextEdgeVert)
    const nextMap = new Map<number, number>();
    for (const fid of incFaces) {
      const f = mesh.getFace(fid)!;
      const idx = f.verts.indexOf(vid);
      if (idx === -1) continue;
      const n = f.verts.length;
      const prevV = f.verts[(idx - 1 + n) % n];
      const nextV = f.verts[(idx + 1) % n];
      const vA = edgeToNewV.get(edgeKey(prevV, vid))!;
      const vB = edgeToNewV.get(edgeKey(vid, nextV))!;
      f.verts.splice(idx, 1, vA, vB);
      const uv = f.uvs[idx] ?? [0.5, 0.5];
      f.uvs.splice(idx, 1, [...uv], [...uv]);
      // For the corner cap face, edge goes vB -> vA (opposite to face's vA -> vB!)
      nextMap.set(vB, vA);
    }

    // Chain the cap loop
    const start = nextMap.keys().next().value;
    if (start !== undefined) {
      const loop: number[] = [];
      let curr: number | undefined = start;
      for (let guard = 0; guard < 64 && curr !== undefined; guard++) {
        loop.push(curr);
        curr = nextMap.get(curr);
        if (curr === start) break;
      }
      if (loop.length >= 3) {
        newFaceIds.add(mesh.addFace(loop));
      }
    }
  }

  mesh.cleanupOrphanVerts();
  mesh.selectedVerts.clear();
  mesh.markDirty();
  return newFaceIds.size > 0;
}

export function bevelEdges(
  mesh: PolyMesh,
  offset: number,
  subdivisions = 0,
  depth = 1.0
): boolean {
  mesh.ensureTopo();
  const selEdges = new Set(Array.from(mesh.selectedEdges).filter(k => mesh.getEdge(k)));
  if (selEdges.size === 0) return false;
  const dist = Math.max(0.005, offset);
  const segs = Math.max(1, Math.min(8, Math.round(subdivisions) + 1));

  // Snapshot original geometry, topology & normals BEFORE mutating mesh
  const origPos = new Map<number, Vec3>();
  for (const v of mesh.vertices) origPos.set(v.id, v3Copy(v.pos));

  const origEdges = new Map<string, { key: string; a: number; b: number; faces: number[] }>();
  for (const [k, e] of mesh.getEdges()) {
    origEdges.set(k, { key: e.key, a: e.a, b: e.b, faces: [...e.faces] });
  }
  const origVertFaces = new Map<number, number[]>();
  const origVertEdges = new Map<number, string[]>();
  for (const v of mesh.vertices) {
    origVertFaces.set(v.id, Array.from(mesh.getVertFaces(v.id)));
    origVertEdges.set(v.id, Array.from(mesh.getVertEdges(v.id)));
  }

  const origFaceNormals = new Map<number, Vec3>();
  const origFaces = mesh.faces.map(f => ({
    face: f,
    verts: [...f.verts],
    uvs: f.uvs.map(u => [u[0], u[1]] as Vec2),
  }));
  const origFaceById = new Map<number, typeof origFaces[number]>();
  for (const ofa of origFaces) {
    origFaceById.set(ofa.face.id, ofa);
    origFaceNormals.set(ofa.face.id, mesh.computeFaceNormal(ofa.face));
  }

  // Collect vertices touched by at least one selected edge
  const touchedVerts = new Set<number>();
  for (const k of selEdges) {
    const e = origEdges.get(k);
    if (!e) continue;
    touchedVerts.add(e.a);
    touchedVerts.add(e.b);
  }

  // For each (faceId, vertId) corner where vertId is touched:
  // compute a new corner vertex id (shared across unselected edges!)
  const cornerVert = new Map<string, number>(); // `${fid}_${vid}` -> newVertId
  const cornerKey = (fid: number, vid: number) => `${fid}_${vid}`;

  // Group incident faces around each touched vertex into "fans" separated by selected edges
  for (const vid of touchedVerts) {
    const vPos = origPos.get(vid)!;
    const incFaces = origVertFaces.get(vid) ?? [];
    const incEdges = origVertEdges.get(vid) ?? [];
    const selIncEdges = incEdges.filter(k => selEdges.has(k));

    // Build adjacency of faces around vid across UNSELECTED edges
    const faceVisited = new Set<number>();
    const fans: number[][] = [];
    for (const startFid of incFaces) {
      if (faceVisited.has(startFid)) continue;
      const fan: number[] = [];
      const queue = [startFid];
      faceVisited.add(startFid);
      while (queue.length > 0) {
        const cfid = queue.shift()!;
        fan.push(cfid);
        const cf = origFaceById.get(cfid)!;
        const idx = cf.verts.indexOf(vid);
        if (idx === -1) continue;
        const prevV = cf.verts[(idx - 1 + cf.verts.length) % cf.verts.length];
        const nextV = cf.verts[(idx + 1) % cf.verts.length];
        for (const ek of [edgeKey(prevV, vid), edgeKey(vid, nextV)]) {
          if (selEdges.has(ek)) continue; // barrier!
          const e = origEdges.get(ek);
          if (!e) continue;
          for (const nf of e.faces) {
            if (!faceVisited.has(nf)) {
              faceVisited.add(nf);
              queue.push(nf);
            }
          }
        }
      }
      fans.push(fan);
    }

    // For each fan of faces sharing vid across unselected edges, compute its single offset vertex
    for (const fan of fans) {
      if (fan.length === 1) {
        const fid = fan[0];
        const f = origFaceById.get(fid)!;
        const idx = f.verts.indexOf(vid);
        const n = f.verts.length;
        const prevV = f.verts[(idx - 1 + n) % n];
        const nextV = f.verts[(idx + 1) % n];
        const ekPrev = edgeKey(prevV, vid);
        const ekNext = edgeKey(vid, nextV);
        const pPrev = origPos.get(prevV)!;
        const pNext = origPos.get(nextV)!;

        const dPrev = v3Sub(pPrev, vPos);
        const dNext = v3Sub(pNext, vPos);
        const lPrev = v3Len(dPrev);
        const lNext = v3Len(dNext);

        let newPos: Vec3;
        const sPrev = selEdges.has(ekPrev);
        const sNext = selEdges.has(ekNext);
        if (sPrev && sNext) {
          const step1 = Math.min(dist, lPrev * 0.45);
          const step2 = Math.min(dist, lNext * 0.45);
          newPos = v3Add(v3Add(vPos, v3Scale(v3Norm(dPrev), step1)), v3Scale(v3Norm(dNext), step2));
        } else if (sPrev) {
          const step = Math.min(dist, lNext * 0.45);
          newPos = v3Add(vPos, v3Scale(v3Norm(dNext), step));
        } else if (sNext) {
          const step = Math.min(dist, lPrev * 0.45);
          newPos = v3Add(vPos, v3Scale(v3Norm(dPrev), step));
        } else {
          newPos = v3Copy(vPos);
        }
        const newId = mesh.addVertex(newPos[0], newPos[1], newPos[2]);
        cornerVert.set(cornerKey(fid, vid), newId);
      } else {
        let slideDir: Vec3 = [0, 0, 0];
        let minEdgeLen = Infinity;
        let count = 0;
        const fanSet = new Set(fan);
        for (const ek of incEdges) {
          if (selEdges.has(ek)) continue;
          const e = origEdges.get(ek);
          if (!e || !e.faces.some(fid => fanSet.has(fid))) continue;
          const otherId = e.a === vid ? e.b : e.a;
          const d = v3Sub(origPos.get(otherId)!, vPos);
          const l = v3Len(d);
          if (l < minEdgeLen) minEdgeLen = l;
          slideDir = v3Add(slideDir, v3Norm(d));
          count++;
        }
        let newPos = v3Copy(vPos);
        if (count > 0 && selIncEdges.length > 0) {
          const step = Math.min(dist, minEdgeLen * 0.45);
          newPos = v3Add(vPos, v3Scale(v3Norm(slideDir), step));
        }
        const newId = mesh.addVertex(newPos[0], newPos[1], newPos[2]);
        for (const fid of fan) cornerVert.set(cornerKey(fid, vid), newId);
      }
    }
  }

  // Update all original faces to use their new corner vertices
  for (const ofa of origFaces) {
    const f = ofa.face;
    f.verts = ofa.verts.map(vid => cornerVert.get(cornerKey(f.id, vid)) ?? vid);
  }

  // Build bevel strips (with `segs` subdivisions!)
  const newSelEdges = new Set<string>();
  const edgeStripSideVerts = new Map<string, { vA: number[]; vB: number[] }>();

  for (const ek of selEdges) {
    const e = origEdges.get(ek);
    if (!e || e.faces.length !== 2) continue;
    const of0 = origFaceById.get(e.faces[0])!;
    const of1 = origFaceById.get(e.faces[1])!;
    const f0 = of0.face;
    const f1 = of1.face;

    // Determine consistent direction: in f0, edge goes a -> b
    let a = e.a, b = e.b;
    for (let i = 0; i < of0.verts.length; i++) {
      if (of0.verts[i] === e.b && of0.verts[(i + 1) % of0.verts.length] === e.a) {
        a = e.b; b = e.a; break;
      }
    }

    const c0a = cornerVert.get(cornerKey(f0.id, a))!;
    const c0b = cornerVert.get(cornerKey(f0.id, b))!;
    const c1a = cornerVert.get(cornerKey(f1.id, a))!;
    const c1b = cornerVert.get(cornerKey(f1.id, b))!;

    const p0a = mesh.getVertex(c0a)!.pos;
    const p0b = mesh.getVertex(c0b)!.pos;
    const p1a = mesh.getVertex(c1a)!.pos;
    const p1b = mesh.getVertex(c1b)!.pos;
    const origA = origPos.get(a)!;
    const origB = origPos.get(b)!;

    const midA = v3Lerp(p0a, p1a, 0.5);
    const midB = v3Lerp(p0b, p1b, 0.5);
    const ctrlA = v3Lerp(midA, origA, depth * 0.85);
    const ctrlB = v3Lerp(midB, origB, depth * 0.85);

    const colA: number[] = [c0a];
    const colB: number[] = [c0b];
    for (let s = 1; s < segs; s++) {
      const t = s / segs;
      const omt = 1 - t;
      const pa: Vec3 = [
        omt * omt * p0a[0] + 2 * omt * t * ctrlA[0] + t * t * p1a[0],
        omt * omt * p0a[1] + 2 * omt * t * ctrlA[1] + t * t * p1a[1],
        omt * omt * p0a[2] + 2 * omt * t * ctrlA[2] + t * t * p1a[2],
      ];
      const pb: Vec3 = [
        omt * omt * p0b[0] + 2 * omt * t * ctrlB[0] + t * t * p1b[0],
        omt * omt * p0b[1] + 2 * omt * t * ctrlB[1] + t * t * p1b[1],
        omt * omt * p0b[2] + 2 * omt * t * ctrlB[2] + t * t * p1b[2],
      ];
      colA.push(mesh.addVertex(pa[0], pa[1], pa[2]));
      colB.push(mesh.addVertex(pb[0], pb[1], pb[2]));
    }
    colA.push(c1a);
    colB.push(c1b);

    edgeStripSideVerts.set(ek, { vA: colA, vB: colB });

    for (let s = 0; s < segs; s++) {
      mesh.addFace([colB[s], colA[s], colA[s + 1], colB[s + 1]], undefined, f0.matIndex);
      newSelEdges.add(edgeKey(colA[s], colB[s]));
    }
    newSelEdges.add(edgeKey(colA[segs], colB[segs]));
  }

  // Close corner gaps around vertices where >= 2 beveled edges meet
  for (const vid of touchedVerts) {
    const incFaces = origVertFaces.get(vid) ?? [];
    const incEdges = origVertEdges.get(vid) ?? [];
    const nextEdgeMap = new Map<number, number[]>();
    const addCornerEdge = (u: number, w: number) => {
      if (u === w) return;
      const arr = nextEdgeMap.get(u);
      if (arr) { if (!arr.includes(w)) arr.push(w); }
      else nextEdgeMap.set(u, [w]);
    };

    const cornerLoopEdges: [number, number][] = [];
    for (const ek of incEdges) {
      if (!selEdges.has(ek)) continue;
      const e = origEdges.get(ek);
      if (!e || e.faces.length !== 2) continue;
      const strip = edgeStripSideVerts.get(ek);
      if (!strip) continue;
      const of0 = origFaceById.get(e.faces[0])!;
      let a = e.a;
      for (let i = 0; i < of0.verts.length; i++) {
        if (of0.verts[i] === e.b && of0.verts[(i + 1) % of0.verts.length] === e.a) { a = e.b; break; }
      }
      if (vid === a) {
        for (let s = 0; s < strip.vA.length - 1; s++) {
          cornerLoopEdges.push([strip.vA[s + 1], strip.vA[s]]);
        }
      } else {
        for (let s = 0; s < strip.vB.length - 1; s++) {
          cornerLoopEdges.push([strip.vB[s], strip.vB[s + 1]]);
        }
      }
    }

    if (cornerLoopEdges.length === 0) continue;
    for (const [u, w] of cornerLoopEdges) addCornerEdge(u, w);

    const usedStart = new Set<number>();
    for (const [startU] of cornerLoopEdges) {
      if (usedStart.has(startU)) continue;
      const loop: number[] = [];
      let curr = startU;
      let closed = false;
      for (let guard = 0; guard < 128; guard++) {
        loop.push(curr);
        usedStart.add(curr);
        const nexts = nextEdgeMap.get(curr);
        if (!nexts || nexts.length === 0) break;
        const nxt = nexts[0];
        if (nxt === startU) { closed = true; break; }
        if (loop.includes(nxt)) break;
        curr = nxt;
      }
      if (closed && loop.length >= 3) {
        let avgN: Vec3 = [0, 0, 0];
        for (const fid of incFaces) avgN = v3Add(avgN, origFaceNormals.get(fid) ?? [0, 1, 0]);
        avgN = v3Norm(avgN);
        const tempFace: PolyFace = { id: -1, verts: loop, uvs: [], matIndex: 0 };
        const loopN = mesh.computeFaceNormal(tempFace);
        const oriented = v3Dot(loopN, avgN) >= 0 ? loop : [...loop].reverse();
        const matIdx = origFaceById.get(incFaces[0])?.face.matIndex ?? 0;
        if (oriented.length > 4 && segs > 1) {
          let cx = 0, cy = 0, cz = 0;
          for (const lvid of oriented) {
            const p = mesh.getVertex(lvid)!.pos;
            cx += p[0]; cy += p[1]; cz += p[2];
          }
          const avgPt: Vec3 = [cx / oriented.length, cy / oriented.length, cz / oriented.length];
          const domePt = v3Lerp(avgPt, origPos.get(vid)!, depth * 0.45);
          const centerId = mesh.addVertex(domePt[0], domePt[1], domePt[2]);
          for (let i = 0; i < oriented.length; i++) {
            mesh.addFace([oriented[i], oriented[(i + 1) % oriented.length], centerId], undefined, matIdx);
          }
        } else {
          mesh.addFace(oriented, undefined, matIdx);
        }
      }
    }
  }

  mesh.cleanupOrphanVerts();
  mesh.selectedEdges = newSelEdges;
  mesh.markDirty();
  return true;
}

/**
 * Compute preview segments for Loop / Path Cut (K~L).
 */
export interface LoopCutPreview {
  ringEdges: { key: string; a: number; b: number }[];
  segments: [Vec3, Vec3][];
}

export function computeLoopCutPreview(
  mesh: PolyMesh,
  startEdgeKey: string,
  offset = 0.5,
  cuts = 1,
  symmetric = false
): LoopCutPreview | null {
  mesh.ensureTopo();
  const startE = mesh.getEdge(startEdgeKey);
  if (!startE) return null;

  // Walk quad ring with consistent orientation (a -> b) across every quad!
  const orientedEdges: { key: string; a: number; b: number }[] = [];
  const visitedEdges = new Set<string>([startEdgeKey]);
  const visitedFaces = new Set<number>();

  const traceSide = (initKey: string, initA: number, initB: number, startFaceId: number): { key: string; a: number; b: number }[] => {
    const chain: { key: string; a: number; b: number }[] = [];
    let curKey = initKey, curA = initA, curB = initB;
    let curFid: number | undefined = startFaceId;

    for (let guard = 0; guard < 1000 && curFid !== undefined; guard++) {
      if (visitedFaces.has(curFid)) break;
      const f = mesh.getFace(curFid);
      if (!f || f.verts.length !== 4) break;
      visitedFaces.add(curFid);

      let idxA = -1, idxB = -1;
      for (let i = 0; i < 4; i++) {
        if (f.verts[i] === curA && f.verts[(i + 1) % 4] === curB) { idxA = i; idxB = (i + 1) % 4; break; }
        if (f.verts[i] === curB && f.verts[(i + 1) % 4] === curA) { idxB = i; idxA = (i + 1) % 4; break; }
      }
      if (idxA === -1) break;
      // Opposite edge in quad: vertex opposite to curA is paired with vertex opposite to curB!
      // In quad [v0, v1, v2, v3]: if edge is (v0, v1), opposite edge matching (v0->v1) is (v3->v2)!
      const oppA = f.verts[(idxA + 3) % 4] === curB ? f.verts[(idxA + 1) % 4] : f.verts[(idxA + 3) % 4];
      const oppB = f.verts[(idxB + 3) % 4] === curA ? f.verts[(idxB + 1) % 4] : f.verts[(idxB + 3) % 4];
      const oppKey = edgeKey(oppA, oppB);
      if (visitedEdges.has(oppKey)) break;
      visitedEdges.add(oppKey);
      chain.push({ key: oppKey, a: oppA, b: oppB });

      const oppE = mesh.getEdge(oppKey);
      if (!oppE) break;
      curFid = oppE.faces.find(nf => !visitedFaces.has(nf));
      curKey = oppKey;
      curA = oppA;
      curB = oppB;
    }
    return chain;
  };

  const f0 = startE.faces[0];
  const f1 = startE.faces[1];
  const chain1 = f0 !== undefined ? traceSide(startEdgeKey, startE.a, startE.b, f0) : [];
  const chain2 = f1 !== undefined ? traceSide(startEdgeKey, startE.a, startE.b, f1) : [];

  orientedEdges.push(...chain2.reverse(), { key: startEdgeKey, a: startE.a, b: startE.b }, ...chain1);

  const ts = computeCutFractions(offset, cuts, symmetric);
  const segments: [Vec3, Vec3][] = [];
  const orientMap = new Map<string, { a: number; b: number }>();
  for (const oe of orientedEdges) orientMap.set(oe.key, oe);

  for (const fid of visitedFaces) {
    const f = mesh.getFace(fid)!;
    // Find the two ring edges in this quad
    const pair: { a: number; b: number }[] = [];
    for (let i = 0; i < 4; i++) {
      const k = edgeKey(f.verts[i], f.verts[(i + 1) % 4]);
      const oe = orientMap.get(k);
      if (oe) pair.push(oe);
    }
    if (pair.length === 2) {
      const p0a = mesh.getVertex(pair[0].a)!.pos;
      const p0b = mesh.getVertex(pair[0].b)!.pos;
      const p1a = mesh.getVertex(pair[1].a)!.pos;
      const p1b = mesh.getVertex(pair[1].b)!.pos;
      for (const t of ts) {
        segments.push([v3Lerp(p0a, p0b, t), v3Lerp(p1a, p1b, t)]);
      }
    }
  }

  return { ringEdges: orientedEdges, segments };
}

function computeCutFractions(offset: number, cuts: number, symmetric: boolean): number[] {
  const c = Math.max(1, Math.min(10, Math.round(cuts)));
  if (c > 1) {
    const arr: number[] = [];
    for (let i = 1; i <= c; i++) arr.push(i / (c + 1));
    return arr;
  }
  const t = Math.max(0.02, Math.min(0.98, offset));
  if (symmetric && Math.abs(t - 0.5) > 0.02) {
    const lo = Math.min(t, 1 - t);
    return [lo, 1 - lo];
  }
  return [t];
}

/**
 * Cinema 4D Loop / Path Cut (K~L) execution.
 */
export function applyLoopCut(
  mesh: PolyMesh,
  startEdgeKey: string,
  offset = 0.5,
  cuts = 1,
  symmetric = false
): boolean {
  const preview = computeLoopCutPreview(mesh, startEdgeKey, offset, cuts, symmetric);
  if (!preview || preview.ringEdges.length === 0) return false;

  const ts = computeCutFractions(offset, cuts, symmetric);
  const edgeNewVerts = new Map<string, number[]>(); // ordered a -> b

  for (const oe of preview.ringEdges) {
    const pa = mesh.getVertex(oe.a)!.pos;
    const pb = mesh.getVertex(oe.b)!.pos;
    const ids: number[] = [];
    for (const t of ts) {
      const p = v3Lerp(pa, pb, t);
      ids.push(mesh.addVertex(p[0], p[1], p[2]));
    }
    edgeNewVerts.set(oe.key, ids);
  }

  const orientMap = new Map<string, { a: number; b: number }>();
  for (const oe of preview.ringEdges) orientMap.set(oe.key, oe);

  // Split every quad touched by 2 ring edges
  const newFaces: { verts: number[]; uvs: Vec2[]; matIndex: number }[] = [];
  const facesToRemove = new Set<number>();
  const createdLoopEdges = new Set<string>();

  for (const f of mesh.faces) {
    if (f.verts.length !== 4) continue;
    const hitIdx: number[] = [];
    for (let i = 0; i < 4; i++) {
      const k = edgeKey(f.verts[i], f.verts[(i + 1) % 4]);
      if (edgeNewVerts.has(k)) hitIdx.push(i);
    }
    if (hitIdx.length !== 2 || (hitIdx[1] - hitIdx[0] !== 2)) continue;
    facesToRemove.add(f.id);

    const i0 = hitIdx[0];
    // Quad vertices starting from first cut edge: e0 = (v0 -> v1), e2 = (v2 -> v3)
    const v0 = f.verts[i0];
    const v1 = f.verts[(i0 + 1) % 4];
    const v2 = f.verts[(i0 + 2) % 4];
    const v3 = f.verts[(i0 + 3) % 4];
    const uv0 = f.uvs[i0];
    const uv1 = f.uvs[(i0 + 1) % 4];
    const uv2 = f.uvs[(i0 + 2) % 4];
    const uv3 = f.uvs[(i0 + 3) % 4];

    const k0 = edgeKey(v0, v1);
    const k2 = edgeKey(v3, v2); // note v3->v2 aligns with v0->v1!
    const oe0 = orientMap.get(k0)!;
    const oe2 = orientMap.get(k2)!;

    const raw0 = edgeNewVerts.get(k0)!;
    const raw2 = edgeNewVerts.get(k2)!;
    const chain0 = oe0.a === v0 ? [v0, ...raw0, v1] : [v0, ...[...raw0].reverse(), v1];
    const chain2 = oe2.a === v3 ? [v3, ...raw2, v2] : [v3, ...[...raw2].reverse(), v2];

    const tList0 = oe0.a === v0 ? [0, ...ts, 1] : [0, ...ts.map(t => 1 - t).reverse(), 1];
    const tList2 = oe2.a === v3 ? [0, ...ts, 1] : [0, ...ts.map(t => 1 - t).reverse(), 1];

    for (let s = 0; s < chain0.length - 1; s++) {
      const a0 = chain0[s], a1 = chain0[s + 1];
      const b0 = chain2[s], b1 = chain2[s + 1];
      const ta0 = tList0[s], ta1 = tList0[s + 1];
      const tb0 = tList2[s], tb1 = tList2[s + 1];
      const lerpUV = (uA: Vec2, uB: Vec2, t: number): Vec2 => [
        uA[0] + (uB[0] - uA[0]) * t,
        uA[1] + (uB[1] - uA[1]) * t,
      ];
      newFaces.push({
        verts: [a0, a1, b1, b0],
        uvs: [lerpUV(uv0, uv1, ta0), lerpUV(uv0, uv1, ta1), lerpUV(uv3, uv2, tb1), lerpUV(uv3, uv2, tb0)],
        matIndex: f.matIndex,
      });
      if (s > 0) createdLoopEdges.add(edgeKey(a0, b0));
    }
  }

  mesh.faces = mesh.faces.filter(f => !facesToRemove.has(f.id));
  for (const nf of newFaces) mesh.addFace(nf.verts, nf.uvs, nf.matIndex);
  mesh.selectedEdges = createdLoopEdges;
  mesh.markDirty();
  return facesToRemove.size > 0;
}

/**
 * Cinema 4D Plane Cut (K~J): slices mesh along X=coord, Y=coord, or Z=coord.
 */
export function applyPlaneCut(mesh: PolyMesh, axis: 0 | 1 | 2, coord: number): boolean {
  mesh.ensureTopo();
  const eps = 1e-5;
  const edgeSplitVert = new Map<string, number>();

  const getSplitVert = (va: number, vb: number): number | null => {
    const pa = mesh.getVertex(va)!.pos;
    const pb = mesh.getVertex(vb)!.pos;
    const da = pa[axis] - coord;
    const db = pb[axis] - coord;
    if ((da > eps && db > eps) || (da < -eps && db < -eps)) return null;
    if (Math.abs(da) <= eps || Math.abs(db) <= eps) return null;
    const k = edgeKey(va, vb);
    const existing = edgeSplitVert.get(k);
    if (existing !== undefined) return existing;
    const t = da / (da - db);
    const np = v3Lerp(pa, pb, t);
    np[axis] = coord;
    const id = mesh.addVertex(np[0], np[1], np[2]);
    edgeSplitVert.set(k, id);
    return id;
  };

  const toRemove = new Set<number>();
  const toAdd: { verts: number[]; matIndex: number }[] = [];
  const cutEdges = new Set<string>();

  for (const f of mesh.faces) {
    const posSide: number[] = [];
    const negSide: number[] = [];
    const cutVerts: number[] = [];
    let hasPos = false, hasNeg = false;

    const n = f.verts.length;
    for (let i = 0; i < n; i++) {
      const va = f.verts[i];
      const vb = f.verts[(i + 1) % n];
      const da = mesh.getVertex(va)!.pos[axis] - coord;
      if (da > eps) { posSide.push(va); hasPos = true; }
      else if (da < -eps) { negSide.push(va); hasNeg = true; }
      else { posSide.push(va); negSide.push(va); cutVerts.push(va); }

      const sv = getSplitVert(va, vb);
      if (sv !== null) {
        posSide.push(sv);
        negSide.push(sv);
        cutVerts.push(sv);
      }
    }

    if (hasPos && hasNeg && posSide.length >= 3 && negSide.length >= 3) {
      toRemove.add(f.id);
      toAdd.push({ verts: posSide, matIndex: f.matIndex });
      toAdd.push({ verts: negSide, matIndex: f.matIndex });
      if (cutVerts.length === 2) cutEdges.add(edgeKey(cutVerts[0], cutVerts[1]));
    }
  }

  if (toRemove.size === 0) return false;
  mesh.faces = mesh.faces.filter(f => !toRemove.has(f.id));
  for (const item of toAdd) mesh.addFace(item.verts, undefined, item.matIndex);
  mesh.selectedEdges = cutEdges;
  mesh.markDirty();
  return true;
}

/**
 * Cinema 4D Bridge (B): bridges 2 selected edges OR 2 selected polygon faces (creates tunnel!).
 */
export function bridgeSelection(mesh: PolyMesh, mode: ComponentMode): boolean {
  mesh.ensureTopo();
  if (mode === 'edge') {
    const keys = Array.from(mesh.selectedEdges).filter(k => mesh.getEdge(k));
    if (keys.length !== 2) return false;
    const e0 = mesh.getEdge(keys[0])!;
    const e1 = mesh.getEdge(keys[1])!;
    const pa0 = mesh.getVertex(e0.a)!.pos, pb0 = mesh.getVertex(e0.b)!.pos;
    const pa1 = mesh.getVertex(e1.a)!.pos, pb1 = mesh.getVertex(e1.b)!.pos;
    // Pick untwisted pairing
    const dDirect = v3Dist(pa0, pa1) + v3Dist(pb0, pb1);
    const dCross = v3Dist(pa0, pb1) + v3Dist(pb0, pa1);
    const quad = dDirect <= dCross ? [e0.a, e0.b, e1.b, e1.a] : [e0.a, e0.b, e1.a, e1.b];
    mesh.addFace(quad);
    mesh.markDirty();
    return true;
  }

  if (mode === 'polygon') {
    const fids = Array.from(mesh.selectedFaces).filter(id => mesh.getFace(id));
    if (fids.length !== 2) return false;
    const f0 = mesh.getFace(fids[0])!;
    const f1 = mesh.getFace(fids[1])!;
    if (f0.verts.length !== f1.verts.length) return false;
    const n = f0.verts.length;
    const ring0 = [...f0.verts];
    // Reverse ring1 because opposing faces have opposite winding around the tunnel
    const ring1 = [...f1.verts].reverse();

    // Find cyclic shift minimizing total edge distance (zero twist!)
    let bestShift = 0, bestCost = Infinity;
    for (let shift = 0; shift < n; shift++) {
      let cost = 0;
      for (let i = 0; i < n; i++) {
        const p0 = mesh.getVertex(ring0[i])!.pos;
        const p1 = mesh.getVertex(ring1[(i + shift) % n])!.pos;
        cost += v3Dist(p0, p1);
      }
      if (cost < bestCost) { bestCost = cost; bestShift = shift; }
    }

    const matIndex = f0.matIndex;
    mesh.faces = mesh.faces.filter(f => f.id !== f0.id && f.id !== f1.id);
    for (let i = 0; i < n; i++) {
      const a0 = ring0[i], a1 = ring0[(i + 1) % n];
      const b0 = ring1[(i + bestShift) % n], b1 = ring1[(i + 1 + bestShift) % n];
      mesh.addFace([a0, a1, b1, b0], undefined, matIndex);
    }
    mesh.selectedFaces.clear();
    mesh.markDirty();
    return true;
  }
  return false;
}

/**
 * Cinema 4D Close Polygon Hole (M~D): detects open boundary loops and closes them cleanly.
 */
export function closePolygonHoles(mesh: PolyMesh): number {
  mesh.ensureTopo();
  const edges = mesh.getEdges();
  const nextDir = new Map<number, number>();
  const boundaryPairs: [number, number][] = [];

  for (const [, e] of edges) {
    if (e.faces.length !== 1) continue;
    const f = mesh.getFace(e.faces[0])!;
    for (let i = 0; i < f.verts.length; i++) {
      const a = f.verts[i], b = f.verts[(i + 1) % f.verts.length];
      if (edgeKey(a, b) === e.key) {
        // Hole cap traverses opposite direction (b -> a) so normal matches surrounding shell!
        nextDir.set(b, a);
        boundaryPairs.push([b, a]);
        break;
      }
    }
  }

  const visited = new Set<number>();
  let closedCount = 0;
  for (const [start] of boundaryPairs) {
    if (visited.has(start)) continue;
    const loop: number[] = [];
    let curr: number | undefined = start;
    let isClosed = false;
    for (let guard = 0; guard < 512 && curr !== undefined; guard++) {
      if (visited.has(curr)) break;
      visited.add(curr);
      loop.push(curr);
      curr = nextDir.get(curr);
      if (curr === start) { isClosed = true; break; }
    }
    if (isClosed && loop.length >= 3) {
      mesh.addFace(loop);
      closedCount++;
    }
  }
  if (closedCount > 0) mesh.markDirty();
  return closedCount;
}

/**
 * Cinema 4D Dissolve (M~N): cleanly removes selected edges by merging adjacent faces, or removes 2-valence verts.
 */
export function dissolveSelection(mesh: PolyMesh, mode: ComponentMode): boolean {
  mesh.ensureTopo();
  let changed = false;

  if (mode === 'edge') {
    const keys = Array.from(mesh.selectedEdges);
    for (const k of keys) {
      mesh.ensureTopo();
      const e = mesh.getEdge(k);
      if (!e || e.faces.length !== 2) continue;
      const f0 = mesh.getFace(e.faces[0]);
      const f1 = mesh.getFace(e.faces[1]);
      if (!f0 || !f1 || f0.id === f1.id) continue;

      // Find shared edge index in f0 and f1
      const n0 = f0.verts.length, n1 = f1.verts.length;
      let idx0 = -1, idx1 = -1;
      for (let i = 0; i < n0; i++) {
        if (edgeKey(f0.verts[i], f0.verts[(i + 1) % n0]) === k) { idx0 = i; break; }
      }
      for (let i = 0; i < n1; i++) {
        if (edgeKey(f1.verts[i], f1.verts[(i + 1) % n1]) === k) { idx1 = i; break; }
      }
      if (idx0 === -1 || idx1 === -1) continue;

      // Merge f0 and f1: walk f0 from (idx0+1) around to idx0, then f1 from (idx1+2) around to (idx1-1)
      const merged: number[] = [];
      for (let s = 1; s <= n0 - 1; s++) merged.push(f0.verts[(idx0 + s) % n0]);
      // Ensure orientation matches
      const a0 = f0.verts[idx0];
      const b0 = f0.verts[(idx0 + 1) % n0];
      if (f1.verts[idx1] === b0 && f1.verts[(idx1 + 1) % n1] === a0) {
        for (let s = 1; s <= n1 - 1; s++) merged.push(f1.verts[(idx1 + s) % n1]);
      } else {
        // Reversed face winding
        for (let s = 1; s <= n1 - 1; s++) merged.push(f1.verts[(idx1 - s + n1) % n1]);
      }

      // Deduplicate consecutive identical vertices
      const clean: number[] = [];
      for (const vid of merged) {
        if (clean.length === 0 || clean[clean.length - 1] !== vid) clean.push(vid);
      }
      if (clean.length > 1 && clean[0] === clean[clean.length - 1]) clean.pop();

      if (clean.length >= 3) {
        mesh.faces = mesh.faces.filter(f => f.id !== f0.id && f.id !== f1.id);
        mesh.addFace(clean, undefined, f0.matIndex);
        changed = true;
      }
    }
    mesh.selectedEdges.clear();
  } else if (mode === 'point') {
    for (const vid of Array.from(mesh.selectedVerts)) {
      const fids = Array.from(mesh.getVertFaces(vid));
      if (fids.length === 0) continue;
      for (const fid of fids) {
        const f = mesh.getFace(fid);
        if (!f || f.verts.length <= 3) continue;
        const idx = f.verts.indexOf(vid);
        if (idx !== -1) {
          f.verts.splice(idx, 1);
          f.uvs.splice(idx, 1);
          changed = true;
        }
      }
    }
    mesh.selectedVerts.clear();
  }

  if (changed) mesh.cleanupOrphanVerts();
  return changed;
}

/**
 * Cinema 4D Weld (M~Q): merges all selected vertices into their average point.
 */
export function weldSelectedVertices(mesh: PolyMesh, mode: ComponentMode): boolean {
  mesh.ensureTopo();
  const vids = Array.from(mesh.getSelectedVertexIds(mode));
  if (vids.length < 2) return false;
  let cx = 0, cy = 0, cz = 0;
  for (const vid of vids) {
    const p = mesh.getVertex(vid)!.pos;
    cx += p[0]; cy += p[1]; cz += p[2];
  }
  const keepId = vids[0];
  mesh.getVertex(keepId)!.pos = [cx / vids.length, cy / vids.length, cz / vids.length];
  const removeSet = new Set(vids.slice(1));

  const nextFaces: PolyFace[] = [];
  for (const f of mesh.faces) {
    const remapped: number[] = [];
    const remappedUVs: Vec2[] = [];
    for (let i = 0; i < f.verts.length; i++) {
      const vid = removeSet.has(f.verts[i]) ? keepId : f.verts[i];
      if (remapped.length === 0 || remapped[remapped.length - 1] !== vid) {
        remapped.push(vid);
        remappedUVs.push(f.uvs[i] ?? [0, 0]);
      }
    }
    if (remapped.length > 1 && remapped[0] === remapped[remapped.length - 1]) {
      remapped.pop();
      remappedUVs.pop();
    }
    if (new Set(remapped).size >= 3) {
      f.verts = remapped;
      f.uvs = remappedUVs;
      nextFaces.push(f);
    }
  }
  mesh.faces = nextFaces;
  mesh.selectedVerts = new Set([keepId]);
  mesh.cleanupOrphanVerts();
  return true;
}

/**
 * Cinema 4D Optimize (U~O): merges vertices within tolerance and removes degenerate faces/unused points.
 */
export function optimizeMesh(mesh: PolyMesh, tolerance = 0.005): number {
  mesh.ensureTopo();
  const tol = Math.max(1e-6, tolerance);
  const remap = new Map<number, number>();
  const kept: { id: number; pos: Vec3 }[] = [];
  let merged = 0;

  for (const v of mesh.vertices) {
    let found: number | null = null;
    for (const k of kept) {
      if (v3Dist(v.pos, k.pos) <= tol) {
        found = k.id;
        break;
      }
    }
    if (found !== null) {
      remap.set(v.id, found);
      merged++;
    } else {
      kept.push(v);
      remap.set(v.id, v.id);
    }
  }

  const nextFaces: PolyFace[] = [];
  for (const f of mesh.faces) {
    const verts: number[] = [];
    const uvs: Vec2[] = [];
    for (let i = 0; i < f.verts.length; i++) {
      const nv = remap.get(f.verts[i]) ?? f.verts[i];
      if (verts.length === 0 || verts[verts.length - 1] !== nv) {
        verts.push(nv);
        uvs.push(f.uvs[i] ?? [0, 0]);
      }
    }
    if (verts.length > 1 && verts[0] === verts[verts.length - 1]) {
      verts.pop();
      uvs.pop();
    }
    if (new Set(verts).size >= 3) {
      f.verts = verts;
      f.uvs = uvs;
      nextFaces.push(f);
    }
  }
  mesh.faces = nextFaces;
  mesh.cleanupOrphanVerts();
  return merged;
}

/**
 * Cinema 4D Subdivide (U~S): Smooth (Catmull-Clark) or Linear subdivision.
 */
export function subdivideMesh(mesh: PolyMesh, smooth = false): boolean {
  if (mesh.faces.length === 0) return false;
  if (smooth) {
    const res = applyCatmullClark(mesh, 1);
    mesh.nextVertId = res.nextVertId;
    mesh.nextFaceId = res.nextFaceId;
    mesh.vertices = res.vertices;
    mesh.faces = res.faces;
    mesh.creasedEdges = res.creasedEdges;
    mesh.deselectAll();
    mesh.markDirty();
    return true;
  }

  // Linear subdivision (keeps hard-surface sharp planes while quadrupling quad density!)
  mesh.ensureTopo();
  const edgeMid = new Map<string, number>();
  for (const [k, e] of mesh.getEdges()) {
    const pa = mesh.getVertex(e.a)!.pos;
    const pb = mesh.getVertex(e.b)!.pos;
    edgeMid.set(k, mesh.addVertex((pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5, (pa[2] + pb[2]) * 0.5));
  }

  const origFaces = [...mesh.faces];
  mesh.faces = [];
  for (const f of origFaces) {
    const center = mesh.computeFaceCenter(f);
    const cid = mesh.addVertex(center[0], center[1], center[2]);
    const uvC: Vec2 = [
      f.uvs.reduce((s, u) => s + u[0], 0) / f.uvs.length,
      f.uvs.reduce((s, u) => s + u[1], 0) / f.uvs.length,
    ];
    const n = f.verts.length;
    for (let i = 0; i < n; i++) {
      const vc = f.verts[i];
      const vn = f.verts[(i + 1) % n];
      const vp = f.verts[(i - 1 + n) % n];
      const mNext = edgeMid.get(edgeKey(vc, vn))!;
      const mPrev = edgeMid.get(edgeKey(vp, vc))!;
      const uvc = f.uvs[i] ?? [0, 0];
      const uvn = f.uvs[(i + 1) % n] ?? [0, 0];
      const uvp = f.uvs[(i - 1 + n) % n] ?? [0, 0];
      mesh.addFace(
        [vc, mNext, cid, mPrev],
        [
          uvc,
          [(uvc[0] + uvn[0]) * 0.5, (uvc[1] + uvn[1]) * 0.5],
          uvC,
          [(uvc[0] + uvp[0]) * 0.5, (uvc[1] + uvp[1]) * 0.5],
        ],
        f.matIndex
      );
    }
  }
  mesh.deselectAll();
  mesh.markDirty();
  return true;
}

/**
 * Hard-Surface Thicken / Solidify: gives open shells clean solid wall thickness.
 */
export function solidifyMesh(mesh: PolyMesh, thickness = 0.15): boolean {
  mesh.ensureTopo();
  if (mesh.faces.length === 0) return false;
  const origFaces = mesh.faces.map(f => ({ verts: [...f.verts], uvs: f.uvs.map(u => [u[0], u[1]] as Vec2), matIndex: f.matIndex }));
  const vertNorm = new Map<number, Vec3>();
  for (const f of mesh.faces) {
    const fn = mesh.computeFaceNormal(f);
    for (const vid of f.verts) vertNorm.set(vid, v3Add(vertNorm.get(vid) ?? [0, 0, 0], fn));
  }

  const dupMap = new Map<number, number>();
  for (const v of mesh.vertices) {
    const n = v3Norm(vertNorm.get(v.id) ?? [0, 1, 0]);
    const np = v3Add(v.pos, v3Scale(n, -thickness));
    dupMap.set(v.id, mesh.addVertex(np[0], np[1], np[2]));
  }

  // Collect open boundary directed edges before adding backshell
  const boundary: { a: number; b: number; matIndex: number }[] = [];
  for (const [, e] of mesh.getEdges()) {
    if (e.faces.length !== 1) continue;
    const f = mesh.getFace(e.faces[0])!;
    for (let i = 0; i < f.verts.length; i++) {
      const a = f.verts[i], b = f.verts[(i + 1) % f.verts.length];
      if (edgeKey(a, b) === e.key) {
        boundary.push({ a, b, matIndex: f.matIndex });
        break;
      }
    }
  }

  // Add inner shell (reversed winding)
  for (const ofa of origFaces) {
    mesh.addFace(ofa.verts.map(vid => dupMap.get(vid)!).reverse(), [...ofa.uvs].reverse(), ofa.matIndex);
  }

  // Stitch boundary rim
  for (const b of boundary) {
    mesh.addFace([b.b, b.a, dupMap.get(b.a)!, dupMap.get(b.b)!], undefined, b.matIndex);
  }

  mesh.markDirty();
  return true;
}

export function deleteSelectedComponents(mesh: PolyMesh, mode: ComponentMode): boolean {
  mesh.ensureTopo();
  const prevFaceCount = mesh.faces.length;
  if (mode === 'polygon') {
    if (mesh.selectedFaces.size === 0) return false;
    mesh.faces = mesh.faces.filter(f => !mesh.selectedFaces.has(f.id));
    mesh.selectedFaces.clear();
  } else if (mode === 'edge') {
    if (mesh.selectedEdges.size === 0) return false;
    const removeFaces = new Set<number>();
    for (const k of mesh.selectedEdges) {
      const e = mesh.getEdge(k);
      if (e) for (const fid of e.faces) removeFaces.add(fid);
    }
    mesh.faces = mesh.faces.filter(f => !removeFaces.has(f.id));
    mesh.selectedEdges.clear();
  } else if (mode === 'point') {
    if (mesh.selectedVerts.size === 0) return false;
    mesh.faces = mesh.faces.filter(f => !f.verts.some(v => mesh.selectedVerts.has(v)));
    mesh.selectedVerts.clear();
  }
  mesh.cleanupOrphanVerts();
  return mesh.faces.length !== prevFaceCount;
}

export function flipNormals(mesh: PolyMesh): boolean {
  const targets = mesh.selectedFaces.size > 0
    ? mesh.faces.filter(f => mesh.selectedFaces.has(f.id))
    : mesh.faces;
  if (targets.length === 0) return false;
  for (const f of targets) {
    f.verts.reverse();
    f.uvs.reverse();
  }
  mesh.markDirty();
  return true;
}

export function triangulateMesh(mesh: PolyMesh): boolean {
  const targets = mesh.selectedFaces.size > 0
    ? new Set(mesh.selectedFaces)
    : new Set(mesh.faces.map(f => f.id));
  const nextFaces: PolyFace[] = [];
  let changed = false;
  for (const f of mesh.faces) {
    if (!targets.has(f.id) || f.verts.length <= 3) {
      nextFaces.push(f);
      continue;
    }
    changed = true;
    for (let i = 1; i < f.verts.length - 1; i++) {
      nextFaces.push({
        id: mesh.nextFaceId++,
        verts: [f.verts[0], f.verts[i], f.verts[i + 1]],
        uvs: [f.uvs[0], f.uvs[i], f.uvs[i + 1]],
        matIndex: f.matIndex,
      });
    }
  }
  if (changed) {
    mesh.faces = nextFaces;
    mesh.selectedFaces.clear();
    mesh.markDirty();
  }
  return changed;
}

export function pokeFaces(mesh: PolyMesh): boolean {
  mesh.ensureTopo();
  const targets = mesh.selectedFaces.size > 0
    ? new Set(mesh.selectedFaces)
    : new Set(mesh.faces.map(f => f.id));
  if (targets.size === 0) return false;
  const origFaces = [...mesh.faces];
  mesh.faces = [];
  for (const f of origFaces) {
    if (!targets.has(f.id)) {
      mesh.faces.push(f);
      continue;
    }
    const c = mesh.computeFaceCenter(f);
    const cid = mesh.addVertex(c[0], c[1], c[2]);
    const uvC: Vec2 = [
      f.uvs.reduce((s, u) => s + u[0], 0) / f.uvs.length,
      f.uvs.reduce((s, u) => s + u[1], 0) / f.uvs.length,
    ];
    for (let i = 0; i < f.verts.length; i++) {
      const j = (i + 1) % f.verts.length;
      mesh.addFace([f.verts[i], f.verts[j], cid], [f.uvs[i], f.uvs[j], uvC], f.matIndex);
    }
  }
  mesh.selectedFaces.clear();
  mesh.markDirty();
  return true;
}

export function toggleCreaseSelectedEdges(mesh: PolyMesh): boolean {
  if (mesh.selectedEdges.size === 0) return false;
  const allCreased = Array.from(mesh.selectedEdges).every(k => mesh.creasedEdges.has(k));
  for (const k of mesh.selectedEdges) {
    if (allCreased) mesh.creasedEdges.delete(k);
    else mesh.creasedEdges.add(k);
  }
  mesh.version++;
  return true;
}

import { Vec2, Vec3, v3Add, v3Copy, v3Scale } from './math';
import { PolyMesh, edgeKey } from './polymesh';

/**
 * True Catmull-Clark Subdivision Surface (Cinema 4D SDS / HyperNURBS).
 * Preserves UVs, material IDs, and clean boundary curves.
 */
export function applyCatmullClark(source: PolyMesh, levels: number): PolyMesh {
  let current = source;
  const clamped = Math.max(0, Math.min(3, Math.round(levels)));
  for (let lvl = 0; lvl < clamped; lvl++) {
    current = catmullClarkStep(current);
  }
  return current;
}

function catmullClarkStep(src: PolyMesh): PolyMesh {
  src.ensureTopo();
  const out = new PolyMesh();
  const edges = src.getEdges();

  // 1. Face points
  const facePointPos = new Map<number, Vec3>();
  const facePointId = new Map<number, number>();
  const facePointUV = new Map<number, Vec2>();

  for (const f of src.faces) {
    let x = 0, y = 0, z = 0, u = 0, v = 0;
    const n = f.verts.length;
    for (let i = 0; i < n; i++) {
      const p = src.getVertex(f.verts[i])!.pos;
      x += p[0]; y += p[1]; z += p[2];
      u += f.uvs[i]?.[0] ?? 0;
      v += f.uvs[i]?.[1] ?? 0;
    }
    const fp: Vec3 = [x / n, y / n, z / n];
    facePointPos.set(f.id, fp);
    facePointId.set(f.id, out.addVertex(fp[0], fp[1], fp[2]));
    facePointUV.set(f.id, [u / n, v / n]);
  }

  // 2. Edge points
  const edgeMidPos = new Map<string, Vec3>();
  const edgePointId = new Map<string, number>();

  for (const [k, e] of edges) {
    const pa = src.getVertex(e.a)!.pos;
    const pb = src.getVertex(e.b)!.pos;
    const mid: Vec3 = [(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5, (pa[2] + pb[2]) * 0.5];
    edgeMidPos.set(k, mid);

    if (e.faces.length === 2 && !src.creasedEdges.has(k)) {
      const fp0 = facePointPos.get(e.faces[0])!;
      const fp1 = facePointPos.get(e.faces[1])!;
      const ep: Vec3 = [
        (pa[0] + pb[0] + fp0[0] + fp1[0]) * 0.25,
        (pa[1] + pb[1] + fp0[1] + fp1[1]) * 0.25,
        (pa[2] + pb[2] + fp0[2] + fp1[2]) * 0.25,
      ];
      edgePointId.set(k, out.addVertex(ep[0], ep[1], ep[2]));
    } else {
      // Boundary or creased edge stays sharp along edge midpoint
      edgePointId.set(k, out.addVertex(mid[0], mid[1], mid[2]));
    }
  }

  // 3. Updated original vertices
  const vertNewId = new Map<number, number>();
  for (const v of src.vertices) {
    const incEdges = Array.from(src.getVertEdges(v.id));
    const incFaces = Array.from(src.getVertFaces(v.id));
    const boundaryEdges = incEdges.filter(k => {
      const e = edges.get(k);
      return e && (e.faces.length < 2 || src.creasedEdges.has(k));
    });

    let newPos: Vec3;
    if (boundaryEdges.length >= 2) {
      if (boundaryEdges.length === 2) {
        const m0 = edgeMidPos.get(boundaryEdges[0])!;
        const m1 = edgeMidPos.get(boundaryEdges[1])!;
        newPos = [
          v.pos[0] * 0.5 + (m0[0] + m1[0]) * 0.25,
          v.pos[1] * 0.5 + (m0[1] + m1[1]) * 0.25,
          v.pos[2] * 0.5 + (m0[2] + m1[2]) * 0.25,
        ];
      } else {
        // Corner vertex with 3+ sharp edges stays pinned
        newPos = v3Copy(v.pos);
      }
    } else if (incFaces.length > 0 && incEdges.length > 0) {
      const n = incFaces.length;
      let fx = 0, fy = 0, fz = 0;
      for (const fid of incFaces) {
        const fp = facePointPos.get(fid)!;
        fx += fp[0]; fy += fp[1]; fz += fp[2];
      }
      fx /= n; fy /= n; fz /= n;

      let rx = 0, ry = 0, rz = 0;
      for (const ek of incEdges) {
        const em = edgeMidPos.get(ek)!;
        rx += em[0]; ry += em[1]; rz += em[2];
      }
      rx /= incEdges.length; ry /= incEdges.length; rz /= incEdges.length;

      newPos = [
        (fx + 2 * rx + (n - 3) * v.pos[0]) / n,
        (fy + 2 * ry + (n - 3) * v.pos[1]) / n,
        (fz + 2 * rz + (n - 3) * v.pos[2]) / n,
      ];
    } else {
      newPos = v3Copy(v.pos);
    }

    vertNewId.set(v.id, out.addVertex(newPos[0], newPos[1], newPos[2]));
  }

  // 4. Create subdivided quads (one per face corner)
  for (const f of src.faces) {
    const n = f.verts.length;
    const fpId = facePointId.get(f.id)!;
    const fpUV = facePointUV.get(f.id)!;
    for (let i = 0; i < n; i++) {
      const vCurr = f.verts[i];
      const vNext = f.verts[(i + 1) % n];
      const vPrev = f.verts[(i - 1 + n) % n];
      const uvCurr = f.uvs[i] ?? [0, 0];
      const uvNext = f.uvs[(i + 1) % n] ?? [0, 0];
      const uvPrev = f.uvs[(i - 1 + n) % n] ?? [0, 0];

      const eNextId = edgePointId.get(edgeKey(vCurr, vNext))!;
      const ePrevId = edgePointId.get(edgeKey(vPrev, vCurr))!;
      const uvNextMid: Vec2 = [(uvCurr[0] + uvNext[0]) * 0.5, (uvCurr[1] + uvNext[1]) * 0.5];
      const uvPrevMid: Vec2 = [(uvCurr[0] + uvPrev[0]) * 0.5, (uvCurr[1] + uvPrev[1]) * 0.5];

      out.addFace(
        [vertNewId.get(vCurr)!, eNextId, fpId, ePrevId],
        [uvCurr, uvNextMid, fpUV, uvPrevMid],
        f.matIndex
      );
    }
  }

  // Preserve creased edges across subdivision
  for (const k of src.creasedEdges) {
    const e = edges.get(k);
    if (!e) continue;
    const ep = edgePointId.get(k);
    const va = vertNewId.get(e.a);
    const vb = vertNewId.get(e.b);
    if (ep && va && vb) {
      out.creasedEdges.add(edgeKey(va, ep));
      out.creasedEdges.add(edgeKey(ep, vb));
    }
  }

  return out;
}

/**
 * Cinema 4D Symmetry Generator.
 * Mirrors geometry across X (ZY plane), Y (XZ plane), or Z (XY plane) with weld tolerance.
 */
export function applySymmetry(
  source: PolyMesh,
  plane: 'ZY' | 'XZ' | 'XY' = 'ZY',
  weldTolerance = 0.02
): PolyMesh {
  const axis = plane === 'ZY' ? 0 : plane === 'XZ' ? 1 : 2;
  const out = new PolyMesh();
  const origMap = new Map<number, number>();
  const mirrorMap = new Map<number, number>();

  for (const v of source.vertices) {
    const p = v3Copy(v.pos);
    const onPlane = Math.abs(p[axis]) <= weldTolerance;
    if (onPlane) p[axis] = 0;
    const id1 = out.addVertex(p[0], p[1], p[2]);
    origMap.set(v.id, id1);
    if (onPlane) {
      mirrorMap.set(v.id, id1);
    } else {
      const mp = v3Copy(p);
      mp[axis] = -mp[axis];
      const id2 = out.addVertex(mp[0], mp[1], mp[2]);
      mirrorMap.set(v.id, id2);
    }
  }

  for (const f of source.faces) {
    // Original face
    out.addFace(
      f.verts.map(vid => origMap.get(vid)!),
      f.uvs,
      f.matIndex
    );
    // Mirrored face (reversed winding so normals stay outward!)
    const mVerts = f.verts.map(vid => mirrorMap.get(vid)!).reverse();
    const mUVs = [...f.uvs].reverse();
    // Skip degenerate face that lies entirely on mirror plane
    const unique = new Set(mVerts);
    if (unique.size >= 3) {
      out.addFace(mVerts, mUVs, f.matIndex);
    }
  }

  return out;
}

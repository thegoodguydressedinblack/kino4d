import {
  Vec2,
  Vec3,
  v3Add,
  v3Copy,
  v3Cross,
  v3Dot,
  v3Len,
  v3Lerp,
  v3Norm,
  v3Scale,
  v3Sub,
} from './math';
import { PolyMesh } from './polymesh';

export type SplinePreset =
  | 'circle'
  | 'rectangle'
  | 'star'
  | 'nside'
  | 'arc'
  | 'helix'
  | 'cogwheel'
  | 'profile_l'
  | 'custom';

export type SplineInterpolation = 'linear' | 'catmull' | 'bspline';
export type SplinePlane = 'XY' | 'ZY' | 'XZ';

export interface SplineParams {
  preset: SplinePreset;
  plane: SplinePlane;
  closed: boolean;
  interpolation: SplineInterpolation;
  subdivisions: number; // intermediate points per segment (for custom/smooth)
  // Parametric fields
  radius: number;
  innerRadius: number;
  width: number;
  height: number;
  rounding: number;
  points: number;       // star points / n-side sides / cogwheel teeth
  startAngle: number;   // degrees
  endAngle: number;     // degrees
  endRadius: number;    // helix end radius
  helixHeight: number;
  segments: number;     // resolution of parametric curve
}

export interface SplinePoint {
  id: number;
  pos: Vec3;
}

export interface SerializedSpline {
  params: SplineParams;
  customPoints: SplinePoint[];
  nextPointId: number;
}

export function defaultSplineParams(preset: SplinePreset): SplineParams {
  const base: SplineParams = {
    preset,
    plane: 'XY',
    closed: true,
    interpolation: 'catmull',
    subdivisions: 6,
    radius: 1.0,
    innerRadius: 0.45,
    width: 2.0,
    height: 1.4,
    rounding: 0.15,
    points: 6,
    startAngle: 0,
    endAngle: 270,
    endRadius: 0.8,
    helixHeight: 2.4,
    segments: 36,
  };
  if (preset === 'arc') {
    base.closed = false;
    base.segments = 24;
  } else if (preset === 'helix') {
    base.closed = false;
    base.radius = 0.8;
    base.endRadius = 0.8;
    base.startAngle = 0;
    base.endAngle = 1080;
    base.helixHeight = 2.6;
    base.segments = 72;
  } else if (preset === 'star') {
    base.points = 5;
    base.radius = 1.2;
    base.innerRadius = 0.5;
    base.interpolation = 'linear';
  } else if (preset === 'nside') {
    base.points = 6;
    base.radius = 1.0;
    base.interpolation = 'linear';
  } else if (preset === 'cogwheel') {
    base.points = 12;
    base.radius = 1.2;
    base.innerRadius = 0.92;
    base.interpolation = 'linear';
  } else if (preset === 'profile_l') {
    base.width = 1.0;
    base.height = 1.0;
    base.innerRadius = 0.22; // wall thickness
    base.interpolation = 'linear';
  } else if (preset === 'custom') {
    base.closed = false;
    base.interpolation = 'catmull';
    base.subdivisions = 8;
  }
  return base;
}

function mapPlane(x: number, y: number, plane: SplinePlane, z = 0): Vec3 {
  if (plane === 'XY') return [x, y, z];
  if (plane === 'ZY') return [z, y, x];
  return [x, z, y]; // XZ
}

/** Generate control points for any parametric Cinema 4D Spline */
export function generateSplineControlPoints(p: SplineParams): { pts: Vec3[]; closed: boolean } {
  const pts: Vec3[] = [];
  const deg = Math.PI / 180;

  switch (p.preset) {
    case 'circle': {
      const segs = Math.max(6, Math.min(128, Math.round(p.segments)));
      const r = Math.max(0.02, p.radius);
      for (let i = 0; i < segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        pts.push(mapPlane(Math.cos(a) * r, Math.sin(a) * r, p.plane));
      }
      return { pts, closed: true };
    }
    case 'rectangle': {
      const hw = Math.max(0.05, p.width) / 2;
      const hh = Math.max(0.05, p.height) / 2;
      const r = Math.max(0, Math.min(p.rounding, hw * 0.95, hh * 0.95));
      if (r < 0.005) {
        pts.push(
          mapPlane(-hw, -hh, p.plane),
          mapPlane(hw, -hh, p.plane),
          mapPlane(hw, hh, p.plane),
          mapPlane(-hw, hh, p.plane)
        );
      } else {
        const arcSegs = 5;
        const corners: [number, number, number][] = [
          [hw - r, -hh + r, -Math.PI / 2],
          [hw - r, hh - r, 0],
          [-hw + r, hh - r, Math.PI / 2],
          [-hw + r, -hh + r, Math.PI],
        ];
        for (const [cx, cy, startA] of corners) {
          for (let i = 0; i <= arcSegs; i++) {
            const a = startA + (i / arcSegs) * (Math.PI / 2);
            pts.push(mapPlane(cx + Math.cos(a) * r, cy + Math.sin(a) * r, p.plane));
          }
        }
      }
      return { pts, closed: true };
    }
    case 'star': {
      const cnt = Math.max(3, Math.min(32, Math.round(p.points)));
      const rOut = Math.max(0.05, p.radius);
      const rIn = Math.max(0.02, p.innerRadius);
      for (let i = 0; i < cnt * 2; i++) {
        const a = (i / (cnt * 2)) * Math.PI * 2 + Math.PI / 2;
        const r = i % 2 === 0 ? rOut : rIn;
        pts.push(mapPlane(Math.cos(a) * r, Math.sin(a) * r, p.plane));
      }
      return { pts, closed: true };
    }
    case 'nside': {
      const cnt = Math.max(3, Math.min(32, Math.round(p.points)));
      const r = Math.max(0.05, p.radius);
      for (let i = 0; i < cnt; i++) {
        const a = (i / cnt) * Math.PI * 2 + Math.PI / 2;
        pts.push(mapPlane(Math.cos(a) * r, Math.sin(a) * r, p.plane));
      }
      return { pts, closed: true };
    }
    case 'arc': {
      const segs = Math.max(4, Math.min(128, Math.round(p.segments)));
      const r = Math.max(0.05, p.radius);
      const a0 = p.startAngle * deg;
      const a1 = p.endAngle * deg;
      for (let i = 0; i <= segs; i++) {
        const a = a0 + (i / segs) * (a1 - a0);
        pts.push(mapPlane(Math.cos(a) * r, Math.sin(a) * r, p.plane));
      }
      return { pts, closed: p.closed };
    }
    case 'helix': {
      const segs = Math.max(8, Math.min(256, Math.round(p.segments)));
      const a0 = p.startAngle * deg;
      const a1 = p.endAngle * deg;
      const r0 = Math.max(0.02, p.radius);
      const r1 = Math.max(0.02, p.endRadius);
      for (let i = 0; i <= segs; i++) {
        const t = i / segs;
        const a = a0 + t * (a1 - a0);
        const r = r0 + (r1 - r0) * t;
        const y = -p.helixHeight / 2 + t * p.helixHeight;
        pts.push([Math.cos(a) * r, y, Math.sin(a) * r]);
      }
      return { pts, closed: false };
    }
    case 'cogwheel': {
      const teeth = Math.max(4, Math.min(48, Math.round(p.points)));
      const rOut = Math.max(0.1, p.radius);
      const rIn = Math.max(0.05, Math.min(rOut * 0.96, p.innerRadius));
      const step = (Math.PI * 2) / teeth;
      for (let i = 0; i < teeth; i++) {
        const base = i * step;
        const a0 = base;
        const a1 = base + step * 0.22;
        const a2 = base + step * 0.34;
        const a3 = base + step * 0.66;
        const a4 = base + step * 0.78;
        pts.push(
          mapPlane(Math.cos(a0) * rIn, Math.sin(a0) * rIn, p.plane),
          mapPlane(Math.cos(a1) * rIn, Math.sin(a1) * rIn, p.plane),
          mapPlane(Math.cos(a2) * rOut, Math.sin(a2) * rOut, p.plane),
          mapPlane(Math.cos(a3) * rOut, Math.sin(a3) * rOut, p.plane),
          mapPlane(Math.cos(a4) * rIn, Math.sin(a4) * rIn, p.plane)
        );
      }
      return { pts, closed: true };
    }
    case 'profile_l': {
      const w = Math.max(0.1, p.width);
      const h = Math.max(0.1, p.height);
      const th = Math.max(0.03, Math.min(w * 0.45, h * 0.45, p.innerRadius));
      const ox = -w / 2, oy = -h / 2;
      pts.push(
        mapPlane(ox, oy, p.plane),
        mapPlane(ox + w, oy, p.plane),
        mapPlane(ox + w, oy + th, p.plane),
        mapPlane(ox + th, oy + th, p.plane),
        mapPlane(ox + th, oy + h, p.plane),
        mapPlane(ox, oy + h, p.plane)
      );
      return { pts, closed: true };
    }
    default:
      return { pts, closed: p.closed };
  }
}

/** Sample a spline with Linear, Catmull-Rom (Cubic), or B-Spline interpolation */
export function evaluateSplineCurve(
  controlPts: Vec3[],
  closed: boolean,
  interpolation: SplineInterpolation,
  subdivisions: number
): Vec3[] {
  const n = controlPts.length;
  if (n < 2) return controlPts.map(v3Copy);
  if (interpolation === 'linear' || n < 3 || subdivisions <= 1) {
    return controlPts.map(v3Copy);
  }

  const out: Vec3[] = [];
  const segCount = closed ? n : n - 1;
  const sub = Math.max(2, Math.min(24, Math.round(subdivisions)));

  const getP = (i: number): Vec3 => {
    if (closed) return controlPts[((i % n) + n) % n];
    return controlPts[Math.max(0, Math.min(n - 1, i))];
  };

  for (let s = 0; s < segCount; s++) {
    const p0 = getP(s - 1);
    const p1 = getP(s);
    const p2 = getP(s + 1);
    const p3 = getP(s + 2);
    const steps = (!closed && s === segCount - 1) ? sub : sub - 1;

    for (let k = 0; k <= steps; k++) {
      const t = k / sub;
      const t2 = t * t;
      const t3 = t2 * t;
      if (interpolation === 'bspline') {
        const b0 = ((1 - t) * (1 - t) * (1 - t)) / 6;
        const b1 = (3 * t3 - 6 * t2 + 4) / 6;
        const b2 = (-3 * t3 + 3 * t2 + 3 * t + 1) / 6;
        const b3 = t3 / 6;
        out.push([
          b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
          b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
          b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
        ]);
      } else {
        // Centripetal-style Catmull-Rom
        const pt: Vec3 = [0, 0, 0];
        for (let a = 0; a < 3; a++) {
          pt[a] = 0.5 * (
            (2 * p1[a]) +
            (-p0[a] + p2[a]) * t +
            (2 * p0[a] - 5 * p1[a] + 4 * p2[a] - p3[a]) * t2 +
            (-p0[a] + 3 * p1[a] - 3 * p2[a] + p3[a]) * t3
          );
        }
        out.push(pt);
      }
    }
  }
  return out;
}

/** Resample a polyline to exactly `targetCount` evenly spaced points (needed for Loft NURBS) */
export function resampleCurve(pts: Vec3[], closed: boolean, targetCount: number): Vec3[] {
  if (pts.length < 2 || targetCount < 3) return pts.map(v3Copy);
  const segs = closed ? pts.length : pts.length - 1;
  const cumLen: number[] = [0];
  let total = 0;
  for (let i = 0; i < segs; i++) {
    total += v3Len(v3Sub(pts[(i + 1) % pts.length], pts[i]));
    cumLen.push(total);
  }
  if (total < 1e-6) return Array.from({ length: targetCount }, () => v3Copy(pts[0]));

  const out: Vec3[] = [];
  const denom = closed ? targetCount : targetCount - 1;
  for (let k = 0; k < targetCount; k++) {
    const targetDist = (k / denom) * total;
    let idx = 0;
    while (idx < segs - 1 && cumLen[idx + 1] < targetDist) idx++;
    const segLen = cumLen[idx + 1] - cumLen[idx];
    const t = segLen > 1e-6 ? (targetDist - cumLen[idx]) / segLen : 0;
    out.push(v3Lerp(pts[idx], pts[(idx + 1) % pts.length], t));
  }
  return out;
}

// =========================================================================
// Cinema 4D NURBS Generators: Extrude, Lathe, Sweep, Loft!
// =========================================================================

export interface ExtrudeNurbsParams {
  offsetX: number;
  offsetY: number;
  offsetZ: number;
  subdivisions: number;
  caps: boolean;
  filletSize: number;
  filletSteps: number;
}

export function generateExtrudeNurbs(curve: Vec3[], closed: boolean, p: ExtrudeNurbsParams): PolyMesh {
  const mesh = new PolyMesh();
  if (curve.length < 2) return mesh;

  const offset: Vec3 = [p.offsetX, p.offsetY, p.offsetZ];
  const offLen = v3Len(offset);
  const dir: Vec3 = offLen > 1e-5 ? v3Scale(offset, 1 / offLen) : [0, 0, 1];
  const n = curve.length;

  // Compute centroid & average plane normal for bevel inset direction
  let cx = 0, cy = 0, cz = 0;
  for (const pt of curve) { cx += pt[0]; cy += pt[1]; cz += pt[2]; }
  const center: Vec3 = [cx / n, cy / n, cz / n];

  // Ensure consistent CCW winding relative to extrusion direction `dir`
  let signedDot = 0;
  for (let i = 0; i < n; i++) {
    const a = v3Sub(curve[i], center);
    const b = v3Sub(curve[(i + 1) % n], center);
    signedDot += v3Dot(v3Cross(a, b), dir);
  }
  const ordered = signedDot < 0 ? [...curve].reverse() : [...curve];

  // Build profile slices along extrusion (including start/end Fillet Bevel rings!)
  const fSize = closed && p.caps ? Math.max(0, Math.min(p.filletSize, offLen * 0.4)) : 0;
  const fSteps = fSize > 0.002 ? Math.max(1, Math.min(6, Math.round(p.filletSteps))) : 0;
  const midSteps = Math.max(1, Math.min(24, Math.round(p.subdivisions)));

  const slices: { zT: number; inset: number }[] = [];
  if (fSteps > 0) {
    for (let i = 0; i < fSteps; i++) {
      const a = (i / fSteps) * (Math.PI / 2);
      const zDist = (1 - Math.cos(a)) * fSize;
      const inDist = (1 - Math.sin(a)) * fSize;
      slices.push({ zT: zDist / Math.max(offLen, 1e-5), inset: inDist });
    }
  }
  const bodyStart = fSize / Math.max(offLen, 1e-5);
  const bodyEnd = 1 - bodyStart;
  for (let i = 0; i <= midSteps; i++) {
    slices.push({ zT: bodyStart + (i / midSteps) * (bodyEnd - bodyStart), inset: 0 });
  }
  if (fSteps > 0) {
    for (let i = 1; i <= fSteps; i++) {
      const a = (i / fSteps) * (Math.PI / 2);
      const zDist = offLen - fSize + Math.sin(a) * fSize;
      const inDist = (1 - Math.cos(a)) * fSize;
      slices.push({ zT: zDist / Math.max(offLen, 1e-5), inset: inDist });
    }
  }

  // Compute inward unit vector per vertex in curve plane
  const inwardDirs: Vec3[] = [];
  for (let i = 0; i < n; i++) {
    const prev = ordered[(i - 1 + n) % n];
    const curr = ordered[i];
    const next = ordered[(i + 1) % n];
    const e1 = v3Norm(v3Sub(curr, prev));
    const e2 = v3Norm(v3Sub(next, curr));
    const n1 = v3Norm(v3Cross(dir, e1));
    const n2 = v3Norm(v3Cross(dir, e2));
    const avg = v3Add(n1, n2);
    const l = v3Len(avg);
    if (l > 0.2) {
      const miter = Math.min(2.0, 2.0 / l);
      inwardDirs.push(v3Scale(v3Norm(avg), miter));
    } else {
      inwardDirs.push(v3Norm(v3Sub(center, curr)));
    }
  }

  const rings: number[][] = [];
  for (const sl of slices) {
    const ring: number[] = [];
    for (let i = 0; i < n; i++) {
      const basePt = v3Add(ordered[i], v3Scale(offset, sl.zT));
      const pt = sl.inset > 0 ? v3Add(basePt, v3Scale(inwardDirs[i], sl.inset)) : basePt;
      ring.push(mesh.addVertex(pt[0], pt[1], pt[2]));
    }
    rings.push(ring);
  }

  // Side quads
  const segCount = closed ? n : n - 1;
  for (let r = 0; r < rings.length - 1; r++) {
    const v0 = r / (rings.length - 1);
    const v1 = (r + 1) / (rings.length - 1);
    for (let i = 0; i < segCount; i++) {
      const j = (i + 1) % n;
      mesh.addFace(
        [rings[r][i], rings[r][j], rings[r + 1][j], rings[r + 1][i]],
        [[i / segCount, v0], [(i + 1) / segCount, v0], [(i + 1) / segCount, v1], [i / segCount, v1]]
      );
    }
  }

  // Start & End Caps
  if (closed && p.caps && n >= 3) {
    const startCap = [...rings[0]].reverse();
    const endCap = [...rings[rings.length - 1]];
    mesh.addFace(startCap);
    mesh.addFace(endCap);
  }
  return mesh;
}

export interface LatheNurbsParams {
  angle: number;       // 10..360 deg
  subdivisions: number;
  caps: boolean;
  flipNormals: boolean;
}

export function generateLatheNurbs(curve: Vec3[], closed: boolean, p: LatheNurbsParams): PolyMesh {
  const mesh = new PolyMesh();
  if (curve.length < 2) return mesh;

  const fullCircle = p.angle >= 359.5;
  const segs = Math.max(3, Math.min(72, Math.round(p.subdivisions)));
  const totalRad = (Math.max(10, Math.min(360, p.angle)) * Math.PI) / 180;
  const ringCount = fullCircle ? segs : segs + 1;
  const n = curve.length;

  const rings: number[][] = [];
  for (let s = 0; s < ringCount; s++) {
    const a = (s / segs) * totalRad;
    const ca = Math.cos(a), sa = Math.sin(a);
    const ring: number[] = [];
    for (let i = 0; i < n; i++) {
      const pt = curve[i];
      const rx = pt[0] * ca + pt[2] * sa;
      const rz = -pt[0] * sa + pt[2] * ca;
      ring.push(mesh.addVertex(rx, pt[1], rz));
    }
    rings.push(ring);
  }

  const profSegs = closed ? n : n - 1;
  for (let s = 0; s < segs; s++) {
    const ns = fullCircle ? (s + 1) % segs : s + 1;
    const u0 = s / segs, u1 = (s + 1) / segs;
    for (let i = 0; i < profSegs; i++) {
      const j = (i + 1) % n;
      const quad = p.flipNormals
        ? [rings[s][i], rings[ns][i], rings[ns][j], rings[s][j]]
        : [rings[s][i], rings[s][j], rings[ns][j], rings[ns][i]];
      mesh.addFace(quad, [[u0, i / profSegs], [u0, (i + 1) / profSegs], [u1, (i + 1) / profSegs], [u1, i / profSegs]]);
    }
  }

  if (!fullCircle && closed && p.caps && n >= 3) {
    mesh.addFace([...rings[0]].reverse());
    mesh.addFace([...rings[rings.length - 1]]);
  }
  return mesh;
}

export interface SweepNurbsParams {
  endScale: number;    // 0.05..3.0
  endRotation: number; // twist in degrees
  caps: boolean;
}

/**
 * Cinema 4D Sweep NURBS: Sweeps Child 0 (Profile) along Child 1 (Path) using Parallel Transport Framing!
 */
export function generateSweepNurbs(
  profile: Vec3[],
  profileClosed: boolean,
  path: Vec3[],
  pathClosed: boolean,
  p: SweepNurbsParams
): PolyMesh {
  const mesh = new PolyMesh();
  if (profile.length < 2 || path.length < 2) return mesh;

  const pn = path.length;
  const prn = profile.length;

  // Compute tangents along path
  const tangents: Vec3[] = [];
  for (let i = 0; i < pn; i++) {
    const prev = pathClosed ? path[(i - 1 + pn) % pn] : path[Math.max(0, i - 1)];
    const next = pathClosed ? path[(i + 1) % pn] : path[Math.min(pn - 1, i + 1)];
    tangents.push(v3Norm(v3Sub(next, prev)));
  }

  // Parallel Transport Frame (Bishop frame) — eliminates Frenet flip artifacts on straight/inflection segments!
  const t0 = tangents[0];
  let refUp: Vec3 = Math.abs(t0[1]) < 0.92 ? [0, 1, 0] : [1, 0, 0];
  let normal = v3Norm(v3Cross(refUp, t0));
  let binormal = v3Cross(t0, normal);

  const rings: number[][] = [];
  for (let i = 0; i < pn; i++) {
    const t = pn > 1 ? i / (pathClosed ? pn : pn - 1) : 0;
    if (i > 0) {
      const prevT = tangents[i - 1];
      const currT = tangents[i];
      const axis = v3Cross(prevT, currT);
      const axisLen = v3Len(axis);
      if (axisLen > 1e-5) {
        const angle = Math.acos(Math.max(-1, Math.min(1, v3Dot(prevT, currT))));
        const k = v3Scale(axis, 1 / axisLen);
        // Rodrigues rotation of `normal` around `k` by `angle`
        const c = Math.cos(angle), s = Math.sin(angle);
        const kDotN = v3Dot(k, normal);
        const kCrossN = v3Cross(k, normal);
        normal = v3Norm([
          normal[0] * c + kCrossN[0] * s + k[0] * kDotN * (1 - c),
          normal[1] * c + kCrossN[1] * s + k[1] * kDotN * (1 - c),
          normal[2] * c + kCrossN[2] * s + k[2] * kDotN * (1 - c),
        ]);
        binormal = v3Norm(v3Cross(currT, normal));
      }
    }

    const scale = 1 + (p.endScale - 1) * t;
    const twist = (p.endRotation * Math.PI / 180) * t;
    const ct = Math.cos(twist), st = Math.sin(twist);
    const uVec = v3Add(v3Scale(normal, ct), v3Scale(binormal, st));
    const vVec = v3Add(v3Scale(normal, -st), v3Scale(binormal, ct));

    const ring: number[] = [];
    const origin = path[i];
    for (let j = 0; j < prn; j++) {
      // Profile lies in XY plane (or uses x,y components)
      const px = profile[j][0] * scale;
      const py = profile[j][1] * scale;
      const wp = v3Add(origin, v3Add(v3Scale(uVec, px), v3Scale(vVec, py)));
      ring.push(mesh.addVertex(wp[0], wp[1], wp[2]));
    }
    rings.push(ring);
  }

  const pathSegs = pathClosed ? pn : pn - 1;
  const profSegs = profileClosed ? prn : prn - 1;
  for (let i = 0; i < pathSegs; i++) {
    const ni = (i + 1) % pn;
    const v0 = i / pathSegs, v1 = (i + 1) / pathSegs;
    for (let j = 0; j < profSegs; j++) {
      const nj = (j + 1) % prn;
      mesh.addFace(
        [rings[i][j], rings[i][nj], rings[ni][nj], rings[ni][j]],
        [[j / profSegs, v0], [(j + 1) / profSegs, v0], [(j + 1) / profSegs, v1], [j / profSegs, v1]]
      );
    }
  }

  if (!pathClosed && profileClosed && p.caps && prn >= 3) {
    mesh.addFace([...rings[0]].reverse());
    mesh.addFace([...rings[rings.length - 1]]);
  }
  return mesh;
}

export interface LoftNurbsParams {
  subdivU: number; // points around each cross-section
  subdivV: number; // interpolated slices between splines
  caps: boolean;
  closedLoop: boolean;
}

/**
 * Cinema 4D Loft NURBS: Skins a smooth quad surface across 2+ child Splines!
 */
export function generateLoftNurbs(
  splines: { pts: Vec3[]; closed: boolean }[],
  p: LoftNurbsParams
): PolyMesh {
  const mesh = new PolyMesh();
  if (splines.length < 2) return mesh;

  const isClosedProfile = splines[0].closed;
  const uCount = Math.max(4, Math.min(64, Math.round(p.subdivU)));
  const resampled = splines.map(s => resampleCurve(s.pts, s.closed, uCount));

  // Interpolate intermediate cross-sections along V using Catmull-Rom between splines
  const vSteps = Math.max(1, Math.min(12, Math.round(p.subdivV)));
  const allRingsPos: Vec3[][] = [];
  const m = resampled.length;
  const segCount = p.closedLoop ? m : m - 1;

  const getRing = (idx: number): Vec3[] => {
    if (p.closedLoop) return resampled[((idx % m) + m) % m];
    return resampled[Math.max(0, Math.min(m - 1, idx))];
  };

  for (let s = 0; s < segCount; s++) {
    const r0 = getRing(s - 1), r1 = getRing(s), r2 = getRing(s + 1), r3 = getRing(s + 2);
    const maxK = (!p.closedLoop && s === segCount - 1) ? vSteps : vSteps - 1;
    for (let k = 0; k <= maxK; k++) {
      const t = k / vSteps;
      const t2 = t * t, t3 = t2 * t;
      const ring: Vec3[] = [];
      for (let u = 0; u < uCount; u++) {
        const pt: Vec3 = [0, 0, 0];
        for (let a = 0; a < 3; a++) {
          pt[a] = 0.5 * (
            (2 * r1[u][a]) +
            (-r0[u][a] + r2[u][a]) * t +
            (2 * r0[u][a] - 5 * r1[u][a] + 4 * r2[u][a] - r3[u][a]) * t2 +
            (-r0[u][a] + 3 * r1[u][a] - 3 * r2[u][a] + r3[u][a]) * t3
          );
        }
        ring.push(pt);
      }
      allRingsPos.push(ring);
    }
  }

  const rings: number[][] = allRingsPos.map(r => r.map(pt => mesh.addVertex(pt[0], pt[1], pt[2])));
  const totalV = p.closedLoop ? rings.length : rings.length - 1;
  const uSegs = isClosedProfile ? uCount : uCount - 1;

  for (let v = 0; v < totalV; v++) {
    const nv = (v + 1) % rings.length;
    const vt0 = v / totalV, vt1 = (v + 1) / totalV;
    for (let u = 0; u < uSegs; u++) {
      const nu = (u + 1) % uCount;
      mesh.addFace(
        [rings[v][u], rings[v][nu], rings[nv][nu], rings[nv][u]],
        [[u / uSegs, vt0], [(u + 1) / uSegs, vt0], [(u + 1) / uSegs, vt1], [u / uSegs, vt1]]
      );
    }
  }

  if (!p.closedLoop && isClosedProfile && p.caps && uCount >= 3) {
    mesh.addFace([...rings[0]].reverse());
    mesh.addFace([...rings[rings.length - 1]]);
  }
  return mesh;
}

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Mat4 = Float32Array;

export const DEG2RAD = Math.PI / 180;
export const RAD2DEG = 180 / Math.PI;

export function v3(x = 0, y = 0, z = 0): Vec3 {
  return [x, y, z];
}

export function v3Copy(a: Vec3): Vec3 {
  return [a[0], a[1], a[2]];
}

export function v3Add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function v3Sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function v3Scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function v3Mul(a: Vec3, b: Vec3): Vec3 {
  return [a[0] * b[0], a[1] * b[1], a[2] * b[2]];
}

export function v3Dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function v3Cross(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function v3LenSq(a: Vec3): number {
  return a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
}

export function v3Len(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function v3Norm(a: Vec3): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]);
  return l > 1e-8 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 1, 0];
}

export function v3Lerp(a: Vec3, b: Vec3, t: number): Vec3 {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

export function v3Dist(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export function v3DistSq(a: Vec3, b: Vec3): number {
  const dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
}

export function v3Neg(a: Vec3): Vec3 {
  return [-a[0], -a[1], -a[2]];
}

export function m4Identity(): Mat4 {
  const m = new Float32Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}

export function m4Mul(a: Mat4, b: Mat4): Mat4 {
  const o = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
    o[col * 4]     = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
    o[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
    o[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    o[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return o;
}

export function m4Translate(x: number, y: number, z: number): Mat4 {
  const m = m4Identity();
  m[12] = x; m[13] = y; m[14] = z;
  return m;
}

export function m4Scale(x: number, y: number, z: number): Mat4 {
  const m = m4Identity();
  m[0] = x; m[5] = y; m[10] = z;
  return m;
}

export function m4RotateX(rad: number): Mat4 {
  const m = m4Identity(), c = Math.cos(rad), s = Math.sin(rad);
  m[5] = c; m[6] = s; m[9] = -s; m[10] = c;
  return m;
}

export function m4RotateY(rad: number): Mat4 {
  const m = m4Identity(), c = Math.cos(rad), s = Math.sin(rad);
  m[0] = c; m[2] = -s; m[8] = s; m[10] = c;
  return m;
}

export function m4RotateZ(rad: number): Mat4 {
  const m = m4Identity(), c = Math.cos(rad), s = Math.sin(rad);
  m[0] = c; m[1] = s; m[4] = -s; m[5] = c;
  return m;
}

/** Cinema 4D HPB (Heading=Y, Pitch=X, Bank=Z) rotation matrix in degrees */
export function m4FromHPB(hDeg: number, pDeg: number, bDeg: number): Mat4 {
  return m4Mul(m4Mul(m4RotateY(hDeg * DEG2RAD), m4RotateX(pDeg * DEG2RAD)), m4RotateZ(bDeg * DEG2RAD));
}

export function m4Compose(pos: Vec3, rotHPB: Vec3, scale: Vec3): Mat4 {
  const t = m4Translate(pos[0], pos[1], pos[2]);
  const r = m4FromHPB(rotHPB[0], rotHPB[1], rotHPB[2]);
  const s = m4Scale(scale[0], scale[1], scale[2]);
  return m4Mul(m4Mul(t, r), s);
}

export function m4RotateAxis(axis: Vec3, rad: number): Mat4 {
  const [x, y, z] = v3Norm(axis);
  const c = Math.cos(rad), s = Math.sin(rad), t = 1 - c;
  const m = m4Identity();
  m[0] = t * x * x + c;     m[4] = t * x * y - s * z; m[8]  = t * x * z + s * y;
  m[1] = t * x * y + s * z; m[5] = t * y * y + c;     m[9]  = t * y * z - s * x;
  m[2] = t * x * z - s * y; m[6] = t * y * z + s * x; m[10] = t * z * z + c;
  return m;
}

export function m4Invert(m: Mat4): Mat4 {
  const inv = new Float32Array(16);
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) return m4Identity();
  det = 1.0 / det;

  inv[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  inv[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  inv[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  inv[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  inv[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  inv[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  inv[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  inv[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  inv[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  inv[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  inv[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  inv[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  inv[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  inv[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  inv[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  inv[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return inv;
}

export function m4Perspective(fovYRad: number, aspect: number, near: number, far: number): Mat4 {
  const f = 1.0 / Math.tan(fovYRad / 2);
  const nf = 1 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (far + near) * nf;
  m[11] = -1;
  m[14] = 2 * far * near * nf;
  return m;
}

export function m4Ortho(left: number, right: number, bottom: number, top: number, near: number, far: number): Mat4 {
  const m = new Float32Array(16);
  const lr = 1 / (left - right);
  const bt = 1 / (bottom - top);
  const nf = 1 / (near - far);
  m[0] = -2 * lr;
  m[5] = -2 * bt;
  m[10] = 2 * nf;
  m[12] = (left + right) * lr;
  m[13] = (top + bottom) * bt;
  m[14] = (far + near) * nf;
  m[15] = 1;
  return m;
}

export function m4LookAt(eye: Vec3, target: Vec3, up: Vec3): Mat4 {
  const z = v3Norm(v3Sub(eye, target));
  let x = v3Cross(up, z);
  if (v3LenSq(x) < 1e-8) {
    x = v3Cross([0, 0, 1], z);
  }
  x = v3Norm(x);
  const y = v3Cross(z, x);
  const m = m4Identity();
  m[0] = x[0]; m[4] = x[1]; m[8]  = x[2]; m[12] = -v3Dot(x, eye);
  m[1] = y[0]; m[5] = y[1]; m[9]  = y[2]; m[13] = -v3Dot(y, eye);
  m[2] = z[0]; m[6] = z[1]; m[10] = z[2]; m[14] = -v3Dot(z, eye);
  return m;
}

export function m4TransformPoint(m: Mat4, p: Vec3): Vec3 {
  const x = p[0], y = p[1], z = p[2];
  const w = m[3] * x + m[7] * y + m[11] * z + m[15];
  const iw = Math.abs(w) > 1e-8 ? 1 / w : 1;
  return [
    (m[0] * x + m[4] * y + m[8]  * z + m[12]) * iw,
    (m[1] * x + m[5] * y + m[9]  * z + m[13]) * iw,
    (m[2] * x + m[6] * y + m[10] * z + m[14]) * iw,
  ];
}

export function m4TransformDir(m: Mat4, d: Vec3): Vec3 {
  const x = d[0], y = d[1], z = d[2];
  return [
    m[0] * x + m[4] * y + m[8]  * z,
    m[1] * x + m[5] * y + m[9]  * z,
    m[2] * x + m[6] * y + m[10] * z,
  ];
}

export function m4NormalMat3(m: Mat4): Float32Array {
  const inv = m4Invert(m);
  return new Float32Array([
    inv[0], inv[4], inv[8],
    inv[1], inv[5], inv[9],
    inv[2], inv[6], inv[10],
  ]);
}

export interface Ray {
  origin: Vec3;
  dir: Vec3;
}

/** Möller–Trumbore ray-triangle intersection, returns t > 0 or null */
export function rayTriangle(ray: Ray, a: Vec3, b: Vec3, c: Vec3, doubleSided = true): number | null {
  const e1 = v3Sub(b, a);
  const e2 = v3Sub(c, a);
  const h = v3Cross(ray.dir, e2);
  const det = v3Dot(e1, h);
  if (doubleSided ? Math.abs(det) < 1e-8 : det < 1e-8) return null;
  const invDet = 1 / det;
  const s = v3Sub(ray.origin, a);
  const u = invDet * v3Dot(s, h);
  if (u < -1e-5 || u > 1 + 1e-5) return null;
  const q = v3Cross(s, e1);
  const v = invDet * v3Dot(ray.dir, q);
  if (v < -1e-5 || u + v > 1 + 1e-5) return null;
  const t = invDet * v3Dot(e2, q);
  return t > 1e-5 ? t : null;
}

export function rayPlane(ray: Ray, planePoint: Vec3, planeNormal: Vec3): Vec3 | null {
  const denom = v3Dot(planeNormal, ray.dir);
  if (Math.abs(denom) < 1e-7) return null;
  const t = v3Dot(v3Sub(planePoint, ray.origin), planeNormal) / denom;
  if (t < 0) return null;
  return v3Add(ray.origin, v3Scale(ray.dir, t));
}

export function pointToSegment2D(px: number, py: number, ax: number, ay: number, bx: number, by: number): { dist: number; t: number } {
  const dx = bx - ax, dy = by - ay;
  const l2 = dx * dx + dy * dy;
  if (l2 < 1e-8) return { dist: Math.hypot(px - ax, py - ay), t: 0 };
  let t = ((px - ax) * dx + (py - ay) * dy) / l2;
  t = Math.max(0, Math.min(1, t));
  const cx = ax + t * dx, cy = ay + t * dy;
  return { dist: Math.hypot(px - cx, py - cy), t };
}

/** Closest parameter t on ray2 (axis line) to ray1 (mouse ray) */
export function closestPointOnAxis(ray: Ray, axisOrigin: Vec3, axisDir: Vec3): number {
  const w0 = v3Sub(ray.origin, axisOrigin);
  const a = v3Dot(ray.dir, ray.dir);
  const b = v3Dot(ray.dir, axisDir);
  const c = v3Dot(axisDir, axisDir);
  const d = v3Dot(ray.dir, w0);
  const e = v3Dot(axisDir, w0);
  const denom = a * c - b * b;
  if (Math.abs(denom) < 1e-7) return 0;
  return (a * e - b * d) / denom;
}

export function projectToScreen(
  worldPos: Vec3,
  viewProj: Mat4,
  vpX: number,
  vpY: number,
  vpW: number,
  vpH: number
): { x: number; y: number; z: number; visible: boolean } {
  const x = worldPos[0], y = worldPos[1], z = worldPos[2];
  const cx = viewProj[0] * x + viewProj[4] * y + viewProj[8]  * z + viewProj[12];
  const cy = viewProj[1] * x + viewProj[5] * y + viewProj[9]  * z + viewProj[13];
  const cz = viewProj[2] * x + viewProj[6] * y + viewProj[10] * z + viewProj[14];
  const cw = viewProj[3] * x + viewProj[7] * y + viewProj[11] * z + viewProj[15];
  if (cw <= 1e-6) return { x: -9999, y: -9999, z: 2, visible: false };
  const nx = cx / cw;
  const ny = cy / cw;
  const nz = cz / cw;
  return {
    x: vpX + (nx * 0.5 + 0.5) * vpW,
    y: vpY + (1 - (ny * 0.5 + 0.5)) * vpH,
    z: nz,
    visible: nz >= -1 && nz <= 1,
  };
}

export function screenToRay(
  clientX: number,
  clientY: number,
  vpX: number,
  vpY: number,
  vpW: number,
  vpH: number,
  invViewProj: Mat4
): Ray {
  const ndcX = ((clientX - vpX) / vpW) * 2 - 1;
  const ndcY = 1 - ((clientY - vpY) / vpH) * 2;
  const nearPt = m4TransformPoint(invViewProj, [ndcX, ndcY, -1]);
  const farPt = m4TransformPoint(invViewProj, [ndcX, ndcY, 1]);
  return {
    origin: nearPt,
    dir: v3Norm(v3Sub(farPt, nearPt)),
  };
}

export interface AABB {
  min: Vec3;
  max: Vec3;
}

export function emptyAABB(): AABB {
  return { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };
}

export function expandAABB(box: AABB, p: Vec3): void {
  if (p[0] < box.min[0]) box.min[0] = p[0];
  if (p[1] < box.min[1]) box.min[1] = p[1];
  if (p[2] < box.min[2]) box.min[2] = p[2];
  if (p[0] > box.max[0]) box.max[0] = p[0];
  if (p[1] > box.max[1]) box.max[1] = p[1];
  if (p[2] > box.max[2]) box.max[2] = p[2];
}

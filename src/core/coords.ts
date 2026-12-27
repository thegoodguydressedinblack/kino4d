import {
  Vec3,
  AABB,
  emptyAABB,
  expandAABB,
  m4Invert,
  m4RotateAxis,
  m4TransformDir,
  m4TransformPoint,
  v3Add,
  v3Copy,
  v3Sub,
  DEG2RAD,
} from './math';
import { ComponentMode } from './polymesh';
import { SceneManager, SceneNode } from './scene';

/** Cinema 4D default unit scale: 1 internal meter unit = 100 cm (default 2x2x2 cube = 200 x 200 x 200 cm!) */
export const UNIT_TO_CM = 100;
export const CM_TO_UNIT = 0.01;

export type CoordPosSpace = 'object_rel' | 'object_abs' | 'world';
export type CoordSizeMode = 'size' | 'size_plus' | 'scale';

export interface CoordManagerValues {
  enabled: boolean;
  isComponentMode: boolean;
  pos: Vec3;       // displayed in cm
  size: Vec3;      // displayed in cm (for size/size+) or factor (for scale)
  rot: Vec3;       // H, P, B in degrees
}

/**
 * Cinema 4D Formula Evaluator for ANY numeric field!
 * Supports: "200/2", "100+25", "+10", "*2", "sin(45)*100", "pi*50", etc.
 */
export function evalC4DFormula(expr: string, currentVal: number): number | null {
  const raw = expr.trim().replace(/,/g, '.').replace(/\s*(cm|mm|m|°|deg)\s*$/i, '');
  if (!raw) return null;

  // Shorthand relative operators like "+50", "*2", "/2"
  let normalized = raw;
  if (/^[*/]/.test(normalized)) {
    normalized = `${currentVal}${normalized}`;
  } else if (/^\+/.test(normalized) && !/^\+\d+(\.\d+)?$/.test(normalized)) {
    normalized = `${currentVal}${normalized}`;
  }

  // Whitelist safe math expressions
  const safe = normalized
    .replace(/\bpi\b/gi, String(Math.PI))
    .replace(/\bsin\s*\(/gi, 'Math.sin((Math.PI/180)*')
    .replace(/\bcos\s*\(/gi, 'Math.cos((Math.PI/180)*')
    .replace(/\btan\s*\(/gi, 'Math.tan((Math.PI/180)*')
    .replace(/\bsqrt\s*\(/gi, 'Math.sqrt(')
    .replace(/\babs\s*\(/gi, 'Math.abs(');

  // Reject anything outside numbers, operators, parens, Math.*
  const stripped = safe.replace(/Math\.(sin|cos|tan|sqrt|abs|PI)/g, '');
  if (/[^0-9+\-*/().\s eE]/.test(stripped)) return null;

  try {
    const val = Function(`"use strict"; return (${safe});`)();
    return typeof val === 'number' && Number.isFinite(val) ? val : null;
  } catch {
    return null;
  }
}

function computeSubtreeWorldAABB(scene: SceneManager, node: SceneNode, includeChildren: boolean): AABB {
  const box = emptyAABB();
  let hasAny = false;

  const visit = (n: SceneNode) => {
    const wm = scene.getWorldMatrix(n);
    const mesh = scene.getEvaluatedMesh(n);
    if (mesh && mesh.vertices.length > 0) {
      for (const v of mesh.vertices) {
        expandAABB(box, m4TransformPoint(wm, v.pos));
        hasAny = true;
      }
    } else if (n.kind === 'spline') {
      const sp = scene.getEvaluatedSpline(n);
      if (sp) {
        for (const pt of sp.sampledPts) {
          expandAABB(box, m4TransformPoint(wm, pt));
          hasAny = true;
        }
      }
    }
    if (includeChildren) {
      for (const cid of n.childrenIds) {
        const c = scene.nodes.get(cid);
        if (c) visit(c);
      }
    }
  };

  visit(node);
  if (!hasAny) {
    const p = m4TransformPoint(scene.getWorldMatrix(node), [0, 0, 0]);
    box.min = v3Copy(p);
    box.max = v3Copy(p);
  }
  return box;
}

function computeLocalBoundsSize(scene: SceneManager, node: SceneNode): Vec3 {
  const mesh = scene.getEvaluatedMesh(node);
  if (mesh && mesh.vertices.length > 0) {
    const b = mesh.computeBounds();
    return [
      (b.max[0] - b.min[0]) * Math.abs(node.scale[0]),
      (b.max[1] - b.min[1]) * Math.abs(node.scale[1]),
      (b.max[2] - b.min[2]) * Math.abs(node.scale[2]),
    ];
  }
  if (node.kind === 'spline') {
    const sp = scene.getEvaluatedSpline(node);
    if (sp && sp.sampledPts.length > 0) {
      const b = emptyAABB();
      for (const pt of sp.sampledPts) expandAABB(b, pt);
      return [
        (b.max[0] - b.min[0]) * Math.abs(node.scale[0]),
        (b.max[1] - b.min[1]) * Math.abs(node.scale[1]),
        (b.max[2] - b.min[2]) * Math.abs(node.scale[2]),
      ];
    }
  }
  return [0, 0, 0];
}

/**
 * Read current Coordinate Manager values for either the Active Object OR Active Component Selection!
 */
export function readCoordinateManager(
  scene: SceneManager,
  mode: ComponentMode,
  posSpace: CoordPosSpace,
  sizeMode: CoordSizeMode
): CoordManagerValues {
  const node = scene.getActiveNode();
  if (!node) {
    return { enabled: false, isComponentMode: false, pos: [0, 0, 0], size: [0, 0, 0], rot: [0, 0, 0] };
  }

  // Component mode (Points / Edges / Polygons) on editable PolyMesh or Custom Spline
  if (mode !== 'model') {
    const wm = scene.getWorldMatrix(node);
    const pts: Vec3[] = [];
    if (node.kind === 'poly' && node.polyMesh) {
      const vids = node.polyMesh.getSelectedVertexIds(mode);
      for (const vid of vids) {
        const v = node.polyMesh.getVertex(vid);
        if (v) pts.push(posSpace === 'world' ? m4TransformPoint(wm, v.pos) : v3Copy(v.pos));
      }
    } else if (node.kind === 'spline' && node.splineData && node.selectedSplinePts && mode === 'point') {
      for (const cp of node.splineData.customPoints) {
        if (node.selectedSplinePts.has(cp.id)) {
          pts.push(posSpace === 'world' ? m4TransformPoint(wm, cp.pos) : v3Copy(cp.pos));
        }
      }
    }

    if (pts.length === 0) {
      return { enabled: false, isComponentMode: true, pos: [0, 0, 0], size: [0, 0, 0], rot: [0, 0, 0] };
    }

    const box = emptyAABB();
    for (const p of pts) expandAABB(box, p);
    const center: Vec3 = [
      (box.min[0] + box.max[0]) * 0.5 * UNIT_TO_CM,
      (box.min[1] + box.max[1]) * 0.5 * UNIT_TO_CM,
      (box.min[2] + box.max[2]) * 0.5 * UNIT_TO_CM,
    ];
    const size: Vec3 = sizeMode === 'scale'
      ? [1, 1, 1]
      : [
          (box.max[0] - box.min[0]) * UNIT_TO_CM,
          (box.max[1] - box.min[1]) * UNIT_TO_CM,
          (box.max[2] - box.min[2]) * UNIT_TO_CM,
        ];
    // Component rotation in C4D Coordinate Manager is always relative (resets to 0° after Apply)
    return { enabled: true, isComponentMode: true, pos: center, size, rot: [0, 0, 0] };
  }

  // Model (Object) Mode
  const wm = scene.getWorldMatrix(node);
  const worldPos = m4TransformPoint(wm, [0, 0, 0]);
  const posUnits: Vec3 = posSpace === 'world' ? worldPos : node.pos;

  let sizeVal: Vec3;
  if (sizeMode === 'scale') {
    sizeVal = v3Copy(node.scale);
  } else if (sizeMode === 'size_plus') {
    const box = computeSubtreeWorldAABB(scene, node, true);
    sizeVal = [
      (box.max[0] - box.min[0]) * UNIT_TO_CM,
      (box.max[1] - box.min[1]) * UNIT_TO_CM,
      (box.max[2] - box.min[2]) * UNIT_TO_CM,
    ];
  } else {
    const loc = computeLocalBoundsSize(scene, node);
    sizeVal = [loc[0] * UNIT_TO_CM, loc[1] * UNIT_TO_CM, loc[2] * UNIT_TO_CM];
  }

  return {
    enabled: true,
    isComponentMode: false,
    pos: [posUnits[0] * UNIT_TO_CM, posUnits[1] * UNIT_TO_CM, posUnits[2] * UNIT_TO_CM],
    size: sizeVal,
    rot: v3Copy(node.rot),
  };
}

/**
 * Apply Coordinate Manager inputs to Active Object OR Active Component Selection!
 * In Component Mode:
 * - Changing Position shifts selection centroid to exact coordinate!
 * - Changing Size to 0 FLATTENS selected points/edges/polygons onto their center plane (iconic C4D workflow)!
 * - Changing Rotation rotates selected components by relative H/P/B around centroid!
 */
export function applyCoordinateManager(
  scene: SceneManager,
  mode: ComponentMode,
  posSpace: CoordPosSpace,
  sizeMode: CoordSizeMode,
  newPosCm: Vec3,
  newSize: Vec3,
  newRotDeg: Vec3,
  skipUndo = false
): boolean {
  const node = scene.getActiveNode();
  if (!node) return false;
  const current = readCoordinateManager(scene, mode, posSpace, sizeMode);
  if (!current.enabled) return false;

  if (!skipUndo) scene.pushUndo();

  if (mode !== 'model') {
    const wm = scene.getWorldMatrix(node);
    const invWm = m4Invert(wm);
    const targetPts: { get: () => Vec3; set: (p: Vec3) => void }[] = [];

    if (node.kind === 'poly' && node.polyMesh) {
      const vids = node.polyMesh.getSelectedVertexIds(mode);
      for (const vid of vids) {
        const v = node.polyMesh.getVertex(vid);
        if (v) targetPts.push({ get: () => v.pos, set: p => { v.pos = p; } });
      }
    } else if (node.kind === 'spline' && node.splineData && node.selectedSplinePts && mode === 'point') {
      for (const cp of node.splineData.customPoints) {
        if (node.selectedSplinePts.has(cp.id)) {
          targetPts.push({ get: () => cp.pos, set: p => { cp.pos = p; } });
        }
      }
    }
    if (targetPts.length === 0) return false;

    // Work in the selected coordinate space (World or Object Local)
    const spacePts = targetPts.map(tp => posSpace === 'world' ? m4TransformPoint(wm, tp.get()) : v3Copy(tp.get()));
    const box = emptyAABB();
    for (const p of spacePts) expandAABB(box, p);
    const oldCenter: Vec3 = [
      (box.min[0] + box.max[0]) * 0.5,
      (box.min[1] + box.max[1]) * 0.5,
      (box.min[2] + box.max[2]) * 0.5,
    ];
    const oldExtent: Vec3 = [box.max[0] - box.min[0], box.max[1] - box.min[1], box.max[2] - box.min[2]];

    // 1. Scale / Flatten (Size = 0 flattens cleanly!)
    const scaleF: Vec3 = [1, 1, 1];
    for (let a = 0; a < 3; a++) {
      if (sizeMode === 'scale') {
        scaleF[a] = newSize[a];
      } else {
        const targetExt = Math.max(0, newSize[a] * CM_TO_UNIT);
        if (Math.abs(targetExt - oldExtent[a]) > 1e-5) {
          scaleF[a] = oldExtent[a] > 1e-6 ? targetExt / oldExtent[a] : 1;
        }
      }
    }

    // 2. Relative Rotation (H=Y, P=X, B=Z)
    const rotY = m4RotateAxis([0, 1, 0], newRotDeg[0] * DEG2RAD);
    const rotX = m4RotateAxis([1, 0, 0], newRotDeg[1] * DEG2RAD);
    const rotZ = m4RotateAxis([0, 0, 1], newRotDeg[2] * DEG2RAD);
    const hasRot = Math.abs(newRotDeg[0]) > 1e-4 || Math.abs(newRotDeg[1]) > 1e-4 || Math.abs(newRotDeg[2]) > 1e-4;

    // 3. Position target
    const newCenter: Vec3 = [newPosCm[0] * CM_TO_UNIT, newPosCm[1] * CM_TO_UNIT, newPosCm[2] * CM_TO_UNIT];

    for (let i = 0; i < targetPts.length; i++) {
      let rel = v3Sub(spacePts[i], oldCenter);
      rel = [rel[0] * scaleF[0], rel[1] * scaleF[1], rel[2] * scaleF[2]];
      if (hasRot) {
        rel = m4TransformDir(rotZ, rel);
        rel = m4TransformDir(rotX, rel);
        rel = m4TransformDir(rotY, rel);
      }
      const finalSpace = v3Add(newCenter, rel);
      const finalLocal = posSpace === 'world' ? m4TransformPoint(invWm, finalSpace) : finalSpace;
      targetPts[i].set(finalLocal);
    }

    if (node.kind === 'poly' && node.polyMesh) node.polyMesh.markDirty();
    scene.notify();
    return true;
  }

  // Model (Object) Mode
  const targetUnits: Vec3 = [newPosCm[0] * CM_TO_UNIT, newPosCm[1] * CM_TO_UNIT, newPosCm[2] * CM_TO_UNIT];
  if (posSpace === 'world' && node.parentId) {
    const parent = scene.nodes.get(node.parentId);
    if (parent) {
      const parentInv = m4Invert(scene.getWorldMatrix(parent));
      node.pos = m4TransformPoint(parentInv, targetUnits);
    } else {
      node.pos = targetUnits;
    }
  } else {
    node.pos = targetUnits;
  }

  if (sizeMode === 'scale') {
    node.scale = [
      Math.max(0.001, newSize[0]),
      Math.max(0.001, newSize[1]),
      Math.max(0.001, newSize[2]),
    ];
  } else {
    // Size / Size+: adjust scale proportionally so object matches requested cm dimensions!
    const curSize = current.size;
    for (let a = 0; a < 3; a++) {
      if (curSize[a] > 1e-4 && Math.abs(newSize[a] - curSize[a]) > 1e-3 && newSize[a] > 1e-4) {
        node.scale[a] *= newSize[a] / curSize[a];
      }
    }
  }

  node.rot = v3Copy(newRotDeg);
  scene.notify();
  return true;
}

/** Cinema 4D Axis Center to Object: moves object pivot to geometry bounding box center without moving mesh in world! */
export function centerAxisToObject(scene: SceneManager): boolean {
  const node = scene.getActiveNode();
  if (!node || node.kind !== 'poly' || !node.polyMesh || node.polyMesh.vertices.length === 0) return false;
  scene.pushUndo();
  const b = node.polyMesh.computeBounds();
  const c: Vec3 = [(b.min[0] + b.max[0]) * 0.5, (b.min[1] + b.max[1]) * 0.5, (b.min[2] + b.max[2]) * 0.5];
  for (const v of node.polyMesh.vertices) v.pos = v3Sub(v.pos, c);
  node.pos = [node.pos[0] + c[0] * node.scale[0], node.pos[1] + c[1] * node.scale[1], node.pos[2] + c[2] * node.scale[2]];
  node.polyMesh.markDirty();
  scene.notify();
  return true;
}

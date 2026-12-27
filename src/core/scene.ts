import { Mat4, Vec3, m4Compose, m4Mul, m4TransformPoint, v3Copy } from './math';
import { PolyMesh, SerializedPolyMesh, UVSettings } from './polymesh';
import { PrimitiveParams, PrimitiveType, defaultPrimitiveParams, generatePrimitive } from './primitives';
import { applyCatmullClark, applySymmetry } from './generators';
import {
  ExtrudeNurbsParams,
  LatheNurbsParams,
  LoftNurbsParams,
  SerializedSpline,
  SplinePreset,
  SweepNurbsParams,
  defaultSplineParams,
  evaluateSplineCurve,
  generateExtrudeNurbs,
  generateLatheNurbs,
  generateLoftNurbs,
  generateSplineControlPoints,
  generateSweepNurbs,
} from './splines';
import { BooleOperation, applyBoole } from './boole';
import { MaterialDef, createDefaultMaterial, createStarterMaterials } from './materials';
import { bevelEdges, extrudeFaces, insetFaces } from './ops';

export type NodeKind =
  | 'primitive'
  | 'poly'
  | 'spline'
  | 'sds'
  | 'symmetry'
  | 'extrude_nurbs'
  | 'lathe_nurbs'
  | 'sweep_nurbs'
  | 'loft_nurbs'
  | 'boole'
  | 'null';

export type VisibilityDot = 'default' | 'on' | 'off';

export function isGeneratorKind(kind: NodeKind): boolean {
  return (
    kind === 'sds' ||
    kind === 'symmetry' ||
    kind === 'extrude_nurbs' ||
    kind === 'lathe_nurbs' ||
    kind === 'sweep_nurbs' ||
    kind === 'loft_nurbs' ||
    kind === 'boole'
  );
}

export interface MaterialTag {
  id: string;
  materialId: string;
  matIndex: number;
  selectionTagName?: string;
  uv: UVSettings;
}

export interface SceneNode {
  id: string;
  name: string;
  kind: NodeKind;
  parentId: string | null;
  childrenIds: string[];
  expanded: boolean;

  pos: Vec3;
  rot: Vec3;   // Cinema 4D HPB in degrees [H, P, B]
  scale: Vec3;

  editorVis: VisibilityDot;
  renderVis: VisibilityDot;
  enabled: boolean;

  phongEnabled: boolean;
  phongAngle: number;

  materialTags: MaterialTag[];

  // Payloads by kind
  primitiveType?: PrimitiveType;
  primitiveParams?: PrimitiveParams;
  polyMesh?: PolyMesh;
  splineData?: SerializedSpline;
  selectedSplinePts?: Set<number>;

  sdsEditorSubdiv?: number;
  sdsShowCage?: boolean;
  symmetryPlane?: 'ZY' | 'XZ' | 'XY';
  symmetryWeld?: number;

  extrudeNurbs?: ExtrudeNurbsParams;
  latheNurbs?: LatheNurbsParams;
  sweepNurbs?: SweepNurbsParams;
  loftNurbs?: LoftNurbsParams;
  booleOp?: BooleOperation;

  _cachedMesh?: PolyMesh | null;
  _cacheKey?: string;
}

export interface SceneSnapshot {
  nodes: SerializedNode[];
  rootIds: string[];
  selectedNodeIds: string[];
  materials: MaterialDef[];
  selectedMaterialId: string | null;
}

interface SerializedNode {
  id: string;
  name: string;
  kind: NodeKind;
  parentId: string | null;
  childrenIds: string[];
  expanded: boolean;
  pos: Vec3;
  rot: Vec3;
  scale: Vec3;
  editorVis: VisibilityDot;
  renderVis: VisibilityDot;
  enabled: boolean;
  phongEnabled: boolean;
  phongAngle: number;
  materialTags: MaterialTag[];
  primitiveType?: PrimitiveType;
  primitiveParams?: PrimitiveParams;
  polyMesh?: SerializedPolyMesh;
  splineData?: SerializedSpline;
  sdsEditorSubdiv?: number;
  sdsShowCage?: boolean;
  symmetryPlane?: 'ZY' | 'XZ' | 'XY';
  symmetryWeld?: number;
  extrudeNurbs?: ExtrudeNurbsParams;
  latheNurbs?: LatheNurbsParams;
  sweepNurbs?: SweepNurbsParams;
  loftNurbs?: LoftNurbsParams;
  booleOp?: BooleOperation;
}

let uidCounter = 100;
export function genId(prefix = 'obj'): string {
  return `${prefix}_${uidCounter++}`;
}

export class SceneManager {
  nodes = new Map<string, SceneNode>();
  rootIds: string[] = [];
  selectedNodeIds = new Set<string>();
  materials: MaterialDef[] = [];
  selectedMaterialId: string | null = null;

  private undoStack: SceneSnapshot[] = [];
  private redoStack: SceneSnapshot[] = [];
  private maxHistory = 60;

  listeners = new Set<() => void>();

  constructor() {
    this.initDefaultScene();
  }

  onChange(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  notify(): void {
    for (const fn of this.listeners) fn();
  }

  initBlankScene(): void {
    this.nodes.clear();
    this.rootIds = [];
    this.selectedNodeIds.clear();
    this.materials = createStarterMaterials();
    this.selectedMaterialId = this.materials[0]?.id ?? null;
    this.undoStack = [];
    this.redoStack = [];
    this.notify();
  }

  initDefaultScene(): void {
    this.nodes.clear();
    this.rootIds = [];
    this.selectedNodeIds.clear();
    this.materials = createStarterMaterials();
    this.selectedMaterialId = this.materials[0]?.id ?? null;

    const crateMesh = generatePrimitive('cube', {
      ...defaultPrimitiveParams('cube'),
      sizeX: 2.0, sizeY: 2.0, sizeZ: 2.0,
    });
    crateMesh.selectAll('edge');
    bevelEdges(crateMesh, 0.14, 1, 0.85);
    crateMesh.deselectAll();

    const mainFaces = crateMesh.faces
      .filter(f => f.verts.length === 4)
      .filter(f => {
        const ps = f.verts.map(id => crateMesh.getVertex(id)!.pos);
        const dx = Math.max(...ps.map(p => p[0])) - Math.min(...ps.map(p => p[0]));
        const dy = Math.max(...ps.map(p => p[1])) - Math.min(...ps.map(p => p[1]));
        const dz = Math.max(...ps.map(p => p[2])) - Math.min(...ps.map(p => p[2]));
        return Math.max(dx, dy, dz) > 1.2;
      });
    crateMesh.selectedFaces = new Set(mainFaces.map(f => f.id));
    insetFaces(crateMesh, 0.22, false);
    extrudeFaces(crateMesh, -0.14, false);
    for (const fid of crateMesh.selectedFaces) {
      const f = crateMesh.getFace(fid);
      if (f) f.matIndex = 1;
    }
    const topPanel = Array.from(crateMesh.selectedFaces)
      .map(id => crateMesh.getFace(id)!)
      .find(f => crateMesh.computeFaceNormal(f)[1] > 0.8);
    if (topPanel) {
      crateMesh.selectedFaces = new Set([topPanel.id]);
      insetFaces(crateMesh, 0.26, false);
      extrudeFaces(crateMesh, 0.06, false);
      topPanel.matIndex = 2;
    }
    crateMesh.deselectAll();

    const crateNode: SceneNode = {
      id: genId('poly'),
      name: 'HardSurface_Crate',
      kind: 'poly',
      parentId: null,
      childrenIds: [],
      expanded: true,
      pos: [0, 1.0, 0],
      rot: [0, 0, 0],
      scale: [1, 1, 1],
      editorVis: 'default',
      renderVis: 'default',
      enabled: true,
      phongEnabled: true,
      phongAngle: 40,
      materialTags: [
        { id: genId('tag'), materialId: 'mat_steel', matIndex: 0, uv: { projection: 'cubic', tileU: 1, tileV: 1, offsetU: 0, offsetV: 0 } },
        { id: genId('tag'), materialId: 'mat_carbon', matIndex: 1, uv: { projection: 'cubic', tileU: 2, tileV: 2, offsetU: 0, offsetV: 0 } },
        { id: genId('tag'), materialId: 'mat_emissive', matIndex: 2, uv: { projection: 'uvw', tileU: 1, tileV: 1, offsetU: 0, offsetV: 0 } },
      ],
      polyMesh: crateMesh,
    };

    this.nodes.set(crateNode.id, crateNode);
    this.rootIds.push(crateNode.id);
    this.selectedNodeIds.add(crateNode.id);

    this.undoStack = [];
    this.redoStack = [];
    this.notify();
  }

  // ---- Undo / Redo ----

  snapshot(): SceneSnapshot {
    const serialized: SerializedNode[] = [];
    for (const node of this.nodes.values()) {
      serialized.push({
        id: node.id,
        name: node.name,
        kind: node.kind,
        parentId: node.parentId,
        childrenIds: [...node.childrenIds],
        expanded: node.expanded,
        pos: v3Copy(node.pos),
        rot: v3Copy(node.rot),
        scale: v3Copy(node.scale),
        editorVis: node.editorVis,
        renderVis: node.renderVis,
        enabled: node.enabled,
        phongEnabled: node.phongEnabled,
        phongAngle: node.phongAngle,
        materialTags: node.materialTags.map(t => ({ ...t, uv: { ...t.uv } })),
        primitiveType: node.primitiveType,
        primitiveParams: node.primitiveParams ? { ...node.primitiveParams } : undefined,
        polyMesh: node.polyMesh ? node.polyMesh.serialize() : undefined,
        splineData: node.splineData
          ? {
              params: { ...node.splineData.params },
              customPoints: node.splineData.customPoints.map(p => ({ id: p.id, pos: v3Copy(p.pos) })),
              nextPointId: node.splineData.nextPointId,
            }
          : undefined,
        sdsEditorSubdiv: node.sdsEditorSubdiv,
        sdsShowCage: node.sdsShowCage,
        symmetryPlane: node.symmetryPlane,
        symmetryWeld: node.symmetryWeld,
        extrudeNurbs: node.extrudeNurbs ? { ...node.extrudeNurbs } : undefined,
        latheNurbs: node.latheNurbs ? { ...node.latheNurbs } : undefined,
        sweepNurbs: node.sweepNurbs ? { ...node.sweepNurbs } : undefined,
        loftNurbs: node.loftNurbs ? { ...node.loftNurbs } : undefined,
        booleOp: node.booleOp,
      });
    }
    return {
      nodes: serialized,
      rootIds: [...this.rootIds],
      selectedNodeIds: Array.from(this.selectedNodeIds),
      materials: this.materials.map(m => ({ ...m })),
      selectedMaterialId: this.selectedMaterialId,
    };
  }

  pushUndo(): void {
    this.undoStack.push(this.snapshot());
    if (this.undoStack.length > this.maxHistory) this.undoStack.shift();
    this.redoStack = [];
  }

  restoreSnapshot(snap: SceneSnapshot): void {
    this.nodes.clear();
    for (const sn of snap.nodes) {
      this.nodes.set(sn.id, {
        ...sn,
        pos: v3Copy(sn.pos),
        rot: v3Copy(sn.rot),
        scale: v3Copy(sn.scale),
        childrenIds: [...sn.childrenIds],
        materialTags: sn.materialTags.map(t => ({ ...t, uv: { ...t.uv } })),
        primitiveParams: sn.primitiveParams ? { ...sn.primitiveParams } : undefined,
        polyMesh: sn.polyMesh ? PolyMesh.deserialize(sn.polyMesh) : undefined,
        splineData: sn.splineData
          ? {
              params: { ...sn.splineData.params },
              customPoints: sn.splineData.customPoints.map(p => ({ id: p.id, pos: v3Copy(p.pos) })),
              nextPointId: sn.splineData.nextPointId,
            }
          : undefined,
        selectedSplinePts: new Set<number>(),
        extrudeNurbs: sn.extrudeNurbs ? { ...sn.extrudeNurbs } : undefined,
        latheNurbs: sn.latheNurbs ? { ...sn.latheNurbs } : undefined,
        sweepNurbs: sn.sweepNurbs ? { ...sn.sweepNurbs } : undefined,
        loftNurbs: sn.loftNurbs ? { ...sn.loftNurbs } : undefined,
      });
    }
    this.rootIds = [...snap.rootIds];
    this.selectedNodeIds = new Set(snap.selectedNodeIds);
    this.materials = snap.materials.map(m => ({ ...m }));
    this.selectedMaterialId = snap.selectedMaterialId;
    this.notify();
  }

  undo(): boolean {
    const prev = this.undoStack.pop();
    if (!prev) return false;
    this.redoStack.push(this.snapshot());
    this.restoreSnapshot(prev);
    return true;
  }

  redo(): boolean {
    const next = this.redoStack.pop();
    if (!next) return false;
    this.undoStack.push(this.snapshot());
    this.restoreSnapshot(next);
    return true;
  }

  getActiveNode(): SceneNode | null {
    const first = this.selectedNodeIds.values().next().value;
    return first ? (this.nodes.get(first) ?? null) : null;
  }

  // ---- Object Creation ----

  private createBaseNode(kind: NodeKind, name: string, pos: Vec3 = [0, 0, 0]): SceneNode {
    return {
      id: genId(kind),
      name,
      kind,
      parentId: null,
      childrenIds: [],
      expanded: true,
      pos: v3Copy(pos),
      rot: [0, 0, 0],
      scale: [1, 1, 1],
      editorVis: 'default',
      renderVis: 'default',
      enabled: true,
      phongEnabled: true,
      phongAngle: 40,
      materialTags: [],
    };
  }

  addPrimitive(type: PrimitiveType, skipUndo = false): SceneNode {
    if (!skipUndo) this.pushUndo();
    const labelMap: Record<PrimitiveType, string> = {
      cube: 'Cube', sphere: 'Sphere', cylinder: 'Cylinder', plane: 'Plane',
      cone: 'Cone', torus: 'Torus', tube: 'Tube', disc: 'Disc', capsule: 'Capsule',
    };
    const count = Array.from(this.nodes.values()).filter(n => n.name.startsWith(labelMap[type])).length;
    const name = count === 0 ? labelMap[type] : `${labelMap[type]}.${count}`;
    const params = defaultPrimitiveParams(type);
    const yOffset = type === 'plane' || type === 'disc' ? 0 : (type === 'cube' ? params.sizeY / 2 : type === 'cylinder' || type === 'cone' || type === 'tube' || type === 'capsule' ? params.height / 2 : params.radius);

    const node = this.createBaseNode('primitive', name, [0, yOffset, 0]);
    node.primitiveType = type;
    node.primitiveParams = params;
    this.nodes.set(node.id, node);
    this.rootIds.push(node.id);
    this.selectedNodeIds = new Set([node.id]);
    if (!skipUndo) this.notify();
    return node;
  }

  addPolyNode(name: string, mesh: PolyMesh, materialPatch?: Partial<MaterialDef>, skipUndo = false): SceneNode {
    if (!skipUndo) this.pushUndo();
    const node = this.createBaseNode('poly', name, [0, 0, 0]);
    node.polyMesh = mesh;
    if (materialPatch) {
      const m = { ...createDefaultMaterial(genId('mat'), materialPatch.name || `${name}_Mat`), ...materialPatch };
      this.materials.push(m);
      node.materialTags.push({
        id: genId('tag'),
        materialId: m.id,
        matIndex: 0,
        uv: { projection: 'uvw', tileU: 1, tileV: 1, offsetU: 0, offsetV: 0 },
      });
    }
    this.nodes.set(node.id, node);
    this.rootIds.push(node.id);
    this.selectedNodeIds = new Set([node.id]);
    if (!skipUndo) this.notify();
    return node;
  }

  addSpline(preset: SplinePreset, pos: Vec3 = [0, 1.0, 0], skipUndo = false): SceneNode {
    if (!skipUndo) this.pushUndo();
    const labels: Record<SplinePreset, string> = {
      circle: 'Circle', rectangle: 'Rectangle', star: 'Star', nside: 'n-Side',
      arc: 'Arc', helix: 'Helix', cogwheel: 'Cogwheel', profile_l: 'L-Profile', custom: 'Spline',
    };
    const count = Array.from(this.nodes.values()).filter(n => n.name.startsWith(labels[preset])).length;
    const name = count === 0 ? labels[preset] : `${labels[preset]}.${count}`;
    const node = this.createBaseNode('spline', name, pos);
    node.splineData = {
      params: defaultSplineParams(preset),
      customPoints: [],
      nextPointId: 1,
    };
    node.selectedSplinePts = new Set();
    this.nodes.set(node.id, node);
    this.rootIds.push(node.id);
    this.selectedNodeIds = new Set([node.id]);
    if (!skipUndo) this.notify();
    return node;
  }

  addCustomSpline(points: Vec3[], closed: boolean): SceneNode {
    this.pushUndo();
    const count = Array.from(this.nodes.values()).filter(n => n.name.startsWith('Spline')).length;
    const node = this.createBaseNode('spline', count === 0 ? 'Spline' : `Spline.${count}`, [0, 0, 0]);
    const params = defaultSplineParams('custom');
    params.closed = closed;
    node.splineData = {
      params,
      customPoints: points.map((p, i) => ({ id: i + 1, pos: v3Copy(p) })),
      nextPointId: points.length + 1,
    };
    node.selectedSplinePts = new Set();
    this.nodes.set(node.id, node);
    this.rootIds.push(node.id);
    this.selectedNodeIds = new Set([node.id]);
    this.notify();
    return node;
  }

  private detachFromParent(node: SceneNode): void {
    if (node.parentId) {
      const p = this.nodes.get(node.parentId);
      if (p) p.childrenIds = p.childrenIds.filter(id => id !== node.id);
    } else {
      this.rootIds = this.rootIds.filter(id => id !== node.id);
    }
    node.parentId = null;
  }

  private attachChild(parent: SceneNode, child: SceneNode): void {
    this.detachFromParent(child);
    child.parentId = parent.id;
    parent.childrenIds.push(child.id);
    parent.expanded = true;
  }

  addGenerator(
    kind: 'sds' | 'symmetry' | 'null' | 'extrude_nurbs' | 'lathe_nurbs' | 'sweep_nurbs' | 'loft_nurbs' | 'boole',
    wrapSelected = true
  ): SceneNode {
    this.pushUndo();
    const selected = wrapSelected
      ? Array.from(this.selectedNodeIds).map(id => this.nodes.get(id)!).filter(Boolean)
      : [];
    const active = selected[0] ?? null;

    const titleMap: Record<typeof kind, string> = {
      sds: 'Subdivision Surface',
      symmetry: 'Symmetry',
      null: 'Null',
      extrude_nurbs: 'Extrude NURBS',
      lathe_nurbs: 'Lathe NURBS',
      sweep_nurbs: 'Sweep NURBS',
      loft_nurbs: 'Loft NURBS',
      boole: 'Boole',
    };

    const node = this.createBaseNode(kind, titleMap[kind], [0, 0, 0]);
    if (kind === 'sds') { node.sdsEditorSubdiv = 2; node.sdsShowCage = true; }
    if (kind === 'symmetry') { node.symmetryPlane = 'ZY'; node.symmetryWeld = 0.02; }
    if (kind === 'extrude_nurbs') {
      node.extrudeNurbs = { offsetX: 0, offsetY: 0, offsetZ: 0.65, subdivisions: 2, caps: true, filletSize: 0.06, filletSteps: 3 };
    }
    if (kind === 'lathe_nurbs') {
      node.latheNurbs = { angle: 360, subdivisions: 32, caps: true, flipNormals: false };
    }
    if (kind === 'sweep_nurbs') {
      node.sweepNurbs = { endScale: 1.0, endRotation: 0, caps: true };
    }
    if (kind === 'loft_nurbs') {
      node.loftNurbs = { subdivU: 32, subdivV: 4, caps: true, closedLoop: false };
    }
    if (kind === 'boole') {
      node.booleOp = 'subtract';
    }

    this.nodes.set(node.id, node);
    this.rootIds.push(node.id);

    // Smart C4D-authentic child population!
    if (kind === 'sds' || kind === 'null') {
      if (active) {
        node.pos = v3Copy(active.pos);
        node.rot = v3Copy(active.rot);
        node.scale = v3Copy(active.scale);
        active.pos = [0, 0, 0]; active.rot = [0, 0, 0]; active.scale = [1, 1, 1];
        this.attachChild(node, active);
      }
    } else if (kind === 'symmetry') {
      if (active) this.attachChild(node, active);
    } else if (kind === 'extrude_nurbs') {
      if (active && active.kind === 'spline') {
        node.pos = v3Copy(active.pos);
        active.pos = [0, 0, 0];
        this.attachChild(node, active);
      } else {
        // Ready-to-edit Cogwheel Hard-Surface Gear demo child!
        node.pos = [0, 1.3, 0];
        const cog = this.addSpline('cogwheel', [0, 0, 0], true);
        this.attachChild(node, cog);
      }
    } else if (kind === 'lathe_nurbs') {
      if (active && active.kind === 'spline') {
        node.pos = v3Copy(active.pos);
        active.pos = [0, 0, 0];
        this.attachChild(node, active);
      } else {
        // Ready-to-edit mechanical nozzle / chalice profile spline!
        node.pos = [0, 0, 0];
        const prof = this.createBaseNode('spline', 'Lathe_Profile', [0, 0, 0]);
        const sp = defaultSplineParams('custom');
        sp.closed = false;
        sp.interpolation = 'catmull';
        sp.subdivisions = 6;
        prof.splineData = {
          params: sp,
          customPoints: [
            { id: 1, pos: [0.02, 0.0, 0] },
            { id: 2, pos: [0.85, 0.0, 0] },
            { id: 3, pos: [0.95, 0.25, 0] },
            { id: 4, pos: [0.42, 0.85, 0] },
            { id: 5, pos: [0.55, 1.55, 0] },
            { id: 6, pos: [0.78, 2.05, 0] },
            { id: 7, pos: [0.62, 2.15, 0] },
            { id: 8, pos: [0.35, 1.45, 0] },
            { id: 9, pos: [0.02, 1.2, 0] },
          ],
          nextPointId: 10,
        };
        prof.selectedSplinePts = new Set();
        this.nodes.set(prof.id, prof);
        this.attachChild(node, prof);
      }
    } else if (kind === 'sweep_nurbs') {
      const selSplines = selected.filter(s => s.kind === 'spline');
      if (selSplines.length >= 2) {
        this.attachChild(node, selSplines[0]);
        this.attachChild(node, selSplines[1]);
      } else {
        // Ready-to-edit Circle + Helix Spring!
        node.pos = [0, 1.4, 0];
        const profile = this.addSpline('circle', [0, 0, 0], true);
        profile.name = 'Profile_Circle';
        profile.splineData!.params.radius = 0.16;
        profile.splineData!.params.segments = 16;
        const path = this.addSpline('helix', [0, 0, 0], true);
        path.name = 'Path_Helix';
        this.attachChild(node, profile);
        this.attachChild(node, path);
      }
    } else if (kind === 'loft_nurbs') {
      const selSplines = selected.filter(s => s.kind === 'spline');
      if (selSplines.length >= 2) {
        for (const s of selSplines) this.attachChild(node, s);
      } else {
        // Ready-to-edit 3-section Loft (Circle -> Star -> Circle)!
        const s1 = this.addSpline('circle', [0, 0, 0], true);
        s1.splineData!.params.plane = 'XZ';
        s1.splineData!.params.radius = 1.0;
        const s2 = this.addSpline('nside', [0, 1.1, 0], true);
        s2.splineData!.params.plane = 'XZ';
        s2.splineData!.params.points = 6;
        s2.splineData!.params.radius = 0.65;
        const s3 = this.addSpline('circle', [0, 2.2, 0], true);
        s3.splineData!.params.plane = 'XZ';
        s3.splineData!.params.radius = 1.15;
        this.attachChild(node, s1);
        this.attachChild(node, s2);
        this.attachChild(node, s3);
      }
    } else if (kind === 'boole') {
      const geoSel = selected.filter(s => s.kind !== 'spline' && s.kind !== 'null');
      if (geoSel.length >= 2) {
        node.pos = v3Copy(geoSel[0].pos);
        geoSel[1].pos = [
          geoSel[1].pos[0] - geoSel[0].pos[0],
          geoSel[1].pos[1] - geoSel[0].pos[1],
          geoSel[1].pos[2] - geoSel[0].pos[2],
        ];
        geoSel[0].pos = [0, 0, 0];
        this.attachChild(node, geoSel[0]);
        this.attachChild(node, geoSel[1]);
      } else if (geoSel.length === 1) {
        // Wrap active object as A + spawn Sphere Cutter B offset to corner so live CSG cutout is immediately visible!
        node.pos = v3Copy(geoSel[0].pos);
        geoSel[0].pos = [0, 0, 0];
        this.attachChild(node, geoSel[0]);
        const cutter = this.addPrimitive('sphere', true);
        cutter.name = 'Boole_Cutter_B';
        cutter.pos = [0.65, 0.65, 0.65];
        cutter.primitiveParams!.radius = 0.9;
        cutter.primitiveParams!.rotSegs = 20;
        cutter.primitiveParams!.heightSegs = 14;
        this.attachChild(node, cutter);
      } else {
        // Fresh Boole demo: Cube A minus Cylinder B!
        node.pos = [0, 1.0, 0];
        const a = this.addPrimitive('cube', true);
        a.pos = [0, 0, 0];
        const b = this.addPrimitive('cylinder', true);
        b.name = 'Boole_Cutter_B';
        b.pos = [0, 0, 0];
        b.rot = [0, 0, 90];
        b.primitiveParams!.radius = 0.62;
        b.primitiveParams!.height = 2.6;
        this.attachChild(node, a);
        this.attachChild(node, b);
      }
    }

    this.selectedNodeIds = new Set([node.id]);
    this.notify();
    return node;
  }

  /** Cinema 4D Alt+G: Group selected objects under a Null positioned at their average center */
  groupSelectedNodes(): SceneNode | null {
    const selected = Array.from(this.selectedNodeIds)
      .map(id => this.nodes.get(id)!)
      .filter(Boolean);
    if (selected.length === 0) return null;
    this.pushUndo();
    const avg: Vec3 = [0, 0, 0];
    for (const n of selected) {
      const wp = m4TransformPoint(this.getWorldMatrix(n), [0, 0, 0]);
      avg[0] += wp[0]; avg[1] += wp[1]; avg[2] += wp[2];
    }
    avg[0] /= selected.length; avg[1] /= selected.length; avg[2] /= selected.length;
    const grp = this.createBaseNode('null', 'Null', avg);
    this.nodes.set(grp.id, grp);
    this.rootIds.push(grp.id);
    for (const n of selected) {
      const wp = m4TransformPoint(this.getWorldMatrix(n), [0, 0, 0]);
      this.attachChild(grp, n);
      n.pos = [wp[0] - avg[0], wp[1] - avg[1], wp[2] - avg[2]];
    }
    this.selectedNodeIds = new Set([grp.id]);
    this.notify();
    return grp;
  }

  /** Cinema 4D Reset Transform (PSR): resets Position, Rotation, and Scale to defaults */
  resetTransform(): boolean {
    const selected = Array.from(this.selectedNodeIds)
      .map(id => this.nodes.get(id)!)
      .filter(Boolean);
    if (selected.length === 0) return false;
    this.pushUndo();
    for (const n of selected) {
      n.pos = [0, 0, 0];
      n.rot = [0, 0, 0];
      n.scale = [1, 1, 1];
    }
    this.notify();
    return true;
  }

  /** Cinema 4D "Make Editable" (C) — converts Primitive/Generator to PolyMesh, or Parametric Spline to Editable Spline! */
  makeEditable(nodeId?: string): boolean {
    const target = nodeId ? this.nodes.get(nodeId) : this.getActiveNode();
    if (!target || target.kind === 'poly') return false;

    if (target.kind === 'spline' && target.splineData) {
      if (target.splineData.params.preset === 'custom') return false;
      this.pushUndo();
      const { pts, closed } = generateSplineControlPoints(target.splineData.params);
      target.splineData.params.preset = 'custom';
      target.splineData.params.closed = closed;
      target.splineData.customPoints = pts.map((p, i) => ({ id: i + 1, pos: v3Copy(p) }));
      target.splineData.nextPointId = pts.length + 1;
      target.selectedSplinePts = new Set();
      this.notify();
      return true;
    }

    const evaluated = this.getEvaluatedMesh(target);
    if (!evaluated) return false;

    this.pushUndo();
    if (isGeneratorKind(target.kind)) {
      const removeSubtree = (id: string) => {
        const n = this.nodes.get(id);
        if (!n) return;
        for (const cid of n.childrenIds) removeSubtree(cid);
        this.nodes.delete(id);
      };
      for (const cid of target.childrenIds) removeSubtree(cid);
      target.childrenIds = [];
    }

    target.kind = 'poly';
    target.polyMesh = evaluated.clone();
    target.primitiveType = undefined;
    target.primitiveParams = undefined;
    target._cachedMesh = null;
    this.notify();
    return true;
  }

  reparentNode(nodeId: string, newParentId: string | null): boolean {
    if (nodeId === newParentId) return false;
    const node = this.nodes.get(nodeId);
    if (!node) return false;
    let check = newParentId;
    while (check) {
      if (check === nodeId) return false;
      check = this.nodes.get(check)?.parentId ?? null;
    }

    this.pushUndo();
    this.detachFromParent(node);
    if (newParentId) {
      const newP = this.nodes.get(newParentId)!;
      node.parentId = newParentId;
      newP.childrenIds.push(nodeId);
      newP.expanded = true;
    } else {
      this.rootIds.push(nodeId);
    }
    this.notify();
    return true;
  }

  deleteSelectedNodes(): boolean {
    if (this.selectedNodeIds.size === 0) return false;
    this.pushUndo();
    const toDelete = Array.from(this.selectedNodeIds);
    const removeRec = (id: string) => {
      const n = this.nodes.get(id);
      if (!n) return;
      for (const cid of [...n.childrenIds]) removeRec(cid);
      this.detachFromParent(n);
      this.nodes.delete(id);
    };
    for (const id of toDelete) removeRec(id);
    this.selectedNodeIds.clear();
    this.notify();
    return true;
  }

  duplicateSelectedNode(): SceneNode | null {
    const active = this.getActiveNode();
    if (!active) return null;
    this.pushUndo();
    const cloneRec = (src: SceneNode, parentId: string | null): SceneNode => {
      const copy: SceneNode = {
        ...src,
        id: genId(src.kind),
        name: `${src.name}.Copy`,
        parentId,
        childrenIds: [],
        pos: parentId === src.parentId ? [src.pos[0] + 0.4, src.pos[1], src.pos[2]] : v3Copy(src.pos),
        rot: v3Copy(src.rot),
        scale: v3Copy(src.scale),
        materialTags: src.materialTags.map(t => ({ ...t, id: genId('tag'), uv: { ...t.uv } })),
        primitiveParams: src.primitiveParams ? { ...src.primitiveParams } : undefined,
        polyMesh: src.polyMesh ? src.polyMesh.clone() : undefined,
        splineData: src.splineData
          ? {
              params: { ...src.splineData.params },
              customPoints: src.splineData.customPoints.map(p => ({ id: p.id, pos: v3Copy(p.pos) })),
              nextPointId: src.splineData.nextPointId,
            }
          : undefined,
        selectedSplinePts: new Set(),
        extrudeNurbs: src.extrudeNurbs ? { ...src.extrudeNurbs } : undefined,
        latheNurbs: src.latheNurbs ? { ...src.latheNurbs } : undefined,
        sweepNurbs: src.sweepNurbs ? { ...src.sweepNurbs } : undefined,
        loftNurbs: src.loftNurbs ? { ...src.loftNurbs } : undefined,
        _cachedMesh: null,
      };
      this.nodes.set(copy.id, copy);
      for (const cid of src.childrenIds) {
        const child = this.nodes.get(cid);
        if (child) {
          const cCopy = cloneRec(child, copy.id);
          copy.childrenIds.push(cCopy.id);
        }
      }
      return copy;
    };

    const dup = cloneRec(active, active.parentId);
    if (active.parentId) this.nodes.get(active.parentId)!.childrenIds.push(dup.id);
    else this.rootIds.push(dup.id);
    this.selectedNodeIds = new Set([dup.id]);
    this.notify();
    return dup;
  }

  // ---- Evaluation (Splines, NURBS, Boole, SDS, Symmetry) ----

  getWorldMatrix(node: SceneNode): Mat4 {
    const local = m4Compose(node.pos, node.rot, node.scale);
    if (!node.parentId) return local;
    const parent = this.nodes.get(node.parentId);
    if (!parent) return local;
    return m4Mul(this.getWorldMatrix(parent), local);
  }

  isVisibleInEditor(node: SceneNode): boolean {
    let curr: SceneNode | undefined = node;
    while (curr) {
      if (curr.editorVis === 'off') return false;
      if (curr.editorVis === 'on') return true;
      curr = curr.parentId ? this.nodes.get(curr.parentId) : undefined;
    }
    return true;
  }

  isConsumedByGenerator(node: SceneNode): boolean {
    if (!node.parentId) return false;
    const p = this.nodes.get(node.parentId);
    if (!p) return false;
    if (isGeneratorKind(p.kind) && p.enabled) return true;
    return this.isConsumedByGenerator(p);
  }

  getEvaluatedSpline(node: SceneNode): { controlPts: Vec3[]; sampledPts: Vec3[]; closed: boolean } | null {
    if (node.kind !== 'spline' || !node.splineData) return null;
    const p = node.splineData.params;
    if (p.preset === 'custom') {
      const controlPts = node.splineData.customPoints.map(pt => v3Copy(pt.pos));
      const sampledPts = evaluateSplineCurve(controlPts, p.closed, p.interpolation, p.subdivisions);
      return { controlPts, sampledPts, closed: p.closed };
    }
    const { pts, closed } = generateSplineControlPoints(p);
    return { controlPts: pts, sampledPts: pts, closed };
  }

  private getTransformedChildMesh(child: SceneNode): { mesh: PolyMesh; key: string } | null {
    const childMesh = this.getEvaluatedMesh(child);
    if (!childMesh) return null;
    const xformKey = `${child.pos.join(',')}|${child.rot.join(',')}|${child.scale.join(',')}`;
    const isIdentity =
      child.pos[0] === 0 && child.pos[1] === 0 && child.pos[2] === 0 &&
      child.rot[0] === 0 && child.rot[1] === 0 && child.rot[2] === 0 &&
      child.scale[0] === 1 && child.scale[1] === 1 && child.scale[2] === 1;
    if (isIdentity) return { mesh: childMesh, key: `${child.id}:v${childMesh.version}:id` };
    const localMat = m4Compose(child.pos, child.rot, child.scale);
    const copy = childMesh.clone();
    for (const v of copy.vertices) v.pos = m4TransformPoint(localMat, v.pos);
    copy.markDirty();
    return { mesh: copy, key: `${child.id}:v${childMesh.version}:${xformKey}` };
  }

  private getTransformedChildSpline(child: SceneNode): { pts: Vec3[]; closed: boolean; key: string } | null {
    const sp = this.getEvaluatedSpline(child);
    if (!sp) return null;
    const localMat = m4Compose(child.pos, child.rot, child.scale);
    const pts = sp.sampledPts.map(pt => m4TransformPoint(localMat, pt));
    const key = `${child.id}:${JSON.stringify(child.splineData)}:${child.pos.join(',')}|${child.rot.join(',')}|${child.scale.join(',')}`;
    return { pts, closed: sp.closed, key };
  }

  getEvaluatedMesh(node: SceneNode): PolyMesh | null {
    if (node.kind === 'poly') return node.polyMesh ?? null;

    if (node.kind === 'primitive' && node.primitiveType && node.primitiveParams) {
      const key = `${node.primitiveType}:${JSON.stringify(node.primitiveParams)}`;
      if (node._cacheKey !== key || !node._cachedMesh) {
        node._cachedMesh = generatePrimitive(node.primitiveType, node.primitiveParams);
        node._cacheKey = key;
      }
      return node._cachedMesh;
    }

    if (node.kind === 'sds' || node.kind === 'symmetry') {
      const child = node.childrenIds[0] ? this.nodes.get(node.childrenIds[0]) : null;
      if (!child) return null;
      const cm = this.getTransformedChildMesh(child);
      if (!cm) return null;
      if (node.kind === 'sds') {
        const lvl = node.enabled ? (node.sdsEditorSubdiv ?? 2) : 0;
        const key = `sds:${cm.key}:l${lvl}`;
        if (node._cacheKey !== key || !node._cachedMesh) {
          node._cachedMesh = lvl > 0 ? applyCatmullClark(cm.mesh, lvl) : cm.mesh;
          node._cacheKey = key;
        }
        return node._cachedMesh;
      }
      const plane = node.symmetryPlane ?? 'ZY';
      const weld = node.symmetryWeld ?? 0.02;
      const key = `sym:${cm.key}:${plane}:${weld}:${node.enabled}`;
      if (node._cacheKey !== key || !node._cachedMesh) {
        node._cachedMesh = node.enabled ? applySymmetry(cm.mesh, plane, weld) : cm.mesh;
        node._cacheKey = key;
      }
      return node._cachedMesh;
    }

    if (node.kind === 'extrude_nurbs' && node.extrudeNurbs) {
      if (!node.enabled) return null;
      const child = node.childrenIds[0] ? this.nodes.get(node.childrenIds[0]) : null;
      if (!child || child.kind !== 'spline') return null;
      const cs = this.getTransformedChildSpline(child);
      if (!cs) return null;
      const key = `extN:${cs.key}:${JSON.stringify(node.extrudeNurbs)}`;
      if (node._cacheKey !== key || !node._cachedMesh) {
        node._cachedMesh = generateExtrudeNurbs(cs.pts, cs.closed, node.extrudeNurbs);
        node._cacheKey = key;
      }
      return node._cachedMesh;
    }

    if (node.kind === 'lathe_nurbs' && node.latheNurbs) {
      if (!node.enabled) return null;
      const child = node.childrenIds[0] ? this.nodes.get(node.childrenIds[0]) : null;
      if (!child || child.kind !== 'spline') return null;
      const cs = this.getTransformedChildSpline(child);
      if (!cs) return null;
      const key = `latheN:${cs.key}:${JSON.stringify(node.latheNurbs)}`;
      if (node._cacheKey !== key || !node._cachedMesh) {
        node._cachedMesh = generateLatheNurbs(cs.pts, cs.closed, node.latheNurbs);
        node._cacheKey = key;
      }
      return node._cachedMesh;
    }

    if (node.kind === 'sweep_nurbs' && node.sweepNurbs) {
      if (!node.enabled) return null;
      const c0 = node.childrenIds[0] ? this.nodes.get(node.childrenIds[0]) : null;
      const c1 = node.childrenIds[1] ? this.nodes.get(node.childrenIds[1]) : null;
      if (!c0 || !c1 || c0.kind !== 'spline' || c1.kind !== 'spline') return null;
      const prof = this.getEvaluatedSpline(c0);
      const path = this.getTransformedChildSpline(c1);
      if (!prof || !path) return null;
      // Scale profile by c0.scale so user can tweak tube thickness live via Scale!
      const scaledProf = prof.sampledPts.map(pt => [pt[0] * c0.scale[0], pt[1] * c0.scale[1], pt[2] * c0.scale[2]] as Vec3);
      const key = `sweepN:${JSON.stringify(c0.splineData)}:${c0.scale.join(',')}:${path.key}:${JSON.stringify(node.sweepNurbs)}`;
      if (node._cacheKey !== key || !node._cachedMesh) {
        node._cachedMesh = generateSweepNurbs(scaledProf, prof.closed, path.pts, path.closed, node.sweepNurbs);
        node._cacheKey = key;
      }
      return node._cachedMesh;
    }

    if (node.kind === 'loft_nurbs' && node.loftNurbs) {
      if (!node.enabled) return null;
      const splineKids = node.childrenIds
        .map(id => this.nodes.get(id))
        .filter((n): n is SceneNode => !!n && n.kind === 'spline');
      if (splineKids.length < 2) return null;
      const curves = splineKids.map(k => this.getTransformedChildSpline(k)).filter(Boolean) as { pts: Vec3[]; closed: boolean; key: string }[];
      if (curves.length < 2) return null;
      const key = `loftN:${curves.map(c => c.key).join(';')}:${JSON.stringify(node.loftNurbs)}`;
      if (node._cacheKey !== key || !node._cachedMesh) {
        node._cachedMesh = generateLoftNurbs(curves.map(c => ({ pts: c.pts, closed: c.closed })), node.loftNurbs);
        node._cacheKey = key;
      }
      return node._cachedMesh;
    }

    if (node.kind === 'boole') {
      const c0 = node.childrenIds[0] ? this.nodes.get(node.childrenIds[0]) : null;
      const c1 = node.childrenIds[1] ? this.nodes.get(node.childrenIds[1]) : null;
      if (!c0) return null;
      const mA = this.getTransformedChildMesh(c0);
      if (!mA) return null;
      if (!node.enabled || !c1) return mA.mesh;
      const mB = this.getTransformedChildMesh(c1);
      if (!mB) return mA.mesh;
      const op = node.booleOp ?? 'subtract';
      const key = `boole:${op}:${mA.key}:${mB.key}`;
      if (node._cacheKey !== key || !node._cachedMesh) {
        node._cachedMesh = applyBoole(mA.mesh, mB.mesh, op);
        node._cacheKey = key;
      }
      return node._cachedMesh;
    }

    return null;
  }

  getEffectiveMaterialTags(node: SceneNode): MaterialTag[] {
    if (node.materialTags.length > 0) return node.materialTags;
    if (isGeneratorKind(node.kind) && node.childrenIds[0]) {
      const child = this.nodes.get(node.childrenIds[0]);
      if (child && child.materialTags.length > 0) return child.materialTags;
    }
    if (node.parentId) {
      const p = this.nodes.get(node.parentId);
      if (p && p.materialTags.length > 0) return p.materialTags;
    }
    return [];
  }

  getMaterial(id: string | null | undefined): MaterialDef | undefined {
    if (!id) return undefined;
    return this.materials.find(m => m.id === id);
  }

  addMaterial(): MaterialDef {
    this.pushUndo();
    const idx = this.materials.length + 1;
    const mat = createDefaultMaterial(genId('mat'), `Material.${idx}`);
    this.materials.push(mat);
    this.selectedMaterialId = mat.id;
    this.notify();
    return mat;
  }

  deleteMaterial(matId: string): void {
    if (this.materials.length <= 1) return;
    this.pushUndo();
    this.materials = this.materials.filter(m => m.id !== matId);
    for (const n of this.nodes.values()) {
      n.materialTags = n.materialTags.filter(t => t.materialId !== matId);
    }
    if (this.selectedMaterialId === matId) {
      this.selectedMaterialId = this.materials[0]?.id ?? null;
    }
    this.notify();
  }

  assignMaterialToNode(nodeId: string, materialId: string, toSelectedPolysOnly = false): void {
    const node = this.nodes.get(nodeId);
    if (!node) return;
    this.pushUndo();

    if (toSelectedPolysOnly && node.kind === 'poly' && node.polyMesh && node.polyMesh.selectedFaces.size > 0) {
      let existing = node.materialTags.find(t => t.materialId === materialId && t.matIndex > 0);
      if (!existing) {
        const maxIdx = node.materialTags.reduce((m, t) => Math.max(m, t.matIndex), 0);
        existing = {
          id: genId('tag'),
          materialId,
          matIndex: maxIdx + 1,
          selectionTagName: `PolySel_${maxIdx + 1}`,
          uv: { projection: 'cubic', tileU: 1, tileV: 1, offsetU: 0, offsetV: 0 },
        };
        node.materialTags.push(existing);
      }
      for (const fid of node.polyMesh.selectedFaces) {
        const f = node.polyMesh.getFace(fid);
        if (f) f.matIndex = existing.matIndex;
      }
      node.polyMesh.version++;
    } else {
      const baseTag = node.materialTags.find(t => t.matIndex === 0);
      if (baseTag) baseTag.materialId = materialId;
      else {
        node.materialTags.unshift({
          id: genId('tag'),
          materialId,
          matIndex: 0,
          uv: { projection: 'uvw', tileU: 1, tileV: 1, offsetU: 0, offsetV: 0 },
        });
      }
    }
    this.notify();
  }
}

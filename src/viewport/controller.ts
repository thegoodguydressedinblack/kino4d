import {
  Vec3,
  closestPointOnAxis,
  m4Invert,
  m4RotateAxis,
  m4TransformDir,
  m4TransformPoint,
  pointToSegment2D,
  projectToScreen,
  rayPlane,
  rayTriangle,
  screenToRay,
  v3Add,
  v3Copy,
  v3Cross,
  v3Dist,
  v3Len,
  v3Norm,
  v3Scale,
  v3Sub,
  DEG2RAD,
} from '../core/math';
import { ComponentMode, PolyMesh, parseEdgeKey } from '../core/polymesh';
import { SceneManager, SceneNode } from '../core/scene';
import {
  applyLoopCut,
  bevelSelection,
  computeLoopCutPreview,
  extrudeSelection,
  insetFaces,
} from '../core/ops';
import { UNIT_TO_CM } from '../core/coords';
import { CameraState, GizmoAxis, GizmoMode, OverlayState, ViewportPane, ViewportRenderer } from './renderer';

export type ActiveTool =
  | 'live_select'
  | 'rect_select'
  | 'loop_select'
  | 'ring_select'
  | 'move'
  | 'rotate'
  | 'scale'
  | 'extrude'
  | 'inset'
  | 'bevel'
  | 'loop_cut'
  | 'plane_cut'
  | 'spline_pen';

export interface ToolSettings {
  liveRadius: number;
  onlyVisible: boolean;
  extrudeOffset: number;
  extrudePreserveGroups: boolean;
  insetOffset: number;
  insetPreserveGroups: boolean;
  bevelOffset: number;
  bevelSubdiv: number;
  bevelDepth: number;
  loopCutOffset: number;
  loopCutCuts: number;
  loopCutSymmetric: boolean;
  planeCutAxis: 0 | 1 | 2;
  planeCutCoord: number;
  subdivSmooth: boolean;
  solidifyThickness: number;
  snapEnabled: boolean;
  snapStep: number;
}

export interface MarqueeRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/** Tracks the last live interactive operation so Attribute Manager sliders update it in real time (just like C4D!) */
export interface LiveLastOp {
  kind: 'extrude' | 'inset' | 'bevel' | 'loop_cut';
  nodeId: string;
  mode: ComponentMode;
  baseMesh: PolyMesh;
  loopEdgeKey?: string;
}

export class ViewportController {
  renderer: ViewportRenderer;
  scene: SceneManager;

  mode: ComponentMode = 'model';
  tool: ActiveTool = 'move';
  lastNonSelectTool: ActiveTool = 'move';
  coordSpace: 'world' | 'object' = 'world';
  axisLocks = { x: true, y: true, z: true };
  axisEditMode = false; // Cinema 4D 'L' key!

  toolSettings: ToolSettings = {
    liveRadius: 18,
    onlyVisible: true,
    extrudeOffset: 0.4,
    extrudePreserveGroups: true,
    insetOffset: 0.15,
    insetPreserveGroups: true,
    bevelOffset: 0.12,
    bevelSubdiv: 1,
    bevelDepth: 0.85,
    loopCutOffset: 0.5,
    loopCutCuts: 1,
    loopCutSymmetric: false,
    planeCutAxis: 0,
    planeCutCoord: 0,
    subdivSmooth: false,
    solidifyThickness: 0.12,
    snapEnabled: false,
    snapStep: 0.1, // 10 cm!
  };

  // Held navigation keys (Cinema 4D signature 1=Pan, 2=Zoom, 3=Orbit!)
  heldNavKey: '1' | '2' | '3' | null = null;

  // Live UI overlays
  marquee: MarqueeRect | null = null;
  liveCursor: { x: number; y: number } | null = null;
  dragHudText: string | null = null;
  splinePenPoints: Vec3[] = [];
  cameraPivotCross: Vec3 | null = null;
  liveLastOp: LiveLastOp | null = null;

  // Hover state
  private hoverAxis: GizmoAxis = null;
  private activeAxis: GizmoAxis = null;
  private hoverEdgePositions: Float32Array | null = null;
  private hoverFacePositions: Float32Array | null = null;
  private hoverPointPosition: Vec3 | null = null;
  private loopCutSegments: Float32Array | null = null;
  private loopCutEdgeKey: string | null = null;
  private loopCutHoverT = 0.5;

  // Dragging state machine
  private dragKind:
    | null
    | 'cam_orbit'
    | 'cam_pan'
    | 'cam_zoom'
    | 'mmb_maybe_toggle'
    | 'gizmo'
    | 'empty_maybe_transform'
    | 'marquee'
    | 'live_paint'
    | 'tool_interactive' = null;
  private dragPane: ViewportPane | null = null;
  private dragStartX = 0;
  private dragStartY = 0;
  private dragLastX = 0;
  private dragLastY = 0;
  private dragMoved = false;
  private dragShift = false;
  private dragCtrl = false;

  // Double-click detection
  private lastClickTime = 0;
  private lastClickX = 0;
  private lastClickY = 0;

  // Gizmo drag backup
  private gizmoStartPos: Vec3 = [0, 0, 0];
  private gizmoStartRot: Vec3 = [0, 0, 0];
  private gizmoStartScale: Vec3 = [1, 1, 1];
  private gizmoStartAxisT = 0;
  private gizmoStartPlanePt: Vec3 = [0, 0, 0];
  private gizmoStartVerts = new Map<number, Vec3>();
  private gizmoOriginStart: Vec3 = [0, 0, 0];

  // Interactive modeling tool drag snapshot (Extrude/Inset/Bevel live drag!)
  private toolBaseMesh: PolyMesh | null = null;
  private toolNodeId: string | null = null;

  onUpdate: () => void;
  onContextMenu?: (clientX: number, clientY: number) => void;
  onToast?: (msg: string) => void;

  constructor(renderer: ViewportRenderer, scene: SceneManager, onUpdate: () => void) {
    this.renderer = renderer;
    this.scene = scene;
    this.onUpdate = onUpdate;
    this.bindEvents();
  }

  /** Called directly when the user drags on Cinema 4D's top-right viewport corner Pan/Zoom/Orbit icons! */
  startIconCameraDrag(kind: 'cam_pan' | 'cam_zoom' | 'cam_orbit', camId: CameraState['id'], e: PointerEvent): void {
    e.preventDefault();
    e.stopPropagation();
    const pane = this.renderer.activePanes.find(p => p.cam.id === camId) ?? this.renderer.activePanes[0];
    if (!pane) return;
    const { x, y } = this.getCanvasXY(e);
    this.dragPane = pane;
    this.dragStartX = this.dragLastX = x;
    this.dragStartY = this.dragLastY = y;
    this.dragMoved = true;
    this.dragKind = kind === 'cam_orbit' && pane.cam.ortho ? 'cam_pan' : kind;
    this.cameraPivotCross = null; // Icon nav orbits/zooms around view center (exact C4D spec!)
    this.onUpdate();
  }

  clearLiveLastOp(): void {
    this.liveLastOp = null;
  }

  /** Re-applies the active live Extrude / Inset / Bevel / Loop Cut when user adjusts Attribute Manager sliders! */
  reapplyLiveLastOp(): boolean {
    if (!this.liveLastOp) return false;
    const node = this.scene.nodes.get(this.liveLastOp.nodeId);
    if (!node || node.kind !== 'poly') {
      this.liveLastOp = null;
      return false;
    }
    const working = this.liveLastOp.baseMesh.clone();
    const ts = this.toolSettings;
    if (this.liveLastOp.kind === 'extrude') {
      extrudeSelection(working, this.liveLastOp.mode, ts.extrudeOffset, ts.extrudePreserveGroups);
    } else if (this.liveLastOp.kind === 'inset') {
      insetFaces(working, Math.max(0.005, ts.insetOffset), ts.insetPreserveGroups);
    } else if (this.liveLastOp.kind === 'bevel') {
      bevelSelection(working, this.liveLastOp.mode, Math.max(0.005, ts.bevelOffset), ts.bevelSubdiv, ts.bevelDepth);
    } else if (this.liveLastOp.kind === 'loop_cut' && this.liveLastOp.loopEdgeKey) {
      applyLoopCut(working, this.liveLastOp.loopEdgeKey, ts.loopCutOffset, ts.loopCutCuts, ts.loopCutSymmetric);
    }
    node.polyMesh = working;
    this.scene.notify();
    this.onUpdate();
    return true;
  }

  commitSplinePen(closed = false): boolean {
    if (this.splinePenPoints.length < 2) {
      this.splinePenPoints = [];
      this.onUpdate();
      return false;
    }
    this.scene.addCustomSpline(this.splinePenPoints, closed);
    this.splinePenPoints = [];
    this.tool = 'move';
    this.onUpdate();
    return true;
  }

  getOverlayState(): OverlayState {
    const gizmo = this.computeGizmoTransform();
    const gMode: GizmoMode =
      this.tool === 'move' ? 'move' :
      this.tool === 'rotate' ? 'rotate' :
      this.tool === 'scale' ? 'scale' : 'none';

    return {
      mode: this.mode,
      gizmoMode: gizmo ? gMode : 'none',
      gizmoPos: gizmo ? gizmo.pos : null,
      gizmoAxes: gizmo ? gizmo.axes : [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
      hoverAxis: this.hoverAxis,
      activeAxis: this.activeAxis,
      axisLocks: this.axisLocks,
      hoverEdgePositions: this.hoverEdgePositions,
      hoverFacePositions: this.hoverFacePositions,
      hoverPointPosition: this.hoverPointPosition,
      loopCutSegments: this.loopCutSegments,
      splinePenPoints: this.splinePenPoints.length > 0 ? this.splinePenPoints : null,
      cameraPivotCross: this.cameraPivotCross,
      axisEditMode: this.axisEditMode,
    };
  }

  computeGizmoTransform(): { pos: Vec3; axes: [Vec3, Vec3, Vec3] } | null {
    const node = this.scene.getActiveNode();
    if (!node) return null;
    const wm = this.scene.getWorldMatrix(node);
    const localAxes: [Vec3, Vec3, Vec3] = [
      v3Norm(m4TransformDir(wm, [1, 0, 0])),
      v3Norm(m4TransformDir(wm, [0, 1, 0])),
      v3Norm(m4TransformDir(wm, [0, 0, 1])),
    ];
    const axes: [Vec3, Vec3, Vec3] =
      this.coordSpace === 'object' || this.tool === 'scale'
        ? localAxes
        : [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

    if (this.mode === 'model' || this.axisEditMode) {
      return { pos: m4TransformPoint(wm, [0, 0, 0]), axes };
    }
    if (node.kind === 'poly' && node.polyMesh) {
      const center = node.polyMesh.getSelectionCenter(this.mode);
      if (!center) return null;
      return { pos: m4TransformPoint(wm, center), axes };
    }
    if (node.kind === 'spline' && node.splineData && node.splineData.params.preset === 'custom' && node.selectedSplinePts && node.selectedSplinePts.size > 0) {
      let cx = 0, cy = 0, cz = 0, cnt = 0;
      for (const cp of node.splineData.customPoints) {
        if (node.selectedSplinePts.has(cp.id)) { cx += cp.pos[0]; cy += cp.pos[1]; cz += cp.pos[2]; cnt++; }
      }
      if (cnt > 0) return { pos: m4TransformPoint(wm, [cx / cnt, cy / cnt, cz / cnt]), axes };
    }
    return null;
  }

  /** Cinema 4D Frame Selected (O / S) and Frame All (H) */
  frameCamera(selectedOnly: boolean): void {
    let minP: Vec3 = [Infinity, Infinity, Infinity];
    let maxP: Vec3 = [-Infinity, -Infinity, -Infinity];
    let found = false;

    const expand = (p: Vec3) => {
      found = true;
      for (let i = 0; i < 3; i++) {
        if (p[i] < minP[i]) minP[i] = p[i];
        if (p[i] > maxP[i]) maxP[i] = p[i];
      }
    };

    const nodes = selectedOnly && this.scene.selectedNodeIds.size > 0
      ? Array.from(this.scene.selectedNodeIds).map(id => this.scene.nodes.get(id)!).filter(Boolean)
      : Array.from(this.scene.nodes.values());

    for (const node of nodes) {
      const wm = this.scene.getWorldMatrix(node);
      const mesh = this.scene.getEvaluatedMesh(node);
      if (selectedOnly && this.mode !== 'model' && node.kind === 'poly' && node.polyMesh) {
        const vids = node.polyMesh.getSelectedVertexIds(this.mode);
        if (vids.size > 0) {
          for (const vid of vids) {
            const v = node.polyMesh.getVertex(vid);
            if (v) expand(m4TransformPoint(wm, v.pos));
          }
          continue;
        }
      }
      if (mesh && mesh.vertices.length > 0) {
        for (const v of mesh.vertices) expand(m4TransformPoint(wm, v.pos));
      } else if (node.kind === 'spline') {
        const sp = this.scene.getEvaluatedSpline(node);
        if (sp && sp.sampledPts.length > 0) {
          for (const pt of sp.sampledPts) expand(m4TransformPoint(wm, pt));
        } else expand(m4TransformPoint(wm, [0, 0, 0]));
      } else {
        expand(m4TransformPoint(wm, [0, 0, 0]));
      }
    }

    const center: Vec3 = found ? v3Scale(v3Add(minP, maxP), 0.5) : [0, 0.8, 0];
    const radius = found ? Math.max(0.8, v3Dist(minP, maxP) * 0.5) : 2.0;

    for (const cam of Object.values(this.renderer.cameras)) {
      cam.target = v3Copy(center);
      cam.distance = Math.max(2.2, radius * 2.9);
    }
    this.onUpdate();
  }

  private bindEvents(): void {
    const el = this.renderer.canvas;
    el.addEventListener('contextmenu', e => e.preventDefault());
    el.addEventListener('pointerdown', e => this.handlePointerDown(e));
    window.addEventListener('pointermove', e => this.handlePointerMove(e));
    window.addEventListener('pointerup', e => this.handlePointerUp(e));
    el.addEventListener('wheel', e => this.handleWheel(e), { passive: false });
  }

  private getCanvasXY(e: PointerEvent | WheelEvent): { x: number; y: number } {
    const rect = this.renderer.canvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }

  /** Raycast scene meshes or ground workplane to find Cinema 4D's 3D yellow-cross cursor pivot! */
  private pickWorldHitPoint(pane: ViewportPane, x: number, y: number): Vec3 | null {
    let bestHit: Vec3 | null = null;
    let bestDist = Infinity;
    for (const node of this.scene.nodes.values()) {
      if (!this.scene.isVisibleInEditor(node) || this.scene.isConsumedByGenerator(node)) continue;
      const mesh = this.scene.getEvaluatedMesh(node);
      if (!mesh) continue;
      const hit = this.raycastMeshFace(pane, node, mesh, x, y);
      if (hit) {
        const d = v3Dist(pane.eye, hit.hitWorld);
        if (d < bestDist) { bestDist = d; bestHit = hit.hitWorld; }
      }
    }
    if (bestHit) return bestHit;
    const invVP = m4Invert(pane.viewProj);
    const ray = screenToRay(x, y, pane.x, pane.y, pane.w, pane.h, invVP);
    const floorHit = rayPlane(ray, [0, 0, 0], [0, 1, 0]);
    if (floorHit && v3Len(floorHit) < 40) return floorHit;
    return null;
  }

  /** Smoothly shifts camera target to the 3D hit point WITHOUT jumping the camera view! */
  private setCameraPivotToCursor(pane: ViewportPane, x: number, y: number): void {
    const hit = this.pickWorldHitPoint(pane, x, y);
    if (!hit) {
      this.cameraPivotCross = v3Copy(pane.cam.target);
      return;
    }
    this.cameraPivotCross = v3Copy(hit);
    if (pane.cam.ortho) return;
    // Keep exact eye position, re-aim target at hit point smoothly only when orbiting/zooming!
    const eye = this.renderer.computeCameraEye(pane.cam);
    const offset = v3Sub(eye, hit);
    const dist = v3Len(offset);
    if (dist > 0.25 && dist < 200) {
      pane.cam.target = v3Copy(hit);
      pane.cam.distance = dist;
      pane.cam.pitch = Math.max(-1.53, Math.min(1.53, Math.asin(Math.max(-1, Math.min(1, offset[1] / dist)))));
      pane.cam.yaw = Math.atan2(offset[0], offset[2]);
    }
  }

  private handleWheel(e: WheelEvent): void {
    e.preventDefault();
    const { x, y } = this.getCanvasXY(e);
    const pane = this.renderer.getPaneAt(x, y);
    if (!pane) return;

    // In Cinema 4D Loop Cut (K~L): Mouse Wheel adjusts Number of Cuts on the fly!
    if (this.tool === 'loop_cut' && this.mode !== 'model' && !e.altKey) {
      const dir = e.deltaY < 0 ? 1 : -1;
      this.toolSettings.loopCutCuts = Math.max(1, Math.min(10, this.toolSettings.loopCutCuts + dir));
      if (this.liveLastOp?.kind === 'loop_cut') {
        this.reapplyLiveLastOp();
      } else {
        this.updateHover(pane, x, y);
      }
      this.dragHudText = `Loop Cuts: ${this.toolSettings.loopCutCuts}`;
      this.onUpdate();
      return;
    }

    const factor = Math.exp(e.deltaY * 0.0012);
    pane.cam.distance = Math.max(0.35, Math.min(160, pane.cam.distance * factor));
    this.onUpdate();
  }

  private handlePointerDown(e: PointerEvent): void {
    const { x, y } = this.getCanvasXY(e);
    const pane = this.renderer.getPaneAt(x, y);
    if (!pane) return;

    this.dragPane = pane;
    this.dragStartX = this.dragLastX = x;
    this.dragStartY = this.dragLastY = y;
    this.dragMoved = false;
    this.dragShift = e.shiftKey;
    this.dragCtrl = e.ctrlKey || e.metaKey;

    // 1. Official Cinema 4D Camera Navigation:
    // Pan: 1+LMB, Alt+MMB
    if ((this.heldNavKey === '1' && e.button === 0) || (e.altKey && e.button === 1)) {
      this.dragKind = 'cam_pan';
      return;
    }
    // Zoom: 2+LMB, 1+RMB (exact C4D!), Alt+RMB
    if ((this.heldNavKey === '2' && e.button === 0) || (this.heldNavKey === '1' && e.button === 2) || (e.altKey && e.button === 2)) {
      this.setCameraPivotToCursor(pane, x, y);
      this.dragKind = 'cam_zoom';
      this.onUpdate();
      return;
    }
    // Orbit: 3+LMB, Alt+LMB
    if ((this.heldNavKey === '3' && e.button === 0) || (e.altKey && e.button === 0)) {
      if (!pane.cam.ortho) this.setCameraPivotToCursor(pane, x, y);
      this.dragKind = pane.cam.ortho ? 'cam_pan' : 'cam_orbit';
      this.onUpdate();
      return;
    }
    // Middle Mouse Button (without Alt): Short Click = Toggle 1-View / 4-View Quad (exact C4D!), Drag = Pan!
    if (e.button === 1) {
      this.dragKind = 'mmb_maybe_toggle';
      return;
    }
    // Right Mouse Button (without Alt or 1/2/3): Cinema 4D Viewport Modeling Context Menu!
    if (e.button === 2) {
      e.preventDefault();
      e.stopPropagation();
      this.onContextMenu?.(e.clientX, e.clientY);
      return;
    }
    if (e.button !== 0) return;

    // 1b. Interactive Spline Pen Tool
    if (this.tool === 'spline_pen') {
      const invVP = m4Invert(pane.viewProj);
      const ray = screenToRay(x, y, pane.x, pane.y, pane.w, pane.h, invVP);
      const planeNormal: Vec3 =
        pane.cam.id === 'front' ? [0, 0, 1] :
        pane.cam.id === 'right' ? [1, 0, 0] : [0, 1, 0];
      const hit = rayPlane(ray, [0, 0, 0], planeNormal);
      if (hit) {
        const useSnap = this.toolSettings.snapEnabled || e.shiftKey;
        const snap = (v: number) => useSnap ? Math.round(v / this.toolSettings.snapStep) * this.toolSettings.snapStep : v;
        const pt: Vec3 = [snap(hit[0]), snap(hit[1]), snap(hit[2])];
        if (this.splinePenPoints.length >= 3) {
          const sp0 = projectToScreen(this.splinePenPoints[0], pane.viewProj, pane.x, pane.y, pane.w, pane.h);
          if (Math.hypot(x - sp0.x, y - sp0.y) < 14) {
            this.commitSplinePen(true);
            return;
          }
        }
        this.splinePenPoints.push(pt);
        this.onUpdate();
      }
      return;
    }

    // 2. Interactive Loop / Path Cut (K~L) — Dynamic cursor position + Live Post-Cut Slider!
    if (this.tool === 'loop_cut' && this.mode !== 'model') {
      const node = this.scene.getActiveNode();
      if (node && node.kind === 'poly' && node.polyMesh && this.loopCutEdgeKey) {
        this.scene.pushUndo();
        const baseSnap = node.polyMesh.clone();
        const offset = e.shiftKey ? Math.round(this.loopCutHoverT * 10) / 10 : this.loopCutHoverT;
        this.toolSettings.loopCutOffset = Number(offset.toFixed(3));
        const ok = applyLoopCut(
          node.polyMesh,
          this.loopCutEdgeKey,
          this.toolSettings.loopCutOffset,
          this.toolSettings.loopCutCuts,
          this.toolSettings.loopCutSymmetric
        );
        if (ok) {
          this.liveLastOp = {
            kind: 'loop_cut',
            nodeId: node.id,
            mode: this.mode,
            baseMesh: baseSnap,
            loopEdgeKey: this.loopCutEdgeKey,
          };
          this.dragHudText = null;
          this.scene.notify();
          this.onUpdate();
        }
      }
      return;
    }

    // 3. Interactive Modeling Tool Drag (Extrude D, Inset I, Bevel M~S)
    if ((this.tool === 'extrude' || this.tool === 'inset' || this.tool === 'bevel') && this.mode !== 'model') {
      const node = this.scene.getActiveNode();
      if (node && node.kind === 'poly' && node.polyMesh) {
        const hasSel =
          (this.mode === 'polygon' && node.polyMesh.selectedFaces.size > 0) ||
          (this.mode === 'edge' && node.polyMesh.selectedEdges.size > 0) ||
          (this.mode === 'point' && node.polyMesh.selectedVerts.size > 0);
        if (hasSel) {
          this.scene.pushUndo();
          this.toolBaseMesh = node.polyMesh.clone();
          this.toolNodeId = node.id;
          this.dragKind = 'tool_interactive';
          this.dragHudText = `${this.tool.toUpperCase()}: 0.0 cm`;
          this.onUpdate();
          return;
        }
      }
    }

    // 4. Transform Gizmo Hit Test (with Ctrl+Drag Extrude / Duplicate!)
    if (this.tool === 'move' || this.tool === 'rotate' || this.tool === 'scale') {
      const hitAxis = this.pickGizmoAxis(pane, x, y);
      if (hitAxis) {
        this.beginGizmoDrag(pane, hitAxis, x, y, e.ctrlKey || e.metaKey);
        return;
      }
    }

    // 5. Loop Selection (U~L) & Ring Selection (U~B)
    if (this.tool === 'loop_select' || this.tool === 'ring_select') {
      this.executeTopologySelect(pane, x, y, e.shiftKey, e.ctrlKey || e.metaKey);
      return;
    }

    // 6. Rectangle Selection (0)
    if (this.tool === 'rect_select') {
      this.dragKind = 'marquee';
      this.marquee = { x0: x, y0: y, x1: x, y1: y };
      this.onUpdate();
      return;
    }

    // 7. Live Selection (9) brush paint
    if (this.tool === 'live_select' && this.mode !== 'model') {
      this.dragKind = 'live_paint';
      if (!e.shiftKey && !e.ctrlKey && !e.metaKey) {
        const node = this.scene.getActiveNode();
        if (node?.polyMesh) node.polyMesh.deselectAll(this.mode);
      }
      this.applyLiveBrush(pane, x, y, e.ctrlKey || e.metaKey);
      return;
    }

    // 8. Cinema 4D Drag-Anywhere in Empty Viewport for Move/Rotate/Scale!
    // If the user drags > 4px -> transforms freely in camera plane / uniform scale!
    // If the user clicks (< 4px) -> executes standard click selection (or double-click loop/shell)!
    if (this.tool === 'move' || this.tool === 'rotate' || this.tool === 'scale') {
      const gizmo = this.computeGizmoTransform();
      if (gizmo) {
        this.dragKind = 'empty_maybe_transform';
        return;
      }
    }

    // 9. Standard Click Selection (with Double-Click Loop / Connected Shell!)
    this.handleClickOrDoubleClick(pane, x, y, e.shiftKey, e.ctrlKey || e.metaKey);
  }

  private handlePointerMove(e: PointerEvent): void {
    const { x, y } = this.getCanvasXY(e);
    const dx = x - this.dragLastX;
    const dy = y - this.dragLastY;
    this.dragLastX = x;
    this.dragLastY = y;
    const totalMove = Math.hypot(x - this.dragStartX, y - this.dragStartY);
    if (totalMove > 4) this.dragMoved = true;

    if (this.tool === 'live_select' && this.mode !== 'model') {
      this.liveCursor = { x, y };
    } else {
      this.liveCursor = null;
    }

    // Upgrade MMB click to Pan if dragged > 4px
    if (this.dragKind === 'mmb_maybe_toggle' && totalMove > 4) {
      this.dragKind = 'cam_pan';
    }

    // Upgrade Empty Viewport drag to Free Move / Uniform Scale / View Rotate (exact Cinema 4D!)
    if (this.dragKind === 'empty_maybe_transform' && totalMove > 4 && this.dragPane) {
      this.beginGizmoDrag(this.dragPane, 'free', this.dragStartX, this.dragStartY, this.dragCtrl);
      this.updateGizmoDrag(this.dragPane, x, y, e.shiftKey);
      return;
    }

    if (this.dragKind === 'cam_orbit' && this.dragPane) {
      this.dragPane.cam.yaw -= dx * 0.0075;
      this.dragPane.cam.pitch = Math.max(-1.53, Math.min(1.53, this.dragPane.cam.pitch + dy * 0.0075));
      this.onUpdate();
      return;
    }

    if (this.dragKind === 'cam_pan' && this.dragPane) {
      const cam = this.dragPane.cam;
      const eye = this.renderer.computeCameraEye(cam);
      const fwd = v3Norm(v3Sub(cam.target, eye));
      const upRef: Vec3 = cam.id === 'top' ? [0, 0, -1] : [0, 1, 0];
      const right = v3Norm(v3Cross(fwd, upRef));
      const up = v3Cross(right, fwd);
      const panSpeed = cam.distance * 0.00145;
      cam.target = v3Add(cam.target, v3Scale(right, -dx * panSpeed));
      cam.target = v3Add(cam.target, v3Scale(up, dy * panSpeed));
      this.onUpdate();
      return;
    }

    if (this.dragKind === 'cam_zoom' && this.dragPane) {
      // C4D Zoom: dragging RIGHT or UP zooms IN, dragging LEFT or DOWN zooms OUT!
      const factor = Math.exp((dy - dx) * 0.0065);
      this.dragPane.cam.distance = Math.max(0.35, Math.min(160, this.dragPane.cam.distance * factor));
      this.onUpdate();
      return;
    }

    if (this.dragKind === 'gizmo' && this.dragPane) {
      this.updateGizmoDrag(this.dragPane, x, y, e.shiftKey);
      return;
    }

    if (this.dragKind === 'marquee' && this.marquee) {
      this.marquee.x1 = x;
      this.marquee.y1 = y;
      this.onUpdate();
      return;
    }

    if (this.dragKind === 'live_paint' && this.dragPane) {
      this.applyLiveBrush(this.dragPane, x, y, this.dragCtrl);
      return;
    }

    if (this.dragKind === 'tool_interactive' && this.toolBaseMesh && this.toolNodeId) {
      const node = this.scene.nodes.get(this.toolNodeId);
      if (!node) return;
      const deltaPx = x - this.dragStartX;
      const rawVal = deltaPx * 0.006;
      const useSnap = this.toolSettings.snapEnabled || e.shiftKey;
      const val = useSnap
        ? Math.round(rawVal / this.toolSettings.snapStep) * this.toolSettings.snapStep
        : rawVal;
      const working = this.toolBaseMesh.clone();
      if (this.tool === 'extrude') {
        extrudeSelection(working, this.mode, val, this.toolSettings.extrudePreserveGroups);
        this.toolSettings.extrudeOffset = Number(val.toFixed(3));
        this.dragHudText = `Extrude: ${val >= 0 ? '+' : ''}${(val * UNIT_TO_CM).toFixed(1)} cm`;
      } else if (this.tool === 'inset') {
        const insetVal = Math.max(0.005, Math.abs(val));
        insetFaces(working, insetVal, this.toolSettings.insetPreserveGroups);
        this.toolSettings.insetOffset = Number(insetVal.toFixed(3));
        this.dragHudText = `Inset: ${(insetVal * UNIT_TO_CM).toFixed(1)} cm`;
      } else if (this.tool === 'bevel') {
        const bevVal = Math.max(0.005, Math.abs(val));
        bevelSelection(working, this.mode, bevVal, this.toolSettings.bevelSubdiv, this.toolSettings.bevelDepth);
        this.toolSettings.bevelOffset = Number(bevVal.toFixed(3));
        this.dragHudText = `Bevel: ${(bevVal * UNIT_TO_CM).toFixed(1)} cm (Subdiv ${this.toolSettings.bevelSubdiv})`;
      }
      node.polyMesh = working;
      this.scene.notify();
      this.onUpdate();
      return;
    }

    // Idle hover updates (Gizmo hover, Dynamic Loop Cut preview, Component hover highlight)
    const pane = this.renderer.getPaneAt(x, y);
    if (pane) this.updateHover(pane, x, y, e.shiftKey);
  }

  private handlePointerUp(_e: PointerEvent): void {
    // Short Middle-Click toggles Single Viewport <-> 4-View Quad (exact Cinema 4D!)
    if (this.dragKind === 'mmb_maybe_toggle' && this.dragPane) {
      if (this.renderer.layout === 'quad') {
        this.renderer.layout = this.dragPane.cam.id;
      } else {
        this.renderer.layout = 'quad';
      }
      this.dragKind = null;
      this.onUpdate();
      return;
    }

    // Click without drag in Move/Rotate/Scale -> Select / Double-Click!
    if (this.dragKind === 'empty_maybe_transform' && this.dragPane) {
      this.handleClickOrDoubleClick(this.dragPane, this.dragStartX, this.dragStartY, this.dragShift, this.dragCtrl);
    }

    if (this.dragKind === 'marquee' && this.dragPane && this.marquee) {
      this.commitMarqueeSelection(this.dragPane, this.marquee, this.dragShift, this.dragCtrl);
      this.marquee = null;
    }

    if (this.dragKind === 'tool_interactive' && this.toolBaseMesh && this.toolNodeId) {
      // Store as Live Last Op so user can still fine-tune Offset/Subdiv/Depth in Attribute Manager!
      if (this.tool === 'extrude' || this.tool === 'inset' || this.tool === 'bevel') {
        this.liveLastOp = {
          kind: this.tool,
          nodeId: this.toolNodeId,
          mode: this.mode,
          baseMesh: this.toolBaseMesh,
        };
      }
      this.toolBaseMesh = null;
      this.toolNodeId = null;
      this.dragHudText = null;
    }

    if (this.dragKind === 'gizmo') {
      this.activeAxis = null;
      this.dragHudText = null;
      this.scene.notify();
    }

    this.cameraPivotCross = null;
    this.dragKind = null;
    this.onUpdate();
  }

  // ---- Gizmo Picking & Dragging (with Ctrl+Drag Extrude / Duplicate!) ----

  private pickGizmoAxis(pane: ViewportPane, x: number, y: number): GizmoAxis {
    const gizmo = this.computeGizmoTransform();
    if (!gizmo) return null;
    const s = this.renderer.getGizmoWorldScale(pane, gizmo.pos);
    const o2 = projectToScreen(gizmo.pos, pane.viewProj, pane.x, pane.y, pane.w, pane.h);
    if (!o2.visible) return null;

    const [axX, axY, axZ] = gizmo.axes;
    const gMode = this.tool;

    if (gMode === 'move' || gMode === 'scale') {
      const pSize = s * 0.28;
      const planes: { id: GizmoAxis; d1: Vec3; d2: Vec3 }[] = [
        { id: 'xy', d1: axX, d2: axY },
        { id: 'xz', d1: axX, d2: axZ },
        { id: 'yz', d1: axY, d2: axZ },
      ];
      for (const pl of planes) {
        const mid = v3Add(gizmo.pos, v3Add(v3Scale(pl.d1, pSize * 0.55), v3Scale(pl.d2, pSize * 0.55)));
        const m2 = projectToScreen(mid, pane.viewProj, pane.x, pane.y, pane.w, pane.h);
        if (Math.hypot(x - m2.x, y - m2.y) < 12) return pl.id;
      }

      const candidates: { id: GizmoAxis; dir: Vec3 }[] = [
        { id: 'x', dir: axX },
        { id: 'y', dir: axY },
        { id: 'z', dir: axZ },
      ];
      let best: GizmoAxis = null;
      let bestDist = 14;
      for (const c of candidates) {
        const tip = projectToScreen(v3Add(gizmo.pos, v3Scale(c.dir, s * 1.05)), pane.viewProj, pane.x, pane.y, pane.w, pane.h);
        const { dist } = pointToSegment2D(x, y, o2.x, o2.y, tip.x, tip.y);
        if (dist < bestDist) { bestDist = dist; best = c.id; }
      }
      if (best) return best;
      if (Math.hypot(x - o2.x, y - o2.y) < 14) return 'free';
      return null;
    }

    if (gMode === 'rotate') {
      const rings: { id: GizmoAxis; u: Vec3; v: Vec3 }[] = [
        { id: 'x', u: axY, v: axZ },
        { id: 'y', u: axX, v: axZ },
        { id: 'z', u: axX, v: axY },
      ];
      let best: GizmoAxis = null;
      let bestDist = 12;
      const segs = 36;
      for (const rg of rings) {
        for (let i = 0; i < segs; i++) {
          const a0 = (i / segs) * Math.PI * 2;
          const a1 = ((i + 1) / segs) * Math.PI * 2;
          const p0 = projectToScreen(v3Add(gizmo.pos, v3Add(v3Scale(rg.u, Math.cos(a0) * s), v3Scale(rg.v, Math.sin(a0) * s))), pane.viewProj, pane.x, pane.y, pane.w, pane.h);
          const p1 = projectToScreen(v3Add(gizmo.pos, v3Add(v3Scale(rg.u, Math.cos(a1) * s), v3Scale(rg.v, Math.sin(a1) * s))), pane.viewProj, pane.x, pane.y, pane.w, pane.h);
          const { dist } = pointToSegment2D(x, y, p0.x, p0.y, p1.x, p1.y);
          if (dist < bestDist) { bestDist = dist; best = rg.id; }
        }
      }
      return best;
    }

    return null;
  }

  private beginGizmoDrag(pane: ViewportPane, axis: GizmoAxis, x: number, y: number, ctrlHeld = false): void {
    let node = this.scene.getActiveNode();
    let gizmo = this.computeGizmoTransform();
    if (!node || !gizmo) return;

    this.liveLastOp = null;

    // Iconic Cinema 4D Ctrl+Drag!
    if (ctrlHeld) {
      if (this.mode === 'model') {
        // Ctrl+Drag in Model Mode duplicates the object seamlessly!
        const dup = this.scene.duplicateSelectedNode();
        if (dup) {
          dup.pos = v3Copy(node.pos); // keep exact starting spot for smooth drag
          node = dup;
          this.onToast?.('Ctrl+Drag: Objekt dupliziert');
        }
      } else if (node.kind === 'poly' && node.polyMesh && (this.mode === 'polygon' || this.mode === 'edge')) {
        // Ctrl+Drag in Polygon/Edge Mode extrudes a zero-offset shell & drags it immediately!
        this.scene.pushUndo();
        if (extrudeSelection(node.polyMesh, this.mode, 0, true)) {
          this.onToast?.('Ctrl+Drag: Extrude gestartet');
        }
      }
      gizmo = this.computeGizmoTransform();
      if (!gizmo) return;
    } else {
      this.scene.pushUndo();
    }

    this.dragKind = 'gizmo';
    this.activeAxis = axis;
    this.gizmoOriginStart = v3Copy(gizmo.pos);
    this.gizmoStartPos = v3Copy(node.pos);
    this.gizmoStartRot = v3Copy(node.rot);
    this.gizmoStartScale = v3Copy(node.scale);

    const invVP = m4Invert(pane.viewProj);
    const ray = screenToRay(x, y, pane.x, pane.y, pane.w, pane.h, invVP);
    const [axX, axY, axZ] = gizmo.axes;

    if (axis === 'x' || axis === 'y' || axis === 'z') {
      const dir = axis === 'x' ? axX : axis === 'y' ? axY : axZ;
      this.gizmoStartAxisT = closestPointOnAxis(ray, gizmo.pos, dir);
    } else {
      const planeNormal =
        axis === 'xy' ? axZ :
        axis === 'xz' ? axY :
        axis === 'yz' ? axX :
        v3Norm(v3Sub(pane.eye, gizmo.pos));
      this.gizmoStartPlanePt = rayPlane(ray, gizmo.pos, planeNormal) ?? v3Copy(gizmo.pos);
    }

    this.gizmoStartVerts.clear();
    if (node.kind === 'poly' && node.polyMesh) {
      if (this.axisEditMode) {
        for (const v of node.polyMesh.vertices) this.gizmoStartVerts.set(v.id, v3Copy(v.pos));
      } else if (this.mode !== 'model') {
        const vids = node.polyMesh.getSelectedVertexIds(this.mode);
        for (const vid of vids) {
          const v = node.polyMesh.getVertex(vid);
          if (v) this.gizmoStartVerts.set(vid, v3Copy(v.pos));
        }
      }
    } else if (node.kind === 'spline' && node.splineData && node.splineData.params.preset === 'custom' && this.mode === 'point' && node.selectedSplinePts) {
      for (const cp of node.splineData.customPoints) {
        if (node.selectedSplinePts.has(cp.id)) this.gizmoStartVerts.set(cp.id, v3Copy(cp.pos));
      }
    }
  }

  private updateGizmoDrag(pane: ViewportPane, x: number, y: number, shiftQuantize = false): void {
    const node = this.scene.getActiveNode();
    const gizmo = this.computeGizmoTransform();
    if (!node || !gizmo || !this.activeAxis) return;

    const invVP = m4Invert(pane.viewProj);
    const ray = screenToRay(x, y, pane.x, pane.y, pane.w, pane.h, invVP);
    const [axX, axY, axZ] = gizmo.axes;
    const useSnap = this.toolSettings.snapEnabled || shiftQuantize;
    const snap = (v: number, step: number) => useSnap ? Math.round(v / step) * step : v;

    if (this.tool === 'move') {
      let worldDelta: Vec3 = [0, 0, 0];
      if (this.activeAxis === 'x' || this.activeAxis === 'y' || this.activeAxis === 'z') {
        const dir = this.activeAxis === 'x' ? axX : this.activeAxis === 'y' ? axY : axZ;
        const t = closestPointOnAxis(ray, this.gizmoOriginStart, dir);
        const dt = snap(t - this.gizmoStartAxisT, this.toolSettings.snapStep);
        worldDelta = v3Scale(dir, dt);
        this.dragHudText = `Move ${this.activeAxis.toUpperCase()}: ${dt >= 0 ? '+' : ''}${(dt * UNIT_TO_CM).toFixed(1)} cm`;
      } else {
        const planeNormal =
          this.activeAxis === 'xy' ? axZ :
          this.activeAxis === 'xz' ? axY :
          this.activeAxis === 'yz' ? axX :
          v3Norm(v3Sub(pane.eye, this.gizmoOriginStart));
        const hit = rayPlane(ray, this.gizmoOriginStart, planeNormal);
        if (hit) {
          worldDelta = v3Sub(hit, this.gizmoStartPlanePt);
          worldDelta = [
            this.axisLocks.x ? snap(worldDelta[0], this.toolSettings.snapStep) : 0,
            this.axisLocks.y ? snap(worldDelta[1], this.toolSettings.snapStep) : 0,
            this.axisLocks.z ? snap(worldDelta[2], this.toolSettings.snapStep) : 0,
          ];
          this.dragHudText = `Move: ${(worldDelta[0] * UNIT_TO_CM).toFixed(1)}, ${(worldDelta[1] * UNIT_TO_CM).toFixed(1)}, ${(worldDelta[2] * UNIT_TO_CM).toFixed(1)} cm`;
        }
      }

      if (this.axisEditMode && node.kind === 'poly' && node.polyMesh) {
        const parentInv = node.parentId ? m4Invert(this.scene.getWorldMatrix(this.scene.nodes.get(node.parentId)!)) : null;
        const localShift = parentInv ? m4TransformDir(parentInv, worldDelta) : worldDelta;
        node.pos = v3Add(this.gizmoStartPos, localShift);
        const invNode = m4Invert(this.scene.getWorldMatrix(node));
        const meshShift = m4TransformDir(invNode, worldDelta);
        for (const [vid, origP] of this.gizmoStartVerts) {
          const v = node.polyMesh.getVertex(vid);
          if (v) v.pos = v3Sub(origP, meshShift);
        }
        node.polyMesh.markDirty();
      } else if (this.mode === 'model') {
        const parentInv = node.parentId ? m4Invert(this.scene.getWorldMatrix(this.scene.nodes.get(node.parentId)!)) : null;
        const localDelta = parentInv ? m4TransformDir(parentInv, worldDelta) : worldDelta;
        node.pos = v3Add(this.gizmoStartPos, localDelta);
      } else if (node.kind === 'poly' && node.polyMesh) {
        const invWm = m4Invert(this.scene.getWorldMatrix(node));
        const localDelta = m4TransformDir(invWm, worldDelta);
        for (const [vid, origP] of this.gizmoStartVerts) {
          const v = node.polyMesh.getVertex(vid);
          if (v) v.pos = v3Add(origP, localDelta);
        }
        node.polyMesh.markDirty();
      } else if (node.kind === 'spline' && node.splineData && this.mode === 'point') {
        const invWm = m4Invert(this.scene.getWorldMatrix(node));
        const localDelta = m4TransformDir(invWm, worldDelta);
        for (const cp of node.splineData.customPoints) {
          const origP = this.gizmoStartVerts.get(cp.id);
          if (origP) cp.pos = v3Add(origP, localDelta);
        }
      }
    } else if (this.tool === 'rotate') {
      const degRaw = (x - this.dragStartX) * 0.65;
      const deg = snap(degRaw, 5);
      const axis = this.activeAxis === 'free' ? 'y' : this.activeAxis;
      this.dragHudText = `Rotate ${axis.toUpperCase()}: ${deg >= 0 ? '+' : ''}${deg.toFixed(1)}°`;
      if (this.mode === 'model') {
        node.rot = v3Copy(this.gizmoStartRot);
        if (axis === 'y') node.rot[0] = this.gizmoStartRot[0] + deg;
        if (axis === 'x') node.rot[1] = this.gizmoStartRot[1] + deg;
        if (axis === 'z') node.rot[2] = this.gizmoStartRot[2] + deg;
      } else if (node.kind === 'poly' && node.polyMesh) {
        const wm = this.scene.getWorldMatrix(node);
        const invWm = m4Invert(wm);
        const centerLocal = m4TransformPoint(invWm, this.gizmoOriginStart);
        const worldAxis = axis === 'x' ? axX : axis === 'y' ? axY : axZ;
        const localAxis = v3Norm(m4TransformDir(invWm, worldAxis));
        const rotMat = m4RotateAxis(localAxis, deg * DEG2RAD);
        for (const [vid, origP] of this.gizmoStartVerts) {
          const v = node.polyMesh.getVertex(vid);
          if (v) {
            const rel = v3Sub(origP, centerLocal);
            v.pos = v3Add(centerLocal, m4TransformDir(rotMat, rel));
          }
        }
        node.polyMesh.markDirty();
      }
    } else if (this.tool === 'scale') {
      const rawFactor = Math.max(0.05, 1 + (x - this.dragStartX) * 0.008);
      const factor = snap(rawFactor, 0.05);
      const a = this.activeAxis;
      this.dragHudText = `Scale ${a === 'free' ? 'Uniform' : a.toUpperCase()}: ${(factor * 100).toFixed(0)}%`;
      const sx = (a === 'x' || a === 'xy' || a === 'xz' || (a === 'free' && this.axisLocks.x)) ? factor : 1;
      const sy = (a === 'y' || a === 'xy' || a === 'yz' || (a === 'free' && this.axisLocks.y)) ? factor : 1;
      const sz = (a === 'z' || a === 'xz' || a === 'yz' || (a === 'free' && this.axisLocks.z)) ? factor : 1;

      if (this.mode === 'model') {
        node.scale = [this.gizmoStartScale[0] * sx, this.gizmoStartScale[1] * sy, this.gizmoStartScale[2] * sz];
      } else if (node.kind === 'poly' && node.polyMesh) {
        const invWm = m4Invert(this.scene.getWorldMatrix(node));
        const centerLocal = m4TransformPoint(invWm, this.gizmoOriginStart);
        for (const [vid, origP] of this.gizmoStartVerts) {
          const v = node.polyMesh.getVertex(vid);
          if (v) {
            const rel = v3Sub(origP, centerLocal);
            v.pos = [centerLocal[0] + rel[0] * sx, centerLocal[1] + rel[1] * sy, centerLocal[2] + rel[2] * sz];
          }
        }
        node.polyMesh.markDirty();
      }
    }

    this.onUpdate();
  }

  // ---- Picking & Double-Click Selection ----

  private handleClickOrDoubleClick(pane: ViewportPane, x: number, y: number, shift: boolean, ctrl: boolean): void {
    const now = performance.now();
    const isDbl = (now - this.lastClickTime < 340) && Math.hypot(x - this.lastClickX, y - this.lastClickY) < 8;
    this.lastClickTime = now;
    this.lastClickX = x;
    this.lastClickY = y;

    if (isDbl && this.mode !== 'model') {
      const node = this.scene.getActiveNode();
      if (node && node.kind === 'poly' && node.polyMesh) {
        const mesh = node.polyMesh;
        if (this.mode === 'edge') {
          const hit = this.pickNearestEdge(pane, node, mesh, x, y);
          if (hit) {
            const loop = mesh.getEdgeLoop(hit.key);
            if (!shift && !ctrl) mesh.selectedEdges.clear();
            for (const k of loop) { if (ctrl) mesh.selectedEdges.delete(k); else mesh.selectedEdges.add(k); }
            mesh.version++;
            this.scene.notify();
            this.onUpdate();
            return;
          }
        } else if (this.mode === 'polygon') {
          const hit = this.raycastMeshFace(pane, node, mesh, x, y);
          if (hit) {
            const shell = mesh.getConnectedFaces(hit.faceId);
            if (!shift && !ctrl) mesh.selectedFaces.clear();
            for (const f of shell) { if (ctrl) mesh.selectedFaces.delete(f); else mesh.selectedFaces.add(f); }
            mesh.version++;
            this.scene.notify();
            this.onUpdate();
            return;
          }
        }
      }
    }

    this.executeClickSelect(pane, x, y, shift, ctrl);
  }

  private raycastMeshFace(pane: ViewportPane, node: SceneNode, mesh: PolyMesh, x: number, y: number): { faceId: number; t: number; hitWorld: Vec3 } | null {
    const invVP = m4Invert(pane.viewProj);
    const worldRay = screenToRay(x, y, pane.x, pane.y, pane.w, pane.h, invVP);
    const wm = this.scene.getWorldMatrix(node);
    const invWm = m4Invert(wm);
    const localOrigin = m4TransformPoint(invWm, worldRay.origin);
    const localDir = v3Norm(m4TransformDir(invWm, worldRay.dir));
    const localRay = { origin: localOrigin, dir: localDir };

    const tags = this.scene.getEffectiveMaterialTags(node);
    const uv = tags[0]?.uv ?? { projection: 'uvw', tileU: 1, tileV: 1, offsetU: 0, offsetV: 0 };
    const gpu = this.renderer.getOrBuildMeshGPU(node.id, mesh, node.phongEnabled ? node.phongAngle : 0, uv);
    const pos = gpu.renderData.triPositions;
    const triToFace = gpu.renderData.triToFaceId;

    let bestT = Infinity;
    let bestFace = -1;
    for (let ti = 0; ti < triToFace.length; ti++) {
      const bi = ti * 9;
      const a: Vec3 = [pos[bi], pos[bi + 1], pos[bi + 2]];
      const b: Vec3 = [pos[bi + 3], pos[bi + 4], pos[bi + 5]];
      const c: Vec3 = [pos[bi + 6], pos[bi + 7], pos[bi + 8]];
      const t = rayTriangle(localRay, a, b, c, true);
      if (t !== null && t < bestT) {
        bestT = t;
        bestFace = triToFace[ti];
      }
    }
    if (bestFace === -1) return null;
    const hitLocal = v3Add(localOrigin, v3Scale(localDir, bestT));
    return { faceId: bestFace, t: bestT, hitWorld: m4TransformPoint(wm, hitLocal) };
  }

  private pickNearestEdge(pane: ViewportPane, node: SceneNode, mesh: PolyMesh, x: number, y: number, maxDist = 14): { key: string; t: number } | null {
    mesh.ensureTopo();
    const wm = this.scene.getWorldMatrix(node);
    let bestKey: string | null = null;
    let bestScore = maxDist;
    let bestT = 0.5;
    let bestZ = Infinity;

    for (const [k, e] of mesh.getEdges()) {
      const pa = m4TransformPoint(wm, mesh.getVertex(e.a)!.pos);
      const pb = m4TransformPoint(wm, mesh.getVertex(e.b)!.pos);
      const sa = projectToScreen(pa, pane.viewProj, pane.x, pane.y, pane.w, pane.h);
      const sb = projectToScreen(pb, pane.viewProj, pane.x, pane.y, pane.w, pane.h);
      if (!sa.visible && !sb.visible) continue;
      const { dist, t } = pointToSegment2D(x, y, sa.x, sa.y, sb.x, sb.y);
      const z = sa.z * (1 - t) + sb.z * t;
      if (dist < bestScore || (Math.abs(dist - bestScore) < 3 && z < bestZ)) {
        bestScore = dist;
        bestKey = k;
        bestT = t;
        bestZ = z;
      }
    }
    return bestKey ? { key: bestKey, t: bestT } : null;
  }

  private pickNearestVertex(pane: ViewportPane, node: SceneNode, mesh: PolyMesh, x: number, y: number, maxDist = 14): number | null {
    const wm = this.scene.getWorldMatrix(node);
    let bestId: number | null = null;
    let bestDist = maxDist;
    let bestZ = Infinity;
    for (const v of mesh.vertices) {
      const wp = m4TransformPoint(wm, v.pos);
      const sp = projectToScreen(wp, pane.viewProj, pane.x, pane.y, pane.w, pane.h);
      if (!sp.visible) continue;
      const d = Math.hypot(x - sp.x, y - sp.y);
      if (d < bestDist || (Math.abs(d - bestDist) < 3 && sp.z < bestZ)) {
        bestDist = d;
        bestId = v.id;
        bestZ = sp.z;
      }
    }
    return bestId;
  }

  private executeClickSelect(pane: ViewportPane, x: number, y: number, shift: boolean, ctrl: boolean): void {
    if (this.mode === 'model') {
      let bestNodeId: string | null = null;
      let bestDist = Infinity;
      for (const node of this.scene.nodes.values()) {
        if (!this.scene.isVisibleInEditor(node) || this.scene.isConsumedByGenerator(node)) continue;
        const mesh = this.scene.getEvaluatedMesh(node);
        if (!mesh) continue;
        const hit = this.raycastMeshFace(pane, node, mesh, x, y);
        if (hit) {
          const d = v3Dist(pane.eye, hit.hitWorld);
          if (d < bestDist) { bestDist = d; bestNodeId = node.id; }
        }
      }
      if (bestNodeId) {
        if (shift) this.scene.selectedNodeIds.add(bestNodeId);
        else if (ctrl) this.scene.selectedNodeIds.delete(bestNodeId);
        else this.scene.selectedNodeIds = new Set([bestNodeId]);
      } else if (!shift && !ctrl) {
        this.scene.selectedNodeIds.clear();
      }
      this.scene.notify();
      this.onUpdate();
      return;
    }

    const node = this.scene.getActiveNode();
    if (!node) return;
    if (node.kind === 'spline' && node.splineData && node.splineData.params.preset === 'custom' && this.mode === 'point') {
      const wm = this.scene.getWorldMatrix(node);
      let bestId: number | null = null;
      let bestDist = 16;
      for (const cp of node.splineData.customPoints) {
        const sp = projectToScreen(m4TransformPoint(wm, cp.pos), pane.viewProj, pane.x, pane.y, pane.w, pane.h);
        if (!sp.visible) continue;
        const d = Math.hypot(x - sp.x, y - sp.y);
        if (d < bestDist) { bestDist = d; bestId = cp.id; }
      }
      if (!node.selectedSplinePts) node.selectedSplinePts = new Set();
      if (!shift && !ctrl) node.selectedSplinePts.clear();
      if (bestId !== null) {
        if (ctrl) node.selectedSplinePts.delete(bestId);
        else node.selectedSplinePts.add(bestId);
      }
      this.scene.notify();
      this.onUpdate();
      return;
    }
    if (node.kind !== 'poly' || !node.polyMesh) return;
    const mesh = node.polyMesh;

    if (this.mode === 'polygon') {
      const hit = this.raycastMeshFace(pane, node, mesh, x, y);
      if (!shift && !ctrl) mesh.selectedFaces.clear();
      if (hit) {
        if (ctrl) mesh.selectedFaces.delete(hit.faceId);
        else mesh.selectedFaces.add(hit.faceId);
      }
    } else if (this.mode === 'edge') {
      const hit = this.pickNearestEdge(pane, node, mesh, x, y);
      if (!shift && !ctrl) mesh.selectedEdges.clear();
      if (hit) {
        if (ctrl) mesh.selectedEdges.delete(hit.key);
        else mesh.selectedEdges.add(hit.key);
      }
    } else if (this.mode === 'point') {
      const vid = this.pickNearestVertex(pane, node, mesh, x, y);
      if (!shift && !ctrl) mesh.selectedVerts.clear();
      if (vid !== null) {
        if (ctrl) mesh.selectedVerts.delete(vid);
        else mesh.selectedVerts.add(vid);
      }
    }
    mesh.version++;
    this.scene.notify();
    this.onUpdate();
  }

  private executeTopologySelect(pane: ViewportPane, x: number, y: number, shift: boolean, ctrl: boolean): void {
    const node = this.scene.getActiveNode();
    if (!node || node.kind !== 'poly' || !node.polyMesh) return;
    const mesh = node.polyMesh;

    if (this.mode === 'edge') {
      const hit = this.pickNearestEdge(pane, node, mesh, x, y);
      if (!hit) return;
      const items = this.tool === 'loop_select' ? mesh.getEdgeLoop(hit.key) : mesh.getEdgeRing(hit.key);
      if (!shift && !ctrl) mesh.selectedEdges.clear();
      for (const k of items) {
        if (ctrl) mesh.selectedEdges.delete(k); else mesh.selectedEdges.add(k);
      }
    } else if (this.mode === 'polygon') {
      const faceHit = this.raycastMeshFace(pane, node, mesh, x, y);
      const edgeHit = this.pickNearestEdge(pane, node, mesh, x, y, 28);
      if (!faceHit || !edgeHit) return;
      const faces = mesh.getPolygonLoop(faceHit.faceId, edgeHit.key);
      if (!shift && !ctrl) mesh.selectedFaces.clear();
      for (const fid of faces) {
        if (ctrl) mesh.selectedFaces.delete(fid); else mesh.selectedFaces.add(fid);
      }
    }
    mesh.version++;
    this.scene.notify();
    this.onUpdate();
  }

  private applyLiveBrush(pane: ViewportPane, x: number, y: number, remove: boolean): void {
    const node = this.scene.getActiveNode();
    if (!node || node.kind !== 'poly' || !node.polyMesh) return;
    const mesh = node.polyMesh;
    const wm = this.scene.getWorldMatrix(node);
    const r = this.toolSettings.liveRadius;
    let changed = false;

    if (this.mode === 'point') {
      for (const v of mesh.vertices) {
        const sp = projectToScreen(m4TransformPoint(wm, v.pos), pane.viewProj, pane.x, pane.y, pane.w, pane.h);
        if (sp.visible && Math.hypot(sp.x - x, sp.y - y) <= r) {
          if (remove) mesh.selectedVerts.delete(v.id); else mesh.selectedVerts.add(v.id);
          changed = true;
        }
      }
    } else if (this.mode === 'edge') {
      for (const [k, e] of mesh.getEdges()) {
        const sa = projectToScreen(m4TransformPoint(wm, mesh.getVertex(e.a)!.pos), pane.viewProj, pane.x, pane.y, pane.w, pane.h);
        const sb = projectToScreen(m4TransformPoint(wm, mesh.getVertex(e.b)!.pos), pane.viewProj, pane.x, pane.y, pane.w, pane.h);
        if (!sa.visible && !sb.visible) continue;
        if (pointToSegment2D(x, y, sa.x, sa.y, sb.x, sb.y).dist <= r) {
          if (remove) mesh.selectedEdges.delete(k); else mesh.selectedEdges.add(k);
          changed = true;
        }
      }
    } else if (this.mode === 'polygon') {
      const hit = this.raycastMeshFace(pane, node, mesh, x, y);
      if (hit) {
        if (remove) mesh.selectedFaces.delete(hit.faceId); else mesh.selectedFaces.add(hit.faceId);
        changed = true;
      }
    }

    if (changed) {
      mesh.version++;
      this.scene.notify();
      this.onUpdate();
    }
  }

  private commitMarqueeSelection(pane: ViewportPane, m: MarqueeRect, shift: boolean, ctrl: boolean): void {
    const minX = Math.min(m.x0, m.x1), maxX = Math.max(m.x0, m.x1);
    const minY = Math.min(m.y0, m.y1), maxY = Math.max(m.y0, m.y1);
    if (maxX - minX < 4 && maxY - minY < 4) {
      this.executeClickSelect(pane, m.x0, m.y0, shift, ctrl);
      return;
    }

    if (this.mode === 'model') {
      if (!shift && !ctrl) this.scene.selectedNodeIds.clear();
      for (const node of this.scene.nodes.values()) {
        if (!this.scene.isVisibleInEditor(node) || this.scene.isConsumedByGenerator(node)) continue;
        const sp = projectToScreen(m4TransformPoint(this.scene.getWorldMatrix(node), [0, 0, 0]), pane.viewProj, pane.x, pane.y, pane.w, pane.h);
        if (sp.visible && sp.x >= minX && sp.x <= maxX && sp.y >= minY && sp.y <= maxY) {
          if (ctrl) this.scene.selectedNodeIds.delete(node.id); else this.scene.selectedNodeIds.add(node.id);
        }
      }
      this.scene.notify();
      return;
    }

    const node = this.scene.getActiveNode();
    if (!node || node.kind !== 'poly' || !node.polyMesh) return;
    const mesh = node.polyMesh;
    const wm = this.scene.getWorldMatrix(node);
    const inBox = (p: Vec3) => {
      const sp = projectToScreen(m4TransformPoint(wm, p), pane.viewProj, pane.x, pane.y, pane.w, pane.h);
      return sp.visible && sp.x >= minX && sp.x <= maxX && sp.y >= minY && sp.y <= maxY;
    };

    if (this.mode === 'point') {
      if (!shift && !ctrl) mesh.selectedVerts.clear();
      for (const v of mesh.vertices) {
        if (inBox(v.pos)) {
          if (ctrl) mesh.selectedVerts.delete(v.id); else mesh.selectedVerts.add(v.id);
        }
      }
    } else if (this.mode === 'edge') {
      if (!shift && !ctrl) mesh.selectedEdges.clear();
      for (const [k, e] of mesh.getEdges()) {
        const pa = mesh.getVertex(e.a)!.pos, pb = mesh.getVertex(e.b)!.pos;
        const mid: Vec3 = [(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5, (pa[2] + pb[2]) * 0.5];
        if (inBox(mid) || (inBox(pa) && inBox(pb))) {
          if (ctrl) mesh.selectedEdges.delete(k); else mesh.selectedEdges.add(k);
        }
      }
    } else if (this.mode === 'polygon') {
      if (!shift && !ctrl) mesh.selectedFaces.clear();
      for (const f of mesh.faces) {
        if (inBox(mesh.computeFaceCenter(f))) {
          if (ctrl) mesh.selectedFaces.delete(f.id); else mesh.selectedFaces.add(f.id);
        }
      }
    }
    mesh.version++;
    this.scene.notify();
  }

  private updateHover(pane: ViewportPane, x: number, y: number, shiftSnap = false): void {
    const prevAxis = this.hoverAxis;
    this.hoverAxis = (this.tool === 'move' || this.tool === 'rotate' || this.tool === 'scale')
      ? this.pickGizmoAxis(pane, x, y)
      : null;

    this.hoverEdgePositions = null;
    this.hoverFacePositions = null;
    this.hoverPointPosition = null;
    this.loopCutSegments = null;
    this.loopCutEdgeKey = null;

    const node = this.scene.getActiveNode();
    if (node && node.kind === 'poly' && node.polyMesh && this.mode !== 'model') {
      const mesh = node.polyMesh;
      if (this.tool === 'loop_cut') {
        const hit = this.pickNearestEdge(pane, node, mesh, x, y, 24);
        if (hit) {
          this.loopCutEdgeKey = hit.key;
          const clampedT = Math.max(0.03, Math.min(0.97, hit.t));
          const displayT = shiftSnap ? Math.max(0.1, Math.min(0.9, Math.round(clampedT * 10) / 10)) : clampedT;
          this.loopCutHoverT = displayT;
          this.dragHudText = this.toolSettings.loopCutCuts > 1
            ? `Loop Cut: ${this.toolSettings.loopCutCuts} Cuts (Mausrad: Anzahl)`
            : `Loop Cut: ${(displayT * 100).toFixed(1)}%${shiftSnap ? ' [Snap]' : ' (Shift=10% Snap, Mausrad=Cuts)'}`;
          const prev = computeLoopCutPreview(
            mesh,
            hit.key,
            displayT,
            this.toolSettings.loopCutCuts,
            this.toolSettings.loopCutSymmetric
          );
          if (prev && prev.segments.length > 0) {
            const arr: number[] = [];
            for (const [a, b] of prev.segments) arr.push(...a, ...b);
            this.loopCutSegments = new Float32Array(arr);
          }
        } else {
          this.dragHudText = null;
        }
      } else if (this.mode === 'edge' && !this.hoverAxis) {
        const hit = this.pickNearestEdge(pane, node, mesh, x, y, 14);
        if (hit) {
          const keys =
            this.tool === 'loop_select' ? mesh.getEdgeLoop(hit.key) :
            this.tool === 'ring_select' ? mesh.getEdgeRing(hit.key) : [hit.key];
          const arr: number[] = [];
          for (const k of keys) {
            const [a, b] = parseEdgeKey(k);
            const va = mesh.getVertex(a)?.pos, vb = mesh.getVertex(b)?.pos;
            if (va && vb) arr.push(...va, ...vb);
          }
          this.hoverEdgePositions = new Float32Array(arr);
        }
      } else if (this.mode === 'point' && !this.hoverAxis) {
        const vid = this.pickNearestVertex(pane, node, mesh, x, y, 14);
        if (vid !== null) {
          const v = mesh.getVertex(vid);
          if (v) this.hoverPointPosition = v3Copy(v.pos);
        }
      } else if (this.mode === 'polygon' && !this.hoverAxis) {
        const hit = this.raycastMeshFace(pane, node, mesh, x, y);
        if (hit) {
          const f = mesh.getFace(hit.faceId);
          if (f && f.verts.length >= 3) {
            const arr: number[] = [];
            const p0 = mesh.getVertex(f.verts[0])!.pos;
            for (let i = 1; i < f.verts.length - 1; i++) {
              const p1 = mesh.getVertex(f.verts[i])!.pos;
              const p2 = mesh.getVertex(f.verts[i + 1])!.pos;
              arr.push(...p0, ...p1, ...p2);
            }
            this.hoverFacePositions = new Float32Array(arr);
          }
        }
      }
    }

    if (prevAxis !== this.hoverAxis || this.mode !== 'model' || this.liveCursor) {
      this.onUpdate();
    }
  }
}

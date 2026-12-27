import { SceneManager, SceneNode, isGeneratorKind } from '../core/scene';
import { ComponentMode, UVProjection } from '../core/polymesh';
import { SplineInterpolation, SplinePlane } from '../core/splines';
import { BooleOperation } from '../core/boole';
import { MaterialDef, ProceduralTexType, renderMaterialPreviewDataUrl } from '../core/materials';
import {
  applyPlaneCut,
  bevelSelection,
  bridgeSelection,
  closePolygonHoles,
  deleteSelectedComponents,
  dissolveSelection,
  extrudeSelection,
  flipNormals,
  insetFaces,
  optimizeMesh,
  pokeFaces,
  solidifyMesh,
  subdivideMesh,
  toggleCreaseSelectedEdges,
  triangulateMesh,
  weldSelectedVertices,
} from '../core/ops';
import {
  ImportResult,
  exportProjectJSON,
  exportSceneFBX,
  exportSceneGLB,
  exportSceneGLTF,
  exportSceneMTL,
  exportSceneOBJ,
  exportScenePLY,
  exportSceneSTLBinary,
  importC4DFile,
  importFBX,
  importGLTFOrGLB,
  importOBJ,
  importPLY,
  importProjectJSON,
  importSTL,
  triggerDownload,
} from '../core/io';
import { CameraState, ShadingMode, ViewLayout, ViewportRenderer } from '../viewport/renderer';
import { ActiveTool, ViewportController } from '../viewport/controller';
import { Vec3 } from '../core/math';
import {
  CoordPosSpace,
  CoordSizeMode,
  UNIT_TO_CM,
  applyCoordinateManager,
  centerAxisToObject,
  evalC4DFormula,
  readCoordinateManager,
} from '../core/coords';
import { ICONS } from './icons';

type AttrTab = 'object' | 'tool' | 'material' | 'tags';
type HotkeyPrefix = 'M' | 'U' | 'K' | 'N' | null;

interface HotkeyOption {
  key: string;
  label: string;
  action: () => void;
}

interface CommanderEntry {
  name: string;
  category: string;
  shortcut?: string;
  keywords?: string;
  action: () => void;
}

export class C4DApp {
  root: HTMLElement;
  scene: SceneManager;
  renderer!: ViewportRenderer;
  ctrl!: ViewportController;

  attrTab: AttrTab = 'object';
  hotkeyPrefix: HotkeyPrefix = null;
  showShortcutsModal = false;
  showCommander = false;
  commanderQuery = '';
  commanderIdx = 0;
  ctxMenu: { x: number; y: number } | null = null;
  openMenu: string | null = null;
  toastText: string | null = null;
  private toastTimer: number | null = null;

  // Authentic Cinema 4D Coordinate Manager state
  coordPosSpace: CoordPosSpace = 'object_rel';
  coordSizeMode: CoordSizeMode = 'size';
  coordDirty = false;
  private coordDraft: { pos: Vec3; size: Vec3; rot: Vec3 } | null = null;

  private canvas!: HTMLCanvasElement;
  private vpWrap!: HTMLElement;
  private overlayLayer!: HTMLElement;
  private objTreeEl!: HTMLElement;
  private attrBodyEl!: HTMLElement;
  private attrTabsEl!: HTMLElement;
  private matGridEl!: HTMLElement;
  private coordBarEl!: HTMLElement;
  private toolbarEl!: HTMLElement;
  private leftBarEl!: HTMLElement;
  private menubarEl!: HTMLElement;

  private rafPending = false;
  private matPreviewCache = new Map<string, { ver: number; url: string }>();
  private dragNodeId: string | null = null;
  private dragMatId: string | null = null;

  constructor(root: HTMLElement) {
    this.root = root;
    this.scene = new SceneManager();
    this.buildShell();
    this.renderer = new ViewportRenderer(this.canvas);
    this.ctrl = new ViewportController(this.renderer, this.scene, () => this.scheduleRender());
    this.ctrl.onContextMenu = (x, y) => {
      this.ctxMenu = { x, y };
      this.hotkeyPrefix = null;
      this.renderViewportOverlays();
    };
    this.ctrl.onToast = msg => this.toast(msg);

    this.scene.onChange(() => {
      this.coordDirty = false;
      this.coordDraft = null;
      this.refreshUI();
      this.scheduleRender();
    });

    this.bindGlobalKeys();
    this.bindFileDrop();
    this.refreshUI();
    this.scheduleRender();
    window.addEventListener('resize', () => this.scheduleRender());
  }

  toast(msg: string): void {
    this.toastText = msg;
    if (this.toastTimer) window.clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => {
      this.toastText = null;
      this.renderViewportOverlays();
    }, 2200);
    this.renderViewportOverlays();
  }

  scheduleRender(): void {
    if (this.rafPending) return;
    this.rafPending = true;
    requestAnimationFrame(() => {
      this.rafPending = false;
      this.renderer.render(this.scene, this.ctrl.getOverlayState(), () => this.scheduleRender());
      this.renderViewportOverlays();
      this.updateCoordInputs();
    });
  }

  private buildShell(): void {
    this.root.innerHTML = `
      <div class="c4d-shell">
        <header class="c4d-menubar" id="c4d-menubar"></header>
        <div class="c4d-toolbar" id="c4d-toolbar"></div>
        <aside class="c4d-leftbar" id="c4d-leftbar"></aside>
        <main class="c4d-viewport-wrap" id="c4d-vp-wrap">
          <canvas class="c4d-canvas" id="c4d-canvas"></canvas>
          <div id="c4d-vp-overlay"></div>
        </main>
        <section class="c4d-bottom">
          <div class="c4d-coord-manager" id="c4d-coord-bar"></div>
          <div class="c4d-mat-manager">
            <div class="panel-header">
              <span>Material Manager</span>
              <div class="panel-actions">
                <button class="mini-btn primary" id="btn-mat-new" title="Neues Material erstellen">+ Neu</button>
                <button class="mini-btn" id="btn-mat-assign-obj" title="Ausgewähltes Material dem Objekt zuweisen">Auf Objekt</button>
                <button class="mini-btn" id="btn-mat-assign-poly" title="Ausgewähltes Material nur auf selektierte Polygone zuweisen">Auf Selektion</button>
              </div>
            </div>
            <div class="mat-grid" id="c4d-mat-grid"></div>
          </div>
        </section>
        <aside class="c4d-right">
          <div class="c4d-obj-manager">
            <div class="panel-header">
              <span>Object Manager</span>
              <div class="panel-actions">
                <button class="mini-btn" id="btn-obj-sds" title="Subdivision Surface über aktives Objekt legen">+SDS</button>
                <button class="mini-btn" id="btn-obj-sym" title="Symmetry über aktives Objekt legen">+Sym</button>
                <button class="mini-btn" id="btn-obj-del" title="Objekt löschen">Del</button>
              </div>
            </div>
            <div class="obj-tree" id="c4d-obj-tree"></div>
          </div>
          <div class="c4d-attr-manager">
            <div class="panel-header"><span>Attribute Manager</span></div>
            <div class="attr-tabs" id="c4d-attr-tabs"></div>
            <div class="attr-body" id="c4d-attr-body"></div>
          </div>
        </aside>
      </div>
      <input type="file" id="hidden-file-input" style="display:none" />
      <input type="file" id="hidden-tex-input" accept="image/*" style="display:none" />
    `;

    this.menubarEl = document.getElementById('c4d-menubar')!;
    this.toolbarEl = document.getElementById('c4d-toolbar')!;
    this.leftBarEl = document.getElementById('c4d-leftbar')!;
    this.vpWrap = document.getElementById('c4d-vp-wrap')!;
    this.canvas = document.getElementById('c4d-canvas') as HTMLCanvasElement;
    this.overlayLayer = document.getElementById('c4d-vp-overlay')!;
    this.coordBarEl = document.getElementById('c4d-coord-bar')!;
    this.matGridEl = document.getElementById('c4d-mat-grid')!;
    this.objTreeEl = document.getElementById('c4d-obj-tree')!;
    this.attrTabsEl = document.getElementById('c4d-attr-tabs')!;
    this.attrBodyEl = document.getElementById('c4d-attr-body')!;

    document.getElementById('btn-mat-new')!.onclick = () => {
      this.scene.addMaterial();
      this.attrTab = 'material';
      this.refreshUI();
    };
    document.getElementById('btn-mat-assign-obj')!.onclick = () => this.assignActiveMaterial(false);
    document.getElementById('btn-mat-assign-poly')!.onclick = () => this.assignActiveMaterial(true);
    document.getElementById('btn-obj-sds')!.onclick = () => { this.scene.addGenerator('sds', true); this.toast('Subdivision Surface hinzugefügt'); };
    document.getElementById('btn-obj-sym')!.onclick = () => { this.scene.addGenerator('symmetry', true); this.toast('Symmetry Generator hinzugefügt'); };
    document.getElementById('btn-obj-del')!.onclick = () => this.scene.deleteSelectedNodes();

    // Double-click empty Material Manager space creates a new Material (classic C4D muscle memory!)
    this.matGridEl.ondblclick = e => {
      if (e.target === this.matGridEl) {
        this.scene.addMaterial();
        this.attrTab = 'material';
        this.refreshUI();
      }
    };

    // Allow dropping Material onto Viewport to assign to active object / selected polys!
    this.vpWrap.addEventListener('dragover', e => { if (this.dragMatId) e.preventDefault(); });
    this.vpWrap.addEventListener('drop', e => {
      if (this.dragMatId) {
        e.preventDefault();
        const active = this.scene.getActiveNode();
        if (active) {
          const toPolys = this.ctrl.mode === 'polygon' && active.kind === 'poly' && (active.polyMesh?.selectedFaces.size ?? 0) > 0;
          this.scene.assignMaterialToNode(active.id, this.dragMatId, toPolys);
          this.toast(toPolys ? 'Material auf selektierte Polygone zugewiesen' : `Material auf "${active.name}" zugewiesen`);
        }
        this.dragMatId = null;
      }
    });

    // Close open menus & RMB context menu on click outside
    window.addEventListener('pointerdown', e => {
      const t = e.target as HTMLElement;
      if (e.button === 2 && t === this.canvas) return;
      if (this.ctxMenu && !t.closest('.c4d-ctx-menu')) {
        this.ctxMenu = null;
        this.renderViewportOverlays();
      }
    });
    window.addEventListener('click', e => {
      if (!(e.target as HTMLElement).closest('.menu-item')) {
        if (this.openMenu) { this.openMenu = null; this.renderMenubar(); }
      }
    });
  }

  private bindFileDrop(): void {
    this.vpWrap.addEventListener('dragover', e => {
      if (e.dataTransfer?.types.includes('Files')) e.preventDefault();
    });
    this.vpWrap.addEventListener('drop', e => {
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      e.preventDefault();
      this.handleImportFile(file);
    });
  }

  private async handleImportFile(file: File): Promise<void> {
    const ext = file.name.toLowerCase().split('.').pop() || '';
    const baseName = file.name.replace(/\.[^.]+$/, '');
    try {
      const buffer = await file.arrayBuffer();
      if (ext === 'json' || ext === 'k4d') {
        const text = new TextDecoder().decode(new Uint8Array(buffer));
        if (importProjectJSON(this.scene, text)) {
          this.ctrl.frameCamera(false);
          this.toast(`Projekt "${file.name}" geladen`);
        } else {
          this.toast('Ungültige Projektdatei');
        }
        return;
      }

      let res: ImportResult;
      if (ext === 'obj') {
        res = importOBJ(new TextDecoder().decode(new Uint8Array(buffer)), baseName);
      } else if (ext === 'stl') {
        res = importSTL(buffer, baseName);
      } else if (ext === 'fbx') {
        res = await importFBX(buffer, baseName);
      } else if (ext === 'glb' || ext === 'gltf') {
        res = importGLTFOrGLB(buffer, baseName);
      } else if (ext === 'ply') {
        res = importPLY(buffer, baseName);
      } else if (ext === 'c4d') {
        res = importC4DFile(buffer, file.name);
        if (res.info) {
          const text = new TextDecoder().decode(new Uint8Array(buffer));
          if (importProjectJSON(this.scene, text)) {
            this.ctrl.frameCamera(false);
            this.toast(`Kino4D-Projekt "${file.name}" geladen`);
            return;
          }
        }
      } else {
        this.toast(`Format ".${ext}" nicht unterstützt (nutze FBX, GLB, glTF, OBJ, STL, PLY, JSON)`);
        return;
      }

      if (res.warning) {
        alert(res.warning);
        this.toast(res.warning.slice(0, 90) + '...');
        return;
      }
      if (res.meshes.length === 0) {
        this.toast(`Keine Geometrie in "${file.name}" gefunden`);
        return;
      }

      this.scene.pushUndo();
      const addedIds: string[] = [];
      let totalPts = 0, totalPolys = 0;
      for (const entry of res.meshes) {
        const node = this.scene.addPolyNode(entry.name, entry.mesh, entry.material, true);
        addedIds.push(node.id);
        totalPts += entry.mesh.vertices.length;
        totalPolys += entry.mesh.faces.length;
      }
      this.scene.selectedNodeIds = new Set(addedIds);
      this.scene.notify();
      this.ctrl.frameCamera(true);
      this.toast(`${ext.toUpperCase()} importiert: ${res.meshes.length} Obj., ${totalPts} Pts, ${totalPolys} Polys`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.toast(`Import-Fehler (${ext.toUpperCase()}): ${msg}`);
    }
  }

  private openFilePicker(accept: string): void {
    const input = document.getElementById('hidden-file-input') as HTMLInputElement;
    input.accept = accept;
    input.value = '';
    input.onchange = () => {
      if (input.files?.[0]) this.handleImportFile(input.files[0]);
    };
    input.click();
  }

  private openTexturePicker(onDataUrl: (url: string) => void): void {
    const input = document.getElementById('hidden-tex-input') as HTMLInputElement;
    input.value = '';
    input.onchange = () => {
      const file = input.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => onDataUrl(String(reader.result));
      reader.readAsDataURL(file);
    };
    input.click();
  }

  // ---- Component Mode Switching with C4D Auto-Convert UX ----

  setMode(mode: ComponentMode, convertSelection = false): void {
    const prev = this.ctrl.mode;
    const node = this.scene.getActiveNode();
    if (mode !== 'model' && node && node.kind === 'primitive') {
      this.scene.makeEditable(node.id);
      this.toast(`"${node.name}" automatisch in Polygon-Objekt konvertiert (C)`);
    } else if (mode === 'point' && node && node.kind === 'spline' && node.splineData?.params.preset !== 'custom') {
      this.scene.makeEditable(node.id);
      this.toast(`Spline "${node.name}" in editierbare Punkte konvertiert (C)`);
    } else if (mode !== 'model' && node && (node.kind === 'sds' || node.kind === 'symmetry') && node.childrenIds[0]) {
      const child = this.scene.nodes.get(node.childrenIds[0]);
      if (child) {
        if (child.kind === 'primitive') this.scene.makeEditable(child.id);
        this.scene.selectedNodeIds = new Set([child.id]);
      }
    }
    const active = this.scene.getActiveNode();
    if (convertSelection && active?.kind === 'poly' && active.polyMesh) {
      active.polyMesh.convertSelection(prev, mode);
    }
    this.ctrl.mode = mode;
    this.ctrl.clearLiveLastOp();
    this.coordDirty = false;
    this.coordDraft = null;
    if (mode === 'model' && (this.ctrl.tool === 'extrude' || this.ctrl.tool === 'inset' || this.ctrl.tool === 'bevel' || this.ctrl.tool === 'loop_cut')) {
      this.ctrl.tool = 'move';
    }
    this.refreshUI();
    this.scheduleRender();
  }

  setTool(tool: ActiveTool): void {
    if ((tool === 'extrude' || tool === 'inset' || tool === 'bevel' || tool === 'loop_cut' || tool === 'plane_cut') && this.ctrl.mode === 'model') {
      this.setMode(tool === 'bevel' || tool === 'loop_cut' ? 'edge' : 'polygon');
    }
    if (this.ctrl.tool !== tool) {
      this.ctrl.clearLiveLastOp();
    }
    this.ctrl.tool = tool;
    if (tool !== 'live_select' && tool !== 'rect_select' && tool !== 'loop_select' && tool !== 'ring_select') {
      this.ctrl.lastNonSelectTool = tool;
    }
    if (tool === 'extrude' || tool === 'inset' || tool === 'bevel' || tool === 'loop_cut' || tool === 'plane_cut' || tool === 'live_select') {
      this.attrTab = 'tool';
    }
    this.refreshUI();
    this.scheduleRender();
  }

  private withActivePoly(fn: (mesh: NonNullable<SceneNode['polyMesh']>, node: SceneNode) => boolean | string): void {
    let node = this.scene.getActiveNode();
    if (!node) { this.toast('Kein Objekt ausgewählt'); return; }
    if (node.kind === 'primitive') {
      this.scene.makeEditable(node.id);
      node = this.scene.getActiveNode()!;
    }
    if (!node || node.kind !== 'poly' || !node.polyMesh) {
      this.toast('Bitte ein Polygon-Objekt auswählen (oder C drücken)');
      return;
    }
    this.scene.pushUndo();
    const res = fn(node.polyMesh, node);
    if (res === false) {
      this.scene.undo(); // nothing changed
      return;
    }
    if (typeof res === 'string') this.toast(res);
    this.scene.notify();
    this.scheduleRender();
  }

  private assignActiveMaterial(toSelectedPolysOnly: boolean): void {
    const matId = this.scene.selectedMaterialId;
    const node = this.scene.getActiveNode();
    if (!matId || !node) { this.toast('Bitte Objekt und Material auswählen'); return; }
    if (toSelectedPolysOnly && (node.kind !== 'poly' || !node.polyMesh || node.polyMesh.selectedFaces.size === 0)) {
      this.toast('Bitte zuerst Polygone im Polygon-Modus selektieren');
      return;
    }
    this.scene.assignMaterialToNode(node.id, matId, toSelectedPolysOnly);
    this.toast(toSelectedPolysOnly ? 'Material auf selektierte Polygone zugewiesen' : `Material auf "${node.name}" zugewiesen`);
  }

  // ---- Cinema 4D Authentic Hotkeys & Two-Key Sequences (M~, U~, K~, N~) ----

  private getHotkeyOptions(prefix: HotkeyPrefix): HotkeyOption[] {
    if (prefix === 'M') {
      return [
        { key: 'S', label: 'Bevel (Kanten/Flächen/Punkte)', action: () => this.setTool('bevel') },
        { key: 'T', label: 'Extrude', action: () => this.setTool('extrude') },
        { key: 'W', label: 'Extrude Inner (Inset)', action: () => this.setTool('inset') },
        { key: 'D', label: 'Close Polygon Hole', action: () => this.withActivePoly(m => { const c = closePolygonHoles(m); return c > 0 ? `${c} Loch/Löcher geschlossen` : (this.toast('Keine offenen Löcher gefunden'), false); }) },
        { key: 'N', label: 'Dissolve (Kanten/Punkte)', action: () => this.withActivePoly(m => dissolveSelection(m, this.ctrl.mode) ? 'Elemente aufgelöst (Dissolve)' : (this.toast('Bitte Kanten oder Punkte selektieren'), false)) },
        { key: 'Q', label: 'Weld (Punkte verschweißen)', action: () => this.withActivePoly(m => weldSelectedVertices(m, this.ctrl.mode) ? 'Punkte verschweißt (Weld)' : (this.toast('Mindestens 2 Punkte selektieren'), false)) },
        { key: 'B', label: 'Bridge (Kanten/Polygone)', action: () => this.withActivePoly(m => bridgeSelection(m, this.ctrl.mode) ? 'Bridge erstellt' : (this.toast('Genau 2 Kanten oder 2 Polygone selektieren'), false)) },
      ];
    }
    if (prefix === 'K') {
      return [
        { key: 'L', label: 'Loop / Path Cut', action: () => this.setTool('loop_cut') },
        { key: 'J', label: 'Plane Cut (X/Y/Z)', action: () => this.setTool('plane_cut') },
      ];
    }
    if (prefix === 'U') {
      return [
        { key: 'L', label: 'Loop Selection', action: () => { if (this.ctrl.mode === 'model') this.setMode('edge'); this.setTool('loop_select'); } },
        { key: 'B', label: 'Ring Selection', action: () => { if (this.ctrl.mode === 'model') this.setMode('edge'); this.setTool('ring_select'); } },
        { key: 'Y', label: 'Grow Selection', action: () => this.withActivePoly(m => { m.growSelection(this.ctrl.mode); return 'Selektion erweitert'; }) },
        { key: 'K', label: 'Shrink Selection', action: () => this.withActivePoly(m => { m.shrinkSelection(this.ctrl.mode); return 'Selektion verkleinert'; }) },
        { key: 'I', label: 'Invert Selection', action: () => this.withActivePoly(m => { m.invertSelection(this.ctrl.mode); return 'Selektion invertiert'; }) },
        { key: 'S', label: 'Subdivide', action: () => this.withActivePoly(m => { subdivideMesh(m, this.ctrl.toolSettings.subdivSmooth); return 'Mesh unterteilt (Subdivide)'; }) },
        { key: 'O', label: 'Optimize (Punkte verschmelzen)', action: () => this.withActivePoly(m => { const n = optimizeMesh(m, 0.005); return `Optimize: ${n} doppelte Punkte verschmolzen`; }) },
        { key: 'R', label: 'Reverse / Flip Normals', action: () => this.withActivePoly(m => { flipNormals(m); return 'Normalen umgekehrt'; }) },
      ];
    }
    if (prefix === 'N') {
      return [
        { key: 'A', label: 'Gouraud Shading', action: () => this.setShading('gouraud') },
        { key: 'B', label: 'Gouraud Shading (Lines)', action: () => this.setShading('gouraud_lines') },
        { key: 'C', label: 'Constant Shading', action: () => this.setShading('constant') },
        { key: 'E', label: 'Hidden Line', action: () => this.setShading('hidden_line') },
        { key: 'G', label: 'Lines (Wireframe)', action: () => this.setShading('wireframe') },
      ];
    }
    return [];
  }

  setShading(s: ShadingMode): void {
    this.renderer.shading = s;
    this.refreshUI();
    this.scheduleRender();
  }

  setLayout(l: ViewLayout): void {
    this.renderer.layout = l;
    this.scheduleRender();
  }

  openCommander(): void {
    this.showCommander = true;
    this.commanderQuery = '';
    this.commanderIdx = 0;
    this.ctxMenu = null;
    this.hotkeyPrefix = null;
    this.renderViewportOverlays();
    requestAnimationFrame(() => {
      const inp = document.getElementById('c4d-commander-input') as HTMLInputElement | null;
      inp?.focus();
    });
  }

  private bindGlobalKeys(): void {
    window.addEventListener('keydown', e => {
      // Shift + C opens Cinema 4D Commander from anywhere (unless typing in an input)
      const target = e.target as HTMLElement;
      const inInput = target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT');
      if (inInput) {
        if (e.key === 'Escape') {
          if (this.showCommander) {
            this.showCommander = false;
            this.renderViewportOverlays();
          } else {
            target.blur();
          }
        }
        return;
      }

      const key = e.key.toUpperCase();

      // Cinema 4D Commander (Shift + C)!
      if (e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey && key === 'C') {
        e.preventDefault();
        this.openCommander();
        return;
      }

      // Cinema 4D Group Objects (Alt + G)!
      if (e.altKey && !e.ctrlKey && !e.metaKey && key === 'G') {
        e.preventDefault();
        if (this.scene.groupSelectedNodes()) this.toast('Objekte unter Null gruppiert (Alt+G)');
        return;
      }

      // Cinema 4D Camera Nav keys (hold 1=Pan, 2=Zoom, 3=Orbit!)
      if (!e.ctrlKey && !e.metaKey && (e.key === '1' || e.key === '2' || e.key === '3')) {
        this.ctrl.heldNavKey = e.key;
        return;
      }

      // Commit active Spline Pen on Enter
      if (e.key === 'Enter' && this.ctrl.tool === 'spline_pen') {
        e.preventDefault();
        if (this.ctrl.commitSplinePen(false)) this.toast('Spline erstellt');
        this.refreshUI();
        return;
      }

      // Close modal/commander/context menu, cancel hotkey popup, commit live op, or cancel Spline Pen
      if (e.key === 'Escape') {
        if (this.ctrl.tool === 'spline_pen' && this.ctrl.splinePenPoints.length > 0) {
          this.ctrl.splinePenPoints = [];
          this.ctrl.tool = 'move';
          this.toast('Spline Pen abgebrochen');
          this.refreshUI();
          this.scheduleRender();
          return;
        }
        if (this.ctrl.liveLastOp) {
          this.ctrl.clearLiveLastOp();
          this.toast('Live-Operation bestätigt');
          this.refreshUI();
          return;
        }
        this.hotkeyPrefix = null;
        this.showShortcutsModal = false;
        this.showCommander = false;
        this.ctxMenu = null;
        this.renderViewportOverlays();
        return;
      }

      // Undo / Redo
      if ((e.ctrlKey || e.metaKey) && key === 'Z' && !e.shiftKey) {
        e.preventDefault();
        this.ctrl.clearLiveLastOp();
        if (this.scene.undo()) this.toast('Rückgängig (Undo)');
        return;
      }
      if ((e.ctrlKey || e.metaKey) && (key === 'Y' || (key === 'Z' && e.shiftKey))) {
        e.preventDefault();
        this.ctrl.clearLiveLastOp();
        if (this.scene.redo()) this.toast('Wiederherstellen (Redo)');
        return;
      }
      // Select All / Deselect All
      if ((e.ctrlKey || e.metaKey) && key === 'A') {
        e.preventDefault();
        const node = this.scene.getActiveNode();
        if (this.ctrl.mode !== 'model' && node?.kind === 'poly' && node.polyMesh) {
          if (e.shiftKey) node.polyMesh.deselectAll(this.ctrl.mode);
          else node.polyMesh.selectAll(this.ctrl.mode);
          this.scene.notify();
        }
        return;
      }
      // Duplicate object (Ctrl+D)
      if ((e.ctrlKey || e.metaKey) && key === 'D') {
        e.preventDefault();
        this.scene.duplicateSelectedNode();
        return;
      }

      // Handle second key of C4D two-key sequence (M~, U~, K~, N~)
      if (this.hotkeyPrefix) {
        const opts = this.getHotkeyOptions(this.hotkeyPrefix);
        const match = opts.find(o => o.key === key);
        this.hotkeyPrefix = null;
        if (match) {
          e.preventDefault();
          match.action();
        }
        this.renderViewportOverlays();
        return;
      }

      // F1–F5 Viewport Layouts (EXACT Cinema 4D!)
      if (e.key === 'F1') { e.preventDefault(); this.setLayout('persp'); return; }
      if (e.key === 'F2') { e.preventDefault(); this.setLayout('top'); return; }
      if (e.key === 'F3') { e.preventDefault(); this.setLayout('right'); return; }
      if (e.key === 'F4') { e.preventDefault(); this.setLayout('front'); return; }
      if (e.key === 'F5') { e.preventDefault(); this.setLayout(this.renderer.layout === 'quad' ? 'persp' : 'quad'); return; }

      // Delete
      if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        if (this.ctrl.mode === 'model') {
          this.scene.deleteSelectedNodes();
        } else {
          this.withActivePoly(m => deleteSelectedComponents(m, this.ctrl.mode) ? 'Komponenten gelöscht' : false);
        }
        return;
      }

      if (e.ctrlKey || e.metaKey || e.altKey) return;

      // Start C4D two-key prefix
      if (key === 'M' || key === 'U' || key === 'K' || key === 'N') {
        e.preventDefault();
        this.hotkeyPrefix = key;
        this.renderViewportOverlays();
        return;
      }

      // Single-key Cinema 4D shortcuts!
      switch (key) {
        case 'E': this.setTool('move'); break;
        case 'R': this.setTool('rotate'); break;
        case 'T': this.setTool('scale'); break;
        case '9': this.setTool('live_select'); break;
        case '0': this.setTool('rect_select'); break;
        case 'C':
          if (this.ctrl.tool === 'spline_pen' && this.ctrl.splinePenPoints.length >= 3) {
            this.ctrl.commitSplinePen(true);
            this.toast('Geschlossener Spline erstellt');
            this.refreshUI();
          } else if (this.scene.makeEditable()) {
            this.toast('Konvertiert (Make Editable)');
          }
          break;
        case 'D': this.setTool('extrude'); break;
        case 'I': this.setTool('inset'); break;
        case 'B':
          this.withActivePoly(m => bridgeSelection(m, this.ctrl.mode) ? 'Bridge erstellt' : (this.toast('Bridge: 2 Kanten oder 2 Polygone selektieren'), false));
          break;
        case 'W':
          this.ctrl.coordSpace = this.ctrl.coordSpace === 'world' ? 'object' : 'world';
          this.toast(`Koordinatensystem: ${this.ctrl.coordSpace === 'world' ? 'World' : 'Object'}`);
          this.refreshUI();
          this.scheduleRender();
          break;
        case 'L':
          this.ctrl.axisEditMode = !this.ctrl.axisEditMode;
          this.toast(this.ctrl.axisEditMode ? 'Axis Modification Modus AKTIV (L)' : 'Axis Modification Modus AUS');
          this.refreshUI();
          this.scheduleRender();
          break;
        case 'X': this.ctrl.axisLocks.x = !this.ctrl.axisLocks.x; this.refreshUI(); break;
        case 'Y': this.ctrl.axisLocks.y = !this.ctrl.axisLocks.y; this.refreshUI(); break;
        case 'Z': this.ctrl.axisLocks.z = !this.ctrl.axisLocks.z; this.refreshUI(); break;
        case 'O':
        case 'S':
          this.ctrl.frameCamera(true);
          break;
        case 'H':
          this.ctrl.frameCamera(false);
          break;
        case 'Q': {
          // Cinema 4D Q toggles active or parent Generator (SDS, Symmetry, Boole, NURBS) on/off!
          const active = this.scene.getActiveNode();
          if (active) {
            const gen = isGeneratorKind(active.kind)
              ? active
              : (active.parentId ? this.scene.nodes.get(active.parentId) : null);
            if (gen && isGeneratorKind(gen.kind)) {
              this.scene.pushUndo();
              gen.enabled = !gen.enabled;
              this.scene.notify();
              this.toast(`${gen.name}: ${gen.enabled ? 'AN' : 'AUS'} (Q)`);
            }
          }
          break;
        }
        case ' ': {
          e.preventDefault();
          // Authentic Cinema 4D Spacebar: toggle between Live Selection and last active modeling/transform tool!
          this.setTool(this.ctrl.tool === 'live_select' ? this.ctrl.lastNonSelectTool : 'live_select');
          break;
        }
      }
    });

    window.addEventListener('keyup', e => {
      if (e.key === '1' || e.key === '2' || e.key === '3') {
        if (this.ctrl.heldNavKey === e.key) this.ctrl.heldNavKey = null;
      }
    });
  }

  // ---- UI Rendering ----

  refreshUI(): void {
    this.renderMenubar();
    this.renderToolbar();
    this.renderLeftbar();
    this.renderObjectManager();
    this.renderAttributeManager();
    this.renderMaterialManager();
    this.renderCoordBar();
    this.renderViewportOverlays();
  }

  private renderMenubar(): void {
    const menus: { id: string; label: string; items: (null | { label: string; shortcut?: string; action: () => void })[] }[] = [
      {
        id: 'file', label: 'File', items: [
          { label: 'Neu (Leere Szene)', action: () => { this.scene.initBlankScene(); this.toast('Leere Szene erstellt'); } },
          { label: 'Demo-Szene laden', action: () => { this.scene.initDefaultScene(); this.ctrl.frameCamera(false); } },
          null,
          { label: '3D-Datei importieren (FBX, GLB, OBJ, STL, PLY, C4D)...', action: () => this.openFilePicker('.fbx,.glb,.gltf,.obj,.stl,.ply,.c4d,.json,.k4d') },
          { label: 'FBX importieren (.fbx — ASCII & Binary)...', action: () => this.openFilePicker('.fbx') },
          { label: 'glTF / GLB importieren (.glb, .gltf)...', action: () => this.openFilePicker('.glb,.gltf') },
          { label: 'OBJ / STL / PLY importieren...', action: () => this.openFilePicker('.obj,.stl,.ply') },
          { label: 'Projekt laden (.k4d.json)...', action: () => this.openFilePicker('.json,.k4d') },
          null,
          { label: 'Export: Autodesk FBX 7.4 (.fbx — für Cinema 4D!)', action: () => { triggerDownload('model.fbx', exportSceneFBX(this.scene), 'text/plain'); this.toast('FBX 7.4 exportiert (direkt C4D-kompatibel)'); } },
          { label: 'Export: glTF 2.0 Binary (.glb)', action: () => triggerDownload('model.glb', exportSceneGLB(this.scene), 'model/gltf-binary') },
          { label: 'Export: glTF 2.0 JSON (.gltf)', action: () => triggerDownload('model.gltf', exportSceneGLTF(this.scene), 'model/gltf+json') },
          { label: 'Export: Wavefront OBJ (.obj)', action: () => triggerDownload('model.obj', exportSceneOBJ(this.scene), 'text/plain') },
          { label: 'Export: Material Library (.mtl)', action: () => triggerDownload('model.mtl', exportSceneMTL(this.scene), 'text/plain') },
          { label: 'Export: Binary STL (.stl)', action: () => triggerDownload('model.stl', exportSceneSTLBinary(this.scene), 'application/octet-stream') },
          { label: 'Export: PLY (.ply)', action: () => triggerDownload('model.ply', exportScenePLY(this.scene), 'text/plain') },
          null,
          { label: 'Kino4D Projekt speichern (.k4d.json)', action: () => triggerDownload('scene.k4d.json', exportProjectJSON(this.scene), 'application/json') },
        ],
      },
      {
        id: 'edit', label: 'Edit', items: [
          { label: 'Undo', shortcut: 'Ctrl+Z', action: () => this.scene.undo() },
          { label: 'Redo', shortcut: 'Ctrl+Y', action: () => this.scene.redo() },
          null,
          { label: 'Commander (Schnellsuche)', shortcut: 'Shift+C', action: () => this.openCommander() },
          { label: 'Duplizieren', shortcut: 'Ctrl+D', action: () => this.scene.duplicateSelectedNode() },
          { label: 'Group Objects (Null)', shortcut: 'Alt+G', action: () => { if (this.scene.groupSelectedNodes()) this.toast('Objekte gruppiert (Alt+G)'); } },
          { label: 'Reset Transform (PSR)', action: () => { if (this.scene.resetTransform()) this.toast('Transform zurückgesetzt (PSR = 0)'); } },
          { label: 'Axis Center to Object', action: () => { if (centerAxisToObject(this.scene)) this.toast('Objekt-Achse zentriert'); else this.toast('Polygon-Objekt auswählen'); } },
          { label: 'Löschen', shortcut: 'Del', action: () => this.ctrl.mode === 'model' ? this.scene.deleteSelectedNodes() : this.withActivePoly(m => deleteSelectedComponents(m, this.ctrl.mode)) },
          null,
          { label: 'Frame Selected', shortcut: 'O', action: () => this.ctrl.frameCamera(true) },
          { label: 'Frame All', shortcut: 'H', action: () => this.ctrl.frameCamera(false) },
        ],
      },
      {
        id: 'create', label: 'Create', items: [
          { label: 'Cube', action: () => this.scene.addPrimitive('cube') },
          { label: 'Sphere', action: () => this.scene.addPrimitive('sphere') },
          { label: 'Cylinder', action: () => this.scene.addPrimitive('cylinder') },
          { label: 'Cone', action: () => this.scene.addPrimitive('cone') },
          { label: 'Torus', action: () => this.scene.addPrimitive('torus') },
          { label: 'Tube', action: () => this.scene.addPrimitive('tube') },
          { label: 'Capsule', action: () => this.scene.addPrimitive('capsule') },
          { label: 'Plane', action: () => this.scene.addPrimitive('plane') },
          { label: 'Disc', action: () => this.scene.addPrimitive('disc') },
          null,
          { label: 'Spline Pen (Freihand zeichnen)', action: () => { this.ctrl.splinePenPoints = []; this.setTool('spline_pen'); this.attrTab = 'tool'; this.toast('Spline Pen: Im Viewport klicken, Enter = Fertig, C = Schließen'); } },
          { label: 'Spline: Circle', action: () => this.scene.addSpline('circle') },
          { label: 'Spline: Rectangle', action: () => this.scene.addSpline('rectangle') },
          { label: 'Spline: Star', action: () => this.scene.addSpline('star') },
          { label: 'Spline: n-Side', action: () => this.scene.addSpline('nside') },
          { label: 'Spline: Cogwheel (Zahnrad)', action: () => this.scene.addSpline('cogwheel') },
          { label: 'Spline: Helix', action: () => this.scene.addSpline('helix') },
          { label: 'Spline: Arc', action: () => this.scene.addSpline('arc') },
          { label: 'Spline: L-Profile', action: () => this.scene.addSpline('profile_l') },
          null,
          { label: 'NURBS: Extrude', action: () => { this.scene.addGenerator('extrude_nurbs', true); this.toast('Extrude NURBS erstellt'); } },
          { label: 'NURBS: Lathe', action: () => { this.scene.addGenerator('lathe_nurbs', true); this.toast('Lathe NURBS erstellt'); } },
          { label: 'NURBS: Sweep (Profil + Pfad)', action: () => { this.scene.addGenerator('sweep_nurbs', true); this.toast('Sweep NURBS erstellt'); } },
          { label: 'NURBS: Loft (Mehrere Splines)', action: () => { this.scene.addGenerator('loft_nurbs', true); this.toast('Loft NURBS erstellt'); } },
          null,
          { label: 'Generator: Boole (CSG)', action: () => { this.scene.addGenerator('boole', true); this.toast('Boole Generator erstellt (A subtract B)'); } },
          { label: 'Generator: Subdivision Surface (SDS)', action: () => this.scene.addGenerator('sds', true) },
          { label: 'Generator: Symmetry', action: () => this.scene.addGenerator('symmetry', true) },
          { label: 'Null Object', action: () => this.scene.addGenerator('null', false) },
        ],
      },
      {
        id: 'select', label: 'Select', items: [
          { label: 'Live Selection', shortcut: '9', action: () => this.setTool('live_select') },
          { label: 'Rectangle Selection', shortcut: '0', action: () => this.setTool('rect_select') },
          { label: 'Loop Selection', shortcut: 'U~L', action: () => { if (this.ctrl.mode === 'model') this.setMode('edge'); this.setTool('loop_select'); } },
          { label: 'Ring Selection', shortcut: 'U~B', action: () => { if (this.ctrl.mode === 'model') this.setMode('edge'); this.setTool('ring_select'); } },
          null,
          { label: 'Grow Selection', shortcut: 'U~Y', action: () => this.withActivePoly(m => { m.growSelection(this.ctrl.mode); return true; }) },
          { label: 'Shrink Selection', shortcut: 'U~K', action: () => this.withActivePoly(m => { m.shrinkSelection(this.ctrl.mode); return true; }) },
          { label: 'Invert Selection', shortcut: 'U~I', action: () => this.withActivePoly(m => { m.invertSelection(this.ctrl.mode); return true; }) },
          { label: 'Select All', shortcut: 'Ctrl+A', action: () => this.withActivePoly(m => { m.selectAll(this.ctrl.mode); return true; }) },
          { label: 'Deselect All', shortcut: 'Ctrl+Shift+A', action: () => this.withActivePoly(m => { m.deselectAll(this.ctrl.mode); return true; }) },
        ],
      },
      {
        id: 'mesh', label: 'Mesh', items: [
          { label: 'Make Editable', shortcut: 'C', action: () => this.scene.makeEditable() },
          { label: 'Axis Center to Object', action: () => { if (centerAxisToObject(this.scene)) this.toast('Objekt-Achse zentriert'); else this.toast('Polygon-Objekt auswählen'); } },
          null,
          { label: 'Extrude', shortcut: 'D / M~T', action: () => this.setTool('extrude') },
          { label: 'Extrude Inner (Inset)', shortcut: 'I / M~W', action: () => this.setTool('inset') },
          { label: 'Bevel', shortcut: 'M~S', action: () => this.setTool('bevel') },
          { label: 'Loop / Path Cut', shortcut: 'K~L', action: () => this.setTool('loop_cut') },
          { label: 'Plane Cut', shortcut: 'K~J', action: () => this.setTool('plane_cut') },
          { label: 'Bridge', shortcut: 'B', action: () => this.withActivePoly(m => bridgeSelection(m, this.ctrl.mode)) },
          { label: 'Close Polygon Hole', shortcut: 'M~D', action: () => this.withActivePoly(m => closePolygonHoles(m) > 0) },
          null,
          { label: 'Dissolve', shortcut: 'M~N', action: () => this.withActivePoly(m => dissolveSelection(m, this.ctrl.mode)) },
          { label: 'Weld', shortcut: 'M~Q', action: () => this.withActivePoly(m => weldSelectedVertices(m, this.ctrl.mode)) },
          { label: 'Subdivide (Linear)', shortcut: 'U~S', action: () => this.withActivePoly(m => subdivideMesh(m, false)) },
          { label: 'Subdivide (Smooth)', action: () => this.withActivePoly(m => subdivideMesh(m, true)) },
          { label: 'Solidify / Thicken', action: () => this.withActivePoly(m => solidifyMesh(m, this.ctrl.toolSettings.solidifyThickness)) },
          { label: 'Optimize (Merge Close Points)', shortcut: 'U~O', action: () => this.withActivePoly(m => { const n = optimizeMesh(m, 0.005); return `${n} Punkte optimiert`; }) },
          { label: 'Flip Normals', shortcut: 'U~R', action: () => this.withActivePoly(m => flipNormals(m)) },
          { label: 'Triangulate', action: () => this.withActivePoly(m => triangulateMesh(m)) },
          { label: 'Poke Faces', action: () => this.withActivePoly(m => pokeFaces(m)) },
          { label: 'Toggle Phong Break / Crease', action: () => this.withActivePoly(m => toggleCreaseSelectedEdges(m) ? 'Crease / Phong Break umgeschaltet' : false) },
        ],
      },
      {
        id: 'display', label: 'Display', items: [
          { label: 'Gouraud Shading', shortcut: 'N~A', action: () => this.setShading('gouraud') },
          { label: 'Gouraud Shading (Lines)', shortcut: 'N~B', action: () => this.setShading('gouraud_lines') },
          { label: 'Constant Shading', shortcut: 'N~C', action: () => this.setShading('constant') },
          { label: 'Hidden Line', shortcut: 'N~E', action: () => this.setShading('hidden_line') },
          { label: 'Lines (Wireframe)', shortcut: 'N~G', action: () => this.setShading('wireframe') },
          null,
          { label: `X-Ray: ${this.renderer.xRay ? 'AN' : 'AUS'}`, action: () => { this.renderer.xRay = !this.renderer.xRay; this.refreshUI(); this.scheduleRender(); } },
          { label: `Workplane Grid: ${this.renderer.showGrid ? 'AN' : 'AUS'}`, action: () => { this.renderer.showGrid = !this.renderer.showGrid; this.scheduleRender(); } },
          null,
          { label: 'Perspective', shortcut: 'F1', action: () => this.setLayout('persp') },
          { label: 'Top', shortcut: 'F2', action: () => this.setLayout('top') },
          { label: 'Right', shortcut: 'F3', action: () => this.setLayout('right') },
          { label: 'Front', shortcut: 'F4', action: () => this.setLayout('front') },
          { label: '4-View Quad', shortcut: 'F5', action: () => this.setLayout('quad') },
        ],
      },
    ];

    this.menubarEl.innerHTML = '';
    const brand = document.createElement('div');
    brand.className = 'c4d-brand';
    brand.innerHTML = `<span class="c4d-brand-dot"></span><span>KINO 4D</span>`;
    this.menubarEl.appendChild(brand);

    for (const m of menus) {
      const wrap = document.createElement('div');
      wrap.className = `menu-item${this.openMenu === m.id ? ' open' : ''}`;
      const btn = document.createElement('button');
      btn.className = 'menu-btn';
      btn.textContent = m.label;
      btn.onclick = () => {
        this.openMenu = this.openMenu === m.id ? null : m.id;
        this.renderMenubar();
      };
      wrap.appendChild(btn);

      const dd = document.createElement('div');
      dd.className = 'menu-dropdown';
      for (const item of m.items) {
        if (!item) {
          const sep = document.createElement('div');
          sep.className = 'menu-sep';
          dd.appendChild(sep);
          continue;
        }
        const b = document.createElement('button');
        b.className = 'menu-entry';
        b.innerHTML = `<span>${item.label}</span>${item.shortcut ? `<span class="shortcut">${item.shortcut}</span>` : ''}`;
        b.onclick = () => {
          this.openMenu = null;
          item.action();
          this.refreshUI();
        };
        dd.appendChild(b);
      }
      wrap.appendChild(dd);
      this.menubarEl.appendChild(wrap);
    }

    const right = document.createElement('div');
    right.className = 'menubar-right';
    right.innerHTML = `
      <button class="mini-btn" id="btn-c4d-commander" title="Cinema 4D Commander — Alle Befehle &amp; Objekte suchen (Shift+C)">⌕ Commander (Shift+C)</button>
      <button class="mini-btn" id="btn-c4d-help">C4D Shortcuts (?)</button>
    `;
    this.menubarEl.appendChild(right);
    document.getElementById('btn-c4d-commander')!.onclick = () => this.openCommander();
    document.getElementById('btn-c4d-help')!.onclick = () => {
      this.showShortcutsModal = !this.showShortcutsModal;
      this.renderViewportOverlays();
    };
  }

  private renderToolbar(): void {
    const t = this.ctrl.tool;
    const btn = (id: string, icon: string, title: string, active = false, extraCls = '', label = '') =>
      `<button class="tb-btn ${extraCls} ${active ? 'active' : ''}" id="${id}" title="${title}">${icon}${label ? `<span class="tb-btn-text">${label}</span>` : ''}</button>`;

    this.toolbarEl.innerHTML = `
      <div class="tb-group">
        ${btn('tb-undo', ICONS.undo, 'Undo (Ctrl+Z)')}
        ${btn('tb-redo', ICONS.redo, 'Redo (Ctrl+Y)')}
      </div>
      <div class="tb-group">
        ${btn('tb-live', ICONS.liveSelect, 'Live Selection (9)', t === 'live_select')}
        ${btn('tb-rect', ICONS.rectSelect, 'Rectangle Selection (0)', t === 'rect_select')}
        ${btn('tb-loop', ICONS.loopSelect, 'Loop Selection (U~L)', t === 'loop_select')}
        ${btn('tb-ring', ICONS.ringSelect, 'Ring Selection (U~B)', t === 'ring_select')}
      </div>
      <div class="tb-group">
        ${btn('tb-move', ICONS.move, 'Move (E)', t === 'move')}
        ${btn('tb-scale', ICONS.scale, 'Scale (T)', t === 'scale')}
        ${btn('tb-rotate', ICONS.rotate, 'Rotate (R)', t === 'rotate')}
      </div>
      <div class="tb-group">
        ${btn('tb-ax-x', '', 'X-Achse (X)', this.ctrl.axisLocks.x, 'axis-x', 'X')}
        ${btn('tb-ax-y', '', 'Y-Achse (Y)', this.ctrl.axisLocks.y, 'axis-y', 'Y')}
        ${btn('tb-ax-z', '', 'Z-Achse (Z)', this.ctrl.axisLocks.z, 'axis-z', 'Z')}
        ${btn('tb-space', ICONS.world, 'World / Object (W)', this.ctrl.coordSpace === 'object', '', this.ctrl.coordSpace === 'world' ? 'Wld' : 'Obj')}
        ${btn('tb-snap', ICONS.snap, 'Quantize / Grid Snap', this.ctrl.toolSettings.snapEnabled)}
      </div>
      <div class="tb-group">
        ${btn('tb-editable', ICONS.makeEditable, 'Make Editable (C)', false, '', 'C')}
      </div>
      <div class="tb-group">
        ${btn('tb-cube', ICONS.cube, 'Cube')}
        ${btn('tb-sphere', ICONS.sphere, 'Sphere')}
        ${btn('tb-cyl', ICONS.cylinder, 'Cylinder')}
        ${btn('tb-torus', ICONS.torus, 'Torus')}
        ${btn('tb-spline-pen', ICONS.splinePen, 'Spline Pen (Freihand zeichnen)', t === 'spline_pen')}
        ${btn('tb-spline-circle', ICONS.spline, 'Spline Circle / Cogwheel')}
      </div>
      <div class="tb-group">
        ${btn('tb-sds', ICONS.sds, 'Subdivision Surface (SDS)')}
        ${btn('tb-sym', ICONS.symmetry, 'Symmetry')}
        ${btn('tb-boole', ICONS.boole, 'Boole CSG Generator (A subtract/union/intersect B)')}
        ${btn('tb-ext-nurbs', ICONS.extrudeNurbs, 'Extrude NURBS (mit Fillet Caps)')}
        ${btn('tb-lathe-nurbs', ICONS.latheNurbs, 'Lathe NURBS (Rotationskörper)')}
        ${btn('tb-sweep-nurbs', ICONS.sweepNurbs, 'Sweep NURBS (Profil entlang Pfad)')}
        ${btn('tb-loft-nurbs', ICONS.loftNurbs, 'Loft NURBS (Splines verbinden)')}
      </div>
      <div class="tb-group">
        <select class="tb-select" id="tb-shading" title="Display Shading (N~A/B/C/E/G)">
          <option value="gouraud" ${this.renderer.shading === 'gouraud' ? 'selected' : ''}>Gouraud (N~A)</option>
          <option value="gouraud_lines" ${this.renderer.shading === 'gouraud_lines' ? 'selected' : ''}>Gouraud+Lines (N~B)</option>
          <option value="constant" ${this.renderer.shading === 'constant' ? 'selected' : ''}>Constant (N~C)</option>
          <option value="hidden_line" ${this.renderer.shading === 'hidden_line' ? 'selected' : ''}>Hidden Line (N~E)</option>
          <option value="wireframe" ${this.renderer.shading === 'wireframe' ? 'selected' : ''}>Wireframe (N~G)</option>
        </select>
        ${btn('tb-xray', '', 'X-Ray', this.renderer.xRay, '', 'XRay')}
      </div>
    `;

    const bind = (id: string, fn: () => void) => { document.getElementById(id)!.onclick = fn; };
    bind('tb-undo', () => this.scene.undo());
    bind('tb-redo', () => this.scene.redo());
    bind('tb-live', () => this.setTool('live_select'));
    bind('tb-rect', () => this.setTool('rect_select'));
    bind('tb-loop', () => { if (this.ctrl.mode === 'model') this.setMode('edge'); this.setTool('loop_select'); });
    bind('tb-ring', () => { if (this.ctrl.mode === 'model') this.setMode('edge'); this.setTool('ring_select'); });
    bind('tb-move', () => this.setTool('move'));
    bind('tb-scale', () => this.setTool('scale'));
    bind('tb-rotate', () => this.setTool('rotate'));
    bind('tb-ax-x', () => { this.ctrl.axisLocks.x = !this.ctrl.axisLocks.x; this.refreshUI(); });
    bind('tb-ax-y', () => { this.ctrl.axisLocks.y = !this.ctrl.axisLocks.y; this.refreshUI(); });
    bind('tb-ax-z', () => { this.ctrl.axisLocks.z = !this.ctrl.axisLocks.z; this.refreshUI(); });
    bind('tb-space', () => { this.ctrl.coordSpace = this.ctrl.coordSpace === 'world' ? 'object' : 'world'; this.refreshUI(); this.scheduleRender(); });
    bind('tb-snap', () => { this.ctrl.toolSettings.snapEnabled = !this.ctrl.toolSettings.snapEnabled; this.refreshUI(); });
    bind('tb-editable', () => { if (this.scene.makeEditable()) this.toast('Konvertiert (Make Editable)'); });
    bind('tb-cube', () => this.scene.addPrimitive('cube'));
    bind('tb-sphere', () => this.scene.addPrimitive('sphere'));
    bind('tb-cyl', () => this.scene.addPrimitive('cylinder'));
    bind('tb-torus', () => this.scene.addPrimitive('torus'));
    bind('tb-spline-pen', () => { this.ctrl.splinePenPoints = []; this.setTool('spline_pen'); this.attrTab = 'tool'; this.toast('Spline Pen: Im Viewport klicken (Enter = Fertig, C = Schließen)'); });
    bind('tb-spline-circle', () => this.scene.addSpline('circle'));
    bind('tb-sds', () => this.scene.addGenerator('sds', true));
    bind('tb-sym', () => this.scene.addGenerator('symmetry', true));
    bind('tb-boole', () => { this.scene.addGenerator('boole', true); this.toast('Boole Generator erstellt (Child A / Child B)'); });
    bind('tb-ext-nurbs', () => { this.scene.addGenerator('extrude_nurbs', true); this.toast('Extrude NURBS erstellt'); });
    bind('tb-lathe-nurbs', () => { this.scene.addGenerator('lathe_nurbs', true); this.toast('Lathe NURBS erstellt'); });
    bind('tb-sweep-nurbs', () => { this.scene.addGenerator('sweep_nurbs', true); this.toast('Sweep NURBS erstellt (Profil + Pfad)'); });
    bind('tb-loft-nurbs', () => { this.scene.addGenerator('loft_nurbs', true); this.toast('Loft NURBS erstellt'); });
    bind('tb-xray', () => { this.renderer.xRay = !this.renderer.xRay; this.refreshUI(); this.scheduleRender(); });
    (document.getElementById('tb-shading') as HTMLSelectElement).onchange = e => {
      this.setShading((e.target as HTMLSelectElement).value as ShadingMode);
    };
  }

  private renderLeftbar(): void {
    const m = this.ctrl.mode;
    const t = this.ctrl.tool;
    const lb = (id: string, icon: string, title: string, cls = '') =>
      `<button class="left-btn ${cls}" id="${id}" title="${title}">${icon}</button>`;

    this.leftBarEl.innerHTML = `
      ${lb('m-model', ICONS.modeModel, 'Model Mode (Objekt-Modus)', m === 'model' ? 'active' : '')}
      ${lb('m-point', ICONS.modePoint, 'Points Mode (Punkte — Ctrl+Klick konvertiert Selektion)', m === 'point' ? 'mode-active' : '')}
      ${lb('m-edge', ICONS.modeEdge, 'Edges Mode (Kanten — Ctrl+Klick konvertiert Selektion)', m === 'edge' ? 'mode-active' : '')}
      ${lb('m-poly', ICONS.modePoly, 'Polygons Mode (Flächen — Ctrl+Klick konvertiert Selektion)', m === 'polygon' ? 'mode-active' : '')}
      ${lb('m-axis', ICONS.axisEdit, 'Enable Axis Modification (L) — Objekt-Pivot verschieben', this.ctrl.axisEditMode ? 'mode-active' : '')}
      <div class="left-sep"></div>
      ${lb('op-extrude', ICONS.extrude, 'Extrude (D / M~T) — Im Viewport ziehen oder im Attribute Manager anwenden', t === 'extrude' ? 'active' : '')}
      ${lb('op-inset', ICONS.inset, 'Extrude Inner / Inset (I / M~W) — Im Viewport ziehen', t === 'inset' ? 'active' : '')}
      ${lb('op-bevel', ICONS.bevel, 'Bevel (M~S) — Kanten/Flächen/Punkte abrunden', t === 'bevel' ? 'active' : '')}
      ${lb('op-loopcut', ICONS.loopCut, 'Loop / Path Cut (K~L) — Kante hovern & klicken', t === 'loop_cut' ? 'active' : '')}
      ${lb('op-planecut', ICONS.planeCut, 'Plane Cut (K~J) — Schnitt entlang Ebene', t === 'plane_cut' ? 'active' : '')}
      <div class="left-sep"></div>
      ${lb('op-bridge', ICONS.bridge, 'Bridge (B) — 2 Kanten oder 2 Polygone verbinden')}
      ${lb('op-closehole', ICONS.closeHole, 'Close Polygon Hole (M~D) — Offene Löcher schließen')}
      ${lb('op-dissolve', ICONS.dissolve, 'Dissolve (M~N) — Kanten/Punkte sauber auflösen')}
      ${lb('op-weld', ICONS.weld, 'Weld (M~Q) — Selektierte Punkte verschweißen')}
      ${lb('op-subdiv', ICONS.subdivide, 'Subdivide (U~S) — Polygon-Dichte erhöhen')}
      ${lb('op-solidify', ICONS.solidify, 'Thicken / Solidify — Wandstärke hinzufügen')}
      ${lb('op-crease', ICONS.crease, 'Phong Break / Crease — Harte Kante für Shading & SDS umschalten')}
    `;

    document.getElementById('m-model')!.onclick = () => this.setMode('model');
    document.getElementById('m-point')!.onclick = e => this.setMode('point', e.ctrlKey || e.metaKey);
    document.getElementById('m-edge')!.onclick = e => this.setMode('edge', e.ctrlKey || e.metaKey);
    document.getElementById('m-poly')!.onclick = e => this.setMode('polygon', e.ctrlKey || e.metaKey);
    document.getElementById('m-axis')!.onclick = () => { this.ctrl.axisEditMode = !this.ctrl.axisEditMode; this.refreshUI(); this.scheduleRender(); };

    document.getElementById('op-extrude')!.onclick = () => this.setTool('extrude');
    document.getElementById('op-inset')!.onclick = () => this.setTool('inset');
    document.getElementById('op-bevel')!.onclick = () => this.setTool('bevel');
    document.getElementById('op-loopcut')!.onclick = () => this.setTool('loop_cut');
    document.getElementById('op-planecut')!.onclick = () => this.setTool('plane_cut');
    document.getElementById('op-bridge')!.onclick = () => this.withActivePoly(m => bridgeSelection(m, this.ctrl.mode) ? 'Bridge erstellt' : (this.toast('Genau 2 Kanten oder 2 Polygone selektieren'), false));
    document.getElementById('op-closehole')!.onclick = () => this.withActivePoly(m => { const c = closePolygonHoles(m); return c > 0 ? `${c} Loch/Löcher geschlossen` : (this.toast('Keine offenen Löcher gefunden'), false); });
    document.getElementById('op-dissolve')!.onclick = () => this.withActivePoly(m => dissolveSelection(m, this.ctrl.mode) ? 'Aufgelöst (Dissolve)' : (this.toast('Kanten oder Punkte selektieren'), false));
    document.getElementById('op-weld')!.onclick = () => this.withActivePoly(m => weldSelectedVertices(m, this.ctrl.mode) ? 'Punkte verschweißt' : (this.toast('Mindestens 2 Punkte selektieren'), false));
    document.getElementById('op-subdiv')!.onclick = () => this.withActivePoly(m => { subdivideMesh(m, this.ctrl.toolSettings.subdivSmooth); return 'Unterteilt (Subdivide)'; });
    document.getElementById('op-solidify')!.onclick = () => this.withActivePoly(m => { solidifyMesh(m, this.ctrl.toolSettings.solidifyThickness); return 'Wandstärke hinzugefügt (Solidify)'; });
    document.getElementById('op-crease')!.onclick = () => this.withActivePoly(m => toggleCreaseSelectedEdges(m) ? 'Crease / Phong Break umgeschaltet' : (this.toast('Kanten im Edge-Modus selektieren'), false));
  }

  private renderObjectManager(): void {
    this.objTreeEl.innerHTML = '';

    // Allow dropping onto empty space to unparent to root
    this.objTreeEl.ondragover = e => { if (this.dragNodeId) e.preventDefault(); };
    this.objTreeEl.ondrop = e => {
      if (this.dragNodeId && e.target === this.objTreeEl) {
        e.preventDefault();
        this.scene.reparentNode(this.dragNodeId, null);
        this.dragNodeId = null;
      }
    };

    const iconFor = (n: SceneNode): string => {
      if (n.kind === 'sds') return ICONS.sds;
      if (n.kind === 'symmetry') return ICONS.symmetry;
      if (n.kind === 'boole') return ICONS.boole;
      if (n.kind === 'extrude_nurbs') return ICONS.extrudeNurbs;
      if (n.kind === 'lathe_nurbs') return ICONS.latheNurbs;
      if (n.kind === 'sweep_nurbs') return ICONS.sweepNurbs;
      if (n.kind === 'loft_nurbs') return ICONS.loftNurbs;
      if (n.kind === 'spline') return ICONS.spline;
      if (n.kind === 'null') return ICONS.nullObj;
      if (n.kind === 'poly') return ICONS.polyObj;
      if (n.primitiveType === 'sphere') return ICONS.sphere;
      if (n.primitiveType === 'cylinder') return ICONS.cylinder;
      if (n.primitiveType === 'cone') return ICONS.cone;
      if (n.primitiveType === 'torus') return ICONS.torus;
      if (n.primitiveType === 'plane') return ICONS.plane;
      return ICONS.cube;
    };

    const renderNode = (id: string, depth: number) => {
      const node = this.scene.nodes.get(id);
      if (!node) return;
      const row = document.createElement('div');
      row.className = `obj-row${this.scene.selectedNodeIds.has(id) ? ' selected' : ''}`;
      row.style.paddingLeft = `${6 + depth * 14}px`;
      row.draggable = true;

      // Expand chevron
      const exp = document.createElement('span');
      exp.className = 'obj-expand';
      exp.textContent = node.childrenIds.length > 0 ? (node.expanded ? '▾' : '▸') : '';
      exp.onclick = e => { e.stopPropagation(); node.expanded = !node.expanded; this.renderObjectManager(); };
      row.appendChild(exp);

      // Icon
      const ico = document.createElement('span');
      ico.className = 'obj-icon';
      ico.innerHTML = iconFor(node);
      row.appendChild(ico);

      // Name (double-click to rename!)
      const nameEl = document.createElement('span');
      nameEl.className = 'obj-name';
      nameEl.textContent = node.name;
      nameEl.ondblclick = e => {
        e.stopPropagation();
        const next = prompt('Objekt umbenennen:', node.name);
        if (next && next.trim()) {
          this.scene.pushUndo();
          node.name = next.trim();
          this.scene.notify();
        }
      };
      row.appendChild(nameEl);

      // Tags (Material dots + Phong tag)
      const tags = document.createElement('div');
      tags.className = 'obj-tags';
      for (const mt of node.materialTags) {
        const mat = this.scene.getMaterial(mt.materialId);
        const dot = document.createElement('span');
        dot.className = 'tag-mat-dot';
        dot.style.background = mat?.color ?? '#aaa';
        dot.title = `Material Tag: ${mat?.name ?? 'Mat'} (Slot ${mt.matIndex}, ${mt.uv.projection.toUpperCase()})`;
        dot.onclick = e => {
          e.stopPropagation();
          this.scene.selectedNodeIds = new Set([id]);
          this.attrTab = 'tags';
          this.refreshUI();
        };
        tags.appendChild(dot);
      }
      if (node.kind === 'poly' || node.kind === 'primitive' || isGeneratorKind(node.kind)) {
        const ph = document.createElement('span');
        ph.className = 'tag-phong';
        ph.textContent = 'P';
        ph.title = `Phong Tag (${node.phongEnabled ? node.phongAngle + '°' : 'AUS'})`;
        tags.appendChild(ph);
      }
      row.appendChild(tags);

      // Traffic Lights (C4D Editor / Render visibility)
      const tl = document.createElement('div');
      tl.className = 'traffic-lights';
      const cycle = (v: 'default' | 'on' | 'off') => v === 'default' ? 'on' : v === 'on' ? 'off' : 'default';
      const d1 = document.createElement('span');
      d1.className = `t-dot ${node.editorVis}`;
      d1.title = 'Editor-Sichtbarkeit (Grau=Standard, Grün=An, Rot=Aus)';
      d1.onclick = e => { e.stopPropagation(); node.editorVis = cycle(node.editorVis); this.scene.notify(); };
      const d2 = document.createElement('span');
      d2.className = `t-dot ${node.renderVis}`;
      d2.title = 'Render-Sichtbarkeit';
      d2.onclick = e => { e.stopPropagation(); node.renderVis = cycle(node.renderVis); this.scene.notify(); };
      tl.appendChild(d1);
      tl.appendChild(d2);
      row.appendChild(tl);

      // Generator Enable/Disable Checkmark (Green ✓ / Red ✕)
      if (isGeneratorKind(node.kind)) {
        const sw = document.createElement('span');
        sw.className = `gen-switch ${node.enabled ? 'on' : 'off'}`;
        sw.textContent = node.enabled ? '✓' : '✕';
        sw.title = 'Generator aktivieren / deaktivieren (Q)';
        sw.onclick = e => { e.stopPropagation(); this.scene.pushUndo(); node.enabled = !node.enabled; this.scene.notify(); };
        row.appendChild(sw);
      }

      row.onclick = e => {
        if (e.shiftKey || e.ctrlKey || e.metaKey) {
          if (this.scene.selectedNodeIds.has(id)) this.scene.selectedNodeIds.delete(id);
          else this.scene.selectedNodeIds.add(id);
        } else {
          this.scene.selectedNodeIds = new Set([id]);
        }
        if (this.attrTab === 'material') this.attrTab = 'object';
        this.scene.notify();
      };

      // Drag & Drop Parenting AND Material Drop onto Object Row!
      row.ondragstart = e => {
        this.dragNodeId = id;
        e.dataTransfer?.setData('text/plain', id);
      };
      row.ondragover = e => {
        if ((this.dragNodeId && this.dragNodeId !== id) || this.dragMatId) {
          e.preventDefault();
          row.classList.add('drag-over');
        }
      };
      row.ondragleave = () => row.classList.remove('drag-over');
      row.ondrop = e => {
        e.preventDefault();
        row.classList.remove('drag-over');
        if (this.dragMatId) {
          this.scene.assignMaterialToNode(id, this.dragMatId, false);
          this.toast(`Material auf "${node.name}" zugewiesen`);
          this.dragMatId = null;
        } else if (this.dragNodeId && this.dragNodeId !== id) {
          this.scene.reparentNode(this.dragNodeId, id);
          this.dragNodeId = null;
        }
      };

      this.objTreeEl.appendChild(row);
      if (node.expanded) {
        for (const cid of node.childrenIds) renderNode(cid, depth + 1);
      }
    };

    for (const rid of this.scene.rootIds) renderNode(rid, 0);
  }

  private renderMaterialManager(): void {
    this.matGridEl.innerHTML = '';
    for (const mat of this.scene.materials) {
      let cached = this.matPreviewCache.get(mat.id);
      if (!cached || cached.ver !== mat.version) {
        cached = { ver: mat.version, url: renderMaterialPreviewDataUrl(mat, 64) };
        this.matPreviewCache.set(mat.id, cached);
      }

      const card = document.createElement('div');
      card.className = `mat-card${this.scene.selectedMaterialId === mat.id ? ' selected' : ''}`;
      card.draggable = true;
      card.title = `${mat.name} — Auf Objekt im Viewport oder Object Manager ziehen`;
      card.innerHTML = `<img src="${cached.url}" alt="${mat.name}" /><span class="mat-card-name">${mat.name}</span>`;
      card.onclick = () => {
        this.scene.selectedMaterialId = mat.id;
        this.attrTab = 'material';
        this.refreshUI();
      };
      card.ondblclick = e => {
        e.stopPropagation();
        this.scene.selectedMaterialId = mat.id;
        this.attrTab = 'material';
        this.refreshUI();
      };
      card.ondragstart = e => {
        this.dragMatId = mat.id;
        e.dataTransfer?.setData('text/plain', mat.id);
      };
      card.ondragend = () => { this.dragMatId = null; };
      this.matGridEl.appendChild(card);
    }
  }

  private commitCoordManager(skipUndo = false): void {
    const read = readCoordinateManager(this.scene, this.ctrl.mode, this.coordPosSpace, this.coordSizeMode);
    if (!read.enabled) return;

    const parseField = (id: string, fallback: number): number => {
      const el = document.getElementById(id) as HTMLInputElement | null;
      if (!el) return fallback;
      const val = evalC4DFormula(el.value, fallback);
      return val !== null ? val : fallback;
    };

    const newPos: Vec3 = [
      parseField('c-px', read.pos[0]),
      parseField('c-py', read.pos[1]),
      parseField('c-pz', read.pos[2]),
    ];
    const newSize: Vec3 = [
      parseField('c-sx', read.size[0]),
      parseField('c-sy', read.size[1]),
      parseField('c-sz', read.size[2]),
    ];
    const newRot: Vec3 = [
      parseField('c-rh', read.rot[0]),
      parseField('c-rp', read.rot[1]),
      parseField('c-rb', read.rot[2]),
    ];

    this.coordDirty = false;
    this.coordDraft = null;
    if (applyCoordinateManager(this.scene, this.ctrl.mode, this.coordPosSpace, this.coordSizeMode, newPos, newSize, newRot, skipUndo)) {
      this.scheduleRender();
    }
  }

  private renderCoordBar(): void {
    const modeLbl =
      this.ctrl.mode === 'model' ? 'Object' :
      this.ctrl.mode === 'point' ? 'Points' :
      this.ctrl.mode === 'edge' ? 'Edges' : 'Polygons';
    const isComp = this.ctrl.mode !== 'model';
    const sizeUnit = this.coordSizeMode === 'scale' ? '×' : 'cm';

    const row = (id: string, lbl: string, cls: string, unit: string, step: number) => `
      <div class="coord-row">
        <span class="coord-scrub-lbl ${cls}" data-scrub="${id}" data-step="${step}" title="Vertikal ziehen zum Scrubben (Shift = 10×, Alt = 0.1×)">${lbl}</span>
        <div class="coord-input-wrap">
          <input type="text" class="coord-input" id="${id}" autocomplete="off" spellcheck="false" title="Zahl oder C4D-Formel eingeben (z.B. 200/2, +25, *2, 0) + Enter / Apply" />
          <span class="coord-unit">${unit}</span>
        </div>
      </div>
    `;

    this.coordBarEl.innerHTML = `
      <div class="panel-header">
        <div style="display:flex;align-items:center;gap:6px">
          <span>Coordinates</span>
          <span class="coord-mode-pill ${isComp ? 'comp' : ''}" id="coord-mode-pill">${modeLbl}</span>
        </div>
        <div class="panel-actions">
          <button class="mini-btn" id="btn-coord-axis-center" title="Axis Center to Object (Objekt-Pivot in Geometrie-Mitte setzen)">Axis Center</button>
          <button class="mini-btn" id="btn-coord-reset-psr" title="Reset Transform (Position/Rotation = 0, Scale = 1)">PSR 0</button>
        </div>
      </div>
      <div class="coord-grid">
        <div class="coord-col">
          <div class="coord-col-head">
            <select class="coord-col-select" id="coord-pos-space" title="Koordinatenraum (Position)">
              <option value="object_rel" ${this.coordPosSpace === 'object_rel' ? 'selected' : ''}>Position (Obj Rel)</option>
              <option value="object_abs" ${this.coordPosSpace === 'object_abs' ? 'selected' : ''}>Position (Obj Abs)</option>
              <option value="world" ${this.coordPosSpace === 'world' ? 'selected' : ''}>Position (World)</option>
            </select>
          </div>
          ${row('c-px', 'X', 'x', 'cm', 1)}
          ${row('c-py', 'Y', 'y', 'cm', 1)}
          ${row('c-pz', 'Z', 'z', 'cm', 1)}
        </div>
        <div class="coord-col">
          <div class="coord-col-head">
            <select class="coord-col-select" id="coord-size-mode" title="Größe / Größe+ (inkl. Kinder) / Skalierung — Size=0 flacht Selektion ab!">
              <option value="size" ${this.coordSizeMode === 'size' ? 'selected' : ''}>Size</option>
              <option value="size_plus" ${this.coordSizeMode === 'size_plus' ? 'selected' : ''}>Size +</option>
              <option value="scale" ${this.coordSizeMode === 'scale' ? 'selected' : ''}>Scale</option>
            </select>
          </div>
          ${row('c-sx', 'X', 'x', sizeUnit, this.coordSizeMode === 'scale' ? 0.02 : 1)}
          ${row('c-sy', 'Y', 'y', sizeUnit, this.coordSizeMode === 'scale' ? 0.02 : 1)}
          ${row('c-sz', 'Z', 'z', sizeUnit, this.coordSizeMode === 'scale' ? 0.02 : 1)}
        </div>
        <div class="coord-col">
          <div class="coord-col-head">Rotation (HPB)</div>
          ${row('c-rh', 'H', 'y', '°', 1)}
          ${row('c-rp', 'P', 'x', '°', 1)}
          ${row('c-rb', 'B', 'z', '°', 1)}
        </div>
        <div class="coord-apply-col">
          <button class="coord-apply-btn ${this.coordDirty ? 'dirty' : ''}" id="btn-coord-apply" title="Werte anwenden (Enter)">Apply</button>
        </div>
      </div>
    `;

    (document.getElementById('coord-pos-space') as HTMLSelectElement).onchange = e => {
      this.coordPosSpace = (e.target as HTMLSelectElement).value as CoordPosSpace;
      this.coordDirty = false;
      this.coordDraft = null;
      this.updateCoordInputs();
    };
    (document.getElementById('coord-size-mode') as HTMLSelectElement).onchange = e => {
      this.coordSizeMode = (e.target as HTMLSelectElement).value as CoordSizeMode;
      this.coordDirty = false;
      this.coordDraft = null;
      this.renderCoordBar();
    };
    document.getElementById('btn-coord-apply')!.onclick = () => this.commitCoordManager();
    document.getElementById('btn-coord-reset-psr')!.onclick = () => {
      if (this.scene.resetTransform()) this.toast('Transform zurückgesetzt (PSR = 0)');
    };
    document.getElementById('btn-coord-axis-center')!.onclick = () => {
      if (centerAxisToObject(this.scene)) this.toast('Objekt-Achse zentriert');
      else this.toast('Bitte zuerst ein Polygon-Objekt auswählen (C)');
    };

    const ids = ['c-px', 'c-py', 'c-pz', 'c-sx', 'c-sy', 'c-sz', 'c-rh', 'c-rp', 'c-rb'];
    for (const id of ids) {
      const inp = document.getElementById(id) as HTMLInputElement;
      inp.onfocus = () => inp.select();
      inp.oninput = () => {
        this.coordDirty = true;
        inp.classList.add('dirty');
        document.getElementById('btn-coord-apply')?.classList.add('dirty');
      };
      inp.onkeydown = e => {
        if (e.key === 'Enter') {
          e.preventDefault();
          this.commitCoordManager();
          inp.blur();
        } else if (e.key === 'Escape') {
          e.preventDefault();
          this.coordDirty = false;
          this.coordDraft = null;
          inp.blur();
          this.updateCoordInputs();
        }
      };
    }

    // Cinema 4D vertical drag-scrubbing on X/Y/Z/H/P/B labels!
    this.coordBarEl.querySelectorAll('.coord-scrub-lbl').forEach(lbl => {
      (lbl as HTMLElement).onpointerdown = e => {
        const targetId = (lbl as HTMLElement).dataset.scrub!;
        const baseStep = parseFloat((lbl as HTMLElement).dataset.step || '1');
        const inp = document.getElementById(targetId) as HTMLInputElement | null;
        if (!inp || inp.disabled) return;
        e.preventDefault();
        const startY = e.clientY;
        const startVal = parseFloat(inp.value) || 0;
        let pushedUndo = false;
        const onMove = (ev: PointerEvent) => {
          const dy = startY - ev.clientY;
          if (!pushedUndo && Math.abs(dy) > 1) {
            this.scene.pushUndo();
            pushedUndo = true;
          }
          const mult = ev.shiftKey ? 10 : ev.altKey ? 0.1 : 1;
          const next = startVal + dy * baseStep * 0.5 * mult;
          inp.value = next.toFixed(2);
          this.commitCoordManager(true);
        };
        const onUp = () => {
          window.removeEventListener('pointermove', onMove);
          window.removeEventListener('pointerup', onUp);
        };
        window.addEventListener('pointermove', onMove);
        window.addEventListener('pointerup', onUp);
      };
    });

    this.updateCoordInputs();
  }

  private updateCoordInputs(): void {
    if (this.coordDirty) return; // Don't overwrite user's pending edits before Apply!
    const data = readCoordinateManager(this.scene, this.ctrl.mode, this.coordPosSpace, this.coordSizeMode);
    const set = (id: string, val: number | null) => {
      const el = document.getElementById(id) as HTMLInputElement | null;
      if (!el || document.activeElement === el) return;
      el.value = val !== null ? val.toFixed(2) : '';
      el.disabled = val === null;
      el.classList.remove('dirty');
    };
    const en = data.enabled;
    set('c-px', en ? data.pos[0] : null);
    set('c-py', en ? data.pos[1] : null);
    set('c-pz', en ? data.pos[2] : null);
    set('c-sx', en ? data.size[0] : null);
    set('c-sy', en ? data.size[1] : null);
    set('c-sz', en ? data.size[2] : null);
    set('c-rh', en ? data.rot[0] : null);
    set('c-rp', en ? data.rot[1] : null);
    set('c-rb', en ? data.rot[2] : null);
    document.getElementById('btn-coord-apply')?.classList.remove('dirty');
  }

  // ---- Attribute Manager (Object / Tool / Material / Tags+UV) ----

  private renderAttributeManager(): void {
    const tabs: { id: AttrTab; label: string }[] = [
      { id: 'object', label: 'Object' },
      { id: 'tool', label: 'Tool' },
      { id: 'material', label: 'Material' },
      { id: 'tags', label: 'Tags / UV' },
    ];
    this.attrTabsEl.innerHTML = tabs.map(t =>
      `<button class="attr-tab${this.attrTab === t.id ? ' active' : ''}" data-tab="${t.id}">${t.label}</button>`
    ).join('');
    this.attrTabsEl.querySelectorAll('.attr-tab').forEach(b => {
      (b as HTMLElement).onclick = () => {
        this.attrTab = (b as HTMLElement).dataset.tab as AttrTab;
        this.renderAttributeManager();
      };
    });

    this.attrBodyEl.innerHTML = '';
    if (this.attrTab === 'object') this.renderAttrObject();
    else if (this.attrTab === 'tool') this.renderAttrTool();
    else if (this.attrTab === 'material') this.renderAttrMaterial();
    else this.renderAttrTags();
  }

  private addSection(title: string): HTMLElement {
    const sec = document.createElement('div');
    sec.className = 'attr-section';
    sec.innerHTML = `<div class="attr-section-title">${title}</div>`;
    this.attrBodyEl.appendChild(sec);
    return sec;
  }

  private addNumberRow(parent: HTMLElement, label: string, val: number, min: number, max: number, step: number, onChange: (v: number) => void): void {
    const row = document.createElement('div');
    row.className = 'attr-row';
    row.innerHTML = `
      <label>${label}</label>
      <div class="attr-control">
        <input type="range" min="${min}" max="${max}" step="${step}" value="${val}" />
        <input type="number" step="${step}" value="${Number(val.toFixed(3))}" style="width:58px;flex:none" />
      </div>
    `;
    const rng = row.querySelector('input[type="range"]') as HTMLInputElement;
    const num = row.querySelector('input[type="number"]') as HTMLInputElement;
    rng.oninput = () => { const v = parseFloat(rng.value); num.value = String(Number(v.toFixed(3))); onChange(v); };
    num.onchange = () => { const v = parseFloat(num.value); if (!isNaN(v)) { rng.value = String(v); onChange(v); } };
    parent.appendChild(row);
  }

  private addCheckRow(parent: HTMLElement, label: string, checked: boolean, onChange: (v: boolean) => void): void {
    const row = document.createElement('div');
    row.className = 'attr-row';
    row.innerHTML = `<label>${label}</label><div class="attr-control"><input type="checkbox" ${checked ? 'checked' : ''} /></div>`;
    const chk = row.querySelector('input') as HTMLInputElement;
    chk.onchange = () => onChange(chk.checked);
    parent.appendChild(row);
  }

  private addSelectRow(parent: HTMLElement, label: string, val: string, options: { value: string; label: string }[], onChange: (v: string) => void): void {
    const row = document.createElement('div');
    row.className = 'attr-row';
    row.innerHTML = `<label>${label}</label><div class="attr-control"><select>${options.map(o => `<option value="${o.value}" ${o.value === val ? 'selected' : ''}>${o.label}</option>`).join('')}</select></div>`;
    const sel = row.querySelector('select') as HTMLSelectElement;
    sel.onchange = () => onChange(sel.value);
    parent.appendChild(row);
  }

  private renderAttrObject(): void {
    const node = this.scene.getActiveNode();
    if (!node) {
      this.attrBodyEl.innerHTML = `<div style="color:var(--c4d-text-dim);padding:8px">Kein Objekt ausgewählt. Erstelle ein Grundobjekt oben oder klicke ein Objekt im Viewport.</div>`;
      return;
    }

    const basic = this.addSection(`Basic — ${node.kind.toUpperCase()}`);
    const nameRow = document.createElement('div');
    nameRow.className = 'attr-row';
    nameRow.innerHTML = `<label>Name</label><div class="attr-control"><input type="text" value="${node.name}" /></div>`;
    (nameRow.querySelector('input') as HTMLInputElement).onchange = e => {
      node.name = (e.target as HTMLInputElement).value || node.name;
      this.scene.notify();
    };
    basic.appendChild(nameRow);

    if (node.kind === 'primitive' && node.primitiveParams && node.primitiveType) {
      const p = node.primitiveParams;
      const t = node.primitiveType;
      const ps = this.addSection(`Primitive (${t.toUpperCase()})`);
      const upd = (fn: () => void) => { fn(); node._cacheKey = ''; this.scene.notify(); };

      if (t === 'cube') {
        this.addNumberRow(ps, 'Size X', p.sizeX, 0.1, 10, 0.05, v => upd(() => p.sizeX = v));
        this.addNumberRow(ps, 'Size Y', p.sizeY, 0.1, 10, 0.05, v => upd(() => p.sizeY = v));
        this.addNumberRow(ps, 'Size Z', p.sizeZ, 0.1, 10, 0.05, v => upd(() => p.sizeZ = v));
        this.addNumberRow(ps, 'Segments X', p.segX, 1, 16, 1, v => upd(() => p.segX = Math.round(v)));
        this.addNumberRow(ps, 'Segments Y', p.segY, 1, 16, 1, v => upd(() => p.segY = Math.round(v)));
        this.addNumberRow(ps, 'Segments Z', p.segZ, 1, 16, 1, v => upd(() => p.segZ = Math.round(v)));
        this.addCheckRow(ps, 'Fillet (Bevel)', p.fillet, v => { upd(() => p.fillet = v); this.renderAttributeManager(); });
        if (p.fillet) {
          this.addNumberRow(ps, 'Fillet Radius', p.filletRadius, 0.02, 1.5, 0.02, v => upd(() => p.filletRadius = v));
          this.addNumberRow(ps, 'Fillet Subdiv', p.filletSubdiv, 1, 6, 1, v => upd(() => p.filletSubdiv = Math.round(v)));
        }
      } else if (t === 'plane') {
        this.addNumberRow(ps, 'Width X', p.sizeX, 0.2, 20, 0.1, v => upd(() => p.sizeX = v));
        this.addNumberRow(ps, 'Depth Z', p.sizeZ, 0.2, 20, 0.1, v => upd(() => p.sizeZ = v));
        this.addNumberRow(ps, 'Segs X', p.segX, 1, 32, 1, v => upd(() => p.segX = Math.round(v)));
        this.addNumberRow(ps, 'Segs Z', p.segZ, 1, 32, 1, v => upd(() => p.segZ = Math.round(v)));
      } else if (t === 'torus') {
        this.addNumberRow(ps, 'Ring Radius', p.ringRadius, 0.2, 6, 0.05, v => upd(() => p.ringRadius = v));
        this.addNumberRow(ps, 'Pipe Radius', p.pipeRadius, 0.05, 2, 0.02, v => upd(() => p.pipeRadius = v));
        this.addNumberRow(ps, 'Ring Segs', p.ringSegs, 6, 48, 1, v => upd(() => p.ringSegs = Math.round(v)));
        this.addNumberRow(ps, 'Pipe Segs', p.pipeSegs, 4, 32, 1, v => upd(() => p.pipeSegs = Math.round(v)));
      } else {
        this.addNumberRow(ps, 'Radius', p.radius, 0.1, 6, 0.05, v => upd(() => p.radius = v));
        if (t === 'tube' || t === 'disc') {
          this.addNumberRow(ps, 'Inner Radius', p.innerRadius, 0, 5, 0.05, v => upd(() => p.innerRadius = v));
        }
        if (t === 'cone') {
          this.addNumberRow(ps, 'Top Radius', p.topRadius, 0, 4, 0.05, v => upd(() => p.topRadius = v));
        }
        if (t !== 'sphere' && t !== 'disc') {
          this.addNumberRow(ps, 'Height', p.height, 0.1, 10, 0.05, v => upd(() => p.height = v));
        }
        this.addNumberRow(ps, 'Rot. Segs', p.rotSegs, 3, 48, 1, v => upd(() => p.rotSegs = Math.round(v)));
        if (t !== 'disc' && t !== 'capsule') {
          this.addNumberRow(ps, 'Height Segs', p.heightSegs, 1, 24, 1, v => upd(() => p.heightSegs = Math.round(v)));
        }
        if (t === 'cylinder' || t === 'cone') {
          this.addCheckRow(ps, 'Caps', p.caps, v => upd(() => p.caps = v));
        }
      }

      const convBtn = document.createElement('button');
      convBtn.className = 'action-btn orange';
      convBtn.textContent = 'Make Editable (C) — Polygon-Bearbeitung starten';
      convBtn.onclick = () => { this.scene.makeEditable(node.id); this.toast('In Polygon-Objekt konvertiert'); };
      ps.appendChild(convBtn);
    }

    if (node.kind === 'sds') {
      const sds = this.addSection('Subdivision Surface (Catmull-Clark)');
      this.addNumberRow(sds, 'Subdivision', node.sdsEditorSubdiv ?? 2, 0, 3, 1, v => { node.sdsEditorSubdiv = Math.round(v); this.scene.notify(); });
      this.addCheckRow(sds, 'Show Cage', node.sdsShowCage ?? true, v => { node.sdsShowCage = v; this.scheduleRender(); });
      const bakeBtn = document.createElement('button');
      bakeBtn.className = 'action-btn orange';
      bakeBtn.textContent = 'Current State to Object / Make Editable (C)';
      bakeBtn.onclick = () => { this.scene.makeEditable(node.id); this.toast('SDS in Polygon-Mesh gebacken'); };
      sds.appendChild(bakeBtn);
    }

    if (node.kind === 'symmetry') {
      const sym = this.addSection('Symmetry Generator');
      this.addSelectRow(sym, 'Mirror Plane', node.symmetryPlane ?? 'ZY', [
        { value: 'ZY', label: 'ZY (Spiegelt X)' },
        { value: 'XZ', label: 'XZ (Spiegelt Y)' },
        { value: 'XY', label: 'XY (Spiegelt Z)' },
      ], v => { node.symmetryPlane = v as 'ZY' | 'XZ' | 'XY'; this.scene.notify(); });
      this.addNumberRow(sym, 'Weld Tolerance', node.symmetryWeld ?? 0.02, 0, 0.25, 0.005, v => { node.symmetryWeld = v; this.scene.notify(); });
      const bakeBtn = document.createElement('button');
      bakeBtn.className = 'action-btn orange';
      bakeBtn.textContent = 'Symmetry anwenden / Make Editable (C)';
      bakeBtn.onclick = () => { this.scene.makeEditable(node.id); this.toast('Symmetry in Polygon-Mesh gebacken'); };
      sym.appendChild(bakeBtn);
    }

    if (node.kind === 'spline' && node.splineData) {
      const sp = node.splineData.params;
      const sec = this.addSection(`Spline (${sp.preset.toUpperCase()})`);
      const upd = (fn: () => void) => { fn(); this.scene.notify(); };

      if (sp.preset !== 'custom') {
        this.addSelectRow(sec, 'Ebene', sp.plane, [
          { value: 'XY', label: 'XY (Front)' },
          { value: 'ZY', label: 'ZY (Right)' },
          { value: 'XZ', label: 'XZ (Top)' },
        ], v => upd(() => sp.plane = v as SplinePlane));

        if (sp.preset === 'rectangle' || sp.preset === 'profile_l') {
          this.addNumberRow(sec, 'Width', sp.width, 0.1, 10, 0.05, v => upd(() => sp.width = v));
          this.addNumberRow(sec, 'Height', sp.height, 0.1, 10, 0.05, v => upd(() => sp.height = v));
          if (sp.preset === 'rectangle') {
            this.addNumberRow(sec, 'Rounding', sp.rounding, 0, 2, 0.02, v => upd(() => sp.rounding = v));
          } else {
            this.addNumberRow(sec, 'Thickness', sp.innerRadius, 0.04, 2, 0.02, v => upd(() => sp.innerRadius = v));
          }
        } else {
          this.addNumberRow(sec, 'Radius', sp.radius, 0.05, 8, 0.05, v => upd(() => sp.radius = v));
          if (sp.preset === 'star' || sp.preset === 'cogwheel') {
            this.addNumberRow(sec, 'Inner Radius', sp.innerRadius, 0.02, 7, 0.05, v => upd(() => sp.innerRadius = v));
          }
          if (sp.preset === 'star' || sp.preset === 'nside' || sp.preset === 'cogwheel') {
            this.addNumberRow(sec, sp.preset === 'cogwheel' ? 'Zähne' : 'Punkte/Seiten', sp.points, 3, 36, 1, v => upd(() => sp.points = Math.round(v)));
          }
          if (sp.preset === 'arc' || sp.preset === 'helix') {
            this.addNumberRow(sec, 'Start Angle °', sp.startAngle, 0, 360, 5, v => upd(() => sp.startAngle = v));
            this.addNumberRow(sec, 'End Angle °', sp.endAngle, 15, 2160, 15, v => upd(() => sp.endAngle = v));
          }
          if (sp.preset === 'helix') {
            this.addNumberRow(sec, 'End Radius', sp.endRadius, 0.05, 8, 0.05, v => upd(() => sp.endRadius = v));
            this.addNumberRow(sec, 'Height', sp.helixHeight, 0.1, 12, 0.1, v => upd(() => sp.helixHeight = v));
          }
          if (sp.preset === 'circle' || sp.preset === 'arc' || sp.preset === 'helix') {
            this.addNumberRow(sec, 'Segments', sp.segments, 6, 160, 2, v => upd(() => sp.segments = Math.round(v)));
          }
        }

        const convB = document.createElement('button');
        convB.className = 'action-btn orange';
        convB.textContent = 'Make Editable (C) — Punkte frei verschieben';
        convB.onclick = () => { this.scene.makeEditable(node.id); this.toast('Spline in editierbare Punkte konvertiert'); };
        sec.appendChild(convB);
      } else {
        this.addSelectRow(sec, 'Typ', sp.interpolation, [
          { value: 'linear', label: 'Linear (Hart)' },
          { value: 'catmull', label: 'Cubic / Bezier-Smooth' },
          { value: 'bspline', label: 'B-Spline (Weich)' },
        ], v => upd(() => sp.interpolation = v as SplineInterpolation));
        this.addCheckRow(sec, 'Geschlossen', sp.closed, v => upd(() => sp.closed = v));
        this.addNumberRow(sec, 'Subdivisions', sp.subdivisions, 1, 16, 1, v => upd(() => sp.subdivisions = Math.round(v)));
        sec.innerHTML += `<div style="font-size:11px;color:#93c5fd">Wechsle links in den Points-Modus, klicke Punkte und verschiebe sie mit E (Move)!</div>`;
      }
    }

    if (node.kind === 'extrude_nurbs' && node.extrudeNurbs) {
      const p = node.extrudeNurbs;
      const sec = this.addSection('Extrude NURBS');
      const upd = (fn: () => void) => { fn(); this.scene.notify(); };
      this.addNumberRow(sec, 'Offset X', p.offsetX, -5, 5, 0.05, v => upd(() => p.offsetX = v));
      this.addNumberRow(sec, 'Offset Y', p.offsetY, -5, 5, 0.05, v => upd(() => p.offsetY = v));
      this.addNumberRow(sec, 'Offset Z', p.offsetZ, -5, 5, 0.05, v => upd(() => p.offsetZ = v));
      this.addNumberRow(sec, 'Subdivision', p.subdivisions, 1, 16, 1, v => upd(() => p.subdivisions = Math.round(v)));
      this.addCheckRow(sec, 'Caps (Deckflächen)', p.caps, v => upd(() => p.caps = v));
      this.addNumberRow(sec, 'Fillet Bevel', p.filletSize, 0, 0.5, 0.01, v => upd(() => p.filletSize = v));
      this.addNumberRow(sec, 'Fillet Steps', p.filletSteps, 1, 6, 1, v => upd(() => p.filletSteps = Math.round(v)));
      const bakeBtn = document.createElement('button');
      bakeBtn.className = 'action-btn orange';
      bakeBtn.textContent = 'Make Editable (C) — In Polygon-Mesh backen';
      bakeBtn.onclick = () => { this.scene.makeEditable(node.id); this.toast('Extrude NURBS gebacken'); };
      sec.appendChild(bakeBtn);
    }

    if (node.kind === 'lathe_nurbs' && node.latheNurbs) {
      const p = node.latheNurbs;
      const sec = this.addSection('Lathe NURBS (Rotation)');
      const upd = (fn: () => void) => { fn(); this.scene.notify(); };
      this.addNumberRow(sec, 'Angle °', p.angle, 15, 360, 5, v => upd(() => p.angle = v));
      this.addNumberRow(sec, 'Subdivision', p.subdivisions, 4, 64, 1, v => upd(() => p.subdivisions = Math.round(v)));
      this.addCheckRow(sec, 'Caps', p.caps, v => upd(() => p.caps = v));
      this.addCheckRow(sec, 'Flip Normals', p.flipNormals, v => upd(() => p.flipNormals = v));
      const bakeBtn = document.createElement('button');
      bakeBtn.className = 'action-btn orange';
      bakeBtn.textContent = 'Make Editable (C) — In Polygon-Mesh backen';
      bakeBtn.onclick = () => { this.scene.makeEditable(node.id); this.toast('Lathe NURBS gebacken'); };
      sec.appendChild(bakeBtn);
    }

    if (node.kind === 'sweep_nurbs' && node.sweepNurbs) {
      const p = node.sweepNurbs;
      const sec = this.addSection('Sweep NURBS (Child 0=Profil, Child 1=Pfad)');
      const upd = (fn: () => void) => { fn(); this.scene.notify(); };
      this.addNumberRow(sec, 'End Scale', p.endScale, 0.05, 3.0, 0.05, v => upd(() => p.endScale = v));
      this.addNumberRow(sec, 'End Rotation °', p.endRotation, -720, 720, 15, v => upd(() => p.endRotation = v));
      this.addCheckRow(sec, 'Caps', p.caps, v => upd(() => p.caps = v));
      const bakeBtn = document.createElement('button');
      bakeBtn.className = 'action-btn orange';
      bakeBtn.textContent = 'Make Editable (C) — In Polygon-Mesh backen';
      bakeBtn.onclick = () => { this.scene.makeEditable(node.id); this.toast('Sweep NURBS gebacken'); };
      sec.appendChild(bakeBtn);
    }

    if (node.kind === 'loft_nurbs' && node.loftNurbs) {
      const p = node.loftNurbs;
      const sec = this.addSection('Loft NURBS (2+ Child-Splines)');
      const upd = (fn: () => void) => { fn(); this.scene.notify(); };
      this.addNumberRow(sec, 'Mesh Subdiv U', p.subdivU, 6, 64, 2, v => upd(() => p.subdivU = Math.round(v)));
      this.addNumberRow(sec, 'Mesh Subdiv V', p.subdivV, 1, 12, 1, v => upd(() => p.subdivV = Math.round(v)));
      this.addCheckRow(sec, 'Caps', p.caps, v => upd(() => p.caps = v));
      this.addCheckRow(sec, 'Loop (Ring)', p.closedLoop, v => upd(() => p.closedLoop = v));
      const bakeBtn = document.createElement('button');
      bakeBtn.className = 'action-btn orange';
      bakeBtn.textContent = 'Make Editable (C) — In Polygon-Mesh backen';
      bakeBtn.onclick = () => { this.scene.makeEditable(node.id); this.toast('Loft NURBS gebacken'); };
      sec.appendChild(bakeBtn);
    }

    if (node.kind === 'boole') {
      const sec = this.addSection('Boole Generator (CSG)');
      this.addSelectRow(sec, 'Boolean Type', node.booleOp ?? 'subtract', [
        { value: 'subtract', label: 'A subtract B (A minus B)' },
        { value: 'union', label: 'A union B (Vereinigen)' },
        { value: 'intersect', label: 'A intersect B (Schnittmenge)' },
        { value: 'without', label: 'A without B (Offener Ausschnitt)' },
      ], v => { node.booleOp = v as BooleOperation; this.scene.notify(); });
      sec.innerHTML += `<div style="font-size:11px;color:#93c5fd">Tipp: Wähle Child B im Object Manager und verschiebe/skaliere es mit E/T für Live-Boole-Cutouts!</div>`;
      const row = document.createElement('div');
      row.className = 'attr-btn-row';
      const swapBtn = document.createElement('button');
      swapBtn.className = 'action-btn';
      swapBtn.textContent = 'A ↔ B tauschen';
      swapBtn.onclick = () => {
        if (node.childrenIds.length >= 2) {
          this.scene.pushUndo();
          [node.childrenIds[0], node.childrenIds[1]] = [node.childrenIds[1], node.childrenIds[0]];
          node._cacheKey = '';
          this.scene.notify();
        }
      };
      const bakeBtn = document.createElement('button');
      bakeBtn.className = 'action-btn orange';
      bakeBtn.textContent = 'Make Editable (C)';
      bakeBtn.onclick = () => { this.scene.makeEditable(node.id); this.toast('Boole in Polygon-Mesh gebacken'); };
      row.append(swapBtn, bakeBtn);
      sec.appendChild(row);
    }

    // Phong Tag section
    if (node.kind === 'poly' || node.kind === 'primitive' || isGeneratorKind(node.kind)) {
      const ph = this.addSection('Phong Tag (Glättung)');
      this.addCheckRow(ph, 'Phong Smoothing', node.phongEnabled, v => { node.phongEnabled = v; this.scene.notify(); });
      this.addNumberRow(ph, 'Phong Angle °', node.phongAngle, 0, 180, 1, v => { node.phongAngle = v; this.scheduleRender(); });
    }

    // Mesh Info & Selection Tags for Editable PolyMesh
    if (node.kind === 'poly' && node.polyMesh) {
      const mesh = node.polyMesh;
      const info = this.addSection('Polygon Mesh Info');
      info.innerHTML += `
        <div style="display:flex;justify-content:space-between;font-family:var(--c4d-mono);font-size:11px;color:#cbd5e1">
          <span>Pts: ${mesh.vertices.length}</span>
          <span>Edges: ${mesh.getEdges().size}</span>
          <span>Polys: ${mesh.faces.length}</span>
        </div>
      `;
      const row = document.createElement('div');
      row.className = 'attr-btn-row';
      const saveTagBtn = document.createElement('button');
      saveTagBtn.className = 'action-btn';
      saveTagBtn.textContent = 'Selektion speichern (Tag)';
      saveTagBtn.onclick = () => {
        if (this.ctrl.mode === 'model') { this.toast('In Points/Edges/Polygons Modus wechseln'); return; }
        const items =
          this.ctrl.mode === 'point' ? Array.from(mesh.selectedVerts).map(String) :
          this.ctrl.mode === 'edge' ? Array.from(mesh.selectedEdges) :
          Array.from(mesh.selectedFaces).map(String);
        if (items.length === 0) { this.toast('Nichts selektiert'); return; }
        this.scene.pushUndo();
        mesh.selectionTags.push({
          id: `sel_${Date.now()}`,
          name: `${this.ctrl.mode}_Sel_${mesh.selectionTags.length + 1}`,
          type: this.ctrl.mode,
          items,
        });
        this.scene.notify();
        this.toast('Selection Tag gespeichert');
      };
      row.appendChild(saveTagBtn);
      info.appendChild(row);
    }
  }

  private renderAttrTool(): void {
    const ts = this.ctrl.toolSettings;
    const t = this.ctrl.tool;
    const live = this.ctrl.liveLastOp;

    const hdr = this.addSection(`Aktives Tool: ${t.replace('_', ' ').toUpperCase()}`);
    if (t === 'spline_pen') {
      hdr.innerHTML += `<div style="font-size:11px;color:#38bdf8">Klicke im Viewport, um Spline-Punkte zu setzen (${this.ctrl.splinePenPoints.length} gesetzt). Klicke auf den Startpunkt oder drücke C zum Schließen, Enter für offenen Spline.</div>`;
      const r = document.createElement('div');
      r.className = 'attr-btn-row';
      const bOpen = document.createElement('button');
      bOpen.className = 'action-btn primary';
      bOpen.textContent = 'Offen fertigstellen (Enter)';
      bOpen.onclick = () => { if (this.ctrl.commitSplinePen(false)) { this.toast('Offener Spline erstellt'); this.refreshUI(); } };
      const bClose = document.createElement('button');
      bClose.className = 'action-btn orange';
      bClose.textContent = 'Schließen (C)';
      bClose.onclick = () => { if (this.ctrl.commitSplinePen(true)) { this.toast('Geschlossener Spline erstellt'); this.refreshUI(); } };
      r.append(bOpen, bClose);
      hdr.appendChild(r);
    } else if (t === 'extrude') {
      const isLive = live?.kind === 'extrude';
      hdr.innerHTML += `<div style="font-size:11px;color:#93c5fd">${isLive ? '● LIVE-Extrude aktiv — Regler passen sofort an (Esc = Fixieren).' : 'Tipp: Im Viewport horizontal ziehen für Live-Extrude — oder Wert unten anwenden.'}</div>`;
      this.addNumberRow(hdr, 'Offset (cm)', Number((ts.extrudeOffset * UNIT_TO_CM).toFixed(1)), -300, 300, 1, v => {
        ts.extrudeOffset = v / UNIT_TO_CM;
        if (this.ctrl.liveLastOp?.kind === 'extrude') this.ctrl.reapplyLiveLastOp();
      });
      this.addCheckRow(hdr, 'Preserve Groups', ts.extrudePreserveGroups, v => {
        ts.extrudePreserveGroups = v;
        if (this.ctrl.liveLastOp?.kind === 'extrude') this.ctrl.reapplyLiveLastOp();
      });
      const r = document.createElement('div');
      r.className = 'attr-btn-row';
      const b = document.createElement('button');
      b.className = 'action-btn primary';
      b.textContent = isLive ? 'New Transform' : 'Apply';
      b.onclick = () => {
        if (isLive) {
          this.ctrl.clearLiveLastOp();
          this.toast('Extrude bestätigt — bereit für nächsten Schritt');
          this.refreshUI();
        } else {
          this.withActivePoly(m => extrudeSelection(m, this.ctrl.mode, ts.extrudeOffset, ts.extrudePreserveGroups) ? 'Extrude angewendet' : (this.toast('Bitte Polygone oder Kanten selektieren'), false));
        }
      };
      r.appendChild(b);
      hdr.appendChild(r);
    } else if (t === 'inset') {
      const isLive = live?.kind === 'inset';
      hdr.innerHTML += `<div style="font-size:11px;color:#93c5fd">${isLive ? '● LIVE-Inset aktiv — Regler passen sofort an (Esc = Fixieren).' : 'Tipp: Im Viewport ziehen für Live-Inset (Extrude Inner).'}</div>`;
      this.addNumberRow(hdr, 'Inset (cm)', Number((ts.insetOffset * UNIT_TO_CM).toFixed(1)), 1, 150, 1, v => {
        ts.insetOffset = v / UNIT_TO_CM;
        if (this.ctrl.liveLastOp?.kind === 'inset') this.ctrl.reapplyLiveLastOp();
      });
      this.addCheckRow(hdr, 'Preserve Groups', ts.insetPreserveGroups, v => {
        ts.insetPreserveGroups = v;
        if (this.ctrl.liveLastOp?.kind === 'inset') this.ctrl.reapplyLiveLastOp();
      });
      const b = document.createElement('button');
      b.className = 'action-btn primary';
      b.textContent = isLive ? 'New Transform' : 'Inset anwenden (Apply)';
      b.onclick = () => {
        if (isLive) {
          this.ctrl.clearLiveLastOp();
          this.toast('Inset bestätigt');
          this.refreshUI();
        } else {
          this.withActivePoly(m => insetFaces(m, ts.insetOffset, ts.insetPreserveGroups) ? 'Inset angewendet' : (this.toast('Bitte Polygone selektieren'), false));
        }
      };
      hdr.appendChild(b);
    } else if (t === 'bevel') {
      const isLive = live?.kind === 'bevel';
      hdr.innerHTML += `<div style="font-size:11px;color:#93c5fd">${isLive ? '● LIVE-Bevel aktiv — Offset, Subdivision &amp; Shape live änderbar!' : 'Tipp: Im Viewport ziehen für Live-Bevel! Subdiv > 0 rundet Kanten ab.'}</div>`;
      this.addNumberRow(hdr, 'Offset (cm)', Number((ts.bevelOffset * UNIT_TO_CM).toFixed(1)), 1, 100, 1, v => {
        ts.bevelOffset = v / UNIT_TO_CM;
        if (this.ctrl.liveLastOp?.kind === 'bevel') this.ctrl.reapplyLiveLastOp();
      });
      this.addNumberRow(hdr, 'Subdivision', ts.bevelSubdiv, 0, 6, 1, v => {
        ts.bevelSubdiv = Math.round(v);
        if (this.ctrl.liveLastOp?.kind === 'bevel') this.ctrl.reapplyLiveLastOp();
      });
      this.addNumberRow(hdr, 'Depth / Shape', ts.bevelDepth, -1, 1.5, 0.05, v => {
        ts.bevelDepth = v;
        if (this.ctrl.liveLastOp?.kind === 'bevel') this.ctrl.reapplyLiveLastOp();
      });
      const b = document.createElement('button');
      b.className = 'action-btn primary';
      b.textContent = isLive ? 'New Transform' : 'Bevel anwenden (Apply)';
      b.onclick = () => {
        if (isLive) {
          this.ctrl.clearLiveLastOp();
          this.toast('Bevel bestätigt');
          this.refreshUI();
        } else {
          this.withActivePoly(m => bevelSelection(m, this.ctrl.mode, ts.bevelOffset, ts.bevelSubdiv, ts.bevelDepth) ? 'Bevel angewendet' : (this.toast('Bitte Kanten, Punkte oder Polygone selektieren'), false));
        }
      };
      hdr.appendChild(b);
    } else if (t === 'loop_cut') {
      const isLive = live?.kind === 'loop_cut';
      hdr.innerHTML += `<div style="font-size:11px;color:#22d3ee">${isLive ? '● LIVE-Loop Cut aktiv — Offset &amp; Cuts direkt verschiebbar! (Esc = Fixieren)' : 'Fahre über eine Kante (folgt Cursor, Shift = 10% Snap, Mausrad = Anzahl Cuts) und klicke!'}</div>`;
      this.addNumberRow(hdr, 'Offset %', Math.round(ts.loopCutOffset * 100), 5, 95, 1, v => {
        ts.loopCutOffset = v / 100;
        if (this.ctrl.liveLastOp?.kind === 'loop_cut') this.ctrl.reapplyLiveLastOp();
        else this.scheduleRender();
      });
      this.addNumberRow(hdr, 'Anzahl Cuts', ts.loopCutCuts, 1, 10, 1, v => {
        ts.loopCutCuts = Math.round(v);
        if (this.ctrl.liveLastOp?.kind === 'loop_cut') this.ctrl.reapplyLiveLastOp();
        else this.scheduleRender();
      });
      this.addCheckRow(hdr, 'Symmetrisch', ts.loopCutSymmetric, v => {
        ts.loopCutSymmetric = v;
        if (this.ctrl.liveLastOp?.kind === 'loop_cut') this.ctrl.reapplyLiveLastOp();
        else this.scheduleRender();
      });
      if (isLive) {
        const doneB = document.createElement('button');
        doneB.className = 'action-btn primary';
        doneB.textContent = 'Cut fixieren (New Cut)';
        doneB.onclick = () => { this.ctrl.clearLiveLastOp(); this.refreshUI(); };
        hdr.appendChild(doneB);
      }
    } else if (t === 'plane_cut') {
      this.addSelectRow(hdr, 'Schnittebene', String(ts.planeCutAxis), [
        { value: '0', label: 'X = Wert (YZ-Ebene)' },
        { value: '1', label: 'Y = Wert (XZ-Ebene)' },
        { value: '2', label: 'Z = Wert (XY-Ebene)' },
      ], v => ts.planeCutAxis = Number(v) as 0 | 1 | 2);
      this.addNumberRow(hdr, 'Position (cm)', Number((ts.planeCutCoord * UNIT_TO_CM).toFixed(1)), -500, 500, 5, v => ts.planeCutCoord = v / UNIT_TO_CM);
      const b = document.createElement('button');
      b.className = 'action-btn primary';
      b.textContent = 'Plane Cut ausführen';
      b.onclick = () => this.withActivePoly(m => applyPlaneCut(m, ts.planeCutAxis, ts.planeCutCoord) ? 'Plane Cut durchgeführt' : (this.toast('Ebene schneidet keine Polygone'), false));
      hdr.appendChild(b);
    } else if (t === 'live_select') {
      this.addNumberRow(hdr, 'Pinsel-Radius', ts.liveRadius, 4, 80, 1, v => ts.liveRadius = Math.round(v));
      this.addCheckRow(hdr, 'Only Visible', ts.onlyVisible, v => ts.onlyVisible = v);
    } else {
      hdr.innerHTML += `<div style="font-size:11px;color:var(--c4d-text-dim)">Im leeren Viewport ziehen transformiert direkt! Ctrl+Drag = Extrude / Duplizieren, Shift+Drag = Quantize-Snap.</div>`;
    }

    const extra = this.addSection('Hard-Surface Utilities');
    this.addCheckRow(extra, 'Quantize / Snap', ts.snapEnabled, v => { ts.snapEnabled = v; this.refreshUI(); });
    this.addNumberRow(extra, 'Snap Step (cm)', Number((ts.snapStep * UNIT_TO_CM).toFixed(1)), 1, 200, 1, v => ts.snapStep = v / UNIT_TO_CM);
    this.addCheckRow(extra, 'Subdivide Smooth', ts.subdivSmooth, v => ts.subdivSmooth = v);
    this.addNumberRow(extra, 'Solidify (cm)', Number((ts.solidifyThickness * UNIT_TO_CM).toFixed(1)), 2, 100, 2, v => ts.solidifyThickness = v / UNIT_TO_CM);
  }

  private renderAttrMaterial(): void {
    const mat = this.scene.getMaterial(this.scene.selectedMaterialId);
    if (!mat) {
      this.attrBodyEl.innerHTML = `<div style="color:var(--c4d-text-dim);padding:8px">Kein Material ausgewählt.</div>`;
      return;
    }

    const touch = () => { mat.version++; this.scene.notify(); };

    const head = this.addSection('Material Editor');
    const nameRow = document.createElement('div');
    nameRow.className = 'attr-row';
    nameRow.innerHTML = `<label>Name</label><div class="attr-control"><input type="text" value="${mat.name}" /></div>`;
    (nameRow.querySelector('input') as HTMLInputElement).onchange = e => { mat.name = (e.target as HTMLInputElement).value || mat.name; touch(); };
    head.appendChild(nameRow);

    const btnRow = document.createElement('div');
    btnRow.className = 'attr-btn-row';
    const bObj = document.createElement('button');
    bObj.className = 'action-btn primary';
    bObj.textContent = 'Auf Objekt';
    bObj.onclick = () => this.assignActiveMaterial(false);
    const bPoly = document.createElement('button');
    bPoly.className = 'action-btn orange';
    bPoly.textContent = 'Auf Polys';
    bPoly.onclick = () => this.assignActiveMaterial(true);
    const bDel = document.createElement('button');
    bDel.className = 'action-btn';
    bDel.textContent = 'Löschen';
    bDel.onclick = () => this.scene.deleteMaterial(mat.id);
    btnRow.append(bObj, bPoly, bDel);
    head.appendChild(btnRow);

    // Color Channel
    const colSec = this.addSection('Color / Albedo Channel');
    const cRow = document.createElement('div');
    cRow.className = 'attr-row';
    cRow.innerHTML = `<label>Base Color</label><div class="attr-control"><input type="color" value="${mat.color}" /><input type="text" value="${mat.color}" style="width:74px" /></div>`;
    const cPick = cRow.querySelector('input[type="color"]') as HTMLInputElement;
    const cTxt = cRow.querySelector('input[type="text"]') as HTMLInputElement;
    cPick.oninput = () => { mat.color = cPick.value; cTxt.value = cPick.value; touch(); };
    cTxt.onchange = () => { mat.color = cTxt.value; cPick.value = cTxt.value; touch(); };
    colSec.appendChild(cRow);

    this.addSelectRow(colSec, 'Prozedural', mat.procedural, [
      { value: 'none', label: 'Keine (Einfarbig)' },
      { value: 'brushed_metal', label: 'Brushed Metal' },
      { value: 'carbon', label: 'Carbon Fiber' },
      { value: 'concrete', label: 'Concrete / Beton' },
      { value: 'hex_tech', label: 'Hex Tech Panel' },
      { value: 'wood', label: 'Wood Planks' },
      { value: 'uvgrid', label: 'UV Test Grid' },
      { value: 'checker', label: 'Checkerboard' },
    ], v => { mat.procedural = v as ProceduralTexType; touch(); });

    this.addTextureRow(colSec, 'Bild-Textur', mat.colorTexDataUrl, url => { mat.colorTexDataUrl = url; touch(); });
    this.addNumberRow(colSec, 'Texture Mix', mat.colorMix, 0, 1, 0.05, v => { mat.colorMix = v; touch(); });

    // Reflectance / PBR Surface
    const refSec = this.addSection('Reflectance / PBR Surface');
    this.addNumberRow(refSec, 'Roughness', mat.roughness, 0.04, 1, 0.02, v => { mat.roughness = v; touch(); });
    this.addNumberRow(refSec, 'Metalness', mat.metalness, 0, 1, 0.02, v => { mat.metalness = v; touch(); });
    this.addNumberRow(refSec, 'Specular', mat.specular, 0, 1, 0.05, v => { mat.specular = v; touch(); });
    this.addTextureRow(refSec, 'Rough. Map', mat.roughnessTexDataUrl, url => { mat.roughnessTexDataUrl = url; touch(); });

    // Bump Channel
    const bumpSec = this.addSection('Bump Channel');
    this.addTextureRow(bumpSec, 'Bump Map', mat.bumpTexDataUrl, url => { mat.bumpTexDataUrl = url; touch(); });
    this.addNumberRow(bumpSec, 'Bump Stärke', mat.bumpStrength, 0, 2, 0.05, v => { mat.bumpStrength = v; touch(); });

    // Luminance / Alpha
    const lumSec = this.addSection('Luminance & Alpha');
    const emRow = document.createElement('div');
    emRow.className = 'attr-row';
    emRow.innerHTML = `<label>Emission</label><div class="attr-control"><input type="color" value="${mat.emissionColor}" /></div>`;
    (emRow.querySelector('input') as HTMLInputElement).oninput = e => { mat.emissionColor = (e.target as HTMLInputElement).value; touch(); };
    lumSec.appendChild(emRow);
    this.addNumberRow(lumSec, 'Glow Stärke', mat.emissionStrength, 0, 4, 0.05, v => { mat.emissionStrength = v; touch(); });
    this.addNumberRow(lumSec, 'Opacity', mat.opacity, 0.05, 1, 0.02, v => { mat.opacity = v; touch(); });
  }

  private addTextureRow(parent: HTMLElement, label: string, currentUrl: string | null, onSet: (url: string | null) => void): void {
    const row = document.createElement('div');
    row.className = 'attr-row';
    row.innerHTML = `<label>${label}</label><div class="tex-preview-row"></div>`;
    const box = row.querySelector('.tex-preview-row')!;
    if (currentUrl) {
      const img = document.createElement('img');
      img.className = 'tex-thumb';
      img.src = currentUrl;
      box.appendChild(img);
    }
    const loadBtn = document.createElement('button');
    loadBtn.className = 'mini-btn';
    loadBtn.textContent = currentUrl ? 'Ändern...' : 'Laden...';
    loadBtn.onclick = () => this.openTexturePicker(url => onSet(url));
    box.appendChild(loadBtn);
    if (currentUrl) {
      const clr = document.createElement('button');
      clr.className = 'mini-btn';
      clr.textContent = '✕';
      clr.title = 'Textur entfernen';
      clr.onclick = () => onSet(null);
      box.appendChild(clr);
    }
    parent.appendChild(row);
  }

  private renderAttrTags(): void {
    const node = this.scene.getActiveNode();
    if (!node) {
      this.attrBodyEl.innerHTML = `<div style="color:var(--c4d-text-dim);padding:8px">Kein Objekt ausgewählt.</div>`;
      return;
    }

    const sec = this.addSection(`Material Tags & UV Projection — ${node.name}`);
    if (node.materialTags.length === 0) {
      sec.innerHTML += `<div style="font-size:11px;color:var(--c4d-text-dim)">Noch kein Material Tag zugewiesen. Ziehe ein Material auf das Objekt oder klicke "Auf Objekt".</div>`;
    } else {
      for (const tag of node.materialTags) {
        const mat = this.scene.getMaterial(tag.materialId);
        const sub = document.createElement('div');
        sub.style.cssText = 'border:1px solid var(--c4d-border-light);border-radius:4px;padding:6px;display:flex;flex-direction:column;gap:5px;background:rgba(0,0,0,0.18)';
        sub.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;font-weight:600;font-size:11px"><span>Slot ${tag.matIndex}: ${mat?.name ?? 'Material'}</span></div>`;
        const delB = document.createElement('button');
        delB.className = 'mini-btn';
        delB.textContent = 'Entfernen';
        delB.onclick = () => {
          this.scene.pushUndo();
          node.materialTags = node.materialTags.filter(t => t.id !== tag.id);
          this.scene.notify();
        };
        sub.firstElementChild!.appendChild(delB);

        this.addSelectRow(sub, 'Projection', tag.uv.projection, [
          { value: 'uvw', label: 'UVW Mapping' },
          { value: 'cubic', label: 'Cubic (Hard-Surface)' },
          { value: 'spherical', label: 'Spherical' },
          { value: 'cylindrical', label: 'Cylindrical' },
          { value: 'flat', label: 'Flat' },
        ], v => { tag.uv.projection = v as UVProjection; this.scheduleRender(); });
        this.addNumberRow(sub, 'Tiles U', tag.uv.tileU, 0.1, 12, 0.1, v => { tag.uv.tileU = v; this.scheduleRender(); });
        this.addNumberRow(sub, 'Tiles V', tag.uv.tileV, 0.1, 12, 0.1, v => { tag.uv.tileV = v; this.scheduleRender(); });
        this.addNumberRow(sub, 'Offset U', tag.uv.offsetU, -2, 2, 0.05, v => { tag.uv.offsetU = v; this.scheduleRender(); });
        this.addNumberRow(sub, 'Offset V', tag.uv.offsetV, -2, 2, 0.05, v => { tag.uv.offsetV = v; this.scheduleRender(); });
        sec.appendChild(sub);
      }
    }

    // Selection Tags Recall
    if (node.kind === 'poly' && node.polyMesh && node.polyMesh.selectionTags.length > 0) {
      const selSec = this.addSection('Selection Tags');
      for (const st of node.polyMesh.selectionTags) {
        const r = document.createElement('div');
        r.style.cssText = 'display:flex;justify-content:space-between;align-items:center;gap:4px';
        r.innerHTML = `<span style="font-size:11px">${st.name} (${st.items.length} ${st.type})</span>`;
        const loadB = document.createElement('button');
        loadB.className = 'mini-btn primary';
        loadB.textContent = 'Laden';
        loadB.onclick = () => {
          const m = node.polyMesh!;
          this.setMode(st.type);
          if (st.type === 'point') m.selectedVerts = new Set(st.items.map(Number));
          else if (st.type === 'edge') m.selectedEdges = new Set(st.items);
          else m.selectedFaces = new Set(st.items.map(Number));
          m.version++;
          this.scene.notify();
        };
        r.appendChild(loadB);
        selSec.appendChild(r);
      }
    }
  }

  // ---- Cinema 4D Right-Click Modeling Context Menu & Shift+C Commander ----

  private getContextMenuItems(): (null | { label: string; shortcut?: string; action: () => void })[] {
    if (this.ctrl.mode !== 'model') {
      return [
        { label: 'Extrude', shortcut: 'D / M~T', action: () => this.setTool('extrude') },
        { label: 'Extrude Inner (Inset)', shortcut: 'I / M~W', action: () => this.setTool('inset') },
        { label: 'Bevel', shortcut: 'M~S', action: () => this.setTool('bevel') },
        { label: 'Loop / Path Cut', shortcut: 'K~L', action: () => this.setTool('loop_cut') },
        { label: 'Plane Cut', shortcut: 'K~J', action: () => this.setTool('plane_cut') },
        null,
        { label: 'Bridge', shortcut: 'B', action: () => this.withActivePoly(m => bridgeSelection(m, this.ctrl.mode) ? 'Bridge erstellt' : (this.toast('2 Kanten oder 2 Polygone selektieren'), false)) },
        { label: 'Close Polygon Hole', shortcut: 'M~D', action: () => this.withActivePoly(m => { const c = closePolygonHoles(m); return c > 0 ? `${c} Loch/Löcher geschlossen` : (this.toast('Kein offenes Loch gefunden'), false); }) },
        { label: 'Dissolve', shortcut: 'M~N', action: () => this.withActivePoly(m => dissolveSelection(m, this.ctrl.mode) ? 'Elemente aufgelöst' : false) },
        { label: 'Weld', shortcut: 'M~Q', action: () => this.withActivePoly(m => weldSelectedVertices(m, this.ctrl.mode) ? 'Punkte verschweißt' : false) },
        { label: 'Subdivide', shortcut: 'U~S', action: () => this.withActivePoly(m => { subdivideMesh(m, this.ctrl.toolSettings.subdivSmooth); return 'Mesh unterteilt'; }) },
        { label: 'Optimize', shortcut: 'U~O', action: () => this.withActivePoly(m => { const n = optimizeMesh(m, 0.005); return `${n} Punkte optimiert`; }) },
        { label: 'Flip / Reverse Normals', shortcut: 'U~R', action: () => this.withActivePoly(m => { flipNormals(m); return 'Normalen umgekehrt'; }) },
        { label: 'Toggle Phong Break / Crease', action: () => this.withActivePoly(m => toggleCreaseSelectedEdges(m) ? 'Crease umgeschaltet' : false) },
        null,
        { label: 'Loop Selection', shortcut: 'U~L', action: () => this.setTool('loop_select') },
        { label: 'Ring Selection', shortcut: 'U~B', action: () => this.setTool('ring_select') },
        { label: 'Grow Selection', shortcut: 'U~Y', action: () => this.withActivePoly(m => { m.growSelection(this.ctrl.mode); return true; }) },
        { label: 'Invert Selection', shortcut: 'U~I', action: () => this.withActivePoly(m => { m.invertSelection(this.ctrl.mode); return true; }) },
      ];
    }
    return [
      { label: 'Make Editable', shortcut: 'C', action: () => { if (this.scene.makeEditable()) this.toast('Konvertiert (Make Editable)'); } },
      { label: 'Group Objects (Null)', shortcut: 'Alt+G', action: () => { if (this.scene.groupSelectedNodes()) this.toast('Gruppiert (Alt+G)'); } },
      { label: 'Axis Center to Object', action: () => { if (centerAxisToObject(this.scene)) this.toast('Objekt-Achse zentriert'); else this.toast('Polygon-Objekt wählen'); } },
      { label: 'Reset Transform (PSR = 0)', action: () => { if (this.scene.resetTransform()) this.toast('PSR zurückgesetzt'); } },
      null,
      { label: 'Subdivision Surface (SDS)', action: () => this.scene.addGenerator('sds', true) },
      { label: 'Symmetry Generator', action: () => this.scene.addGenerator('symmetry', true) },
      { label: 'Boole Generator (CSG)', action: () => this.scene.addGenerator('boole', true) },
      null,
      { label: 'Duplizieren', shortcut: 'Ctrl+D', action: () => this.scene.duplicateSelectedNode() },
      { label: 'Frame Selected', shortcut: 'O', action: () => this.ctrl.frameCamera(true) },
      { label: 'Commander öffnen', shortcut: 'Shift+C', action: () => this.openCommander() },
      { label: 'Löschen', shortcut: 'Del', action: () => this.scene.deleteSelectedNodes() },
    ];
  }

  private getCommanderEntries(): CommanderEntry[] {
    return [
      // Primitives
      { name: 'Cube', category: 'Create', keywords: 'würfel box', action: () => this.scene.addPrimitive('cube') },
      { name: 'Sphere', category: 'Create', keywords: 'kugel ball', action: () => this.scene.addPrimitive('sphere') },
      { name: 'Cylinder', category: 'Create', keywords: 'zylinder rohr', action: () => this.scene.addPrimitive('cylinder') },
      { name: 'Cone', category: 'Create', keywords: 'kegel', action: () => this.scene.addPrimitive('cone') },
      { name: 'Torus', category: 'Create', keywords: 'ring donut', action: () => this.scene.addPrimitive('torus') },
      { name: 'Tube', category: 'Create', keywords: 'röhre hohlzylinder', action: () => this.scene.addPrimitive('tube') },
      { name: 'Capsule', category: 'Create', keywords: 'kapsel', action: () => this.scene.addPrimitive('capsule') },
      { name: 'Plane', category: 'Create', keywords: 'ebene boden', action: () => this.scene.addPrimitive('plane') },
      { name: 'Disc', category: 'Create', keywords: 'scheibe', action: () => this.scene.addPrimitive('disc') },
      { name: 'Null Object', category: 'Create', keywords: 'gruppe empty', action: () => this.scene.addGenerator('null', false) },
      // Splines & NURBS & Generators
      { name: 'Spline Pen', category: 'Spline', keywords: 'zeichnen bezier pfad', action: () => { this.ctrl.splinePenPoints = []; this.setTool('spline_pen'); } },
      { name: 'Spline: Circle', category: 'Spline', keywords: 'kreis', action: () => this.scene.addSpline('circle') },
      { name: 'Spline: Rectangle', category: 'Spline', keywords: 'rechteck', action: () => this.scene.addSpline('rectangle') },
      { name: 'Spline: Star', category: 'Spline', keywords: 'stern', action: () => this.scene.addSpline('star') },
      { name: 'Spline: n-Side', category: 'Spline', keywords: 'polygon sechseck', action: () => this.scene.addSpline('nside') },
      { name: 'Spline: Cogwheel', category: 'Spline', keywords: 'zahnrad gear', action: () => this.scene.addSpline('cogwheel') },
      { name: 'Spline: Helix', category: 'Spline', keywords: 'spirale feder', action: () => this.scene.addSpline('helix') },
      { name: 'Spline: Arc', category: 'Spline', keywords: 'bogen', action: () => this.scene.addSpline('arc') },
      { name: 'Extrude NURBS', category: 'NURBS', keywords: 'spline extrudieren', action: () => this.scene.addGenerator('extrude_nurbs', true) },
      { name: 'Lathe NURBS', category: 'NURBS', keywords: 'drehen rotation', action: () => this.scene.addGenerator('lathe_nurbs', true) },
      { name: 'Sweep NURBS', category: 'NURBS', keywords: 'pfad profil schlauch', action: () => this.scene.addGenerator('sweep_nurbs', true) },
      { name: 'Loft NURBS', category: 'NURBS', keywords: 'haut fläche', action: () => this.scene.addGenerator('loft_nurbs', true) },
      { name: 'Subdivision Surface (SDS)', category: 'Generator', keywords: 'hypernurbs smooth', action: () => this.scene.addGenerator('sds', true) },
      { name: 'Symmetry', category: 'Generator', keywords: 'spiegel mirror', action: () => this.scene.addGenerator('symmetry', true) },
      { name: 'Boole (CSG)', category: 'Generator', keywords: 'subtract union intersect cutout', action: () => this.scene.addGenerator('boole', true) },
      // Modeling Tools
      { name: 'Make Editable', category: 'Mesh', shortcut: 'C', keywords: 'konvertieren polygon', action: () => { if (this.scene.makeEditable()) this.toast('Make Editable'); } },
      { name: 'Extrude', category: 'Modeling', shortcut: 'D / M~T', action: () => this.setTool('extrude') },
      { name: 'Extrude Inner / Inset', category: 'Modeling', shortcut: 'I / M~W', action: () => this.setTool('inset') },
      { name: 'Bevel', category: 'Modeling', shortcut: 'M~S', keywords: 'fase abrunden chamfer', action: () => this.setTool('bevel') },
      { name: 'Loop / Path Cut', category: 'Modeling', shortcut: 'K~L', keywords: 'messer knife schneiden', action: () => this.setTool('loop_cut') },
      { name: 'Plane Cut', category: 'Modeling', shortcut: 'K~J', keywords: 'ebene schnitt', action: () => this.setTool('plane_cut') },
      { name: 'Bridge', category: 'Modeling', shortcut: 'B', keywords: 'brücke verbinden', action: () => this.withActivePoly(m => bridgeSelection(m, this.ctrl.mode)) },
      { name: 'Close Polygon Hole', category: 'Modeling', shortcut: 'M~D', keywords: 'loch schließen cap', action: () => this.withActivePoly(m => closePolygonHoles(m) > 0) },
      { name: 'Dissolve', category: 'Modeling', shortcut: 'M~N', keywords: 'auflösen entfernen', action: () => this.withActivePoly(m => dissolveSelection(m, this.ctrl.mode)) },
      { name: 'Weld', category: 'Modeling', shortcut: 'M~Q', keywords: 'verschweißen merge', action: () => this.withActivePoly(m => weldSelectedVertices(m, this.ctrl.mode)) },
      { name: 'Subdivide', category: 'Modeling', shortcut: 'U~S', keywords: 'unterteilen', action: () => this.withActivePoly(m => subdivideMesh(m, this.ctrl.toolSettings.subdivSmooth)) },
      { name: 'Solidify / Thicken', category: 'Modeling', keywords: 'dicke wandstärke', action: () => this.withActivePoly(m => solidifyMesh(m, this.ctrl.toolSettings.solidifyThickness)) },
      { name: 'Optimize', category: 'Modeling', shortcut: 'U~O', keywords: 'bereinigen punkte', action: () => this.withActivePoly(m => { const n = optimizeMesh(m, 0.005); return `${n} Punkte optimiert`; }) },
      { name: 'Flip / Reverse Normals', category: 'Modeling', shortcut: 'U~R', action: () => this.withActivePoly(m => flipNormals(m)) },
      { name: 'Triangulate', category: 'Modeling', action: () => this.withActivePoly(m => triangulateMesh(m)) },
      { name: 'Poke Faces', category: 'Modeling', action: () => this.withActivePoly(m => pokeFaces(m)) },
      { name: 'Toggle Phong Break / Crease', category: 'Modeling', action: () => this.withActivePoly(m => toggleCreaseSelectedEdges(m)) },
      // Transform, Axis & Selection
      { name: 'Axis Center to Object', category: 'Axis', keywords: 'pivot mitte zentrieren', action: () => { if (centerAxisToObject(this.scene)) this.toast('Achse zentriert'); } },
      { name: 'Reset Transform (PSR)', category: 'Transform', keywords: 'nullen zurücksetzen', action: () => { if (this.scene.resetTransform()) this.toast('PSR zurückgesetzt'); } },
      { name: 'Group Objects', category: 'Object', shortcut: 'Alt+G', keywords: 'gruppieren null', action: () => { if (this.scene.groupSelectedNodes()) this.toast('Objekte gruppiert'); } },
      { name: 'Loop Selection', category: 'Select', shortcut: 'U~L', action: () => { if (this.ctrl.mode === 'model') this.setMode('edge'); this.setTool('loop_select'); } },
      { name: 'Ring Selection', category: 'Select', shortcut: 'U~B', action: () => { if (this.ctrl.mode === 'model') this.setMode('edge'); this.setTool('ring_select'); } },
      { name: 'Grow Selection', category: 'Select', shortcut: 'U~Y', action: () => this.withActivePoly(m => { m.growSelection(this.ctrl.mode); return true; }) },
      { name: 'Invert Selection', category: 'Select', shortcut: 'U~I', action: () => this.withActivePoly(m => { m.invertSelection(this.ctrl.mode); return true; }) },
      // Views & Shading
      { name: 'Frame Selected', category: 'Camera', shortcut: 'O', action: () => this.ctrl.frameCamera(true) },
      { name: 'Frame All', category: 'Camera', shortcut: 'H', action: () => this.ctrl.frameCamera(false) },
      { name: '4-View Quad Layout', category: 'View', shortcut: 'F5', action: () => this.setLayout(this.renderer.layout === 'quad' ? 'persp' : 'quad') },
      { name: 'Gouraud Shading (Lines)', category: 'Display', shortcut: 'N~B', action: () => this.setShading('gouraud_lines') },
      { name: 'Gouraud Shading', category: 'Display', shortcut: 'N~A', action: () => this.setShading('gouraud') },
      { name: 'Wireframe (Lines)', category: 'Display', shortcut: 'N~G', action: () => this.setShading('wireframe') },
      { name: 'X-Ray Toggle', category: 'Display', action: () => { this.renderer.xRay = !this.renderer.xRay; this.refreshUI(); this.scheduleRender(); } },
    ];
  }

  private renderCommanderModal(): void {
    let mount = document.getElementById('c4d-commander-mount');
    if (!this.showCommander) {
      if (mount) mount.remove();
      return;
    }
    if (!mount) {
      mount = document.createElement('div');
      mount.id = 'c4d-commander-mount';
      document.body.appendChild(mount);
    }

    const q = this.commanderQuery.trim().toLowerCase();
    const all = this.getCommanderEntries();
    const filtered = q
      ? all.filter(e => `${e.name} ${e.category} ${e.keywords ?? ''} ${e.shortcut ?? ''}`.toLowerCase().includes(q))
      : all.slice(0, 14);
    if (this.commanderIdx >= filtered.length) this.commanderIdx = Math.max(0, filtered.length - 1);

    const existingInput = document.getElementById('c4d-commander-input') as HTMLInputElement | null;
    if (!existingInput) {
      mount.innerHTML = `
        <div class="c4d-commander-backdrop" id="c4d-commander-backdrop">
          <div class="c4d-commander">
            <div class="c4d-commander-input-wrap">
              ${ICONS.commander}
              <input type="text" class="c4d-commander-input" id="c4d-commander-input" placeholder="Commander (Shift+C) — Befehl oder Objekt suchen..." autocomplete="off" />
            </div>
            <div class="c4d-commander-list" id="c4d-commander-list"></div>
          </div>
        </div>
      `;
      const backdrop = document.getElementById('c4d-commander-backdrop')!;
      backdrop.onclick = e => {
        if (e.target === backdrop) {
          this.showCommander = false;
          this.renderCommanderModal();
        }
      };
      const inp = document.getElementById('c4d-commander-input') as HTMLInputElement;
      inp.value = this.commanderQuery;
      inp.oninput = () => {
        this.commanderQuery = inp.value;
        this.commanderIdx = 0;
        this.renderCommanderModal();
      };
      inp.onkeydown = e => {
        const curList = this.getCommanderEntries().filter(ent => {
          const qq = this.commanderQuery.trim().toLowerCase();
          return !qq || `${ent.name} ${ent.category} ${ent.keywords ?? ''} ${ent.shortcut ?? ''}`.toLowerCase().includes(qq);
        });
        const visible = this.commanderQuery.trim() ? curList : curList.slice(0, 14);
        if (e.key === 'ArrowDown') {
          e.preventDefault();
          this.commanderIdx = (this.commanderIdx + 1) % Math.max(1, visible.length);
          this.renderCommanderModal();
        } else if (e.key === 'ArrowUp') {
          e.preventDefault();
          this.commanderIdx = (this.commanderIdx - 1 + Math.max(1, visible.length)) % Math.max(1, visible.length);
          this.renderCommanderModal();
        } else if (e.key === 'Enter') {
          e.preventDefault();
          const chosen = visible[this.commanderIdx];
          this.showCommander = false;
          this.renderCommanderModal();
          if (chosen) {
            chosen.action();
            this.refreshUI();
          }
        } else if (e.key === 'Escape') {
          e.preventDefault();
          this.showCommander = false;
          this.renderCommanderModal();
        }
      };
    }

    const listEl = document.getElementById('c4d-commander-list');
    if (listEl) {
      listEl.innerHTML = filtered.length === 0
        ? `<div style="padding:12px;color:var(--c4d-text-dim);text-align:center">Kein Befehl gefunden</div>`
        : filtered.map((e, i) => `
          <div class="c4d-commander-row ${i === this.commanderIdx ? 'active' : ''}" data-cmd-idx="${i}">
            <span><span class="c4d-commander-cat">${e.category}</span>${e.name}</span>
            ${e.shortcut ? `<span class="c4d-commander-key">${e.shortcut}</span>` : ''}
          </div>
        `).join('');
      listEl.querySelectorAll('.c4d-commander-row').forEach(row => {
        (row as HTMLElement).onclick = () => {
          const idx = Number((row as HTMLElement).dataset.cmdIdx);
          const chosen = filtered[idx];
          this.showCommander = false;
          this.renderCommanderModal();
          if (chosen) {
            chosen.action();
            this.refreshUI();
          }
        };
      });
    }
  }

  // ---- Viewport HUD, Quad Labels, Draggable C4D Camera Icons, Hotkey Popup & Modals ----

  private renderViewportOverlays(): void {
    const parts: string[] = [];

    // Quad Split Lines
    if (this.renderer.layout === 'quad') {
      parts.push(`<div class="vp-quad-lines"><div class="vp-quad-h"></div><div class="vp-quad-v"></div></div>`);
    }

    // Per-Pane Labels AND Cinema 4D's Signature 4 Draggable Viewport Corner Camera Icons!
    const isQuad = this.renderer.layout === 'quad';
    for (const p of this.renderer.activePanes) {
      parts.push(`<div class="vp-pane-label" style="left:${p.x + 8}px;top:${p.y + 6}px">${p.cam.label}</div>`);

      // Top-right of EVERY pane: [Pan] [Zoom] [Orbit] | [Frame O] [Quad/Maximize]
      const barWidth = 136;
      const barLeft = Math.max(p.x + 4, p.x + p.w - barWidth - 6);
      const barTop = p.y + 5;
      parts.push(`
        <div class="vp-cam-bar" style="left:${barLeft}px;top:${barTop}px" data-cam-id="${p.cam.id}">
          <button class="vp-cam-btn" data-cam-act="cam_pan" data-cam-id="${p.cam.id}" title="Kamera verschieben (Pan) — Button gedrückt halten &amp; ziehen (oder 1+LMB / MMB)">${ICONS.camPan}</button>
          <button class="vp-cam-btn" data-cam-act="cam_zoom" data-cam-id="${p.cam.id}" title="Kamera zoomen — Button gedrückt halten &amp; ziehen (oder 2+LMB / Mausrad / Alt+RMB)">${ICONS.camZoom}</button>
          <button class="vp-cam-btn ${p.cam.ortho ? 'disabled' : ''}" data-cam-act="cam_orbit" data-cam-id="${p.cam.id}" title="${p.cam.ortho ? 'Orthografische Ansicht (Ziehen verschiebt Kamera)' : 'Kamera drehen (Orbit) — Button gedrückt halten &amp; ziehen (oder 3+LMB / Alt+LMB)'}">${ICONS.camOrbit}</button>
          <span class="vp-cam-sep"></span>
          <button class="vp-cam-btn click-btn" data-cam-act="frame" data-cam-id="${p.cam.id}" title="Auswahl fokussieren (Frame Selected — O)" style="font-size:10px;font-weight:700">O</button>
          <button class="vp-cam-btn click-btn ${isQuad ? 'active' : ''}" data-cam-act="toggle_quad" data-cam-id="${p.cam.id}" title="${isQuad ? 'Diese Ansicht maximieren (oder MMB-Klick / F5)' : '4-Ansichten Quad umschalten (oder MMB-Klick / F5)'}">${isQuad ? ICONS.camSingle : ICONS.camQuad}</button>
        </div>
      `);
    }

    // Marquee Box
    if (this.ctrl.marquee) {
      const m = this.ctrl.marquee;
      const x = Math.min(m.x0, m.x1), y = Math.min(m.y0, m.y1);
      const w = Math.abs(m.x1 - m.x0), h = Math.abs(m.y1 - m.y0);
      parts.push(`<div class="vp-marquee" style="left:${x}px;top:${y}px;width:${w}px;height:${h}px"></div>`);
    }

    // Live Selection Brush Circle
    if (this.ctrl.liveCursor && this.ctrl.tool === 'live_select' && this.ctrl.mode !== 'model') {
      const r = this.ctrl.toolSettings.liveRadius;
      parts.push(`<div class="vp-brush" style="left:${this.ctrl.liveCursor.x}px;top:${this.ctrl.liveCursor.y}px;width:${r * 2}px;height:${r * 2}px"></div>`);
    }

    // Interactive Drag HUD
    if (this.ctrl.dragHudText) {
      parts.push(`<div class="vp-drag-hud">${this.ctrl.dragHudText}</div>`);
    } else if (this.ctrl.liveLastOp?.kind === 'loop_cut') {
      // Floating Cinema 4D Live Loop Cut HUD Slider!
      const ts = this.ctrl.toolSettings;
      const pct = Math.round(ts.loopCutOffset * 100);
      parts.push(`
        <div class="c4d-loopcut-hud" id="c4d-loopcut-hud">
          <span style="color:#22d3ee;font-weight:700">LIVE LOOP CUT</span>
          <label>Offset <input type="range" id="hud-lc-off" min="5" max="95" step="1" value="${pct}" /><span class="hud-val">${pct}%</span></label>
          <label>Cuts <input type="range" id="hud-lc-cuts" min="1" max="10" step="1" value="${ts.loopCutCuts}" style="width:62px" /><span class="hud-val">${ts.loopCutCuts}</span></label>
          <label><input type="checkbox" id="hud-lc-sym" ${ts.loopCutSymmetric ? 'checked' : ''} /> Sym</label>
          <button class="mini-btn primary" id="hud-lc-done">Fertig (Esc)</button>
        </div>
      `);
    }

    // Toast
    if (this.toastText) {
      parts.push(`<div class="vp-toast">${this.toastText}</div>`);
    }

    // Cinema 4D Two-Key Hotkey Popup (M~, U~, K~, N~)
    if (this.hotkeyPrefix) {
      const opts = this.getHotkeyOptions(this.hotkeyPrefix);
      parts.push(`
        <div class="c4d-hotkey-popup" id="hotkey-popup">
          <div class="c4d-hotkey-title"><span>C4D Shortcut: ${this.hotkeyPrefix} ~ ...</span><span>ESC</span></div>
          ${opts.map(o => `<div class="c4d-hotkey-row" data-hk="${o.key}"><span class="c4d-hotkey-key">${o.key}</span><span>${o.label}</span></div>`).join('')}
        </div>
      `);
    }

    // Cinema 4D Right-Click Modeling Context Menu
    if (this.ctxMenu) {
      const items = this.getContextMenuItems();
      const menuW = 225;
      const menuH = Math.min(440, items.length * 26 + 34);
      const left = Math.min(this.ctxMenu.x, Math.max(8, window.innerWidth - menuW - 8));
      const top = Math.min(this.ctxMenu.y, Math.max(8, window.innerHeight - menuH - 8));
      const hdr = this.ctrl.mode === 'model' ? 'Object Commands' : `Modeling (${this.ctrl.mode.toUpperCase()})`;
      let itemIdx = 0;
      const body = items.map(it => {
        if (!it) return `<div class="c4d-ctx-sep"></div>`;
        const idx = itemIdx++;
        return `<button class="c4d-ctx-item" data-ctx-idx="${idx}"><span>${it.label}</span>${it.shortcut ? `<span class="shortcut">${it.shortcut}</span>` : ''}</button>`;
      }).join('');
      parts.push(`
        <div class="c4d-ctx-menu" style="left:${left}px;top:${top}px">
          <div class="c4d-ctx-header">${hdr}</div>
          ${body}
        </div>
      `);
    }

    // Bottom-Left Viewport HUD Stats (Cinema 4D HUD!)
    const active = this.scene.getActiveNode();
    const mesh = active ? this.scene.getEvaluatedMesh(active) : null;
    const poly = active?.kind === 'poly' ? active.polyMesh : null;
    const pts = mesh ? mesh.vertices.length : 0;
    const edg = mesh ? mesh.getEdges().size : 0;
    const pol = mesh ? mesh.faces.length : 0;
    const selPts = poly ? poly.selectedVerts.size : 0;
    const selEdg = poly ? poly.selectedEdges.size : 0;
    const selPol = poly ? poly.selectedFaces.size : 0;

    parts.push(`
      <div class="vp-hud">
        <span><b>${active ? active.name : 'Keine Auswahl'}</b></span>
        <span>Mode: <b>${this.ctrl.mode.toUpperCase()}</b></span>
        <span>Tool: <b>${this.ctrl.tool.toUpperCase()}</b></span>
        <span>Pts: <span class="sel-count">${selPts}</span>/${pts}</span>
        <span>Edges: <span class="sel-count">${selEdg}</span>/${edg}</span>
        <span>Polys: <span class="sel-count">${selPol}</span>/${pol}</span>
      </div>
    `);

    // Shortcuts Reference Modal
    if (this.showShortcutsModal) {
      parts.push(`
        <div class="c4d-modal-backdrop" id="shortcuts-modal">
          <div class="c4d-modal">
            <div class="c4d-modal-head">
              <span>Cinema 4D 2026 Tastenkürzel &amp; Workflow — Kino 4D</span>
              <button class="mini-btn" id="close-shortcuts">✕ Schließen</button>
            </div>
            <div class="c4d-modal-body">
              <div class="shortcut-group">
                <h4>Kamera &amp; Viewport</h4>
                <div class="shortcut-line"><span>Viewport-Icons oben rechts</span><kbd>Ziehen: Pan/Zoom/Orbit</kbd></div>
                <div class="shortcut-line"><span>Kamera verschieben (Pan)</span><kbd>1+LMB / Alt+MMB</kbd></div>
                <div class="shortcut-line"><span>Kamera Zoom</span><kbd>2+LMB / Alt+RMB / Rad</kbd></div>
                <div class="shortcut-line"><span>Kamera drehen (Orbit am Cursor!)</span><kbd>3+LMB / Alt+LMB</kbd></div>
                <div class="shortcut-line"><span>4-View Quad / Single Toggle</span><kbd>MMB-Klick / F5</kbd></div>
                <div class="shortcut-line"><span>Persp / Top / Right / Front</span><kbd>F1 – F4</kbd></div>
                <div class="shortcut-line"><span>Frame Selected / All</span><kbd>O / H</kbd></div>
                <div class="shortcut-line"><span>Shading (Gouraud / Lines / Wire)</span><kbd>N~A / N~B / N~G</kbd></div>
              </div>
              <div class="shortcut-group">
                <h4>Transform, Koordinaten &amp; Selektion</h4>
                <div class="shortcut-line"><span>Move / Scale / Rotate (auch im Leeren!)</span><kbd>E / T / R</kbd></div>
                <div class="shortcut-line"><span>Quantize-Snap beim Ziehen</span><kbd>Shift + Drag</kbd></div>
                <div class="shortcut-line"><span>Schnell-Extrude / Duplizieren</span><kbd>Ctrl + Drag</kbd></div>
                <div class="shortcut-line"><span>Live Select ↔ letztes Tool</span><kbd>Space</kbd></div>
                <div class="shortcut-line"><span>Edge Loop / Connected Shell</span><kbd>Doppelklick</kbd></div>
                <div class="shortcut-line"><span>Commander (Alle Befehle)</span><kbd>Shift + C</kbd></div>
                <div class="shortcut-line"><span>Koordinaten: Formeln &amp; Abflachen</span><kbd>200/2 · Size=0</kbd></div>
              </div>
              <div class="shortcut-group">
                <h4>Hard-Surface Modeling</h4>
                <div class="shortcut-line"><span>Rechtsklick Modeling-Menü</span><kbd>RMB im Viewport</kbd></div>
                <div class="shortcut-line"><span>Make Editable (Konvertieren)</span><kbd>C</kbd></div>
                <div class="shortcut-line"><span>Extrude (Live + Slider)</span><kbd>D oder M~T</kbd></div>
                <div class="shortcut-line"><span>Extrude Inner / Inset</span><kbd>I oder M~W</kbd></div>
                <div class="shortcut-line"><span>Bevel (Kanten/Flächen/Punkte)</span><kbd>M~S</kbd></div>
                <div class="shortcut-line"><span>Loop Cut (Cursor + Mausrad Cuts)</span><kbd>K~L</kbd></div>
                <div class="shortcut-line"><span>Plane Cut</span><kbd>K~J</kbd></div>
              </div>
              <div class="shortcut-group">
                <h4>Topologie &amp; Szene</h4>
                <div class="shortcut-line"><span>Bridge (2 Kanten / 2 Polys)</span><kbd>B</kbd></div>
                <div class="shortcut-line"><span>Close Hole / Dissolve / Weld</span><kbd>M~D / M~N / M~Q</kbd></div>
                <div class="shortcut-line"><span>Subdivide / Optimize / Flip N.</span><kbd>U~S / U~O / U~R</kbd></div>
                <div class="shortcut-line"><span>Objekte gruppieren (Null)</span><kbd>Alt + G</kbd></div>
                <div class="shortcut-line"><span>Generator (SDS/Sym/Boole) An/Aus</span><kbd>Q</kbd></div>
                <div class="shortcut-line"><span>Axis Modification / World-Obj</span><kbd>L / W</kbd></div>
                <div class="shortcut-line"><span>Undo / Redo</span><kbd>Ctrl+Z / Ctrl+Y</kbd></div>
              </div>
            </div>
          </div>
        </div>
      `);
    }

    this.overlayLayer.innerHTML = parts.join('');

    // Bind Cinema 4D's 4 Draggable Viewport Corner Camera Buttons on EVERY pane!
    this.overlayLayer.querySelectorAll('.vp-cam-btn').forEach(b => {
      const el = b as HTMLElement;
      const act = el.dataset.camAct!;
      const camId = el.dataset.camId as CameraState['id'];
      if (act === 'cam_pan' || act === 'cam_zoom' || act === 'cam_orbit') {
        el.onpointerdown = e => {
          this.ctrl.startIconCameraDrag(act, camId, e);
        };
      } else if (act === 'frame') {
        el.onclick = e => {
          e.stopPropagation();
          this.ctrl.frameCamera(true);
        };
      } else if (act === 'toggle_quad') {
        el.onclick = e => {
          e.stopPropagation();
          this.setLayout(this.renderer.layout === 'quad' ? camId : 'quad');
        };
      }
    });

    // Bind Floating Live Loop Cut HUD controls
    const hudOff = document.getElementById('hud-lc-off') as HTMLInputElement | null;
    if (hudOff) {
      hudOff.oninput = () => {
        this.ctrl.toolSettings.loopCutOffset = Number(hudOff.value) / 100;
        this.ctrl.reapplyLiveLastOp();
      };
    }
    const hudCuts = document.getElementById('hud-lc-cuts') as HTMLInputElement | null;
    if (hudCuts) {
      hudCuts.oninput = () => {
        this.ctrl.toolSettings.loopCutCuts = Number(hudCuts.value);
        this.ctrl.reapplyLiveLastOp();
      };
    }
    const hudSym = document.getElementById('hud-lc-sym') as HTMLInputElement | null;
    if (hudSym) {
      hudSym.onchange = () => {
        this.ctrl.toolSettings.loopCutSymmetric = hudSym.checked;
        this.ctrl.reapplyLiveLastOp();
      };
    }
    const hudDone = document.getElementById('hud-lc-done');
    if (hudDone) {
      hudDone.onclick = () => {
        this.ctrl.clearLiveLastOp();
        this.refreshUI();
      };
    }

    // Bind Right-Click Context Menu items
    if (this.ctxMenu) {
      const clickableItems = this.getContextMenuItems().filter((x): x is NonNullable<typeof x> => x !== null);
      this.overlayLayer.querySelectorAll('.c4d-ctx-item').forEach(btn => {
        (btn as HTMLElement).onclick = e => {
          e.stopPropagation();
          const idx = Number((btn as HTMLElement).dataset.ctxIdx);
          this.ctxMenu = null;
          clickableItems[idx]?.action();
          this.refreshUI();
        };
      });
    }

    if (this.hotkeyPrefix) {
      const opts = this.getHotkeyOptions(this.hotkeyPrefix);
      this.overlayLayer.querySelectorAll('.c4d-hotkey-row').forEach(r => {
        (r as HTMLElement).onclick = () => {
          const hk = (r as HTMLElement).dataset.hk;
          const m = opts.find(o => o.key === hk);
          this.hotkeyPrefix = null;
          m?.action();
          this.renderViewportOverlays();
        };
      });
    }

    const closeBtn = document.getElementById('close-shortcuts');
    if (closeBtn) {
      closeBtn.onclick = () => { this.showShortcutsModal = false; this.renderViewportOverlays(); };
    }
    const backdrop = document.getElementById('shortcuts-modal');
    if (backdrop) {
      backdrop.onclick = e => { if (e.target === backdrop) { this.showShortcutsModal = false; this.renderViewportOverlays(); } };
    }

    this.renderCommanderModal();
  }
}

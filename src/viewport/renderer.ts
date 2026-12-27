import {
  Mat4,
  Vec3,
  m4Identity,
  m4LookAt,
  m4Mul,
  m4NormalMat3,
  m4Ortho,
  m4Perspective,
  v3Add,
  v3Cross,
  v3Dist,
  v3Norm,
  v3Scale,
  v3Sub,
} from '../core/math';
import { ComponentMode, MeshRenderData, PolyMesh, UVSettings } from '../core/polymesh';
import { MaterialDef, getProceduralTextureCanvas, hexToRgb01 } from '../core/materials';
import { SceneManager, SceneNode } from '../core/scene';

export type ShadingMode = 'gouraud' | 'gouraud_lines' | 'constant' | 'hidden_line' | 'wireframe';
export type ViewLayout = 'persp' | 'top' | 'right' | 'front' | 'quad';
export type GizmoMode = 'move' | 'rotate' | 'scale' | 'none';
export type GizmoAxis = 'x' | 'y' | 'z' | 'xy' | 'xz' | 'yz' | 'free' | null;

export interface CameraState {
  id: 'persp' | 'top' | 'right' | 'front';
  label: string;
  ortho: boolean;
  target: Vec3;
  yaw: number;      // radians
  pitch: number;    // radians
  distance: number;
  fovDeg: number;
}

export interface ViewportPane {
  cam: CameraState;
  x: number; // CSS px from canvas left
  y: number; // CSS px from canvas top
  w: number;
  h: number;
  viewMat: Mat4;
  projMat: Mat4;
  viewProj: Mat4;
  eye: Vec3;
}

export interface OverlayState {
  mode: ComponentMode;
  gizmoMode: GizmoMode;
  gizmoPos: Vec3 | null;
  gizmoAxes: [Vec3, Vec3, Vec3]; // local or world basis
  hoverAxis: GizmoAxis;
  activeAxis: GizmoAxis;
  axisLocks: { x: boolean; y: boolean; z: boolean };
  hoverEdgePositions: Float32Array | null;
  hoverFacePositions: Float32Array | null;
  hoverPointPosition: Vec3 | null;
  loopCutSegments: Float32Array | null;
  splinePenPoints: Vec3[] | null;
  cameraPivotCross: Vec3 | null;
  axisEditMode: boolean;
}

const PBR_VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aUV;

uniform mat4 uModel;
uniform mat4 uViewProj;
uniform mat3 uNormalMat;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;

void main() {
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vNormal = normalize(uNormalMat * aNormal);
  vUV = aUV;
  gl_Position = uViewProj * wp;
}
`;

const PBR_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;

uniform vec3 uCamPos;
uniform vec3 uBaseColor;
uniform float uColorMix;
uniform float uRoughness;
uniform float uMetalness;
uniform float uSpecular;
uniform float uOpacity;
uniform vec3 uEmission;
uniform float uBumpStrength;
uniform int uUseColorTex;
uniform int uUseRoughTex;
uniform int uUseBumpTex;
uniform int uShadingMode; // 0=pbr/gouraud, 1=constant, 2=hidden_line
uniform float uXRay;

uniform sampler2D uColorTex;
uniform sampler2D uRoughTex;
uniform sampler2D uBumpTex;

out vec4 fragColor;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

// Screen-space derivative bump perturbation (works cleanly on arbitrary N-gons without precomputed tangents!)
vec3 perturbNormal(vec3 N, vec3 pos, vec2 uv, float strength) {
  float h0 = texture(uBumpTex, uv).r;
  vec2 dUVx = dFdx(uv);
  vec2 dUVy = dFdy(uv);
  vec3 dPx = dFdx(pos);
  vec3 dPy = dFdy(pos);
  float hX = texture(uBumpTex, uv + vec2(0.002, 0.0)).r - h0;
  float hY = texture(uBumpTex, uv + vec2(0.0, 0.002)).r - h0;
  vec3 r1 = cross(dPy, N);
  vec3 r2 = cross(N, dPx);
  float det = dot(dPx, r1);
  if (abs(det) < 1e-6) return N;
  vec3 surfGrad = sign(det) * (hX * r1 + hY * r2);
  return normalize(abs(det) * N - surfGrad * strength * 12.0);
}

vec3 studioEnv(vec3 R, float rough) {
  float up = clamp(R.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 ground = vec3(0.14, 0.15, 0.17);
  vec3 horizon = vec3(0.36, 0.39, 0.44);
  vec3 sky = vec3(0.68, 0.74, 0.82);
  vec3 env = mix(ground, horizon, smoothstep(0.0, 0.48, up));
  env = mix(env, sky, smoothstep(0.45, 0.95, up));
  // Soft studio overhead softbox highlight
  float softbox = smoothstep(0.55, 0.95, dot(R, normalize(vec3(0.4, 0.85, 0.35))));
  float softbox2 = smoothstep(0.65, 0.96, dot(R, normalize(vec3(-0.7, 0.45, -0.5))));
  float sharp = mix(1.0, 0.18, rough);
  env += vec3(0.9, 0.94, 1.0) * softbox * 0.75 * sharp;
  env += vec3(0.55, 0.72, 0.95) * softbox2 * 0.45 * sharp;
  return env;
}

void main() {
  vec3 albedo = uBaseColor;
  if (uUseColorTex == 1) {
    vec3 texC = texture(uColorTex, vUV).rgb;
    albedo = mix(uBaseColor, texC * uBaseColor, uColorMix);
  }

  float alpha = uOpacity * (uXRay > 0.5 ? 0.38 : 1.0);

  if (uShadingMode == 1) {
    fragColor = vec4(albedo + uEmission, alpha);
    return;
  }
  if (uShadingMode == 2) {
    fragColor = vec4(vec3(0.24, 0.25, 0.28), alpha);
    return;
  }

  vec3 N = normalize(gl_FrontFacing ? vNormal : -vNormal);
  if (uUseBumpTex == 1 && uBumpStrength > 0.001) {
    N = perturbNormal(N, vWorldPos, vUV, uBumpStrength);
  }

  vec3 V = normalize(uCamPos - vWorldPos);
  float rough = clamp(uRoughness * (uUseRoughTex == 1 ? texture(uRoughTex, vUV).r : 1.0), 0.05, 0.98);
  float metal = clamp(uMetalness, 0.0, 1.0);
  float NdotV = max(dot(N, V), 0.001);

  vec3 F0 = mix(vec3(0.04 * uSpecular * 2.0), albedo, metal);

  // 3-Point Cinema 4D Viewport Studio Lighting
  vec3 lightDirs[3];
  vec3 lightCols[3];
  lightDirs[0] = normalize(vec3(0.55, 0.82, 0.65));
  lightCols[0] = vec3(1.15, 1.13, 1.08);
  lightDirs[1] = normalize(vec3(-0.75, 0.35, 0.45));
  lightCols[1] = vec3(0.42, 0.48, 0.58);
  lightDirs[2] = normalize(vec3(-0.25, 0.55, -0.82));
  lightCols[2] = vec3(0.45, 0.50, 0.58);

  vec3 Lo = vec3(0.0);
  float a = rough * rough;
  float a2 = a * a;
  float k = ((rough + 1.0) * (rough + 1.0)) / 8.0;

  for (int i = 0; i < 3; i++) {
    vec3 L = lightDirs[i];
    vec3 H = normalize(V + L);
    float NdotL = max(dot(N, L), 0.0);
    float NdotH = max(dot(N, H), 0.0);
    float HdotV = max(dot(H, V), 0.0);

    // GGX Distribution
    float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159265 * denom * denom + 1e-5);
    // Smith Geometry
    float G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
    // Schlick Fresnel
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - HdotV, 5.0);

    vec3 spec = (D * G * F) / (4.0 * NdotV * NdotL + 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metal);
    Lo += (kD * albedo / 3.14159265 + spec) * lightCols[i] * NdotL;
  }

  // Ambient + Environment Reflection
  vec3 R = reflect(-V, N);
  vec3 envSpec = studioEnv(R, rough);
  vec3 envDiff = mix(vec3(0.18, 0.19, 0.22), vec3(0.42, 0.45, 0.50), N.y * 0.5 + 0.5);
  vec3 F_env = F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(1.0 - NdotV, 5.0);
  vec3 ambient = (1.0 - F_env) * (1.0 - metal) * albedo * envDiff + F_env * envSpec * (0.45 + 0.55 * metal);

  vec3 color = ambient + Lo + uEmission;
  // Subtle ACES-like filmic tone mapping
  color = color / (color + vec3(0.85)) * 1.15;
  color = pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
  fragColor = vec4(color, alpha);
}
`;

const FLAT_VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
uniform mat4 uMVP;
uniform float uPointSize;
void main() {
  gl_Position = uMVP * vec4(aPos, 1.0);
  gl_PointSize = uPointSize;
}
`;

const FLAT_FS = `#version 300 es
precision highp float;
uniform vec4 uColor;
out vec4 fragColor;
void main() {
  fragColor = uColor;
}
`;

const GRID_VS = `#version 300 es
precision highp float;
layout(location=0) in vec3 aPos;
layout(location=1) in vec4 aCol;
uniform mat4 uViewProj;
out vec4 vCol;
out vec3 vPos;
void main() {
  vCol = aCol;
  vPos = aPos;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}
`;

const GRID_FS = `#version 300 es
precision highp float;
in vec4 vCol;
in vec3 vPos;
out vec4 fragColor;
void main() {
  float dist = length(vPos.xz);
  float fade = clamp(1.0 - dist / 24.0, 0.0, 1.0);
  fragColor = vec4(vCol.rgb, vCol.a * fade * fade);
}
`;

interface GPUMeshCache {
  version: number;
  phongKey: string;
  uvKey: string;
  renderData: MeshRenderData;
  vboPos: WebGLBuffer;
  vboNorm: WebGLBuffer;
  vboUV: WebGLBuffer;
  vboWire: WebGLBuffer;
  vboSelFace: WebGLBuffer;
  vboSelEdge: WebGLBuffer;
  vboPoints: WebGLBuffer;
  vboSelPoints: WebGLBuffer;
}

interface GPUTexEntry {
  versionKey: string;
  tex: WebGLTexture;
}

export class ViewportRenderer {
  canvas: HTMLCanvasElement;
  gl: WebGL2RenderingContext;

  shading: ShadingMode = 'gouraud_lines';
  xRay = false;
  showGrid = true;
  layout: ViewLayout = 'persp';

  cameras: Record<'persp' | 'top' | 'right' | 'front', CameraState> = {
    persp: { id: 'persp', label: 'Perspective', ortho: false, target: [0, 0.8, 0], yaw: 0.72, pitch: 0.46, distance: 7.2, fovDeg: 38 },
    top:   { id: 'top',   label: 'Top',         ortho: true,  target: [0, 0, 0],   yaw: 0,    pitch: 1.565, distance: 10,  fovDeg: 38 },
    right: { id: 'right', label: 'Right',       ortho: true,  target: [0, 0.8, 0], yaw: Math.PI / 2, pitch: 0, distance: 10, fovDeg: 38 },
    front: { id: 'front', label: 'Front',       ortho: true,  target: [0, 0.8, 0], yaw: 0,    pitch: 0,     distance: 10,  fovDeg: 38 },
  };

  activePanes: ViewportPane[] = [];

  private pbrProg!: WebGLProgram;
  private flatProg!: WebGLProgram;
  private gridProg!: WebGLProgram;
  private pbrLocs!: Record<string, WebGLUniformLocation | null>;
  private flatLocs!: Record<string, WebGLUniformLocation | null>;
  private gridLocs!: Record<string, WebGLUniformLocation | null>;

  private gridVboPos!: WebGLBuffer;
  private gridVboCol!: WebGLBuffer;
  private gridVertCount = 0;

  private dynVbo!: WebGLBuffer;
  private meshCache = new Map<string, GPUMeshCache>();
  private texCache = new Map<string, GPUTexEntry>();
  private loadingImages = new Set<string>();

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error('WebGL2 wird von diesem Browser nicht unterstützt.');
    this.gl = gl;
    this.initShaders();
    this.initGrid();
    this.dynVbo = gl.createBuffer()!;
  }

  private compile(type: number, src: string): WebGLShader {
    const gl = this.gl;
    const s = gl.createShader(type)!;
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(s) || 'Shader compile error');
    }
    return s;
  }

  private link(vs: string, fs: string): WebGLProgram {
    const gl = this.gl;
    const p = gl.createProgram()!;
    gl.attachShader(p, this.compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, this.compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(p) || 'Program link error');
    }
    return p;
  }

  private initShaders(): void {
    const gl = this.gl;
    this.pbrProg = this.link(PBR_VS, PBR_FS);
    this.flatProg = this.link(FLAT_VS, FLAT_FS);
    this.gridProg = this.link(GRID_VS, GRID_FS);

    this.pbrLocs = {};
    for (const u of [
      'uModel', 'uViewProj', 'uNormalMat', 'uCamPos', 'uBaseColor', 'uColorMix',
      'uRoughness', 'uMetalness', 'uSpecular', 'uOpacity', 'uEmission', 'uBumpStrength',
      'uUseColorTex', 'uUseRoughTex', 'uUseBumpTex', 'uShadingMode', 'uXRay',
      'uColorTex', 'uRoughTex', 'uBumpTex',
    ]) {
      this.pbrLocs[u] = gl.getUniformLocation(this.pbrProg, u);
    }
    this.flatLocs = {
      uMVP: gl.getUniformLocation(this.flatProg, 'uMVP'),
      uPointSize: gl.getUniformLocation(this.flatProg, 'uPointSize'),
      uColor: gl.getUniformLocation(this.flatProg, 'uColor'),
    };
    this.gridLocs = {
      uViewProj: gl.getUniformLocation(this.gridProg, 'uViewProj'),
    };
  }

  private initGrid(): void {
    const gl = this.gl;
    const pos: number[] = [];
    const col: number[] = [];
    const extent = 20;
    const pushLine = (x1: number, y1: number, z1: number, x2: number, y2: number, z2: number, r: number, g: number, b: number, a: number) => {
      pos.push(x1, y1, z1, x2, y2, z2);
      col.push(r, g, b, a, r, g, b, a);
    };

    for (let i = -extent; i <= extent; i++) {
      if (i === 0) continue;
      const major = i % 5 === 0;
      const c = major ? 0.44 : 0.34;
      const a = major ? 0.55 : 0.30;
      pushLine(i, 0, -extent, i, 0, extent, c, c, c + 0.02, a);
      pushLine(-extent, 0, i, extent, 0, i, c, c, c + 0.02, a);
    }
    // Cinema 4D Axis Colors on Workplane: X = Red, Z = Blue
    pushLine(-extent, 0.001, 0, extent, 0.001, 0, 0.85, 0.28, 0.28, 0.85);
    pushLine(0, 0.001, -extent, 0, 0.001, extent, 0.28, 0.52, 0.90, 0.85);

    this.gridVertCount = pos.length / 3;
    this.gridVboPos = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gridVboPos);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(pos), gl.STATIC_DRAW);

    this.gridVboCol = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gridVboCol);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(col), gl.STATIC_DRAW);
  }

  resize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  computeCameraEye(cam: CameraState): Vec3 {
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const sy = Math.sin(cam.yaw), cy = Math.cos(cam.yaw);
    return [
      cam.target[0] + cam.distance * cp * sy,
      cam.target[1] + cam.distance * sp,
      cam.target[2] + cam.distance * cp * cy,
    ];
  }

  private buildPanes(): ViewportPane[] {
    const rect = this.canvas.getBoundingClientRect();
    const W = Math.max(1, rect.width);
    const H = Math.max(1, rect.height);

    const makePane = (cam: CameraState, x: number, y: number, w: number, h: number): ViewportPane => {
      const eye = this.computeCameraEye(cam);
      const up: Vec3 = cam.id === 'top' ? [0, 0, -1] : [0, 1, 0];
      const viewMat = m4LookAt(eye, cam.target, up);
      const aspect = Math.max(0.1, w / Math.max(1, h));
      let projMat: Mat4;
      if (cam.ortho) {
        const halfH = cam.distance * 0.42;
        const halfW = halfH * aspect;
        projMat = m4Ortho(-halfW, halfW, -halfH, halfH, -200, 200);
      } else {
        projMat = m4Perspective((cam.fovDeg * Math.PI) / 180, aspect, 0.05, 500);
      }
      return { cam, x, y, w, h, viewMat, projMat, viewProj: m4Mul(projMat, viewMat), eye };
    };

    if (this.layout === 'quad') {
      const hw = Math.floor(W / 2), hh = Math.floor(H / 2);
      return [
        makePane(this.cameras.persp, 0, 0, hw, hh),
        makePane(this.cameras.top, hw, 0, W - hw, hh),
        makePane(this.cameras.right, 0, hh, hw, H - hh),
        makePane(this.cameras.front, hw, hh, W - hw, H - hh),
      ];
    }
    return [makePane(this.cameras[this.layout], 0, 0, W, H)];
  }

  getPaneAt(localX: number, localY: number): ViewportPane | null {
    for (const p of this.activePanes) {
      if (localX >= p.x && localX <= p.x + p.w && localY >= p.y && localY <= p.y + p.h) return p;
    }
    return this.activePanes[0] ?? null;
  }

  getOrBuildMeshGPU(cacheId: string, mesh: PolyMesh, phongAngle: number, uv: UVSettings): GPUMeshCache {
    const gl = this.gl;
    const phongKey = String(Math.round(phongAngle * 10));
    const uvKey = `${uv.projection}_${uv.tileU}_${uv.tileV}_${uv.offsetU}_${uv.offsetV}`;
    let entry = this.meshCache.get(cacheId);
    if (entry && entry.version === mesh.version && entry.phongKey === phongKey && entry.uvKey === uvKey) {
      return entry;
    }

    const rd = mesh.buildRenderData(phongAngle, uv);
    if (!entry) {
      entry = {
        version: -1,
        phongKey: '',
        uvKey: '',
        renderData: rd,
        vboPos: gl.createBuffer()!,
        vboNorm: gl.createBuffer()!,
        vboUV: gl.createBuffer()!,
        vboWire: gl.createBuffer()!,
        vboSelFace: gl.createBuffer()!,
        vboSelEdge: gl.createBuffer()!,
        vboPoints: gl.createBuffer()!,
        vboSelPoints: gl.createBuffer()!,
      };
      this.meshCache.set(cacheId, entry);
    }
    entry.version = mesh.version;
    entry.phongKey = phongKey;
    entry.uvKey = uvKey;
    entry.renderData = rd;

    const upload = (buf: WebGLBuffer, data: Float32Array) => {
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    };
    upload(entry.vboPos, rd.positions);
    upload(entry.vboNorm, rd.normals);
    upload(entry.vboUV, rd.uvs);
    upload(entry.vboWire, rd.wirePositions);
    upload(entry.vboSelFace, rd.selFacePositions);
    upload(entry.vboSelEdge, rd.selEdgePositions);
    upload(entry.vboPoints, rd.pointPositions);
    upload(entry.vboSelPoints, rd.selPointPositions);
    return entry;
  }

  private getOrUploadTexture(key: string, source: HTMLCanvasElement | string | null, onLoaded?: () => void): WebGLTexture | null {
    if (!source) return null;
    const gl = this.gl;
    const cached = this.texCache.get(key);
    if (cached) return cached.tex;

    if (source instanceof HTMLCanvasElement) {
      const tex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      this.texCache.set(key, { versionKey: key, tex });
      return tex;
    }

    // Data URL image load
    if (!this.loadingImages.has(key)) {
      this.loadingImages.add(key);
      const img = new Image();
      img.onload = () => {
        const tex = gl.createTexture()!;
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        gl.generateMipmap(gl.TEXTURE_2D);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        this.texCache.set(key, { versionKey: key, tex });
        this.loadingImages.delete(key);
        onLoaded?.();
      };
      img.src = source;
    }
    return null;
  }

  private drawFlat(mode: number, data: Float32Array, mvp: Mat4, color: [number, number, number, number], pointSize = 5): void {
    if (data.length === 0) return;
    const gl = this.gl;
    gl.useProgram(this.flatProg);
    gl.uniformMatrix4fv(this.flatLocs.uMVP, false, mvp);
    gl.uniform4fv(this.flatLocs.uColor, color);
    gl.uniform1f(this.flatLocs.uPointSize, pointSize);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dynVbo);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STREAM_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.disableVertexAttribArray(1);
    gl.disableVertexAttribArray(2);
    gl.drawArrays(mode, 0, data.length / 3);
  }

  private drawFlatVbo(mode: number, vbo: WebGLBuffer, count: number, mvp: Mat4, color: [number, number, number, number], pointSize = 5): void {
    if (count === 0) return;
    const gl = this.gl;
    gl.useProgram(this.flatProg);
    gl.uniformMatrix4fv(this.flatLocs.uMVP, false, mvp);
    gl.uniform4fv(this.flatLocs.uColor, color);
    gl.uniform1f(this.flatLocs.uPointSize, pointSize);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.disableVertexAttribArray(1);
    gl.disableVertexAttribArray(2);
    gl.drawArrays(mode, 0, count);
  }

  render(scene: SceneManager, overlay: OverlayState, requestRedraw?: () => void): void {
    this.resize();
    const gl = this.gl;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const fullH = this.canvas.height;
    this.activePanes = this.buildPanes();

    gl.enable(gl.SCISSOR_TEST);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    const activeNode = scene.getActiveNode();

    for (const pane of this.activePanes) {
      const sx = Math.round(pane.x * dpr);
      const sy = Math.round(fullH - (pane.y + pane.h) * dpr);
      const sw = Math.max(1, Math.round(pane.w * dpr));
      const sh = Math.max(1, Math.round(pane.h * dpr));
      gl.viewport(sx, sy, sw, sh);
      gl.scissor(sx, sy, sw, sh);

      // Classic Cinema 4D viewport neutral studio background
      gl.clearColor(0.225, 0.238, 0.262, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      // 1. Workplane Grid
      if (this.showGrid) {
        gl.useProgram(this.gridProg);
        gl.uniformMatrix4fv(this.gridLocs.uViewProj, false, pane.viewProj);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.gridVboPos);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.gridVboCol);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
        gl.disableVertexAttribArray(2);
        gl.drawArrays(gl.LINES, 0, this.gridVertCount);
      }

      // 2. Render all visible Scene Nodes
      for (const node of scene.nodes.values()) {
        if (!scene.isVisibleInEditor(node)) continue;
        const consumed = scene.isConsumedByGenerator(node);
        const isSelected = scene.selectedNodeIds.has(node.id);

        // Spline Rendering (standalone OR visible when selected inside NURBS!)
        if (node.kind === 'spline') {
          const sp = scene.getEvaluatedSpline(node);
          if (sp && sp.sampledPts.length >= 2) {
            const wm = scene.getWorldMatrix(node);
            const mvp = m4Mul(pane.viewProj, wm);
            const lineData: number[] = [];
            const segs = sp.closed ? sp.sampledPts.length : sp.sampledPts.length - 1;
            for (let i = 0; i < segs; i++) {
              const a = sp.sampledPts[i];
              const b = sp.sampledPts[(i + 1) % sp.sampledPts.length];
              lineData.push(a[0], a[1], a[2], b[0], b[1], b[2]);
            }
            const col: [number, number, number, number] = isSelected
              ? [1.0, 0.72, 0.22, 1.0]
              : consumed
                ? [0.28, 0.82, 0.96, 0.55]
                : [0.68, 0.88, 1.0, 0.95];
            gl.disable(gl.DEPTH_TEST);
            this.drawFlat(gl.LINES, new Float32Array(lineData), mvp, col);

            // Control points for editable custom splines (or selected splines in Point mode)
            if (isSelected && node.splineData) {
              const ctrlPts = node.splineData.params.preset === 'custom'
                ? node.splineData.customPoints
                : sp.controlPts.map((pos, i) => ({ id: i + 1, pos }));
              const unsel: number[] = [];
              const sel: number[] = [];
              for (const cp of ctrlPts) {
                if (node.selectedSplinePts?.has(cp.id)) sel.push(...cp.pos);
                else unsel.push(...cp.pos);
              }
              if (unsel.length > 0) this.drawFlat(gl.POINTS, new Float32Array(unsel), mvp, [0.35, 0.82, 1.0, 1.0], 6.0);
              if (sel.length > 0) this.drawFlat(gl.POINTS, new Float32Array(sel), mvp, [1.0, 0.65, 0.12, 1.0], 9.0);
            }
            gl.enable(gl.DEPTH_TEST);
          }
          continue;
        }

        // If node is inside an enabled Generator (SDS/Symmetry/Boole), skip solid pass — render editable cage/ghost if selected!
        if (consumed) {
          if (isSelected) {
            const cMesh = scene.getEvaluatedMesh(node);
            if (cMesh) {
              const wm = scene.getWorldMatrix(node);
              const mvp = m4Mul(pane.viewProj, wm);
              const gpu = this.getOrBuildMeshGPU(`${node.id}_ghost`, cMesh, 0, { projection: 'uvw', tileU: 1, tileV: 1, offsetU: 0, offsetV: 0 });
              this.drawFlatVbo(gl.LINES, gpu.vboWire, gpu.renderData.wirePositions.length / 3, mvp, [0.22, 0.78, 0.96, 0.78]);
              if (node.kind === 'poly') this.renderComponentSelections(gpu, mvp, overlay.mode);
            }
          }
          continue;
        }

        const mesh = scene.getEvaluatedMesh(node);
        if (!mesh || mesh.faces.length === 0) continue;

        const wm = scene.getWorldMatrix(node);
        const mvp = m4Mul(pane.viewProj, wm);
        const normalMat = m4NormalMat3(wm);
        const tags = scene.getEffectiveMaterialTags(node);
        const baseUV: UVSettings = tags[0]?.uv ?? { projection: 'uvw', tileU: 1, tileV: 1, offsetU: 0, offsetV: 0 };
        const phongAngle = node.phongEnabled ? node.phongAngle : 0;
        const gpu = this.getOrBuildMeshGPU(node.id, mesh, phongAngle, baseUV);

        // Solid Pass
        if (this.shading !== 'wireframe') {
          gl.enable(gl.POLYGON_OFFSET_FILL);
          gl.polygonOffset(1.0, 1.0);
          gl.useProgram(this.pbrProg);
          gl.uniformMatrix4fv(this.pbrLocs.uModel, false, wm);
          gl.uniformMatrix4fv(this.pbrLocs.uViewProj, false, pane.viewProj);
          gl.uniformMatrix3fv(this.pbrLocs.uNormalMat, false, normalMat);
          gl.uniform3fv(this.pbrLocs.uCamPos, pane.eye);
          gl.uniform1i(
            this.pbrLocs.uShadingMode,
            this.shading === 'constant' ? 1 : this.shading === 'hidden_line' ? 2 : 0
          );
          gl.uniform1f(this.pbrLocs.uXRay, this.xRay ? 1.0 : 0.0);

          gl.bindBuffer(gl.ARRAY_BUFFER, gpu.vboPos);
          gl.enableVertexAttribArray(0);
          gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
          gl.bindBuffer(gl.ARRAY_BUFFER, gpu.vboNorm);
          gl.enableVertexAttribArray(1);
          gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
          gl.bindBuffer(gl.ARRAY_BUFFER, gpu.vboUV);
          gl.enableVertexAttribArray(2);
          gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);

          for (const grp of gpu.renderData.groups) {
            const tag = tags.find(t => t.matIndex === grp.matIndex) ?? tags.find(t => t.matIndex === 0);
            const mat: MaterialDef | undefined = scene.getMaterial(tag?.materialId) ?? scene.materials[0];
            this.bindMaterialUniforms(mat, requestRedraw);
            gl.drawArrays(gl.TRIANGLES, grp.startIndex, grp.count);
          }
          gl.disable(gl.POLYGON_OFFSET_FILL);
        }

        // Wireframe / Gouraud Lines Overlay
        const showLines =
          this.shading === 'gouraud_lines' ||
          this.shading === 'wireframe' ||
          this.shading === 'hidden_line' ||
          (isSelected && overlay.mode !== 'model');

        if (showLines) {
          const lineColor: [number, number, number, number] =
            this.shading === 'wireframe'
              ? (isSelected ? [0.95, 0.72, 0.30, 0.95] : [0.58, 0.65, 0.76, 0.75])
              : isSelected
                ? (overlay.mode === 'model' ? [0.96, 0.66, 0.22, 0.65] : [0.22, 0.56, 0.95, 0.72])
                : [0.08, 0.10, 0.13, 0.45];
          this.drawFlatVbo(gl.LINES, gpu.vboWire, gpu.renderData.wirePositions.length / 3, mvp, lineColor);
        }

        // If SDS generator has Show Cage enabled & is selected, show child control cage!
        if (node.kind === 'sds' && node.sdsShowCage && isSelected && node.childrenIds[0]) {
          const child = scene.nodes.get(node.childrenIds[0]);
          const childMesh = child ? scene.getEvaluatedMesh(child) : null;
          if (child && childMesh) {
            const cGpu = this.getOrBuildMeshGPU(`${child.id}_cage`, childMesh, 0, baseUV);
            const cMvp = m4Mul(pane.viewProj, scene.getWorldMatrix(child));
            this.drawFlatVbo(gl.LINES, cGpu.vboWire, cGpu.renderData.wirePositions.length / 3, cMvp, [0.24, 0.80, 0.98, 0.55]);
          }
        }

        // Component mode highlights on active editable mesh
        if (isSelected && node.kind === 'poly' && overlay.mode !== 'model') {
          this.renderComponentSelections(gpu, mvp, overlay.mode);
        }
      }

      // 3. Hover Highlights & Loop Cut Preview on active node
      if (activeNode) {
        const wm = scene.getWorldMatrix(activeNode);
        const mvp = m4Mul(pane.viewProj, wm);
        if (overlay.hoverFacePositions && overlay.hoverFacePositions.length > 0) {
          this.drawFlat(gl.TRIANGLES, overlay.hoverFacePositions, mvp, [0.98, 0.98, 1.0, 0.24]);
        }
        if (overlay.hoverEdgePositions && overlay.hoverEdgePositions.length > 0) {
          gl.disable(gl.DEPTH_TEST);
          this.drawFlat(gl.LINES, overlay.hoverEdgePositions, mvp, [0.35, 0.85, 1.0, 0.95]);
          gl.enable(gl.DEPTH_TEST);
        }
        if (overlay.hoverPointPosition) {
          gl.disable(gl.DEPTH_TEST);
          this.drawFlat(gl.POINTS, new Float32Array(overlay.hoverPointPosition), mvp, [0.35, 0.88, 1.0, 1.0], 9.0);
          gl.enable(gl.DEPTH_TEST);
        }
        if (overlay.loopCutSegments && overlay.loopCutSegments.length > 0) {
          gl.disable(gl.DEPTH_TEST);
          this.drawFlat(gl.LINES, overlay.loopCutSegments, mvp, [0.15, 0.95, 0.88, 1.0]);
          gl.enable(gl.DEPTH_TEST);
        }
      }

      // 3b. Live Spline Pen Preview (world space)
      if (overlay.splinePenPoints && overlay.splinePenPoints.length > 0) {
        const pts = overlay.splinePenPoints;
        const ptFlat = new Float32Array(pts.length * 3);
        for (let i = 0; i < pts.length; i++) {
          ptFlat[i * 3] = pts[i][0]; ptFlat[i * 3 + 1] = pts[i][1]; ptFlat[i * 3 + 2] = pts[i][2];
        }
        gl.disable(gl.DEPTH_TEST);
        if (pts.length >= 2) {
          const segs: number[] = [];
          for (let i = 0; i < pts.length - 1; i++) segs.push(...pts[i], ...pts[i + 1]);
          this.drawFlat(gl.LINES, new Float32Array(segs), pane.viewProj, [0.22, 0.92, 0.98, 1.0]);
        }
        this.drawFlat(gl.POINTS, ptFlat, pane.viewProj, [1.0, 0.72, 0.16, 1.0], 8.0);
        gl.enable(gl.DEPTH_TEST);
      }

      // 3c. Cinema 4D Yellow Cross (+) at 3D Camera Orbit/Zoom Cursor Pivot!
      if (overlay.cameraPivotCross) {
        const p = overlay.cameraPivotCross;
        const s = this.getGizmoWorldScale(pane, p) * 0.22;
        const cross = new Float32Array([
          p[0] - s, p[1], p[2], p[0] + s, p[1], p[2],
          p[0], p[1] - s, p[2], p[0], p[1] + s, p[2],
          p[0], p[1], p[2] - s, p[0], p[1], p[2] + s,
        ]);
        gl.disable(gl.DEPTH_TEST);
        this.drawFlat(gl.LINES, cross, pane.viewProj, [1.0, 0.88, 0.12, 1.0]);
        gl.enable(gl.DEPTH_TEST);
      }

      // 4. Cinema 4D 3D Transform Gizmo (drawn cleanly over scene!)
      if (overlay.gizmoPos && overlay.gizmoMode !== 'none') {
        this.renderGizmo(pane, overlay);
      }
    }

    gl.disable(gl.SCISSOR_TEST);
  }

  private renderComponentSelections(gpu: GPUMeshCache, mvp: Mat4, mode: ComponentMode): void {
    const gl = this.gl;
    if (mode === 'polygon' && gpu.renderData.selFacePositions.length > 0) {
      this.drawFlatVbo(
        gl.TRIANGLES,
        gpu.vboSelFace,
        gpu.renderData.selFacePositions.length / 3,
        mvp,
        [1.0, 0.58, 0.14, 0.45]
      );
    }
    if (mode === 'edge' && gpu.renderData.selEdgePositions.length > 0) {
      gl.disable(gl.DEPTH_TEST);
      this.drawFlatVbo(
        gl.LINES,
        gpu.vboSelEdge,
        gpu.renderData.selEdgePositions.length / 3,
        mvp,
        [1.0, 0.62, 0.14, 1.0]
      );
      gl.enable(gl.DEPTH_TEST);
    }
    if (mode === 'point') {
      this.drawFlatVbo(
        gl.POINTS,
        gpu.vboPoints,
        gpu.renderData.pointPositions.length / 3,
        mvp,
        [0.32, 0.68, 0.98, 0.95],
        5.0
      );
      if (gpu.renderData.selPointPositions.length > 0) {
        gl.disable(gl.DEPTH_TEST);
        this.drawFlatVbo(
          gl.POINTS,
          gpu.vboSelPoints,
          gpu.renderData.selPointPositions.length / 3,
          mvp,
          [1.0, 0.65, 0.12, 1.0],
          8.0
        );
        gl.enable(gl.DEPTH_TEST);
      }
    }
  }

  private bindMaterialUniforms(mat: MaterialDef | undefined, requestRedraw?: () => void): void {
    const gl = this.gl;
    const baseColor = mat ? hexToRgb01(mat.color) : [0.68, 0.71, 0.75];
    const emColor = mat ? hexToRgb01(mat.emissionColor) : [0, 0, 0];
    const emStr = mat ? mat.emissionStrength : 0;

    gl.uniform3fv(this.pbrLocs.uBaseColor, baseColor);
    gl.uniform1f(this.pbrLocs.uColorMix, mat ? mat.colorMix : 1);
    gl.uniform1f(this.pbrLocs.uRoughness, mat ? mat.roughness : 0.48);
    gl.uniform1f(this.pbrLocs.uMetalness, mat ? mat.metalness : 0.05);
    gl.uniform1f(this.pbrLocs.uSpecular, mat ? mat.specular : 0.5);
    gl.uniform1f(this.pbrLocs.uOpacity, mat ? mat.opacity : 1.0);
    gl.uniform3fv(this.pbrLocs.uEmission, [emColor[0] * emStr, emColor[1] * emStr, emColor[2] * emStr]);
    gl.uniform1f(this.pbrLocs.uBumpStrength, mat ? mat.bumpStrength : 0);

    // Albedo texture: uploaded image OR procedural texture
    let colorTex: WebGLTexture | null = null;
    if (mat?.colorTexDataUrl) {
      colorTex = this.getOrUploadTexture(`img_${mat.id}_col_${mat.colorTexDataUrl.length}`, mat.colorTexDataUrl, requestRedraw);
    } else if (mat && mat.procedural !== 'none') {
      colorTex = this.getOrUploadTexture(`proc_${mat.procedural}`, getProceduralTextureCanvas(mat.procedural));
    }
    if (colorTex) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, colorTex);
      gl.uniform1i(this.pbrLocs.uColorTex, 0);
      gl.uniform1i(this.pbrLocs.uUseColorTex, 1);
    } else {
      gl.uniform1i(this.pbrLocs.uUseColorTex, 0);
    }

    // Roughness texture
    const roughTex = mat?.roughnessTexDataUrl
      ? this.getOrUploadTexture(`img_${mat.id}_rgh_${mat.roughnessTexDataUrl.length}`, mat.roughnessTexDataUrl, requestRedraw)
      : null;
    if (roughTex) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, roughTex);
      gl.uniform1i(this.pbrLocs.uRoughTex, 1);
      gl.uniform1i(this.pbrLocs.uUseRoughTex, 1);
    } else {
      gl.uniform1i(this.pbrLocs.uUseRoughTex, 0);
    }

    // Bump texture (uploaded or auto-derived from procedural for brushed metal / carbon / concrete / hex!)
    let bumpTex: WebGLTexture | null = null;
    if (mat?.bumpTexDataUrl) {
      bumpTex = this.getOrUploadTexture(`img_${mat.id}_bmp_${mat.bumpTexDataUrl.length}`, mat.bumpTexDataUrl, requestRedraw);
    } else if (mat && (mat.procedural === 'brushed_metal' || mat.procedural === 'carbon' || mat.procedural === 'concrete' || mat.procedural === 'hex_tech') && mat.bumpStrength > 0.01) {
      bumpTex = this.getOrUploadTexture(`proc_${mat.procedural}`, getProceduralTextureCanvas(mat.procedural));
    }
    if (bumpTex) {
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, bumpTex);
      gl.uniform1i(this.pbrLocs.uBumpTex, 2);
      gl.uniform1i(this.pbrLocs.uUseBumpTex, 1);
    } else {
      gl.uniform1i(this.pbrLocs.uUseBumpTex, 0);
    }
  }

  /** Compute constant screen-size world scale for the 3D gizmo */
  getGizmoWorldScale(pane: ViewportPane, origin: Vec3): number {
    if (pane.cam.ortho) return pane.cam.distance * 0.14;
    return Math.max(0.25, v3Dist(pane.eye, origin) * 0.16);
  }

  private renderGizmo(pane: ViewportPane, overlay: OverlayState): void {
    const gl = this.gl;
    const origin = overlay.gizmoPos!;
    const s = this.getGizmoWorldScale(pane, origin);
    const [axX, axY, axZ] = overlay.gizmoAxes;

    gl.disable(gl.DEPTH_TEST);

    const colFor = (axis: GizmoAxis, base: [number, number, number, number]): [number, number, number, number] => {
      if (overlay.activeAxis === axis || overlay.hoverAxis === axis) return [1.0, 0.88, 0.25, 1.0];
      return base;
    };

    const red: [number, number, number, number] = [0.96, 0.26, 0.26, 1.0];
    const green: [number, number, number, number] = [0.28, 0.86, 0.36, 1.0];
    const blue: [number, number, number, number] = [0.24, 0.56, 0.98, 1.0];

    const axesInfo: { id: GizmoAxis; dir: Vec3; col: [number, number, number, number] }[] = [
      { id: 'x', dir: axX, col: red },
      { id: 'y', dir: axY, col: green },
      { id: 'z', dir: axZ, col: blue },
    ];

    if (overlay.gizmoMode === 'move' || overlay.gizmoMode === 'scale') {
      // Axis shafts + tip cones/cubes
      for (const a of axesInfo) {
        const end = v3Add(origin, v3Scale(a.dir, s));
        const col = colFor(a.id, a.col);
        this.drawFlat(gl.LINES, new Float32Array([...origin, ...end]), pane.viewProj, col);

        // Tip arrowhead (Move) or box (Scale)
        const perp1 = v3Norm(v3Cross(a.dir, Math.abs(a.dir[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
        const perp2 = v3Cross(a.dir, perp1);
        const r = s * 0.065;
        const tipTris: number[] = [];
        if (overlay.gizmoMode === 'move') {
          const baseC = v3Add(origin, v3Scale(a.dir, s * 0.82));
          const tip = v3Add(origin, v3Scale(a.dir, s * 1.06));
          const segs = 10;
          for (let i = 0; i < segs; i++) {
            const a0 = (i / segs) * Math.PI * 2;
            const a1 = ((i + 1) / segs) * Math.PI * 2;
            const p0 = v3Add(baseC, v3Add(v3Scale(perp1, Math.cos(a0) * r), v3Scale(perp2, Math.sin(a0) * r)));
            const p1 = v3Add(baseC, v3Add(v3Scale(perp1, Math.cos(a1) * r), v3Scale(perp2, Math.sin(a1) * r)));
            tipTris.push(...p0, ...p1, ...tip);
          }
        } else {
          // Cube handle at tip for Scale (T)
          const c = end;
          const b = s * 0.065;
          const u = v3Scale(perp1, b), v = v3Scale(perp2, b), w = v3Scale(a.dir, b);
          const corners = [
            v3Add(c, v3Add(v3Add(v3Scale(u, -1), v3Scale(v, -1)), v3Scale(w, -1))),
            v3Add(c, v3Add(v3Add(u, v3Scale(v, -1)), v3Scale(w, -1))),
            v3Add(c, v3Add(v3Add(u, v), v3Scale(w, -1))),
            v3Add(c, v3Add(v3Add(v3Scale(u, -1), v), v3Scale(w, -1))),
            v3Add(c, v3Add(v3Add(v3Scale(u, -1), v3Scale(v, -1)), w)),
            v3Add(c, v3Add(v3Add(u, v3Scale(v, -1)), w)),
            v3Add(c, v3Add(v3Add(u, v), w)),
            v3Add(c, v3Add(v3Add(v3Scale(u, -1), v), w)),
          ];
          const quads = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[3,0,4,7]];
          for (const [q0,q1,q2,q3] of quads) {
            tipTris.push(...corners[q0], ...corners[q1], ...corners[q2], ...corners[q0], ...corners[q2], ...corners[q3]);
          }
        }
        this.drawFlat(gl.TRIANGLES, new Float32Array(tipTris), pane.viewProj, col);
      }

      // Planar handles (C4D classic colored triangles between axes!)
      const pSize = s * 0.28;
      const planes: { id: GizmoAxis; d1: Vec3; d2: Vec3; col: [number, number, number, number] }[] = [
        { id: 'xy', d1: axX, d2: axY, col: [0.24, 0.56, 0.98, 0.35] },
        { id: 'xz', d1: axX, d2: axZ, col: [0.28, 0.86, 0.36, 0.35] },
        { id: 'yz', d1: axY, d2: axZ, col: [0.96, 0.26, 0.26, 0.35] },
      ];
      for (const pl of planes) {
        const p1 = v3Add(origin, v3Scale(pl.d1, pSize));
        const p2 = v3Add(origin, v3Scale(pl.d2, pSize));
        const p3 = v3Add(p1, v3Scale(pl.d2, pSize));
        const c = overlay.hoverAxis === pl.id || overlay.activeAxis === pl.id
          ? ([1.0, 0.88, 0.25, 0.65] as [number, number, number, number])
          : pl.col;
        this.drawFlat(gl.TRIANGLES, new Float32Array([...origin, ...p1, ...p3, ...origin, ...p3, ...p2]), pane.viewProj, c);
        this.drawFlat(gl.LINES, new Float32Array([...p1, ...p3, ...p2, ...p3]), pane.viewProj, [c[0], c[1], c[2], 0.95]);
      }
    } else if (overlay.gizmoMode === 'rotate') {
      // 3 Rotation Rings (X, Y, Z)
      const rings: { id: GizmoAxis; u: Vec3; v: Vec3; col: [number, number, number, number] }[] = [
        { id: 'x', u: axY, v: axZ, col: red },
        { id: 'y', u: axX, v: axZ, col: green },
        { id: 'z', u: axX, v: axY, col: blue },
      ];
      const segs = 48;
      for (const rg of rings) {
        const pts: number[] = [];
        for (let i = 0; i < segs; i++) {
          const a0 = (i / segs) * Math.PI * 2;
          const a1 = ((i + 1) / segs) * Math.PI * 2;
          const p0 = v3Add(origin, v3Add(v3Scale(rg.u, Math.cos(a0) * s), v3Scale(rg.v, Math.sin(a0) * s)));
          const p1 = v3Add(origin, v3Add(v3Scale(rg.u, Math.cos(a1) * s), v3Scale(rg.v, Math.sin(a1) * s)));
          pts.push(...p0, ...p1);
        }
        this.drawFlat(gl.LINES, new Float32Array(pts), pane.viewProj, colFor(rg.id, rg.col));
      }
    }

    // Center Pivot Dot (highlighted yellow in Axis Modification Mode L!)
    this.drawFlat(
      gl.POINTS,
      new Float32Array(origin),
      pane.viewProj,
      overlay.axisEditMode ? [1.0, 0.85, 0.15, 1.0] : [0.95, 0.95, 0.98, 1.0],
      overlay.axisEditMode ? 10.0 : 6.0
    );

    gl.enable(gl.DEPTH_TEST);
  }
}

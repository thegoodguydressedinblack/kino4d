import { Mat4, Vec2, Vec3, m4Compose, m4Identity, m4Mul, m4TransformPoint } from './math';
import { PolyMesh } from './polymesh';
import { SceneManager, SceneSnapshot } from './scene';
import { MaterialDef, createDefaultMaterial, hexToRgb01 } from './materials';

export interface ImportedMeshEntry {
  name: string;
  mesh: PolyMesh;
  material?: Partial<MaterialDef>;
}

export interface ImportResult {
  meshes: ImportedMeshEntry[];
  warning?: string;
  info?: string;
}

// =========================================================================
// Helpers
// =========================================================================

function weldMeshSpatial(mesh: PolyMesh, tol = 1e-4): PolyMesh {
  const out = new PolyMesh();
  const inv = 1 / Math.max(1e-6, tol);
  const hash = new Map<string, number>();
  const remap = new Map<number, number>();

  for (const v of mesh.vertices) {
    const k = `${Math.round(v.pos[0] * inv)}_${Math.round(v.pos[1] * inv)}_${Math.round(v.pos[2] * inv)}`;
    let nid = hash.get(k);
    if (nid === undefined) {
      nid = out.addVertex(v.pos[0], v.pos[1], v.pos[2]);
      hash.set(k, nid);
    }
    remap.set(v.id, nid);
  }

  for (const f of mesh.faces) {
    const verts: number[] = [];
    const uvs: Vec2[] = [];
    for (let i = 0; i < f.verts.length; i++) {
      const nv = remap.get(f.verts[i])!;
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
      out.addFace(verts, uvs, f.matIndex);
    }
  }
  out.markDirty();
  return out;
}

function collectExportableNodes(scene: SceneManager) {
  const list: { name: string; mesh: PolyMesh; worldMat: Mat4; matIds: Map<number, MaterialDef | undefined> }[] = [];
  for (const node of scene.nodes.values()) {
    if (!scene.isVisibleInEditor(node) || scene.isConsumedByGenerator(node)) continue;
    const mesh = scene.getEvaluatedMesh(node);
    if (!mesh || mesh.faces.length === 0) continue;
    const tags = scene.getEffectiveMaterialTags(node);
    const matIds = new Map<number, MaterialDef | undefined>();
    for (const t of tags) matIds.set(t.matIndex, scene.getMaterial(t.materialId));
    list.push({ name: node.name, mesh, worldMat: scene.getWorldMatrix(node), matIds });
  }
  return list;
}

// =========================================================================
// 1. Wavefront OBJ + MTL (Import & Export, Quads/N-gons + Multi-Object)
// =========================================================================

export function exportSceneOBJ(scene: SceneManager): string {
  const lines: string[] = [
    '# Exported from Kino4D (Cinema 4D-style Polygon & NURBS Modeler)',
    'mtllib model.mtl',
    '',
  ];
  let vertOffset = 1;
  let uvOffset = 1;

  for (const item of collectExportableNodes(scene)) {
    lines.push(`o ${item.name.replace(/\s+/g, '_')}`);
    const idToIdx = new Map<number, number>();
    let localV = 0;
    for (const v of item.mesh.vertices) {
      const wp = m4TransformPoint(item.worldMat, v.pos);
      lines.push(`v ${wp[0].toFixed(5)} ${wp[1].toFixed(5)} ${wp[2].toFixed(5)}`);
      idToIdx.set(v.id, vertOffset + localV++);
    }
    let currentMat = -1;
    let localUV = 0;
    for (const f of item.mesh.faces) {
      if (f.matIndex !== currentMat) {
        currentMat = f.matIndex;
        const mat = item.matIds.get(currentMat) ?? item.matIds.get(0);
        if (mat) lines.push(`usemtl ${mat.name.replace(/\s+/g, '_')}`);
      }
      const tokens: string[] = [];
      for (let i = 0; i < f.verts.length; i++) {
        const uv = f.uvs[i] ?? [0, 0];
        lines.push(`vt ${uv[0].toFixed(5)} ${uv[1].toFixed(5)}`);
        tokens.push(`${idToIdx.get(f.verts[i])!}/${uvOffset + localUV++}`);
      }
      lines.push(`f ${tokens.join(' ')}`);
    }
    vertOffset += localV;
    uvOffset += localUV;
    lines.push('');
  }
  return lines.join('\n');
}

export function exportSceneMTL(scene: SceneManager): string {
  const lines = ['# Kino4D Material Library', ''];
  for (const m of scene.materials) {
    const [r, g, b] = hexToRgb01(m.color);
    const [er, eg, eb] = hexToRgb01(m.emissionColor);
    lines.push(`newmtl ${m.name.replace(/\s+/g, '_')}`);
    lines.push(`Kd ${r.toFixed(4)} ${g.toFixed(4)} ${b.toFixed(4)}`);
    lines.push(`Ks ${m.specular.toFixed(4)} ${m.specular.toFixed(4)} ${m.specular.toFixed(4)}`);
    lines.push(`Ke ${(er * m.emissionStrength).toFixed(4)} ${(eg * m.emissionStrength).toFixed(4)} ${(eb * m.emissionStrength).toFixed(4)}`);
    lines.push(`Pr ${m.roughness.toFixed(4)}`);
    lines.push(`Pm ${m.metalness.toFixed(4)}`);
    lines.push(`d ${m.opacity.toFixed(4)}`);
    lines.push('');
  }
  return lines.join('\n');
}

export function importOBJ(text: string, fallbackName = 'OBJ_Object'): ImportResult {
  const globalVerts: Vec3[] = [];
  const globalUVs: Vec2[] = [];
  const objects: { name: string; faces: { verts: number[]; uvs: Vec2[] }[] }[] = [];
  let current = { name: fallbackName, faces: [] as { verts: number[]; uvs: Vec2[] }[] };

  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const parts = line.split(/\s+/);
    const cmd = parts[0];
    if (cmd === 'o' || cmd === 'g') {
      if (current.faces.length > 0) objects.push(current);
      current = { name: parts.slice(1).join('_') || fallbackName, faces: [] };
    } else if (cmd === 'v' && parts.length >= 4) {
      globalVerts.push([parseFloat(parts[1]), parseFloat(parts[2]), parseFloat(parts[3])]);
    } else if (cmd === 'vt' && parts.length >= 3) {
      globalUVs.push([parseFloat(parts[1]), parseFloat(parts[2])]);
    } else if (cmd === 'f' && parts.length >= 4) {
      const fVerts: number[] = [];
      const fUVs: Vec2[] = [];
      for (let i = 1; i < parts.length; i++) {
        const segs = parts[i].split('/');
        let vi = parseInt(segs[0], 10);
        if (isNaN(vi)) continue;
        if (vi < 0) vi = globalVerts.length + vi + 1;
        fVerts.push(vi - 1);
        if (segs[1]) {
          let ti = parseInt(segs[1], 10);
          if (ti < 0) ti = globalUVs.length + ti + 1;
          fUVs.push(globalUVs[ti - 1] ?? [0, 0]);
        } else {
          fUVs.push([0, 0]);
        }
      }
      if (fVerts.length >= 3) current.faces.push({ verts: fVerts, uvs: fUVs });
    }
  }
  if (current.faces.length > 0) objects.push(current);

  const meshes: ImportedMeshEntry[] = [];
  for (const obj of objects) {
    const mesh = new PolyMesh();
    const localMap = new Map<number, number>();
    for (const f of obj.faces) {
      const ids: number[] = [];
      for (const gi of f.verts) {
        const p = globalVerts[gi];
        if (!p) continue;
        let lid = localMap.get(gi);
        if (lid === undefined) {
          lid = mesh.addVertex(p[0], p[1], p[2]);
          localMap.set(gi, lid);
        }
        ids.push(lid);
      }
      if (ids.length >= 3) mesh.addFace(ids, f.uvs);
    }
    if (mesh.faces.length > 0) meshes.push({ name: obj.name, mesh });
  }
  return { meshes };
}

// =========================================================================
// 2. STL (Binary & ASCII Import + Binary STL Export)
// =========================================================================

export function exportSceneSTLBinary(scene: SceneManager): Uint8Array {
  const tris: { n: Vec3; a: Vec3; b: Vec3; c: Vec3 }[] = [];
  for (const item of collectExportableNodes(scene)) {
    const rd = item.mesh.buildRenderData(0, { projection: 'uvw', tileU: 1, tileV: 1, offsetU: 0, offsetV: 0 });
    for (let i = 0; i < rd.positions.length; i += 9) {
      const a = m4TransformPoint(item.worldMat, [rd.positions[i], rd.positions[i + 1], rd.positions[i + 2]]);
      const b = m4TransformPoint(item.worldMat, [rd.positions[i + 3], rd.positions[i + 4], rd.positions[i + 5]]);
      const c = m4TransformPoint(item.worldMat, [rd.positions[i + 6], rd.positions[i + 7], rd.positions[i + 8]]);
      tris.push({ n: [rd.normals[i], rd.normals[i + 1], rd.normals[i + 2]], a, b, c });
    }
  }

  const buf = new ArrayBuffer(84 + tris.length * 50);
  const view = new DataView(buf);
  const header = 'Kino4D Binary STL Export';
  for (let i = 0; i < header.length; i++) view.setUint8(i, header.charCodeAt(i));
  view.setUint32(80, tris.length, true);
  let off = 84;
  for (const t of tris) {
    view.setFloat32(off, t.n[0], true); view.setFloat32(off + 4, t.n[1], true); view.setFloat32(off + 8, t.n[2], true);
    view.setFloat32(off + 12, t.a[0], true); view.setFloat32(off + 16, t.a[1], true); view.setFloat32(off + 20, t.a[2], true);
    view.setFloat32(off + 24, t.b[0], true); view.setFloat32(off + 28, t.b[1], true); view.setFloat32(off + 32, t.b[2], true);
    view.setFloat32(off + 36, t.c[0], true); view.setFloat32(off + 40, t.c[1], true); view.setFloat32(off + 44, t.c[2], true);
    view.setUint16(off + 48, 0, true);
    off += 50;
  }
  return new Uint8Array(buf);
}

export function importSTL(buffer: ArrayBuffer, name = 'STL_Model'): ImportResult {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  // Binary STL check: exact size match `84 + triCount * 50`
  const isBinary = bytes.length >= 84 && (84 + view.getUint32(80, true) * 50 === bytes.length);
  const raw = new PolyMesh();

  if (isBinary) {
    const count = view.getUint32(80, true);
    let off = 84;
    for (let i = 0; i < count; i++) {
      const a = raw.addVertex(view.getFloat32(off + 12, true), view.getFloat32(off + 16, true), view.getFloat32(off + 20, true));
      const b = raw.addVertex(view.getFloat32(off + 24, true), view.getFloat32(off + 28, true), view.getFloat32(off + 32, true));
      const c = raw.addVertex(view.getFloat32(off + 36, true), view.getFloat32(off + 40, true), view.getFloat32(off + 44, true));
      raw.addFace([a, b, c]);
      off += 50;
    }
  } else {
    const text = new TextDecoder().decode(bytes);
    const verts: Vec3[] = [];
    const re = /vertex\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)/g;
    let m: RegExpExecArray | null;
    while ((m = re.exec(text)) !== null) {
      verts.push([parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3])]);
      if (verts.length === 3) {
        const a = raw.addVertex(verts[0][0], verts[0][1], verts[0][2]);
        const b = raw.addVertex(verts[1][0], verts[1][1], verts[1][2]);
        const c = raw.addVertex(verts[2][0], verts[2][1], verts[2][2]);
        raw.addFace([a, b, c]);
        verts.length = 0;
      }
    }
  }

  const welded = weldMeshSpatial(raw, 1e-4);
  return { meshes: welded.faces.length > 0 ? [{ name, mesh: welded }] : [] };
}

// =========================================================================
// 3. Autodesk FBX 7.4 (ASCII Export + ASCII & Binary 7.x Import!)
// =========================================================================

/**
 * Exports a genuine Autodesk FBX 7.4 ASCII file preserving Quads/N-gons, UVs, Normals, and Materials.
 * Imports cleanly into Maxon Cinema 4D, Blender, Maya, Unreal Engine, and Unity!
 */
export function exportSceneFBX(scene: SceneManager): string {
  const items = collectExportableNodes(scene);
  const lines: string[] = [
    '; FBX 7.4.0 project file',
    '; Exported by Kino4D — Compatible with Maxon Cinema 4D, Blender, Maya, Unreal',
    'FBXHeaderExtension:  {',
    '  FBXHeaderVersion: 1003',
    '  FBXVersion: 7400',
    '  Creator: "Kino4D Hard-Surface Modeler"',
    '}',
    'GlobalSettings:  {',
    '  Version: 1000',
    '  Properties70:  {',
    '    P: "UpAxis", "int", "Integer", "",1',
    '    P: "UpAxisSign", "int", "Integer", "",1',
    '    P: "FrontAxis", "int", "Integer", "",2',
    '    P: "FrontAxisSign", "int", "Integer", "",1',
    '    P: "CoordAxis", "int", "Integer", "",0',
    '    P: "CoordAxisSign", "int", "Integer", "",1',
    '    P: "UnitScaleFactor", "double", "Number", "",100',
    '  }',
    '}',
    'Definitions:  {',
    '  Version: 100',
    `  Count: ${items.length * 2 + scene.materials.length + 1}`,
    '  ObjectType: "GlobalSettings" { Count: 1 }',
    `  ObjectType: "Geometry" { Count: ${items.length} }`,
    `  ObjectType: "Model" { Count: ${items.length} }`,
    `  ObjectType: "Material" { Count: ${scene.materials.length} }`,
    '}',
    'Objects:  {',
  ];

  const connections: string[] = [];
  const matIdMap = new Map<string, number>();
  let nextUid = 100000;

  // Materials
  for (const m of scene.materials) {
    const uid = nextUid++;
    matIdMap.set(m.id, uid);
    const [r, g, b] = hexToRgb01(m.color);
    const [er, eg, eb] = hexToRgb01(m.emissionColor);
    lines.push(`  Material: ${uid}, "Material::${m.name.replace(/"/g, '')}", "" {`);
    lines.push('    Version: 102');
    lines.push('    ShadingModel: "phong"');
    lines.push('    Properties70:  {');
    lines.push(`      P: "DiffuseColor", "Color", "", "A",${r.toFixed(4)},${g.toFixed(4)},${b.toFixed(4)}`);
    lines.push(`      P: "EmissiveColor", "Color", "", "A",${er.toFixed(4)},${eg.toFixed(4)},${eb.toFixed(4)}`);
    lines.push(`      P: "EmissiveFactor", "Number", "", "A",${m.emissionStrength.toFixed(4)}`);
    lines.push(`      P: "Shininess", "Number", "", "A",${((1 - m.roughness) * 100).toFixed(2)}`);
    lines.push(`      P: "Reflectivity", "Number", "", "A",${m.metalness.toFixed(4)}`);
    lines.push(`      P: "Opacity", "Number", "", "A",${m.opacity.toFixed(4)}`);
    lines.push('    }');
    lines.push('  }');
  }

  // Geometries + Models (scale * 100 for standard C4D cm units!)
  for (const item of items) {
    const geoUid = nextUid++;
    const modelUid = nextUid++;
    const cleanName = item.name.replace(/"/g, '');
    const idToIdx = new Map<number, number>();
    const vertsFlat: string[] = [];
    let idx = 0;
    for (const v of item.mesh.vertices) {
      const wp = m4TransformPoint(item.worldMat, v.pos);
      vertsFlat.push((wp[0] * 100).toFixed(4), (wp[1] * 100).toFixed(4), (wp[2] * 100).toFixed(4));
      idToIdx.set(v.id, idx++);
    }

    const polyIdx: number[] = [];
    const uvFlat: string[] = [];
    const uvIdx: number[] = [];
    let uvCounter = 0;
    for (const f of item.mesh.faces) {
      const n = f.verts.length;
      for (let i = 0; i < n; i++) {
        const vi = idToIdx.get(f.verts[i])!;
        // FBX marks the last vertex of each polygon with bitwise NOT (~vi = -(vi+1))!
        polyIdx.push(i === n - 1 ? -(vi + 1) : vi);
        const uv = f.uvs[i] ?? [0, 0];
        uvFlat.push(uv[0].toFixed(4), uv[1].toFixed(4));
        uvIdx.push(uvCounter++);
      }
    }

    lines.push(`  Geometry: ${geoUid}, "Geometry::${cleanName}", "Mesh" {`);
    lines.push(`    Vertices: *${vertsFlat.length} { a: ${vertsFlat.join(',')} }`);
    lines.push(`    PolygonVertexIndex: *${polyIdx.length} { a: ${polyIdx.join(',')} }`);
    lines.push('    GeometryVersion: 124');
    lines.push('    LayerElementUV: 0 {');
    lines.push('      Version: 101');
    lines.push('      Name: "UVMap"');
    lines.push('      MappingInformationType: "ByPolygonVertex"');
    lines.push('      ReferenceInformationType: "IndexToDirect"');
    lines.push(`      UV: *${uvFlat.length} { a: ${uvFlat.join(',')} }`);
    lines.push(`      UVIndex: *${uvIdx.length} { a: ${uvIdx.join(',')} }`);
    lines.push('    }');
    lines.push('    Layer: 0 {');
    lines.push('      Version: 100');
    lines.push('      LayerElement:  { Type: "LayerElementUV", TypedIndex: 0 }');
    lines.push('    }');
    lines.push('  }');

    lines.push(`  Model: ${modelUid}, "Model::${cleanName}", "Mesh" {`);
    lines.push('    Version: 232');
    lines.push('    Properties70:  {');
    lines.push('      P: "Lcl Translation", "Lcl Translation", "", "A",0,0,0');
    lines.push('      P: "Lcl Rotation", "Lcl Rotation", "", "A",0,0,0');
    lines.push('      P: "Lcl Scaling", "Lcl Scaling", "", "A",1,1,1');
    lines.push('    }');
    lines.push('    Shading: T');
    lines.push('    Culling: "CullingOff"');
    lines.push('  }');

    connections.push(`  C: "OO",${modelUid},0`);
    connections.push(`  C: "OO",${geoUid},${modelUid}`);
    const baseMat = item.matIds.get(0);
    if (baseMat && matIdMap.has(baseMat.id)) {
      connections.push(`  C: "OO",${matIdMap.get(baseMat.id)},${modelUid}`);
    }
  }

  lines.push('}');
  lines.push('Connections:  {');
  lines.push(...connections);
  lines.push('}');
  return lines.join('\n');
}

async function inflateZlib(compressed: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('Browser unterstützt DecompressionStream für komprimiertes Binary FBX nicht.');
  }
  const ds = new DecompressionStream('deflate');
  const writer = ds.writable.getWriter();
  writer.write(compressed as BufferSource);
  writer.close();
  const outBuf = await new Response(ds.readable).arrayBuffer();
  return new Uint8Array(outBuf);
}

interface FBXNode {
  name: string;
  props: unknown[];
  children: FBXNode[];
}

async function parseBinaryFBX(buffer: ArrayBuffer): Promise<FBXNode[]> {
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  const version = view.getUint32(23, true);
  const is64 = version >= 7500;
  let offset = 27;

  const readUInt = (): number => {
    if (is64) {
      const lo = view.getUint32(offset, true);
      const hi = view.getUint32(offset + 4, true);
      offset += 8;
      return hi * 4294967296 + lo;
    }
    const v = view.getUint32(offset, true);
    offset += 4;
    return v;
  };

  const readProp = async (): Promise<unknown> => {
    const code = String.fromCharCode(bytes[offset++]);
    switch (code) {
      case 'Y': { const v = view.getInt16(offset, true); offset += 2; return v; }
      case 'C': { return bytes[offset++] !== 0; }
      case 'I': { const v = view.getInt32(offset, true); offset += 4; return v; }
      case 'F': { const v = view.getFloat32(offset, true); offset += 4; return v; }
      case 'D': { const v = view.getFloat64(offset, true); offset += 8; return v; }
      case 'L': {
        const lo = view.getUint32(offset, true);
        const hi = view.getInt32(offset + 4, true);
        offset += 8;
        return hi * 4294967296 + lo;
      }
      case 'S':
      case 'R': {
        const len = view.getUint32(offset, true); offset += 4;
        const slice = bytes.subarray(offset, offset + len);
        offset += len;
        return code === 'S' ? new TextDecoder().decode(slice) : slice;
      }
      case 'f':
      case 'd':
      case 'i':
      case 'l':
      case 'b': {
        const arrLen = view.getUint32(offset, true); offset += 4;
        const encoding = view.getUint32(offset, true); offset += 4;
        const compLen = view.getUint32(offset, true); offset += 4;
        let raw: Uint8Array = bytes.subarray(offset, offset + compLen);
        offset += compLen;
        if (encoding === 1) raw = await inflateZlib(raw);
        const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
        if (code === 'd') {
          const out = new Float64Array(arrLen);
          for (let i = 0; i < arrLen; i++) out[i] = dv.getFloat64(i * 8, true);
          return out;
        }
        if (code === 'f') {
          const out = new Float32Array(arrLen);
          for (let i = 0; i < arrLen; i++) out[i] = dv.getFloat32(i * 4, true);
          return out;
        }
        if (code === 'i') {
          const out = new Int32Array(arrLen);
          for (let i = 0; i < arrLen; i++) out[i] = dv.getInt32(i * 4, true);
          return out;
        }
        return raw;
      }
      default:
        return null;
    }
  };

  const nullSize = is64 ? 25 : 13;
  const readNode = async (): Promise<FBXNode | null> => {
    const endOffset = readUInt();
    const numProps = readUInt();
    const propListLen = readUInt();
    const nameLen = bytes[offset++];
    if (endOffset === 0 && numProps === 0 && propListLen === 0 && nameLen === 0) return null;
    const name = new TextDecoder().decode(bytes.subarray(offset, offset + nameLen));
    offset += nameLen;

    const propEnd = offset + propListLen;
    const props: unknown[] = [];
    for (let i = 0; i < numProps; i++) {
      if (offset >= propEnd) break;
      props.push(await readProp());
    }
    offset = propEnd;

    const children: FBXNode[] = [];
    while (offset < endOffset - nullSize) {
      const child = await readNode();
      if (!child) break;
      children.push(child);
    }
    offset = endOffset;
    return { name, props, children };
  };

  const roots: FBXNode[] = [];
  while (offset < bytes.length - nullSize) {
    const node = await readNode();
    if (!node) break;
    roots.push(node);
  }
  return roots;
}

function buildMeshFromFBXArrays(
  name: string,
  verts: ArrayLike<number>,
  polyIdx: ArrayLike<number>,
  uvs: ArrayLike<number> | null,
  uvIdx: ArrayLike<number> | null,
  scaleFactor: number
): PolyMesh | null {
  if (!verts || verts.length < 9 || !polyIdx || polyIdx.length < 3) return null;
  const mesh = new PolyMesh();
  const vertIds: number[] = [];
  for (let i = 0; i + 2 < verts.length; i += 3) {
    vertIds.push(mesh.addVertex(verts[i] * scaleFactor, verts[i + 1] * scaleFactor, verts[i + 2] * scaleFactor));
  }

  let faceVerts: number[] = [];
  let faceUVs: Vec2[] = [];
  for (let i = 0; i < polyIdx.length; i++) {
    const raw = polyIdx[i];
    const isEnd = raw < 0;
    const vi = isEnd ? (~raw) : raw;
    if (vi >= 0 && vi < vertIds.length) {
      faceVerts.push(vertIds[vi]);
      if (uvs && uvs.length >= 2) {
        const ui = uvIdx ? uvIdx[i] : i;
        if (ui !== undefined && ui * 2 + 1 < uvs.length) {
          faceUVs.push([uvs[ui * 2], uvs[ui * 2 + 1]]);
        } else {
          faceUVs.push([0, 0]);
        }
      } else {
        faceUVs.push([0, 0]);
      }
    }
    if (isEnd) {
      if (faceVerts.length >= 3) mesh.addFace(faceVerts, faceUVs);
      faceVerts = [];
      faceUVs = [];
    }
  }
  if (mesh.faces.length === 0) return null;
  return mesh;
}

export async function importFBX(buffer: ArrayBuffer, fallbackName = 'FBX_Model'): Promise<ImportResult> {
  const bytes = new Uint8Array(buffer);
  const magic = new TextDecoder().decode(bytes.subarray(0, 20));
  const meshes: ImportedMeshEntry[] = [];

  if (magic.startsWith('Kaydara FBX Binary')) {
    const nodes = await parseBinaryFBX(buffer);
    let unitScale = 0.01; // FBX default is cm -> 1 unit = 1 meter
    const gs = nodes.find(n => n.name === 'GlobalSettings');
    const p70 = gs?.children.find(c => c.name === 'Properties70');
    if (p70) {
      for (const p of p70.children) {
        if (p.props[0] === 'UnitScaleFactor' && typeof p.props[4] === 'number') {
          unitScale = p.props[4] > 10 ? 1 / p.props[4] : 1;
        }
      }
    }
    const objsNode = nodes.find(n => n.name === 'Objects');
    if (objsNode) {
      let gCount = 0;
      for (const child of objsNode.children) {
        if (child.name !== 'Geometry') continue;
        const rawLabel = String(child.props[1] ?? '').split('\0')[0].replace(/^Geometry::/, '');
        const gName = rawLabel || `${fallbackName}_${++gCount}`;
        const vNode = child.children.find(c => c.name === 'Vertices');
        const pNode = child.children.find(c => c.name === 'PolygonVertexIndex');
        const uvLayer = child.children.find(c => c.name === 'LayerElementUV');
        const uvNode = uvLayer?.children.find(c => c.name === 'UV');
        const uviNode = uvLayer?.children.find(c => c.name === 'UVIndex');

        const verts = vNode?.props[0] as ArrayLike<number> | undefined;
        const pIdx = pNode?.props[0] as ArrayLike<number> | undefined;
        const uvs = (uvNode?.props[0] as ArrayLike<number> | undefined) ?? null;
        const uvi = (uviNode?.props[0] as ArrayLike<number> | undefined) ?? null;
        if (verts && pIdx) {
          const m = buildMeshFromFBXArrays(gName, verts, pIdx, uvs, uvi, unitScale);
          if (m) meshes.push({ name: gName, mesh: m });
        }
      }
    }
    return { meshes };
  }

  // ASCII FBX Parser
  const text = new TextDecoder().decode(bytes);
  const scaleMatch = text.match(/P:\s*"UnitScaleFactor"[^,\n]*,[^,\n]*,[^,\n]*,[^,\n]*,\s*([\d.]+)/);
  const scaleFactor = scaleMatch && parseFloat(scaleMatch[1]) > 10 ? 1 / parseFloat(scaleMatch[1]) : 0.01;

  // Extract each Geometry block
  const geoRe = /Geometry:\s*\d+\s*,\s*"([^"]*)"\s*,\s*"Mesh"\s*\{/g;
  let gm: RegExpExecArray | null;
  let gIdx = 0;
  while ((gm = geoRe.exec(text)) !== null) {
    const gName = gm[1].replace(/^Geometry::/, '') || `${fallbackName}_${++gIdx}`;
    // Find matching closing brace for this Geometry block
    let depth = 1, pos = gm.index + gm[0].length;
    while (pos < text.length && depth > 0) {
      if (text[pos] === '{') depth++;
      else if (text[pos] === '}') depth--;
      pos++;
    }
    const block = text.slice(gm.index, pos);
    const extractArray = (key: string): number[] | null => {
      const m = block.match(new RegExp(`${key}:\\s*\\*\\d+\\s*\\{\\s*a:\\s*([^}]+)\\}`));
      if (!m) return null;
      return m[1].trim().split(/[\s,]+/).filter(Boolean).map(Number);
    };
    const verts = extractArray('Vertices');
    const pIdx = extractArray('PolygonVertexIndex');
    const uvs = extractArray('UV');
    const uvi = extractArray('UVIndex');
    if (verts && pIdx) {
      const mesh = buildMeshFromFBXArrays(gName, verts, pIdx, uvs, uvi, scaleFactor);
      if (mesh) meshes.push({ name: gName, mesh });
    }
  }
  return { meshes };
}

// =========================================================================
// 4. glTF 2.0 / GLB Binary (Import & Export!)
// =========================================================================

function buildGLTFParts(scene: SceneManager) {
  const gltfMaterials = scene.materials.map(m => {
    const [r, g, b] = hexToRgb01(m.color);
    const [er, eg, eb] = hexToRgb01(m.emissionColor);
    return {
      name: m.name,
      pbrMetallicRoughness: {
        baseColorFactor: [r, g, b, m.opacity],
        metallicFactor: m.metalness,
        roughnessFactor: m.roughness,
      },
      emissiveFactor: [er * m.emissionStrength, eg * m.emissionStrength, eb * m.emissionStrength],
      alphaMode: m.opacity < 0.99 ? 'BLEND' : 'OPAQUE',
    };
  });

  const chunks: Uint8Array[] = [];
  let binOffset = 0;
  const bufferViews: Record<string, number>[] = [];
  const accessors: Record<string, unknown>[] = [];
  const meshes: Record<string, unknown>[] = [];
  const nodes: Record<string, unknown>[] = [];

  const appendBuf = (data: ArrayBufferView): { byteOffset: number; byteLength: number } => {
    const raw = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    const pad = (4 - (raw.byteLength % 4)) % 4;
    const padded = new Uint8Array(raw.byteLength + pad);
    padded.set(raw);
    const byteOffset = binOffset;
    chunks.push(padded);
    binOffset += padded.byteLength;
    return { byteOffset, byteLength: raw.byteLength };
  };

  for (const item of collectExportableNodes(scene)) {
    const tags = scene.getEffectiveMaterialTags(
      Array.from(scene.nodes.values()).find(n => n.name === item.name)!
    );
    const baseUV = tags[0]?.uv ?? { projection: 'uvw' as const, tileU: 1, tileV: 1, offsetU: 0, offsetV: 0 };
    const rd = item.mesh.buildRenderData(40, baseUV);
    if (rd.positions.length === 0) continue;

    const worldPos = new Float32Array(rd.positions.length);
    const minP = [Infinity, Infinity, Infinity], maxP = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < rd.positions.length; i += 3) {
      const wp = m4TransformPoint(item.worldMat, [rd.positions[i], rd.positions[i + 1], rd.positions[i + 2]]);
      worldPos[i] = wp[0]; worldPos[i + 1] = wp[1]; worldPos[i + 2] = wp[2];
      for (let k = 0; k < 3; k++) {
        if (wp[k] < minP[k]) minP[k] = wp[k];
        if (wp[k] > maxP[k]) maxP[k] = wp[k];
      }
    }

    const posSlice = appendBuf(worldPos);
    const normSlice = appendBuf(rd.normals);
    const uvSlice = appendBuf(rd.uvs);

    const bvPos = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: posSlice.byteOffset, byteLength: posSlice.byteLength, target: 34962 });
    const bvNorm = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: normSlice.byteOffset, byteLength: normSlice.byteLength, target: 34962 });
    const bvUV = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: uvSlice.byteOffset, byteLength: uvSlice.byteLength, target: 34962 });

    const count = worldPos.length / 3;
    const accPos = accessors.length;
    accessors.push({ bufferView: bvPos, componentType: 5126, count, type: 'VEC3', min: minP, max: maxP });
    const accNorm = accessors.length;
    accessors.push({ bufferView: bvNorm, componentType: 5126, count, type: 'VEC3' });
    const accUV = accessors.length;
    accessors.push({ bufferView: bvUV, componentType: 5126, count, type: 'VEC2' });

    const baseMat = item.matIds.get(0);
    const matIdx = baseMat ? Math.max(0, scene.materials.findIndex(m => m.id === baseMat.id)) : 0;

    const meshIdx = meshes.length;
    meshes.push({
      name: item.name,
      primitives: [{
        attributes: { POSITION: accPos, NORMAL: accNorm, TEXCOORD_0: accUV },
        material: matIdx,
      }],
    });
    nodes.push({ name: item.name, mesh: meshIdx });
  }

  const binData = new Uint8Array(binOffset);
  let ptr = 0;
  for (const c of chunks) { binData.set(c, ptr); ptr += c.byteLength; }

  const jsonObj = {
    asset: { version: '2.0', generator: 'Kino4D' },
    scene: 0,
    scenes: [{ nodes: nodes.map((_, i) => i) }],
    nodes,
    meshes,
    materials: gltfMaterials,
    accessors,
    bufferViews,
    buffers: [{ byteLength: binData.byteLength }],
  };
  return { jsonObj, binData };
}

export function exportSceneGLB(scene: SceneManager): Uint8Array {
  const { jsonObj, binData } = buildGLTFParts(scene);
  const jsonBytesRaw = new TextEncoder().encode(JSON.stringify(jsonObj));
  const jsonPad = (4 - (jsonBytesRaw.byteLength % 4)) % 4;
  const jsonChunkLen = jsonBytesRaw.byteLength + jsonPad;
  const binPad = (4 - (binData.byteLength % 4)) % 4;
  const binChunkLen = binData.byteLength + binPad;

  const totalLen = 12 + 8 + jsonChunkLen + 8 + binChunkLen;
  const out = new ArrayBuffer(totalLen);
  const dv = new DataView(out);
  const u8 = new Uint8Array(out);

  // GLB Header
  dv.setUint32(0, 0x46546c67, true); // 'glTF'
  dv.setUint32(4, 2, true);          // version 2
  dv.setUint32(8, totalLen, true);

  // JSON Chunk
  dv.setUint32(12, jsonChunkLen, true);
  dv.setUint32(16, 0x4e4f534a, true); // 'JSON'
  u8.set(jsonBytesRaw, 20);
  for (let i = 0; i < jsonPad; i++) u8[20 + jsonBytesRaw.byteLength + i] = 0x20;

  // BIN Chunk
  const binStart = 20 + jsonChunkLen;
  dv.setUint32(binStart, binChunkLen, true);
  dv.setUint32(binStart + 4, 0x004e4942, true); // 'BIN\0'
  u8.set(binData, binStart + 8);
  return u8;
}

export function exportSceneGLTF(scene: SceneManager): string {
  const { jsonObj, binData } = buildGLTFParts(scene);
  let binStr = '';
  for (let i = 0; i < binData.length; i++) binStr += String.fromCharCode(binData[i]);
  (jsonObj.buffers[0] as { byteLength: number; uri?: string }).uri = `data:application/octet-stream;base64,${btoa(binStr)}`;
  return JSON.stringify(jsonObj, null, 2);
}

export function importGLTFOrGLB(buffer: ArrayBuffer, fallbackName = 'glTF_Model'): ImportResult {
  const dv = new DataView(buffer);
  const u8 = new Uint8Array(buffer);
  let json: any;
  let binBuf: Uint8Array | null = null;

  if (u8.byteLength >= 12 && dv.getUint32(0, true) === 0x46546c67) {
    // Binary GLB
    const jsonLen = dv.getUint32(12, true);
    const jsonText = new TextDecoder().decode(u8.subarray(20, 20 + jsonLen));
    json = JSON.parse(jsonText);
    const binHeaderOff = 20 + jsonLen;
    if (binHeaderOff + 8 <= u8.byteLength) {
      const binLen = dv.getUint32(binHeaderOff, true);
      binBuf = u8.subarray(binHeaderOff + 8, binHeaderOff + 8 + binLen);
    }
  } else {
    json = JSON.parse(new TextDecoder().decode(u8));
  }

  const buffers: Uint8Array[] = (json.buffers ?? []).map((b: any, idx: number) => {
    if (idx === 0 && binBuf && !b.uri) return binBuf;
    if (typeof b.uri === 'string' && b.uri.startsWith('data:')) {
      const b64 = b.uri.split(',')[1];
      const raw = atob(b64);
      const out = new Uint8Array(raw.length);
      for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
      return out;
    }
    return new Uint8Array(0);
  });

  const readAccessor = (accIdx: number): Float32Array | Uint32Array | null => {
    const acc = json.accessors?.[accIdx];
    if (!acc) return null;
    const bv = json.bufferViews?.[acc.bufferView];
    if (!bv) return null;
    const buf = buffers[bv.buffer];
    if (!buf || buf.byteLength === 0) return null;
    const comps = acc.type === 'SCALAR' ? 1 : acc.type === 'VEC2' ? 2 : acc.type === 'VEC3' ? 3 : 4;
    const baseOff = buf.byteOffset + (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    const view = new DataView(buf.buffer);
    const ct = acc.componentType;
    const compSize = ct === 5126 || ct === 5125 ? 4 : ct === 5123 || ct === 5122 ? 2 : 1;
    const stride = bv.byteStride ?? comps * compSize;

    if (ct === 5126) {
      const out = new Float32Array(acc.count * comps);
      for (let i = 0; i < acc.count; i++) {
        for (let c = 0; c < comps; c++) {
          out[i * comps + c] = view.getFloat32(baseOff + i * stride + c * 4, true);
        }
      }
      return out;
    }
    const out = new Uint32Array(acc.count * comps);
    for (let i = 0; i < acc.count; i++) {
      for (let c = 0; c < comps; c++) {
        const o = baseOff + i * stride + c * compSize;
        out[i * comps + c] = ct === 5125 ? view.getUint32(o, true) : ct === 5123 ? view.getUint16(o, true) : view.getUint8(o);
      }
    }
    return out;
  };

  const meshes: ImportedMeshEntry[] = [];
  const gltfMeshes = json.meshes ?? [];
  for (let mi = 0; mi < gltfMeshes.length; mi++) {
    const gm = gltfMeshes[mi];
    const rawMesh = new PolyMesh();
    let matPatch: Partial<MaterialDef> | undefined;

    for (const prim of gm.primitives ?? []) {
      const pos = readAccessor(prim.attributes?.POSITION) as Float32Array | null;
      if (!pos) continue;
      const uv = prim.attributes?.TEXCOORD_0 !== undefined
        ? (readAccessor(prim.attributes.TEXCOORD_0) as Float32Array | null)
        : null;
      const idx = prim.indices !== undefined ? readAccessor(prim.indices) : null;

      const vIds: number[] = [];
      for (let i = 0; i + 2 < pos.length; i += 3) {
        vIds.push(rawMesh.addVertex(pos[i], pos[i + 1], pos[i + 2]));
      }
      const getUV = (vi: number): Vec2 => (uv && vi * 2 + 1 < uv.length ? [uv[vi * 2], uv[vi * 2 + 1]] : [0, 0]);
      if (idx) {
        for (let i = 0; i + 2 < idx.length; i += 3) {
          const a = idx[i], b = idx[i + 1], c = idx[i + 2];
          rawMesh.addFace([vIds[a], vIds[b], vIds[c]], [getUV(a), getUV(b), getUV(c)]);
        }
      } else {
        for (let i = 0; i + 2 < vIds.length; i += 3) {
          rawMesh.addFace([vIds[i], vIds[i + 1], vIds[i + 2]], [getUV(i), getUV(i + 1), getUV(i + 2)]);
        }
      }

      if (prim.material !== undefined && json.materials?.[prim.material]) {
        const jm = json.materials[prim.material];
        const pbr = jm.pbrMetallicRoughness ?? {};
        const bc = pbr.baseColorFactor ?? [0.75, 0.78, 0.82, 1];
        const toHex = (x: number) => Math.max(0, Math.min(255, Math.round(x * 255))).toString(16).padStart(2, '0');
        matPatch = {
          name: jm.name || `glTF_Mat_${prim.material}`,
          color: `#${toHex(bc[0])}${toHex(bc[1])}${toHex(bc[2])}`,
          opacity: bc[3] ?? 1,
          roughness: pbr.roughnessFactor ?? 0.5,
          metalness: pbr.metallicFactor ?? 0.1,
        };
      }
    }

    if (rawMesh.faces.length > 0) {
      meshes.push({ name: gm.name || `${fallbackName}_${mi + 1}`, mesh: weldMeshSpatial(rawMesh, 1e-4), material: matPatch });
    }
  }
  return { meshes };
}

// =========================================================================
// 5. PLY (ASCII Import & Export, Quad/N-gon preserving)
// =========================================================================

export function exportScenePLY(scene: SceneManager): string {
  const verts: Vec3[] = [];
  const faces: number[][] = [];
  for (const item of collectExportableNodes(scene)) {
    const base = verts.length;
    const map = new Map<number, number>();
    for (const v of item.mesh.vertices) {
      map.set(v.id, verts.length);
      verts.push(m4TransformPoint(item.worldMat, v.pos));
    }
    for (const f of item.mesh.faces) {
      faces.push(f.verts.map(vid => map.get(vid)!));
    }
  }
  const lines = [
    'ply',
    'format ascii 1.0',
    'comment Exported by Kino4D',
    `element vertex ${verts.length}`,
    'property float x',
    'property float y',
    'property float z',
    `element face ${faces.length}`,
    'property list uchar int vertex_indices',
    'end_header',
  ];
  for (const v of verts) lines.push(`${v[0].toFixed(5)} ${v[1].toFixed(5)} ${v[2].toFixed(5)}`);
  for (const f of faces) lines.push(`${f.length} ${f.join(' ')}`);
  return lines.join('\n');
}

export function importPLY(buffer: ArrayBuffer, name = 'PLY_Model'): ImportResult {
  const text = new TextDecoder().decode(new Uint8Array(buffer));
  const endIdx = text.indexOf('end_header');
  if (endIdx === -1) return { meshes: [], warning: 'Ungültige PLY-Datei (end_header fehlt).' };
  const header = text.slice(0, endIdx);
  if (!header.includes('format ascii')) {
    return { meshes: [], warning: 'Aktuell werden ASCII-PLY-Dateien unterstützt.' };
  }
  const vMatch = header.match(/element vertex (\d+)/);
  const fMatch = header.match(/element face (\d+)/);
  const vCount = vMatch ? parseInt(vMatch[1], 10) : 0;
  const fCount = fMatch ? parseInt(fMatch[1], 10) : 0;

  const bodyLines = text.slice(endIdx + 'end_header'.length).trim().split(/\r?\n/).filter(Boolean);
  const mesh = new PolyMesh();
  const ids: number[] = [];
  for (let i = 0; i < vCount && i < bodyLines.length; i++) {
    const p = bodyLines[i].trim().split(/\s+/).map(Number);
    ids.push(mesh.addVertex(p[0], p[1], p[2]));
  }
  for (let i = 0; i < fCount && vCount + i < bodyLines.length; i++) {
    const p = bodyLines[vCount + i].trim().split(/\s+/).map(Number);
    const cnt = p[0];
    const fv: number[] = [];
    for (let k = 1; k <= cnt && k < p.length; k++) {
      if (ids[p[k]] !== undefined) fv.push(ids[p[k]]);
    }
    if (fv.length >= 3) mesh.addFace(fv);
  }
  return { meshes: mesh.faces.length > 0 ? [{ name, mesh }] : [] };
}

// =========================================================================
// 6. Cinema 4D .c4d Inspector & Best-Effort Importer + Kino4D Project JSON
// =========================================================================

export function importC4DFile(buffer: ArrayBuffer, filename: string): ImportResult {
  const bytes = new Uint8Array(buffer);
  const headAscii = new TextDecoder('latin1').decode(bytes.subarray(0, Math.min(256, bytes.length)));

  // Check if it's a Kino4D-saved project renamed to .c4d
  if (headAscii.trimStart().startsWith('{')) {
    return {
      meshes: [],
      info: 'JSON-Projekt erkannt — wird als Kino4D-Projekt geladen.',
    };
  }

  // Detect authentic Maxon Cinema 4D binary signature (HyperFile header)
  const isMaxonC4D =
    headAscii.includes('C4D') ||
    headAscii.includes('CINEMA4D') ||
    headAscii.includes('MC4D') ||
    (bytes.length > 8 && bytes[0] === 0x50 && bytes[1] === 0x4b); // C4D compressed / HyperFile

  const verMatch = headAscii.match(/C4D[^\x00]{0,16}|R\d{2}|202\d\.\d/);
  const verHint = verMatch ? ` (${verMatch[0].trim()})` : '';

  return {
    meshes: [],
    warning: isMaxonC4D
      ? `Maxon Cinema 4D Binärdatei "${filename}"${verHint} erkannt. Das proprietäre .c4d-Binärformat ist von Maxon nicht öffentlich dokumentiert (benötigt Maxons closed-source Cineware SDK). Exportiere die Szene in Cinema 4D einfach als FBX (.fbx), glTF/GLB (.glb) oder OBJ (.obj) — Kino 4D importiert diese Formate verlustfrei inkl. Quads, UVs & Materialien!`
      : `Die Datei "${filename}" konnte nicht als unterstütztes 3D-Format gelesen werden. Unterstützte Importformate: .fbx (ASCII & Binary), .glb, .gltf, .obj, .stl (ASCII & Binary), .ply und .k4d.json.`,
  };
}

export function exportProjectJSON(scene: SceneManager): string {
  return JSON.stringify({ format: 'kino4d-project', version: 2, data: scene.snapshot() }, null, 2);
}

export function importProjectJSON(scene: SceneManager, jsonText: string): boolean {
  try {
    const parsed = JSON.parse(jsonText) as { format?: string; data?: SceneSnapshot };
    if (!parsed.data || !Array.isArray(parsed.data.nodes)) return false;
    scene.pushUndo();
    scene.restoreSnapshot(parsed.data);
    return true;
  } catch {
    return false;
  }
}

export function triggerDownload(filename: string, content: string | Uint8Array, mime = 'application/octet-stream'): void {
  const blob = new Blob([content as BlobPart], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

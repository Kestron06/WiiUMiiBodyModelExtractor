#!/usr/bin/env node
'use strict';

/**
 * bfres_to_glb_rewrite.js
 *
 * BFRES v3.x (e.g. 3.0.0.1, BE) -> glTF 2.0 (.glb) exporter
 *
*      - If we can derive a plausible bind pose from FSKL bone entries (TRS or matrix-in-entry),
*        we compute inverseBindMatrices properly and export a real armature.
*      - If we cannot, we automatically fall back to STATIC (unskinned) export so Blender
*        doesn’t import “origami folded” meshes.
 *
 * Usage:
 *   node index.js input.bfres [outDir]
 *
 * Flags:
 *   --debug             more logs
 *   --static            force no skin (static mesh)
 *   --no-uv             omit UV export
 *   --no-normals        omit normals export
 *   --identity-bind     force identity inverseBindMatrices (debug / compat)
 *
 *  - This script tries to find local bone transforms inside the bone entry itself:
 *      A) MAT4 (16 floats) in-entry
 *      B) MAT3x4 (12 floats) in-entry
 *      C) TRS in-entry (S=vec3, R=quat, T=vec3)
 *    If none score plausibly, it exports static mesh.
 */

const fs = require('fs');
const path = require('path');

const argv = process.argv.slice(2);
const DEBUG = argv.includes('--debug');
const FORCE_STATIC = argv.includes('--static');
const NO_UV = argv.includes('--no-uv');
const NO_NORMALS = argv.includes('--no-normals');
const FORCE_IDENTITY_BIND = argv.includes('--identity-bind');

function die(msg) { throw new Error(msg); }

/* ============================== Binary Reader ============================== */

class R {
  constructor(buf, be) { this.b = buf; this.be = be; }
  u8(o)  { return this.b.readUInt8(o); }
  i8(o)  { return this.b.readInt8(o); }
  u16(o) { return this.be ? this.b.readUInt16BE(o) : this.b.readUInt16LE(o); }
  i16(o) { return this.be ? this.b.readInt16BE(o) : this.b.readInt16LE(o); }
  u32(o) { return this.be ? this.b.readUInt32BE(o) : this.b.readUInt32LE(o); }
  i32(o) { return this.be ? this.b.readInt32BE(o) : this.b.readInt32LE(o); }
  f32(o) { return this.be ? this.b.readFloatBE(o) : this.b.readFloatLE(o); }
  ascii(o, n) { return this.b.toString('ascii', o, o + n); }

  // BFRES convention: rel offsets are relative to the offset field itself.
  relPtr(fieldPos, relI32) {
    if (!relI32) return 0;
    return (fieldPos + relI32) | 0;
  }

  readStrFromPtr(ptr) {
    if (!ptr || ptr < 0 || ptr >= this.b.length) return '';
    let end = ptr;
    while (end < this.b.length && this.b[end] !== 0) end++;
    return this.b.toString('utf8', ptr, end);
  }

  readRelStr(fieldPos) {
    const rel = this.i32(fieldPos);
    const ptr = this.relPtr(fieldPos, rel);
    return this.readStrFromPtr(ptr);
  }
}

function detectEndian(buf) {
  const be = buf.readUInt16BE(0x08);
  if (be === 0xFEFF) return true;
  const le = buf.readUInt16LE(0x08);
  if (le === 0xFEFF) return false;
  die('Could not detect BFRES endian (BOM not FEFF).');
}

function inRange(r, off, len = 1) { return off >= 0 && off + len <= r.b.length; }
function peekMagic(r, off) {
  if (!off || off < 0 || off + 4 > r.b.length) return '';
  const m = r.ascii(off, 4);
  return /^[A-Z0-9_]{4}$/.test(m) ? m : '';
}

function hex16(r, off) {
  if (!inRange(r, off, 16)) return '(OOB)';
  return Array.from(r.b.subarray(off, off + 16)).map(x => x.toString(16).padStart(2, '0')).join(' ');
}

/* =============================== BFRES Parse =============================== */

function parseFRES(r) {
  if (r.ascii(0, 4) !== 'FRES') die('Not BFRES (missing FRES).');
  const version = `${r.u8(0x04)}.${r.u8(0x05)}.${r.u8(0x06)}.${r.u8(0x07)}`;
  const fileLen = r.u32(0x0C);
  const groupRel = [];
  const groupCount = [];
  for (let i = 0; i < 12; i++) groupRel.push(r.i32(0x20 + i * 4));
  for (let i = 0; i < 12; i++) groupCount.push(r.u16(0x50 + i * 2));
  return { version, fileLen, groupRel, groupCount };
}

function parseIndexGroup(r, groupAbs) {
  const count = r.i32(groupAbs + 0x04);
  const entryBase = groupAbs + 0x08;
  const total = count + 1;
  const entries = [];
  for (let i = 0; i < total; i++) {
    const eoff = entryBase + i * 0x10;
    const name = r.readRelStr(eoff + 0x08);
    const dataAbs = r.relPtr(eoff + 0x0C, r.i32(eoff + 0x0C));
    entries.push({ i, eoff, name, dataAbs });
  }
  const named = entries.filter(e => e.i !== 0 && e.name);
  return { count, entries, named };
}

function parseFMDL(r, fmdlAbs) {
  if (r.ascii(fmdlAbs, 4) !== 'FMDL') die(`Bad FMDL @0x${fmdlAbs.toString(16)}`);
  const name = r.readRelStr(fmdlAbs + 0x04);
  const fsklAbs = r.relPtr(fmdlAbs + 0x0C, r.i32(fmdlAbs + 0x0C));
  const fvtxArrayAbs = r.relPtr(fmdlAbs + 0x10, r.i32(fmdlAbs + 0x10));
  const fshpGroupAbs = r.relPtr(fmdlAbs + 0x14, r.i32(fmdlAbs + 0x14));
  const fvtxCount = r.u16(fmdlAbs + 0x20);
  return { fmdlAbs, name, fsklAbs, fvtxArrayAbs, fshpGroupAbs, fvtxCount };
}

function parseFVTX(r, fvtxAbs) {
  if (r.ascii(fvtxAbs, 4) !== 'FVTX') die(`Bad FVTX @0x${fvtxAbs.toString(16)}`);

  const attrCount = r.u8(fvtxAbs + 0x04);
  const bufCount = r.u8(fvtxAbs + 0x05);
  const vtxCount = r.u32(fvtxAbs + 0x08);

  const attrArrayAbs = r.relPtr(fvtxAbs + 0x10, r.i32(fvtxAbs + 0x10));
  const bufArrayAbs = r.relPtr(fvtxAbs + 0x18, r.i32(fvtxAbs + 0x18));

  const attrs = [];
  for (let i = 0; i < attrCount; i++) {
    const aoff = attrArrayAbs + i * 0x0C;
    const name = r.readRelStr(aoff + 0x00) || '';
    const bufIndex = r.u8(aoff + 0x04);
    const elemOffset = r.u16(aoff + 0x06);
    const format = r.u32(aoff + 0x08) >>> 0;
    attrs.push({ i, name, bufIndex, elemOffset, format });
  }

  const bufs = [];
  for (let i = 0; i < bufCount; i++) {
    const boff = bufArrayAbs + i * 0x18;
    const sizeBytes = r.u32(boff + 0x04);
    const stride = r.u16(boff + 0x0C);
    const dataAbs = r.relPtr(boff + 0x14, r.i32(boff + 0x14));
    bufs.push({ i, boff, sizeBytes, stride, dataAbs });
  }

  return { fvtxAbs, vtxCount, attrs, bufs };
}

function buildFvtxList(r, fmdl) {
  const base = fmdl.fvtxArrayAbs;

  // Case A: base points directly at an FVTX block; scan forward
  if (peekMagic(r, base) === 'FVTX') {
    if (fmdl.fvtxCount === 1) return [parseFVTX(r, base)];

    const hits = [];
    const scanLimit = Math.min(r.b.length, base + 0x20000);
    for (let p = base; p + 4 <= scanLimit; p += 4) {
      if (peekMagic(r, p) === 'FVTX') hits.push(p);
      if (hits.length >= fmdl.fvtxCount) break;
    }
    if (hits.length < fmdl.fvtxCount) {
      die(`FVTX scan found ${hits.length}/${fmdl.fvtxCount} starting at 0x${base.toString(16)}`);
    }
    return hits.map(a => parseFVTX(r, a));
  }

  // Case B: pointer table of rel pointers
  const out = [];
  for (let i = 0; i < fmdl.fvtxCount; i++) {
    const entryPos = base + i * 4;
    const rel = r.i32(entryPos);
    const fvtxAbs = r.relPtr(entryPos, rel);
    if (peekMagic(r, fvtxAbs) !== 'FVTX') {
      die(`FVTX ptr bad: entry ${i} -> 0x${fvtxAbs.toString(16)} magic=${peekMagic(r, fvtxAbs)}`);
    }
    out.push(parseFVTX(r, fvtxAbs));
  }
  return out;
}
function parseFSHP(r, fshpAbs) {
  if (r.ascii(fshpAbs, 4) !== 'FSHP') die(`Bad FSHP @0x${fshpAbs.toString(16)}`);
  const name = r.readRelStr(fshpAbs + 0x04);
  const fvtxIndex = r.u16(fshpAbs + 0x12);
  const lodCount = r.u8(fshpAbs + 0x17);
  const lodArrayAbs = r.relPtr(fshpAbs + 0x24, r.i32(fshpAbs + 0x24));
  return { fshpAbs, name, fvtxIndex, lodCount, lodArrayAbs };
}

function guessBonePalette(r, fshpAbs, boneCount) {
  // Wii U BFRES: often stores skinning bone count at +0x14 (u16) and palette inline at +0x5C.
  const skinCount = r.u16(fshpAbs + 0x14);
  if (skinCount > 0 && skinCount <= boneCount) {
    let ok = true;
    const arr = new Uint16Array(skinCount);
    for (let i = 0; i < skinCount; i++) {
      const v = r.u16(fshpAbs + 0x5C + i * 2);
      arr[i] = v;
      if (v >= boneCount) ok = false;
    }
    if (ok) return arr;
  }

  // Heuristic: scan first 0x100 bytes of FSHP for longest u16 run of values < boneCount.
  const scanBytes = 0x100;
  let best = null;

  for (let off = 0; off + 2 <= scanBytes; off += 2) {
    let len = 0;
    let uniq = new Set();
    while (off + (len + 1) * 2 <= scanBytes) {
      const v = r.u16(fshpAbs + off + len * 2);
      if (v >= boneCount) break;
      uniq.add(v);
      len++;
    }
    if (len >= 4 && uniq.size >= 2) {
      const score = len + uniq.size * 0.1;
      if (!best || score > best.score) best = { off, len, score };
    }
  }

  if (!best) return null;
  const arr = new Uint16Array(best.len);
  for (let i = 0; i < best.len; i++) arr[i] = r.u16(fshpAbs + best.off + i * 2);
  return arr;
}

function isContiguousPalette(p) {
  if (!p || !p.length) return false;
  for (let i = 1; i < p.length; i++) {
    if (p[i] !== p[0] + i) return false;
  }
  return true;
}

function parseLOD(r, lodAbs) {
  const primType = r.u32(lodAbs + 0x00);
  const idxFormat = r.u32(lodAbs + 0x04);
  const idxCount = r.u32(lodAbs + 0x08);
  const visCount = r.u16(lodAbs + 0x0C);
  const visAbs = r.relPtr(lodAbs + 0x10, r.i32(lodAbs + 0x10));
  const indexBufAbs = r.relPtr(lodAbs + 0x14, r.i32(lodAbs + 0x14));
  const skipVerts = r.u32(lodAbs + 0x18);
  return { primType, idxFormat, idxCount, visCount, visAbs, indexBufAbs, skipVerts };
}

function parseVisGroup(r, visAbs) {
  const offsetBytes = r.u32(visAbs + 0x00);
  const count = r.u32(visAbs + 0x04);
  return { offsetBytes, count };
}

function parseBufferHeader(r, bufAbs) {
  const sizeBytes = r.u32(bufAbs + 0x04);
  const stride = r.u16(bufAbs + 0x0C);
  const dataAbs = r.relPtr(bufAbs + 0x14, r.i32(bufAbs + 0x14));
  return { bufAbs, sizeBytes, stride, dataAbs };
}

// Some BFRES store a pointer to the buffer header rather than the header itself.
function resolveBufferHeaderMaybeIndirect(r, bufAbs) {
  const h = parseBufferHeader(r, bufAbs);
  const ok = inRange(r, h.dataAbs, 1) && h.sizeBytes > 0 && h.sizeBytes <= r.b.length && h.dataAbs < r.b.length;
  if (ok) return h;

  const rel = r.i32(bufAbs);
  const realAbs = r.relPtr(bufAbs, rel);
  const h2 = parseBufferHeader(r, realAbs);
  const ok2 = inRange(r, h2.dataAbs, 1) && h2.sizeBytes > 0 && h2.sizeBytes <= r.b.length && h2.dataAbs < r.b.length;
  return ok2 ? h2 : h;
}

function indexElemSize(idxFormat) {
  if (idxFormat === 4) return 2; // u16
  if (idxFormat === 9) return 4; // u32
  if (idxFormat === 2) return 1; // u8
  return 2;
}
function readIndexValue(r, ptr, elemSize) {
  if (elemSize === 2) return r.u16(ptr);
  if (elemSize === 4) return r.u32(ptr);
  return r.u8(ptr);
}

/* ============================== Vertex Decode ============================== */

function f16ToF32(h) {
  const s = (h >> 15) & 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}
function readF16(r, o) {
  const h = r.be ? r.b.readUInt16BE(o) : r.b.readUInt16LE(o);
  return f16ToF32(h);
}
function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }

function decodeNormal(fmt, r, base) {
  // common: s8x3
  if (fmt === 0x020A) {
    const x = r.b.readInt8(base) / 127;
    const y = r.b.readInt8(base + 1) / 127;
    const z = r.b.readInt8(base + 2) / 127;
    return [clamp(x, -1, 1), clamp(y, -1, 1), clamp(z, -1, 1)];
  }
  // packed 10_10_10_2-ish fallback
  const v = r.u32(base);
  const sx = (v << 22) >> 22;
  const sy = (v << 12) >> 22;
  const sz = (v << 2) >> 22;
  return [clamp(sx / 511, -1, 1), clamp(sy / 511, -1, 1), clamp(sz / 511, -1, 1)];
}

function decodeAttrib(r, base, fmt) {
  switch (fmt >>> 0) {
    case 0x0500: return { kind: 'u16', comps: 4, values: [r.u16(base), r.u16(base + 2), r.u16(base + 4), r.u16(base + 6)] };
    case 0x080F: return { kind: 'f32', comps: 3, values: [readF16(r, base), readF16(r, base + 2), readF16(r, base + 4)] };
    case 0x080D: return { kind: 'f32', comps: 2, values: [readF16(r, base), readF16(r, base + 2)] };
    case 0x0100: return { kind: 'u8',  comps: 4, values: [r.u8(base), r.u8(base + 1), r.u8(base + 2), r.u8(base + 3)] };
    case 0x000A: return { kind: 'u8',  comps: 4, values: [r.u8(base), r.u8(base + 1), r.u8(base + 2), r.u8(base + 3)] };
    case 0x020A:
    case 0x020B: return { kind: 'f32', comps: 3, values: decodeNormal(fmt >>> 0, r, base) };
    default: return { kind: 'unknown', comps: 0, values: [] };
  }
}

function classifyAttributes(fvtx) {
  const byName = new Map();
  for (const a of fvtx.attrs) if (a.name) byName.set(a.name, a);
  const byFmt = (fmt) => fvtx.attrs.filter(a => (a.format >>> 0) === (fmt >>> 0));

  const pos = byName.get('_p0') || byName.get('aPosition') || byFmt(0x080F)[0];
  const uv  = byName.get('_u0') || byName.get('TexCoord0') || byFmt(0x080D)[0];
  const nrm = byName.get('_n0') || byName.get('Normal') || byFmt(0x020B)[0] || byFmt(0x020A)[0];

  let joints = byName.get('_i0') || null;
  let weights = byName.get('_w0') || null;

  // common fallback: two u8x4 attributes
  if (!joints || !weights) {
    const u8x4 = byFmt(0x0100);
    if (u8x4.length >= 2) {
      joints = joints || u8x4[0];
      weights = weights || u8x4[1];
    }
  }

  // weights might show up as UNORM8x4
  if (!weights) {
    const unorm = byFmt(0x000A);
    if (unorm.length) weights = unorm[0];
  }

  return { pos, uv, nrm, joints, weights };
}

function readVertices(r, fvtx, wantSkin = true) {
  const cls = classifyAttributes(fvtx);
  if (!cls.pos) die(`FVTX @0x${fvtx.fvtxAbs.toString(16)}: no POSITION-like attribute`);

  const vcount = fvtx.vtxCount;

  const positions = new Float32Array(vcount * 3);
  const normals   = new Float32Array(vcount * 3);
  const uvs       = new Float32Array(vcount * 2);
  const joints    = new Uint8Array(vcount * 4);
  const weights   = new Float32Array(vcount * 4);

  const readAttr = (a, vi) => {
    if (!a) return null;
    const buf = fvtx.bufs[a.bufIndex];
    const base = buf.dataAbs + vi * buf.stride + a.elemOffset;
    return decodeAttrib(r, base, a.format);
  };

  const hasJoints = wantSkin && !!cls.joints;
  const hasWeights = hasJoints && !!cls.weights;
  const hasSkinAttrs = hasJoints;
  let maxJoint = 0;
  let maxWeightSum = 0;

  for (let i = 0; i < vcount; i++) {
    const p = readAttr(cls.pos, i);
    positions[i * 3 + 0] = p.values[0];
    positions[i * 3 + 1] = p.values[1];
    positions[i * 3 + 2] = p.values[2];

    if (!NO_NORMALS && cls.nrm) {
      const n = readAttr(cls.nrm, i);
      normals[i * 3 + 0] = n.values[0];
      normals[i * 3 + 1] = n.values[1];
      normals[i * 3 + 2] = n.values[2];
    }

    if (!NO_UV && cls.uv) {
      const t = readAttr(cls.uv, i);
      uvs[i * 2 + 0] = t.values[0];
      uvs[i * 2 + 1] = 1.0 - t.values[1];
    }

    if (hasSkinAttrs) {
      const j = readAttr(cls.joints, i);
      const raw = j.values;
      const j0 = raw[0] ?? 0;
      joints[i * 4 + 0] = j0;
      if (j0 > maxJoint) maxJoint = j0;

      if (hasWeights) {
        for (let k = 1; k < 4; k++) {
          const idx = raw[k] ?? 0;
          joints[i * 4 + k] = idx;
          if (idx > maxJoint) maxJoint = idx;
        }
        const w = readAttr(cls.weights, i);
        const a = w.values;
        const sum = (a[0] + a[1] + a[2] + a[3]) || 255;
        if (sum > maxWeightSum) maxWeightSum = sum;
        weights[i * 4 + 0] = a[0] / sum;
        weights[i * 4 + 1] = a[1] / sum;
        weights[i * 4 + 2] = a[2] / sum;
        weights[i * 4 + 3] = a[3] / sum;
      } else {
        // No weights attribute: assume rigid skin to joint0 only.
        joints[i * 4 + 1] = 0;
        joints[i * 4 + 2] = 0;
        joints[i * 4 + 3] = 0;
        weights[i * 4 + 0] = 1;
        weights[i * 4 + 1] = 0;
        weights[i * 4 + 2] = 0;
        weights[i * 4 + 3] = 0;
      }
    } else {
      // keep deterministic but we'll OMIT skin attrs entirely unless hasSkinAttrs is true
      joints[i * 4 + 0] = 0; joints[i * 4 + 1] = 0; joints[i * 4 + 2] = 0; joints[i * 4 + 3] = 0;
      weights[i * 4 + 0] = 1; weights[i * 4 + 1] = 0; weights[i * 4 + 2] = 0; weights[i * 4 + 3] = 0;
    }
  }

  if (DEBUG && hasSkinAttrs) {
    const wfmt = hasWeights ? `0x${cls.weights.format.toString(16)}` : 'none';
    console.log(`    [FVTX] skin attrs: joints fmt=0x${cls.joints.format.toString(16)} weights fmt=${wfmt} maxJoint=${maxJoint} maxWeightSum=${maxWeightSum}`);
  }

  return {
    positions, normals, uvs, joints, weights,
    hasNormals: !NO_NORMALS && !!cls.nrm,
    hasUVs: !NO_UV && !!cls.uv,
    hasSkin: hasSkinAttrs,
    hasWeights,
    maxJoint
  };
}

/* ============================ Skeleton / Matrices ========================== */

function ident4() {
  return [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
}

function quatNormalize(q) {
  const m = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0]/m, q[1]/m, q[2]/m, q[3]/m];
}

// glTF uses column-major matrices
function mat4FromTRS(t, q, s) {
  const [x,y,z,w] = quatNormalize(q);
  const [sx,sy,sz] = s;

  const xx=x*x, yy=y*y, zz=z*z;
  const xy=x*y, xz=x*z, yz=y*z;
  const wx=w*x, wy=w*y, wz=w*z;

  const m00 = (1 - 2*(yy+zz));
  const m01 = (2*(xy+wz));
  const m02 = (2*(xz-wy));

  const m10 = (2*(xy-wz));
  const m11 = (1 - 2*(xx+zz));
  const m12 = (2*(yz+wx));

  const m20 = (2*(xz+wy));
  const m21 = (2*(yz-wx));
  const m22 = (1 - 2*(xx+yy));

  return [
    m00*sx, m10*sy, m20*sz, 0,
    m01*sx, m11*sy, m21*sz, 0,
    m02*sx, m12*sy, m22*sz, 0,
    t[0],   t[1],   t[2],   1
  ];
}

function mat4Mul(a,b){
  const o = new Array(16);
  for (let c=0;c<4;c++){
    for (let r=0;r<4;r++){
      o[c*4+r]=
        a[0*4+r]*b[c*4+0]+
        a[1*4+r]*b[c*4+1]+
        a[2*4+r]*b[c*4+2]+
        a[3*4+r]*b[c*4+3];
    }
  }
  return o;
}

// Invert 4x4 (column-major). Returns null if singular.
function invertMat4(m) {
  const a00 = m[0], a01 = m[4], a02 = m[8],  a03 = m[12];
  const a10 = m[1], a11 = m[5], a12 = m[9],  a13 = m[13];
  const a20 = m[2], a21 = m[6], a22 = m[10], a23 = m[14];
  const a30 = m[3], a31 = m[7], a32 = m[11], a33 = m[15];

  const b00 = a00 * a11 - a10 * a01;
  const b01 = a00 * a21 - a20 * a01;
  const b02 = a00 * a31 - a30 * a01;
  const b03 = a10 * a21 - a20 * a11;
  const b04 = a10 * a31 - a30 * a11;
  const b05 = a20 * a31 - a30 * a21;
  const b06 = a02 * a13 - a12 * a03;
  const b07 = a02 * a23 - a22 * a03;
  const b08 = a02 * a33 - a32 * a03;
  const b09 = a12 * a23 - a22 * a13;
  const b10 = a12 * a33 - a32 * a13;
  const b11 = a22 * a33 - a32 * a23;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
  det = 1.0 / det;

  const out = new Array(16);
  out[0]  = ( a11 * b11 - a21 * b10 + a31 * b09) * det;
  out[4]  = (-a01 * b11 + a21 * b08 - a31 * b07) * det;
  out[8]  = ( a01 * b10 - a11 * b08 + a31 * b06) * det;
  out[12] = (-a01 * b09 + a11 * b07 - a21 * b06) * det;
  out[1]  = (-a10 * b11 + a20 * b10 - a30 * b09) * det;
  out[5]  = ( a00 * b11 - a20 * b08 + a30 * b07) * det;
  out[9]  = (-a00 * b10 + a10 * b08 - a30 * b06) * det;
  out[13] = ( a00 * b09 - a10 * b07 + a20 * b06) * det;
  out[2]  = ( a13 * b05 - a23 * b04 + a33 * b03) * det;
  out[6]  = (-a03 * b05 + a23 * b02 - a33 * b01) * det;
  out[10] = ( a03 * b04 - a13 * b02 + a33 * b00) * det;
  out[14] = (-a03 * b03 + a13 * b01 - a23 * b00) * det;
  out[3]  = (-a12 * b05 + a22 * b04 - a32 * b03) * det;
  out[7]  = ( a02 * b05 - a22 * b02 + a32 * b01) * det;
  out[11] = (-a02 * b04 + a12 * b02 - a32 * b00) * det;
  out[15] = ( a02 * b03 - a12 * b01 + a22 * b00) * det;
  return out;
}

/* =============================== FSKL Parsing ============================== */

function parseFSKL(r, fsklAbs) {
  if (!fsklAbs) return null;
  if (r.ascii(fsklAbs, 4) !== 'FSKL') return null;
  const boneCount = r.u16(fsklAbs + 0x08);
  const boneArrayAbsA = r.relPtr(fsklAbs + 0x10, r.i32(fsklAbs + 0x10));
  const boneArrayAbsB = r.relPtr(fsklAbs + 0x14, r.i32(fsklAbs + 0x14));
  const boneArrayCandidates = [boneArrayAbsA, boneArrayAbsB].filter((v, i, a) => v && a.indexOf(v) === i);
  // Prefer the candidate that looks like it contains name strings.
  let boneArrayAbs = boneArrayCandidates[0] || 0;
  if (boneArrayCandidates.length > 1) {
    const nameA = r.readRelStr(boneArrayAbsA);
    const nameB = r.readRelStr(boneArrayAbsB);
    if (isLikelyName(nameB) && !isLikelyName(nameA)) boneArrayAbs = boneArrayAbsB;
  }
  const invBindAbs = r.relPtr(fsklAbs + 0x18, r.i32(fsklAbs + 0x18)); // NOT trusted
  if (DEBUG) {
    console.log(`  FSKL @0x${fsklAbs.toString(16)} boneCount=${boneCount} boneArrayAbs=0x${boneArrayAbs.toString(16)} invBindAbs=0x${invBindAbs.toString(16)} head=${hex16(r, invBindAbs)} magic="${peekMagic(r, invBindAbs)}"`);
  }
  return { fsklAbs, boneCount, boneArrayAbs, boneArrayCandidates, invBindAbs };
}

function isLikelyName(s) {
  if (!s || s.length < 1 || s.length > 128) return false;
  return /^[\w\-./]+$/.test(s);
}

function guessBoneEntryLayout(r, fskl, boneArrayAbsOverride = null) {
  const entrySizes = [0x40, 0x44, 0x48, 0x4C, 0x50, 0x58, 0x60, 0x68, 0x70];
  const nameOffs   = [0x00, 0x04, 0x08, 0x0C, 0x10];
  const parentOffs = [
    { off: 0x07, size: 1 }, // common Wii U BFRES
    { off: 0x0A, size: 2 },
    { off: 0x0C, size: 2 },
    { off: 0x0E, size: 2 },
    { off: 0x10, size: 2 },
    { off: 0x12, size: 2 },
    { off: 0x14, size: 2 },
    { off: 0x16, size: 2 },
    { off: 0x18, size: 2 },
    { off: 0x1A, size: 2 },
  ];

  let best = null;
  const boneArrayAbs = boneArrayAbsOverride || fskl.boneArrayAbs;
  for (const entrySize of entrySizes) {
    for (const nameOff of nameOffs) {
      for (const parent of parentOffs) {
        let nameScore = 0, parentScore = 0;

        for (let i = 0; i < fskl.boneCount; i++) {
          const bo = boneArrayAbs + i * entrySize;
          if (!inRange(r, bo, entrySize)) { nameScore = -999; parentScore = -999; break; }

          const nm = r.readRelStr(bo + nameOff);
          if (isLikelyName(nm)) nameScore++;

          const p = parent.size === 1 ? r.i8(bo + parent.off) : r.i16(bo + parent.off);
          if (p >= -1 && p < fskl.boneCount) parentScore++;
        }

        const score = nameScore * 3 + parentScore;
        if (!best || score > best.score) best = { entrySize, nameOff, parentOff: parent.off, parentSize: parent.size, score };
      }
    }
  }
  return best;
}

// Find plausible transform representation inside a bone entry:
//  - MAT4 (16 float) within entry
//  - MAT3x4 (12 float) within entry
//  - TRS blocks (S vec3, R quat, T vec3) within entry
function findTransformsInEntry(r, fskl, layout) {
  const entrySize = layout.entrySize;

  function readFloats(bo, off, n) {
    if (off < 0 || off + n * 4 > entrySize) return null;
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      const v = r.f32(bo + off + i * 4);
      if (!Number.isFinite(v)) return null;
      out[i] = v;
    }
    return out;
  }

  function scoreMat4(m) {
    // prefer something that looks like a transform:
    // last row (row-major) OR last column (col-major) has [0,0,0,1]
    const rowMajorLast = Math.abs(m[12]) + Math.abs(m[13]) + Math.abs(m[14]) + Math.abs(m[15] - 1);
    const colMajorLast = Math.abs(m[3]) + Math.abs(m[7]) + Math.abs(m[11]) + Math.abs(m[15] - 1);
    const diag = Math.abs(m[0] - 1) + Math.abs(m[5] - 1) + Math.abs(m[10] - 1);
    const transCol = Math.hypot(m[12], m[13], m[14]);
    const transRow = Math.hypot(m[3], m[7], m[11]);
    // smaller is better
    return Math.min(rowMajorLast, colMajorLast) * 50 + diag * 10 + Math.min(transCol, transRow) * 0.01;
  }

  function scoreTRS(s, q, t) {
    const sErr = Math.abs(s[0] - 1) + Math.abs(s[1] - 1) + Math.abs(s[2] - 1);
    const qMag = Math.hypot(q[0], q[1], q[2], q[3]);
    const tMag = Math.hypot(t[0], t[1], t[2]);
    if (qMag < 1e-6 || qMag > 1000) return 1e12;
    if (tMag > 1e7) return 1e12;
    return sErr * 20 + Math.abs(qMag - 1) * 20 + Math.min(tMag, 10000) * 0.001;
  }

  function testTRS(sOff, rOff, tOff) {
    let ok = 0, score = 0;
    for (let i = 0; i < boneProbeCount; i++) {
      const bo = fskl.boneArrayAbs + i * entrySize;
      const s = readFloats(bo, sOff, 3);
      const q = readFloats(bo, rOff, 4);
      const t = readFloats(bo, tOff, 3);
      if (!s || !q || !t) continue;
      const sc = scoreTRS(s, q, t);
      if (sc >= 1e11) continue;
      ok++;
      score += sc;
    }
    return { ok, score: ok ? score / ok : 1e12 };
  }

  // Candidate offsets to scan (aligned to 4)
  const offs = [];
  for (let o = 0; o + 64 <= entrySize; o += 4) offs.push(o);

  // We score layouts based on multiple bones (not just bone0)
  const boneProbeCount = Math.min(fskl.boneCount, 8);

  let best = null;

  // Fast path: canonical Wii U BFRES TRS offsets (often S=0x14, R=0x20, T=0x30).
  if (entrySize >= 0x34) {
    const canon = testTRS(0x14, 0x20, 0x30);
    if (canon.ok >= Math.floor(boneProbeCount * 0.75) && canon.score < 0.05) {
      return { kind: 'trs', sOff: 0x14, rOff: 0x20, tOff: 0x30, ok: canon.ok, score: canon.score };
    }
  }

  // A) MAT4 in entry
  for (const off of offs) {
    let ok = 0, score = 0;
    for (let i = 0; i < boneProbeCount; i++) {
      const bo = fskl.boneArrayAbs + i * entrySize;
      const m = readFloats(bo, off, 16);
      if (!m) continue;
      ok++;
      score += scoreMat4(m);
    }
    if (ok >= Math.floor(boneProbeCount * 0.75)) {
      const cand = { kind: 'mat4', off, ok, score };
      if (!best || cand.score < best.score) best = cand;
    }
  }

  // B) MAT3x4 in entry (12 floats)
  for (let off = 0; off + 48 <= entrySize; off += 4) {
    let ok = 0, score = 0;
    for (let i = 0; i < boneProbeCount; i++) {
      const bo = fskl.boneArrayAbs + i * entrySize;
      const m12 = readFloats(bo, off, 12);
      if (!m12) continue;
      // expand to 4x4 (assume row-major 3x4 -> col-major later during conversion)
      const m = [
        m12[0], m12[4], m12[8],  0,
        m12[1], m12[5], m12[9],  0,
        m12[2], m12[6], m12[10], 0,
        m12[3], m12[7], m12[11], 1
      ];
      ok++;
      score += scoreMat4(m);
    }
    if (ok >= Math.floor(boneProbeCount * 0.75)) {
      const cand = { kind: 'mat3x4', off, ok, score };
      if (!best || cand.score < best.score) best = cand;
    }
  }

  // C) TRS in entry: scan a smaller grid to keep runtime sane
  for (let so = 0; so + 12 <= entrySize; so += 4) {
    for (let ro = so + 12; ro + 16 <= entrySize; ro += 4) {
      for (let to = ro + 16; to + 12 <= entrySize; to += 4) {
        let ok = 0, score = 0;
        for (let i = 0; i < boneProbeCount; i++) {
          const bo = fskl.boneArrayAbs + i * entrySize;
          const s = readFloats(bo, so, 3);
          const q = readFloats(bo, ro, 4);
          const t = readFloats(bo, to, 3);
          if (!s || !q || !t) continue;
          const sc = scoreTRS(s, q, t);
          if (sc >= 1e11) continue;
          ok++;
          score += sc;
        }
        if (ok >= Math.floor(boneProbeCount * 0.75)) {
          const cand = { kind: 'trs', sOff: so, rOff: ro, tOff: to, ok, score };
          if (!best || cand.score < best.score) best = cand;
        }
      }
    }
  }

  return best;
}

function scoreLocalMats(mats) {
  let score = 0;
  for (const m of mats) score += scoreMat4(m);
  return score / Math.max(1, mats.length);
}

function findExternalBindPose(r, fsklAbs, boneCount) {
  // Scan nearby memory for a contiguous array of bone matrices.
  // Wii U BFRES often stores bind pose arrays separate from bone entries.
  const scanStart = fsklAbs;
  const scanEnd = Math.min(r.b.length, fsklAbs + 0x4000);
  const needMat4 = boneCount * 16 * 4;
  const needMat3x4 = boneCount * 12 * 4;

  function readMat4Array(abs, transpose) {
    const mats = new Array(boneCount);
    for (let i = 0; i < boneCount; i++) {
      const base = abs + i * 64;
      const m = new Array(16);
      for (let j = 0; j < 16; j++) m[j] = r.f32(base + j * 4);
      if (transpose) {
        mats[i] = [
          m[0], m[4], m[8],  m[12],
          m[1], m[5], m[9],  m[13],
          m[2], m[6], m[10], m[14],
          m[3], m[7], m[11], m[15],
        ];
      } else {
        mats[i] = m;
      }
    }
    return mats;
  }

  function readMat3x4Array(abs, transpose) {
    const mats = new Array(boneCount);
    for (let i = 0; i < boneCount; i++) {
      const base = abs + i * 48;
      const m12 = new Array(12);
      for (let j = 0; j < 12; j++) m12[j] = r.f32(base + j * 4);
      const rm = [
        m12[0], m12[1], m12[2],  m12[3],
        m12[4], m12[5], m12[6],  m12[7],
        m12[8], m12[9], m12[10], m12[11],
        0,      0,      0,       1
      ];
      if (transpose) {
        mats[i] = [
          rm[0], rm[4], rm[8],  rm[12],
          rm[1], rm[5], rm[9],  rm[13],
          rm[2], rm[6], rm[10], rm[14],
          rm[3], rm[7], rm[11], rm[15],
        ];
      } else {
        mats[i] = rm;
      }
    }
    return mats;
  }

  let best = null;

  for (let off = 0; off + needMat4 <= scanEnd - scanStart; off += 4) {
    const abs = scanStart + off;
    const matsA = readMat4Array(abs, false);
    const matsB = readMat4Array(abs, true);
    const scoreA = scoreLocalMats(matsA);
    const scoreB = scoreLocalMats(matsB);
    const score = Math.min(scoreA, scoreB);
    const transpose = scoreB < scoreA;
    if (!best || score < best.score) best = { kind: 'mat4', abs, transpose, score };
  }

  for (let off = 0; off + needMat3x4 <= scanEnd - scanStart; off += 4) {
    const abs = scanStart + off;
    const matsA = readMat3x4Array(abs, false);
    const matsB = readMat3x4Array(abs, true);
    const scoreA = scoreLocalMats(matsA);
    const scoreB = scoreLocalMats(matsB);
    const score = Math.min(scoreA, scoreB);
    const transpose = scoreB < scoreA;
    if (!best || score < best.score) best = { kind: 'mat3x4', abs, transpose, score };
  }

  if (!best) return null;

  const mats = (best.kind === 'mat4')
    ? readMat4Array(best.abs, best.transpose)
    : readMat3x4Array(best.abs, best.transpose);

  return { ...best, mats };
}

function buildSkeleton(r, fskl) {
  if (!fskl || !fskl.boneCount) return null;

  const candidates = (fskl.boneArrayCandidates && fskl.boneArrayCandidates.length)
    ? fskl.boneArrayCandidates
    : [fskl.boneArrayAbs].filter(Boolean);

  let layout = null;
  let boneArrayAbs = fskl.boneArrayAbs;
  for (const cand of candidates) {
    const l = guessBoneEntryLayout(r, fskl, cand);
    if (!l) continue;
    if (!layout || l.score > layout.score) {
      layout = l;
      boneArrayAbs = cand;
    }
  }
  if (!layout) return null;
  if (DEBUG) console.log(`  [FSKL] boneArrayAbs=0x${boneArrayAbs.toString(16)} layout=${JSON.stringify(layout)}`);

  const names = new Array(fskl.boneCount);
  const parents = new Int16Array(fskl.boneCount);

  for (let i = 0; i < fskl.boneCount; i++) {
    const bo = boneArrayAbs + i * layout.entrySize;
    names[i] = r.readRelStr(bo + layout.nameOff) || `bone_${i}`;
    parents[i] = layout.parentSize === 1 ? r.i8(bo + layout.parentOff) : r.i16(bo + layout.parentOff);
  }

  // If forced static, still return bones for naming/weights validation but no transforms/IBMs
  if (FORCE_STATIC) {
    return { names, parents: Array.from(parents), localMats: names.map(() => ident4()), localTRS: null, invBind: null, globals: null, usable: false };
  }

  // Note: findTransformsInEntry needs the chosen bone array base; pass via fskl override
  const tf = findTransformsInEntry(r, { ...fskl, boneArrayAbs }, layout);
  if (!tf) {
    const ext = findExternalBindPose(r, fskl.fsklAbs, fskl.boneCount);
    if (!ext) {
      if (DEBUG) {
        const bo0 = fskl.boneArrayAbs;
        console.warn(`  [FSKL] no transform layout found (entrySize=0x${layout.entrySize.toString(16)} nameOff=0x${layout.nameOff.toString(16)} parentOff=0x${layout.parentOff.toString(16)}); bone0 head=${hex16(r, bo0)}`);
      } else {
        console.warn('  [FSKL] could not find bone transforms; exporting STATIC to avoid origami.');
      }
    return { names, parents: Array.from(parents), localMats: names.map(() => ident4()), localTRS: null, invBind: null, globals: null, usable: false };
    }

    if (DEBUG) console.log(`  [FSKL] external bind pose @0x${ext.abs.toString(16)} kind=${ext.kind} transpose=${ext.transpose} score=${ext.score.toFixed(2)}`);

    // Determine if ext.mats are LOCAL or GLOBAL by scoring local plausibility.
    const localsAsLocal = ext.mats;
    const globalsAsLocal = (() => {
      const globals = new Array(fskl.boneCount);
      for (let i = 0; i < fskl.boneCount; i++) {
        const p = parents[i];
        if (p >= 0 && p < fskl.boneCount && p !== i) globals[i] = mat4Mul(globals[p], localsAsLocal[i]);
        else globals[i] = localsAsLocal[i];
      }
      return globals;
    })();

    const localsIfGlobal = (() => {
      const locals = new Array(fskl.boneCount);
      for (let i = 0; i < fskl.boneCount; i++) {
        const p = parents[i];
        if (p >= 0 && p < fskl.boneCount && p !== i) {
          const invP = invertMat4(ext.mats[p]) || ident4();
          locals[i] = mat4Mul(invP, ext.mats[i]);
        } else {
          locals[i] = ext.mats[i];
        }
      }
      return locals;
    })();

    const scoreLocalAssumeLocal = scoreLocalMats(localsAsLocal);
    const scoreLocalAssumeGlobal = scoreLocalMats(localsIfGlobal);

    const matsAreLocal = scoreLocalAssumeLocal <= scoreLocalAssumeGlobal;
    if (DEBUG) console.log(`  [FSKL] ext bind pose assumption: ${matsAreLocal ? 'LOCAL' : 'GLOBAL'} (scores local=${scoreLocalAssumeLocal.toFixed(2)} global=${scoreLocalAssumeGlobal.toFixed(2)})`);

    const localMats = matsAreLocal ? localsAsLocal : localsIfGlobal;
    const globals = matsAreLocal ? globalsAsLocal : ext.mats;

    const invBind = new Float32Array(fskl.boneCount * 16);
    let bad = 0;
    for (let i = 0; i < fskl.boneCount; i++) {
      const inv = invertMat4(globals[i]) || ident4();
      for (let j = 0; j < 16; j++) {
        const v = inv[j];
        if (!Number.isFinite(v)) bad++;
        invBind[i * 16 + j] = Number.isFinite(v) ? v : (j % 5 === 0 ? 1 : 0);
      }
    }
    if (DEBUG) console.log(`  [FSKL] invBind computed from external pose badElems=${bad}`);

    return { names, parents: Array.from(parents), localMats, localTRS: null, invBind, globals, usable: true };
  }

  if (DEBUG) console.log(`  [FSKL] transform layout: ${JSON.stringify(tf)}`);

  const localMats = new Array(fskl.boneCount);
  const localTRS = tf.kind === 'trs' ? new Array(fskl.boneCount) : null;

  for (let i = 0; i < fskl.boneCount; i++) {
    const bo = fskl.boneArrayAbs + i * layout.entrySize;

    if (tf.kind === 'trs') {
      const s = [r.f32(bo + tf.sOff + 0), r.f32(bo + tf.sOff + 4), r.f32(bo + tf.sOff + 8)];
      const q = [r.f32(bo + tf.rOff + 0), r.f32(bo + tf.rOff + 4), r.f32(bo + tf.rOff + 8), r.f32(bo + tf.rOff + 12)];
      const t = [r.f32(bo + tf.tOff + 0), r.f32(bo + tf.tOff + 4), r.f32(bo + tf.tOff + 8)];
      localMats[i] = mat4FromTRS(t, q, s);
      if (localTRS) localTRS[i] = { t, q: quatNormalize(q), s };
    } else if (tf.kind === 'mat4') {
      // Read 16 floats; we don’t know if they’re row-major or col-major.
      // We interpret as row-major and convert to column-major by transposing.
      const m = new Array(16);
      for (let j = 0; j < 16; j++) m[j] = r.f32(bo + tf.off + j * 4);
      localMats[i] = [
        m[0], m[4], m[8],  m[12],
        m[1], m[5], m[9],  m[13],
        m[2], m[6], m[10], m[14],
        m[3], m[7], m[11], m[15],
      ];
    } else {
      // mat3x4: read 12 floats row-major then convert to column-major 4x4
      const m12 = new Array(12);
      for (let j = 0; j < 12; j++) m12[j] = r.f32(bo + tf.off + j * 4);
      // row-major 3x4:
      // [ r00 r01 r02 tx
      //   r10 r11 r12 ty
      //   r20 r21 r22 tz ]
      const rm = [
        m12[0], m12[1], m12[2],  m12[3],
        m12[4], m12[5], m12[6],  m12[7],
        m12[8], m12[9], m12[10], m12[11],
        0,      0,      0,       1
      ];
      // transpose to column-major
      localMats[i] = [
        rm[0], rm[4], rm[8],  rm[12],
        rm[1], rm[5], rm[9],  rm[13],
        rm[2], rm[6], rm[10], rm[14],
        rm[3], rm[7], rm[11], rm[15],
      ];
    }
  }

  // global bind matrices
  const globals = new Array(fskl.boneCount);
  for (let i = 0; i < fskl.boneCount; i++) {
    const p = parents[i];
    if (p >= 0 && p < fskl.boneCount && p !== i) globals[i] = mat4Mul(globals[p], localMats[i]);
    else globals[i] = localMats[i];
  }

  // inverseBindMatrices from globals
  const invBind = new Float32Array(fskl.boneCount * 16);
  let bad = 0;
  for (let i = 0; i < fskl.boneCount; i++) {
    const inv = invertMat4(globals[i]) || ident4();
    for (let j = 0; j < 16; j++) {
      const v = inv[j];
      if (!Number.isFinite(v)) bad++;
      invBind[i * 16 + j] = Number.isFinite(v) ? v : (j % 5 === 0 ? 1 : 0);
    }
  }
  if (DEBUG) console.log(`  [FSKL] invBind computed badElems=${bad}`);

  return { names, parents: Array.from(parents), localMats, localTRS, invBind, globals, usable: true };
}

/* =============================== GLB Writer ================================ */

class BinWriter {
  constructor() { this.parts = []; this.len = 0; }
  align(n = 4) {
    const pad = (n - (this.len % n)) % n;
    if (pad) this.push(Buffer.alloc(pad));
  }
  push(buf) { this.parts.push(buf); this.len += buf.length; }
  writeTypedArray(ta) {
    const buf = Buffer.from(ta.buffer, ta.byteOffset, ta.byteLength);
    const offset = this.len;
    this.push(buf);
    this.align(4);
    return { offset, length: buf.length };
  }
  toBuffer() { return Buffer.concat(this.parts, this.len); }
}

function glbFromGltf(gltf, bin) {
  const json = Buffer.from(JSON.stringify(gltf), 'utf8');
  const jsonPad = (4 - (json.length % 4)) % 4;
  const jsonChunk = Buffer.concat([json, Buffer.alloc(jsonPad, 0x20)]);

  const binPad = (4 - (bin.length % 4)) % 4;
  const binChunk = Buffer.concat([bin, Buffer.alloc(binPad, 0)]);

  const totalLen = 12 + 8 + jsonChunk.length + 8 + binChunk.length;
  const out = Buffer.alloc(totalLen);
  let o = 0;

  out.writeUInt32LE(0x46546C67, o); o += 4; // "glTF"
  out.writeUInt32LE(2, o); o += 4;
  out.writeUInt32LE(totalLen, o); o += 4;

  out.writeUInt32LE(jsonChunk.length, o); o += 4;
  out.writeUInt32LE(0x4E4F534A, o); o += 4; // JSON
  jsonChunk.copy(out, o); o += jsonChunk.length;

  out.writeUInt32LE(binChunk.length, o); o += 4;
  out.writeUInt32LE(0x004E4942, o); o += 4; // BIN
  binChunk.copy(out, o); o += binChunk.length;

  const declared = out.readUInt32LE(8);
  if (declared !== out.length) die(`GLB length mismatch: header=${declared} actual=${out.length}`);
  return out;
}

function componentType(ta) {
  if (ta instanceof Float32Array) return 5126;
  if (ta instanceof Uint32Array)  return 5125;
  if (ta instanceof Uint16Array)  return 5123;
  if (ta instanceof Uint8Array)   return 5121;
  die('Unsupported typed array for accessor');
}
function accessorTypeForComps(c) {
  return c === 1 ? 'SCALAR' : c === 2 ? 'VEC2' : c === 3 ? 'VEC3' : c === 4 ? 'VEC4' : 'SCALAR';
}
function computeMinMax(ta, comps) {
  const min = new Array(comps).fill(Number.POSITIVE_INFINITY);
  const max = new Array(comps).fill(Number.NEGATIVE_INFINITY);
  for (let i = 0; i < ta.length; i += comps) {
    for (let c = 0; c < comps; c++) {
      const v = ta[i + c];
      if (v < min[c]) min[c] = v;
      if (v > max[c]) max[c] = v;
    }
  }
  return { min, max };
}

function bakeRigidBindPose(verts, globals) {
  if (!globals || !verts || !verts.positions || !verts.joints) return false;
  const vcount = verts.positions.length / 3;
  const hasNormals = verts.hasNormals && verts.normals;
  for (let i = 0; i < vcount; i++) {
    const j = verts.joints[i * 4];
    const m = globals[j];
    if (!m) continue;
    const px = verts.positions[i * 3 + 0];
    const py = verts.positions[i * 3 + 1];
    const pz = verts.positions[i * 3 + 2];
    verts.positions[i * 3 + 0] = m[0] * px + m[4] * py + m[8]  * pz + m[12];
    verts.positions[i * 3 + 1] = m[1] * px + m[5] * py + m[9]  * pz + m[13];
    verts.positions[i * 3 + 2] = m[2] * px + m[6] * py + m[10] * pz + m[14];

    if (hasNormals) {
      const nx = verts.normals[i * 3 + 0];
      const ny = verts.normals[i * 3 + 1];
      const nz = verts.normals[i * 3 + 2];
      let x = m[0] * nx + m[4] * ny + m[8]  * nz;
      let y = m[1] * nx + m[5] * ny + m[9]  * nz;
      let z = m[2] * nx + m[6] * ny + m[10] * nz;
      const invLen = 1 / (Math.hypot(x, y, z) || 1);
      verts.normals[i * 3 + 0] = x * invLen;
      verts.normals[i * 3 + 1] = y * invLen;
      verts.normals[i * 3 + 2] = z * invLen;
    }
  }
  return true;
}

/* ================================== Main ================================== */

function main() {
  const input = argv.find(a => !a.startsWith('--'));
  if (!input) {
    console.error('Usage: node index.js input.bfres [outDir] [--debug] [--static] [--no-uv] [--no-normals] [--identity-bind]');
    process.exit(1);
  }
  const outDir = argv.find(a => !a.startsWith('--') && a !== input) || path.dirname(input);
  fs.mkdirSync(outDir, { recursive: true });

  const buf = fs.readFileSync(input);
  const be = detectEndian(buf);
  const r = new R(buf, be);

  const fres = parseFRES(r);
  console.log(`BFRES ${path.basename(input)} v${fres.version} endian=${be ? 'BE' : 'LE'} fileLen=0x${fres.fileLen.toString(16)}`);

  // Model group = slot 0
  const slot0rel = fres.groupRel[0];
  if (!slot0rel) die('No model index group (slot 0).');
  const modelGroupAbs = r.relPtr(0x20, slot0rel);
  const ig = parseIndexGroup(r, modelGroupAbs);

  const models = ig.named
    .map(e => ({ name: path.basename(e.name) || `model_${e.i}`, abs: e.dataAbs, magic: peekMagic(r, e.dataAbs) }))
    .filter(m => m.magic === 'FMDL');

  if (!models.length) die('No FMDL models found in slot 0.');

  for (const m of models) {
    const fmdl = parseFMDL(r, m.abs);
    const fvtxList = buildFvtxList(r, fmdl);
    if (DEBUG) {
      for (let i = 0; i < fvtxList.length; i++) {
        const fv = fvtxList[i];
        const attrs = fv.attrs.map(a => `${a.name || '?'} fmt=0x${(a.format >>> 0).toString(16)} buf=${a.bufIndex} off=${a.elemOffset}`).join(' | ');
        console.log(`  [FVTX ${i}] vtxCount=${fv.vtxCount} attrs: ${attrs}`);
      }
    }

    const shpIG = parseIndexGroup(r, fmdl.fshpGroupAbs);
    const shapes = shpIG.named
      .map(e => ({ name: path.basename(e.name) || `shape_${e.i}`, abs: e.dataAbs, magic: peekMagic(r, e.dataAbs) }))
      .filter(s => s.magic === 'FSHP');

    if (!shapes.length) {
      console.warn(`[${fmdl.name || m.name}] no FSHP shapes; skipping`);
      continue;
    }

    const fskl = parseFSKL(r, fmdl.fsklAbs);
    const skel = buildSkeleton(r, fskl);

    // Decide if we will export skinning:
    // - Must have a skeleton and it must be usable (i.e. we derived transforms+IBMs)
    const allowSkin = !!(skel && skel.usable);
    // Optionally force identity IBMs for debugging/compatibility.
    const identityBind = FORCE_IDENTITY_BIND;

    const binw = new BinWriter();
    const gltf = {
      asset: { version: '2.0', generator: 'bfres_to_glb_rewrite.js' },
      scene: 0,
      scenes: [{ nodes: [] }],
      nodes: [],
      meshes: [],
      buffers: [{ byteLength: 0 }],
      bufferViews: [],
      accessors: [],
      skins: [],
    };

    // ---------- Skeleton nodes + skin ----------
    let skinIndex = -1;
    let jointBase = -1;
    const rootJoints = [];
    if (skel && allowSkin) {
      jointBase = gltf.nodes.length;

      for (let i = 0; i < skel.names.length; i++) {
        if (identityBind) {
          gltf.nodes.push({ name: skel.names[i] });
          continue;
        }
        if (skel.localTRS && skel.localTRS[i]) {
          const t = skel.localTRS[i].t.map(v => Number.isFinite(v) ? v : 0);
          const q = skel.localTRS[i].q.map((v, j) => Number.isFinite(v) ? v : (j === 3 ? 1 : 0));
          const s = skel.localTRS[i].s.map(v => Number.isFinite(v) ? v : 1);
          gltf.nodes.push({ name: skel.names[i], translation: t, rotation: q, scale: s });
        } else {
          // Ensure JSON never contains null/NaN
          const mat = skel.localMats[i].map((v, j) => Number.isFinite(v) ? v : (j % 5 === 0 ? 1 : 0));
          gltf.nodes.push({ name: skel.names[i], matrix: mat });
        }
      }

      // parent->children (no self-parent)
      for (let i = 0; i < skel.parents.length; i++) {
        const p = skel.parents[i];
        if (p >= 0 && p < skel.parents.length && p !== i) {
          const parent = gltf.nodes[jointBase + p];
          parent.children = parent.children || [];
          parent.children.push(jointBase + i);
        }
      }

      // root joints: invalid parent OR self-parent
      for (let i = 0; i < skel.parents.length; i++) {
        const p = skel.parents[i];
        if (p < 0 || p >= skel.parents.length || p === i) {
          rootJoints.push(jointBase + i);
        }
      }

      const skinObj = { name: 'Armature', joints: skel.names.map((_, i) => jointBase + i) };

      // inverseBindMatrices accessor
      let invBindData = skel.invBind;
      if (identityBind) {
        const tmp = new Float32Array(skel.names.length * 16);
        for (let i = 0; i < skel.names.length; i++) {
          tmp.set([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1], i * 16);
        }
        invBindData = tmp;
      }
      const { offset, length } = binw.writeTypedArray(invBindData);
      const bv = gltf.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: length }) - 1;
      const invAcc = gltf.accessors.push({
        bufferView: bv,
        componentType: 5126,
        count: skel.names.length,
        type: 'MAT4',
      }) - 1;
      skinObj.inverseBindMatrices = invAcc;

      skinIndex = gltf.skins.push(skinObj) - 1;
    }

    // ---------- Geometry ----------
    const meshNodes = [];

    const writeAccessor = (ta, comps, opts = {}) => {
      const { offset, length } = binw.writeTypedArray(ta);
      const bv = gltf.bufferViews.push({
        buffer: 0,
        byteOffset: offset,
        byteLength: length,
        target: opts.target
      }) - 1;

      const acc = {
        bufferView: bv,
        componentType: componentType(ta),
        count: ta.length / comps,
        type: accessorTypeForComps(comps),
      };
      if (opts.minMax) Object.assign(acc, computeMinMax(ta, comps));
      if (opts.normalized) acc.normalized = true;
      return gltf.accessors.push(acc) - 1;
    };

    for (const sh of shapes) {
      const fshp = parseFSHP(r, sh.abs);
      if (fshp.lodCount < 1) continue;
      const fvtx = fvtxList[fshp.fvtxIndex];
      if (!fvtx) die(`FSHP "${sh.name}" references missing FVTX index ${fshp.fvtxIndex}`);

      const lod0 = parseLOD(r, fshp.lodArrayAbs);
      if (lod0.visCount < 1) continue;

      const vg0 = parseVisGroup(r, lod0.visAbs);
      const ib = resolveBufferHeaderMaybeIndirect(r, lod0.indexBufAbs);
      const elemSize = indexElemSize(lod0.idxFormat);

      let idxStart = ib.dataAbs + vg0.offsetBytes;
      let idxCount = vg0.count;

      const bufEnd = ib.dataAbs + ib.sizeBytes;
      const need = idxCount * elemSize;

      const visOk = inRange(r, idxStart, need) && (idxStart + need <= bufEnd);
      if (!visOk) {
        idxStart = ib.dataAbs;
        idxCount = lod0.idxCount;
        const need2 = idxCount * elemSize;
        if (!inRange(r, idxStart, need2) || (idxStart + need2 > bufEnd)) {
          die(`Index range invalid for "${sh.name}"`);
        }
      }

      // read indices + apply skipVerts
      let maxIndex = 0;
      const tmp = new Array(idxCount);
      for (let i = 0; i < idxCount; i++) {
        const v = readIndexValue(r, idxStart + i * elemSize, elemSize) + lod0.skipVerts;
        tmp[i] = v;
        if (v > maxIndex) maxIndex = v;
      }
      const idxU32 = maxIndex > 65535;
      const indices = idxU32 ? new Uint32Array(tmp) : new Uint16Array(tmp);

      // Vertex data: ask for skin only if skeleton is usable (otherwise we export static)
      const verts = readVertices(r, fvtx, allowSkin);

      // Optional joint remap via FSHP bone palette (Wii U BFRES sometimes uses a global offset).
      if (allowSkin && verts.hasSkin && skel) {
        const palette = guessBonePalette(r, fshp.fshpAbs, skel.names.length);
        if (palette && palette.length) {
          // Compute joint range for this shape using only referenced vertices.
          let minJoint = 255;
          let maxJoint = 0;
          if (verts.hasWeights) {
            for (let i = 0; i < indices.length; i++) {
              const vi = indices[i];
              const base = vi * 4;
              for (let k = 0; k < 4; k++) {
                const v = verts.joints[base + k];
                if (v < minJoint) minJoint = v;
                if (v > maxJoint) maxJoint = v;
              }
            }
          } else {
            for (let i = 0; i < indices.length; i++) {
              const vi = indices[i];
              const v = verts.joints[vi * 4];
              if (v < minJoint) minJoint = v;
              if (v > maxJoint) maxJoint = v;
            }
          }

          let applied = false;
          if (isContiguousPalette(palette)) {
            const offset = palette[0] - minJoint;
            if (offset >= 0 && maxJoint + offset < skel.names.length) {
              if (verts.hasWeights) {
                for (let i = 0; i < verts.joints.length; i++) {
                  const v = verts.joints[i];
                  verts.joints[i] = v + offset;
                }
              } else {
                // Rigid: only first joint component is meaningful.
                for (let v = 0; v < verts.positions.length / 3; v++) {
                  const base = v * 4;
                  verts.joints[base] = verts.joints[base] + offset;
                  verts.joints[base + 1] = 0;
                  verts.joints[base + 2] = 0;
                  verts.joints[base + 3] = 0;
                }
              }
              applied = true;
              if (DEBUG) console.log(`    [FSHP] applied joint offset ${offset} (palette len=${palette.length})`);
            }
          }

          if (!applied && maxJoint < palette.length) {
            // Fallback: treat joint indices as local palette indices.
            if (verts.hasWeights) {
              for (let i = 0; i < verts.joints.length; i++) {
                const idx = verts.joints[i];
                verts.joints[i] = palette[idx] ?? 0;
              }
            } else {
              for (let v = 0; v < verts.positions.length / 3; v++) {
                const base = v * 4;
                const idx = verts.joints[base];
                verts.joints[base] = palette[idx] ?? 0;
                verts.joints[base + 1] = 0;
                verts.joints[base + 2] = 0;
                verts.joints[base + 3] = 0;
              }
            }
            applied = true;
            if (DEBUG) console.log(`    [FSHP] applied bone palette len=${palette.length}`);
          }
        }
      }

      // Rigid skin (no weights): bake bind pose into vertices so pieces align with bones.
      if (allowSkin && verts.hasSkin && !verts.hasWeights && skel && skel.globals && !identityBind) {
        const baked = bakeRigidBindPose(verts, skel.globals);
        if (DEBUG && baked) console.log('    [Skin] baked rigid bind pose into vertices');
      }

      const posAcc = writeAccessor(verts.positions, 3, { target: 34962, minMax: true });
      const nrmAcc = verts.hasNormals ? writeAccessor(verts.normals, 3, { target: 34962 }) : null;
      const uvAcc  = verts.hasUVs     ? writeAccessor(verts.uvs, 2, { target: 34962 }) : null;

      // NOTE: only include JOINTS/WEIGHTS if verts.hasSkin is true AND skinIndex exists
      let jAcc = null, wAcc = null;
      if (skinIndex >= 0 && verts.hasSkin) {
        jAcc = writeAccessor(verts.joints, 4, { target: 34962 });
        wAcc = writeAccessor(verts.weights, 4, { target: 34962 });
      }

      const idxAcc = writeAccessor(indices, 1, { target: 34963 });

      const attrs = { POSITION: posAcc };
      if (nrmAcc !== null) attrs.NORMAL = nrmAcc;
      if (uvAcc !== null)  attrs.TEXCOORD_0 = uvAcc;
      if (jAcc !== null && wAcc !== null) {
        attrs.JOINTS_0 = jAcc;
        attrs.WEIGHTS_0 = wAcc;
      }

      const primitive = { mode: 4, attributes: attrs, indices: idxAcc };
      const meshIndex = gltf.meshes.push({ name: fshp.name || sh.name || fmdl.name || m.name, primitives: [primitive] }) - 1;
      const nodeIndex = gltf.nodes.push({
        name: fshp.name || sh.name || fmdl.name || m.name,
        mesh: meshIndex,
        ...(skinIndex >= 0 ? { skin: skinIndex } : {})
      }) - 1;
      meshNodes.push(nodeIndex);
    }
    if (skinIndex >= 0) {
      const armatureNode = gltf.nodes.push({ name: 'Armature', children: [...meshNodes, ...rootJoints] }) - 1;
      gltf.scenes[0].nodes.push(armatureNode);
    } else {
      gltf.scenes[0].nodes.push(...meshNodes);
    }

    const binBuf = binw.toBuffer();
    gltf.buffers[0].byteLength = binBuf.length;

    const outName = `${path.basename(input, path.extname(input))}_${(fmdl.name || m.name || 'model').replace(/[^\w.-]+/g, '_')}.glb`;
    const outPath = path.join(outDir, outName);
    fs.writeFileSync(outPath, glbFromGltf(gltf, binBuf));
    console.log(`Wrote ${outName}`);
  }
}

if (require.main === module) {
  try { main(); }
  catch (e) { console.error(e.stack || String(e)); process.exit(1); }
}

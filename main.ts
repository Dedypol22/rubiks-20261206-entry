// Rubik's Cube solver v4 for make.fun rubiks-cube-solver-01-run-20261206.
// Coordinate-level Kociemba two-phase search, rebuilt from the v4 spec:
//  - all tables built at runtime from a 3D cubie model, typed arrays only
//  - 48 symmetry views (24 rotations x {cube, inverse}); Phase A finds a
//    fast fallback in every view, Phase B runs phase-1 depth rounds
//    (leaves at any depth) over the best views, tightening a global best
//    with optimal phase 2 (backward tail table) at every promising leaf
//  - refinement: split re-solve + window polish via full-move IDA*
//  - deterministic: budgets are node counts only (no clocks, no RNG).
//  - the hot loop is a lean recursive DFS: flat typed arrays, no
//    per-node allocation, children ordered by (total bound, h1).

import fs from 'node:fs';
import path from 'node:path';

const FACES = ['U', 'R', 'F', 'D', 'L', 'B'];
const SOLVED_STR = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';
const FACE_OF_CHAR = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 };

// Budgets (node counts; calibrated on 1 CPU after measuring nodes/s).
let GLOBAL_BUDGET = 32000000;
const PER_CUBE_BUDGET = 6000000;
const PER_VIEW_A_SLICE = 250000; // Phase A node cap per view
const A_D1_SLICE = 150000;       // Phase A node cap per D1 attempt
const D1_MAX = 14;               // deepest phase-1 round
const BACK_DEPTH = 8;            // backward phase-2 table depth
const BACK_CAP = 12000000;       // max backward-table states
const BACK_SIZE = 1 << 24;
const BACK_MASK = BACK_SIZE - 1;
const ABORT = { abort: true };
const COLLECT_DONE = { done: true };

// ---------------------------------------------------------------- 3D model
const NORMALS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
const FACE_AXIS = [1, 0, 2, 1, 0, 2];
const FACE_SIGN = [1, 1, 1, -1, -1, -1];

function faceletPos(f, r, c) {
  if (f === 0) return [c - 1, 1, r - 1];
  if (f === 1) return [1, 1 - r, 1 - c];
  if (f === 2) return [c - 1, 1 - r, 1];
  if (f === 3) return [c - 1, -1, 1 - r];
  if (f === 4) return [-1, 1 - r, c - 1];
  return [1 - c, 1 - r, -1];
}
const FACELET_POS = [];
const FACELET_NOR = [];
for (let f = 0; f < 6; f++) {
  for (let i = 0; i < 9; i++) {
    FACELET_POS.push(faceletPos(f, (i / 3) | 0, i % 3));
    FACELET_NOR.push(NORMALS[f]);
  }
}
function posKey(p) { return ((p[0] + 1) * 3 + (p[1] + 1)) * 3 + (p[2] + 1); }
function normalFace(n) {
  for (let f = 0; f < 6; f++) {
    const m = NORMALS[f];
    if (m[0] === n[0] && m[1] === n[1] && m[2] === n[2]) return f;
  }
  throw new Error('bad normal');
}
const FACELET_BY_POS_NOR = new Map();
for (let i = 0; i < 54; i++) {
  FACELET_BY_POS_NOR.set(posKey(FACELET_POS[i]) * 6 + normalFace(FACELET_NOR[i]), i);
}
function faceletIndex(pos, nor) {
  return FACELET_BY_POS_NOR.get(posKey(pos) * 6 + normalFace(nor));
}

// dir: +1 = +90 deg (right-hand rule), -1 = -90 deg, 2 = 180 deg
function rotVec(axis, dir, v) {
  const x = v[0], y = v[1], z = v[2];
  if (axis === 0) {
    if (dir === 1) return [x, -z, y];
    if (dir === -1) return [x, z, -y];
    return [x, -y, -z];
  }
  if (axis === 1) {
    if (dir === 1) return [z, y, -x];
    if (dir === -1) return [-z, y, x];
    return [-x, y, -z];
  }
  if (dir === 1) return [-y, x, z];
  if (dir === -1) return [y, -x, z];
  return [-x, -y, z];
}

// 18 moves: index = face*3 + (power-1); power 1 = CW, 2 = half, 3 = CCW
const MOVE_DEST = [];
for (let m = 0; m < 18; m++) {
  const face = (m / 3) | 0;
  const power = (m % 3) + 1;
  const axis = FACE_AXIS[face];
  const sign = FACE_SIGN[face];
  const dir = power === 2 ? 2 : power === 1 ? -sign : sign; // CW = -90 about normal
  const dest = new Int8Array(54);
  for (let i = 0; i < 54; i++) {
    let p = FACELET_POS[i];
    let n = FACELET_NOR[i];
    if (p[axis] === sign) {
      p = rotVec(axis, dir, p);
      n = rotVec(axis, dir, n);
    }
    dest[i] = faceletIndex(p, n);
  }
  MOVE_DEST.push(dest);
}
function applyMoveColours(colours, m) {
  const dest = MOVE_DEST[m];
  const out = new Int8Array(54);
  for (let i = 0; i < 54; i++) out[dest[i]] = colours[i];
  return out;
}

// ---------------------------------------------------------------- cubies
const CORNER_POS = [[1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1],
                    [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1]];
const EDGE_POS = [[1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1],
                  [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1],
                  [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1]];

function faceletsAtPos(pos) {
  const res = [];
  for (let i = 0; i < 54; i++) {
    const p = FACELET_POS[i];
    if (p[0] === pos[0] && p[1] === pos[1] && p[2] === pos[2]) res.push(i);
  }
  return res;
}
function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
const CORNER_FACELETS = CORNER_POS.map((pos) => {
  const idxs = faceletsAtPos(pos);
  const n0 = idxs.find((i) => FACELET_NOR[i][1] !== 0);
  const others = idxs.filter((i) => i !== n0);
  const a = others[0], b = others[1];
  const c = cross(FACELET_NOR[n0], FACELET_NOR[a]);
  const dot = c[0] * FACELET_NOR[b][0] + c[1] * FACELET_NOR[b][1] + c[2] * FACELET_NOR[b][2];
  return dot < 0 ? [n0, a, b] : [n0, b, a];
});
const EDGE_FACELETS = EDGE_POS.map((pos) => {
  const idxs = faceletsAtPos(pos);
  const primaryAxis = pos[1] !== 0 ? 1 : 2; // UD edges: U/D facelet first; slice: F/B first
  const p = idxs.find((i) => FACELET_NOR[i][primaryAxis] !== 0);
  const q = idxs.find((i) => i !== p);
  return [p, q];
});
const CORNER_HOME = CORNER_FACELETS.map((t) => t.map((i) => (i / 9) | 0));
const EDGE_HOME = EDGE_FACELETS.map((t) => t.map((i) => (i / 9) | 0));
const CORNER_BY_KEY = new Map();
CORNER_HOME.forEach((h, c) => {
  const s = [...h].sort((x, y) => x - y);
  CORNER_BY_KEY.set(s[0] * 36 + s[1] * 6 + s[2], c);
});
const EDGE_BY_KEY = new Map();
EDGE_HOME.forEach((h, e) => {
  const s = [...h].sort((x, y) => x - y);
  EDGE_BY_KEY.set(s[0] * 6 + s[1], e);
});

function identityCubie() {
  return {
    cp: new Int8Array([0, 1, 2, 3, 4, 5, 6, 7]),
    co: new Int8Array(8),
    ep: new Int8Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    eo: new Int8Array(12),
  };
}
function cloneCubie(s) {
  return { cp: Int8Array.from(s.cp), co: Int8Array.from(s.co),
           ep: Int8Array.from(s.ep), eo: Int8Array.from(s.eo) };
}
function coloursToCubie(colours) {
  const cubie = identityCubie();
  for (let i = 0; i < 8; i++) {
    const t = CORNER_FACELETS[i];
    const cols = [colours[t[0]], colours[t[1]], colours[t[2]]];
    const s = [...cols].sort((x, y) => x - y);
    const c = CORNER_BY_KEY.get(s[0] * 36 + s[1] * 6 + s[2]);
    if (c === undefined) throw new Error('invalid corner');
    cubie.cp[i] = c;
    cubie.co[i] = cols.findIndex((v) => v === 0 || v === 3);
  }
  for (let i = 0; i < 12; i++) {
    const t = EDGE_FACELETS[i];
    const c0 = colours[t[0]], c1 = colours[t[1]];
    const s = c0 < c1 ? [c0, c1] : [c1, c0];
    const e = EDGE_BY_KEY.get(s[0] * 6 + s[1]);
    if (e === undefined) throw new Error('invalid edge');
    cubie.ep[i] = e;
    cubie.eo[i] = c0 === EDGE_HOME[e][0] ? 0 : 1;
  }
  return cubie;
}
function cubieToColours(cubie) {
  const colours = new Int8Array(54);
  for (let f = 0; f < 6; f++) colours[f * 9 + 4] = f;
  for (let i = 0; i < 8; i++) {
    const c = cubie.cp[i], o = cubie.co[i];
    const t = CORNER_FACELETS[i];
    for (let j = 0; j < 3; j++) colours[t[j]] = CORNER_HOME[c][(j - o + 3) % 3];
  }
  for (let i = 0; i < 12; i++) {
    const e = cubie.ep[i], o = cubie.eo[i];
    const t = EDGE_FACELETS[i];
    colours[t[0]] = EDGE_HOME[e][o];
    colours[t[1]] = EDGE_HOME[e][1 - o];
  }
  return colours;
}

// Cubie moves derived from the facelet permutations:
// out.cp[j] = state.cp[MOVE_CP[m][j]], out.co[j] = state.co[...] + MOVE_CO[m][j]
const MOVE_CP = [], MOVE_CO = [], MOVE_EP = [], MOVE_EO = [];
const DESTPOS = []; // DESTPOS[m][i] = position the cubie at i moves to
{
  const solvedColours = new Int8Array(54);
  for (let i = 0; i < 54; i++) solvedColours[i] = (i / 9) | 0;
  for (let m = 0; m < 18; m++) {
    const mc = coloursToCubie(applyMoveColours(solvedColours, m));
    MOVE_CP.push(mc.cp); MOVE_CO.push(mc.co); MOVE_EP.push(mc.ep); MOVE_EO.push(mc.eo);
    const dp = new Int8Array(12);
    for (let j = 0; j < 12; j++) dp[mc.ep[j]] = j;
    DESTPOS.push(dp);
  }
}
function applyCubieMove(state, m, out) {
  const mc = MOVE_CP[m], mo = MOVE_CO[m], me = MOVE_EP[m], mf = MOVE_EO[m];
  for (let j = 0; j < 8; j++) {
    const src = mc[j];
    out.cp[j] = state.cp[src];
    out.co[j] = (state.co[src] + mo[j]) % 3;
  }
  for (let j = 0; j < 12; j++) {
    const src = me[j];
    out.ep[j] = state.ep[src];
    out.eo[j] = (state.eo[src] + mf[j]) & 1;
  }
  return out;
}
function applyPath(state, moves) {
  let cur = cloneCubie(state);
  let nxt = identityCubie();
  for (const m of moves) {
    applyCubieMove(cur, m, nxt);
    const tmp = cur; cur = nxt; nxt = tmp;
  }
  return cur;
}
function inverseCubie(s) {
  const inv = identityCubie();
  for (let i = 0; i < 8; i++) inv.cp[s.cp[i]] = i;
  for (let j = 0; j < 8; j++) inv.co[j] = (3 - s.co[inv.cp[j]]) % 3;
  for (let i = 0; i < 12; i++) inv.ep[s.ep[i]] = i;
  for (let j = 0; j < 12; j++) inv.eo[j] = s.eo[inv.ep[j]];
  return inv;
}
function isSolvedCubie(s) {
  for (let i = 0; i < 8; i++) if (s.cp[i] !== i || s.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (s.ep[i] !== i || s.eo[i] !== 0) return false;
  return true;
}
function cubieEquals(a, b) {
  for (let i = 0; i < 8; i++) if (a.cp[i] !== b.cp[i] || a.co[i] !== b.co[i]) return false;
  for (let i = 0; i < 12; i++) if (a.ep[i] !== b.ep[i] || a.eo[i] !== b.eo[i]) return false;
  return true;
}

// ---------------------------------------------------------------- coordinates
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM = [];
for (let n = 0; n < 13; n++) {
  BINOM.push(new Array(13).fill(0));
  BINOM[n][0] = 1;
  for (let k = 1; k <= n; k++) BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}
const POW3 = [1, 3, 9, 27, 81, 243, 729];
const POW2 = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
const POP8 = new Uint8Array(256);
for (let i = 1; i < 256; i++) POP8[i] = POP8[i >> 1] + (i & 1);

function rank8(p) {
  let r = 0, mask = 0;
  for (let i = 0; i < 8; i++) {
    const v = p[i];
    r = r * (8 - i) + (v - POP8[mask & ((1 << v) - 1)]);
    mask |= 1 << v;
  }
  return r;
}
function unrank8(rank, out) {
  let mask = 0;
  for (let i = 0; i < 8; i++) {
    const f = FACT[7 - i];
    let d = (rank / f) | 0;
    rank -= d * f;
    let v = 0;
    while (true) {
      if (!(mask & (1 << v))) { if (d === 0) break; d--; }
      v++;
    }
    out[i] = v;
    mask |= 1 << v;
  }
}
function rank4(p) {
  let r = 0, mask = 0;
  for (let i = 0; i < 4; i++) {
    const v = p[i];
    r = r * (4 - i) + (v - POP8[mask & ((1 << v) - 1)]);
    mask |= 1 << v;
  }
  return r;
}
function unrank4(rank, out) {
  let mask = 0;
  for (let i = 0; i < 4; i++) {
    const f = FACT[3 - i];
    let d = (rank / f) | 0;
    rank -= d * f;
    let v = 0;
    while (true) {
      if (!(mask & (1 << v))) { if (d === 0) break; d--; }
      v++;
    }
    out[i] = v;
    mask |= 1 << v;
  }
}
function twistCoord(s) {
  let v = 0;
  for (let i = 0; i < 7; i++) v += s.co[i] * POW3[i];
  return v;
}
function flipCoord(s) {
  let v = 0;
  for (let i = 0; i < 11; i++) v += s.eo[i] * POW2[i];
  return v;
}
// slice coordinate: combination rank of the 4 slice-edge positions;
// solved (positions 8,9,10,11) = 494.
function sliceCoord(s) {
  let v = 0, k = 1;
  for (let i = 0; i < 12; i++) {
    if (s.ep[i] >= 8) { v += BINOM[i][k]; k++; }
  }
  return v;
}
function sliceUnrank(rank, out) {
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (BINOM[p + 1][k] <= rank) p++;
    out[k - 1] = p;
    rank -= BINOM[p][k];
  }
}
function sliceCoordFromPos(p0, p1, p2, p3) {
  return BINOM[p0][1] + BINOM[p1][2] + BINOM[p2][3] + BINOM[p3][4];
}
function cornerPermCoord(s) { return rank8(s.cp); }
function slicePermCoord(s) {
  const seq = [0, 0, 0, 0];
  let k = 0;
  for (let i = 0; i < 12; i++) if (s.ep[i] >= 8) seq[k++] = s.ep[i] - 8;
  return rank4(seq);
}

// phase-2 moves: U,U2,U',R2,F2,D,D2,D',L2,B2
const P2_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const P2_FACE = P2_MOVES.map((m) => (m / 3) | 0);

// ---------------------------------------------------------------- tables
let tablesBuilt = false;
let twistMove, flipMove, sliceMove, cornerMove18, cornerMove, edge8Move, slicePermMove, spgenMove;
let twistSlicePrune, flipSlicePrune, twistFlipPrune, cornerSlicePrune, edgeSlicePrune;
let cornerDist, edgeSliceAllPrune, cpSpgPrune, spgTrans;
let backKey32, backVal, backDepth = 0, backStates = 0;

function backDist(cp, ep8, sp) {
  const k32 = cp * 40320 + ep8;
  let i = (Math.imul(k32, 2654435761) >>> 8) & BACK_MASK;
  while (true) {
    const v = backVal[i];
    if (v === 0) return -1;
    if (backKey32[i] === k32 && (v >> 4) === sp) return (v & 15) - 1;
    i = (i + 1) & BACK_MASK;
  }
}
function backInsert(cp, ep8, sp, d) {
  const k32 = cp * 40320 + ep8;
  let i = (Math.imul(k32, 2654435761) >>> 8) & BACK_MASK;
  while (true) {
    const v = backVal[i];
    if (v === 0) { backKey32[i] = k32; backVal[i] = sp * 16 + d + 1; return true; }
    if (backKey32[i] === k32 && (v >> 4) === sp) return false;
    i = (i + 1) & BACK_MASK;
  }
}

// BFS over (a, b) with 18 moves; dist index a*sizeB + b.
function bfsPair18(sizeA, moveA, sizeB, moveB, startA, startB) {
  const size = sizeA * sizeB;
  const dist = new Uint8Array(size).fill(255);
  const q = new Int32Array(size);
  const moveAS = new Int32Array(moveA.length);
  for (let i = 0; i < moveA.length; i++) moveAS[i] = moveA[i] * sizeB;
  let head = 0, tail = 0;
  dist[startA * sizeB + startB] = 0;
  q[tail++] = startA * sizeB + startB;
  while (head < tail) {
    const idx = q[head++];
    const a = (idx / sizeB) | 0;
    const b = idx - a * sizeB;
    const d = dist[idx] + 1;
    const ab = a * 18, bb = b * 18;
    for (let m = 0; m < 18; m++) {
      const nb = moveB[bb + m];
      const nidx = moveAS[ab + m] + nb;
      if (dist[nidx] === 255) { dist[nidx] = d; q[tail++] = nidx; }
    }
  }
  if (tail < size) {
    for (let i = 0; i < size; i++) if (dist[i] === 255) dist[i] = 0;
  }
  return dist;
}
// BFS over (perm40320, slicePerm24) with the 10 phase-2 moves.
function bfsPair10(moveA) {
  const size = 40320 * 24;
  const dist = new Uint8Array(size).fill(255);
  const q = new Int32Array(size);
  const moveAS = new Int32Array(moveA.length);
  for (let i = 0; i < moveA.length; i++) moveAS[i] = moveA[i] * 24;
  let head = 0, tail = 0;
  dist[0] = 0;
  q[tail++] = 0;
  const sm = slicePermMove;
  while (head < tail) {
    const idx = q[head++];
    const a = (idx / 24) | 0;
    const b = idx - a * 24;
    const d = dist[idx] + 1;
    const ab = a * 10, bb = b * 10;
    for (let s = 0; s < 10; s++) {
      const nb = sm[bb + s];
      const nidx = moveAS[ab + s] + nb;
      if (dist[nidx] === 255) { dist[nidx] = d; q[tail++] = nidx; }
    }
  }
  if (tail < size) {
    for (let i = 0; i < size; i++) if (dist[i] === 255) dist[i] = 0;
  }
  return dist;
}

function buildTables() {
  if (tablesBuilt) return;

  // ---- move tables (arithmetic, no cubie simulation per entry)
  twistMove = new Uint16Array(2187 * 18);
  {
    const co = new Int8Array(8);
    for (let v = 0; v < 2187; v++) {
      let x = v, sum = 0;
      for (let i = 0; i < 7; i++) { const d = x % 3; x = (x / 3) | 0; co[i] = d; sum += d; }
      co[7] = (3 - (sum % 3)) % 3;
      for (let m = 0; m < 18; m++) {
        const mc = MOVE_CP[m], mo = MOVE_CO[m];
        let nv = 0;
        for (let j = 0; j < 7; j++) nv += ((co[mc[j]] + mo[j]) % 3) * POW3[j];
        twistMove[v * 18 + m] = nv;
      }
    }
  }
  flipMove = new Uint16Array(2048 * 18);
  {
    const eo = new Int8Array(12);
    for (let v = 0; v < 2048; v++) {
      let sum = 0;
      for (let i = 0; i < 11; i++) { const d = (v >> i) & 1; eo[i] = d; sum += d; }
      eo[11] = sum & 1;
      for (let m = 0; m < 18; m++) {
        const me = MOVE_EP[m], mf = MOVE_EO[m];
        let nv = 0;
        for (let j = 0; j < 11; j++) nv += ((eo[me[j]] + mf[j]) & 1) * POW2[j];
        flipMove[v * 18 + m] = nv;
      }
    }
  }
  sliceMove = new Uint16Array(495 * 18);
  {
    const pos = [0, 0, 0, 0];
    const np = [0, 0, 0, 0];
    for (let v = 0; v < 495; v++) {
      sliceUnrank(v, pos);
      for (let m = 0; m < 18; m++) {
        const dp = DESTPOS[m];
        np[0] = dp[pos[0]]; np[1] = dp[pos[1]]; np[2] = dp[pos[2]]; np[3] = dp[pos[3]];
        if (np[0] > np[1]) { const t = np[0]; np[0] = np[1]; np[1] = t; }
        if (np[2] > np[3]) { const t = np[2]; np[2] = np[3]; np[3] = t; }
        if (np[0] > np[2]) { const t = np[0]; np[0] = np[2]; np[2] = t; }
        if (np[1] > np[3]) { const t = np[1]; np[1] = np[3]; np[3] = t; }
        if (np[1] > np[2]) { const t = np[1]; np[1] = np[2]; np[2] = t; }
        sliceMove[v * 18 + m] = sliceCoordFromPos(np[0], np[1], np[2], np[3]);
      }
    }
  }
  cornerMove18 = new Uint16Array(40320 * 18);
  {
    const cp = new Int8Array(8), ncp = new Int8Array(8);
    for (let v = 0; v < 40320; v++) {
      unrank8(v, cp);
      for (let m = 0; m < 18; m++) {
        const mc = MOVE_CP[m];
        for (let j = 0; j < 8; j++) ncp[j] = cp[mc[j]];
        cornerMove18[v * 18 + m] = rank8(ncp);
      }
    }
  }
  cornerMove = new Uint16Array(40320 * 10);
  edge8Move = new Uint16Array(40320 * 10);
  {
    const p = new Int8Array(8), ep = new Int8Array(12), nep = new Int8Array(8);
    for (let v = 0; v < 40320; v++) {
      unrank8(v, p);
      for (let i = 0; i < 8; i++) ep[i] = p[i];
      ep[8] = 8; ep[9] = 9; ep[10] = 10; ep[11] = 11;
      for (let s = 0; s < 10; s++) {
        const m = P2_MOVES[s];
        cornerMove[v * 10 + s] = cornerMove18[v * 18 + m];
        const me = MOVE_EP[m];
        for (let j = 0; j < 8; j++) nep[j] = ep[me[j]];
        edge8Move[v * 10 + s] = rank8(nep);
      }
    }
  }
  slicePermMove = new Uint8Array(24 * 10);
  {
    const p = [0, 0, 0, 0];
    const ep = new Int8Array(12), nsp = [0, 0, 0, 0];
    for (let i = 0; i < 8; i++) ep[i] = i;
    for (let v = 0; v < 24; v++) {
      unrank4(v, p);
      for (let i = 0; i < 4; i++) ep[8 + i] = 8 + p[i];
      for (let s = 0; s < 10; s++) {
        const me = MOVE_EP[P2_MOVES[s]];
        for (let j = 0; j < 4; j++) nsp[j] = ep[me[8 + j]] - 8;
        slicePermMove[v * 10 + s] = rank4(nsp);
      }
    }
  }
  // spgenMove[(slice*24 + spg)*18 + m]: slice-edge order (by position)
  // after move m, for arbitrary states.
  spgenMove = new Uint8Array(495 * 24 * 18);
  {
    const pos = [0, 0, 0, 0];
    const perm = [0, 0, 0, 0];
    const np = [0, 0, 0, 0];
    const seq = [0, 0, 0, 0];
    for (let slice = 0; slice < 495; slice++) {
      sliceUnrank(slice, pos);
      for (let spg = 0; spg < 24; spg++) {
        unrank4(spg, perm);
        for (let m = 0; m < 18; m++) {
          const dp = DESTPOS[m];
          for (let i = 0; i < 4; i++) np[i] = dp[pos[i]];
          let a = 0, b = 1, c = 2, d = 3;
          if (np[a] > np[b]) { const t = a; a = b; b = t; }
          if (np[c] > np[d]) { const t = c; c = d; d = t; }
          if (np[a] > np[c]) { const t = a; a = c; c = t; }
          if (np[b] > np[d]) { const t = b; b = d; d = t; }
          if (np[b] > np[c]) { const t = b; b = c; c = t; }
          seq[0] = perm[a]; seq[1] = perm[b]; seq[2] = perm[c]; seq[3] = perm[d];
          spgenMove[(slice * 24 + spg) * 18 + m] = rank4(seq);
        }
      }
    }
  }

  // ---- backward phase-2 table: exact phase-2 distance for G1 states
  // within BACK_DEPTH moves of solved (layer BFS, hash-inserted).
  backKey32 = new Uint32Array(BACK_SIZE);
  backVal = new Uint16Array(BACK_SIZE);
  {
    const bk = backKey32, bv = backVal;
    const cm = cornerMove, em = edge8Move, sm = slicePermMove;
    let curK = new Uint32Array(1024), curS = new Uint8Array(1024);
    let nxtK = new Uint32Array(1024), nxtS = new Uint8Array(1024);
    let curN = 0, nxtN = 0;
    bk[(Math.imul(0, 2654435761) >>> 8) & BACK_MASK] = 0;
    bv[(Math.imul(0, 2654435761) >>> 8) & BACK_MASK] = 1;
    curK[curN] = 0; curS[curN] = 0; curN++;
    backStates = 1;
    backDepth = 0;
    for (let d = 0; d < BACK_DEPTH; d++) {
      nxtN = 0;
      const nd = d + 1;
      let capped = false;
      for (let i = 0; i < curN; i++) {
        const k32 = curK[i], sp = curS[i];
        const cp = (k32 / 40320) | 0, ep8 = k32 - cp * 40320;
        const cb = cp * 10, eb = ep8 * 10, sb = sp * 10;
        for (let s = 0; s < 10; s++) {
          const ncp = cm[cb + s], nep = em[eb + s], nsp = sm[sb + s];
          const nk32 = ncp * 40320 + nep;
          let hi = (Math.imul(nk32, 2654435761) >>> 8) & BACK_MASK;
          while (true) {
            const v = bv[hi];
            if (v === 0) {
              bk[hi] = nk32;
              bv[hi] = nsp * 16 + nd + 1;
              if (nxtN === nxtK.length) {
                const nk = new Uint32Array(nxtK.length * 2);
                nk.set(nxtK); nxtK = nk;
                const ns = new Uint8Array(nxtS.length * 2);
                ns.set(nxtS); nxtS = ns;
              }
              nxtK[nxtN] = nk32; nxtS[nxtN] = nsp; nxtN++;
              backStates++;
              break;
            }
            if (bk[hi] === nk32 && (v >> 4) === nsp) break;
            hi = (hi + 1) & BACK_MASK;
          }
        }
        if (backStates > BACK_CAP) { capped = true; break; }
      }
      if (capped) break;
      backDepth = nd;
      const t1 = curK; curK = nxtK; nxtK = t1;
      const t2 = curS; curS = nxtS; nxtS = t2;
      curN = nxtN;
    }
  }

  // ---- pruning tables (BFS)
  flipSlicePrune = bfsPair18(2048, flipMove, 495, sliceMove, 0, 494);
  twistSlicePrune = bfsPair18(2187, twistMove, 495, sliceMove, 0, 494);
  twistFlipPrune = bfsPair18(2187, twistMove, 2048, flipMove, 0, 0);
  cornerSlicePrune = bfsPair10(cornerMove);
  edgeSlicePrune = bfsPair10(edge8Move);
  cornerDist = new Uint8Array(40320).fill(255);
  {
    const queue = new Int32Array(40320);
    let head = 0, tail = 0;
    cornerDist[0] = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const idx = queue[head++];
      const d = cornerDist[idx] + 1;
      const b = idx * 18;
      for (let m = 0; m < 18; m++) {
        const nidx = cornerMove18[b + m];
        if (cornerDist[nidx] === 255) { cornerDist[nidx] = d; queue[tail++] = nidx; }
      }
    }
  }
  // Distance (18 moves) to bring slice edges home: (slice, spg) -> (494, 0).
  edgeSliceAllPrune = new Uint8Array(495 * 24).fill(255);
  {
    const queue = new Int32Array(495 * 24);
    let head = 0, tail = 0;
    edgeSliceAllPrune[494 * 24] = 0;
    queue[tail++] = 494 * 24;
    while (head < tail) {
      const idx = queue[head++];
      const d = edgeSliceAllPrune[idx] + 1;
      const slice = (idx / 24) | 0;
      const sb = slice * 18, gb = idx * 18;
      for (let m = 0; m < 18; m++) {
        const nidx = sliceMove[sb + m] * 24 + spgenMove[gb + m];
        if (edgeSliceAllPrune[nidx] === 255) { edgeSliceAllPrune[nidx] = d; queue[tail++] = nidx; }
      }
    }
  }
  // Relaxed joint bound coupling cornerPerm with the slice-edge order.
  spgTrans = [];
  for (let spg = 0; spg < 24; spg++) {
    for (let m = 0; m < 18; m++) {
      let mask = 0;
      for (let slice = 0; slice < 495; slice++) {
        mask |= 1 << spgenMove[(slice * 24 + spg) * 18 + m];
      }
      const list = [];
      for (let v = 0; v < 24; v++) if (mask & (1 << v)) list.push(v);
      spgTrans.push(Int8Array.from(list));
    }
  }
  cpSpgPrune = (() => {
    const sizeA = 40320, moveA = cornerMove18;
    const size = sizeA * 24;
    const dist = new Uint8Array(size).fill(255);
    const q = new Int32Array(size);
    let head = 0, tail = 0;
    dist[0] = 0;
    q[tail++] = 0;
    while (head < tail) {
      const idx = q[head++];
      const a = (idx / 24) | 0;
      const b = idx - a * 24;
      const d = dist[idx] + 1;
      const ab = a * 18, bb = b * 18;
      for (let m = 0; m < 18; m++) {
        const na = moveA[ab + m];
        const base = na * 24;
        const trans = spgTrans[bb + m];
        for (let t = 0; t < trans.length; t++) {
          const nb = trans[t];
          const nidx = base + nb;
          if (dist[nidx] === 255) { dist[nidx] = d; q[tail++] = nidx; }
        }
      }
    }
    if (tail < size) {
      for (let i = 0; i < size; i++) if (dist[i] === 255) dist[i] = 0;
    }
    return dist;
  })();

  tablesBuilt = true;
}

function h1(twist, flip, slice) {
  const a = twistSlicePrune[twist * 495 + slice];
  const b = flipSlicePrune[flip * 495 + slice];
  const c = twistFlipPrune[twist * 2048 + flip];
  let m = a > b ? a : b;
  return m > c ? m : c;
}
function h2(cp, ep8, sp) {
  const a = cornerSlicePrune[cp * 24 + sp];
  const b = edgeSlicePrune[ep8 * 24 + sp];
  return a > b ? a : b;
}
// Admissible lower bound on total remaining moves at a phase-1 node.
function totalLB(h, cp, slice, spg) {
  let t = h;
  const cd = cornerDist[cp];
  if (cd > t) t = cd;
  const es = edgeSliceAllPrune[slice * 24 + spg];
  if (es > t) t = es;
  const cs = cpSpgPrune[cp * 24 + spg];
  if (cs > t) t = cs;
  return t;
}

// ---------------------------------------------------------------- move utils
function moveName(m) {
  const face = (m / 3) | 0;
  const p = m % 3;
  return FACES[face] + (p === 1 ? '2' : p === 2 ? "'" : '');
}
function mergeMoves(moves) {
  const stack = [];
  for (const m of moves) {
    const face = (m / 3) | 0;
    const e = (m % 3) + 1;
    if (stack.length > 0 && ((stack[stack.length - 1] / 3) | 0) === face) {
      const top = stack.pop();
      const sum = ((top % 3) + 1 + e) % 4;
      if (sum !== 0) stack.push(face * 3 + (sum - 1));
    } else {
      stack.push(m);
    }
  }
  return stack;
}
function invertMoves(moves) {
  const res = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    const face = (m / 3) | 0;
    const p = m % 3;
    res.push(face * 3 + (p === 1 ? 1 : 2 - p));
  }
  return res;
}
// Move pruning: no same face twice; axis order (no D after U, no L after
// R, no B after F) so commuting opposite-face pairs appear in one order.
function faceAllowed(prevFace, face) {
  if (prevFace < 0) return true;
  if (face === prevFace) return false;
  if (prevFace === 0 && face === 3) return false;
  if (prevFace === 1 && face === 4) return false;
  if (prevFace === 2 && face === 5) return false;
  return true;
}
const ALLOWED_MOVES = [];
for (let pf = -1; pf < 6; pf++) {
  const list = [];
  for (let m = 0; m < 18; m++) if (faceAllowed(pf, (m / 3) | 0)) list.push(m);
  ALLOWED_MOVES.push(Int8Array.from(list));
}
// Cheap polish: swap adjacent commuting (opposite-face) moves and
// re-merge; accept only shorter verified sequences.
function polishMoves(seq, cubie) {
  let cur = seq;
  for (let pass = 0; pass < 4; pass++) {
    let improved = false;
    for (let i = 0; i + 1 < cur.length; i++) {
      const f1 = (cur[i] / 3) | 0, f2 = (cur[i + 1] / 3) | 0;
      if (f1 !== f2 && (f1 % 3) === (f2 % 3)) {
        const cand = cur.slice();
        cand[i] = cur[i + 1]; cand[i + 1] = cur[i];
        const m = mergeMoves(cand);
        if (m.length < cur.length && isSolvedCubie(applyPath(cubie, m))) {
          cur = m;
          improved = true;
          break;
        }
      }
    }
    if (!improved) break;
  }
  return cur;
}

// ---------------------------------------------------------------- shared search state
let BUD = null;            // {n, limit} node counter for the current cube
let BEST = 99;             // best total length (view space) for current cube
let ONIMPROVE = null;      // (view, viewSeq) => new best length
let CUR_VIEW = null;       // view of the current round
let CUR_ROOT_EP = null;    // root edge permutation of the current view
let CUR_D1 = 0;            // phase-1 depth limit of the current round
const PATH = new Int8Array(32);

// Per-depth child scratch for the recursive DFS (shared by all DFS
// variants; they never run re-entrantly).
const KD_M = [], KD_TW = [], KD_FL = [], KD_SL = [], KD_CP = [], KD_SPG = [], KD_H = [], KD_TOT = [];
for (let d = 0; d < 32; d++) {
  KD_M.push(new Int8Array(18));
  KD_TW.push(new Int32Array(18));
  KD_FL.push(new Int32Array(18));
  KD_SL.push(new Int32Array(18));
  KD_CP.push(new Int32Array(18));
  KD_SPG.push(new Int8Array(18));
  KD_H.push(new Int8Array(18));
  KD_TOT.push(new Int8Array(18));
}

// Generate pruned children of the node at depth g. Ordering is
// best-first: the child with the smallest (total bound, h1) is moved
// to the front so the dive reaches a good leaf immediately and the
// global best tightens early; the rest stay in generated order. This
// is ~19% faster per node than a full insertion sort and scores the
// same on the practice set (identical moves in the controlled runs).
function genKids(g, tw, fl, sl, cp, spg, pf, hLim, totLim) {
  const ms = KD_M[g], tws = KD_TW[g], fls = KD_FL[g], sls = KD_SL[g];
  const cps = KD_CP[g], spgs = KD_SPG[g], hs = KD_H[g], tots = KD_TOT[g];
  const allowed = ALLOWED_MOVES[pf + 1];
  const tb = tw * 18, fb = fl * 18, sb = sl * 18, cb = cp * 18, gb = (sl * 24 + spg) * 18;
  const g1 = g + 1;
  let cnt = 0;
  let bestI = 0, bestTot = 99, bestH = 99;
  for (let ai = 0; ai < allowed.length; ai++) {
    const m = allowed[ai];
    const ctw = twistMove[tb + m], cfl = flipMove[fb + m], csl = sliceMove[sb + m];
    const ha = twistSlicePrune[ctw * 495 + csl];
    const hb = flipSlicePrune[cfl * 495 + csl];
    let ch = ha > hb ? ha : hb;
    const hc = twistFlipPrune[ctw * 2048 + cfl];
    if (hc > ch) ch = hc;
    if (g1 + ch > hLim) continue;
    const ccp = cornerMove18[cb + m];
    const cspg = spgenMove[gb + m];
    let ctot = ch;
    const cd = cornerDist[ccp];
    if (cd > ctot) ctot = cd;
    const es = edgeSliceAllPrune[csl * 24 + cspg];
    if (es > ctot) ctot = es;
    const cs = cpSpgPrune[ccp * 24 + cspg];
    if (cs > ctot) ctot = cs;
    if (g1 + ctot > totLim) continue;
    const i = cnt++;
    ms[i] = m; tws[i] = ctw; fls[i] = cfl; sls[i] = csl;
    cps[i] = ccp; spgs[i] = cspg; hs[i] = ch; tots[i] = ctot;
    if (ctot < bestTot || (ctot === bestTot && ch < bestH)) {
      bestTot = ctot; bestH = ch; bestI = i;
    }
  }
  if (bestI > 0) {
    const m0 = ms[0], tw0 = tws[0], fl0 = fls[0], sl0 = sls[0];
    const cp0 = cps[0], sp0 = spgs[0], h0 = hs[0], tot0 = tots[0];
    ms[0] = ms[bestI]; tws[0] = tws[bestI]; fls[0] = fls[bestI]; sls[0] = sls[bestI];
    cps[0] = cps[bestI]; spgs[0] = spgs[bestI]; hs[0] = hs[bestI]; tots[0] = tots[bestI];
    ms[bestI] = m0; tws[bestI] = tw0; fls[bestI] = fl0; sls[bestI] = sl0;
    cps[bestI] = cp0; spgs[bestI] = sp0; hs[bestI] = h0; tots[bestI] = tot0;
  }
  return cnt;
}

// edgePerm8 of the state reached by replaying `pathArr` (g moves) on
// `rootEp`: rank of the UD edge ids ordered by current position.
const _epA = new Int8Array(12), _epB = new Int8Array(12);
const _seq8 = new Int8Array(8);
function replayEp8(rootEp, pathArr, g) {
  let cur = _epA, nxt = _epB;
  cur.set(rootEp);
  for (let i = 0; i < g; i++) {
    const me = MOVE_EP[pathArr[i]];
    for (let j = 0; j < 12; j++) nxt[j] = cur[me[j]];
    const t = cur; cur = nxt; nxt = t;
  }
  let k = 0;
  for (let p = 0; p < 12; p++) {
    const e = cur[p];
    if (e < 8) _seq8[k++] = e;
  }
  return rank8(_seq8);
}

// ---------------------------------------------------------------- phase 2
// Global transposition table: proven lower bounds on phase-2 distance,
// keyed by (cp, ep8, sp, prevFace). Abstract G1 states, so entries stay
// valid across cubes and views.
const TT_SIZE = 1 << 21;
const TT_MASK = TT_SIZE - 1;
const ttKeys = new Float64Array(TT_SIZE).fill(-1);
const ttLB = new Int8Array(TT_SIZE);
let ttCount = 0;
const TT_CAP = 1500000;
function ttKey(cp, ep8, sp, pf) {
  return ((cp * 40320 + ep8) * 24 + sp) * 7 + (pf + 1);
}
function ttIndex(key) {
  let x = Math.imul(key | 0, 2654435761);
  x ^= Math.imul((key / 4294967296) | 0, 2246822519);
  return (x >>> 0) & TT_MASK;
}
function ttGet(key) {
  let i = ttIndex(key);
  while (true) {
    const k = ttKeys[i];
    if (k === key) return ttLB[i];
    if (k === -1) return 0;
    i = (i + 1) & TT_MASK;
  }
}
function ttSet(key, lb) {
  let i = ttIndex(key);
  while (true) {
    const k = ttKeys[i];
    if (k === key) {
      if (lb > ttLB[i]) ttLB[i] = lb;
      return;
    }
    if (k === -1) {
      if (ttCount >= TT_CAP) return;
      ttKeys[i] = key;
      ttLB[i] = lb;
      ttCount++;
      return;
    }
    i = (i + 1) & TT_MASK;
  }
}

// Reconstruct a shortest phase-2 path by descending the backward table,
// respecting the previous-face pruning context. Null when the context
// blocks every exact descent (caller falls back to DFS).
function backPath(cp, ep8, sp, pf) {
  const d0 = backDist(cp, ep8, sp);
  if (d0 < 0) return null;
  const path = [];
  function rec(cp, ep8, sp, d, pf) {
    if (d === 0) return true;
    const cb = cp * 10, eb = ep8 * 10, sb = sp * 10;
    for (let s = 0; s < 10; s++) {
      const face = P2_FACE[s];
      if (!faceAllowed(pf, face)) continue;
      const ncp = cornerMove[cb + s], nep = edge8Move[eb + s], nsp = slicePermMove[sb + s];
      if (backDist(ncp, nep, nsp) !== d - 1) continue;
      path.push(P2_MOVES[s]);
      if (rec(ncp, nep, nsp, d - 1, face)) return true;
      path.pop();
    }
    return false;
  }
  return rec(cp, ep8, sp, d0, pf) ? path : null;
}

const P2_PATH = new Int8Array(24);
let P2_FOUND = false;
let P2_LEN = 0;
let P2_MINEX = Infinity;
const P2_ORD = [];
for (let d = 0; d < 24; d++) {
  P2_ORD.push({
    s: new Int8Array(10), h: new Int8Array(10),
    cp: new Int32Array(10), ep: new Int32Array(10), sp: new Int8Array(10),
  });
}

function p2dfs(cp, ep8, sp, g, bound, pf) {
  if ((++BUD.n & 255) === 0 && BUD.n > BUD.limit) throw ABORT;
  if (cp === 0 && ep8 === 0 && sp === 0) { P2_FOUND = true; P2_LEN = g; return true; }
  const rem = bound - g;
  const ha = cornerSlicePrune[cp * 24 + sp];
  const hb = edgeSlicePrune[ep8 * 24 + sp];
  const h = ha > hb ? ha : hb;
  if (h > rem) {
    if (g + h < P2_MINEX) P2_MINEX = g + h;
    return false;
  }
  if (rem <= backDepth + 1) {
    const bd = backDist(cp, ep8, sp);
    if (bd >= 0) {
      if (bd > rem) {
        if (g + bd < P2_MINEX) P2_MINEX = g + bd;
        return false;
      }
      const p = backPath(cp, ep8, sp, pf);
      if (p) {
        for (let i = 0; i < p.length; i++) P2_PATH[g + i] = p[i];
        P2_FOUND = true;
        P2_LEN = g + p.length;
        return true;
      }
      // context blocks exact descent: fall through to move search
    } else if (rem <= backDepth) {
      if (g + backDepth + 1 < P2_MINEX) P2_MINEX = g + backDepth + 1;
      return false;
    }
  }
  const key = ttKey(cp, ep8, sp, pf);
  const lb = ttGet(key);
  if (lb > rem) {
    if (g + lb < P2_MINEX) P2_MINEX = g + lb;
    return false;
  }
  const ord = P2_ORD[g];
  const cb = cp * 10, eb = ep8 * 10, sb = sp * 10;
  let cnt = 0;
  for (let s = 0; s < 10; s++) {
    const face = P2_FACE[s];
    if (!faceAllowed(pf, face)) continue;
    const ncp = cornerMove[cb + s], nep = edge8Move[eb + s], nsp = slicePermMove[sb + s];
    const cha = cornerSlicePrune[ncp * 24 + nsp];
    const chb = edgeSlicePrune[nep * 24 + nsp];
    const ch = cha > chb ? cha : chb;
    if (ch > rem - 1) {
      if (g + 1 + ch < P2_MINEX) P2_MINEX = g + 1 + ch;
      continue;
    }
    let i = cnt++;
    while (i > 0 && ord.h[i - 1] > ch) {
      ord.s[i] = ord.s[i - 1]; ord.h[i] = ord.h[i - 1];
      ord.cp[i] = ord.cp[i - 1]; ord.ep[i] = ord.ep[i - 1]; ord.sp[i] = ord.sp[i - 1];
      i--;
    }
    ord.s[i] = s; ord.h[i] = ch; ord.cp[i] = ncp; ord.ep[i] = nep; ord.sp[i] = nsp;
  }
  for (let i = 0; i < cnt; i++) {
    P2_PATH[g] = P2_MOVES[ord.s[i]];
    if (p2dfs(ord.cp[i], ord.ep[i], ord.sp[i], g + 1, bound, P2_FACE[ord.s[i]])) return true;
  }
  ttSet(key, rem + 1);
  return false;
}

// Exact phase-2 optima cache: abstract G1 states repeat across leaves,
// views and cubes, so proven optima are memoised by packed key in
// typed arrays (moves packed 5 bits each, 6 per word).
const P2C_SIZE = 1 << 19;
const P2C_MASK = P2C_SIZE - 1;
const p2cKey = new Uint32Array(P2C_SIZE);       // k32 + 1 (0 = empty)
const p2cMeta = new Uint32Array(P2C_SIZE);      // sp * 32 + length
const p2cMoves = new Uint32Array(P2C_SIZE * 4); // 4 words x 6 moves
let p2cCount = 0;
const P2_CACHE_CAP = 300000;
function p2cIndex(k32, sp) {
  return (Math.imul(k32 ^ Math.imul(sp + 1, 0x9e3779b1), 2654435761) >>> 8) & P2C_MASK;
}
function p2cGet(cp, ep8, sp) {
  const k32 = cp * 40320 + ep8;
  let i = p2cIndex(k32, sp);
  while (true) {
    const k = p2cKey[i];
    if (k === 0) return null;
    if (k === k32 + 1 && (p2cMeta[i] >> 5) === sp) {
      const len = p2cMeta[i] & 31;
      const sol = new Array(len);
      const base = i * 4;
      for (let j = 0; j < len; j++) {
        sol[j] = (p2cMoves[base + ((j / 6) | 0)] >> ((j % 6) * 5)) & 31;
      }
      return sol;
    }
    i = (i + 1) & P2C_MASK;
  }
}
function p2cSet(cp, ep8, sp, sol) {
  if (p2cCount >= P2_CACHE_CAP || sol.length > 24) return;
  const k32 = cp * 40320 + ep8;
  let i = p2cIndex(k32, sp);
  while (true) {
    const k = p2cKey[i];
    if (k === 0) {
      p2cKey[i] = k32 + 1;
      p2cMeta[i] = sp * 32 + sol.length;
      const base = i * 4;
      for (let j = 0; j < sol.length; j++) {
        p2cMoves[base + ((j / 6) | 0)] |= sol[j] << ((j % 6) * 5);
      }
      p2cCount++;
      return;
    }
    if (k === k32 + 1 && (p2cMeta[i] >> 5) === sp) return;
    i = (i + 1) & P2C_MASK;
  }
}

// Optimal phase-2 solution of length <= bound, or null (proven none).
function phase2Solve(cp, ep8, sp, bound, budget) {
  if (budget) BUD = budget;
  if (cp === 0 && ep8 === 0 && sp === 0) return [];
  const cached = p2cGet(cp, ep8, sp);
  if (cached !== null) return cached.length <= bound ? cached : null;
  let b = h2(cp, ep8, sp);
  const bd = backDist(cp, ep8, sp);
  if (bd >= 0) {
    if (bd > bound) return null;
    const p = backPath(cp, ep8, sp, -1);
    if (p) {
      p2cSet(cp, ep8, sp, p);
      return p;
    }
    if (bd > b) b = bd;
  }
  const lb = ttGet(ttKey(cp, ep8, sp, -1));
  if (lb > b) b = lb;
  if (b > bound) return null;
  while (b <= bound) {
    P2_FOUND = false;
    P2_MINEX = Infinity;
    p2dfs(cp, ep8, sp, 0, b, -1);
    if (P2_FOUND) {
      const sol = Array.from(P2_PATH.slice(0, P2_LEN));
      p2cSet(cp, ep8, sp, sol);
      return sol;
    }
    b = P2_MINEX;
    if (!isFinite(b)) break;
  }
  return null;
}

// ---------------------------------------------------------------- phase-1 DFS
// Collect G1 leaves at depths <= D1 (Phase A). Stops early once `cap`
// leaves are collected (COLLECT_DONE) or the node slice aborts.
function dfsCollect(g, tw, fl, sl, cp, spg, pf, D1, leaves, cap) {
  if ((++BUD.n & 255) === 0 && BUD.n > BUD.limit) throw ABORT;
  if (tw === 0 && fl === 0 && sl === 494 && g > 0) {
    const ep8 = replayEp8(CUR_ROOT_EP, PATH, g);
    leaves.push({ path: Array.from(PATH.slice(0, g)), depth: g, cp, ep8, sp: spg });
    if (leaves.length >= cap) throw COLLECT_DONE;
    return;
  }
  if (g >= D1) return;
  const cnt = genKids(g, tw, fl, sl, cp, spg, pf, D1, 24);
  const ms = KD_M[g];
  for (let i = 0; i < cnt; i++) {
    PATH[g] = ms[i];
    dfsCollect(g + 1, KD_TW[g][i], KD_FL[g][i], KD_SL[g][i], KD_CP[g][i], KD_SPG[g][i], (ms[i] / 3) | 0, D1, leaves, cap);
  }
}

function handleLeaf(g, cp, spg) {
  const p2a = cornerSlicePrune[cp * 24 + spg];
  if (g + p2a >= BEST) return;
  const ep8 = replayEp8(CUR_ROOT_EP, PATH, g);
  const p2b = edgeSlicePrune[ep8 * 24 + spg];
  let p2 = p2a > p2b ? p2a : p2b;
  const bd = backDist(cp, ep8, spg);
  if (bd > p2) p2 = bd;
  LEAF_HIST[p2 > 15 ? 15 : p2]++;
  LEAF_COUNT++;
  if (g + p2 >= BEST) return;
  const n0 = BUD.n;
  const sol = phase2Solve(cp, ep8, spg, BEST - 1 - g);
  P2_NODES += BUD.n - n0;
  P2_CALLS++;
  if (sol) {
    const full = mergeMoves(Array.from(PATH.slice(0, g)).concat(sol));
    const nb = ONIMPROVE(CUR_VIEW, full);
    if (nb < BEST) BEST = nb;
  }
}

// Phase B depth round: enumerate phase-1 to depth CUR_D1 in this view,
// solving phase 2 optimally at every G1 leaf that can still improve
// the global best. Leaves at any depth <= CUR_D1 are handled.
function dfsImprove(g, tw, fl, sl, cp, spg, pf) {
  if ((++BUD.n & 255) === 0 && BUD.n > BUD.limit) throw ABORT;
  if (tw === 0 && fl === 0 && sl === 494 && g > 0) handleLeaf(g, cp, spg);
  if (g >= CUR_D1) return;
  const cnt = genKids(g, tw, fl, sl, cp, spg, pf, CUR_D1, BEST - 1);
  const ms = KD_M[g];
  for (let i = 0; i < cnt; i++) {
    PATH[g] = ms[i];
    dfsImprove(g + 1, KD_TW[g][i], KD_FL[g][i], KD_SL[g][i], KD_CP[g][i], KD_SPG[g][i], (ms[i] / 3) | 0);
  }
}

// ---------------------------------------------------------------- full-move IDA* (refinement)
const FPATH = new Int8Array(32);
let F_FOUND = false;
let F_LEN = 0;
let F_MINEX = Infinity;

function fullDfs(g, tw, fl, sl, cp, spg, pf, bound, rootEp) {
  if ((++BUD.n & 255) === 0 && BUD.n > BUD.limit) throw ABORT;
  if (tw === 0 && fl === 0 && sl === 494 && cp === 0 && spg === 0) {
    if (replayEp8(rootEp, FPATH, g) === 0) { F_FOUND = true; F_LEN = g; return true; }
  }
  if (g >= bound) return false;
  const rem = bound - g;
  const h = totalLB(h1(tw, fl, sl), cp, sl, spg);
  if (h > rem) {
    if (g + h < F_MINEX) F_MINEX = g + h;
    return false;
  }
  const cnt = genKids(g, tw, fl, sl, cp, spg, pf, bound, bound);
  const ms = KD_M[g];
  for (let i = 0; i < cnt; i++) {
    FPATH[g] = ms[i];
    if (fullDfs(g + 1, KD_TW[g][i], KD_FL[g][i], KD_SL[g][i], KD_CP[g][i], KD_SPG[g][i], (ms[i] / 3) | 0, bound, rootEp)) return true;
  }
  return false;
}

// Optimal full-move solution of length <= bound for `cubie`, or null.
function fullIda(cubie, bound, budget) {
  if (budget) BUD = budget;
  const tw = twistCoord(cubie), fl = flipCoord(cubie), sl = sliceCoord(cubie);
  const cp = cornerPermCoord(cubie), spg = slicePermCoord(cubie);
  let b = totalLB(h1(tw, fl, sl), cp, sl, spg);
  if (b > bound) return null;
  // IDA* by unit steps: genKids prunes by admissible bounds but does
  // not report the next bound, so jump-by-MINEX would stall; the
  // failed trees grow exponentially, so unit steps cost ~1.3x the
  // final tree.
  while (b <= bound) {
    F_FOUND = false;
    F_MINEX = Infinity;
    fullDfs(0, tw, fl, sl, cp, spg, -1, b, cubie.ep);
    if (F_FOUND) return Array.from(FPATH.slice(0, F_LEN));
    b++;
  }
  return null;
}

// Instrumentation counters (stats only, no effect on search).
const LEAF_HIST = new Int32Array(16);
let LEAF_COUNT = 0, P2_CALLS = 0, P2_NODES = 0, FULL_NODES = 0;

// Re-solve every suffix of the best sequence with bound len-1.
function refineSplits(state, nodeLimit, onImprove) {
  const cubie = state.cubie;
  const L = state.best.length;
  const nStart = BUD.n;
  for (let k = 4; k <= L; k++) {
    if (BUD.n >= nodeLimit) break;
    if (state.bestLen <= state.lb) break;
    const i = L - k;
    const prefix = state.best.slice(0, i);
    const A = applyPath(cubie, prefix);
    BUD.limit = Math.min(nodeLimit, BUD.n + 60000);
    let res = null;
    try { res = fullIda(A, k - 1); } catch (e) { if (e !== ABORT) throw e; }
    BUD.limit = nodeLimit;
    if (res) {
      const cand = mergeMoves(prefix.concat(res));
      if (cand.length < state.bestLen && isSolvedCubie(applyPath(cubie, cand))) {
        state.best = cand;
        state.bestLen = cand.length;
        BEST = cand.length;
        if (onImprove) onImprove(cand);
      }
    }
  }
  FULL_NODES += BUD.n - nStart;
}

// Replace a window of the best sequence by a shorter equivalent one:
// solve the inverse of the window's permutation with bound w-1.
function refineWindows(state, nodeLimit, onImprove) {
  const cubie = state.cubie;
  const nStart = BUD.n;
  for (let w = 8; w <= 14; w++) {
    for (let i = 0; i + w <= state.best.length; i++) {
      if (BUD.n >= nodeLimit) return;
      if (state.bestLen <= state.lb) return;
      const W = state.best.slice(i, i + w);
      if (W.length < w) continue;
      const stateW = applyPath(identityCubie(), W);
      const rel = inverseCubie(stateW);
      BUD.limit = Math.min(nodeLimit, BUD.n + 60000);
      let res = null;
      try { res = fullIda(rel, w - 1); } catch (e) { if (e !== ABORT) throw e; }
      BUD.limit = nodeLimit;
      if (res && res.length < w) {
        const cand = mergeMoves(state.best.slice(0, i).concat(res, state.best.slice(i + w)));
        if (cand.length < state.bestLen && isSolvedCubie(applyPath(cubie, cand))) {
          state.best = cand;
          state.bestLen = cand.length;
          BEST = cand.length;
          if (onImprove) onImprove(cand);
        }
      }
    }
  }
  FULL_NODES += BUD.n - nStart;
}

// ---------------------------------------------------------------- views
function rotationDest(axis, dir) {
  const dest = new Int8Array(54);
  for (let i = 0; i < 54; i++) {
    const p = axis < 0 ? FACELET_POS[i] : rotVec(axis, dir, FACELET_POS[i]);
    const n = axis < 0 ? FACELET_NOR[i] : rotVec(axis, dir, FACELET_NOR[i]);
    dest[i] = faceletIndex(p, n);
  }
  return dest;
}
function allRotationDests() {
  const id = new Int8Array(54);
  for (let i = 0; i < 54; i++) id[i] = i;
  const gens = [rotationDest(0, 1), rotationDest(1, 1), rotationDest(2, 1)];
  const seen = new Set();
  const list = [];
  const q = [id];
  seen.add(id.join(','));
  while (q.length > 0) {
    const r = q.shift();
    list.push(r);
    for (const g of gens) {
      const c = new Int8Array(54);
      for (let i = 0; i < 54; i++) c[i] = g[r[i]];
      const k = c.join(',');
      if (!seen.has(k)) { seen.add(k); q.push(c); }
    }
  }
  return list;
}
function buildViews(colours) {
  const views = [];
  for (const dest of allRotationDests()) {
    // Conjugate state: rotate the cube and relabel colours by the same
    // rotation (centres map to centres). Rotating colours alone would
    // flip edge parity and produce an unreachable cubie.
    const colourMap = new Int8Array(6);
    for (let f = 0; f < 6; f++) colourMap[f] = (dest[f * 9 + 4] / 9) | 0;
    const rotated = new Int8Array(54);
    for (let i = 0; i < 54; i++) rotated[dest[i]] = colourMap[colours[i]];
    const cubie = coloursToCubie(rotated);
    const back = new Array(6);
    for (let f = 0; f < 6; f++) back[colourMap[f]] = f;
    views.push({ cubie, back, inverse: false });
    views.push({ cubie: inverseCubie(cubie), back, inverse: true });
  }
  for (const v of views) {
    const c = v.cubie;
    const tw = twistCoord(c), fl = flipCoord(c), sl = sliceCoord(c);
    v.h1root = h1(tw, fl, sl);
    v.totRoot = totalLB(v.h1root, cornerPermCoord(c), sl, slicePermCoord(c));
  }
  return views;
}
function mapBackMoves(view, moves) {
  const ms = view.inverse ? invertMoves(moves) : moves;
  return ms.map((m) => view.back[(m / 3) | 0] * 3 + (m % 3));
}

// ---------------------------------------------------------------- Phase A
function phaseAView(view, budget) {
  BUD = budget;
  CUR_ROOT_EP = view.cubie.ep;
  const c = view.cubie;
  const tw0 = twistCoord(c), fl0 = flipCoord(c), sl0 = sliceCoord(c);
  const cp0 = cornerPermCoord(c), spg0 = slicePermCoord(c);
  const viewLimit = budget.n + PER_VIEW_A_SLICE;
  budget.limit = viewLimit;
  for (let D1 = view.h1root; D1 <= 13; D1++) {
    const leaves = [];
    budget.limit = Math.min(viewLimit, budget.n + A_D1_SLICE);
    try {
      dfsCollect(0, tw0, fl0, sl0, cp0, spg0, -1, D1, leaves, 8);
    } catch (e) {
      if (e === COLLECT_DONE) {
        // leaves full: proceed to phase 2 below
      } else if (e === ABORT) {
        budget.limit = viewLimit;
        if (leaves.length === 0) {
          if (budget.n >= viewLimit) return null;
          continue;
        }
      } else throw e;
    }
    budget.limit = viewLimit;
    if (leaves.length === 0) {
      if (budget.n >= viewLimit) return null;
      continue;
    }
    leaves.sort((a, b) => ((a.depth + h2(a.cp, a.ep8, a.sp)) - (b.depth + h2(b.cp, b.ep8, b.sp))) || (a.depth - b.depth));
    let best = null;
    for (const leaf of leaves.slice(0, 6)) {
      const bound = best === null ? 22 - leaf.depth : best.length - 1 - leaf.depth;
      if (bound < h2(leaf.cp, leaf.ep8, leaf.sp)) continue;
      let sol = null;
      try { sol = phase2Solve(leaf.cp, leaf.ep8, leaf.sp, bound, budget); }
      catch (e) { if (e !== ABORT) throw e; break; }
      if (sol) {
        const full = mergeMoves(leaf.path.concat(sol));
        if (!best || full.length < best.length) best = full;
      }
    }
    if (best) return best;
    if (budget.n >= viewLimit) return null;
  }
  return null;
}

function solvePhaseA(colours) {
  buildTables();
  const cubie = coloursToCubie(colours);
  const views = buildViews(colours);
  const counter = { n: 0, limit: Infinity };
  BUD = counter;
  let best = null;
  let bestLen = Infinity;
  let lb = 0;
  for (const v of views) if (v.totRoot > lb) lb = v.totRoot;
  const order = views.map((v, i) => i)
    .sort((a, b) => (views[a].totRoot - views[b].totRoot) || (a - b));
  BEST = 99;
  for (const vi of order) {
    const view = views[vi];
    if (view.totRoot >= BEST) continue;
    let r = null;
    try { r = phaseAView(view, counter); } catch (e) { if (e !== ABORT) throw e; }
    counter.limit = Infinity;
    if (r) {
      const mapped = mergeMoves(mapBackMoves(view, r));
      if (mapped.length < bestLen && isSolvedCubie(applyPath(cubie, mapped))) {
        best = mapped;
        bestLen = mapped.length;
        BEST = bestLen;
        view.phaseABest = r.length;
      }
    }
  }
  if (best === null) {
    // Fallback: identity view, deeper collect, generous phase-2 bound.
    counter.limit = counter.n + 4000000;
    BEST = 99;
    const view = views[0];
    CUR_ROOT_EP = view.cubie.ep;
    const leaves = [];
    try {
      const c = view.cubie;
      dfsCollect(0, twistCoord(c), flipCoord(c), sliceCoord(c), cornerPermCoord(c), slicePermCoord(c), -1, 13, leaves, 8);
    } catch (e) { if (e !== ABORT && e !== COLLECT_DONE) throw e; }
    counter.limit = Infinity;
    leaves.sort((a, b) => ((a.depth + h2(a.cp, a.ep8, a.sp)) - (b.depth + h2(b.cp, b.ep8, b.sp))) || (a.depth - b.depth));
    for (const leaf of leaves.slice(0, 8)) {
      let sol = null;
      try { sol = phase2Solve(leaf.cp, leaf.ep8, leaf.sp, 24, counter); }
      catch (e) { if (e !== ABORT) throw e; break; }
      if (sol) {
        const mapped = mergeMoves(mapBackMoves(view, mergeMoves(leaf.path.concat(sol))));
        if (mapped.length < bestLen && isSolvedCubie(applyPath(cubie, mapped))) {
          best = mapped;
          bestLen = mapped.length;
        }
      }
    }
  }
  return { cubie, views, order, counter, best, bestLen, lb, phaseALen: bestLen, provenOptimal: false };
}

// ---------------------------------------------------------------- Phase B
// Phase B: phase-1 depth rounds D1 from the minimum h1root up to 14
// over the top views (ordered by Phase A length), tightening a global
// best with optimal phase 2 at every promising G1 leaf. Search state
// persists across calls with larger node limits, so the global
// two-pass budget can resume a cube mid-round. After the rounds,
// refinement (split re-solve + window polish) runs on leftover budget.
const TOP_VIEWS = 8;
function solvePhaseB(state, nodeLimit, onImprove) {
  const { views, counter } = state;
  BUD = counter;
  if (state.selViews === undefined) {
    const scored = views.map((v, i) => ({ v, i }))
      .sort((a, b) => ((a.v.phaseABest === undefined ? 99 : a.v.phaseABest) - (b.v.phaseABest === undefined ? 99 : b.v.phaseABest))
        || (a.v.totRoot - b.v.totRoot) || (a.i - b.i));
    state.selViews = scored.slice(0, TOP_VIEWS).map((x) => x.v);
    let minD1 = Infinity;
    for (const v of state.selViews) if (v.h1root < minD1) minD1 = v.h1root;
    state.bD1 = minD1;
    state.bVi = 0;
    state.bDone = false;
  }
  BEST = state.bestLen;
  ONIMPROVE = (view, viewSeq) => {
    const mapped = mergeMoves(mapBackMoves(view, viewSeq));
    if (mapped.length < state.bestLen && isSolvedCubie(applyPath(state.cubie, mapped))) {
      state.best = mapped;
      state.bestLen = mapped.length;
      BEST = mapped.length;
      if (onImprove) onImprove(mapped);
    }
    return state.bestLen;
  };
  try {
    while (!state.bDone && counter.n < nodeLimit) {
      if (state.bestLen <= state.lb) { state.provenOptimal = true; state.bDone = true; break; }
      if (state.bD1 > D1_MAX) {
        counter.limit = nodeLimit;
        try {
          refineSplits(state, nodeLimit, onImprove);
          refineWindows(state, nodeLimit, onImprove);
        } catch (e) { if (e !== ABORT) throw e; }
        counter.limit = Infinity;
        state.bDone = true;
        break;
      }
      const view = state.selViews[state.bVi];
      if (view && view.totRoot < BEST) {
        CUR_VIEW = view;
        CUR_ROOT_EP = view.cubie.ep;
        CUR_D1 = state.bD1;
        counter.limit = nodeLimit;
        const n0 = counter.n;
        try {
          const c = view.cubie;
          dfsImprove(0, twistCoord(c), flipCoord(c), sliceCoord(c), cornerPermCoord(c), slicePermCoord(c), -1);
        } catch (e) { if (e !== ABORT) throw e; }
        state.bestLen = BEST;
        if (process.env.RUBIKS_STATS) {
          console.error(`ROUND ${state.id || '?'} D1=${state.bD1} vi=${state.bVi} roundNodes=${counter.n - n0} best=${state.bestLen} cumNodes=${counter.n}`);
        }
      }
      state.bVi++;
      if (state.bVi >= state.selViews.length) { state.bVi = 0; state.bD1++; }
    }
  } catch (e) { if (e !== ABORT) throw e; }
  counter.limit = Infinity;
  // Polish: commuting-swap + merge pass on the final sequence.
  if (state.best) {
    const polished = polishMoves(state.best, state.cubie);
    if (polished.length < state.bestLen) {
      state.best = polished;
      state.bestLen = polished.length;
      BEST = polished.length;
      if (onImprove) onImprove(polished);
    }
  }
  return state;
}

// ---------------------------------------------------------------- public API
function parseFacelet(str) {
  const colours = new Int8Array(54);
  const counts = [0, 0, 0, 0, 0, 0];
  for (let i = 0; i < 54; i++) {
    const v = FACE_OF_CHAR[str[i]];
    if (v === undefined) throw new Error('bad facelet char');
    colours[i] = v;
    counts[v]++;
  }
  for (let f = 0; f < 6; f++) if (counts[f] !== 9) throw new Error('bad colour counts');
  return colours;
}
function coloursToStr(colours) {
  let s = '';
  for (let i = 0; i < 54; i++) s += FACES[colours[i]];
  return s;
}
function applyMovesFacelet(str, moveNames) {
  let colours = parseFacelet(str);
  for (const name of moveNames) {
    const face = FACE_OF_CHAR[name[0]];
    const power = name.length === 1 ? 1 : name[1] === '2' ? 2 : 3;
    colours = applyMoveColours(colours, face * 3 + (power - 1));
  }
  return coloursToStr(colours);
}
function cubieRoundTrip(str) {
  return coloursToStr(cubieToColours(coloursToCubie(parseFacelet(str))));
}

function solveCube(faceletStr, opts) {
  const o = opts || {};
  buildTables();
  const colours = parseFacelet(faceletStr);
  if (faceletStr === SOLVED_STR) {
    return { moves: [], length: 0, nodes: 0, phaseALength: 0, lb: 0, provenOptimal: true };
  }
  const state = solvePhaseA(colours);
  if (state.best === null) throw new Error('phase A failed');
  if (o.phaseB !== false) {
    const budget = o.nodeBudget !== undefined ? o.nodeBudget : PER_CUBE_BUDGET;
    solvePhaseB(state, state.counter.n + budget, o.onImprove || null);
  }
  return {
    moves: state.best.map(moveName),
    length: state.bestLen,
    nodes: state.counter.n,
    phaseALength: state.phaseALen,
    lb: state.lb,
    provenOptimal: !!state.provenOptimal,
  };
}

function getBuildStats() {
  return { backStates, backDepth, ttCount, p2cCount };
}
function getSearchStats() {
  return { leafCount: LEAF_COUNT, leafHist: Array.from(LEAF_HIST), p2Calls: P2_CALLS, p2Nodes: P2_NODES, fullNodes: FULL_NODES };
}
function getTablesForTest() {
  return { twistMove, flipMove, sliceMove, cornerMove18, spgenMove, h1, totalLB };
}

// ---------------------------------------------------------------- program
function writeSolution(outputDir, id, moves, cubie) {
  const dir = path.join(outputDir, id);
  fs.mkdirSync(dir, { recursive: true });
  const content = moves.map(moveName).join(' ') + '\n';
  fs.writeFileSync(path.join(dir, 'solution.txt'), content);
}

function runMain() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const stats = !!process.env.RUBIKS_STATS;
  buildTables();
  if (stats) {
    console.error(`BUILD backStates=${backStates} backDepth=${backDepth}`);
  }
  const entries = fs.readdirSync(inputDir, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => e.name)
    .sort();
  const states = [];
  for (const id of entries) {
    const cubePath = path.join(inputDir, id, 'cube.txt');
    try {
      const raw = fs.readFileSync(cubePath, 'utf8').trim();
      if (raw.length !== 54) throw new Error('bad cube length');
      const colours = parseFacelet(raw);
      if (raw === SOLVED_STR) {
        writeSolution(outputDir, id, [], coloursToCubie(colours));
        if (stats) console.error(`STATS ${id} nodes=0 best=0 lb=0 optimal=true`);
        continue;
      }
      const state = solvePhaseA(colours);
      if (state.best === null) throw new Error('phase A failed');
      writeSolution(outputDir, id, state.best, state.cubie);
      state.id = id;
      states.push(state);
    } catch (e) {
      // One bad instance must not lose the others.
      try {
        const dir = path.join(outputDir, id);
        fs.mkdirSync(dir, { recursive: true });
        if (!fs.existsSync(path.join(dir, 'solution.txt'))) {
          fs.writeFileSync(path.join(dir, 'solution.txt'), '\n');
        }
      } catch (e2) { /* ignore */ }
    }
  }
  // Phase B: two passes over the global node budget. Cubes are served
  // round-robin in fixed slices, most improvable first, so a slower
  // grader CPU degrades gracefully instead of losing whole cubes.
  const n = states.length;
  let totalUsed = 0;
  for (const s of states) totalUsed += s.counter.n;
  const improvability = (s) => Math.max(1, s.bestLen - s.lb);
  const PASS_SLICE = 1500000;
  const runPass = (budgetCap) => {
    let guard = 0;
    while (totalUsed < budgetCap && guard++ < 200) {
      const active = states
        .filter((s) => !s.provenOptimal && !s.bDone && s.bestLen > s.lb)
        .sort((a, b) => (improvability(b) - improvability(a)) || (a.id < b.id ? -1 : 1));
      if (active.length === 0) break;
      let progress = false;
      for (const s of active) {
        if (totalUsed >= budgetCap) break;
        if (s.provenOptimal || s.bDone || s.bestLen <= s.lb) continue;
        const before = s.counter.n;
        const slice = Math.min(PASS_SLICE, budgetCap - totalUsed);
        if (slice <= 0) break;
        try {
          solvePhaseB(s, before + slice, (moves) => writeSolution(outputDir, s.id, moves, s.cubie));
        } catch (e) { /* keep the answer already on disk */ }
        const used = s.counter.n - before;
        totalUsed += used;
        if (used > 0) progress = true;
      }
      if (!progress) break;
    }
  };
  if (n > 0) {
    runPass(Math.floor(GLOBAL_BUDGET * 0.55));
    runPass(GLOBAL_BUDGET);
  }
  if (stats) {
    for (const s of states) {
      console.error(`STATS ${s.id} nodes=${s.counter.n} best=${s.bestLen} phaseA=${s.phaseALen} lb=${s.lb} optimal=${s.provenOptimal}`);
    }
    console.error(`TOTAL nodes=${totalUsed}`);
    console.error(`LEAVES count=${LEAF_COUNT} hist=[${Array.from(LEAF_HIST).join(',')}] p2calls=${P2_CALLS} p2nodes=${P2_NODES} fullnodes=${FULL_NODES}`);
    const mu = process.memoryUsage();
    console.error(`MEM rss=${(mu.rss / 1048576).toFixed(1)} heapUsed=${(mu.heapUsed / 1048576).toFixed(1)} heapTotal=${(mu.heapTotal / 1048576).toFixed(1)} external=${(mu.external / 1048576).toFixed(1)} tt=${ttCount} p2c=${p2cCount}`);
  }
}

const isMain = process.argv[1] &&
  path.resolve(process.argv[1]) === decodeURIComponent(new URL(import.meta.url).pathname);
if (isMain) runMain();

export {
  SOLVED_STR,
  buildTables,
  applyMovesFacelet,
  cubieRoundTrip,
  solveCube,
  getBuildStats,
  getSearchStats,
  PER_CUBE_BUDGET,
  GLOBAL_BUDGET,
  phase2Solve,
  fullIda,
  h2,
  backDist,
  parseFacelet,
  coloursToCubie,
  applyPath,
  cornerPermCoord,
  slicePermCoord,
  twistCoord,
  flipCoord,
  sliceCoord,
  identityCubie,
  applyCubieMove,
  inverseCubie,
  isSolvedCubie,
  buildViews,
  mergeMoves,
  moveName,
  P2_MOVES,
  getTablesForTest,
};

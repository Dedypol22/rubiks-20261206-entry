// Rubik's Cube solver for make.fun rubiks-cube-solver-01-run-20261206.
// Fast coordinate-level Kociemba two-phase search (v2):
//  - all tables built at runtime from a 3D cubie model, typed arrays only
//  - Phase A: per-view phase-1 IDA* to G1 leaves + optimal phase 2 (fallback)
//  - Phase B: deep phase-1 enumeration by depth rounds D1 across 6 views
//    (3 axes x {cube, inverse}), pruning by phase-1 tables and total-length
//    lower bounds, immediate optimal phase-2 at every promising G1 leaf,
//    tightening a global best. Phase 2 uses cornerSlice/edgeSlice pruning,
//    a backward BFS table (exact distances near solved) and a transposition
//    table of proven lower bounds.
// Deterministic: budgets are node counts only (no clocks, no RNG).

import fs from 'node:fs';
import path from 'node:path';

// ---------------------------------------------------------------- constants
const FACES = ['U', 'R', 'F', 'D', 'L', 'B'];
const SOLVED_STR = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';
const FACE_OF_CHAR = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 };

// Budgets (node counts; calibrated for ~27-30 s on 1 CPU here, well
// inside the grader's 60 s wall budget; Phase A solutions are written
// before Phase B starts, Phase B serves cubes in round-robin slices
// and writes every improvement immediately, so a slower grader CPU
// degrades gracefully instead of losing whole cubes).
const PER_CUBE_BUDGET = 3400000;
const GLOBAL_BUDGET = 32000000;
const PHASE_A_VIEW_SLICE = 400000;

const BACK_MAX_DEPTH = 7;      // backward phase-2 table depth
const BACK_MAX_STATES = 1600000;
const VIEW_SLICE = 120000;     // nodes per view turn in Phase B round-robin

const ABORT = { abort: true };

// ---------------------------------------------------------------- 3D model
const NORMALS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
const FACE_AXIS = [1, 0, 2, 1, 0, 2];
const FACE_SIGN = [1, 1, 1, -1, -1, -1];

function faceletPos(face, row, col) {
  if (face === 0) return [col - 1, 1, row - 1];       // U: F at bottom
  if (face === 1) return [1, 1 - row, 1 - col];       // R: F at left
  if (face === 2) return [col - 1, 1 - row, 1];       // F
  if (face === 3) return [col - 1, -1, 1 - row];      // D: F at top
  if (face === 4) return [-1, 1 - row, col - 1];      // L: B at left
  return [1 - col, 1 - row, -1];                      // B: R at left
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
  // cyclically consistent order: cross(n0, n1) . n2 < 0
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

// cubie moves derived from the facelet permutations:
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
let cornerDist, edgeSliceAllPrune, cpSlicePrune;
let cpSpgPrune, twSpgPrune, flSpgPrune, spgTrans;
let backKey32, backVal, backDepth = 0, backStates = 0;
// The depth-7 backward table holds ~0.9M states; 2M slots keep the
// load factor near 0.45 while the table stays ~12 MB (the grader
// sandbox allows only 512 MB in total).
const BACK_SIZE = 1 << 21;
const BACK_MASK = BACK_SIZE - 1;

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
// moveA entries are pre-scaled by sizeB. A single packed queue keeps
// the transient build footprint at 4 bytes per state.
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
    // Unreachable states (should not happen): 0 keeps the bound admissible.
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
        // sort 4 values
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
          // order perm entries by new position ascending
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
  // Relaxed joint bounds coupling a coordinate with the slice-edge
  // order (spg). spg transitions depend on the slice positions, so the
  // (coord, spg) graph forgets slice: from (coord, spg) a move may reach
  // any spg' that some slice value allows. BFS distance in this relaxed
  // graph to (0, 0) is an admissible total-length bound (it never
  // exceeds the true projection distance for the actual slice), and
  // the tables are small enough to stay cache-resident during search.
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
  function bfsRelaxedSpg(sizeA, moveA) {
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
  }
  // Relaxed (coordinate, slicePerm) joint bound. Only the corner
  // variant is built: measured node counts show the twist/flip
  // variants are dominated by the other bounds (identical search
  // trees with and without them), so their lookups are pure cost.
  cpSpgPrune = bfsRelaxedSpg(40320, cornerMove18);
  twSpgPrune = null;
  flSpgPrune = null;
  // The (cornerPerm x slice) joint table (20M states) is not built:
  // its BFS dominated build time and its lookups are cache-hostile;
  // the relaxed (cornerPerm x slicePerm) table above replaces it.
  cpSlicePrune = null;

  // ---- backward phase-2 table: exact phase-2 distance for G1 states
  // within BACK_MAX_DEPTH moves of solved (layer BFS, hash-inserted).
  backKey32 = new Uint32Array(BACK_SIZE);
  backVal = new Uint16Array(BACK_SIZE);
  {
    const bk = backKey32, bv = backVal;
    const cm = cornerMove, em = edge8Move, sm = slicePermMove;
    // Layer frontiers packed as (k32, sp) in growable arrays: the
    // largest layer is well under 1M states, so the frontiers stay a
    // few MB instead of preallocating hundreds of MB.
    let curK = new Uint32Array(1024), curS = new Uint8Array(1024);
    let nxtK = new Uint32Array(1024), nxtS = new Uint8Array(1024);
    let curN = 0, nxtN = 0;
    bk[(Math.imul(0, 2654435761) >>> 8) & BACK_MASK] = 0;
    bv[(Math.imul(0, 2654435761) >>> 8) & BACK_MASK] = 1;
    curK[curN] = 0; curS[curN] = 0; curN++;
    backStates = 1;
    backDepth = 0;
    for (let d = 0; d < BACK_MAX_DEPTH; d++) {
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
        if (backStates > BACK_MAX_STATES) { capped = true; break; }
      }
      if (capped) break;
      backDepth = nd;
      const t1 = curK; curK = nxtK; nxtK = t1;
      const t2 = curS; curS = nxtS; nxtS = t2;
      curN = nxtN;
    }
  }

  tablesBuilt = true;
}

function h1(twist, flip, slice) {
  const a = twistSlicePrune[twist * 495 + slice];
  const b = flipSlicePrune[flip * 495 + slice];
  const m = a > b ? a : b;
  if (!twistFlipPrune) return m;
  const c = twistFlipPrune[twist * 2048 + flip];
  return m > c ? m : c;
}
function h2(cp, ep8, sp) {
  const a = cornerSlicePrune[cp * 24 + sp];
  const b = edgeSlicePrune[ep8 * 24 + sp];
  return a > b ? a : b;
}
// Admissible lower bound on total remaining moves at a phase-1 node.
function totalLB(h, cp, slice, spg, tw, fl) {
  let t = h;
  const cd = cornerDist[cp];
  if (cd > t) t = cd;
  const es = edgeSliceAllPrune[slice * 24 + spg];
  if (es > t) t = es;
  if (cpSpgPrune) {
    const cs = cpSpgPrune[cp * 24 + spg];
    if (cs > t) t = cs;
  }
  if (cpSlicePrune) {
    const cp2 = cpSlicePrune[cp * 495 + slice];
    if (cp2 > t) t = cp2;
  }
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
// ALLOWED_MOVES[pf + 1]: moves allowed after previous face pf (-1 = root).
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
const P2_ORD_S = [];
const P2_ORD_H = [];
const P2_ORD_CP = [];
const P2_ORD_EP = [];
const P2_ORD_SP = [];
for (let d = 0; d < 24; d++) {
  P2_ORD_S.push(new Int8Array(10));
  P2_ORD_H.push(new Int8Array(10));
  P2_ORD_CP.push(new Int32Array(10));
  P2_ORD_EP.push(new Int32Array(10));
  P2_ORD_SP.push(new Int8Array(10));
}

function p2dfs(cp, ep8, sp, g, bound, pf, budget) {
  if ((++budget.n & 255) === 0 && budget.n > budget.limit) throw ABORT;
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
  const ms = P2_ORD_S[g], hs = P2_ORD_H[g];
  const cps = P2_ORD_CP[g], eps = P2_ORD_EP[g], sps = P2_ORD_SP[g];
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
    while (i > 0 && hs[i - 1] > ch) {
      ms[i] = ms[i - 1]; hs[i] = hs[i - 1]; cps[i] = cps[i - 1]; eps[i] = eps[i - 1]; sps[i] = sps[i - 1];
      i--;
    }
    ms[i] = s; hs[i] = ch; cps[i] = ncp; eps[i] = nep; sps[i] = nsp;
  }
  for (let i = 0; i < cnt; i++) {
    const s = ms[i];
    P2_PATH[g] = P2_MOVES[s];
    if (p2dfs(cps[i], eps[i], sps[i], g + 1, bound, P2_FACE[s], budget)) return true;
  }
  ttSet(key, rem + 1);
  return false;
}

// Exact phase-2 optima cache: abstract G1 states repeat across leaves,
// views and cubes, so proven optima are memoised by packed key. The
// cache is a typed-array hash (moves packed 5 bits each, 6 per word)
// rather than a JS Map: hundreds of thousands of Map entries with
// per-entry arrays grow the JS heap by tens of MB, which the grader's
// 512 MB sandbox cannot spare.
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
    p2dfs(cp, ep8, sp, 0, b, -1, budget);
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

// ---------------------------------------------------------------- phase 1
// Shared search context (single-threaded). Mode 0 collects G1 leaves
// (Phase A), mode 1 improves the global best at every promising leaf.
// The phase-1 DFS is iterative with explicit stack frames so a search
// can pause at a node slice and resume later (Phase B round-robin
// across views).
const S = {
  budget: null,
  best: 99,
  mode: 1,
  onImprove: null, // (view, viewSeq) => void, updates S.best
};

function makeSearcher(view, D1, mode, budget, discBudget, viewIdx) {
  const c = view.cubie;
  const tw = twistCoord(c), fl = flipCoord(c), sl = sliceCoord(c);
  const cp = cornerPermCoord(c), spg = slicePermCoord(c);
  const h = h1(tw, fl, sl);
  const tot = totalLB(h, cp, sl, spg, tw, fl);
  const sr = {
    view, viewIdx: viewIdx === undefined ? 0 : viewIdx, D1, mode, budget,
    discBudget: discBudget === undefined ? Infinity : discBudget,
    path: new Int8Array(32),
    rootEp: Int8Array.from(c.ep),
    fTw: new Int32Array(32), fFl: new Int32Array(32), fSl: new Int32Array(32),
    fCp: new Int32Array(32), fSpg: new Int8Array(32), fPf: new Int8Array(32),
    fDisc: new Int8Array(32), fEp8: new Int32Array(32), fEp: new Int8Array(32 * 12),
    childIdx: new Int8Array(32), childCnt: new Int8Array(32),
    cM: [], cTw: [], cFl: [], cSl: [], cCp: [], cSpg: [], cH: [], cTot: [], cIdx: [], cDisc: [], cOrd: [],
    cEp8: [], cP2p: [], cEp: [], cEst: [],
    cCnt: new Int8Array(32),
    depth: 0, done: false,
    leaves: [], leafCap: 0,
    statNodes: 0, statLeaves: 0, statP2: 0,
  };
  for (let d = 0; d < 32; d++) {
    sr.cM.push(new Int8Array(18));
    sr.cTw.push(new Int32Array(18));
    sr.cFl.push(new Int32Array(18));
    sr.cSl.push(new Int32Array(18));
    sr.cCp.push(new Int32Array(18));
    sr.cSpg.push(new Int8Array(18));
    sr.cH.push(new Int8Array(18));
    sr.cTot.push(new Int8Array(18));
    sr.cIdx.push(new Int8Array(18));
    sr.cDisc.push(new Int8Array(18));
    sr.cOrd.push(new Int8Array(18));
    sr.cEp8.push(new Int32Array(18));
    sr.cP2p.push(new Int8Array(18));
    sr.cEp.push(new Int8Array(18 * 12));
    sr.cEst.push(new Int8Array(18));
  }
  if (h > D1 || tot >= S.best) { sr.done = true; sr.depth = -1; return sr; }
  sr.fTw[0] = tw; sr.fFl[0] = fl; sr.fSl[0] = sl;
  sr.fCp[0] = cp; sr.fSpg[0] = spg; sr.fPf[0] = -1; sr.fDisc[0] = 0;
  for (let j = 0; j < 12; j++) sr.fEp[j] = c.ep[j];
  sr.fEp8[0] = ep8genOfEp(sr.fEp, 0);
  sr.childIdx[0] = -1;
  return sr;
}
const _epScratch = new Int8Array(12);
const _epTmp = new Int8Array(12);

// UD-edge order rank (edgePerm8 generalised to any state): rank of
// the UD edge ids ordered by current position. At G1 it equals the
// phase-2 edgePerm8 coordinate.
const _seq8 = new Int8Array(8);
function ep8genOfEp(epArr, off) {
  let k = 0;
  for (let p = 0; p < 12; p++) {
    const e = epArr[off + p];
    if (e < 8) _seq8[k++] = e;
  }
  return rank8(_seq8);
}

// edgePerm8 at a G1 node: replay the path's edge permutation on the
// view's root ep (only at leaves, so per-node cost stays zero).
function leafEdge8From(path, rootEp, g) {
  _epScratch.set(rootEp);
  for (let i = 0; i < g; i++) {
    const me = MOVE_EP[path[i]];
    for (let j = 0; j < 12; j++) _epTmp[j] = _epScratch[me[j]];
    _epScratch.set(_epTmp);
  }
  return rank8(_epScratch);
}

function handleLeafSr(sr, g, cp, spg) {
  sr.statLeaves++;
  const ep8 = (sr.mode === 2 || sr.mode === 3) ? sr.fEp8[g] : leafEdge8From(sr.path, sr.rootEp, g);
  let p2LB = h2(cp, ep8, spg);
  const bd = backDist(cp, ep8, spg);
  if (bd > p2LB) p2LB = bd;
  if (sr.mode === 0) {
    sr.leaves.push({
      path: Array.from(sr.path.slice(0, g)),
      depth: g, cp, ep8, sp: spg, p2LB,
    });
    return;
  }
  // Refinement candidate: phase 2 may be unable to improve from this
  // leaf while a full-move suffix (leaving G1) still could, whenever
  // the admissible total bound at the leaf leaves room. Candidates
  // live in typed-array storage (see newCandStorage): deep rounds
  // push hundreds of thousands of them, and per-candidate JS objects
  // would grow the heap by hundreds of MB.
  if (S.cand) {
    const ctotLeaf = totalLB(0, cp, 494, spg, 0, 0);
    if (g + ctotLeaf < S.best) {
      let p0 = 0, p1 = 0, p2 = 0;
      for (let j = 0; j < g; j++) {
        const mv = sr.path[j];
        if (j < 6) p0 |= mv << (j * 5);
        else if (j < 12) p1 |= mv << ((j - 6) * 5);
        else p2 |= mv << ((j - 12) * 5);
      }
      candPush(S.cand, sr.viewIdx, g, cp, ep8, spg, ctotLeaf, p0, p1, p2);
      // Compact periodically, not only at refinement stages: the
      // D1=12..13 rounds push candidates for a long stretch with no
      // refinement stage in between, and uncompacted losers would
      // otherwise accumulate without bound. The trigger counts
      // pushes since the last compaction (candMark), so a winners
      // list larger than the interval does not cause a full
      // compaction on every push.
      if (S.cand.n - (S.candMark || 0) >= 20000) {
        compactCand(S.cand);
        S.candMark = S.cand.n;
        if (S.candState) S.candState._candMark = S.candMark;
      }
    }
  }
  if (g + p2LB > S.best) return;
  sr.statP2++;
  const sol = phase2Solve(cp, ep8, spg, S.best - g, sr.budget);
  if (sol) {
    const full = mergeMoves(Array.from(sr.path.slice(0, g)).concat(sol));
    if (full.length < S.best && S.onImprove) S.onImprove(sr.view, full);
  }
}

// Stable counting sort of indices src[0..cnt) by keys[index] into dst,
// restricted to the observed key range [lo, hi].
function countingSortBy(keys, src, dst, lo, hi, cnt, cnts) {
  for (let v = lo; v <= hi; v++) cnts[v] = 0;
  for (let k = 0; k < cnt; k++) cnts[keys[src[k]]]++;
  let pos = 0;
  for (let v = lo; v <= hi; v++) { const c = cnts[v]; cnts[v] = pos; pos += c; }
  for (let k = 0; k < cnt; k++) { const i = src[k]; dst[cnts[keys[i]]++] = i; }
}

// Generate the pruned, ordered children of the frame at depth g.
// Ordering: (ctot, p2proxy, ch) in LDS mode (mode 2, where the order
// defines discrepancies and ep8gen is tracked), (ctot, ch) otherwise.
// ctot bounds every continuation (merged or not), so a child with
// g + 1 + ctot >= best can never improve the incumbent; bound lookups
// run strongest-first with early prune exits.
function genChildren(sr, g) {
  const tw = sr.fTw[g], fl = sr.fFl[g], sl = sr.fSl[g];
  const cp = sr.fCp[g], spg = sr.fSpg[g], pf = sr.fPf[g];
  const ms = sr.cM[g], tws = sr.cTw[g], fls = sr.cFl[g], sls = sr.cSl[g];
  const cps = sr.cCp[g], spgs = sr.cSpg[g], hs = sr.cH[g], tots = sr.cTot[g];
  const idxs = sr.cIdx[g], ord = sr.cOrd[g], cnts = sr.cCnt;
  const cep8s = sr.cEp8[g], p2ps = sr.cP2p[g], cepArr = sr.cEp[g];
  const fEp = sr.fEp;
  const tm = twistMove, fm = flipMove, sm = sliceMove, cm = cornerMove18, gm = spgenMove;
  const tsp = twistSlicePrune, fsp = flipSlicePrune, tfp = twistFlipPrune;
  const cdist = cornerDist, esap = edgeSliceAllPrune;
  const csp = cpSpgPrune, cpsl = cpSlicePrune;
  const csp2 = cornerSlicePrune, esp2 = edgeSlicePrune;
  const tb = tw * 18, fb = fl * 18, sb = sl * 18, cb = cp * 18, gb = (sl * 24 + spg) * 18;
  const D1 = sr.D1, best = S.best;
  const trackEp = sr.mode === 2 || sr.mode === 3;
  const allowed = ALLOWED_MOVES[pf + 1];
  const g1 = g + 1;
  const totLimit = best - g1; // prune when ctot >= totLimit
  let cnt = 0;
  let minTot = 99, maxTot = 0, minH = 99, maxH = 0, minEst = 99, maxEst = 0;
  const ests = sr.cEst[g];
  for (let ai = 0; ai < allowed.length; ai++) {
    const m = allowed[ai];
    const ctw = tm[tb + m], cfl = fm[fb + m], csl = sm[sb + m];
    const ha = tsp[ctw * 495 + csl];
    const hb = fsp[cfl * 495 + csl];
    let ch = ha > hb ? ha : hb;
    if (g1 + ch > D1) continue;
    if (tfp) {
      const hc = tfp[ctw * 2048 + cfl];
      if (hc > ch) ch = hc;
      if (g1 + ch > D1) continue;
    }
    const ccp = cm[cb + m];
    const cspg = gm[gb + m];
    let ctot = ch;
    if (csp) {
      const cs = csp[ccp * 24 + cspg];
      if (cs > ctot) ctot = cs;
      if (ctot >= totLimit) continue;
    }
    const cd = cdist[ccp];
    if (cd > ctot) ctot = cd;
    if (ctot >= totLimit) continue;
    const es = esap[csl * 24 + cspg];
    if (es > ctot) ctot = es;
    if (ctot >= totLimit) continue;
    if (cpsl) {
      const cp2 = cpsl[ccp * 495 + csl];
      if (cp2 > ctot) ctot = cp2;
      if (ctot >= totLimit) continue;
    }
    ms[cnt] = m; tws[cnt] = ctw; fls[cnt] = cfl; sls[cnt] = csl;
    cps[cnt] = ccp; spgs[cnt] = cspg; hs[cnt] = ch; tots[cnt] = ctot;
    if (ctot < minTot) minTot = ctot;
    if (ctot > maxTot) maxTot = ctot;
    if (ch < minH) minH = ch;
    if (ch > maxH) maxH = ch;
    if (trackEp) {
      // Track the child's edge permutation: ep8gen feeds a phase-2
      // proxy (phase-2 table distance of the projected state), used
      // only for ordering children toward short-phase-2 leaves.
      const me = MOVE_EP[m];
      const cepOff = cnt * 12;
      const fepOff = g * 12;
      for (let j = 0; j < 12; j++) cepArr[cepOff + j] = fEp[fepOff + me[j]];
      const cep8 = ep8genOfEp(cepArr, cepOff);
      const pa = csp2[ccp * 24 + cspg];
      const pb = esp2[cep8 * 24 + cspg];
      const p2p = pa > pb ? pa : pb;
      cep8s[cnt] = cep8;
      p2ps[cnt] = p2p;
      // Estimated total bound for ordering: max of the admissible
      // bound and the phase-2 proxy (ordering only, never pruning).
      const est = ctot > p2p ? ctot : p2p;
      ests[cnt] = est;
      if (est < minEst) minEst = est;
      if (est > maxEst) maxEst = est;
    }
    cnt++;
  }
  // Stable counting sorts by ascending keys, least significant first.
  // Complete depth rounds (modes 1/3) skip ordering entirely: bound
  // pruning fixes their node count regardless of child order, and
  // the sorts cost ~25% of node throughput. Ordering is kept where
  // it changes what is found within a slice: collect mode and LDS.
  for (let i = 0; i < cnt; i++) idxs[i] = i;
  if (cnt > 1 && (sr.mode === 0 || trackEp)) {
    countingSortBy(hs, idxs, ord, minH, maxH, cnt, cnts);
    if (trackEp) {
      countingSortBy(tots, ord, idxs, minTot, maxTot, cnt, cnts);
      countingSortBy(ests, idxs, ord, minEst, maxEst, cnt, cnts);
      for (let k = 0; k < cnt; k++) idxs[k] = ord[k];
    } else {
      countingSortBy(tots, ord, idxs, minTot, maxTot, cnt, cnts);
    }
  }
  // Limited-discrepancy filter: the first child in this order is
  // free, every other child costs one discrepancy.
  const discs = sr.cDisc[g];
  const parentDisc = sr.fDisc[g];
  const discBudget = sr.discBudget;
  let kept = 0;
  for (let k = 0; k < cnt; k++) {
    const i = idxs[k];
    const d = parentDisc + (k > 0 ? 1 : 0);
    if (d > discBudget) continue;
    discs[i] = d;
    idxs[kept++] = i;
  }
  sr.childCnt[g] = kept;
  sr.childIdx[g] = 0;
}

// Run a searcher for at most nodeSlice budget nodes (phase-2 work at a
// leaf may overshoot the slice but never budget.limit). Returns true
// when the search is complete. Frame childIdx states: -1 fresh (count
// + leaf handling pending), -2 entered (children pending), >= 0
// iterating children.
function runSearcher(sr, nodeSlice) {
  if (sr.done) return true;
  const budget = sr.budget;
  const limit = Math.min(budget.n + nodeSlice, budget.limit);
  while (sr.depth >= 0) {
    if (budget.n >= limit) return false;
    const g = sr.depth;
    const ci = sr.childIdx[g];
    if (ci === -1) {
      sr.childIdx[g] = -2;
      budget.n++;
      sr.statNodes++;
      const tw = sr.fTw[g], fl = sr.fFl[g], sl = sr.fSl[g];
      if (tw === 0 && fl === 0 && sl === 494) {
        // Modes 1/3 (Phase B depth rounds): a leaf at depth g is
        // handled in round D1 = g, so only exact-depth leaves are
        // processed; shallower leaves were handled in earlier rounds.
        // Mode 0 (collect) and mode 2 (limited-discrepancy) keep
        // every leaf.
        if ((sr.mode !== 1 && sr.mode !== 3) || g === sr.D1) {
          handleLeafSr(sr, g, sr.fCp[g], sr.fSpg[g]);
          if (sr.mode === 0 && sr.leaves.length >= sr.leafCap) {
            sr.done = true;
            sr.depth = -1;
            return true;
          }
        }
      }
      if (g >= sr.D1) { sr.depth--; continue; }
      genChildren(sr, g);
    } else if (ci === -2) {
      if (g >= sr.D1) { sr.depth--; continue; }
      genChildren(sr, g);
    }
    if (sr.childIdx[g] < sr.childCnt[g]) {
      const i = sr.cIdx[g][sr.childIdx[g]++];
      sr.path[g] = sr.cM[g][i];
      const ng = g + 1;
      sr.fTw[ng] = sr.cTw[g][i];
      sr.fFl[ng] = sr.cFl[g][i];
      sr.fSl[ng] = sr.cSl[g][i];
      sr.fCp[ng] = sr.cCp[g][i];
      sr.fSpg[ng] = sr.cSpg[g][i];
      sr.fPf[ng] = (sr.cM[g][i] / 3) | 0;
      sr.fDisc[ng] = sr.cDisc[g][i];
      if (sr.mode === 2 || sr.mode === 3) {
        sr.fEp8[ng] = sr.cEp8[g][i];
        const cepOff = i * 12, fepOff = ng * 12;
        for (let j = 0; j < 12; j++) sr.fEp[fepOff + j] = sr.cEp[g][cepOff + j];
      }
      sr.childIdx[ng] = -1;
      sr.depth = ng;
    } else {
      sr.depth--;
    }
  }
  sr.done = true;
  return true;
}

function collectLeaves(view, D1, cap, budget) {
  S.mode = 0;
  S.budget = budget;
  const sr = makeSearcher(view, D1, 0, budget);
  sr.leafCap = cap;
  try {
    runSearcher(sr, Infinity);
  } catch (e) {
    if (e !== ABORT) throw e;
  }
  return sr.leaves;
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
function buildViews(colours) {
  const rotations = [
    { axis: -1, dir: 0 },  // identity: U/D axis
    { axis: 2, dir: 1 },   // RotZ +90: R/L axis -> U/D axis
    { axis: 0, dir: 1 },   // RotX +90: F/B axis -> U/D axis
  ];
  const views = [];
  for (const rot of rotations) {
    const dest = rotationDest(rot.axis, rot.dir);
    // Conjugate state: rotate the cube and relabel colours by the same
    // rotation (centres map to centres). Rotating colours alone would
    // flip edge parity and produce an unreachable cubie.
    const colourMap = new Int8Array(6);
    for (let f = 0; f < 6; f++) colourMap[f] = (dest[f * 9 + 4] / 9) | 0;
    const rotated = new Int8Array(54);
    for (let i = 0; i < 54; i++) rotated[dest[i]] = colourMap[colours[i]];
    const cubie = coloursToCubie(rotated);
    const back = new Array(6);
    for (let f = 0; f < 6; f++) {
      const rn = rot.axis < 0 ? NORMALS[f] : rotVec(rot.axis, rot.dir, NORMALS[f]);
      back[normalFace(rn)] = f;
    }
    views.push({ cubie, back, inverse: false, doneD1: -1 });
    views.push({ cubie: inverseCubie(cubie), back, inverse: true, doneD1: -1 });
  }
  for (const v of views) {
    const c = v.cubie;
    const tw = twistCoord(c), fl = flipCoord(c), sl = sliceCoord(c);
    v.h1root = h1(tw, fl, sl);
    v.totRoot = totalLB(v.h1root, cornerPermCoord(c), sl, slicePermCoord(c), tw, fl);
  }
  return views;
}
function mapBackMoves(view, moves) {
  const ms = view.inverse ? invertMoves(moves) : moves;
  return ms.map((m) => view.back[(m / 3) | 0] * 3 + (m % 3));
}

// ---------------------------------------------------------------- Phase A
function phaseAView(view, budget) {
  let leaves = [];
  for (let D1 = view.h1root; D1 <= 12; D1++) {
    leaves = collectLeaves(view, D1, 400, budget);
    if (leaves.length > 0) break;
    if (budget.n > budget.limit) break;
  }
  if (leaves.length === 0) return null;
  leaves.sort((a, b) => ((a.depth + a.p2LB) - (b.depth + b.p2LB)) || (a.depth - b.depth));
  let best = null;
  const tryN = Math.min(leaves.length, 40);
  for (let i = 0; i < tryN; i++) {
    const leaf = leaves[i];
    const bound = best === null ? 20 : best.length - 1 - leaf.depth;
    if (bound < leaf.p2LB) continue;
    let sol = null;
    try {
      sol = phase2Solve(leaf.cp, leaf.ep8, leaf.sp, bound, budget);
    } catch (e) {
      if (e !== ABORT) throw e;
      break;
    }
    if (sol) {
      const full = mergeMoves(leaf.path.concat(sol));
      if (best === null || full.length < best.length) best = full;
    }
  }
  return best;
}

function solvePhaseA(colours) {
  buildTables();
  const cubie = coloursToCubie(colours);
  const views = buildViews(colours);
  const counter = { n: 0, limit: Infinity };
  let best = null;
  let bestLen = Infinity;
  let lb = 0;
  for (const v of views) if (v.totRoot > lb) lb = v.totRoot;
  const order = views.map((v, i) => i)
    .sort((a, b) => (views[a].totRoot - views[b].totRoot) || (a - b));
  S.best = 99;
  for (const vi of order) {
    counter.limit = counter.n + PHASE_A_VIEW_SLICE;
    const r = phaseAView(views[vi], counter);
    if (r) {
      const mapped = mergeMoves(mapBackMoves(views[vi], r));
      if (mapped.length < bestLen && isSolvedCubie(applyPath(cubie, mapped))) {
        best = mapped;
        bestLen = mapped.length;
        S.best = bestLen;
      }
    }
  }
  counter.limit = Infinity;
  if (best === null) {
    // Fallback: identity view, deeper collect, generous phase-2 bound.
    counter.limit = counter.n + 4000000;
    S.best = 99;
    const leaves = collectLeaves(views[0], 12, 400, counter);
    leaves.sort((a, b) => ((a.depth + a.p2LB) - (b.depth + b.p2LB)) || (a.depth - b.depth));
    for (const leaf of leaves.slice(0, 8)) {
      let sol = null;
      try {
        sol = phase2Solve(leaf.cp, leaf.ep8, leaf.sp, 24, counter);
      } catch (e) {
        if (e !== ABORT) throw e;
        break;
      }
      if (sol) {
        const mapped = mergeMoves(mapBackMoves(views[0], mergeMoves(leaf.path.concat(sol))));
        if (mapped.length < bestLen && isSolvedCubie(applyPath(cubie, mapped))) {
          best = mapped;
          bestLen = mapped.length;
        }
      }
    }
    counter.limit = Infinity;
  }
  return { cubie, views, order, counter, best, bestLen, lb, phaseALen: bestLen, provenOptimal: false };
}

// ---------------------------------------------------------------- leaf refinement
// Full-move IDA* from a G1 leaf state: unlike phase 2 it may leave G1,
// so it can find suffixes shorter than the phase-2 optimum. The
// heuristic is the admissible total bound ctot; a transposition table
// memoises proven lower bounds by full state (coordinates + UD-edge
// order + previous face). Abstract states, valid across cubes/views.
const FTT_SIZE = 1 << 21;
const FTT_MASK = FTT_SIZE - 1;
const fttK1 = new Uint32Array(FTT_SIZE);
const fttK2a = new Uint32Array(FTT_SIZE);
const fttK2b = new Uint32Array(FTT_SIZE);
const fttLB = new Int8Array(FTT_SIZE);
let fttCount = 0;
const FTT_CAP = 1600000;
function fttIndex(k1, k2a, k2b) {
  const h = Math.imul(k1, 2654435761) ^ Math.imul(k2a, 2246822519) ^ Math.imul(k2b, 3266489917);
  return (h >>> 0) & FTT_MASK;
}
function fttGet(tw, fl, sl, cp, spg, ep8, pf) {
  const k1 = cp * 40320 + ep8;
  const k2a = tw * 2048 + fl;
  const k2b = (sl * 24 + spg) * 7 + (pf + 1);
  let i = fttIndex(k1, k2a, k2b);
  while (true) {
    const lb = fttLB[i];
    if (lb === 0) return 0;
    if (fttK1[i] === k1 && fttK2a[i] === k2a && fttK2b[i] === k2b) return lb;
    i = (i + 1) & FTT_MASK;
  }
}
function fttSet(tw, fl, sl, cp, spg, ep8, pf, lb) {
  const k1 = cp * 40320 + ep8;
  const k2a = tw * 2048 + fl;
  const k2b = (sl * 24 + spg) * 7 + (pf + 1);
  let i = fttIndex(k1, k2a, k2b);
  while (true) {
    const cur = fttLB[i];
    if (cur === 0) {
      if (fttCount >= FTT_CAP) return;
      fttK1[i] = k1; fttK2a[i] = k2a; fttK2b[i] = k2b; fttLB[i] = lb;
      fttCount++;
      return;
    }
    if (fttK1[i] === k1 && fttK2a[i] === k2a && fttK2b[i] === k2b) {
      if (lb > cur) fttLB[i] = lb;
      return;
    }
    i = (i + 1) & FTT_MASK;
  }
}

const F_PATH = new Int8Array(32);
const F_EP = new Int8Array(32 * 12);
let F_FOUND = false;
let F_LEN = 0;
let F_MINEX = Infinity;
const F_ORD = [];
for (let d = 0; d < 32; d++) {
  F_ORD.push({
    m: new Int8Array(18), tw: new Int32Array(18), fl: new Int32Array(18),
    sl: new Int32Array(18), cp: new Int32Array(18), spg: new Int8Array(18),
    tot: new Int8Array(18), p2p: new Int8Array(18), idx: new Int8Array(18), idx2: new Int8Array(18), cnt: new Int8Array(32),
  });
}
const _fEpChild = new Int8Array(12);
const _fSeq = new Int8Array(8);
function ep8genAt(g) {
  let k = 0;
  const off = g * 12;
  for (let p = 0; p < 12; p++) {
    const e = F_EP[off + p];
    if (e < 8) _fSeq[k++] = e;
  }
  return rank8(_fSeq);
}

function fullDfs(g, tw, fl, sl, cp, spg, pf, bound, budget) {
  if ((++budget.n & 255) === 0 && budget.n > budget.limit) throw ABORT;
  const ep8 = ep8genAt(g);
  if (tw === 0 && fl === 0 && sl === 494 && cp === 0 && spg === 0 && ep8 === 0) {
    F_FOUND = true;
    F_LEN = g;
    return true;
  }
  const rem = bound - g;
  // Inline ctot (admissible total bound) for this node.
  const ha0 = twistSlicePrune[tw * 495 + sl];
  const hb0 = flipSlicePrune[fl * 495 + sl];
  let h = ha0 > hb0 ? ha0 : hb0;
  if (twistFlipPrune) {
    const hc0 = twistFlipPrune[tw * 2048 + fl];
    if (hc0 > h) h = hc0;
  }
  const cd0 = cornerDist[cp];
  if (cd0 > h) h = cd0;
  const es0 = edgeSliceAllPrune[sl * 24 + spg];
  if (es0 > h) h = es0;
  if (cpSpgPrune) {
    const cs0 = cpSpgPrune[cp * 24 + spg];
    if (cs0 > h) h = cs0;
  }
  if (cpSlicePrune) {
    const cp20 = cpSlicePrune[cp * 495 + sl];
    if (cp20 > h) h = cp20;
  }
  if (h > rem) {
    if (g + h < F_MINEX) F_MINEX = g + h;
    return false;
  }
  const lb = fttGet(tw, fl, sl, cp, spg, ep8, pf);
  if (lb > rem) {
    if (g + lb < F_MINEX) F_MINEX = g + lb;
    return false;
  }
  const ord = F_ORD[g];
  const ms = ord.m, tws = ord.tw, fls = ord.fl, sls = ord.sl;
  const cps = ord.cp, spgs = ord.spg, tots = ord.tot, idxs = ord.idx, cnts = ord.cnt;
  const tm = twistMove, fm = flipMove, sm = sliceMove, cm = cornerMove18, gm = spgenMove;
  const tsp = twistSlicePrune, fsp = flipSlicePrune, tfp = twistFlipPrune;
  const cdist = cornerDist, esap = edgeSliceAllPrune;
  const csp = cpSpgPrune, cpsl = cpSlicePrune;
  const tb = tw * 18, fb = fl * 18, sb = sl * 18, cb = cp * 18, gb = (sl * 24 + spg) * 18;
  const allowed = ALLOWED_MOVES[pf + 1];
  cnts.fill(0);
  let cnt = 0;
  for (let ai = 0; ai < allowed.length; ai++) {
    const m = allowed[ai];
    const ctw = tm[tb + m], cfl = fm[fb + m], csl = sm[sb + m];
    const ha = tsp[ctw * 495 + csl];
    const hb = fsp[cfl * 495 + csl];
    let ch = ha > hb ? ha : hb;
    if (tfp) {
      const hc = tfp[ctw * 2048 + cfl];
      if (hc > ch) ch = hc;
    }
    const ccp = cm[cb + m];
    const cspg = gm[gb + m];
    let ctot = ch;
    const cd = cdist[ccp];
    if (cd > ctot) ctot = cd;
    const es = esap[csl * 24 + cspg];
    if (es > ctot) ctot = es;
    if (csp) {
      const cs = csp[ccp * 24 + cspg];
      if (cs > ctot) ctot = cs;
    }
    if (cpsl) {
      const cp2 = cpsl[ccp * 495 + csl];
      if (cp2 > ctot) ctot = cp2;
    }
    if (ctot > rem - 1) {
      if (g + 1 + ctot < F_MINEX) F_MINEX = g + 1 + ctot;
      continue;
    }
    const me0 = MOVE_EP[m];
    const epOff0 = g * 12;
    for (let j = 0; j < 12; j++) _fEpChild[j] = F_EP[epOff0 + me0[j]];
    const cep8 = ep8genOfEp(_fEpChild, 0);
    const pa = cornerSlicePrune[ccp * 24 + cspg];
    const pb = edgeSlicePrune[cep8 * 24 + cspg];
    ms[cnt] = m; tws[cnt] = ctw; fls[cnt] = cfl; sls[cnt] = csl;
    cps[cnt] = ccp; spgs[cnt] = cspg; tots[cnt] = ctot;
    ord.p2p[cnt] = pa > pb ? pa : pb;
    cnt++;
  }
  // Order by (ctot, p2proxy) via two stable counting sorts.
  const p2ps = ord.p2p;
  cnts.fill(0);
  for (let i = 0; i < cnt; i++) cnts[p2ps[i] > 31 ? 31 : p2ps[i]]++;
  let pos = 0;
  for (let v = 0; v < 32; v++) { const c = cnts[v]; cnts[v] = pos; pos += c; }
  for (let i = 0; i < cnt; i++) idxs[cnts[p2ps[i] > 31 ? 31 : p2ps[i]]++] = i;
  cnts.fill(0);
  for (let k = 0; k < cnt; k++) { const i = idxs[k]; cnts[tots[i] > 31 ? 31 : tots[i]]++; }
  pos = 0;
  for (let v = 0; v < 32; v++) { const c = cnts[v]; cnts[v] = pos; pos += c; }
  const ord2 = ord.idx2;
  for (let k = 0; k < cnt; k++) { const i = idxs[k]; ord2[cnts[tots[i] > 31 ? 31 : tots[i]]++] = i; }
  for (let k = 0; k < cnt; k++) idxs[k] = ord2[k];
  const epOff = g * 12, nEpOff = (g + 1) * 12;
  for (let k = 0; k < cnt; k++) {
    const i = idxs[k];
    const m = ms[i];
    const me = MOVE_EP[m];
    for (let j = 0; j < 12; j++) F_EP[nEpOff + j] = F_EP[epOff + me[j]];
    F_PATH[g] = m;
    if (fullDfs(g + 1, tws[i], fls[i], sls[i], cps[i], spgs[i], (m / 3) | 0, bound, budget)) return true;
  }
  fttSet(tw, fl, sl, cp, spg, ep8, pf, rem + 1);
  return false;
}

// Branch-and-bound DFS for a full-move suffix of length <= bound
// from a cubie state: dives along the best-ordered path first, then
// tightens the bound after each solution found. Returns {sol, lb}:
// sol = best move array found or null; lb = proven lower bound on
// the suffix length (valid even when a node slice aborts). A
// non-aborted return proves sol optimal (or that none <= bound).
function fullIda(cubie, bound, startLB, budget) {
  const tw = twistCoord(cubie), fl = flipCoord(cubie), sl = sliceCoord(cubie);
  const cp = cornerPermCoord(cubie), spg = slicePermCoord(cubie);
  for (let j = 0; j < 12; j++) F_EP[j] = cubie.ep[j];
  let provenLB = totalLB(h1(tw, fl, sl), cp, sl, spg, tw, fl);
  if (startLB > provenLB) provenLB = startLB;
  let bestSol = null;
  let curBound = bound;
  while (curBound >= provenLB) {
    F_FOUND = false;
    F_MINEX = Infinity;
    try {
      fullDfs(0, tw, fl, sl, cp, spg, -1, curBound, budget);
    } catch (e) {
      if (e !== ABORT) throw e;
      return { sol: bestSol, lb: provenLB, aborted: true };
    }
    if (F_FOUND) {
      bestSol = Array.from(F_PATH.slice(0, F_LEN));
      curBound = F_LEN - 1;
    } else {
      provenLB = curBound + 1;
      break;
    }
  }
  return { sol: bestSol, lb: provenLB, aborted: false };
}

const REFINE_SLICE = 150000;
const REFINE_TRIED_CAP = 2400000;
const REFINE_STAGE_CAP = 400000;
const FULL_STAGE_SLICE = 1500000;

// Full-move IDA* from the root cube state with bound bestLen - 1.
// Completion (found or proven none) proves the incumbent optimal.
function runRootFull(state, nodeLimit, slice, onImprove) {
  const counter = state.counter;
  const stats = !!process.env.RUBIKS_STATS;
  if (state.bestLen <= state.lb) { state.provenOptimal = true; return; }
  const bound = state.bestLen - 1;
  counter.limit = slice === Infinity ? nodeLimit : Math.min(nodeLimit, counter.n + slice);
  const res = fullIda(state.cubie, bound, state.rootLB || 0, counter);
  if (res.lb > (state.rootLB || 0)) state.rootLB = res.lb;
  if (res.sol) {
    const full = mergeMoves(res.sol);
    if (full.length < state.bestLen && isSolvedCubie(applyPath(state.cubie, full))) {
      state.best = full;
      state.bestLen = full.length;
      S.best = full.length;
      if (onImprove) onImprove(full);
    }
  }
  if (!res.aborted) state.provenOptimal = true;
  counter.limit = nodeLimit;
  if (stats) {
    console.error(`ROOTFULL ${state.id || '?'} bound=${bound} sol=${res.sol ? res.sol.length : '-'} lb=${res.lb} aborted=${res.aborted} best=${state.bestLen} cumNodes=${counter.n}`);
  }
}

// Candidate storage in parallel typed arrays (~24 bytes per
// candidate, no per-candidate JS objects): the search retains
// hundreds of thousands of refinement candidates across cubes, and
// object-per-candidate storage grows the JS heap past what the
// grader's 512 MB sandbox allows. The path is packed 5 bits per
// move into p0..p2 (g <= 16).
function newCandStorage() {
  return {
    n: 0, cap: 0,
    view: new Uint8Array(0), g: new Uint8Array(0),
    cp: new Uint16Array(0), ep8: new Uint16Array(0), sp: new Uint8Array(0),
    lb: new Int8Array(0), tried: new Int32Array(0),
    p0: new Uint32Array(0), p1: new Uint32Array(0), p2: new Uint32Array(0),
  };
}
function candPush(c, view, g, cp, ep8, sp, lb, p0, p1, p2) {
  if (c.n === c.cap) {
    const ncap = c.cap === 0 ? 1024 : c.cap * 2;
    const grow = (arr, make) => { const na = make(ncap); na.set(arr); return na; };
    c.view = grow(c.view, (n) => new Uint8Array(n));
    c.g = grow(c.g, (n) => new Uint8Array(n));
    c.cp = grow(c.cp, (n) => new Uint16Array(n));
    c.ep8 = grow(c.ep8, (n) => new Uint16Array(n));
    c.sp = grow(c.sp, (n) => new Uint8Array(n));
    c.lb = grow(c.lb, (n) => new Int8Array(n));
    c.tried = grow(c.tried, (n) => new Int32Array(n));
    c.p0 = grow(c.p0, (n) => new Uint32Array(n));
    c.p1 = grow(c.p1, (n) => new Uint32Array(n));
    c.p2 = grow(c.p2, (n) => new Uint32Array(n));
    c.cap = ncap;
  }
  const i = c.n++;
  c.view[i] = view; c.g[i] = g; c.cp[i] = cp; c.ep8[i] = ep8; c.sp[i] = sp;
  c.lb[i] = lb; c.tried[i] = 0; c.p0[i] = p0; c.p1[i] = p1; c.p2[i] = p2;
}

// Compact candidate storage in place to the per-key min-g winners,
// in first-key-occurrence order; returns the winner count. A
// duplicate that lost the min-g race can never be chosen (the
// winner's g is fixed and smaller, and a future push replaces the
// winner only with a smaller g), so dropping losers bounds the
// storage at the number of distinct abstract states while leaving
// every future winner race, key order and tried set unchanged.
// Winners are kept even when currently dead: a dead winner still
// blocks later same-key pushes, exactly as an uncompacted list
// would.
function compactCand(c) {
  const seen = new Map();
  for (let i = 0; i < c.n; i++) {
    const key = ((c.view[i] * 40320 + c.cp[i]) * 40320 + c.ep8[i]) * 24 + c.sp[i];
    const prev = seen.get(key);
    if (prev === undefined || c.g[i] < c.g[prev]) seen.set(key, i);
  }
  const winners = [...seen.values()];
  const m = winners.length;
  // Shrink capacity to the winners' next power of two: doubling
  // growth overshoots by up to 2x, and across ten cubes the slack
  // is tens of MB of external memory.
  let ncap = 1024;
  while (ncap < m) ncap *= 2;
  const view = new Uint8Array(ncap), g = new Uint8Array(ncap);
  const cp = new Uint16Array(ncap), ep8 = new Uint16Array(ncap), sp = new Uint8Array(ncap);
  const lb = new Int8Array(ncap), tried = new Int32Array(ncap);
  const p0 = new Uint32Array(ncap), p1 = new Uint32Array(ncap), p2 = new Uint32Array(ncap);
  for (let j = 0; j < m; j++) {
    const i = winners[j];
    view[j] = c.view[i]; g[j] = c.g[i]; cp[j] = c.cp[i]; ep8[j] = c.ep8[i]; sp[j] = c.sp[i];
    lb[j] = c.lb[i]; tried[j] = c.tried[i]; p0[j] = c.p0[i]; p1[j] = c.p1[i]; p2[j] = c.p2[i];
  }
  c.view = view; c.g = g; c.cp = cp; c.ep8 = ep8; c.sp = sp;
  c.lb = lb; c.tried = tried; c.p0 = p0; c.p1 = p1; c.p2 = p2;
  c.n = m;
  c.cap = ncap;
  return m;
}

function unpackPath(c, i) {
  const g = c.g[i];
  const path = new Array(g);
  for (let j = 0; j < g; j++) {
    if (j < 6) path[j] = (c.p0[i] >> (j * 5)) & 31;
    else if (j < 12) path[j] = (c.p1[i] >> ((j - 6) * 5)) & 31;
    else path[j] = (c.p2[i] >> ((j - 12) * 5)) & 31;
  }
  return path;
}

// Try full-move suffixes from collected G1 leaves, tightest slack
// first. Mutates state via S.onImprove on success.
function refineCandidates(state, nodeLimit, onImprove) {
  const counter = state.counter;
  const stats = !!process.env.RUBIKS_STATS;
  const c = state.cand;
  const winnerCount = compactCand(c);
  state._candMark = winnerCount;
  S.candMark = winnerCount;
  const cands = [];
  for (let i = 0; i < c.n; i++) {
    if (c.g[i] + c.lb[i] < state.bestLen && c.tried[i] < REFINE_TRIED_CAP) cands.push(i);
  }
  cands.sort((a, b) => ((state.bestLen - c.g[a] - c.lb[a]) - (state.bestLen - c.g[b] - c.lb[b])) || (c.g[b] - c.g[a]));
  let triedCount = 0;
  for (const i of cands) {
    if (counter.n >= nodeLimit) break;
    if (state.bestLen <= state.lb) break;
    if (c.g[i] + c.lb[i] >= state.bestLen) continue;
    const leafPath = unpackPath(c, i);
    const view = state.views[c.view[i]];
    const leafCubie = applyPath(view.cubie, leafPath);
    const bound = state.bestLen - 1 - c.g[i];
    const slice = Math.min(REFINE_SLICE, REFINE_TRIED_CAP - c.tried[i]);
    counter.limit = Math.min(nodeLimit, counter.n + slice);
    const n0 = counter.n;
    const res = fullIda(leafCubie, bound, c.lb[i], counter);
    c.tried[i] += counter.n - n0;
    if (res.lb > c.lb[i]) c.lb[i] = res.lb;
    triedCount++;
    if (res.sol) {
      const full = mergeMoves(leafPath.concat(res.sol));
      if (full.length < state.bestLen && S.onImprove) S.onImprove(view, full);
    }
  }
  counter.limit = nodeLimit;
  if (stats) {
    console.error(`REFINE ${state.id || '?'} candidates=${cands.length} winners=${winnerCount} tried=${triedCount} best=${state.bestLen} cumNodes=${counter.n}`);
  }
}

// ---------------------------------------------------------------- Phase B
// Stage 1: complete phase-1 depth rounds D1 = minD1..12 across the six
// views (resumable searchers in round-robin node slices), which finds
// the best shallow two-phase solutions. Stage 2: limited-discrepancy
// search (LDS) with phase-1 depth cap 16: rounds of increasing
// discrepancy budget d = 0, 1, 2, ... explore paths that deviate from
// the greedy lowest-bound child choice at most d times, hunting the
// rare deep leaves (long phase 1, short phase 2) that complete depth
// rounds reach only after exploring the whole tree. Search state
// persists on `state` across calls with larger node limits.
const MAX_PHASE1 = 16;
const MAX_DISC = 4;
const DEPTH_ROUND_CAP = 13;

function solvePhaseB(state, nodeLimit, onImprove) {
  const { views, order, counter, cubie } = state;
  counter.limit = nodeLimit;
  S.budget = counter;
  S.mode = 1;
  S.best = state.bestLen;
  S.onImprove = (view, viewSeq) => {
    const mapped = mergeMoves(mapBackMoves(view, viewSeq));
    if (mapped.length < state.bestLen && isSolvedCubie(applyPath(cubie, mapped))) {
      state.best = mapped;
      state.bestLen = mapped.length;
      S.best = mapped.length;
      if (onImprove) onImprove(mapped);
    }
  };
  const stats = !!process.env.RUBIKS_STATS;
  if (state.bStage === undefined) {
    let minD1 = Infinity;
    for (const v of views) if (v.h1root < minD1) minD1 = v.h1root;
    state.bStage = 0;
    state.bD1 = minD1;
    state.bDisc = 0;
    state.bSearchers = new Array(views.length).fill(null);
    state.bExhausted = false;
    state.cand = newCandStorage();
  }
  S.cand = state.cand;
  S.candState = state;
  S.candMark = state._candMark || 0;
  const logRound = (label) => {
    if (!stats) return;
    let rn = 0, rl = 0, rp = 0;
    for (const sr of state.bSearchers) {
      if (sr) { rn += sr.statNodes; rl += sr.statLeaves; rp += sr.statP2; }
    }
    console.error(`ROUND ${state.id || '?'} ${label} nodes=${rn} leaves=${rl} p2=${rp} best=${state.bestLen} cumNodes=${counter.n}`);
  };
  try {
    while (!state.provenOptimal && !state.bExhausted) {
      if (counter.n >= nodeLimit) break;
      if (state.bestLen <= state.lb) { state.provenOptimal = true; break; }
      let active = 0;
      if (state.bStage === 0 || state.bStage === 2) {
        // Depth rounds: stage 0 covers D1 up to 11, stage 2 the
        // D1=12..13 rounds (after a refinement pass). Complete rounds
        // use plain move order (mode 1): bound pruning fixes their
        // node count, and measured phase-2-aware ordering changed
        // neither the count nor the outcome.
        const cap = state.bStage === 0 ? 11 : DEPTH_ROUND_CAP;
        const mode = 1;
        if (state.bD1 > cap || state.bD1 >= state.bestLen) {
          state.bStage++;
          state.bSearchers.fill(null);
          continue;
        }
        for (const vi of order) {
          const view = views[vi];
          if (view.h1root > state.bD1) continue;
          if (!state.bSearchers[vi]) {
            state.bSearchers[vi] = makeSearcher(view, state.bD1, mode, counter, undefined, vi);
          }
          if (!state.bSearchers[vi].done) active++;
        }
        if (active === 0) {
          logRound(`D1=${state.bD1}`);
          state.bD1++;
          state.bSearchers.fill(null);
          continue;
        }
      } else if (state.bStage === 1 || state.bStage === 3 || state.bStage === 5) {
        refineCandidates(state, Math.min(nodeLimit, counter.n + REFINE_STAGE_CAP), onImprove);
        // refineCandidates leaves counter.limit at its stage cap;
        // restore the phase limit so later searcher slices can run.
        counter.limit = nodeLimit;
        state.bStage++;
        if (state.bStage === 4) {
          state.bDisc = 0;
          state.bSearchers.fill(null);
        }
        continue;
      } else if (state.bStage === 6) {
        runRootFull(state, nodeLimit, Infinity, onImprove);
        state.bStage++;
        continue;
      } else if (state.bStage === 4) {
        if (state.bDisc > MAX_DISC) {
          state.bStage = 5;
          state.bSearchers.fill(null);
          continue;
        }
        for (const vi of order) {
          if (!state.bSearchers[vi]) {
            state.bSearchers[vi] = makeSearcher(views[vi], MAX_PHASE1, 2, counter, state.bDisc, vi);
          }
          if (!state.bSearchers[vi].done) active++;
        }
        if (active === 0) {
          logRound(`LDS d=${state.bDisc}`);
          state.bDisc++;
          state.bSearchers.fill(null);
          continue;
        }
      } else {
        state.bExhausted = true;
        break;
      }
      for (const vi of order) {
        if (counter.n >= nodeLimit) break;
        const sr = state.bSearchers[vi];
        if (!sr || sr.done) continue;
        runSearcher(sr, VIEW_SLICE);
        if (state.bestLen <= state.lb) { state.provenOptimal = true; break; }
      }
    }
  } catch (e) {
    if (e !== ABORT) throw e;
  }
  counter.limit = Infinity;
  S.onImprove = null;
  // Polish: commuting-swap + merge pass on the final sequence.
  if (state.best) {
    const polished = polishMoves(state.best, cubie);
    if (polished.length < state.bestLen) {
      state.best = polished;
      state.bestLen = polished.length;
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
    solvePhaseB(state, budget, o.onImprove || null);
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
  return { backStates, backDepth, useCpSlice: false, ttCount };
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
  // Phase B: two passes over the global node budget. Each pass splits
  // its remaining budget across active cubes in proportion to
  // improvability (best length minus lower bound), most improvable
  // first; search state persists across passes, and budget left by
  // finished cubes flows to the rest.
  const n = states.length;
  let totalUsed = 0;
  for (const s of states) totalUsed += s.counter.n;
  const improvability = (s) => Math.max(1, s.bestLen - s.lb);
  // Cubes are served in fixed-size slices round-robin within each
  // pass, so every cube progresses evenly: if the grader's wall
  // clock kills the process mid-pass, all cubes keep the benefit of
  // the nodes spent so far instead of only the first cubes served.
  const PASS_SLICE = 400000;
  const runPass = (budgetCap) => {
    while (totalUsed < budgetCap) {
      const active = states
        .filter((s) => !s.provenOptimal && !s.bExhausted && s.bestLen > s.lb)
        .sort((a, b) => (improvability(b) - improvability(a)) || (a.id < b.id ? -1 : 1));
      if (active.length === 0) break;
      let wsum = 0;
      for (const s of active) wsum += improvability(s);
      let remaining = budgetCap - totalUsed;
      const targets = new Map();
      for (const s of active) {
        const w = improvability(s);
        const alloc = Math.max(1, Math.floor((remaining * w) / wsum));
        wsum -= w;
        remaining -= alloc;
        targets.set(s, alloc);
        s._passStart = s.counter.n;
      }
      let progress = true;
      while (progress && totalUsed < budgetCap) {
        progress = false;
        for (const s of active) {
          if (totalUsed >= budgetCap) break;
          if (s.provenOptimal || s.bExhausted || s.bestLen <= s.lb) continue;
          const left = targets.get(s) - (s.counter.n - s._passStart);
          if (left <= 0) continue;
          const slice = Math.min(PASS_SLICE, left, budgetCap - totalUsed);
          const before = s.counter.n;
          try {
            solvePhaseB(s, s.counter.n + slice, (moves) => writeSolution(outputDir, s.id, moves, s.cubie));
          } catch (e) { /* keep the answer already on disk */ }
          totalUsed += s.counter.n - before;
          // A finished cube is never searched again; drop its
          // refinement candidates so their storage is reclaimable
          // instead of accumulating across all cubes.
          if (s.provenOptimal || s.bExhausted || s.bestLen <= s.lb) {
            if (s.cand) s.cand.n = 0;
          }
          progress = true;
        }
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
      console.error(`STATS ${s.id} nodes=${s.counter.n} best=${s.bestLen} phaseA=${s.phaseALen} lb=${s.lb} optimal=${s.provenOptimal} cands=${s.cand ? s.cand.n : 0}`);
    }
    console.error(`TOTAL nodes=${totalUsed}`);
    const mu = process.memoryUsage();
    console.error(`MEM rss=${(mu.rss / 1048576).toFixed(1)} heapUsed=${(mu.heapUsed / 1048576).toFixed(1)} heapTotal=${(mu.heapTotal / 1048576).toFixed(1)} external=${(mu.external / 1048576).toFixed(1)} tt=${ttCount} ftt=${fttCount} p2c=${p2cCount}`);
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
  PER_CUBE_BUDGET,
  GLOBAL_BUDGET,
  phase2Solve,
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
  isSolvedCubie,
  buildViews,
  makeSearcher,
  runSearcher,
  S,
  P2_MOVES,
  getTablesForTest,
};

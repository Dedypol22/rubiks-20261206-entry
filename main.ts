// Rubik's Cube solver for make.fun rubiks-cube-solver-01-run-20261206.
// Kociemba two-phase with multi-view optimal improvement (Phase B).
// Everything is derived at runtime from a 3D cubie model: facelet
// permutations, cubie moves, coordinates, move tables and pruning tables.
// Deterministic: search budgets are node counts only (no clocks, no RNG).

import fs from 'node:fs';
import path from 'node:path';

// ---------------------------------------------------------------- constants
const FACES = ['U', 'R', 'F', 'D', 'L', 'B'];
const SOLVED_STR = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';
const FACE_OF_CHAR = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 };

// Budgets (node counts; calibrated so table build + 10 cubes <= 15 s on 1 CPU)
const PHASE_A_VIEW_SLICE = 300000;
const PER_CUBE_BUDGET = 6000000;
const GLOBAL_BUDGET = 40000000;
const MEMO_CAP = 500000;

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

// cubie moves derived from the facelet permutations
const MOVE_CP = [], MOVE_CO = [], MOVE_EP = [], MOVE_EO = [];
{
  const solvedColours = new Int8Array(54);
  for (let i = 0; i < 54; i++) solvedColours[i] = (i / 9) | 0;
  for (let m = 0; m < 18; m++) {
    const mc = coloursToCubie(applyMoveColours(solvedColours, m));
    MOVE_CP.push(mc.cp); MOVE_CO.push(mc.co); MOVE_EP.push(mc.ep); MOVE_EO.push(mc.eo);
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
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];
const BINOM = [];
for (let n = 0; n < 13; n++) {
  BINOM.push(new Array(13).fill(0));
  BINOM[n][0] = 1;
  for (let k = 1; k <= n; k++) BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}
const POW3 = [1, 3, 9, 27, 81, 243, 729];
const POW2 = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];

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
function sliceCoord(s) {
  let v = 0, k = 1;
  for (let i = 0; i < 12; i++) {
    if (s.ep[i] >= 8) { v += BINOM[i][k]; k++; }
  }
  return v;
}
function permRank(p, n) {
  let r = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    r += c * FACT[n - 1 - i];
  }
  return r;
}
function permUnrank(rank, n, out) {
  const elems = [];
  for (let i = 0; i < n; i++) elems.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const idx = (rank / f) | 0;
    rank -= idx * f;
    out[i] = elems.splice(idx, 1)[0];
  }
  return out;
}
function cornerPermCoord(s) { return permRank(s.cp, 8); }
function edge8Coord(s) {
  const seq = [];
  for (let i = 0; i < 12; i++) if (s.ep[i] < 8) seq.push(s.ep[i]);
  return permRank(seq, 8);
}
function slicePermCoord(s) {
  const seq = [];
  for (let i = 0; i < 12; i++) if (s.ep[i] >= 8) seq.push(s.ep[i] - 8);
  return permRank(seq, 4);
}
function sliceUnrank(rank) {
  const res = [0, 0, 0, 0];
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (BINOM[p + 1][k] <= rank) p++;
    res[k - 1] = p;
    rank -= BINOM[p][k];
  }
  return res;
}

function repTwist(v) {
  const s = identityCubie();
  let sum = 0;
  for (let i = 0; i < 7; i++) { const d = v % 3; v = (v / 3) | 0; s.co[i] = d; sum += d; }
  s.co[7] = (3 - (sum % 3)) % 3;
  return s;
}
function repFlip(v) {
  const s = identityCubie();
  let sum = 0;
  for (let i = 0; i < 11; i++) { const d = v & 1; v >>= 1; s.eo[i] = d; sum += d; }
  s.eo[11] = sum & 1;
  return s;
}
function repSlice(v) {
  const s = identityCubie();
  const pos = sliceUnrank(v);
  const isSlicePos = new Array(12).fill(false);
  pos.forEach((p) => { isSlicePos[p] = true; });
  let ud = 0, sl = 8;
  for (let i = 0; i < 12; i++) s.ep[i] = isSlicePos[i] ? sl++ : ud++;
  return s;
}
function repCornerPerm(v) {
  const s = identityCubie();
  permUnrank(v, 8, s.cp);
  return s;
}
function repEdge8(v) {
  const s = identityCubie();
  permUnrank(v, 8, s.ep);
  return s;
}
function repSlicePerm(v) {
  const s = identityCubie();
  const tmp = [0, 0, 0, 0];
  permUnrank(v, 4, tmp);
  for (let i = 0; i < 4; i++) s.ep[8 + i] = 8 + tmp[i];
  return s;
}

// phase-2 moves: U,U2,U',R2,F2,D,D2,D',L2,B2
const P2_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];

// ---------------------------------------------------------------- tables
let tablesBuilt = false;
let twistMove, flipMove, sliceMove, cornerMove, edge8Move, slicePermMove;
let flipSlicePrune, twistSlicePrune, cornerSlicePrune, edgeSlicePrune;
let cornerMove18, cornerAllPrune, cornerMove18x495;
let spgenMove, edgeSliceAllPrune;
let cpSlicePrune;
const BACK_SIZE = 1 << 23;
let backKeys, backDistArr;
function backIndex(key) {
  let x = Math.imul(key | 0, 2654435761);
  x ^= Math.imul((key / 4294967296) | 0, 2246822519);
  return (x >>> 0) & (BACK_SIZE - 1);
}
function backInsert(key, d) {
  let i = backIndex(key);
  while (backKeys[i] !== -1) i = (i + 1) & (BACK_SIZE - 1);
  backKeys[i] = key;
  backDistArr[i] = d;
}
function backDist(key) {
  let i = backIndex(key);
  while (true) {
    const k = backKeys[i];
    if (k === key) return backDistArr[i];
    if (k === -1) return -1;
    i = (i + 1) & (BACK_SIZE - 1);
  }
}

function buildMoveTable(size, repFn, coordFn, moves) {
  const table = new Int32Array(size * moves.length);
  const tmp = identityCubie();
  for (let v = 0; v < size; v++) {
    const rep = repFn(v);
    for (let s = 0; s < moves.length; s++) {
      applyCubieMove(rep, moves[s], tmp);
      table[v * moves.length + s] = coordFn(tmp);
    }
  }
  return table;
}

function bfsPrune(size, start, expand) {
  const dist = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  dist[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const idx = queue[head++];
    const d = dist[idx] + 1;
    expand(idx, (nidx) => {
      if (dist[nidx] === 255) { dist[nidx] = d; queue[tail++] = nidx; }
    });
  }
  return dist;
}

// Tight BFS over (coordA, slice) with 18 moves, start (0, 494).
function bfsPair495(sizeA, moveA) {
  const size = sizeA * 495;
  const dist = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  dist[494] = 0;
  queue[tail++] = 494;
  const sm = sliceMove;
  while (head < tail) {
    const idx = queue[head++];
    const d = dist[idx] + 1;
    const a = (idx / 495) | 0;
    const b = idx - a * 495;
    const ab = a * 18, bb = b * 18;
    for (let m = 0; m < 18; m++) {
      const nidx = moveA[ab + m] * 495 + sm[bb + m];
      if (dist[nidx] === 255) { dist[nidx] = d; queue[tail++] = nidx; }
    }
  }
  return dist;
}
// Tight BFS over (perm40320, slicePerm24) with 10 phase-2 moves.
function bfsPair24(moveA) {
  const size = 40320 * 24;
  const dist = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  dist[0] = 0;
  queue[tail++] = 0;
  const sm = slicePermMove;
  while (head < tail) {
    const idx = queue[head++];
    const d = dist[idx] + 1;
    const a = (idx / 24) | 0;
    const b = idx - a * 24;
    const ab = a * 10, bb = b * 10;
    for (let s = 0; s < 10; s++) {
      const nidx = moveA[ab + s] * 24 + sm[bb + s];
      if (dist[nidx] === 255) { dist[nidx] = d; queue[tail++] = nidx; }
    }
  }
  return dist;
}

function buildTables() {
  if (tablesBuilt) return;
  const all18 = [];
  for (let m = 0; m < 18; m++) all18.push(m);
  twistMove = buildMoveTable(2187, repTwist, twistCoord, all18);
  flipMove = buildMoveTable(2048, repFlip, flipCoord, all18);
  sliceMove = buildMoveTable(495, repSlice, sliceCoord, all18);
  cornerMove = buildMoveTable(40320, repCornerPerm, cornerPermCoord, P2_MOVES);
  cornerMove18 = buildMoveTable(40320, repCornerPerm, cornerPermCoord, all18);
  cornerMove18x495 = new Int32Array(40320 * 18);
  for (let i = 0; i < 40320 * 18; i++) cornerMove18x495[i] = cornerMove18[i] * 495;
  cornerAllPrune = bfsPrune(40320, 0, (idx, emit) => {
    const b = idx * 18;
    for (let m = 0; m < 18; m++) emit(cornerMove18[b + m]);
  });
  edge8Move = buildMoveTable(40320, repEdge8, edge8Coord, P2_MOVES);
  slicePermMove = buildMoveTable(24, repSlicePerm, slicePermCoord, P2_MOVES);

  flipSlicePrune = bfsPair495(2048, flipMove);
  twistSlicePrune = bfsPair495(2187, twistMove);
  cornerSlicePrune = bfsPair24(cornerMove);
  edgeSlicePrune = bfsPair24(edge8Move);
  // Slice-edge permutation for arbitrary states (slice cubies in
  // ascending position order) and its move table over (slice, spgen).
  spgenMove = new Int32Array(495 * 24 * 18);
  {
    const tmp = identityCubie();
    const perm = [0, 0, 0, 0];
    for (let slice = 0; slice < 495; slice++) {
      const pos = sliceUnrank(slice);
      for (let spg = 0; spg < 24; spg++) {
        const rep = repSlice(slice);
        permUnrank(spg, 4, perm);
        for (let i = 0; i < 4; i++) rep.ep[pos[i]] = 8 + perm[i];
        for (let m = 0; m < 18; m++) {
          applyCubieMove(rep, m, tmp);
          spgenMove[(slice * 24 + spg) * 18 + m] = slicePermCoord(tmp);
        }
      }
    }
  }
  // Distance (all 18 moves) to bring the slice edges home: positions
  // (slice == 494) and order (spgen == 0).
  edgeSliceAllPrune = bfsPrune(495 * 24, 494 * 24, (idx, emit) => {
    const slice = (idx / 24) | 0;
    const spg = idx - slice * 24;
    const sb = slice * 18, gb = idx * 18;
    for (let m = 0; m < 18; m++) emit(sliceMove[sb + m] * 24 + spgenMove[gb + m]);
  });
  // Distance (all 18 moves) in the (cornerPerm, slice) projection to
  // (0, 494): remaining moves must solve the corners while bringing the
  // slice edges into the slice. Stronger than either projection alone.
  // Tight BFS loop (the generic closure BFS is too slow at 20M states).
  {
    const size = 40320 * 495;
    const dist = new Uint8Array(size).fill(255);
    const queue = new Int32Array(size);
    const cm495 = cornerMove18x495, sm = sliceMove;
    let head = 0, tail = 0;
    dist[494] = 0;
    queue[tail++] = 494;
    while (head < tail) {
      const idx = queue[head++];
      const d = dist[idx] + 1;
      const cp = (idx / 495) | 0;
      const slice = idx - cp * 495;
      const cb = cp * 18, sb = slice * 18;
      for (let m = 0; m < 18; m++) {
        const nidx = cm495[cb + m] + sm[sb + m];
        if (dist[nidx] === 255) { dist[nidx] = d; queue[tail++] = nidx; }
      }
    }
    cpSlicePrune = dist;
  }
  // Backward phase-2 table: exact phase-2 distance for every G1 state
  // within 7 moves of solved, in an open-addressing hash table keyed by
  // memoKey(cp, ep8, sp). Paths are reconstructed by distance descent.
  {
    backKeys = new Float64Array(BACK_SIZE).fill(-1);
    backDistArr = new Int8Array(BACK_SIZE);
    const qcp = new Int32Array(6000000);
    const qep = new Int32Array(6000000);
    const qsp = new Int32Array(6000000);
    const qd = new Int8Array(6000000);
    let head = 0, tail = 0;
    backInsert(0, 0);
    qcp[tail] = 0; qep[tail] = 0; qsp[tail] = 0; qd[tail] = 0; tail++;
    const bk = backKeys, bd = backDistArr;
    while (head < tail) {
      const cp = qcp[head], ep8 = qep[head], sp = qsp[head], d = qd[head];
      head++;
      if (d >= 7) continue;
      const cb = cp * 10, eb = ep8 * 10, sb = sp * 10;
      for (let s = 0; s < 10; s++) {
        const ncp = cornerMove[cb + s], nep = edge8Move[eb + s], nsp = slicePermMove[sb + s];
        const nkey = (ncp * 40320 + nep) * 24 + nsp;
        let x = Math.imul(nkey | 0, 2654435761);
        x ^= Math.imul((nkey / 4294967296) | 0, 2246822519);
        let i = (x >>> 0) & (BACK_SIZE - 1);
        let found = false;
        while (true) {
          const k = bk[i];
          if (k === nkey) { found = true; break; }
          if (k === -1) break;
          i = (i + 1) & (BACK_SIZE - 1);
        }
        if (!found) {
          bk[i] = nkey;
          bd[i] = d + 1;
          qcp[tail] = ncp; qep[tail] = nep; qsp[tail] = nsp; qd[tail] = d + 1; tail++;
        }
      }
    }
  }
  tablesBuilt = true;
}

function h1(twist, flip, slice) {
  const a = twistSlicePrune[twist * 495 + slice];
  const b = flipSlicePrune[flip * 495 + slice];
  return a > b ? a : b;
}
function h2(cp, ep8, sp) {
  const a = cornerSlicePrune[cp * 24 + sp];
  const b = edgeSlicePrune[ep8 * 24 + sp];
  return a > b ? a : b;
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
function moveAllowed(prevFace, face, prevPrevFace) {
  if (prevFace < 0) return true;
  if (face === prevFace) return false;
  if (prevFace === 0 && face === 3) return false; // no D after U
  if (prevFace === 1 && face === 4) return false; // no L after R
  if (prevFace === 2 && face === 5) return false; // no B after F
  // Three consecutive moves on one axis always combine into <= 2 moves.
  if (prevPrevFace >= 0 && (face % 3) === (prevFace % 3) && (face % 3) === (prevPrevFace % 3)) return false;
  return true;
}
// Allowed move lists per (prevFace, prevPrevFace), indexed
// (prevFace + 1) * 7 + (prevPrevFace + 1).
const ALLOWED_MOVES = [];
for (let pf = -1; pf < 6; pf++) {
  for (let ppf = -1; ppf < 6; ppf++) {
    const list = [];
    for (let m = 0; m < 18; m++) if (moveAllowed(pf, (m / 3) | 0, ppf)) list.push(m);
    ALLOWED_MOVES.push(Int8Array.from(list));
  }
}
function tick(budget) {
  if (++budget.n > budget.limit) throw ABORT;
}

// ordered child moves for phase 1, per depth scratch arrays
const ORD_M = [];
const ORD_H = [];
for (let d = 0; d < 32; d++) { ORD_M.push(new Int8Array(18)); ORD_H.push(new Int8Array(18)); }
function orderPhase1Moves(twist, flip, slice, prevFace, depth, prevPrevFace) {
  const ms = ORD_M[depth], hs = ORD_H[depth];
  let cnt = 0;
  const tb = twist * 18, fb = flip * 18, sb = slice * 18;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (!moveAllowed(prevFace, face, prevPrevFace)) continue;
    const h = h1(twistMove[tb + m], flipMove[fb + m], sliceMove[sb + m]);
    let i = cnt++;
    while (i > 0 && hs[i - 1] > h) { ms[i] = ms[i - 1]; hs[i] = hs[i - 1]; i--; }
    ms[i] = m; hs[i] = h;
  }
  return cnt;
}
const ORD2_M = [];
const ORD2_H = [];
for (let d = 0; d < 32; d++) { ORD2_M.push(new Int8Array(10)); ORD2_H.push(new Int8Array(10)); }
function orderPhase2Moves(cp, ep8, sp, prevFace, depth, prevPrevFace) {
  const ms = ORD2_M[depth];
  let cnt = 0;
  for (let s = 0; s < 10; s++) {
    const m = P2_MOVES[s];
    const face = (m / 3) | 0;
    if (!moveAllowed(prevFace, face, prevPrevFace)) continue;
    ms[cnt++] = s;
  }
  return cnt;
}

// ---------------------------------------------------------------- phase 2
const TT_SIZE = 1 << 20;
const TT_CAP = 700000;
function newMemo() {
  return {
    exact: new Map(),
    found: new Map(),
    ttKeys: new Float64Array(TT_SIZE).fill(-1),
    ttLB: new Int8Array(TT_SIZE),
    ttCount: 0,
  };
}
// TT keys include the move-pruning context (previous two faces): a failed
// search under one context does not bound the distance under another.
function ttKey(cp, ep8, sp, prevFace, prevPrevFace) {
  return memoKey(cp, ep8, sp) * 49 + (prevFace + 1) * 7 + (prevPrevFace + 1);
}
function ttIndex(key) {
  let x = Math.imul(key | 0, 2654435761);
  x ^= Math.imul((key / 4294967296) | 0, 2246822519);
  return (x >>> 0) & (TT_SIZE - 1);
}
function ttGet(memo, key) {
  let i = ttIndex(key);
  while (true) {
    const k = memo.ttKeys[i];
    if (k === key) return memo.ttLB[i];
    if (k === -1) return 0;
    i = (i + 1) & (TT_SIZE - 1);
  }
}
function ttSet(memo, key, lb) {
  let i = ttIndex(key);
  while (true) {
    const k = memo.ttKeys[i];
    if (k === key) {
      if (lb > memo.ttLB[i]) memo.ttLB[i] = lb;
      return;
    }
    if (k === -1) {
      if (memo.ttCount >= TT_CAP) return;
      memo.ttKeys[i] = key;
      memo.ttLB[i] = lb;
      memo.ttCount++;
      return;
    }
    i = (i + 1) & (TT_SIZE - 1);
  }
}
function memoKey(cp, ep8, sp) { return (cp * 40320 + ep8) * 24 + sp; }

const P2_STACK_KEY = new Float64Array(24);
// Allowed phase-2 move indices per (prevFace, prevPrevFace).
const P2_ALLOWED = [];
for (let pf = -1; pf < 6; pf++) {
  for (let ppf = -1; ppf < 6; ppf++) {
    const list = [];
    for (let s = 0; s < 10; s++) if (moveAllowed(pf, (P2_MOVES[s] / 3) | 0, ppf)) list.push(s);
    P2_ALLOWED.push(Int8Array.from(list));
  }
}
function phase2DFS(cp, ep8, sp, depth, bound, prevFace, path, budget, state, memo, prevPrevFace) {
  tick(budget);
  const ha = cornerSlicePrune[cp * 24 + sp];
  const hb = edgeSlicePrune[ep8 * 24 + sp];
  const h = ha > hb ? ha : hb;
  if (h === 0) {
    state.found = Array.from(path.slice(0, depth));
    return true;
  }
  let key = -1;
  if (depth + h > bound) {
    if (depth + h < state.minEx) state.minEx = depth + h;
    if (memo) {
      key = ttKey(cp, ep8, sp, prevFace, prevPrevFace);
      ttSet(memo, key, h);
    }
    return false;
  }
  if (memo) {
    key = ttKey(cp, ep8, sp, prevFace, prevPrevFace);
    P2_STACK_KEY[depth] = key;
    const ex = memo.exact.size > 0 ? memo.exact.get(key) : undefined;
    if (ex !== undefined && depth + ex.length <= bound) {
      state.found = Array.from(path.slice(0, depth)).concat(ex);
      return true;
    }
    const lb = ttGet(memo, key);
    if (lb > 0 && depth + lb > bound) {
      if (depth + lb < state.minEx) state.minEx = depth + lb;
      return false;
    }
    if (h <= 7) {
      const bd = backDist(memoKey(cp, ep8, sp));
      if (bd >= 0) {
        if (depth + bd > bound) {
          if (depth + bd < state.minEx) state.minEx = depth + bd;
          ttSet(memo, key, bd);
          return false;
        }
        const p = backPath(cp, ep8, sp, prevFace, prevPrevFace);
        if (p) {
          state.found = Array.from(path.slice(0, depth)).concat(p);
          if (memo.exact.size < MEMO_CAP) {
            for (let d = 0; d <= depth; d++) {
              memo.exact.set(P2_STACK_KEY[d], state.found.slice(d));
            }
          }
          return true;
        }
      }
    }
  }
  const ms = P2_ALLOWED[(prevFace + 1) * 7 + (prevPrevFace + 1)];
  const cb = cp * 10, eb = ep8 * 10, sb = sp * 10;
  for (let i = 0; i < ms.length; i++) {
    const s = ms[i];
    path[depth] = P2_MOVES[s];
    if (phase2DFS(cornerMove[cb + s], edge8Move[eb + s], slicePermMove[sb + s],
                  depth + 1, bound, (P2_MOVES[s] / 3) | 0, path, budget, state, memo, prevFace)) {
      if (memo && memo.exact.size < MEMO_CAP) {
        // The found path is optimal for every state along it.
        const L = state.found.length;
        for (let d = 0; d <= depth; d++) {
          memo.exact.set(P2_STACK_KEY[d], state.found.slice(d));
        }
        void L;
      }
      return true;
    }
  }
  if (memo) ttSet(memo, key, bound - depth + 1);
  return false;
}

// Reconstruct a shortest phase-2 path by descending the backward
// table, respecting the move-pruning context (small backtracking DFS,
// depth <= 7). Returns null when no context-compliant descent exists.
function backPath(cp, ep8, sp, prevFace, prevPrevFace) {
  const d0 = backDist(memoKey(cp, ep8, sp));
  if (d0 < 0) return null;
  const path = [];
  function dfs(cp, ep8, sp, d, pf, ppf) {
    if (d === 0) return true;
    const cb = cp * 10, eb = ep8 * 10, sb = sp * 10;
    for (let s = 0; s < 10; s++) {
      const m = P2_MOVES[s];
      const face = (m / 3) | 0;
      if (!moveAllowed(pf, face, ppf)) continue;
      const ncp = cornerMove[cb + s], nep = edge8Move[eb + s], nsp = slicePermMove[sb + s];
      if (backDist(memoKey(ncp, nep, nsp)) !== d - 1) continue;
      path.push(m);
      if (dfs(ncp, nep, nsp, d - 1, face, pf)) return true;
      path.pop();
    }
    return false;
  }
  return dfs(cp, ep8, sp, d0, prevFace, prevPrevFace) ? path : null;
}

function phase2Solve(coords, maxBound, memo, budget) {
  const key = ttKey(coords.cp, coords.ep8, coords.sp, -1, -1);
  const exact = memo.exact.get(key);
  if (exact !== undefined) return exact.length <= maxBound ? exact : null;
  const bd = backDist(memoKey(coords.cp, coords.ep8, coords.sp));
  if (bd >= 0) {
    if (bd > maxBound) { ttSet(memo, key, bd); return null; }
    const p = backPath(coords.cp, coords.ep8, coords.sp, -1, -1);
    if (p) {
      if (memo.exact.size < MEMO_CAP) memo.exact.set(key, p);
      return p;
    }
  }
  const lb = ttGet(memo, key);
  let bound = Math.max(h2(coords.cp, coords.ep8, coords.sp), lb);
  if (bound > maxBound) return null;
  const path = new Int8Array(20);
  let prevBound = bound - 1;
  while (bound <= maxBound) {
    const state = { found: null, minEx: Infinity };
    phase2DFS(coords.cp, coords.ep8, coords.sp, 0, bound, -1, path, budget, state, memo, -1);
    if (state.found) {
      if (state.found.length === bound) {
        if (memo.exact.size < MEMO_CAP) memo.exact.set(key, state.found);
      } else {
        ttSet(memo, key, prevBound + 1);
      }
      return state.found;
    }
    prevBound = bound;
    bound = state.minEx;
    if (!isFinite(bound)) break;
  }
  ttSet(memo, key, maxBound + 1);
  return null;
}

// ---------------------------------------------------------------- phase 1
function phase1Collect(cubie, bound, maxLeaves, budget) {
  const leaves = [];
  const path = new Int8Array(16);
  let minEx = Infinity;
  // Iterative typed-array DFS (children ordered by h1 so G1 leaves
  // surface early within the leaf cap).
  const twA = new Int32Array(16), flA = new Int32Array(16), slA = new Int32Array(16);
  const pfA = new Int8Array(16), ppfA = new Int8Array(16), nextA = new Int8Array(16);
  const cntA = new Int8Array(16), hA = new Int8Array(16), entered = new Uint8Array(16);
  const movesA = new Int8Array(16 * 18);
  twA[0] = twistCoord(cubie); flA[0] = flipCoord(cubie); slA[0] = sliceCoord(cubie);
  pfA[0] = -1; ppfA[0] = -1;
  let aborted = false;
  try {
    let depth = 0;
    while (depth >= 0) {
      if (leaves.length >= maxLeaves) break;
      if (!entered[depth]) {
        tick(budget);
        entered[depth] = 1;
        const h = h1(twA[depth], flA[depth], slA[depth]);
        hA[depth] = h;
        if (depth + h > bound) {
          if (depth + h < minEx) minEx = depth + h;
          depth--;
          continue;
        }
        if (twA[depth] === 0 && flA[depth] === 0 && slA[depth] === 494) {
          leaves.push({ path: Array.from(path.slice(0, depth)), depth });
          depth--;
          continue;
        }
        if (depth >= bound) { depth--; continue; }
        const cnt = orderPhase1Moves(twA[depth], flA[depth], slA[depth], pfA[depth], depth, ppfA[depth]);
        movesA.set(ORD_M[depth].subarray(0, cnt), depth * 18);
        cntA[depth] = cnt;
        nextA[depth] = 0;
      }
      const tb = twA[depth] * 18, fb = flA[depth] * 18, sb = slA[depth] * 18;
      const mb = depth * 18;
      if (depth === bound - 1) {
        // Leaves at depth == bound come only from h1 == 1 nodes here:
        // expand just the moves that reach G1.
        if (hA[depth] === 1) {
          while (nextA[depth] < cntA[depth] && leaves.length < maxLeaves) {
            const m = movesA[mb + nextA[depth]++];
            if (twistMove[tb + m] === 0 && flipMove[fb + m] === 0 && sliceMove[sb + m] === 494) {
              path[depth] = m;
              leaves.push({ path: Array.from(path.slice(0, depth + 1)), depth: depth + 1 });
            }
          }
        }
        depth--;
        continue;
      }
      if (nextA[depth] < cntA[depth]) {
        const m = movesA[mb + nextA[depth]++];
        path[depth] = m;
        const nd = depth + 1;
        twA[nd] = twistMove[tb + m]; flA[nd] = flipMove[fb + m]; slA[nd] = sliceMove[sb + m];
        pfA[nd] = (m / 3) | 0; ppfA[nd] = pfA[depth]; entered[nd] = 0;
        depth = nd;
        continue;
      }
      depth--;
    }
  } catch (e) {
    if (e !== ABORT) throw e;
    aborted = true;
  }
  return { leaves, minEx, aborted };
}

const _leafA = identityCubie();
const _leafB = identityCubie();
function leafCoords(cubie, pathMoves) {
  let cur = _leafA;
  let nxt = _leafB;
  cur.cp.set(cubie.cp); cur.co.set(cubie.co); cur.ep.set(cubie.ep); cur.eo.set(cubie.eo);
  for (const m of pathMoves) {
    applyCubieMove(cur, m, nxt);
    const tmp = cur; cur = nxt; nxt = tmp;
  }
  return { cp: cornerPermCoord(cur), ep8: edge8Coord(cur), sp: slicePermCoord(cur) };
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
    views.push({ cubie, back, inverse: false, memo: newMemo() });
    views.push({ cubie: inverseCubie(cubie), back, inverse: true, memo: newMemo() });
  }
  return views;
}
function mapBackMoves(view, moves) {
  let ms = view.inverse ? invertMoves(moves) : moves;
  return ms.map((m) => view.back[(m / 3) | 0] * 3 + (m % 3));
}

// ---------------------------------------------------------------- Phase A
function phaseAView(view, budget, maxBound) {
  const cubie = view.cubie;
  const p1LB = h1(twistCoord(cubie), flipCoord(cubie), sliceCoord(cubie));
  let best = null;
  let bestLen = Infinity;
  const seen = new Set();
  function processLeaves(leaves) {
    const infos = [];
    for (const l of leaves) {
      const k = l.path.join(',');
      if (seen.has(k)) continue;
      seen.add(k);
      const coords = leafCoords(cubie, l.path);
      const p2 = Math.max(
        h2(coords.cp, coords.ep8, coords.sp),
        backDist(memoKey(coords.cp, coords.ep8, coords.sp)),
        cpSlicePrune[coords.cp * 495 + 494],
      );
      infos.push({ path: l.path, depth: l.depth, coords, total: l.depth + p2 });
    }
    infos.sort((a, b) => (a.total - b.total) || (a.depth - b.depth));
    for (const info of infos) {
      // Merged length is at least total - 1 (one merge saving).
      if (info.total > bestLen) break;
      const maxBound = best === null
        ? Math.min(18, info.total + 6 - info.depth)
        : bestLen - 1 - info.depth;
      const sol2 = phase2Solve(info.coords, maxBound, view.memo, budget);
      if (sol2) {
        const merged = mergeMoves(info.path.concat(sol2));
        if (merged.length < bestLen) { best = merged; bestLen = merged.length; }
      }
    }
    if (best === null && infos.length > 0) {
      const sol2 = phase2Solve(infos[0].coords, 18, view.memo, budget);
      if (sol2) {
        const merged = mergeMoves(infos[0].path.concat(sol2));
        best = merged; bestLen = merged.length;
      }
    }
  }
  try {
    let bound = p1LB;
    let res = phase1Collect(cubie, bound, 300, budget);
    while (res.leaves.length === 0 && !res.aborted && bound < 12 && isFinite(res.minEx)) {
      bound = res.minEx;
      res = phase1Collect(cubie, bound, 300, budget);
    }
    if (res.leaves.length === 0) return { moves: null, len: Infinity, p1LB };
    processLeaves(res.leaves);
    const mb = maxBound === undefined ? bound : Math.min(maxBound, 12);
    while (bound < mb) {
      bound++;
      res = phase1Collect(cubie, bound, 300, budget);
      processLeaves(res.leaves);
    }
    void bound;
  } catch (e) {
    if (e !== ABORT) throw e;
  }
  return { moves: best, len: bestLen, p1LB };
}

function solvePhaseA(colours) {
  buildTables();
  const cubie = coloursToCubie(colours);
  const views = buildViews(colours);
  const counter = { n: 0, limit: Infinity };
  let best = null;
  let bestLen = Infinity;
  let lb = 0;
  for (const view of views) {
    counter.limit = counter.n + PHASE_A_VIEW_SLICE;
    const r = phaseAView(view, counter);
    view.phaseALen = r.len;
    if (r.p1LB > lb) lb = r.p1LB;
    if (r.moves) {
      const mapped = mergeMoves(mapBackMoves(view, r.moves));
      if (mapped.length < bestLen && isSolvedCubie(applyPath(cubie, mapped))) {
        best = mapped; bestLen = mapped.length;
      }
    }
  }
  // Extra collect rounds (bound+2) in the two most promising views.
  const byLen = views.map((v, i) => i)
    .sort((a, b) => ((views[a].phaseALen || 99) - (views[b].phaseALen || 99)) || (a - b));
  for (const vi of byLen.slice(0, 2)) {
    counter.limit = counter.n + 1200000;
    const r = phaseAView(views[vi], counter, h1(twistCoord(views[vi].cubie), flipCoord(views[vi].cubie), sliceCoord(views[vi].cubie)) + 2);
    counter.limit = Infinity;
    if (r.moves) {
      const mapped = mergeMoves(mapBackMoves(views[vi], r.moves));
      if (mapped.length < bestLen && isSolvedCubie(applyPath(cubie, mapped))) {
        best = mapped; bestLen = mapped.length;
      }
    }
  }
  counter.limit = Infinity;
  if (best === null || bestLen > 23) {
    // Fallback: identity view with a large budget (plain two-phase).
    counter.limit = counter.n + 6000000;
    const r = phaseAView(views[0], counter);
    counter.limit = Infinity;
    if (r.moves) {
      const mapped = mergeMoves(mapBackMoves(views[0], r.moves));
      if (mapped.length < bestLen && isSolvedCubie(applyPath(cubie, mapped))) {
        best = mapped; bestLen = mapped.length;
      }
    }
  }
  return { cubie, views, counter, best, bestLen, lb, phaseALen: bestLen };
}

// ---------------------------------------------------------------- Phase B
// Optimal search in one view, in stages of phase-1 depth limit
// d1 = 12, 13, ... (some phase-1 solution always exists within 12,
// but an optimal total can need a deeper leaf). Each stage collects
// its G1 leaves with one resumable explicit-stack DFS (pruned by
// depth + h1 <= d1 and by the total-length bound
// depth + max(h1, cornerAll, edgeSliceAll, cpSlice) <= F, where deep
// stages run f-bounded passes with F ascending so improving leaves
// surface early; depth-d1 leaves via G1-expansions of h1 == 1 nodes
// at depth d1-1; leaves deduplicated by phase-2 coordinates at
// minimal depth) into a priority queue keyed by total lower bound
// (depth + lb2 - 1, allowing one move of merge saving). Collects run
// in chunks with greedy leaf processing in between (an early
// improvement tightens curT and prunes the rest of the tree). For
// total T ascending, leaves with key <= T are checked with an optimal
// phase-2 search at bound T - depth + 1; expensive leaves are
// deferred with growing slices. A collect may truncate at a leaf
// cap, in which case exhaustion no longer proves optimality. State
// persists across budget slices.
function searchViewT(view, Tstart, budget, allowStage2) {
  const cubie = view.cubie;
  const path = new Int8Array(32);
  if (!view.search) {
    const p1LB = h1(twistCoord(cubie), flipCoord(cubie), sliceCoord(cubie));
    view.search = {
      curT: Tstart,
      T: p1LB,
      stageD1: 12,
      nextD1: 12,
      collectArr: null,
      seenCoords: new Map(),
      heap: [],
      deferred: [],
      leafCap: 150000,
      truncated: false,
      bestFound: null,
      bestFoundLen: Infinity,
      done: false,
    };
  }
  const s = view.search;
  if (Tstart < s.curT) s.curT = Tstart;
  if (s.done) return { exhausted: true, truncated: s.truncated, found: s.bestFound, foundLen: s.bestFoundLen };

  function heapPush(leaf) {
    const h = s.heap;
    h.push(leaf);
    let i = h.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (h[p].key <= h[i].key) break;
      const tmp = h[p]; h[p] = h[i]; h[i] = tmp;
      i = p;
    }
  }
  function heapPop() {
    const h = s.heap;
    const top = h[0];
    const last = h.pop();
    if (h.length > 0) {
      h[0] = last;
      let i = 0;
      while (true) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < h.length && h[l].key < h[m].key) m = l;
        if (r < h.length && h[r].key < h[m].key) m = r;
        if (m === i) break;
        const tmp = h[m]; h[m] = h[i]; h[i] = tmp;
        i = m;
      }
    }
    return top;
  }

  // Phase-2 coordinates of a G1 node, from its incrementally tracked
  // corner/slice coordinates and edge permutation (avoids replaying the
  // whole path for every leaf). A is the collect DFS typed-array stack.
  function frameLeafCoords(A, depth) {
    const base = depth * 12;
    let ep8 = 0;
    for (let i = 0; i < 8; i++) {
      let c = 0;
      const ei = A.ep[base + i];
      for (let j = i + 1; j < 8; j++) if (A.ep[base + j] < ei) c++;
      ep8 += c * FACT[7 - i];
    }
    return { cp: A.cp[depth], ep8, sp: A.spg[depth] };
  }
  function childLeafCoords(A, depth, m) {
    const me = MOVE_EP[m];
    const base = depth * 12;
    let ep8 = 0;
    for (let i = 0; i < 8; i++) {
      const ei = A.ep[base + me[i]];
      let c = 0;
      for (let j = i + 1; j < 8; j++) if (A.ep[base + me[j]] < ei) c++;
      ep8 += c * FACT[7 - i];
    }
    return {
      cp: cornerMove18[A.cp[depth] * 18 + m],
      ep8,
      sp: spgenMove[(A.sl[depth] * 24 + A.spg[depth]) * 18 + m],
    };
  }

  function processLeafPath(p, depth, coords) {
    if (!coords) coords = leafCoords(cubie, p);
    const key2 = memoKey(coords.cp, coords.ep8, coords.sp);
    const prevDepth = s.seenCoords.get(key2);
    if (prevDepth !== undefined && prevDepth <= depth) return false;
    s.seenCoords.set(key2, depth);
    const p2 = h2(coords.cp, coords.ep8, coords.sp);
    const ttKey0 = ttKey(coords.cp, coords.ep8, coords.sp, -1, -1);
    const memoLB = ttGet(view.memo, ttKey0);
    const bd = backDist(key2);
    const lb2 = Math.max(p2, memoLB, cpSlicePrune[coords.cp * 495 + 494], bd);
    // Key allows one move of phase-boundary merge saving.
    const key = depth + lb2 - 1;
    if (key <= s.curT) {
      heapPush({
        path: p,
        depth, coords, key2, ttKey0, lb2, key, attempts: 0,
      });
      return true;
    }
    return false;
  }

  // Collect G1 leaves of phase-1 depth <= d1 (resumable). Runs in
  // chunks so leaf processing can interleave with long collects (an
  // early improvement tightens curT and prunes the rest of the tree).
  // Returns true when the round is complete.
  function collectRound() {
    const d1 = s.nextD1;
    const chunkStart = budget.n;
    let truncated = false;
    // Deep rounds (d1 >= 13) run as f-bounded passes (F ascending):
    // leaves of total <= T have f <= T + 1, so improving leaves surface
    // in early passes instead of after one huge exhaustive tree.
    const boundF = d1 >= 13 ? (s.collectF === undefined ? s.T + 1 : s.collectF) : s.curT + 1;
    function processLeaf(depth, coords) {
      const p = Array.from(path.slice(0, depth));
      if (processLeafPath(p, depth, coords)) {
        s.collectPushed++;
        if (s.collectPushed >= s.leafCap) truncated = true;
      }
    }
    // Typed-array DFS stack (depth-indexed) so an aborted collect
    // resumes where it stopped (the depth-12 collect tree is larger
    // than one budget slice) without per-node allocation.
    if (!s.collectArr) {
      const A = {
        tw: new Int32Array(40), fl: new Int32Array(40), sl: new Int32Array(40),
        cp: new Int32Array(40), spg: new Int32Array(40),
        pf: new Int8Array(40), ppf: new Int8Array(40), next: new Int8Array(40),
        cnt: new Int8Array(40), h: new Int8Array(40), entered: new Uint8Array(40),
        moves: new Int8Array(40 * 18), ep: new Int8Array(40 * 12),
      };
      A.tw[0] = twistCoord(cubie); A.fl[0] = flipCoord(cubie); A.sl[0] = sliceCoord(cubie);
      A.cp[0] = cornerPermCoord(cubie); A.spg[0] = slicePermCoord(cubie);
      for (let j = 0; j < 12; j++) A.ep[j] = cubie.ep[j];
      A.pf[0] = -1; A.ppf[0] = -1; A.next[0] = 0; A.entered[0] = 0;
      s.collectArr = A;
      s.collectDepth = 0;
      s.collectPushed = 0;
      if (d1 >= 13 && s.collectF === undefined) s.collectF = s.T + 1;
    }
    const A = s.collectArr;
    let depth = s.collectDepth;
    while (depth >= 0) {
      if (!A.entered[depth]) {
        tick(budget);
        if (budget.n - chunkStart > 20000) { s.collectDepth = depth; return false; }
        A.entered[depth] = 1;
        const tw = A.tw[depth], fl = A.fl[depth], sl = A.sl[depth];
        const h = h1(tw, fl, sl);
        A.h[depth] = h;
        if (depth + h > d1) { depth--; continue; }
        // Total-length prune: remaining moves must also solve the corner
        // permutation and bring the slice edges home (all-18-moves
        // distances). The bound is curT + 1 because a leaf of total
        // curT can have f = curT + 1 (one merge saving); deep rounds
        // use a smaller f bound per pass.
        const cp = A.cp[depth], spg = A.spg[depth];
        if (depth + Math.max(h, cornerAllPrune[cp], edgeSliceAllPrune[sl * 24 + spg], cpSlicePrune[cp * 495 + sl]) > boundF) {
          depth--;
          continue;
        }
        if (tw === 0 && fl === 0 && sl === 494) {
          processLeaf(depth, frameLeafCoords(A, depth));
          if (truncated) break;
        }
        if (depth >= d1) { depth--; continue; }
        const mb = depth * 18;
        if (d1 >= 13) {
          // Deep rounds: visit children in order of their total-length
          // lower bound f = depth + 1 + max(h1, cpSlice, edgeSliceAll)
          // so improving leaves surface early in the collect.
          const hs = ORD_H[depth];
          const tb2 = tw * 18, fb2 = fl * 18, sb2 = sl * 18;
          const cb2 = cp * 18, gb2 = (sl * 24 + spg) * 18;
          let cnt = 0;
          for (let m = 0; m < 18; m++) {
            const face = (m / 3) | 0;
            if (!moveAllowed(A.pf[depth], face, A.ppf[depth])) continue;
            const ct = twistMove[tb2 + m], cf = flipMove[fb2 + m], cs = sliceMove[sb2 + m];
            const ccp = cornerMove18[cb2 + m];
            const cspg = spgenMove[gb2 + m];
            const score = Math.max(h1(ct, cf, cs), cpSlicePrune[ccp * 495 + cs], edgeSliceAllPrune[cs * 24 + cspg]);
            let i = cnt++;
            while (i > 0 && hs[i - 1] > score) { A.moves[mb + i] = A.moves[mb + i - 1]; hs[i] = hs[i - 1]; i--; }
            A.moves[mb + i] = m; hs[i] = score;
          }
          A.cnt[depth] = cnt;
        } else {
          const list = ALLOWED_MOVES[(A.pf[depth] + 1) * 7 + (A.ppf[depth] + 1)];
          A.moves.set(list, mb);
          A.cnt[depth] = list.length;
        }
      }
      const tb = A.tw[depth] * 18, fb = A.fl[depth] * 18, sb = A.sl[depth] * 18;
      const mb = depth * 18;
      if (depth === d1 - 1) {
        // Leaves at depth == d1 come only from h1 == 1 nodes here (a
        // depth-d1 leaf through a G1 prefix is dominated by that prefix
        // leaf): expand just the moves that reach G1.
        if (A.h[depth] === 1) {
          let done = true;
          while (A.next[depth] < A.cnt[depth]) {
            const m = A.moves[mb + A.next[depth]++];
            if (twistMove[tb + m] === 0 && flipMove[fb + m] === 0 && sliceMove[sb + m] === 494) {
              path[depth] = m;
              processLeaf(depth + 1, childLeafCoords(A, depth, m));
              if (truncated) { done = false; break; }
            }
          }
          if (!done) break;
        }
        depth--;
        continue;
      }
      if (A.next[depth] < A.cnt[depth]) {
        const m = A.moves[mb + A.next[depth]++];
        path[depth] = m;
        const nd = depth + 1;
        A.tw[nd] = twistMove[tb + m]; A.fl[nd] = flipMove[fb + m]; A.sl[nd] = sliceMove[sb + m];
        A.cp[nd] = cornerMove18[A.cp[depth] * 18 + m];
        A.spg[nd] = spgenMove[(A.sl[depth] * 24 + A.spg[depth]) * 18 + m];
        const me = MOVE_EP[m];
        const eb = depth * 12, nb = nd * 12;
        for (let j = 0; j < 12; j++) A.ep[nb + j] = A.ep[eb + me[j]];
        A.pf[nd] = (m / 3) | 0; A.ppf[nd] = A.pf[depth]; A.next[nd] = 0; A.entered[nd] = 0;
        depth = nd;
        continue;
      }
      depth--;
    }
    if (depth < 0 && !truncated) {
      s.collectArr = null;
      if (d1 >= 13 && boundF < s.curT + 1) {
        // Next f pass (leaves already seen are deduplicated).
        s.collectF = boundF + 1;
        return false;
      }
      s.collectF = undefined;
      s.nextD1++;
    } else if (truncated) {
      // Leaf cap hit: drop the rest of this round's tree; exhaustion
      // from here no longer proves optimality.
      s.collectArr = null;
      s.collectF = undefined;
      s.truncated = true;
      s.nextD1++;
    }
    return true;
  }

  try {
    while (true) {
      if (s.T > s.curT) {
        // This stage (phase-1 depths <= stageD1) is exhausted. Leaves
        // of total <= curT have depth <= curT, so once stageD1 >= curT
        // no solution beats curT in this view.
        if (s.stageD1 >= s.curT) {
          s.done = true;
          return { exhausted: true, truncated: s.truncated, found: s.bestFound, foundLen: s.bestFoundLen };
        }
        s.stageD1++;
        s.T = s.stageD1 - 1;
        continue;
      }
      // Collect the current stage's phase-1 leaves (one DFS per stage
      // depth; leaves of every shallower depth are found on the way).
      // Long collects run in chunks: between chunks, leaves are
      // processed greedily at the improvement bound curT so an early
      // improvement tightens curT and prunes the rest of the tree.
      // Greedy resolution is sound (failure proves total > curT,
      // success improves best); T only advances once the collect is
      // complete.
      let collecting = false;
      if (s.nextD1 <= s.stageD1) {
        collecting = !collectRound();
        if (!collecting) continue;
      }
      const effT = collecting ? s.curT : s.T;
      // Pick the most promising unresolved leaf (deferred first).
      let leaf = null;
      if (s.deferred.length > 0) {
        let bi = -1;
        for (let i = 0; i < s.deferred.length; i++) {
          if (s.deferred[i].key <= effT && (bi < 0 || s.deferred[i].key < s.deferred[bi].key)) bi = i;
        }
        if (bi >= 0) leaf = s.deferred.splice(bi, 1)[0];
      }
      if (leaf === null && s.heap.length > 0 && s.heap[0].key <= effT) {
        leaf = heapPop();
      }
      if (leaf === null) {
        if (collecting) continue; // resume the collect
        // T exhausted: no leaf can produce a total <= T.
        s.T++;
        continue;
      }
      if (s.seenCoords.get(leaf.key2) < leaf.depth) continue; // stale: shorter path to same state
      // Bound allows one move of phase-boundary merge saving. The
      // key + 2 cap keeps hopeless leaves cheap: failure raises the
      // leaf's key and it is retried at a larger bound later.
      const bound = Math.min(effT, leaf.key + 2) - leaf.depth + 1;
      const slice = 60000 * Math.pow(4, Math.min(leaf.attempts, 5));
      leaf.attempts++;
      const savedLimit = budget.limit;
      budget.limit = Math.min(savedLimit, budget.n + slice);
      let sol2 = null;
      let aborted = false;
      try {
        sol2 = phase2Solve(leaf.coords, bound, view.memo, budget);
      } catch (e) {
        if (e !== ABORT) throw e;
        aborted = true;
      }
      budget.limit = savedLimit;
      if (aborted) {
        if (budget.n >= savedLimit) throw ABORT;
        s.deferred.push(leaf);
        continue;
      }
      if (sol2) {
        const total = mergeMoves(leaf.path.concat(sol2));
        if (total.length < s.bestFoundLen) {
          s.bestFound = total;
          s.bestFoundLen = total.length;
          s.curT = total.length - 1;
        }
        if (!collecting && total.length === s.T && s.stageD1 >= s.T - 1 && !s.truncated) {
          // All smaller totals were exhausted (leaves of total < T have
          // depth <= T - 1 <= stageD1, and the stage collect is
          // complete): this is the view optimum.
          s.done = true;
          return { exhausted: true, truncated: false, found: s.bestFound, foundLen: s.bestFoundLen };
        }
        if (total.length < s.T) {
          // Found below T (merge saving beyond the modelled one):
          // re-exhaust at the new curT before claiming optimality.
          s.T = s.curT;
        }
        // phase2Solve returns this leaf's optimal phase-2, so the leaf
        // cannot beat the updated curT. Resolved; do not requeue.
        continue;
      }
      // Failure: dist > bound, so the leaf's total exceeds T.
      leaf.lb2 = Math.max(ttGet(view.memo, leaf.ttKey0), bound + 1);
      leaf.key = leaf.depth + leaf.lb2 - 1;
      if (leaf.key <= s.curT) heapPush(leaf);
    }
  } catch (e) {
    if (e !== ABORT) throw e;
    return { aborted: true, found: s.bestFound, foundLen: s.bestFoundLen };
  }
}

function solvePhaseB(state, nodeLimit, onImprove) {
  const { views, counter, cubie } = state;
  counter.limit = nodeLimit;
  // Views in order of their Phase A length (most promising first).
  const order = views.map((v, i) => i)
    .sort((a, b) => ((views[a].phaseALen || 99) - (views[b].phaseALen || 99)) || (a - b));
  const viewDone = views.map(() => false);
  let provenOptimal = false;
  // Round-robin over views (most promising first), each running the
  // full T-ascending optimal search. Exhaustion in any single view
  // proves the global optimum (views are conjugates/inverses of one
  // another, so they share the same optimum).
  while (!provenOptimal) {
    if (state.bestLen <= state.lb) { provenOptimal = true; break; }
    if (counter.n >= counter.limit) break;
    let allDone = true;
    for (const vi of order) if (!viewDone[vi]) allDone = false;
    if (allDone) break;
    for (const vi of order) {
      if (viewDone[vi]) continue;
      const remaining = counter.limit - counter.n;
      if (remaining <= 0) break;
      const slice = Math.min(remaining, Math.max(4000000, Math.floor(remaining * 0.6)));
      const savedLimit = counter.limit;
      counter.limit = counter.n + slice;
      const T = state.bestLen - 1;
      const res = searchViewT(views[vi], T, counter, true);
      counter.limit = savedLimit;
      if (res.found) {
        const mapped = mergeMoves(mapBackMoves(views[vi], res.found));
        if (mapped.length < state.bestLen && isSolvedCubie(applyPath(cubie, mapped))) {
          state.best = mapped;
          state.bestLen = mapped.length;
          if (onImprove) onImprove(mapped);
        }
      }
      if (res.exhausted) {
        viewDone[vi] = true;
        if (!res.truncated) provenOptimal = true;
      }
      if (provenOptimal) break;
    }
  }
  counter.limit = Infinity;
  state.provenOptimal = provenOptimal;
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

// ---------------------------------------------------------------- program
function writeSolution(outputDir, id, moves, cubie) {
  const dir = path.join(outputDir, id);
  fs.mkdirSync(dir, { recursive: true });
  let use = moves;
  if (!isSolvedCubie(applyPath(cubie, use))) use = moves; // keep format valid regardless
  const content = use.map(moveName).join(' ') + '\n';
  fs.writeFileSync(path.join(dir, 'solution.txt'), content);
}

function runMain() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  buildTables();
  const entries = fs.readdirSync(inputDir, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => e.name)
    .sort();
  const states = [];
  for (const id of entries) {
    const cubePath = path.join(inputDir, id, 'cube.txt');
    let state = null;
    try {
      const raw = fs.readFileSync(cubePath, 'utf8').trim();
      if (raw.length !== 54) throw new Error('bad cube length');
      const colours = parseFacelet(raw);
      if (raw === SOLVED_STR) {
        const cubie = coloursToCubie(colours);
        writeSolution(outputDir, id, [], cubie);
        continue;
      }
      state = solvePhaseA(colours);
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
  // Phase B allocation: cubes are finished one at a time (search memory
  // of finished cubes is freed). Each cube's cap reserves a minimum
  // Phase B slice for every later cube; budget saved by cubes proven
  // optimal flows to later cubes.
  let totalUsed = 0;
  for (const s of states) totalUsed += s.counter.n;
  states.sort((a, b) => {
    const d = (b.bestLen - b.lb) - (a.bestLen - a.lb);
    return d !== 0 ? d : (a.id < b.id ? -1 : 1);
  });
  for (let i = 0; i < states.length; i++) {
    const s = states[i];
    const reserve = 1500000 * (states.length - i - 1);
    const alloc = Math.min(8000000, GLOBAL_BUDGET - totalUsed - reserve);
    if (alloc > 0 && !s.provenOptimal) {
      const before = s.counter.n;
      try {
        solvePhaseB(s, s.counter.n + alloc, (moves) => writeSolution(outputDir, s.id, moves, s.cubie));
      } catch (e) {
        // Keep the answer already on disk.
      }
      totalUsed += s.counter.n - before;
    }
    for (const v of s.views) { v.memo = null; v.search = null; }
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
  PER_CUBE_BUDGET,
  GLOBAL_BUDGET,
};

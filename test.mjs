// Self-tests for the Rubik's Cube solver v2 (not run by the grader).
// Verifies move identities, facelet<->cubie round-trips, determinism, and
// solves 200 random 16-18 move scrambles (seeded RNG, test only), every
// solution replay-verified. Prints move distribution, score estimate,
// nodes/cube, nodes/sec, and 10-cube set times.

import {
  SOLVED_STR,
  buildTables,
  applyMovesFacelet,
  cubieRoundTrip,
  solveCube,
  getBuildStats,
} from './main.ts';

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const FACES = ['U', 'R', 'F', 'D', 'L', 'B'];
const SUFFIX = ['', '2', "'"];

function randomScramble(rng) {
  const len = 16 + Math.floor(rng() * 3);
  const moves = [];
  let prevFace = -1;
  for (let i = 0; i < len; i++) {
    let face;
    do { face = Math.floor(rng() * 6); } while (face === prevFace);
    prevFace = face;
    moves.push(FACES[face] + SUFFIX[Math.floor(rng() * 3)]);
  }
  return moves;
}

function scoreEstimate(par, moves) {
  if (moves === 0) return 1000;
  const r = Math.min(1, par / moves);
  return 200 + 800 * r * r;
}

function assert(cond, msg) {
  if (!cond) throw new Error('ASSERT FAILED: ' + msg);
}

// ---- table build timing (test-only clock use)
const tBuild0 = performance.now();
buildTables();
const buildMs = performance.now() - tBuild0;
const bs = getBuildStats();
console.log(`table build: ${buildMs.toFixed(0)} ms (backStates=${bs.backStates} backDepth=${bs.backDepth} cpSlice=${bs.useCpSlice})`);

// ---- move identities
for (const f of FACES) {
  let s = SOLVED_STR;
  for (let k = 0; k < 4; k++) s = applyMovesFacelet(s, [f]);
  assert(s === SOLVED_STR, `${f} applied 4x is identity`);
}
{
  let s = SOLVED_STR;
  for (let k = 0; k < 6; k++) s = applyMovesFacelet(s, ['R', 'U', "R'", "U'"]);
  assert(s === SOLVED_STR, "(R U R' U')^6 is identity");
}
console.log('move identities: OK');

// ---- round-trips and edge cases
const rng = mulberry32(20261206);
const scrambles = [];
for (let i = 0; i < 200; i++) {
  const mv = randomScramble(rng);
  const cube = applyMovesFacelet(SOLVED_STR, mv);
  assert(cubieRoundTrip(cube) === cube, `round-trip scramble ${i}`);
  scrambles.push({ mv, cube, par: mv.length - 2 });
}
console.log('facelet<->cubie round-trips (200): OK');

{
  const r = solveCube(SOLVED_STR, { phaseB: true });
  assert(r.length === 0 && r.moves.length === 0, 'solved cube -> empty solution');
  for (const f of FACES) {
    const cube = applyMovesFacelet(SOLVED_STR, [f]);
    const rr = solveCube(cube, { phaseB: true });
    assert(rr.length === 1, `single move ${f} -> length 1, got ${rr.length}`);
    assert(applyMovesFacelet(cube, rr.moves) === SOLVED_STR, `single move ${f} replays`);
  }
  const known = ['R', 'U', "F'", 'D2', 'L', 'B', "U'", 'R2', 'F', 'D', "L'", 'B2', 'U', 'R', "F'", 'D2'];
  const cube = applyMovesFacelet(SOLVED_STR, known);
  const rr = solveCube(cube, { phaseB: true });
  assert(applyMovesFacelet(cube, rr.moves) === SOLVED_STR, 'known 16-move scramble replays');
  // determinism: same cube solved twice gives identical moves
  const rr2 = solveCube(cube, { phaseB: true });
  assert(rr.moves.join(' ') === rr2.moves.join(' '), 'determinism: identical moves on re-solve');
  console.log(`edge cases: OK (known 16-move scramble solved in ${rr.length}, lb=${rr.lb}, optimal=${rr.provenOptimal})`);
}

// ---- 200-scramble benchmark
function runCandidate(label, phaseB) {
  const lens = [];
  let scoreSum = 0;
  let nodesSum = 0;
  let worstMs = 0;
  let optimalCount = 0;
  const setTimes = [];
  const t0 = performance.now();
  let setStart = performance.now();
  for (let i = 0; i < scrambles.length; i++) {
    const { cube, par } = scrambles[i];
    const ts = performance.now();
    const r = solveCube(cube, { phaseB });
    const dt = performance.now() - ts;
    if (dt > worstMs) worstMs = dt;
    assert(applyMovesFacelet(cube, r.moves) === SOLVED_STR, `${label} scramble ${i} replays to solved`);
    lens.push(r.length);
    scoreSum += scoreEstimate(par, r.length);
    nodesSum += r.nodes;
    if (r.provenOptimal) optimalCount++;
    if ((i + 1) % 10 === 0) {
      setTimes.push(performance.now() - setStart);
      setStart = performance.now();
    }
    if ((i + 1) % 50 === 0) console.log(`  ${label}: ${i + 1}/200 done`);
  }
  const totalMs = performance.now() - t0;
  const mean = lens.reduce((a, b) => a + b, 0) / lens.length;
  const min = Math.min(...lens);
  const max = Math.max(...lens);
  const meanScore = scoreSum / lens.length;
  const nodesPerSec = Math.round(nodesSum / (totalMs / 1000));
  const worstSet = Math.max(...setTimes);
  console.log(
    `${label}: moves min=${min} mean=${mean.toFixed(2)} max=${max} ` +
    `meanScoreEst=${meanScore.toFixed(1)} (total est ${(meanScore * 1000).toFixed(0)}) ` +
    `time=${(totalMs / 1000).toFixed(1)}s worstCube=${worstMs.toFixed(0)}ms ` +
    `avgNodes=${Math.round(nodesSum / lens.length)} nodesPerSec=${nodesPerSec} ` +
    `provenOptimal=${optimalCount}/200 ` +
    `set10 first3=[${setTimes.slice(0, 3).map((t) => (t / 1000).toFixed(2) + 's').join(', ')}] worstSet=${(worstSet / 1000).toFixed(2)}s`
  );
  return { mean, max, meanScore, totalMs, nodesPerSec, worstSet };
}

const candA = runCandidate('Candidate A (Phase A only)', false);
const candB = runCandidate('Candidate B (Phase A+B)', true);

console.log(`table build: ${buildMs.toFixed(0)} ms`);
console.log(
  `TARGETS: mean<=17.2 (${candB.mean.toFixed(2)}), scoreEst>=840000 (${(candB.meanScore * 1000).toFixed(0)}), ` +
  `worstCubeMoves<=20 (${candB.max}), build<=2000ms (${buildMs.toFixed(0)}), worstSet10<=20s (${(candB.worstSet / 1000).toFixed(2)}s + build)`
);
console.log('ALL TESTS PASSED');

// Two-phase Rubik's Cube solver (Kociemba) with multi-view search and node budgets.
// Written for make.fun's rubiks-cube-solver-01-run-20261129: main.ts at the repo root,
// Node 22, no dependencies, no network, no clock. Deterministic: every search is cut
// off by a node count, never by time, so two runs produce identical output.
//
// How it works, briefly:
//  * Phase 1 searches (iterative deepening, pruned by twist/flip/slice tables) for a
//    sequence that brings the cube into the subgroup G1 = <U,D,R2,F2,L2,B2>.
//  * Phase 2 searches inside G1 (pruned by corner/edge permutation tables) for the
//    shortest finish. For every phase-1 solution found we try to beat the best total
//    so far, until the node budget is spent.
//  * The search runs on six views of the cube (three UD axes x normal/inverse) and
//    keeps the shortest verified solution. A final polish step re-solves short
//    suffixes of the solution optimally.
//  * Every candidate is replayed on the original cube before it is accepted.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cube model
// Faces U=0 R=1 F=2 D=3 L=4 B=5; a facelet index is face*9 + row*3 + col, read as
// the face is seen from outside with U up (F at the bottom of U, F at the top of D).
const FACES = 'URFDLB';
// Corner cubies URF UFL ULB UBR DFR DLF DBL DRB; their three facelets each.
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
// Edge cubies UR UF UL UB DR DF DL DB FR FL BL BR; their two facelets each.
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// The six quarter-turns as cubie permutations. For a move m, the cubie now at
// position `to` came from position m.cp[to] (corners) / m.ep[to] (edges), and its
// orientation gains m.co[to] / m.eo[to]. This is the cube's geometry.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
const invMove = (m: number): number => (m % 3 === 1 ? m : (m / 3 | 0) * 3 + (2 - (m % 3)));

class Cube {
  cp: number[]; co: number[]; ep: number[]; eo: number[];
  constructor(o?: Cube) {
    this.cp = o ? o.cp.slice() : [0, 1, 2, 3, 4, 5, 6, 7];
    this.co = o ? o.co.slice() : [0, 0, 0, 0, 0, 0, 0, 0];
    this.ep = o ? o.ep.slice() : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    this.eo = o ? o.eo.slice() : [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  }
  clone(): Cube { return new Cube(this); }
  applyBasic(b: (typeof BASIC)[number]): Cube {
    const cp = new Array(8); const co = new Array(8);
    for (let to = 0; to < 8; to++) { const f = b.cp[to]; cp[to] = this.cp[f]; co[to] = (this.co[f] + b.co[to]) % 3; }
    const ep = new Array(12); const eo = new Array(12);
    for (let to = 0; to < 12; to++) { const f = b.ep[to]; ep[to] = this.ep[f]; eo[to] = (this.eo[f] + b.eo[to]) % 2; }
    this.cp = cp; this.co = co; this.ep = ep; this.eo = eo;
    return this;
  }
  // Move number m: face*3 + power (0 quarter, 1 half, 2 counter-quarter).
  turn(m: number): Cube {
    const b = BASIC[(m / 3) | 0];
    const n = (m % 3) + 1;
    for (let k = 0; k < n; k++) this.applyBasic(b);
    return this;
  }
  apply(moves: number[]): Cube { for (const m of moves) this.turn(m); return this; }
  isSolved(): boolean {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }
  toFacelets(): string {
    const out = new Array(54);
    for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
    for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + this.co[i]) % 3]] = CORNER_COLOR[this.cp[i]][n];
    for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + this.eo[i]) % 2]] = EDGE_COLOR[this.ep[i]][n];
    return out.join('');
  }
  static fromFacelets(s: string): Cube | null {
    if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
    for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
    const c = new Cube();
    const seenC = new Set<number>();
    for (let i = 0; i < 8; i++) {
      let ori = 0;
      while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
      if (ori === 3) return null;
      const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
      const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
      const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
      if (j < 0 || seenC.has(j)) return null;
      seenC.add(j);
      c.cp[i] = j; c.co[i] = ori;
    }
    const seenE = new Set<number>();
    for (let i = 0; i < 12; i++) {
      const a = s[EDGE_FACELET[i][0]]; const b = s[EDGE_FACELET[i][1]];
      let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
      let o = 0;
      if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
      if (j < 0 || seenE.has(j)) return null;
      seenE.add(j);
      c.ep[i] = j; c.eo[i] = o;
    }
    if (c.toFacelets() !== s) return null;
    return c;
  }
  // The inverse cube: undoing this cube's permutation.
  inverse(): Cube {
    const c = new Cube();
    for (let i = 0; i < 8; i++) { c.cp[this.cp[i]] = i; c.co[this.cp[i]] = (3 - this.co[i]) % 3; }
    for (let i = 0; i < 12; i++) { c.ep[this.ep[i]] = i; c.eo[this.ep[i]] = this.eo[i]; }
    return c;
  }
}

// ---------------------------------------------------------------- whole-cube rotations (views)
// A rotation is a signed permutation of (x,y,z): new = M . old, M given by images of the axes.
// Facelet i sits at 3D position p with outward normal n (both from the net layout);
// after the rotation it is the facelet with normal M.n at position M.p.
const FACELET_POS: { n: number[]; p: number[] }[] = (() => {
  const arr: { n: number[]; p: number[] }[] = new Array(54);
  const put = (face: number, r: number, c: number, n: number[], p: number[]) => { arr[face * 9 + r * 3 + c] = { n, p }; };
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
    put(0, r, c, [0, 1, 0], [c - 1, 1, r - 1]);       // U: F at bottom of picture
    put(3, r, c, [0, -1, 0], [c - 1, -1, 1 - r]);     // D: F at top, seen from below
    put(2, r, c, [0, 0, 1], [c - 1, 1 - r, 1]);      // F
    put(5, r, c, [0, 0, -1], [1 - c, 1 - r, -1]);     // B: seen from behind
    put(1, r, c, [1, 0, 0], [1, 1 - r, 1 - c]);      // R: F on the left
    put(4, r, c, [-1, 0, 0], [-1, 1 - r, c - 1]);    // L: B on the left
  }
  return arr;
})();
const key3 = (v: number[]): string => v.join(',');
const FACELET_BY_NP = new Map<string, number>();
for (let i = 0; i < 54; i++) FACELET_BY_NP.set(key3(FACELET_POS[i].n) + '|' + key3(FACELET_POS[i].p), i);

function rotationMaps(mx: number[], my: number[], mz: number[]): { faceletPerm: number[]; faceMap: number[] } {
  // faceletPerm[q] = index of the facelet that moves to position q (inverse rotation).
  const faceletPerm = new Array(54);
  for (let q = 0; q < 54; q++) {
    const n = FACELET_POS[q].n; const p = FACELET_POS[q].p;
    const inv = (v: number[]): number[] => {
      // transpose of a signed permutation matrix is its inverse
      const m = [mx, my, mz];
      return [m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2], m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2], m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2]];
    };
    const src = FACELET_BY_NP.get(key3(inv(n)) + '|' + key3(inv(p)));
    if (src === undefined) throw new Error('rotation lookup failed');
    faceletPerm[q] = src;
  }
  // faceMap[f] = original face that becomes face f under this rotation: the
  // centre facelet of f in the rotated frame came from faceletPerm[f*9+4].
  const faceMap = new Array(6);
  for (let f = 0; f < 6; f++) faceMap[f] = (faceletPerm[f * 9 + 4] / 9) | 0;
  // faceRelabel[g] = the face physical face g rotates to (the inverse map):
  // relabelling colours by it makes a rotated facelet string parseable again.
  const invPerm = new Array(54);
  for (let q = 0; q < 54; q++) invPerm[faceletPerm[q]] = q;
  const faceRelabel = new Array(6);
  for (let g = 0; g < 6; g++) faceRelabel[g] = (invPerm[g * 9 + 4] / 9) | 0;
  return { faceletPerm, faceMap, faceRelabel };
}
// The three UD axes: identity (U up), F up, R up. Each maps (x,y,z) -> new coords.
const AXES = [
  { name: 'U', rot: rotationMaps([1, 0, 0], [0, 1, 0], [0, 0, 1]) },
  { name: 'F', rot: rotationMaps([1, 0, 0], [0, 0, 1], [0, -1, 0]) }, // +z -> +y
  { name: 'R', rot: rotationMaps([0, -1, 0], [1, 0, 0], [0, 0, 1]) }, // +x -> +y
];
const rotateFacelets = (s: string, perm: number[]): string => { const out = new Array(54); for (let i = 0; i < 54; i++) out[i] = s[perm[i]]; return out.join(''); };
// Rename every colour letter by a face permutation (used to re-frame a rotated cube).
const relabelColours = (s: string, relabel: number[]): string => {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[i] = FACES[relabel[FACES.indexOf(s[i])]];
  return out.join('');
};

// ---------------------------------------------------------------- coordinates
// Phase 1: twist (corner orientation, 3^7), flip (edge orientation, 2^11) and the
// UD-slice (which 4 of the 12 edge slots hold the middle edges, 495 combos, plus
// their order, 24: FRtoBR = slice*24 + perm, 11880 values).
// Phase 2: URFtoDLF (corners 0..5 among the 8 slots, 20160), URtoDF (edges 0..5
// among the 8 U/D slots, 20160, only meaningful on G1 states), the slice perm
// (FRtoBR % 24) and the corner permutation parity.
const Cnk = (n: number, k: number): number => {
  if (n < k || k < 0) return 0;
  if (k > n / 2) k = n - k;
  let s = 1;
  for (let i = n, j = 1; i !== n - k; i--, j++) { s *= i; s /= j; }
  return s;
};
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

// Combinadic: positions p0<...<p(k-1) chosen from n -> index sum C(p_i, i+1).
const combIndex = (pos: number[]): number => { let v = 0; for (let i = 0; i < pos.length; i++) v += Cnk(pos[i], i + 1); return v; };
const combUnrank = (a0: number, k: number): number[] => {
  let a = a0; const pos: number[] = [];
  for (let i = k; i >= 1; i--) { let p = i - 1; while (Cnk(p + 1, i) <= a) p++; pos.push(p); a -= Cnk(p, i); }
  return pos.reverse();
};
// Lehmer code of a permutation of 0..k-1.
const permIndex = (arr: number[]): number => {
  let v = 0; const used = new Array(arr.length).fill(false);
  for (let i = 0; i < arr.length; i++) {
    let c = 0; for (let j = 0; j < arr[i]; j++) if (!used[j]) c++;
    v += c * FACT[arr.length - 1 - i]; used[arr[i]] = true;
  }
  return v;
};
const permUnrank = (b0: number, k: number): number[] => {
  let b = b0; const pool = Array.from({ length: k }, (_, i) => i); const out: number[] = [];
  for (let i = 0; i < k; i++) { const f = FACT[k - 1 - i]; const d = (b / f) | 0; b %= f; out.push(pool.splice(d, 1)[0]); }
  return out;
};

const getTwist = (c: Cube): number => { let v = 0; for (let i = 0; i < 7; i++) v = 3 * v + c.co[i]; return v; };
const setTwist = (c: Cube, v0: number): void => {
  let v = v0; let s = 0;
  for (let i = 6; i >= 0; i--) { c.co[i] = v % 3; s += c.co[i]; v = (v / 3) | 0; }
  c.co[7] = (3 - (s % 3)) % 3;
};
const getFlip = (c: Cube): number => { let v = 0; for (let i = 0; i < 11; i++) v = 2 * v + c.eo[i]; return v; };
const setFlip = (c: Cube, v0: number): void => {
  let v = v0; let s = 0;
  for (let i = 10; i >= 0; i--) { c.eo[i] = v % 2; s += c.eo[i]; v = (v / 2) | 0; }
  c.eo[11] = (2 - (s % 2)) % 2;
};
// Positions of the four middle edges (8..11) and their order. The combination
// part counts positions from the END of the edge list, so the solved cube (the
// middle edges in the last four slots) has combination index 0 and the pruning
// tables can root at 0.
const getFRtoBR = (c: Cube): number => {
  const pos: number[] = []; const ord: number[] = [];
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) { pos.push(i); ord.push(c.ep[i] - 8); }
  const rev = pos.map((p) => 11 - p).sort((a, b) => a - b);
  return combIndex(rev) * 24 + permIndex(ord);
};
const setFRtoBR = (c: Cube, v: number): void => {
  const rev = combUnrank((v / 24) | 0, 4); const pos = rev.map((q) => 11 - q).sort((a, b) => a - b);
  const ord = permUnrank(v % 24, 4);
  const rest = [0, 1, 2, 3, 4, 5, 6, 7]; let ri = 0;
  for (let i = 0; i < 12; i++) c.ep[i] = -1;
  for (let i = 0; i < 4; i++) c.ep[pos[i]] = 8 + ord[i];
  for (let i = 0; i < 12; i++) if (c.ep[i] === -1) c.ep[i] = rest[ri++];
  for (let i = 0; i < 12; i++) c.eo[i] = 0;
};
// Corners 0..5 among the 8 corner slots.
const getURFtoDLF = (c: Cube): number => {
  const pos: number[] = []; const ord: number[] = [];
  for (let i = 0; i < 8; i++) if (c.cp[i] <= 5) { pos.push(i); ord.push(c.cp[i]); }
  return combIndex(pos) * 720 + permIndex(ord);
};
const setURFtoDLF = (c: Cube, v: number): void => {
  const pos = combUnrank((v / 720) | 0, 6); const ord = permUnrank(v % 720, 6);
  const rest = [6, 7]; let ri = 0;
  for (let i = 0; i < 8; i++) c.cp[i] = -1;
  for (let i = 0; i < 6; i++) c.cp[pos[i]] = ord[i];
  for (let i = 0; i < 8; i++) if (c.cp[i] === -1) c.cp[i] = rest[ri++];
  for (let i = 0; i < 8; i++) c.co[i] = 0;
};
// Edges 0..5 among the 8 U/D slots (0..7); valid on G1 states only.
const getURtoDF = (c: Cube): number => {
  const pos: number[] = []; const ord: number[] = [];
  for (let i = 0; i < 8; i++) if (c.ep[i] <= 5) { pos.push(i); ord.push(c.ep[i]); }
  return combIndex(pos) * 720 + permIndex(ord);
};
const setURtoDF = (c: Cube, v: number): void => {
  const pos = combUnrank((v / 720) | 0, 6); const ord = permUnrank(v % 720, 6);
  const restUD = [6, 7]; let ri = 0;
  for (let i = 0; i < 12; i++) c.ep[i] = -1;
  for (let i = 0; i < 6; i++) c.ep[pos[i]] = ord[i];
  for (let i = 0; i < 8; i++) if (c.ep[i] === -1) c.ep[i] = restUD[ri++];
  for (let i = 8; i < 12; i++) c.ep[i] = i;
  for (let i = 0; i < 12; i++) c.eo[i] = 0;
};
const cornerParity = (c: Cube): number => {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (c.cp[j] > c.cp[i]) s++;
  return s % 2;
};

// ---------------------------------------------------------------- tables
const N_TWIST = 2187, N_FLIP = 2048, N_FRtoBR = 11880, N_SLICE = 495, N_SLICE2 = 24;
const N_URFtoDLF = 20160, N_URtoDF = 20160;
// Phase 2 moves: U U2 U' R2 F2 D D2 D' L2 B2.
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
// A quarter turn of U or D flips the corner permutation parity; half turns don't.
const parityFlip = (m: number): number => (((m / 3) | 0) === 0 || ((m / 3) | 0) === 3) && (m % 3) !== 1 ? 1 : 0;

interface Tables {
  twist: Int32Array; flip: Int32Array; frtobr: Int32Array;
  urftodlf: Int32Array; urtodf: Int32Array;
  sliceTwist: Uint8Array; sliceFlip: Uint8Array;
  sliceUrfParity: Uint8Array; sliceUrtodfParity: Uint8Array;
}
let T: Tables | null = null;

function buildMoveTable(size: number, set: (c: Cube, v: number) => void, get: (c: Cube) => number, moves: number[]): Int32Array {
  const table = new Int32Array(size * 18);
  const cube = new Cube();
  for (let i = 0; i < size; i++) {
    const base = new Cube(); set(base, i);
    for (const m of moves) {
      cube.cp = base.cp.slice(); cube.co = base.co.slice(); cube.ep = base.ep.slice(); cube.eo = base.eo.slice();
      cube.turn(m);
      table[i * 18 + m] = get(cube);
    }
  }
  return table;
}

function pruningTable(size: number, moves: number[], next: (i: number, m: number) => number): Uint8Array {
  const table = new Uint8Array(size).fill(255);
  table[0] = 0;
  let done = 1;
  for (let depth = 0; done < size; depth++) {
    for (let i = 0; i < size; i++) {
      if (table[i] !== depth) continue;
      for (const m of moves) {
        const j = next(i, m);
        if (table[j] === 255) { table[j] = depth + 1; done++; }
      }
    }
  }
  return table;
}

function initTables(): Tables {
  if (T) return T;
  const all18 = Array.from({ length: 18 }, (_, m) => m);
  const twist = buildMoveTable(N_TWIST, setTwist, getTwist, all18);
  const flip = buildMoveTable(N_FLIP, setFlip, getFlip, all18);
  const frtobr = buildMoveTable(N_FRtoBR, setFRtoBR, getFRtoBR, all18);
  const urftodlf = buildMoveTable(N_URFtoDLF, setURFtoDLF, getURFtoDLF, all18);
  const urtodf = buildMoveTable(N_URtoDF, setURtoDF, getURtoDF, MOVES2);
  const sliceTwist = pruningTable(N_SLICE * N_TWIST, all18, (i, m) => {
    const slice = i % N_SLICE; const tw = (i / N_SLICE) | 0;
    return twist[tw * 18 + m] * N_SLICE + ((frtobr[(slice * 24) * 18 + m] / 24) | 0);
  });
  const sliceFlip = pruningTable(N_SLICE * N_FLIP, all18, (i, m) => {
    const slice = i % N_SLICE; const fl = (i / N_SLICE) | 0;
    return flip[fl * 18 + m] * N_SLICE + ((frtobr[(slice * 24) * 18 + m] / 24) | 0);
  });
  // Phase-2 pruning: index (coord*24 + slicePerm)*2 + parity; coord is URFtoDLF or URtoDF.
  const sliceUrfParity = pruningTable(N_SLICE2 * N_URFtoDLF * 2, MOVES2, (i, m) => {
    const parity = i % 2; const slice = ((i / 2) | 0) % N_SLICE2; const c = (i / 2 / N_SLICE2) | 0;
    return (urftodlf[c * 18 + m] * N_SLICE2 + (frtobr[slice * 18 + m] % 24)) * 2 + (parity ^ parityFlip(m));
  });
  const sliceUrtodfParity = pruningTable(N_SLICE2 * N_URtoDF * 2, MOVES2, (i, m) => {
    const parity = i % 2; const slice = ((i / 2) | 0) % N_SLICE2; const c = (i / 2 / N_SLICE2) | 0;
    return (urtodf[c * 18 + m] * N_SLICE2 + (frtobr[slice * 18 + m] % 24)) * 2 + (parity ^ parityFlip(m));
  });
  T = { twist, flip, frtobr, urftodlf, urtodf, sliceTwist, sliceFlip, sliceUrfParity, sliceUrtodfParity };
  return T;
}

// ---------------------------------------------------------------- search
// Move-order tables: after a move of face f, the next face may not be f, and an
// opposite face may only follow in the canonical order (U then D, R then L, F then B).
const NEXT1: number[][] = Array.from({ length: 7 }, (_, last) => {
  const out: number[] = [];
  for (let face = 0; face < 6; face++) if (last === 6 || (face !== last && face !== last - 3)) for (let p = 0; p < 3; p++) out.push(face * 3 + p);
  return out;
});
const NEXT2: number[][] = Array.from({ length: 7 }, (_, last) => MOVES2.filter((m) => last === 6 || (((m / 3) | 0) !== last && ((m / 3) | 0) !== last - 3)));
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;

interface SearchState { spent: number; limit: number; stop: boolean; }

// Shortest solution of `cube` within maxLen, searching phase 1 by increasing
// depth and, for each phase-1 solution, phase 2 for the shortest finish that
// beats `bestLen`. `budget` is a node cap; `bestLen` the length to beat.
function twoPhase(t: Tables, cube: Cube, budget: number, bestLen: number, maxP1 = 16): { moves: number[] | null; len: number; spent: number } {
  const flip0 = getFlip(cube); const twist0 = getTwist(cube);
  const frtobr0 = getFRtoBR(cube); const slice0 = (frtobr0 / 24) | 0;
  const path = new Int8Array(64);
  const st: SearchState = { spent: 0, limit: budget, stop: false };
  let best: number[] | null = null;
  let bestL = bestLen;
  const scratch = new Cube();

  const dist1 = (flip: number, twist: number, slice: number): number =>
    Math.max(t.sliceFlip[N_SLICE * flip + slice], t.sliceTwist[N_SLICE * twist + slice]);
  const dist2 = (urtodf: number, urftodlf: number, slicePerm: number, parity: number): number =>
    Math.max(t.sliceUrtodfParity[(N_SLICE2 * urtodf + slicePerm) * 2 + parity], t.sliceUrfParity[(N_SLICE2 * urftodlf + slicePerm) * 2 + parity]);

  function phase2(depth: number, togo: number, urtodf: number, urftodlf: number, slicePerm: number, parity: number, last: number): boolean {
    if (++st.spent > st.limit) { st.stop = true; return false; }
    if (togo === 0) return dist2(urtodf, urftodlf, slicePerm, parity) === 0;
    if (dist2(urtodf, urftodlf, slicePerm, parity) > togo) return false;
    const cands = NEXT2[last];
    for (let s = 0; s < cands.length; s++) {
      const m = cands[s];
      path[depth] = m;
      if (phase2(depth + 1, togo - 1, t.urtodf[urtodf * 18 + m], t.urftodlf[urftodlf * 18 + m], t.frtobr[slicePerm * 18 + m] % 24, parity ^ parityFlip(m), (m / 3) | 0)) return true;
      if (st.stop) return false;
    }
    return false;
  }

  function startPhase2(d1: number): void {
    scratch.cp = cube.cp.slice(); scratch.co = cube.co.slice(); scratch.ep = cube.ep.slice(); scratch.eo = cube.eo.slice();
    for (let i = 0; i < d1; i++) scratch.turn(path[i]);
    const urftodlf = getURFtoDLF(scratch);
    const urtodf = getURtoDF(scratch);
    const slicePerm = getFRtoBR(scratch) % 24;
    const parity = cornerParity(scratch);
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    const d2min = dist2(urtodf, urftodlf, slicePerm, parity);
    for (let d2 = d2min; d1 + d2 < bestL; d2++) {
      if (phase2(d1, d2, urtodf, urftodlf, slicePerm, parity, last)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestL = d1 + d2;
        return;
      }
      if (st.stop) return;
    }
  }

  function phase1(depth: number, togo: number, flip: number, twist: number, slice: number, last: number): void {
    if (++st.spent > st.limit) { st.stop = true; return; }
    if (togo === 0) {
      // A phase-1 solution: in G1, and not ending in a G1 move (that move belongs to phase 2).
      if (dist1(flip, twist, slice) === 0 && (depth === 0 || !IN_MOVES2[path[depth - 1]])) startPhase2(depth);
      return;
    }
    if (dist1(flip, twist, slice) > togo) return;
    const cands = NEXT1[last];
    for (let s = 0; s < cands.length; s++) {
      const m = cands[s];
      path[depth] = m;
      phase1(depth + 1, togo - 1, t.flip[flip * 18 + m], t.twist[twist * 18 + m], (t.frtobr[(slice * 24) * 18 + m] / 24) | 0, (m / 3) | 0);
      if (st.stop) return;
    }
  }

  for (let d1 = 0; d1 < bestL && d1 <= maxP1 && !st.stop; d1++) phase1(0, d1, flip0, twist0, slice0, 6);
  return { moves: best, len: bestL, spent: st.spent };
}

// Optimally re-solve a short suffix: the state `cube` is solved by `maxLen`
// moves or fewer; IDA* with the phase-1 distance as an admissible heuristic.
function shortestSuffix(t: Tables, cube: Cube, maxLen: number, nodeCap: number): number[] | null {
  const flip0 = getFlip(cube); const twist0 = getTwist(cube);
  const slice0 = (getFRtoBR(cube) / 24) | 0;
  const path = new Int8Array(32);
  const st: SearchState = { spent: 0, limit: nodeCap, stop: false };
  const dist1 = (flip: number, twist: number, slice: number): number =>
    Math.max(t.sliceFlip[N_SLICE * flip + slice], t.sliceTwist[N_SLICE * twist + slice]);
  function dfs(depth: number, togo: number, flip: number, twist: number, slice: number, last: number): boolean {
    if (++st.spent > st.limit) { st.stop = true; return false; }
    if (togo === 0) return dist1(flip, twist, slice) === 0;
    if (dist1(flip, twist, slice) > togo) return false;
    for (const m of NEXT1[last]) {
      path[depth] = m;
      if (dfs(depth + 1, togo - 1, t.flip[flip * 18 + m], t.twist[twist * 18 + m], (t.frtobr[(slice * 24) * 18 + m] / 24) | 0, (m / 3) | 0)) return true;
      if (st.stop) return false;
    }
    return false;
  }
  const d0 = dist1(flip0, twist0, slice0);
  for (let d = d0; d <= maxLen; d++) {
    if (dfs(0, d, flip0, twist0, slice0, 6)) return Array.from(path.subarray(0, d));
    if (st.stop) return null;
  }
  return null;
}

// ---------------------------------------------------------------- per-cube solve
const PER_VIEW_NODES = 5000000;
const PER_CUBE_NODES = 30000000;

function solveCube(t: Tables, cube: Cube): number[] {
  let best: number[] | null = null;
  let bestLen = 23;
  let spentTotal = 0;
  const facelets = cube.toFacelets();
  outer: for (const axis of AXES) {
    for (const inv of [false, true]) {
      if (bestLen <= 16 || spentTotal >= PER_CUBE_NODES) break outer;
      // Build the view cube: rotate the frame (moving the stickers), then
      // relabel the colours so the new frame's centres parse again; optionally
      // invert the cube (NISS: solving the inverse solves the original).
      const viewStr = relabelColours(rotateFacelets(facelets, axis.rot.faceletPerm), axis.rot.faceRelabel);
      let vc = Cube.fromFacelets(viewStr);
      if (vc === null) continue;
      if (inv) vc = vc.inverse();
      const r = twoPhase(t, vc, PER_VIEW_NODES, bestLen);
      spentTotal += r.spent;
      if (r.moves === null) continue;
      // Map the view solution back to the original frame.
      let moves = r.moves;
      if (inv) { moves = moves.slice().reverse().map(invMove); }
      moves = moves.map((m) => axis.rot.faceMap[(m / 3) | 0] * 3 + (m % 3));
      // Accept only a solution that replays to solved on the original cube.
      if (moves.length < bestLen && cube.clone().apply(moves).isSolved()) { best = moves; bestLen = moves.length; }
    }
  }
  if (best === null) {
    // Last resort: one generous first-solution search on the identity view.
    const r = twoPhase(t, cube, 4000000, 23);
    if (r.moves !== null && cube.clone().apply(r.moves).isSolved()) { best = r.moves; bestLen = r.moves.length; }
  }
  if (best === null) return [];
  // Polish: re-solve short suffixes optimally.
  for (let round = 0; round < 3; round++) {
    let improved = false;
    for (let k = Math.min(10, best.length); k >= 2; k--) {
      const head = best.slice(0, best.length - k);
      const state = cube.clone().apply(head);
      const rep = shortestSuffix(t, state, k - 1, 300000);
      if (rep !== null && rep.length < k) {
        const cand = head.concat(rep);
        if (cube.clone().apply(cand).isSolved()) { best = cand; improved = true; break; }
      }
    }
    if (!improved) break;
  }
  // Segment polish: replace any short middle segment by a shorter sequence
  // with the same net effect. The segment S[i..j) has net effect D; solving
  // D^-1 (= X[j]^-1 applied with the prefix) gives such a replacement.
  for (let round = 0; round < 2; round++) {
    let improved = false;
    const L = best.length;
    const X: Cube[] = [cube.clone()];
    for (let i = 0; i < L; i++) { const nx = X[i].clone(); nx.turn(best[i]); X.push(nx); }
    for (let len = 8; len >= 4 && !improved; len--) {
      for (let i = 0; i + len <= L; i++) {
        const j = i + len;
        const dinv = X[j].inverse();
        dinv.apply(best.slice(0, i));
        const rep = shortestSuffix(t, dinv, len - 1, 60000);
        if (rep !== null && rep.length < len) {
          const cand = best.slice(0, i).concat(rep, best.slice(j));
          if (cube.clone().apply(cand).isSolved()) { best = cand; improved = true; break; }
        }
      }
    }
    if (!improved) break;
  }
  return best;
}

// ---------------------------------------------------------------- driver
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const t = initTables();
for (const id of readdirSync(I).sort()) {
  const cube = Cube.fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
  const moves = solveCube(t, cube);
  if (!cube.clone().apply(moves).isSolved() && moves.length > 0) throw new Error(`${id}: solution does not solve the cube`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}

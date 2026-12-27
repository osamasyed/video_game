// Terrain height and collision, in map metres (x east, y north).
const CELL = 4;

export class Land {
  constructor(terrain, world) {
    this.half = terrain.half;
    this.step = terrain.step;
    this.n = terrain.n;
    this.z = Float32Array.from(terrain.cm, (v) => v / 100);
    this.decks = world.decks;
    this.water = world.water;
    this.cells = new Map();
    const loop = (points, kind) => {
      for (let i = 1; i < points.length; i++) this.addSegment(points[i - 1], points[i], kind);
    };
    world.walls.forEach((w) => loop(w, 'wall'));
    world.fences.forEach((f) => loop(f, 'fence'));
    world.pools.forEach((p) => loop(p, 'water'));
    for (const w of world.water) [w.outer, ...w.holes].forEach((r) => loop(r, 'water'));
    for (const [x, y] of world.trees) this.addSegment([x, y], [x, y], 'tree');
  }

  addSegment(a, b, kind) {
    const s = { ax: a[0], ay: a[1], bx: b[0], by: b[1], kind };
    const [x0, x1] = [Math.min(s.ax, s.bx) - 1, Math.max(s.ax, s.bx) + 1];
    const [y0, y1] = [Math.min(s.ay, s.by) - 1, Math.max(s.ay, s.by) + 1];
    for (let i = Math.floor(x0 / CELL); i <= Math.floor(x1 / CELL); i++) {
      for (let j = Math.floor(y0 / CELL); j <= Math.floor(y1 / CELL); j++) {
        const key = i * 10007 + j;
        if (!this.cells.has(key)) this.cells.set(key, []);
        this.cells.get(key).push(s);
      }
    }
  }

  near(x, y) {
    return this.cells.get(Math.floor(x / CELL) * 10007 + Math.floor(y / CELL)) ?? [];
  }

  ground(x, y) {
    const clamp = (v) => Math.min(Math.max(v, 0), this.n - 1.001);
    let u = clamp((x + this.half) / this.step);
    let v = clamp((y + this.half) / this.step);
    const i = Math.floor(u);
    const j = Math.floor(v);
    u -= i;
    v -= j;
    const at = (a, b) => this.z[b * this.n + a];
    return (at(i, j) * (1 - u) + at(i + 1, j) * u) * (1 - v) + (at(i, j + 1) * (1 - u) + at(i + 1, j + 1) * u) * v;
  }

  // Height of a bridge or pier at this spot, or null.
  deck(x, y) {
    let best = null;
    for (const d of this.decks) {
      for (let i = 1; i < d.line.length; i++) {
        const [ax, ay, az] = d.line[i - 1];
        const [bx, by, bz] = d.line[i];
        const dx = bx - ax;
        const dy = by - ay;
        const t = Math.min(Math.max(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1), 0), 1);
        if (Math.hypot(x - ax - dx * t, y - ay - dy * t) < d.half) {
          best = Math.max(best ?? -Infinity, az + (bz - az) * t);
        }
      }
    }
    return best;
  }

  inWater(x, y) {
    const inside = (ring) => {
      let odd = false;
      for (let i = 1; i < ring.length; i++) {
        const [ax, ay] = ring[i - 1];
        const [bx, by] = ring[i];
        if (ay > y !== by > y && x < ((bx - ax) * (y - ay)) / (by - ay) + ax) odd = !odd;
      }
      return odd;
    };
    return this.water.some((w) => inside(w.outer) && !w.holes.some(inside));
  }

  // Standing height for someone already at height z: bridges count only from above.
  floor(x, y, z) {
    const g = this.ground(x, y);
    const d = this.deck(x, y);
    return d !== null && z > d - 0.7 ? { z: Math.max(d, g), onDeck: d > g } : { z: g, onDeck: false };
  }

  // Push a circle out of walls, fences, water and tree trunks.
  resolve(p, radius, onDeck) {
    for (let pass = 0; pass < 3; pass++) {
      for (const s of this.near(p.x, p.y)) {
        if (onDeck && s.kind === 'water') continue;
        const r = s.kind === 'tree' ? radius + 0.15 : radius;
        const dx = s.bx - s.ax;
        const dy = s.by - s.ay;
        const t = Math.min(Math.max(((p.x - s.ax) * dx + (p.y - s.ay) * dy) / (dx * dx + dy * dy || 1), 0), 1);
        const ox = p.x - s.ax - dx * t;
        const oy = p.y - s.ay - dy * t;
        const dist = Math.hypot(ox, oy);
        if (dist < r && dist > 1e-6) {
          p.x += (ox / dist) * (r - dist);
          p.y += (oy / dist) * (r - dist);
        }
      }
    }
    const edge = this.half - 25;
    p.x = Math.min(Math.max(p.x, -edge), edge);
    p.y = Math.min(Math.max(p.y, -edge), edge);
  }

  // How far a ray can go before meeting a house wall or fence.
  clear(x, y, dx, dy, max, kinds) {
    let best = max;
    const seen = new Set();
    for (let d = 0; d <= max + CELL; d += 2) {
      for (const s of this.near(x + dx * d, y + dy * d)) {
        if (seen.has(s) || !kinds.includes(s.kind)) continue;
        seen.add(s);
        const ex = s.bx - s.ax;
        const ey = s.by - s.ay;
        const det = dx * ey - dy * ex;
        if (Math.abs(det) < 1e-9) continue;
        const t = ((s.ax - x) * ey - (s.ay - y) * ex) / det;
        const u = ((s.ax - x) * dy - (s.ay - y) * dx) / det;
        if (t > 0 && u >= -0.02 && u <= 1.02) best = Math.min(best, t);
      }
    }
    return best;
  }
}

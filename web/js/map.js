// The drawn area map, used for the corner map and the full-screen one.
const FILL = [['play', '#d9c08f'], ['walk', '#f6f3ea'], ['drive', '#d5d0c3'], ['road', '#fff'], ['pitch', '#7d9cab']];

export class AreaMap {
  constructor(world) {
    this.world = world;
    this.paths = FILL.map(([key, color]) => [this.path(world.map[key]), color]);
    this.water = this.path(world.water.map((w) => [w.outer, ...w.holes]).concat(world.pools.map((p) => [p])));
    this.houses = this.path(world.walls.map((w) => [w]));
    this.trees = new Path2D();
    for (const [x, y, tall] of world.trees) {
      const r = Math.min(tall * 0.25, 3);
      this.trees.moveTo(x + r, -y);
      this.trees.arc(x, -y, r, 0, 7);
    }
    this.labels = this.pickLabels();
  }

  path(shapes) {
    const p = new Path2D();
    for (const shape of shapes) {
      for (const ring of shape) {
        ring.forEach(([x, y], i) => (i ? p.lineTo(x, -y) : p.moveTo(x, -y)));
        p.closePath();
      }
    }
    return p;
  }

  // One label per street, at the middle of its longest piece.
  pickLabels() {
    const best = new Map();
    for (const { name, line } of this.world.streets) {
      let total = 0;
      const s = [0];
      for (let i = 1; i < line.length; i++) s.push((total += Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1])));
      if ((best.get(name)?.total ?? 25) >= total) continue;
      const i = Math.max(1, s.findIndex((v) => v >= total / 2));
      const [a, b] = [line[i - 1], line[i]];
      const t = (total / 2 - s[i - 1]) / (s[i] - s[i - 1]);
      let angle = Math.atan2(-(b[1] - a[1]), b[0] - a[0]);
      if (Math.abs(angle) > Math.PI / 2) angle += Math.PI;
      best.set(name, { name, total, angle, x: a[0] + (b[0] - a[0]) * t, y: a[1] + (b[1] - a[1]) * t });
    }
    return [...best.values()].filter((l) => Math.max(Math.abs(l.x), Math.abs(l.y)) < this.world.half - 20);
  }

  draw(canvas, { x, y, scale, heading, labels }) {
    const g = canvas.getContext('2d');
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.fillStyle = '#dfe6d3';
    g.fillRect(0, 0, canvas.width, canvas.height);
    const view = () => g.setTransform(scale, 0, 0, scale, canvas.width / 2 - x * scale, canvas.height / 2 + y * scale);
    view();
    g.fillStyle = '#9cc4d3';
    g.fill(this.water, 'evenodd');
    for (const [path, color] of this.paths) {
      g.fillStyle = color;
      g.fill(path, 'evenodd');
    }
    g.fillStyle = '#8fae7c99';
    g.fill(this.trees);
    g.fillStyle = '#c3a78d';
    g.fill(this.houses);
    if (labels) {
      const ratio = window.devicePixelRatio || 1;
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      g.font = `600 ${13 * ratio}px Overpass, sans-serif`;
      g.lineJoin = 'round';
      for (const l of this.labels) {
        const [px, py] = [canvas.width / 2 + (l.x - x) * scale, canvas.height / 2 - (l.y - y) * scale];
        g.setTransform(Math.cos(l.angle), Math.sin(l.angle), -Math.sin(l.angle), Math.cos(l.angle), px, py);
        g.strokeStyle = '#fff';
        g.lineWidth = 4 * ratio;
        g.strokeText(l.name, 0, 0);
        g.fillStyle = '#1d2a24';
        g.fillText(l.name, 0, 0);
      }
    }
    this.marker(g, canvas, heading, x, y, scale);
  }

  marker(g, canvas, heading, x, y, scale) {
    const p = this.player ?? { x, y };
    const r = canvas.width > 500 ? 11 * (window.devicePixelRatio || 1) : 15;
    g.setTransform(1, 0, 0, 1, canvas.width / 2 + (p.x - x) * scale, canvas.height / 2 - (p.y - y) * scale);
    g.rotate(heading);
    g.beginPath();
    g.moveTo(0, -r);
    g.lineTo(r * 0.72, r * 0.8);
    g.lineTo(0, r * 0.42);
    g.lineTo(-r * 0.72, r * 0.8);
    g.closePath();
    g.fillStyle = '#d6452b';
    g.strokeStyle = '#fff';
    g.lineWidth = r * 0.24;
    g.stroke();
    g.fill();
  }

  streetAt(x, y, reach = 16) {
    let best = reach;
    let found = '';
    for (const { name, line } of this.world.streets) {
      for (let i = 1; i < line.length; i++) {
        const [ax, ay] = line[i - 1];
        const [dx, dy] = [line[i][0] - ax, line[i][1] - ay];
        const t = Math.min(Math.max(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1), 0), 1);
        const d = Math.hypot(x - ax - dx * t, y - ay - dy * t);
        if (d < best) [best, found] = [d, name];
      }
    }
    return found;
  }
}

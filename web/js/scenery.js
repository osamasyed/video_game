// Builds the plain neighborhood: ground, houses, fences, trees, water, bridges.
// Map (x, y, height) becomes scene (x, height, -y).
import * as THREE from 'three/webgpu';

const GROUND = { grass: 0xa9b58d, road: 0x84868a, walk: 0xd9d6cc, drive: 0xc6c2b7, pitch: 0x7d9cab, play: 0xcdb58c, pool: 0x79b4c9 };
const LIFT = { road: -0.08, pool: -0.12 };
const WALLS = [0xe9e2d6, 0xe2d8c9, 0xded6cb, 0xe8dccb, 0xd9cfc3, 0xe4ddd3];
const ROOFS = [0x8a8078, 0x7c756f, 0x938677, 0x807a78];

const mat = (color, extra) => new THREE.MeshStandardMaterial({ color, roughness: 0.95, metalness: 0, ...extra });

class Builder {
  constructor() { this.pos = []; this.col = []; }
  // Corners run anticlockwise seen from outside.
  quad(a, b, c, d, color) { this.tri(a, b, c, color); this.tri(a, c, d, color); }
  tri(a, b, c, color) {
    for (const p of [a, b, c]) {
      this.pos.push(p[0], p[2], -p[1]);
      this.col.push(color.r, color.g, color.b);
    }
  }
  mesh(extra) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute(this.col, 3));
    g.computeVertexNormals();
    const m = new THREE.Mesh(g, mat(0xffffff, { vertexColors: true, ...extra }));
    m.castShadow = m.receiveShadow = true;
    return m;
  }
}

function ground(data) {
  const group = new THREE.Group();
  for (const [key, part] of Object.entries(data)) {
    const count = part.z.length;
    const pos = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      pos[i * 3] = part.xy[i * 2] / 100;
      pos[i * 3 + 1] = part.z[i] / 100 + (LIFT[key] ?? 0);
      pos[i * 3 + 2] = -part.xy[i * 2 + 1] / 100;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setIndex(new THREE.BufferAttribute(Uint32Array.from(part.tri), 1));
    g.computeVertexNormals();
    const m = new THREE.Mesh(g, mat(GROUND[key], key === 'pool' ? { roughness: 0.2 } : {}));
    m.receiveShadow = true;
    group.add(m);
  }
  return group;
}

// The road sits a little below the lawns, so its edge needs a kerb face.
function kerbs(outlines, land) {
  const b = new Builder();
  const color = new THREE.Color(0xc9c6bd);
  for (const shape of outlines) {
    for (const ring of shape) {
      for (let i = 1; i < ring.length; i++) {
        const [a, c] = [ring[i - 1], ring[i]];
        const n = Math.max(1, Math.round(Math.hypot(c[0] - a[0], c[1] - a[1]) / 4));
        for (let k = 0; k < n; k++) {
          const at = (t, dz) => {
            const x = a[0] + (c[0] - a[0]) * t;
            const y = a[1] + (c[1] - a[1]) * t;
            return [x, y, land.ground(x, y) + dz];
          };
          const [p, q] = [k / n, (k + 1) / n];
          b.quad(at(p, -0.2), at(q, -0.2), at(q, 0.03), at(p, 0.03), color);
        }
      }
    }
  }
  const m = b.mesh({ side: THREE.DoubleSide });
  m.castShadow = false;
  return m;
}

function houses(list) {
  const b = new Builder();
  list.forEach((h, index) => {
    const wall = new THREE.Color(WALLS[(index * 7) % WALLS.length]);
    const roof = new THREE.Color(ROOFS[(index * 5) % ROOFS.length]);
    const [c, s] = [Math.cos(h.angle), Math.sin(h.angle)];
    const at = (x, y, z) => [x * c - y * s, x * s + y * c, h.ground + z];

    const block = ([x0, y0, x1, y1], bottom, eave) => {
      const corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
      corners.forEach((p, i) => {
        const q = corners[(i + 1) % 4];
        b.quad(at(...p, bottom), at(...q, bottom), at(...q, eave), at(...p, eave), wall);
      });
      if (h.flat) {
        b.quad(...corners.map((p) => at(...p, eave)), roof);
        return;
      }
      // Hipped roof with a small overhang. Overlapping wings form the valleys.
      const o = 0.45;
      const [ax, ay, bx, by] = [x0 - o, y0 - o, x1 + o, y1 + o];
      const run = Math.min(bx - ax, by - ay) / 2;
      const low = eave - o * h.pitch;
      const top = low + run * h.pitch;
      const wide = bx - ax > by - ay;
      const r0 = wide ? [ax + run, (ay + by) / 2] : [(ax + bx) / 2, ay + run];
      const r1 = wide ? [bx - run, (ay + by) / 2] : [(ax + bx) / 2, by - run];
      const [A, B, C, D] = [at(ax, ay, low), at(bx, ay, low), at(bx, by, low), at(ax, by, low)];
      const [P, Q] = [at(...r0, top), at(...r1, top)];
      if (wide) {
        b.quad(A, B, Q, P, roof); b.quad(C, D, P, Q, roof); b.tri(B, C, Q, roof); b.tri(D, A, P, roof);
      } else {
        b.quad(B, C, Q, P, roof); b.quad(D, A, P, Q, roof); b.tri(A, B, P, roof); b.tri(C, D, Q, roof);
      }
      b.quad(D, C, B, A, wall);
    };
    h.low.forEach((r) => block(r, -0.8, h.eaves[0]));
    h.high.forEach((r) => block(r, -0.8, h.eaves[1]));
  });
  return b.mesh();
}

function fences(list, land) {
  const b = new Builder();
  const color = new THREE.Color(0xb59f86);
  const tall = 1.8;
  const t = 0.05;
  for (const line of list) {
    for (let i = 1; i < line.length; i++) {
      const [a, c] = [line[i - 1], line[i]];
      const length = Math.hypot(c[0] - a[0], c[1] - a[1]);
      const n = Math.max(1, Math.round(length / 3));
      const [nx, ny] = [(-(c[1] - a[1]) / length) * t, ((c[0] - a[0]) / length) * t];
      for (let k = 0; k < n; k++) {
        const p = (f, side, up) => {
          const x = a[0] + (c[0] - a[0]) * f;
          const y = a[1] + (c[1] - a[1]) * f;
          return [x + nx * side, y + ny * side, land.ground(x, y) + (up ? tall : -0.2)];
        };
        const [u, v] = [k / n, (k + 1) / n];
        b.quad(p(u, -1, 0), p(v, -1, 0), p(v, -1, 1), p(u, -1, 1), color);
        b.quad(p(v, 1, 0), p(u, 1, 0), p(u, 1, 1), p(v, 1, 1), color);
        b.quad(p(u, -1, 1), p(v, -1, 1), p(v, 1, 1), p(u, 1, 1), color);
      }
    }
  }
  return b.mesh();
}

// Repeatable noise, so every visit shows the same trees.
const noise = (n) => { const v = Math.sin(n * 127.1) * 43758.5453; return v - Math.floor(v); };

function trees(list, land) {
  const group = new THREE.Group();
  const trunk = new THREE.CylinderGeometry(0.6, 1, 1, 7).translate(0, 0.5, 0);
  const blob = new THREE.IcosahedronGeometry(1, 2);
  const p = blob.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const [x, y, z] = [p.getX(i), p.getY(i), p.getZ(i)];
    const r = 1 + 0.13 * Math.sin(x * 5 + y * 3) * Math.cos(z * 5 - y * 2);
    p.setXYZ(i, x * r, y * r, z * r);
    blob.attributes.normal.setXYZ(i, x, y, z);
  }
  const PER = 4;
  const bark = mat(0x86766a);
  const leaf = mat(0xffffff);
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const up = new THREE.Vector3(0, 1, 0);
  const color = new THREE.Color();
  // Grouped by block, so trees out of view cost nothing.
  const blocks = new Map();
  for (const t of list) {
    const key = `${Math.floor(t[0] / 95)},${Math.floor(t[1] / 95)}`;
    if (!blocks.has(key)) blocks.set(key, []);
    blocks.get(key).push(t);
  }
  for (const block of blocks.values()) {
    const trunks = new THREE.InstancedMesh(trunk, bark, block.length);
    const leaves = new THREE.InstancedMesh(blob, leaf, block.length * PER);
    block.forEach(plant(trunks, leaves));
    for (const mesh of [trunks, leaves]) {
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.computeBoundingSphere();
      group.add(mesh);
    }
  }
  return group;

  function plant(trunks, leaves) {
    return ([x, y, tall], i) => {
      const z = land.ground(x, y);
      const wide = Math.min(tall * 0.3, 3.8) * (0.85 + noise(x + y) * 0.3);
      const girth = 0.06 + tall * 0.012;
      m.compose(new THREE.Vector3(x, z - 0.1, -y), q.identity(), new THREE.Vector3(girth, tall * 0.6, girth));
      trunks.setMatrixAt(i, m);
      for (let k = 0; k < PER; k++) {
        const a = (k / 3) * Math.PI * 2 + noise(x - y) * 6;
        const crown = k === 3;
        const out = crown ? 0 : wide * 0.5;
        const size = crown ? wide * 0.8 : wide * (0.62 + noise(x * 4 + k) * 0.2);
        const h = crown ? tall - size * 0.85 : tall * (0.5 + noise(y * 3 + k) * 0.12);
        m.compose(
          new THREE.Vector3(x + Math.cos(a) * out, z + h, -y + Math.sin(a) * out),
          q.setFromAxisAngle(up, a),
          new THREE.Vector3(size, size * 0.85, size),
        );
        leaves.setMatrixAt(i * PER + k, m);
        leaves.setColorAt(i * PER + k, color.setHSL(0.24 + noise(x + y) * 0.04, 0.2, 0.42 + noise(x * 2 + k) * 0.07));
      }
    };
  }
}

function water(list) {
  const group = new THREE.Group();
  for (const w of list) {
    const shape = new THREE.Shape(w.sheet.map(([x, y]) => new THREE.Vector2(x, y)));
    const m = new THREE.Mesh(new THREE.ShapeGeometry(shape).rotateX(-Math.PI / 2), mat(0x6f97a8, { roughness: 0.25 }));
    m.position.y = w.z;
    m.receiveShadow = true;
    group.add(m);
  }
  return group;
}

function decks(list) {
  const b = new Builder();
  const colors = { road: 0x8c8e91, walk: 0xd3cfc4, pier: 0xa8937c };
  for (const d of list) {
    const color = new THREE.Color(colors[d.kind]);
    const side = d.line.map(([x, y, z], i) => {
      const [p, q] = [d.line[Math.max(i - 1, 0)], d.line[Math.min(i + 1, d.line.length - 1)]];
      const l = Math.hypot(q[0] - p[0], q[1] - p[1]);
      const [nx, ny] = [(-(q[1] - p[1]) / l) * d.half, ((q[0] - p[0]) / l) * d.half];
      return { l: [x + nx, y + ny, z], r: [x - nx, y - ny, z] };
    });
    const down = (p, h) => [p[0], p[1], p[2] - h];
    const rail = d.kind === 'pier' ? 0 : 1;
    for (let i = 1; i < side.length; i++) {
      const [p, q] = [side[i - 1], side[i]];
      b.quad(p.r, q.r, q.l, p.l, color);
      b.quad(down(p.r, 0.5), down(q.r, 0.5), q.r, p.r, color);
      b.quad(down(q.l, 0.5), down(p.l, 0.5), p.l, q.l, color);
      b.quad(down(p.l, 0.5), down(q.l, 0.5), down(q.r, 0.5), down(p.r, 0.5), color);
      if (rail) {
        for (const k of ['l', 'r']) {
          b.quad(p[k], q[k], down(q[k], -0.9), down(p[k], -0.9), color);
          b.quad(q[k], p[k], down(p[k], -0.9), down(q[k], -0.9), color);
        }
      }
    }
  }
  return b.mesh();
}

function lamps(list, land) {
  const pole = new THREE.CylinderGeometry(0.05, 0.08, 4, 8).translate(0, 2, 0);
  const mesh = new THREE.InstancedMesh(pole, mat(0x4b4f50), Math.max(list.length, 1));
  mesh.count = list.length;
  list.forEach(([x, y], i) => mesh.setMatrixAt(i, new THREE.Matrix4().makeTranslation(x, land.ground(x, y), -y)));
  mesh.castShadow = true;
  mesh.frustumCulled = false;
  return mesh;
}

export function buildScenery(world, groundData, land) {
  const group = new THREE.Group();
  group.add(
    ground(groundData),
    kerbs(world.map.road, land),
    houses([...world.houses, ...world.others]),
    fences(world.fences, land),
    trees(world.trees, land),
    water(world.water),
    decks(world.decks),
    lamps(world.lamps, land),
  );
  return group;
}

// The character: a simple jointed figure with a walking and running gait.
import * as THREE from 'three/webgpu';

const WALK = 1.9;
const RUN = 5.2;
const RADIUS = 0.35;

function limb(length, r0, r1, material) {
  const joint = new THREE.Group();
  const m = new THREE.Mesh(new THREE.CapsuleGeometry(1, 1, 6, 12), material);
  // Scale a unit capsule: ends stay round enough at these proportions.
  m.geometry = new THREE.CylinderGeometry(r0, r1, length, 14);
  m.position.y = -length / 2;
  const top = new THREE.Mesh(new THREE.SphereGeometry(r0, 14, 10), material);
  const end = new THREE.Mesh(new THREE.SphereGeometry(r1, 14, 10), material);
  end.position.y = -length;
  joint.add(m, top, end);
  return joint;
}

export class Walker {
  constructor(land) {
    this.land = land;
    this.pos = { x: 0, y: 0 };
    this.z = 0;
    this.heading = 0;
    this.speed = 0;
    this.phase = 0;
    this.onDeck = false;
    this.body = this.build();
  }

  build() {
    const m = (color) => new THREE.MeshStandardMaterial({ color, roughness: 0.85 });
    const [skin, shirt, trousers, shoes, hair] = [0xb98a6b, 0x3f6e8c, 0x3a3f4a, 0xe8e4dc, 0x2e2622].map(m);
    const root = new THREE.Group();
    const hips = new THREE.Group();
    hips.position.y = 0.93;
    root.add(hips);
    const add = (parent, geometry, material, x, y, z) => {
      const mesh = new THREE.Mesh(geometry, material);
      mesh.position.set(x, y, z);
      parent.add(mesh);
      return mesh;
    };
    add(hips, new THREE.SphereGeometry(0.155, 18, 12), trousers, 0, 0.02, 0).scale.set(1.08, 0.75, 0.78);
    const chest = new THREE.Group();
    chest.position.y = 0.08;
    hips.add(chest);
    add(chest, new THREE.CylinderGeometry(0.19, 0.15, 0.42, 20), shirt, 0, 0.2, 0).scale.z = 0.62;
    add(chest, new THREE.SphereGeometry(0.19, 20, 12), shirt, 0, 0.41, 0).scale.set(1, 0.42, 0.62);
    add(chest, new THREE.CylinderGeometry(0.05, 0.058, 0.12, 12), skin, 0, 0.51, 0);
    const head = add(chest, new THREE.SphereGeometry(0.108, 22, 16), skin, 0, 0.65, 0.012);
    head.scale.set(0.88, 1.16, 1);
    add(chest, new THREE.SphereGeometry(0.114, 22, 12, 0, Math.PI * 2, 0, Math.PI * 0.52), hair, 0, 0.675, -0.012).scale.set(0.92, 1.06, 1.04);

    this.legs = [-1, 1].map((side) => {
      const thigh = limb(0.43, 0.085, 0.06, trousers);
      thigh.position.set(side * 0.09, 0, 0);
      const shin = limb(0.41, 0.06, 0.042, trousers);
      shin.position.y = -0.43;
      const foot = add(shin, new THREE.SphereGeometry(0.06, 14, 10), shoes, 0, -0.45, 0.05);
      foot.scale.set(0.8, 0.62, 2);
      thigh.add(shin);
      hips.add(thigh);
      return { thigh, shin };
    });
    this.arms = [-1, 1].map((side) => {
      const upper = limb(0.29, 0.055, 0.042, shirt);
      upper.position.set(side * 0.225, 0.42, 0);
      upper.rotation.z = side * 0.09;
      const fore = limb(0.25, 0.04, 0.032, skin);
      fore.position.y = -0.29;
      add(fore, new THREE.SphereGeometry(0.043, 12, 10), skin, 0, -0.29, 0).scale.set(0.7, 1.25, 1);
      upper.add(fore);
      chest.add(upper);
      return { upper, fore };
    });
    this.hips = hips;
    this.chest = chest;
    root.traverse((o) => { if (o.isMesh) o.castShadow = o.receiveShadow = true; });
    return root;
  }

  place(x, y, heading) {
    this.pos.x = x;
    this.pos.y = y;
    this.heading = heading;
    this.z = this.land.deck(x, y) ?? this.land.ground(x, y);
    this.sync();
  }

  // move: { x, y } unit direction on the map, or zero.
  update(dt, move, running) {
    const wanted = move.x || move.y ? (running ? RUN : WALK) : 0;
    this.speed += (wanted - this.speed) * Math.min(1, dt * 9);
    if (wanted) {
      const goal = Math.atan2(move.x, move.y);
      const turn = Math.atan2(Math.sin(goal - this.heading), Math.cos(goal - this.heading));
      this.heading += turn * Math.min(1, dt * 11);
    }
    // Short steps so a slow frame never jumps through a fence.
    let left = this.speed * dt;
    const start = { ...this.pos };
    while (left > 1e-4 && (wanted || this.speed > 0.05)) {
      const d = Math.min(left, 0.15);
      const before = { ...this.pos };
      this.pos.x += Math.sin(this.heading) * d;
      this.pos.y += Math.cos(this.heading) * d;
      this.land.resolve(this.pos, RADIUS, this.onDeck);
      let f = this.land.floor(this.pos.x, this.pos.y, this.z);
      if (this.onDeck && !f.onDeck && this.land.inWater(this.pos.x, this.pos.y)) {
        // Stop at the edge of a bridge or pier.
        Object.assign(this.pos, before);
        f = this.land.floor(before.x, before.y, this.z);
      }
      this.onDeck = f.onDeck;
      this.z += Math.min(Math.max(f.z - this.z, -0.2), 0.2);
      left -= d;
    }
    const moved = Math.hypot(this.pos.x - start.x, this.pos.y - start.y) / Math.max(dt, 1e-3);
    this.gait(dt, moved);
    this.sync();
  }

  gait(dt, speed) {
    const run = Math.min(Math.max((speed - 2.4) / 2.4, 0), 1);
    const amount = Math.min(speed / 1.4, 1);
    this.phase += dt * (speed ? 3.6 + speed * 1.45 : 0);
    const swing = (0.48 + run * 0.35) * amount;
    this.legs.forEach(({ thigh, shin }, i) => {
      const a = this.phase + i * Math.PI;
      thigh.rotation.x = -Math.sin(a) * swing - run * 0.18;
      // The knee folds while the leg swings forward.
      shin.rotation.x = Math.max(0, Math.cos(a)) * (0.95 + run * 0.75) * amount + 0.06;
    });
    this.arms.forEach(({ upper, fore }, i) => {
      const a = this.phase + i * Math.PI;
      upper.rotation.x = Math.sin(a) * swing * 0.85;
      fore.rotation.x = -0.18 - run * 1.25 - Math.max(0, -Math.sin(a)) * 0.3 * amount;
    });
    this.hips.position.y = 0.93 - amount * 0.025 + Math.abs(Math.cos(this.phase)) * (0.025 + run * 0.04) * amount;
    this.hips.rotation.y = Math.sin(this.phase) * 0.09 * amount;
    this.chest.rotation.y = -Math.sin(this.phase) * 0.17 * amount;
    this.chest.rotation.x = 0.03 + run * 0.16;
  }

  sync() {
    this.body.position.set(this.pos.x, this.z, -this.pos.y);
    this.body.rotation.y = Math.PI - this.heading;
  }
}

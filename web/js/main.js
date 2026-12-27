import * as THREE from 'three/webgpu';
import { Land } from './land.js';
import { buildScenery } from './scenery.js';
import { Walker } from './walker.js';
import { AreaMap } from './map.js';

const $ = (id) => document.getElementById(id);
const START = { x: 6, y: -78, heading: 1.2 };
const SUN = new THREE.Vector3(-0.5, 0.75, 0.45).normalize();
const SHADOW_REACH = 45;

async function load(progress) {
  const sizes = await (await fetch('data/manifest.json')).json();
  const total = Object.values(sizes).reduce((a, b) => a + b);
  let done = 0;
  const read = async (name) => {
    const response = await fetch(`data/${name}`);
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    const reader = response.body.getReader();
    const parts = [];
    for (;;) {
      const { value, done: end } = await reader.read();
      if (end) break;
      parts.push(value);
      progress(Math.min((done += value.length) / total, 1));
    }
    return JSON.parse(await new Blob(parts).text());
  };
  return Promise.all(['world.json', 'ground.json', 'terrain.json'].map(read));
}

class Game {
  constructor([world, groundData, terrain], saved) {
    this.world = world;
    this.land = new Land(terrain, world);
    this.map = new AreaMap(world);
    this.keys = new Set();
    this.playing = false;
    this.zoom = 4.2;
    this.reach = this.zoom;

    this.scene = new THREE.Scene();
    const sky = new THREE.Color(0xc9d9e2);
    this.scene.background = sky;
    this.scene.fog = new THREE.Fog(sky, 90, 420);
    this.scene.add(new THREE.HemisphereLight(0xdfeaf2, 0x9d9580, 1.9));
    this.sun = new THREE.DirectionalLight(0xfff0d8, 3.1);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    Object.assign(this.sun.shadow.camera, { left: -SHADOW_REACH, right: SHADOW_REACH, top: SHADOW_REACH, bottom: -SHADOW_REACH, near: 1, far: 260 });
    this.sun.shadow.normalBias = 0.12;
    this.sun.shadow.bias = -0.0004;
    this.scene.add(this.sun, this.sun.target);
    this.scene.add(buildScenery(world, groundData, this.land));

    this.walker = new Walker(this.land);
    const at = { ...START, ...saved };
    this.walker.place(at.x, at.y, at.heading);
    this.map.player = this.walker.pos;
    this.yaw = saved?.yaw ?? at.heading;
    this.pitch = 0.16;
    this.scene.add(this.walker.body);

    this.camera = new THREE.PerspectiveCamera(58, 1, 0.1, 900);
  }

  async start(canvas) {
    this.canvas = canvas;
    // WebGL 2 until the WebGPU path has been checked on real graphics cards.
    this.renderer = new THREE.WebGPURenderer({ canvas, antialias: true, forceWebGL: true });
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.8;
    await this.renderer.init();
    this.ratio = Math.min(window.devicePixelRatio || 1, 2);
    this.resize();
    window.addEventListener('resize', () => this.resize());
    this.listen();
    this.look(1);
    this.last = performance.now();
    this.slow = 0;
    this.renderer.setAnimationLoop((now) => this.frame(now));
  }

  resize() {
    const [w, h] = [window.innerWidth, window.innerHeight];
    this.renderer.setPixelRatio(this.ratio);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (!$('map').hidden) this.drawMap();
  }

  listen() {
    const move = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'ShiftLeft', 'ShiftRight'];
    addEventListener('keydown', (e) => {
      if (e.code === 'KeyM' && !e.repeat && (this.playing || !$('map').hidden)) this.toggleMap();
      else if (e.code === 'Escape') $('map').hidden ? this.pause() : this.toggleMap();
      else if (this.playing && move.includes(e.code)) {
        this.keys.add(e.code);
        e.preventDefault();
      }
    });
    addEventListener('keyup', (e) => this.keys.delete(e.code));
    addEventListener('blur', () => this.keys.clear());

    // The mouse looks around while captured. Dragging works where capture is refused.
    const turn = (dx, dy) => {
      this.yaw += dx * 0.0024;
      this.pitch = Math.min(Math.max(this.pitch + dy * 0.0022, -0.55), 1.1);
    };
    this.canvas.addEventListener('pointerdown', (e) => {
      if (!this.playing) return;
      if (document.pointerLockElement !== this.canvas) {
        this.canvas.setPointerCapture(e.pointerId);
        this.capture();
      }
    });
    addEventListener('pointermove', (e) => {
      if (this.playing && (document.pointerLockElement === this.canvas || (e.buttons && e.target === this.canvas))) turn(e.movementX, e.movementY);
    });
    document.addEventListener('pointerlockchange', () => {
      if (document.pointerLockElement) this.locked = true;
      else if (this.locked && $('map').hidden) this.pause();
    });
    this.canvas.addEventListener('wheel', (e) => {
      this.zoom = Math.min(Math.max(this.zoom * Math.exp(e.deltaY * 0.001), 1.8), 12);
      e.preventDefault();
    }, { passive: false });
    $('go').addEventListener('click', () => this.play());
    $('mini').addEventListener('click', () => this.toggleMap());
    $('close').addEventListener('click', () => this.toggleMap());
  }

  async capture() {
    try { await this.canvas.requestPointerLock?.(); } catch { /* Dragging still turns the view. */ }
  }

  play() {
    this.playing = true;
    $('start').hidden = true;
    $('hud').hidden = false;
    this.canvas.focus();
    this.capture();
  }

  pause() {
    if (!this.playing) return;
    this.playing = false;
    this.locked = false;
    this.keys.clear();
    $('go').textContent = 'Keep walking';
    $('start').hidden = false;
    $('hud').hidden = true;
    $('go').focus();
  }

  toggleMap() {
    const open = $('map').hidden;
    $('map').hidden = !open;
    this.keys.clear();
    this.playing = !open;
    if (open) {
      this.locked = false;
      document.exitPointerLock?.();
      this.drawMap();
      $('close').focus();
    } else {
      this.canvas.focus();
      this.capture();
    }
  }

  drawMap() {
    const canvas = $('map').querySelector('canvas');
    const ratio = window.devicePixelRatio || 1;
    canvas.width = window.innerWidth * ratio;
    canvas.height = window.innerHeight * ratio;
    const scale = Math.max(canvas.width, canvas.height) / (2 * this.world.half - 60);
    // Follow the player, without showing past the mapped edge.
    const limit = (size) => Math.max(this.world.half - size / 2 / scale, 0);
    const keep = (v, m) => Math.min(Math.max(v, -m), m);
    this.map.draw(canvas, {
      x: keep(this.walker.pos.x, limit(canvas.width)),
      y: keep(this.walker.pos.y, limit(canvas.height)),
      scale, heading: this.walker.heading, labels: true,
    });
  }

  frame(now) {
    const dt = Math.min((now - this.last) / 1000, 0.1);
    this.last = now;
    this.step(dt);
    if ($('map').hidden) this.renderer.render(this.scene, this.camera);
    this.tune(dt);
  }

  // Lower the drawing resolution on computers that cannot keep up.
  tune(dt) {
    this.slow = this.slow * 0.97 + dt * 0.03;
    this.wait = (this.wait ?? 120) - 1;
    if (this.wait < 0 && this.slow > 1 / 40 && this.ratio > 0.7) {
      this.ratio = Math.max(this.ratio * 0.8, 0.7);
      this.wait = 90;
      this.resize();
    }
  }

  step(dt) {
    const on = (...codes) => codes.some((c) => this.keys.has(c));
    const ahead = on('KeyW', 'ArrowUp') - on('KeyS', 'ArrowDown');
    const side = on('KeyD', 'ArrowRight') - on('KeyA', 'ArrowLeft');
    const length = Math.hypot(ahead, side) || 1;
    const [s, c] = [Math.sin(this.yaw), Math.cos(this.yaw)];
    const move = { x: (s * ahead + c * side) / length, y: (c * ahead - s * side) / length };
    this.walker.update(dt, move, on('ShiftLeft', 'ShiftRight'));
    this.look(dt);
    this.ticks = (this.ticks ?? 0) + 1;
    if (this.playing && this.ticks % 6 === 1) this.hud();
  }

  look(dt) {
    const { pos, z } = this.walker;
    const [s, c] = [Math.sin(this.yaw), Math.cos(this.yaw)];
    const flat = Math.cos(this.pitch);
    const eye = z + 1.55;
    const free = this.land.clear(pos.x, pos.y, -s, -c, this.zoom * flat + 0.4, ['wall', 'fence']) - 0.4;
    const goal = Math.max(Math.min(this.zoom, free / flat), 0.6);
    // Pull in at once when a wall is behind, ease back out after.
    this.reach = goal < this.reach ? goal : this.reach + (goal - this.reach) * Math.min(1, dt * 4);
    const x = pos.x - s * flat * this.reach + c * 0.3;
    const y = pos.y - c * flat * this.reach - s * 0.3;
    const up = Math.max(eye + Math.sin(this.pitch) * this.reach, this.land.ground(x, y) + 0.3);
    this.camera.position.set(x, up, -y);
    this.camera.rotation.set(-this.pitch, -this.yaw, 0, 'YXZ');
    this.walker.body.visible = this.reach > 0.9;

    // Keep the shadow area ahead of the camera, moving in whole steps so edges do not shimmer.
    const grid = 4;
    const fx = Math.round((pos.x + s * 24) / grid) * grid;
    const fy = Math.round((pos.y + c * 24) / grid) * grid;
    this.sun.target.position.set(fx, 0, -fy);
    this.sun.position.copy(this.sun.target.position).addScaledVector(SUN, 130);
  }

  hud() {
    const { pos, heading } = this.walker;
    const name = this.map.streetAt(pos.x, pos.y);
    if ($('street').textContent !== name) $('street').textContent = name;
    this.map.draw($('mini').querySelector('canvas'), { ...pos, scale: 2, heading });
  }
}

async function boot(saved) {
  try {
    const data = await load((v) => { $('bar').value = v; });
    const game = new Game(data, saved);
    window.game = game;
    $('credit').textContent = data[0].credit;
    await game.start($('view'));
    $('bar').hidden = true;
    $('go').textContent = 'Start walking';
    $('go').disabled = false;
    $('go').focus();
    window.claude?.hot?.snapshot?.(() => ({ ...game.walker.pos, heading: game.walker.heading, yaw: game.yaw }));
  } catch (error) {
    console.error(error);
    $('go').textContent = 'Could not load';
    $('bar').hidden = true;
    const note = document.createElement('p');
    note.textContent = 'Reload the page to try again. If it still fails, try a current version of Chrome, Edge, Firefox or Safari.';
    $('go').after(note);
  }
}

if (window.claude?.hot?.ready) window.claude.hot.ready(boot);
else boot(window.claude?.hot?.data);

#!/usr/bin/env node
// Pictures of one or more avatars in the same poses, to judge them by eye. One row per avatar and pose.
//
//   node scripts/review.mjs before.vrm,after.vrm sit,squat --zone hips --out review.png
//
//   --zone full|face|chest|hips|knees|feet   --unlit (textures without light)
// Needs `npm install`, with Playwright's Chromium (npx playwright install chromium) or an installed Chrome or Edge.
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const ZONES = { full: [null, 2.5], face: ['head', 0.55], chest: ['upperChest', 0.8], hips: ['hips', 1.0], knees: ['leftLowerLeg', 0.9], feet: ['leftFoot', 0.7] };
const VIEWS = [['front', 0], ['3/4', 40], ['side', 90], ['back', 180]];
const X = [1, 0, 0], Y = [0, 1, 0], Z = [0, 0, 1];
const both = (bone, axis, deg, mirror = 1) => ({ [`left${bone}`]: [axis, deg], [`right${bone}`]: [axis, deg * mirror] });
const DOWN = both('UpperArm', Z, -70, -1);
// Same angles as scripts/recipe/audit.py
const POSES = {
  rest: {},
  stand: DOWN,
  sit: { ...DOWN, ...both('UpperLeg', X, -88), ...both('LowerLeg', X, 88) },
  stride: { ...DOWN, leftUpperLeg: [X, -45], rightUpperLeg: [X, 25], leftLowerLeg: [X, 25], rightLowerLeg: [X, 20] },
  squat: { ...DOWN, ...both('UpperLeg', X, -105), ...both('LowerLeg', X, 110) },
  legsApart: { ...DOWN, ...both('UpperLeg', Z, 45, -1) },
  knees: { ...DOWN, ...both('LowerLeg', X, 120) },
  armsUp: both('UpperArm', Z, 60, -1),
  armsForward: both('UpperArm', Y, -80, -1),
  elbows: both('LowerArm', Y, -115, -1),
  headTurn: { ...DOWN, neck: [Y, 15], head: [Y, 30] },
  twist: { ...DOWN, spine: [Y, 12], chest: [Y, 14] },
};

const args = process.argv.slice(2), opt = { zone: 'full', out: 'review.png' }, free = [];
while (args.length) {
  const a = args.shift();
  if (a === '--unlit') opt.unlit = true;
  else if (a.startsWith('--')) opt[a.slice(2)] = args.shift();
  else free.push(a);
}
const files = (free[0] || '').split(',').filter(Boolean), poses = (free[1] || 'stand').split(',');
const bad = !files.length ? 'no avatar given' : files.find((f) => !fs.existsSync(f)) ?? poses.find((p) => !POSES[p]) ?? (ZONES[opt.zone] ? null : opt.zone);
if (bad) {
  console.error(`${bad}: not found\nusage: node scripts/review.mjs FILE.vrm[,FILE.vrm] [POSE,POSE] [--zone ${Object.keys(ZONES).join('|')}] [--unlit] [--out file.png]\nposes: ${Object.keys(POSES).join(', ')}`);
  process.exit(2);
}

const PAGE = `<!DOCTYPE html><style>body{margin:0;overflow:hidden}</style><script type="importmap">{"imports":{"three":"/node_modules/three/build/three.module.js","three/addons/":"/node_modules/three/examples/jsm/","@pixiv/three-vrm":"/node_modules/@pixiv/three-vrm/lib/three-vrm.module.js"}}</script>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(420, 480); document.body.append(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x3a4250);
const camera = new THREE.PerspectiveCamera(42, 420 / 480, 0.02, 50);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8890a0, 1.6)); const sun = new THREE.DirectionalLight(0xffffff, 2); scene.add(sun);
let vrm;
window.load = async (url, unlit) => {
  if (vrm) { scene.remove(vrm.scene); VRMUtils.deepDispose(vrm.scene); }
  const loader = new GLTFLoader(); loader.register((p) => new VRMLoaderPlugin(p));
  vrm = (await loader.loadAsync(url)).userData.vrm;
  if (!vrm) throw new Error('no VRM data in the file');
  VRMUtils.rotateVRM0(vrm); scene.add(vrm.scene);
  vrm.scene.traverse((o) => { o.frustumCulled = false; if (unlit && o.isMesh) o.material = [].concat(o.material).map((m) => new THREE.MeshBasicMaterial({ map: m.map, side: m.side, alphaTest: m.alphaTest, transparent: m.transparent })); if (unlit && o.isMesh && o.material.length === 1) o.material = o.material[0]; });
};
window.pose = (pose) => {
  vrm.humanoid.resetNormalizedPose();
  for (const [bone, [axis, deg]] of Object.entries(pose)) vrm.humanoid.getNormalizedBoneNode(bone)?.quaternion.setFromAxisAngle(new THREE.Vector3(...axis), deg * Math.PI / 180);
  vrm.update(0); vrm.scene.updateMatrixWorld(true); vrm.springBoneManager?.reset();
  for (let i = 0; i < 90; i++) vrm.update(1 / 60); // the springs settle
};
window.view = (bone, dist, turn) => {
  const h = vrm.humanoid, at = (b) => (h.getNormalizedBoneNode(b) ?? h.getNormalizedBoneNode('chest') ?? h.getNormalizedBoneNode('spine')).getWorldPosition(new THREE.Vector3());
  vrm.scene.updateMatrixWorld(true);
  const target = bone ? at(bone) : at('hips').lerp(at('head'), 0.15);
  if (bone === 'head') target.y += 0.06;
  if (bone?.startsWith('left')) target.lerp(at(bone.replace('left', 'right')), 0.5);
  const a = turn * Math.PI / 180;
  camera.position.set(target.x + Math.sin(a) * dist, target.y + dist * 0.16, target.z + Math.cos(a) * dist); camera.lookAt(target);
  sun.position.copy(camera.position).add(new THREE.Vector3(0.6, 1.5, 0));
  renderer.render(scene, camera); return renderer.domElement.toDataURL('image/png');
};
window.ready = true;
</script>`;

const server = http.createServer((req, res) => {
  const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (url === '/') return res.writeHead(200, { 'content-type': 'text/html' }).end(PAGE);
  const m = url.match(/^\/avatar\/(\d+)$/), full = path.join(ROOT, url);
  const file = m ? files[m[1]] : full.startsWith(path.join(ROOT, 'node_modules') + path.sep) ? full : null;
  if (!file || !fs.existsSync(file)) return res.writeHead(404).end();
  res.writeHead(200, { 'content-type': file.endsWith('.js') ? 'text/javascript' : 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
});

// Playwright's own Chromium, or the Chrome or Edge already installed.
async function launch() {
  let first;
  for (const channel of [undefined, 'chrome', 'msedge']) {
    try { return await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'], channel }); } catch (e) { first ??= e; }
  }
  throw first;
}

let browser;
try {
  await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
  browser = await launch();
  const page = await browser.newPage({ viewport: { width: 420, height: 480 } }), cells = [];
  page.on('pageerror', (e) => console.error('page error:', e.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.waitForFunction(() => window.ready, null, { timeout: 30000 });
  for (const [i, file] of files.entries()) {
    await page.evaluate(([u, unlit]) => window.load(u, unlit), [`/avatar/${i}`, !!opt.unlit]);
    for (const pose of poses) {
      await page.evaluate((p) => window.pose(p), POSES[pose]);
      for (const [view, turn] of VIEWS) {
        const src = await page.evaluate((v) => window.view(...v), [...ZONES[opt.zone], turn]);
        cells.push([`${path.basename(file, '.vrm')} · ${pose} · ${view}`, src]);
      }
    }
  }
  const rows = cells.length / VIEWS.length;
  const sheet = await browser.newPage({ viewport: { width: 420 * VIEWS.length, height: 480 * rows } });
  await sheet.setContent(`<style>body{margin:0;display:grid;grid-template-columns:repeat(${VIEWS.length},420px);font:14px sans-serif;color:#fff}div{position:relative;height:480px}b{position:absolute;left:6px;top:6px;background:#000a;padding:2px 6px}</style>${cells.map(() => '<div><img><b></b></div>').join('')}`);
  await sheet.evaluate((c) => Promise.all([...document.querySelectorAll('div')].map((d, i) => { d.lastChild.textContent = c[i][0]; d.firstChild.src = c[i][1]; return d.firstChild.decode(); })), cells);
  fs.writeFileSync(opt.out, await sheet.screenshot());
  console.log(`${opt.out}: ${rows} x ${VIEWS.length}`);
} catch (e) {
  console.error(e.message);
  process.exitCode = 1;
} finally {
  await browser?.close();
  server.close();
}

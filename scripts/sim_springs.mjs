#!/usr/bin/env node
/**
 * VRM Cleanup Kit — Headless @pixiv/three-vrm SpringBone Simulator
 *
 * Loads any VRM 1.0 (or VRM 0.x) file headlessly in Node.js 20+ (zero browser/canvas deps)
 * and measures real SpringBone physics at 60 FPS:
 *   - Static rest droop (mm)
 *   - Gentle walk bounce (4 cm @ 2.0 Hz)
 *   - Jog / jump hop deflection (mm & degrees) + elastic settle trace
 *   - Optional live parameter sweep (--sweep <jointName>) without re-exporting from Blender
 *
 * Usage:
 *   node scripts/sim_springs.mjs --vrm out/clean.vrm [--all] [--sweep Breast_L] [--json]
 *   node scripts/sim_springs.mjs --vrm out/clean.vrm --vendor-dir path/to/vendor
 */

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import * as nodeModule from 'node:module';

// Minimal headless shims so Three.js GLTFLoader parses embedded VRM images without a DOM
if (typeof globalThis.self === 'undefined') globalThis.self = globalThis;
if (typeof globalThis.window === 'undefined') globalThis.window = globalThis;
if (typeof globalThis.createImageBitmap === 'undefined') {
  globalThis.createImageBitmap = async () => ({ width: 1, height: 1, close() {} });
}

function parseArgs(argv) {
  const args = {
    vrm: null,
    vendorDir: null,
    all: false,
    sweep: null,
    json: false,
    outJson: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--vrm') args.vrm = argv[++i];
    else if (a === '--vendor-dir') args.vendorDir = argv[++i];
    else if (a === '--all') args.all = true;
    else if (a === '--sweep') args.sweep = argv[++i];
    else if (a === '--json') args.json = true;
    else if (a === '--out-json') args.outJson = argv[++i];
    else if (a === '-h' || a === '--help') {
      console.log(
        'Usage: node scripts/sim_springs.mjs --vrm <avatar.vrm> [--all] [--sweep <jointName>] [--vendor-dir <dir>] [--json] [--out-json <file>]'
      );
      process.exit(0);
    }
  }
  if (!args.vrm) {
    console.error('Error: --vrm <path/to/avatar.vrm> is required.');
    process.exit(1);
  }
  return args;
}

function firstExisting(baseDir, candidates) {
  for (const rel of candidates) {
    const full = path.resolve(baseDir, rel);
    if (fs.existsSync(full)) return full;
  }
  return null;
}

async function loadLibraries(vendorDir) {
  if (vendorDir) {
    const absVendor = path.resolve(vendorDir);
    const threePath = firstExisting(absVendor, [
      'three/build/three.module.min.js',
      'three/build/three.module.js',
      'three.module.min.js',
      'three.module.js',
    ]);
    const loaderPath = firstExisting(absVendor, [
      'three/examples/jsm/loaders/GLTFLoader.js',
      'three/addons/loaders/GLTFLoader.js',
      'GLTFLoader.js',
    ]);
    const vrmPath = firstExisting(absVendor, [
      '@pixiv/three-vrm/lib/three-vrm.module.min.js',
      '@pixiv/three-vrm/lib/three-vrm.module.js',
      'three-vrm.module.min.js',
      'three-vrm.module.js',
    ]);
    if (!threePath || !loaderPath || !vrmPath) {
      throw new Error(
        `Could not locate Three.js / GLTFLoader / @pixiv/three-vrm under --vendor-dir ${absVendor}`
      );
    }
    const threeUrl = pathToFileURL(threePath).href;
    if (typeof nodeModule.registerHooks === 'function') {
      nodeModule.registerHooks({
        resolve(specifier, context, nextResolve) {
          if (specifier === 'three') {
            return { shortCircuit: true, url: threeUrl };
          }
          return nextResolve(specifier, context);
        },
      });
    }
    const THREE = await import(threeUrl);
    const { GLTFLoader } = await import(pathToFileURL(loaderPath).href);
    const ThreeVRM = await import(pathToFileURL(vrmPath).href);
    return { THREE, GLTFLoader, ThreeVRM };
  }

  // Standard node_modules import
  const THREE = await import('three');
  let GLTFLoader;
  try {
    ({ GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js'));
  } catch {
    ({ GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js'));
  }
  const ThreeVRM = await import('@pixiv/three-vrm');
  return { THREE, GLTFLoader, ThreeVRM };
}

async function loadVrm(vrmPath, { GLTFLoader, ThreeVRM }) {
  const absPath = path.resolve(vrmPath);
  if (!fs.existsSync(absPath)) {
    throw new Error(`VRM file not found: ${absPath}`);
  }
  const buf = fs.readFileSync(absPath);
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const loader = new GLTFLoader();
  loader.register((parser) => new ThreeVRM.VRMLoaderPlugin(parser));
  const gltf = await new Promise((resolve, reject) => {
    loader.parse(ab, '', resolve, reject);
  });
  const vrm = gltf.userData.vrm;
  if (!vrm) {
    throw new Error(`No VRM extension found in ${absPath}`);
  }
  return vrm;
}

function getJointTipWorldPos(THREE, joint, out = new THREE.Vector3()) {
  if (joint.child) {
    joint.child.getWorldPosition(out);
    return out;
  }
  joint.bone.getWorldPosition(out);
  return out;
}

function getJointBaseWorldPos(THREE, joint, out = new THREE.Vector3()) {
  joint.bone.getWorldPosition(out);
  return out;
}

function simulateJoint(THREE, vrm, joint, overrideSettings = null) {
  const sbm = vrm.springBoneManager;
  const saved = {
    stiffness: joint.settings.stiffness,
    dragForce: joint.settings.dragForce,
    gravityPower: joint.settings.gravityPower,
    hitRadius: joint.settings.hitRadius,
  };
  if (overrideSettings) {
    Object.assign(joint.settings, overrideSettings);
  }

  const dt = 1 / 60;
  const basePos = new THREE.Vector3();
  const tipPos = new THREE.Vector3();
  const restOffset = new THREE.Vector3();
  const curOffset = new THREE.Vector3();
  const restDir = new THREE.Vector3();
  const curDir = new THREE.Vector3();

  // Reset scene & measure rest lever without physics
  vrm.scene.position.set(0, 0, 0);
  vrm.scene.updateMatrixWorld(true);
  sbm.reset();
  getJointBaseWorldPos(THREE, joint, basePos);
  getJointTipWorldPos(THREE, joint, tipPos);
  restOffset.subVectors(tipPos, basePos);
  const leverM = restOffset.length();
  restDir.copy(restOffset).normalize();

  // Phase 1: Static rest droop (60 frames = 1.0 s)
  for (let f = 0; f < 60; f++) {
    vrm.scene.position.set(0, 0, 0);
    vrm.update(dt);
  }
  getJointBaseWorldPos(THREE, joint, basePos);
  getJointTipWorldPos(THREE, joint, tipPos);
  curOffset.subVectors(tipPos, basePos);
  const droopMm = curOffset.distanceTo(restOffset) * 1000;
  const staticOffset = curOffset.clone();

  // Phase 2: Gentle walk cycle (4 cm @ 2.0 Hz for 2.0 s)
  let walkMaxMm = 0;
  for (let f = 0; f < 120; f++) {
    const t = f * dt;
    vrm.scene.position.set(0, 0.04 * Math.sin(2 * Math.PI * 2.0 * t), 0);
    vrm.update(dt);
    getJointBaseWorldPos(THREE, joint, basePos);
    getJointTipWorldPos(THREE, joint, tipPos);
    curOffset.subVectors(tipPos, basePos);
    const disp = curOffset.distanceTo(staticOffset) * 1000;
    if (disp > walkMaxMm) walkMaxMm = disp;
  }

  // Phase 3: Reset, settle briefly, then 2 cycles of jog/hop (14 cm @ 2.6 Hz) + 1.5 s free settle
  vrm.scene.position.set(0, 0, 0);
  vrm.scene.updateMatrixWorld(true);
  sbm.reset();
  for (let f = 0; f < 30; f++) vrm.update(dt);

  let jogMaxMm = 0;
  let jogMaxDeg = 0;
  const hopFrames = Math.round((2 / 2.6) / dt); // ~46 frames
  for (let f = 0; f < hopFrames; f++) {
    const t = f * dt;
    vrm.scene.position.set(0, Math.abs(Math.sin(Math.PI * 2.6 * t)) * 0.14, 0);
    vrm.update(dt);
    getJointBaseWorldPos(THREE, joint, basePos);
    getJointTipWorldPos(THREE, joint, tipPos);
    curOffset.subVectors(tipPos, basePos);
    const disp = curOffset.distanceTo(staticOffset) * 1000;
    if (disp > jogMaxMm) jogMaxMm = disp;
    if (leverM > 1e-5) {
      curDir.copy(curOffset).normalize();
      const deg = (Math.acos(Math.min(1, Math.max(-1, restDir.dot(curDir)))) * 180) / Math.PI;
      if (deg > jogMaxDeg) jogMaxDeg = deg;
    }
  }

  // Free settle after landing — sample signed vertical delta relative to static rest
  const settleTraceMm = [];
  for (let f = 1; f <= 90; f++) {
    vrm.scene.position.set(0, 0, 0);
    vrm.update(dt);
    getJointBaseWorldPos(THREE, joint, basePos);
    getJointTipWorldPos(THREE, joint, tipPos);
    curOffset.subVectors(tipPos, basePos);
    const disp = curOffset.distanceTo(staticOffset) * 1000;
    if (disp > jogMaxMm) jogMaxMm = disp;
    if (leverM > 1e-5) {
      curDir.copy(curOffset).normalize();
      const deg = (Math.acos(Math.min(1, Math.max(-1, restDir.dot(curDir)))) * 180) / Math.PI;
      if (deg > jogMaxDeg) jogMaxDeg = deg;
    }
    if (f % 5 === 0 && settleTraceMm.length < 12) {
      const signedY = (curOffset.y - staticOffset.y) * 1000;
      settleTraceMm.push(Number(signedY.toFixed(1)));
    }
  }

  const out = {
    bone: joint.bone.name,
    child: joint.child ? joint.child.name : null,
    stiffness: Number(joint.settings.stiffness.toFixed(3)),
    dragForce: Number(joint.settings.dragForce.toFixed(3)),
    gravityPower: Number(joint.settings.gravityPower.toFixed(3)),
    hitRadius: Number(joint.settings.hitRadius.toFixed(4)),
    leverMm: Number((leverM * 1000).toFixed(1)),
    droopMm: Number(droopMm.toFixed(1)),
    walkMm: Number(walkMaxMm.toFixed(1)),
    jogMm: Number(jogMaxMm.toFixed(1)),
    jogDeg: Number(jogMaxDeg.toFixed(1)),
    settleTraceMm,
  };

  Object.assign(joint.settings, saved);
  return out;
}

function pad(val, width, right = false) {
  const s = String(val);
  return right ? s.padStart(width) : s.padEnd(width);
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const libs = await loadLibraries(args.vendorDir);
  const vrm = await loadVrm(args.vrm, libs);

  const sbm = vrm.springBoneManager;
  if (!sbm || !sbm.joints || sbm.joints.size === 0) {
    console.log(JSON.stringify({ vrm: path.resolve(args.vrm), totalJoints: 0, results: [] }, null, 2));
    return;
  }

  const allJoints = Array.from(sbm.joints);
  const bodyJoints = allJoints.filter((j) => /^(Breast|Glute)_[LR]$/i.test(j.bone.name));

  let selected = args.all || bodyJoints.length === 0 ? allJoints : bodyJoints;

  if (args.sweep) {
    const needle = args.sweep.toLowerCase();
    const target = allJoints.find((j) => j.bone.name.toLowerCase() === needle)
      || allJoints.find((j) => j.bone.name.toLowerCase().includes(needle));
    if (!target) {
      throw new Error(
        `No SpringBone joint matching "${args.sweep}". Available: ${allJoints.map((j) => j.bone.name).join(', ')}`
      );
    }
    const presets = [
      { label: 'current',    stiffness: target.settings.stiffness, dragForce: target.settings.dragForce, gravityPower: target.settings.gravityPower },
      { label: 'subtle',     stiffness: 2.20, dragForce: 0.24, gravityPower: 0.04 },
      { label: 'firm',       stiffness: 1.75, dragForce: 0.18, gravityPower: 0.05 },
      { label: 'glute_ref',  stiffness: 1.55, dragForce: 0.16, gravityPower: 0.06 },
      { label: 'breast_ref', stiffness: 1.25, dragForce: 0.14, gravityPower: 0.07 },
      { label: 'lively',     stiffness: 1.00, dragForce: 0.12, gravityPower: 0.08 },
      { label: 'soft_high',  stiffness: 0.80, dragForce: 0.10, gravityPower: 0.09 },
    ];
    const sweepResults = presets.map((p) => ({
      preset: p.label,
      ...simulateJoint(libs.THREE, vrm, target, p),
    }));
    const payload = { vrm: path.resolve(args.vrm), sweepTarget: target.bone.name, results: sweepResults };
    if (args.outJson) {
      fs.mkdirSync(path.dirname(path.resolve(args.outJson)), { recursive: true });
      fs.writeFileSync(args.outJson, JSON.stringify(payload, null, 2), 'utf8');
    }
    if (args.json) {
      console.log(JSON.stringify(payload, null, 2));
      return;
    }
    console.log(`SpringBone Sweep for ${target.bone.name} (${path.basename(args.vrm)}):`);
    console.log(
      `${pad('Preset', 12)} ${pad('Stiff', 6, true)} ${pad('Drag', 6, true)} ${pad('Grav', 6, true)} ${pad('Droop', 7, true)} ${pad('Walk', 7, true)} ${pad('Jog', 7, true)} ${pad('Deg', 6, true)}  Settle Y (mm)`
    );
    for (const r of sweepResults) {
      console.log(
        `${pad(r.preset, 12)} ${pad(r.stiffness.toFixed(2), 6, true)} ${pad(r.dragForce.toFixed(2), 6, true)} ${pad(r.gravityPower.toFixed(2), 6, true)} ${pad(r.droopMm.toFixed(1) + 'mm', 7, true)} ${pad(r.walkMm.toFixed(1) + 'mm', 7, true)} ${pad(r.jogMm.toFixed(1) + 'mm', 7, true)} ${pad(r.jogDeg.toFixed(1) + '°', 6, true)}  [${r.settleTraceMm.join(', ')}]`
      );
    }
    return;
  }

  const results = selected.map((j) => simulateJoint(libs.THREE, vrm, j));
  const payload = {
    vrm: path.resolve(args.vrm),
    totalJoints: allJoints.length,
    measuredJoints: results.length,
    results,
  };

  if (args.outJson) {
    fs.mkdirSync(path.dirname(path.resolve(args.outJson)), { recursive: true });
    fs.writeFileSync(args.outJson, JSON.stringify(payload, null, 2), 'utf8');
  }

  if (args.json) {
    console.log(JSON.stringify(payload, null, 2));
    return;
  }

  console.log(`VRM SpringBone Simulation (${path.basename(args.vrm)}, ${results.length}/${allJoints.length} joints):`);
  console.log(
    `${pad('Joint', 16)} ${pad('Lever', 8, true)} ${pad('Stiff', 6, true)} ${pad('Drag', 6, true)} ${pad('Grav', 6, true)} ${pad('Droop', 8, true)} ${pad('Walk', 8, true)} ${pad('Jog', 8, true)} ${pad('Deg', 6, true)}  Settle Y (mm)`
  );
  for (const r of results) {
    console.log(
      `${pad(r.bone, 16)} ${pad(r.leverMm.toFixed(1) + 'mm', 8, true)} ${pad(r.stiffness.toFixed(2), 6, true)} ${pad(r.dragForce.toFixed(2), 6, true)} ${pad(r.gravityPower.toFixed(2), 6, true)} ${pad(r.droopMm.toFixed(1) + 'mm', 8, true)} ${pad(r.walkMm.toFixed(1) + 'mm', 8, true)} ${pad(r.jogMm.toFixed(1) + 'mm', 8, true)} ${pad(r.jogDeg.toFixed(1) + '°', 6, true)}  [${r.settleTraceMm.join(', ')}]`
    );
  }
}

main().catch((err) => {
  console.error('sim_springs failed:', err?.stack || err);
  process.exit(1);
});

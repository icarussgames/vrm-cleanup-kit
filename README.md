# VRM Cleanup Kit

Production-tested **Blender 5.x** + **`@pixiv/three-vrm`** cleanup scripts and technical recipe for fixing the most common rigging, skinning, seam, texture, and SpringBone defects in AI-generated and auto-rigged VRM 1.0 avatars (**Charakuru**, **Tripo Smart Mesh**, **Meshy**, **Mixamo**, **VRoid**, and custom Blender VRM builds).

> **Español:** ver la guía paso a paso completa en [`GUIDE_ES.md`](GUIDE_ES.md).

---

## Problems Solved

| Common Avatar Defect | Root Cause | Automated Fix in This Kit |
|---|---|---|
| **Surface "flaking" / peeling in `RUN` or deep bends** | Part-segmented / UV-split meshes leave `Body` split into 15–24 disconnected overlapping shells (`0.00 mm` seam duplicates) + stray crotch micro-shards | UV-preserving `remove_doubles` (`0.25 mm`, UVs stay intact per-loop) + post-weld `prune_micro_shards` (`≤8` verts) + 2-hop topological cross-shell harmonization + `2 mm` coincident seam lock |
| **Breasts & neck deform when shrugging / moving arms** | Auto-rig `BVHTree.find_nearest` bleeds `shoulder` (`0.35–0.65`) into the upper bust and neck; skipping bust vertices leaves inherited bleed intact | **Active zero-bleed purge** transferring leaked `shoulder`/`upper_arm` weights inside 3D bust & neck masks to `upperChest`/`neck` + diagonal 3D armpit field |
| **Armpit caving & spine "candy-wrapper" twist** | Hard `1.0 → 0.0` weight cliffs across ribcage, waist, and groin | Continuous `C²` (`smootherstep`) spine partition (`hips ↔ spine ↔ chest ↔ upperChest`) + coupled pelvic smoothing + post-harmonization bleed guards |
| **Neck gap under jaw or internal throat poke-through** | Flat neck cap on `Body` or un-tucked lower neck skirt on `Head` | 4-ring skull extension on `Body` (`27 mm`) + optional shape-key-synchronized `Head` skirt tuck (applied identically across `Basis` + all morph targets with `0` animation conflict) |
| **Torso skin looks too rosy/mismatched after color matching** | Naive cheek sampling picks up pink cheek blush (`a*` bias in CIE Lab) | Blush-rejected CIE Lab sampling (forehead + jaw + lower 55% of `a*`) + fabric/metal exclusion gate + micro-grain + UV margin dilation |
| **Dead overdamped or permanently droopy VRM 1.0 SpringBones** | High `dragForce ≥ 0.35` kills rebound in 1 frame; low `stiffness < 0.7` sags permanently | Deep internal anchor levers + broad `C²` plateau + underdamped elastic physics verified in headless `@pixiv/three-vrm` (`Breast: 1.25 / 0.14 / 0.07`, `Glute: 1.55 / 0.16 / 0.06`) |

---

## Kit Contents

- **`scripts/vrm_cleanup.py`** — Parameterized Blender 5.x CLI engine supporting **both standalone `.vrm` files and `.blend` / Charakuru working blends** (`inspect`, `apply`, `validate`). Auto-resolves humanoid bones from VRM 1.0 metadata or common Blender/VRoid/Mixamo naming.
- **`scripts/audit_weights.py`** — Full-body bone bleed & VRM compliance auditor (`≤4` influences, normalization, 20+ anatomical out-of-zone bleed checks) with optional 10-panel weight heatmap rendering.
- **`scripts/sim_springs.mjs`** — Headless `@pixiv/three-vrm` SpringBone physics simulator that measures static droop (`mm`), walk bounce (`mm`), jog/jump deflection (`°` / `mm`), and elastic settle trace (plus `--sweep` parameter tuner).
- **`examples/default_config.json`** — Calibrated default parameters (every stage individually toggleable).
- **`GUIDE_ES.md`** — In-depth Spanish step-by-step production runbook & troubleshooting reference.

---

## Requirements

- **Blender 5.2+** (tested on Blender 5.3.0) with the official **VRM Add-on for Blender** installed and enabled.
  - **Important:** Do **not** pass `--factory-startup` when invoking `vrm_cleanup.py`, or Blender will disable the VRM Add-on (`vrm_addon_extension`).
- **Node.js 20+** (for `sim_springs.mjs`; run `npm install` once or pass `--vendor-dir`).

---

## Quick Start

### 1. Inspect an Avatar (Auto-Detect Landmarks & Defaults)

Works directly on a `.vrm` or a `.blend` (never modifies the input file):

```bash
blender -b --disable-autoexec --python-exit-code 1 \
  --python scripts/vrm_cleanup.py -- inspect \
  --input path/to/avatar.vrm \
  --out-json out/inspect.json
```

This measures height, leg frontal angles, bust/glute apexes, neck bounds, and pre-existing weight jumps (`> 0.50`), and emits a ready-to-edit `defaults` block inside `out/inspect.json`.

### 2. Apply Cleanup Pipeline (Non-Destructive)

```bash
blender -b --disable-autoexec --python-exit-code 1 \
  --python scripts/vrm_cleanup.py -- apply \
  --input path/to/avatar.vrm \
  --config examples/default_config.json \
  --out-vrm out/avatar_clean.vrm \
  --out-glb out/avatar_clean.glb \
  --out-blend out/avatar_clean.blend \
  --report out/report.json
```

> **Charakuru Workflow Rule:** Always copy your character's clean `sourceBlend` to `work/postprocess_backup.blend` once, pass `--input work/postprocess_backup.blend --out-blend work/character.blend` (leaving `--out-vrm` omitted), and finalize with `node scripts/rig.mjs finish <CHAR_ID>` so Charakuru updates `project.json` and verifies `expressionsKept: true` and `warnings: []`.

### 3. Run Full-Body Weight Bleed Audit + Heatmaps

```bash
blender -b --disable-autoexec --python-exit-code 1 \
  --python scripts/audit_weights.py -- \
  --input out/avatar_clean.blend \
  --out-json out/audit.json \
  --heatmaps out/heatmaps
```

Add `--strict` to exit non-zero if any critical bleed (`shoulder` in bust, `upper_leg` crossing midline, `over4 > 0`, `badNorm > 0`) is found.

### 4. Render 8-Pose Diagnostic Validation Checks

```bash
blender -b --disable-autoexec --python-exit-code 1 \
  --python scripts/vrm_cleanup.py -- validate \
  --input out/avatar_clean.blend \
  --out-dir out/validation
```

Renders 8 studio checks: armpits `-70°` (front/back), waist counter-twist `-30°`, walk stride, extreme neck turn `+40°` (hair hidden), 3/4 hairline, side flank, and back/glutes.

### 5. Measure Real `@pixiv/three-vrm` SpringBone Bounce

```bash
npm install
node scripts/sim_springs.mjs --vrm out/avatar_clean.vrm
```

To test custom stiffness/drag/gravity curves without re-exporting:

```bash
node scripts/sim_springs.mjs --vrm out/avatar_clean.vrm --sweep Breast_L
```

---

## Calibrated Elastic SpringBone Baseline (`@pixiv/three-vrm`)

| Chain | Parent | Anchor Lever | Peak Weight / Falloff | `stiffness` | `dragForce` | `gravityPower` | `hitRadius` | Verified Behavior |
|---|---|---|---|---|---|---|---|---|
| `Breast_L/R` | `upperChest` | `~92 mm` | `0.90` / `smootherstep(0.24, 1.0, r)` | `1.25` | `0.14` | `0.07` | `0.024` | Crisp 3–4 elastic bounces, `< 5 mm` rest droop |
| `Glute_L/R` | `hips` | `~105 mm` | `0.86` / `smootherstep(0.24, 1.0, r)` | `1.55` | `0.16` | `0.06` | `0.024` | Noticeable athletic bounce, `< 4 mm` rest droop |

---

## Safety Guarantees

- **Immutable input:** never overwrites your source `.vrm` or `.blend`.
- **Head topology & morph target lock:** asserts exact `Head` vertex count and shape-key count before and after processing; UV-split welding runs strictly on the non-shape-key `Body` mesh.
- **VRM 1.0 compliance:** strict top-4 vertex weight clamp, exact `1.0` normalization, `minZ = 0.00000 m` floor alignment, and synchronized VRM 1.0 collider scaling whenever `heightScale` is enabled.

---

## License

MIT — see [`LICENSE`](LICENSE).

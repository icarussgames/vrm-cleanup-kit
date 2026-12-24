# VRM Cleanup Kit

Fixes the usual rigging, skinning, seam, texture and SpringBone defects of AI-generated and auto-rigged **VRM 1.0** avatars (Charakuru, Tripo, Meshy, Mixamo, VRoid, custom Blender builds). Version **3.0**.

> **Español:** [`GUIDE_ES.md`](GUIDE_ES.md). **AI agents:** [`AGENTS.md`](AGENTS.md).

```bash
pip install -r requirements.txt
npm install
python cleanup.py path/to/avatar.vrm --blender path/to/blender
```

The result goes to `out/<name>/`: the cleaned avatars, `SUMMARY.md` with the measurements, and before/after pictures in the same poses. The input is never changed. Without Blender: `--no-blender`.

## New in 3.0: measure, then decide

Fixed switches do not suit every outfit: weights that save a bikini bow bend an armour plate. The **measured recipe** (`scripts/recipe/`, plain Python) bends the mesh in 15 poses, tries several fixes per zone and keeps one only if it stretches less. Leaving the zone as it was always competes.

| Zone | What it tries |
|---|---|
| Hips | Pelvis solver with several creases, straps and bows tied to the skin |
| Armpits, knees, elbows | Weights taken from how an elastic skin would fold |
| Collar, bust, hair | Rigid collar, no arm weight on the bust, elastic strap between cups, hidden hair pieces |
| Mesh | Pinholes closed, triangles without area and inverted normals repaired |

It also rejects joint and hip fixes that push a lining or the skin through the clothes.

**The Blender steps now have to earn their place.** `cleanup.py` runs the recipe on the original file and on the output of the Blender steps, and recommends the second only if it halves the defects. Edges stretched more than 3x, added over all poses:

| Avatar | Original | Recipe only | Blender steps + recipe |
|---|---:|---:|---:|
| Auto-rigged, bikini | 1229 | 505 | **54** |
| [VRoid sample](https://github.com/vrm-c/vrm-specification/tree/master/samples/VRM1_Constraint_Twist_Sample) | 66 | **66** | 248 |
| [Seed-san](https://github.com/vrm-c/vrm-specification/tree/master/samples/Seed-san) | 72 | **72** | 63 |

An avatar that already bends well should not go through the Blender steps: on Seed-san they score a little better and still leave spikes at the hips. Numbers do not see everything: always look at the pictures.

**Changed default:** the crotch step of the Blender engine (`crotch.enabled`) is now off. The recipe solves the hips better from the exported weights; with the step on, the VRoid sample went from 0 to 433 stretched edges when sitting. Turn it on in your config to get the 2.3 behaviour.

### What it accepts

VRM 1.0 in T-pose, with one mesh for the body and its clothes. Names do not matter: bones come from the VRM data and your names are kept. It stops with the reason when the file is VRM 0.x, compressed, or has clothes in separate meshes (join them, or use `--body-only`). Meshes bound in another pose are converted through Blender.

---

## Problems Solved by the Blender Steps

| Common Avatar Defect | Root Cause | Automated Fix in This Kit |
|---|---|---|
| **Surface "flaking" / peeling in `RUN` or deep bends** | Part-segmented / UV-split meshes leave `Body` split into 14–24 disconnected overlapping shells (`0.00 mm` seam duplicates) + stray crotch micro-shards | UV-preserving `remove_doubles` (`0.25 mm`, UVs stay intact per-loop) + post-weld `prune_micro_shards` (`≤8` verts) + 2-hop topological cross-shell harmonization + `2 mm` coincident seam lock |
| **Breasts & neck deform when shrugging / moving arms** | Auto-rig `BVHTree.find_nearest` bleeds `shoulder` (`0.35–0.65`) into the upper bust and neck; skipping bust vertices leaves inherited bleed intact | **Active zero-bleed purge** transferring leaked `shoulder`/`upper_arm` weights inside 3D bust & neck masks to `upperChest`/`neck` + diagonal 3D armpit field |
| **Groin twists when walking, belly plumes, or opposite inner-thigh bleed spots** | Flat horizontal hip cut puts `35–77%` `upper_leg` weight on the front pubic triangle; a `±8 mm` center dead-zone bleeds across close curvy inner thighs | **Anatomical V-shaped inguinal fold** (`2.6 cm` tight pubis → `5.8 cm` / `11.6 cm` smooth lateral crease) + front pelvic anchor (`hips` = 100% on groin & hip straps) + zero-dead-zone L/R thigh separation below `crotch_z` + clean thigh-shaft `hips` cutoff |
| **Harsh snaps at wrists, neck collar, or heels/toes** | Unsmoothed auto-rig cliffs on distal limbs & toe bleed into the heel | **Distal Joint Polish:** `5.2 cm` `C²` wrist ramp (preserving fingers), `3`-pass neck collar smooth, `7.8 cm` `C²` forefoot ramp along the true toe axis with 100% rigid heel & vertical ankle guard, and crotch-fork smoothing |
| **Armpit caving & spine "candy-wrapper" twist** | Hard `1.0 → 0.0` weight cliffs across ribcage and waist | Continuous `C²` (`smootherstep`) 4-bone spine partition (`hips ↔ spine ↔ chest ↔ upperChest`) + post-harmonization bleed guards |
| **Neck gap under jaw or internal throat poke-through** | Flat neck cap on `Body` or un-tucked lower neck skirt on `Head` | 4-ring skull extension on `Body` (`27 mm`) + optional shape-key-synchronized `Head` skirt tuck (applied identically across `Basis` + all morph targets with `0` animation conflict) |
| **Mismatched body/leg skin tone or vertical front/back side seams** | Cheek blush (`a*` bias in CIE Lab), single-material patching, and grazing front/back UV projection on side flanks (`θ ≈ 75°–115°`) | **Multi-material blush-rejected CIE Lab match** (lower 55% of `a*`, covers torso + legs while masking fabric/metals) + **automatic grazing-angle lateral seam repair** (`repairSideSeams: true`, pure NumPy blur, zero PIL dependency) + UV margin dilation |
| **Dead/droopy SpringBones or kinked floating bikini cleavage straps** | High `dragForce ≥ 0.35` kills rebound; small plateau moves only breast tips; floating center straps pinned to `chest` kink into `^`/`W` shapes during bounce | Deep anchor levers + broad `C²` plateau (standard & full-volume contoured profiles) + automatic **Elastic Cleavage Bridge** linearly interpolating `Breast_R ↔ Breast_L` across floating center straps |

---

## Sequential Pipeline Order (`vrm_cleanup.py`)

Running the stages in **this exact sequence** prevents double transformations, seam cracks, and weight bleed regressions:

1. **Inspect (`inspect`)** — Auto-detects height, leg angles, bust/glute apexes, `crotchZ`, neck bounds, initial weight jumps, and SpringBone chains.
2. **Body Topology Cleanup** — UV-preserving `remove_doubles` (`0.25 mm`, `Body` only — never `Head`) + `prune_micro_shards` (`≤ 8` verts).
3. **Armpits, Shoulders & Active Bust/Neck Purge** — Diagonal 3D armpit field + active zero-bleed transfer out of bust and neck masks (`6` graph passes).
4. **Continuous `C²` Spine & Waist** — 4-bone `smootherstep` partition (`hips ↔ spine ↔ chest ↔ upperChest`) + `4` waist passes.
5. **V-Shaped Inguinal Fold, Pubic Anchor & Strict Thigh Separation** — Diagonal `C²` groin crease, front pelvic/hip-strap anchor, zero-dead-zone L/R thigh separation below `crotch_z`, and coupled inguinal smoothing.
6. **Radial Neck Blend, 3D Cross-Shell Harmonization & Post-Harmonization Bleed Guards** — `22 mm` >2-hop topological shell harmonization (`7` passes) followed by full re-enforcement of all zero-bleed guards (`neck`, `shoulder`, `upper_leg`, front groin anchor, and `hips_on_upper_thigh` cutoff).
7. **Distal Joint Polish & Coincident Seam Lock** — `C²` wrists, neck collar, forefoot/toes (100% rigid heel), crotch-fork smoothing, `2 mm` coincident seam lock, and strict `≤ 4` normalization.
8. **Conditional Rest-Pose Leg Straightening** — Baked *only* after clean weights (Steps 2–7) when frontal leg bow exceeds thresholds.
9. **Neck–Head Union** — Optional neck taper, 4-ring skull extension (`27 mm`), and optional shape-key-synchronized `Head` skirt tuck.
10. **Textures: Multi-Material CIE Lab Skin Match + Lateral Seam Repair** — Blush-rejected CIE Lab across all exposed skin materials + grazing-angle flank seam repair (`repairSideSeams: true`) + micro-grain + UV margin dilation.
11. **Floor Alignment (`minZ = 0.00000 m`) & Optional Canonical Height Scale** — Synchronously scales Armature, `Body`, `Hair`, `Head` (all shape keys), helpers, and VRM 1.0 colliders.
12. **Elastic Breast/Glute SpringBones + Cleavage Bridge** — Ellipsoidal `C²` painting (with ribcage wall contouring for full-volume plateaus), `2`-pass rim smoothing, automatic linear `Breast_R ↔ Breast_L` bridge coupling for floating center straps, final `2 mm` seam lock, and VRM 1.0 SpringBone registration.
13. **5-Gate Validation** — Strict 40-check bleed audit (`audit_weights.py --strict`), interactive WebGL heatmap inspection, 8-pose studio renders + Unlit flank check (`validate`), and headless `@pixiv/three-vrm` physics verification (`sim_springs.mjs`).

---

## Kit Contents

- **`cleanup.py`** — One command: recipe, Blender steps, choice, summary and pictures.
- **`scripts/recipe/`** — The measured recipe. `recipe.py in.vrm out.vrm` runs it alone (`--batch` for folders); `audit.py avatar.vrm` only measures.
- **`scripts/review.mjs`** — Pictures of several avatars in the same poses: `node scripts/review.mjs a.vrm,b.vrm sit,squat --zone hips`.
- **`AGENTS.md`** — Instructions for an AI agent: run, look, find the cause, fix, ask.

- **`scripts/vrm_cleanup.py`** — Parameterized Blender 5.x CLI engine supporting **both standalone `.vrm` files and `.blend` / Charakuru working blends** (`inspect`, `apply`, `convert`, `validate`). Auto-resolves humanoid bones from VRM 1.0 metadata or common Blender/VRoid/Mixamo naming.
- **`scripts/audit_weights.py`** — Full-body bone bleed & VRM compliance auditor (**40 checks**: `≤4` influences, normalization, anatomical out-of-zone bleed including `hips_on_upper_thigh` and `Breast/Glute` purity) with optional weight heatmap rendering.
- **`scripts/sim_springs.mjs`** — Headless `@pixiv/three-vrm` SpringBone physics simulator that measures static droop (`mm`), walk bounce (`mm`), jog/jump deflection (`°` / `mm`), and elastic settle trace (plus `--sweep` parameter tuner).
- **`examples/default_config.json`** — Calibrated default parameters (every stage individually toggleable).
- **`GUIDE_ES.md`** — In-depth sequential Spanish step-by-step production runbook.

---

## Requirements

- **Python 3.10+** with NumPy, SciPy and Pillow (`pip install -r requirements.txt`).
- **Blender 5.2+** (tested on Blender 5.3.0) with the official **VRM Add-on for Blender** installed and enabled.
  - **Important:** Do **not** pass `--factory-startup` when invoking `vrm_cleanup.py`, or Blender will disable the VRM Add-on (`vrm_addon_extension`).
- **Node.js 20+** (for `sim_springs.mjs`; run `npm install` once or pass `--vendor-dir`).

---

## Using the Tools One by One

### 1. Inspect an Avatar (Auto-Detect Landmarks & Defaults)

Works directly on a `.vrm` or a `.blend` (never modifies the input file):

```bash
blender -b --disable-autoexec --python-exit-code 1 \
  --python scripts/vrm_cleanup.py -- inspect \
  --input path/to/avatar.vrm \
  --out-json out/inspect.json
```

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

### 3. Run Full-Body 40-Check Weight Bleed Audit + Heatmaps

```bash
blender -b --disable-autoexec --python-exit-code 1 \
  --python scripts/audit_weights.py -- \
  --input out/avatar_clean.blend \
  --out-json out/audit.json \
  --heatmaps out/heatmaps \
  --strict
```

`--strict` exits non-zero if any critical bleed (`shoulder` in bust, `upper_leg` crossing midline, `hips_on_upper_thigh`, `over4 > 0`, `badNorm > 0`) is detected.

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

## Calibrated Elastic SpringBone Baselines (`@pixiv/three-vrm`)

| Profile / Chain | Parent | Anchor Lever | Peak / Plateau | `stiffness` | `dragForce` | `gravityPower` | `hitRadius` | Verified Behavior |
|---|---|---|---|---|---|---|---|---|
| **Standard — `Breast_L/R`** | `upperChest` | `~92 mm` | `0.90` / `0.24` | `1.25` | `0.14` | `0.07` | `0.024` | Crisp 3–4 elastic bounces (`~29°` jog), `< 5 mm` droop |
| **Full-Volume — `Breast_L/R`** | `upperChest` | `~125 mm` | `0.96` / `0.50` | `0.82` | `0.095` | `0.085` | `0.024` | Full-mass bounce (`25 mm` walk / `61 mm, 33.8°` jog), ribcage-contoured |
| **Standard — `Glute_L/R`** | `hips` | `~105–110 mm` | `0.86` / `0.24` | `1.55` | `0.16` | `0.06` | `0.024` | Noticeable athletic bounce (`~24°` jog), `< 4.5 mm` droop |

---

## Safety Guarantees

- **Immutable input:** never overwrites your source `.vrm` or `.blend`.
- **Head topology & morph target lock:** asserts exact `Head` vertex count and shape-key count before and after processing; UV-split welding runs strictly on the non-shape-key `Body` mesh.
- **VRM 1.0 compliance:** strict top-4 vertex weight clamp, exact `1.0` normalization, `minZ = 0.00000 m` floor alignment, and synchronized VRM 1.0 collider scaling whenever `heightScale` is enabled.

---

## License

MIT — see [`LICENSE`](LICENSE).

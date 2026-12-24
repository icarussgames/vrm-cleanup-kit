# Instructions for AI agents

Goal: "apply the cleanup to X.vrm". Answer in the user's language. Follow the steps in order.

## 1. Run

```sh
pip install -r requirements.txt
npm install
python cleanup.py X.vrm --blender PATH
```

- Without Blender or its VRM add-on: `--no-blender`. Say that seams, skin tone and new springs are then not covered.
- If the Blender steps will run, **ask** first whether breasts and glutes should bounce. For armour: `--rigid breasts glutes`.
- `STOP:` means that the tool refuses. Read the reason. Do not force it.

Read `out/X/SUMMARY.md`. It says which file is recommended and what to check.

## 2. Look

Open the four pictures. Rows: original, `recipe`, `blender+recipe`. **The numbers are not enough**; they have approved results that looked wrong.

- Sitting, from the side and behind: strips off the skin, dark inside showing, spikes in the crotch, bent plates.
- Silhouette: swollen thighs, thin knees.
- Armpits, straps, shoulder pads, collar, nape.
- Texture seams: `node scripts/review.mjs a.vrm,b.vrm stand --zone face --unlit --out face.png`.

If the other file looks better than the recommended one, say so and use it. Springs have to be watched moving, in a viewer; `node scripts/sim_springs.mjs --vrm FILE` gives numbers.

## 3. Find the cause before changing anything

1. The original has it too: it comes from the mesh.
2. It shows at rest: mesh, texture or normals, not weights.
3. Only `blender+recipe` has it: a Blender step. Turn steps off one at a time with `--config`.
4. Only `recipe` has it: see in `SUMMARY.md` what was chosen for that zone.

## 4. Fix, one change at a time

| Problem | Try |
| --- | --- |
| Throat comes out through a high collar | `--tuck-throat` |
| Dark notch at the top of a high collar | `--config` with `{"neck": {"extEnabled": false}}` |
| Ugly crease when sitting, continuous skin or leggings | `--elastic-hips`, then look from behind: it often leaves a spike |
| Skin or lining comes through the clothes | Use the other route; the recipe checks this only for joints and hips |
| Large hole, stain, crossed hair in one avatar | A repeatable script for that avatar, not a change in the recipe |

Changing the recipe itself: try several avatars with different outfits, and look at all of them.

## 5. Deliver

Show the pictures. Say what got better, what did not and what is left. **Ask** for approval, then copy the chosen file as a new version. Never overwrite the input or an earlier version.

The user decides: bounce, proportions, height, `--hip-pivot-mm` in `recipe.py` (it changes the skeleton), and the name, author and licence in the VRM data.

# Changelog

## 3.0.0

- `cleanup.py`: one command that compares the recipe alone with the Blender steps plus the recipe.
- `scripts/recipe/`: measured recipe, no Blender needed. Works with any bone and mesh names (VRM 1.0).
- `scripts/review.mjs`: before/after pictures in the same poses.
- `vrm_cleanup.py convert`: import and export only, for meshes bound in another pose.
- `AGENTS.md`: instructions for AI agents.
- **Changed:** `crotch.enabled` is `false` by default.
- Fixed: `vrm_cleanup.py` crashed with NumPy 2 when no mesh was called "Body".

## 2.3

- Hip crease refinement and lateral seam repair.

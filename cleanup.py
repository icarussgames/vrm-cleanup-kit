"""One command for the whole cleanup. AGENTS.md says what to do with its result.

    python cleanup.py avatar.vrm                 Blender steps, measured recipe, comparison pictures
    python cleanup.py avatar.vrm --no-blender    measured recipe only

Two routes compete: the recipe on the file as it is, and the recipe after the Blender steps.
An avatar that already bends well gets worse with the Blender steps, so the one that stretches less is
recommended (the Blender steps have to halve the defects). Everything goes to out/<name>/; the input is never changed.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts" / "recipe"))
PICTURES = (
    ("1_sit", "sit", "hips", "torn strips, dark inside showing, spikes in the crotch"),
    ("2_squat", "squat", "full", "silhouette, loose parts"),
    ("3_arms_forward", "armsForward", "chest", "armpits, straps, shoulder pads"),
    ("4_head_turn", "headTurn", "face", "collar, neck seam, hairline"),
)


def stop(text):
    print("STOP:", text)
    raise SystemExit(2)


def find_blender(given):
    for c in (given, os.environ.get("BLENDER"), shutil.which("blender")):
        if c:
            if not (Path(c).is_file() or shutil.which(c)):
                stop(f"Blender not found at {c}")
            return c
    stop("Blender not found: pass --blender PATH, set BLENDER, or use --no-blender")


def in_blender(blender, out, folder, *args):
    r = subprocess.run([blender, "-b", "--disable-autoexec", "--python-exit-code", "1", "--python", str(ROOT / "scripts" / "vrm_cleanup.py"),
                        "--", *map(str, args), "--out-vrm", str(out)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = folder / f"{out.stem}.log"
    log.write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode or not out.is_file():
        stop(f"Blender failed, see {log}")


def total(rep):
    return sum(sum(rep["after"][k].values()) for k in ("stretchedEdges", "layersCrossed"))


def picture(folder, files, name, pose, zone):
    cmd = ["node", str(ROOT / "scripts" / "review.mjs"), ",".join(map(str, files)), pose, "--zone", zone, "--out", str(folder / f"{name}.png")]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
        return None if r.returncode == 0 else (r.stderr.strip().splitlines() or ["error"])[0]
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)


def summary(src, reps, best, pics):
    first = next(iter(reps.values()))["before"]  # "recipe" comes first and starts from the original
    known = "recipe" in reps
    head = ["Pose"] + (["Original"] if known else []) + [f"{k}" for k in reps]
    lines = [f"# {src.stem}", "", f"Recommended: **`{best}.vrm`**", "", "Edges stretched more than 3x + places where one layer comes through another:", "",
             "| " + " | ".join(head) + " |", "| --- |" + " ---: |" * (len(head) - 1)]
    for p in first["stretchedEdges"]:
        row = [(v["stretchedEdges"][p], v["layersCrossed"][p]) for v in ([first] if known else []) + [r["after"] for r in reps.values()]]
        if any(map(any, row)):
            lines.append(f"| {p} | " + " | ".join(f"{a} + {b}" for a, b in row) + " |")
    rep = reps[best]
    parts = {"hips": rep["hips"], "collar": rep["neck"], "bust": rep["bust"], **{k: v for k, v in rep["joints"].items() if isinstance(v, dict)}}
    if best == "recipe" and len(reps) > 1:
        lines += ["", "`blender+recipe.vrm` also welds seams, matches the skin tone and adds breast and glute springs. If you need that, compare it in the pictures first."]
    lines += ["", "## What the recipe chose", ""] + [f"- {k}: `{v['chosen']}`" + (f" ({v['reason']})" if v.get("reason") else "") for k, v in parts.items()]
    lines += ["", "## To check", ""] + [f"- [ ] {t}" for t in rep["checkByHand"]]
    if rep["worse"]:
        lines.append(f"- [ ] Got worse: {', '.join(rep['worse'])}")
    for (name, pose, _, look), err in pics:
        lines.append(f"- [ ] `{name}.png`: {look}" if err is None else f"- [ ] No picture of **{pose}** ({err}). Look at it in a viewer: {look}")
    return "\n".join(lines + [""])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("avatar", help=".vrm (VRM 1.0)")
    ap.add_argument("--out", help="output folder (default: out/<name>)")
    ap.add_argument("--no-blender", action="store_true", help="measured recipe only")
    ap.add_argument("--blender", help="path to Blender 5.x with the VRM add-on")
    ap.add_argument("--config", help="JSON for the Blender steps (see examples/default_config.json)")
    ap.add_argument("--rigid", nargs="+", default=[], choices=("breasts", "glutes"), help="no bounce there (armour)")
    ap.add_argument("--force", action="store_true", help="run the Blender steps on an avatar that already went through them")
    ap.add_argument("--body-only", action="store_true", help="go on although clothes are separate meshes (they are not changed)")
    ap.add_argument("--elastic-hips", action="store_true", help="only if someone will look at the result sitting, from behind")
    ap.add_argument("--tuck-throat", action="store_true", help="the throat comes out through a high collar: put it behind")
    ap.add_argument("--keep-png", action="store_true", help="do not turn PNG colour textures into JPEG")
    ap.add_argument("--no-pictures", action="store_true")
    a = ap.parse_args()
    try:
        import numpy  # noqa: F401
        import scipy  # noqa: F401
        import PIL  # noqa: F401
    except ImportError as e:
        stop(f"{e.name} is missing: pip install -r requirements.txt")
    import glb
    import recipe
    src = Path(a.avatar).resolve()
    if not src.is_file() or src.suffix.lower() != ".vrm":
        stop(f"{a.avatar} is not a .vrm file")
    folder = Path(a.out).resolve() if a.out else ROOT / "out" / src.stem
    if folder == src.parent:
        stop("choose an output folder that does not hold the input")
    folder.mkdir(parents=True, exist_ok=True)

    options = dict(elastic_hips=a.elastic_hips, jpeg=not a.keep_png, tuck_throat=a.tuck_throat, body_only=a.body_only)
    reps, why = {}, None

    def measured(name, path):
        nonlocal why
        try:
            reps[name] = recipe.run(path, folder / f"{name}.vrm", **options)
            print(recipe.summary(name, reps[name]))
        except glb.avatar.Unsupported as e:
            why = str(e)
            print(f"{name}: cannot be used: {why}")
    print("Measured recipe...")
    measured("recipe", src)
    if not a.no_blender:
        blender = find_blender(a.blender)
        if not reps:  # often only a mesh bound in another pose, which Blender solves by itself
            print("Converting it in Blender...")
            in_blender(blender, folder / "converted.vrm", folder, "convert", "--input", src)
            measured("recipe", folder / "converted.vrm")
        config = json.loads(Path(a.config).read_text(encoding="utf-8-sig")) if a.config else {}
        for part in a.rigid:
            config.setdefault("springs", {}).setdefault(part, {})["enabled"] = False
        names = {n.get("name") for n in glb.read_json(src).get("nodes", [])}
        if {"Breast_L", "Glute_L"} & names and not a.force:
            print("Blender steps skipped: this avatar already went through them, and repeating them makes it worse (--force to do it anyway).")
        else:
            print("Blender steps...")
            path = folder / "blender_config.json"
            path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            in_blender(blender, folder / "blender_step.vrm", folder,
                       "apply", "--input", src, "--config", path, "--report", folder / "blender_report.json")
            measured("blender+recipe", folder / "blender_step.vrm")
    if not reps:
        stop(f"unsupported avatar: {why}")
    best = next(iter(reps))
    # The Blender steps repaint most weights, and the damage they can do is not all measured: they have to win clearly
    if "blender+recipe" in reps and total(reps["blender+recipe"]) <= 0.5 * total(reps[best]):
        best = "blender+recipe"
    (folder / "report.json").write_text(json.dumps({"recommended": best, **reps}, indent=2), encoding="utf-8")
    pics = []
    if not a.no_pictures:
        print("Pictures...")
        files = [src, *(folder / f"{k}.vrm" for k in reps)]
        pics = [(p, picture(folder, files, *p[:3])) for p in PICTURES]
    text = summary(src, reps, best, pics)
    (folder / "SUMMARY.md").write_text(text, encoding="utf-8")
    print(f"\n{text}\nFolder: {folder}")


if __name__ == "__main__":
    main()

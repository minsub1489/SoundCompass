"""Collect more training clips from Hugging Face datasets and GitHub-linked releases.

  .venv/Scripts/python collect_hf.py fsd50k | epidemic | sonniss | urbansound | gunshots | pubg | all

Parquet datasets are read remotely (HfFileSystem range reads): the label/text column first, then only the
row groups that hold wanted rows. Datasets with large row groups (Epidemic, Sonniss, UrbanSound8K) get a
download budget and the files with the most wanted rows are fetched first.
Each source writes train_sfx/<source>/ and train_sfx/<source>_rows.json (id, cls, source, file, title, url,
license, fs_src = Freesound id when the clip comes from Freesound, used to keep test clips out).
PUBG (BGG, in-game gunshots with direction/distance) goes to real_game/pubg_bgg/: a real-game test set,
not training data.
"""
import argparse
import csv
import json
import random
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "train_sfx"
sys.path.insert(0, str(HERE))
from adapters._common import AUDIOSET_MAP, CLASSES  # noqa: E402
from collect_sfx import test_ids  # noqa: E402

# Title keywords for text-described SFX libraries. A clip that matches more than one class is dropped,
# except the parent/child pairs in PRECEDENCE.
KEYWORDS = {
    "Gunshot": r"gun ?shot|gunfire|gun fire|machine ?gun|rifle (shot|fire)|pistol (shot|fire)|shotgun (shot|blast|fire)|sniper (shot|fire)|single shot|burst fire|\bshots? fired",
    "Explosion": r"explo(sion|de|ding)|\bbomb\b|detonat|grenade (blast|explo)|\bblast\b|\bkaboom",
    "Footstep": r"foot ?steps?|\bwalk(ing)? on|\bsteps on|\brunning on|\bjogging",
    "Reload": r"reload|magazine|\bmag (in|out|insert|release)|cock(ing)? (the )?(gun|rifle|pistol|hammer)|bolt action|slide (rack|back|release)|chamber(ing)?\b|pump action",
    "Vehicle": r"\bcar (pass|by|engine|drive|start|idle|rev)|vehicle|\btruck\b|motor ?(cycle|bike)|helicopter|\btank (engine|drive|move)|\bjeep\b|\bengine (idle|rev|start|run)|pass ?by",
    "Voice": r"\bspeech\b|talking|conversation|\bvoice\b|\bshout|\byell|dialog(ue)?\b|\bspeaking",
    "GlassBreak": r"glass (break|smash|shatter|crash|impact)|window (break|smash|shatter)|bottle (break|smash|shatter)|shatter",
    "Door": r"\bdoors?\b(?!bell)",
    "Dog": r"\bdogs?\b|\bbark(ing)?\b|\bgrowl",
    "Whoosh": r"\bwhoosh|\bswoosh|\bswish|\bthrow(n|ing)?\b|\bwhip",
    "MetalHit": r"canister|\bclank|\bclang|metal(lic)? (hit|impact|bounce|drop|clink)|\bcan (bounce|drop|hit)|grenade (bounce|pin)|pin pull|\bclink",
    "Hiss": r"\bhiss|smoke grenade|\bspray\b|\bsteam\b|gas (leak|release)",
    "Impact": r"\bimpact|\bthud|\bthump|\bpunch|body (fall|drop|hit)|\bhammer(ing)?\b|\bknock|\bdrag(ging)?\b|\bscrap(e|es|ing)\b|furniture (move|drag)|chair (drag|scrape|move)",
    "Alarm": r"\balarm\b|\bsiren|\bbuzzer|klaxon|\bbeep(ing|s)?\b",
    "Fire": r"(?<!gun )(?<!gun)\bfire\b(?! (alarm|truck|engine|extinguisher|arm))|\bflames?\b|burning|crackl|molotov|\btorch\b|fireball",
    "Item": r"zipper|\bzip\b|velcro|bandage|cloth (rip|tear)|fabric (rip|tear)|rummag|backpack|\bbag (open|close|zip)|\bpills?\b|medkit|first aid|syringe|tape (rip|tear)",
}
KEY_RE = {c: re.compile(p, re.I) for c, p in KEYWORDS.items()}
PRECEDENCE = [({"Gunshot", "Explosion"}, "Gunshot"), ({"Door", "Impact"}, "Door"), ({"Alarm", "Vehicle"}, "Alarm"),
              ({"GlassBreak", "Impact"}, "GlassBreak"), ({"Reload", "Gunshot"}, "Reload"), ({"Fire", "Whoosh"}, "Fire"),
              ({"MetalHit", "Impact"}, "MetalHit")]


def resolve(classes):
    classes = set(classes)
    if len(classes) == 1:
        return next(iter(classes))
    for pair, winner in PRECEDENCE:
        if classes == pair:
            return winner
    return None


def classify_text(text):
    return resolve(c for c, r in KEY_RE.items() if r.search(text))


def hf_fs():
    from huggingface_hub import HfFileSystem

    return HfFileSystem()


def save_rows(source, rows):
    (OUT / f"{source}_rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {c: sum(r["cls"] == c for r in rows) for c in CLASSES}
    print(f"{source}: {len(rows)} clips", {c: n for c, n in counts.items() if n})


def write_audio(dest, stem, audio, ext=".wav"):
    """audio is the HF Audio struct {"bytes", "path"} or, in some parquet exports, the raw file bytes."""
    if isinstance(audio, dict):
        ext = Path(audio.get("path") or f"x{ext}").suffix or ext
        audio = audio["bytes"]
    p = dest / f"{stem}{ext}"
    p.write_bytes(audio)
    return p


def budget_fetch(source, repo, text_col, classify, per_class, budget_gb, url_of, extra_cols=(), seed=0):
    """Pick rows by `classify(row) -> class|None` from the text columns of every parquet file, then download the
    audio of the files richest in wanted rows until per-class caps or the byte budget is reached."""
    import pyarrow.parquet as pq

    fs = hf_fs()
    dest = OUT / source
    dest.mkdir(parents=True, exist_ok=True)
    files = sorted(fs.glob(f"datasets/{repo}/**/*.parquet"))
    plan = []  # (file, row_group, [(row_index, cls, meta)], bytes)
    for k, fp in enumerate(files):
        f = pq.ParquetFile(fs.open(fp))
        cols = [text_col, *extra_cols]
        for g in range(f.metadata.num_row_groups):
            t = f.read_row_group(g, columns=cols).to_pylist()
            wanted = [(i, classify(r), r) for i, r in enumerate(t)]
            wanted = [w for w in wanted if w[1]]
            if wanted:
                rg = f.metadata.row_group(g)
                nbytes = sum(rg.column(c).total_compressed_size for c in range(rg.num_columns))
                plan.append((fp, g, wanted, nbytes))
        if (k + 1) % 50 == 0:
            print(f"  scanned {k + 1}/{len(files)} files", flush=True)
    random.Random(seed).shuffle(plan)
    plan.sort(key=lambda p: -len(p[2]) / max(p[3], 1))  # most wanted rows per byte first
    have = {c: 0 for c in CLASSES}
    rows, spent = [], 0
    for fp, g, wanted, nbytes in plan:
        useful = [w for w in wanted if have[w[1]] < per_class.get(w[1], per_class.get("*", 0))]
        if not useful:
            continue
        if spent + nbytes > budget_gb * 1e9:
            continue
        audio = pq.ParquetFile(fs.open(fp)).read_row_group(g, columns=["audio"]).column("audio").to_pylist()
        spent += nbytes
        for i, cls, meta in useful:
            if have[cls] >= per_class.get(cls, per_class.get("*", 0)):
                continue
            stem = f"{Path(fp).stem[-24:]}_{g}_{i}"
            p = write_audio(dest, re.sub(r"[^\w-]", "_", stem), audio[i])
            rows.append(dict(id=f"{source}:{p.stem}", cls=cls, source=source, file=f"{source}/{p.name}",
                             title=str(meta.get(text_col))[:200], url=url_of(meta), license="see dataset card",
                             fs_src=str(meta["fsID"]) if "fsID" in meta else None))
            have[cls] += 1
    print(f"  downloaded {spent / 1e9:.2f} GB of row groups")
    save_rows(source, rows)


def cmd_epidemic(a):
    budget_fetch("epidemic", "CLAPv2/epidemic_sound_effects", "text",
                 lambda r: classify_text(r["text"].split(" the sounds of")[0] + " " + r["text"]),
                 {"*": 150}, a.budget or 2.5, lambda m: "https://huggingface.co/datasets/CLAPv2/epidemic_sound_effects")


def cmd_sonniss(a):
    budget_fetch("sonniss", "CLAPv2/sonniss_game_effects", "text", lambda r: classify_text(r["text"]),
                 {"*": 80}, a.budget or 3.0, lambda m: "https://huggingface.co/datasets/CLAPv2/sonniss_game_effects")


US8K = {"gun_shot": "Gunshot", "dog_bark": "Dog", "siren": "Alarm", "car_horn": "Vehicle", "engine_idling": "Vehicle"}


def cmd_urbansound(a):
    skip = test_ids()
    budget_fetch("urbansound", "danavery/urbansound8K", "class",
                 lambda r: US8K.get(r["class"]) if str(r["fsID"]) not in skip else None,
                 {"Gunshot": 374, "Dog": 150, "Alarm": 150, "Vehicle": 150}, a.budget or 2.0,
                 lambda m: f"https://freesound.org/s/{m['fsID']}/", extra_cols=("fsID",))


def fsd_label_map():
    """AudioSet display names in AUDIOSET_MAP -> FSD50K vocabulary spelling ("Walk, footsteps" -> Walk_and_footsteps)."""
    return {n.replace(", ", "_and_").replace(" ", "_"): c for c, names in AUDIOSET_MAP.items() for n in names}


def cmd_fsd50k(a):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    skip = test_ids()
    lmap = fsd_label_map()
    want = {}
    for split in ("dev", "eval"):
        with open(hf_hub_download("philgzl/fsd50k", f"ground_truth/{split}.csv", repo_type="dataset"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["fname"] in skip:
                    continue
                cls = resolve({lmap[l] for l in r["labels"].split(",") if l in lmap})
                if cls:
                    want[f"{split}_audio/{r['fname']}"] = (cls, r["labels"])
    rng = random.Random(0)
    by_cls = {}
    for k, (cls, _) in want.items():
        by_cls.setdefault(cls, []).append(k)
    keep = set()
    for cls, ks in by_cls.items():
        rng.shuffle(ks)
        keep |= set(ks[: a.per_class])
    from huggingface_hub import snapshot_download

    local = Path(snapshot_download("philgzl/fsd50k", repo_type="dataset", allow_patterns=["data/*.parquet"],
                                   local_dir=str(OUT / "_hf_fsd50k")))  # 3 GB; read locally, deleted afterwards
    dest = OUT / "fsd50k"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, fp in enumerate(sorted((local / "data").glob("*.parquet"))):
        f = pq.ParquetFile(fp)
        names = f.read(columns=["name"]).column("name").to_pylist()  # e.g. "dev_audio/10000_0.ogg"
        for g, name in enumerate(names):
            folder, base = name.split("/")
            fname, seg = base.rsplit(".", 1)[0].split("_")
            key = f"{folder}/{fname}"
            if seg != "0" or key not in keep:  # long clips are split into segments; keep the first one
                continue
            audio = f.read_row_group(g, columns=["audio"]).column("audio").to_pylist()[0]
            p = write_audio(dest, f"{folder.split('_')[0]}_{fname}", audio, ext=".ogg")
            cls, labels = want[key]
            rows.append(dict(id=f"fsd50k:{p.stem}", cls=cls, source="fsd50k", file=f"fsd50k/{p.name}", title=labels,
                             url=f"https://freesound.org/s/{fname}/", license="FSD50K (CC per clip)", fs_src=fname))
        print(f"  {k + 1}/48 parquet files, {len(rows)} clips", flush=True)
    save_rows("fsd50k", rows)


def cmd_gunshots(a):
    from huggingface_hub import HfApi, hf_hub_download

    files = [f for f in HfApi().list_repo_files("nicjia371/gunshots", repo_type="dataset") if f.startswith("gunshot/")]
    random.Random(0).shuffle(files)
    dest = OUT / "gunshots"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in files[: a.per_class]:
        p = Path(hf_hub_download("nicjia371/gunshots", f, repo_type="dataset", local_dir=str(dest / "_hf")))
        rows.append(dict(id=f"gunshots:{p.stem}", cls="Gunshot", source="gunshots", file=f"gunshots/_hf/{f}",
                         title=f, url="https://huggingface.co/datasets/nicjia371/gunshots", license="see dataset card", fs_src=None))
    save_rows("gunshots", rows)


def cmd_pubg(a):
    import gdown

    dest = HERE / "real_game" / "pubg_bgg"
    dest.mkdir(parents=True, exist_ok=True)
    z = dest / "gun_sound_v2.zip"
    if not z.exists():  # link from the official README of github.com/junwoopark92/PUBG-Gun-Sound-Dataset
        gdown.download(id="1TIEgt1KEJtcK5zDhnuHvtK1nisv-C1fj", output=str(z), quiet=False)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(dest)
    n = len(list(dest.rglob("*.mp3")))
    print(f"PUBG BGG: {n} mp3 files in {dest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["fsd50k", "epidemic", "sonniss", "urbansound", "gunshots", "pubg", "all"])
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--budget", type=float, default=None, help="GB of parquet row groups to fetch (budgeted sources)")
    a = ap.parse_args()
    fns = {"fsd50k": cmd_fsd50k, "epidemic": cmd_epidemic, "sonniss": cmd_sonniss, "urbansound": cmd_urbansound,
           "gunshots": lambda a: cmd_gunshots(argparse.Namespace(per_class=300)), "pubg": cmd_pubg}
    for name in (fns if a.source == "all" else [a.source]):
        print(f"=== {name}", flush=True)
        fns[name](a)


if __name__ == "__main__":
    main()

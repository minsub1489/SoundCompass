"""Collect training clips per class: Freesound CC0 search (HQ mp3 previews) + ESC-50 (GitHub).

  .venv/Scripts/python collect_sfx.py freesound [--per-class 120]
  .venv/Scripts/python collect_sfx.py esc50
  .venv/Scripts/python collect_sfx.py manifest           # merge, drop test overlaps, split train/val

Clips used by the evaluation set (HaloOverlay/training/SoundTestSetup credits + extra_sfx) are excluded by Freesound id,
so training never sees a test source. Output: train_sfx/{freesound,esc50}/ and train_sfx/manifest.csv
(one row per clip: id, class, source, file, duration, query, author, url, license, split).
"""
import argparse
import csv
import html
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "train_sfx"
UA = {"User-Agent": "Mozilla/5.0"}  # generic client name, as the existing fs_search.py does

QUERIES = {
    "Gunshot": ["gunshot", "pistol shot", "rifle shot", "shotgun blast", "machine gun burst", "gun fire single shot"],
    "Explosion": ["explosion", "grenade explosion", "bomb blast", "distant explosion", "explosion debris"],
    "Footstep": ["footsteps concrete", "footstep wood", "footsteps gravel", "boots walking", "running footsteps", "footsteps grass"],
    "Reload": ["gun reload", "magazine reload", "pistol slide", "rifle bolt action", "shotgun pump", "gun cocking"],
    "Vehicle": ["car pass by", "car engine", "truck pass by", "motorcycle pass", "helicopter flyby", "tank engine"],
    "Voice": ["man talking", "woman talking", "shouting", "conversation", "male voice", "radio voice"],
    "GlassBreak": ["glass break", "window smash", "bottle break", "glass shatter"],
    "Door": ["door open", "door close", "door creak", "door slam", "metal door"],
    "Dog": ["dog bark", "dog growl", "dog barking"],
    "Whoosh": ["whoosh throw", "object thrown", "swoosh", "whoosh", "swish"],
    "MetalHit": ["grenade pin", "metal can bounce", "metal clang", "metal hit", "can drop", "grenade bounce"],
    "Hiss": ["smoke grenade", "spray hiss", "steam hiss", "gas hiss", "air hiss"],
    "Impact": ["thud", "body fall", "punch impact", "wood impact", "hammering", "knock",
               "furniture drag", "chair scrape", "metal scrape", "drag", "scrape concrete"],
    "Alarm": ["alarm", "siren", "alarm bell", "beeping alarm", "buzzer"],
    "Fire": ["fire crackling", "fire burning", "molotov", "torch fire", "fire whoosh"],
    "Item": ["zipper", "bandage", "cloth rip", "velcro", "pill bottle", "backpack rummage"],
}
QUERY_CLASS = {q: c for c, qs in QUERIES.items() for q in qs}
OLD_CLASSES = {"Throwable"}  # split by sound on 2026-11-26 into Whoosh/MetalHit/Hiss
MERGED = {"Thud": "Impact", "Scrape": "Impact"}  # the Impact split (Thud/Scrape) was reverted
SKIP_TITLE = re.compile(r"music|song|melody|remix|\bbeat\b|loop kit|drum", re.I)

# ESC-50 category -> our class (ambiguous ones such as door_wood_knock, fireworks are left out)
ESC50_MAP = {"dog": "Dog", "footsteps": "Footstep", "glass_breaking": "GlassBreak", "siren": "Alarm",
             "clock_alarm": "Alarm", "crackling_fire": "Fire", "engine": "Vehicle", "helicopter": "Vehicle",
             "car_horn": "Vehicle", "train": "Vehicle", "airplane": "Vehicle", "door_wood_creaks": "Door",
             "laughing": "Voice"}
ESC50_ZIP = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
# ESC-50 categories used as training backgrounds (never as events), so training never reuses test backgrounds
ESC50_BG = {"ambience": ["rain", "wind", "sea_waves", "thunderstorm", "crickets", "chirping_birds", "water_drops"],
            "interferer": ["vacuum_cleaner", "chainsaw", "hand_saw", "washing_machine", "keyboard_typing"]}


def get(url, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def test_ids():
    ids = set()
    for p in (HERE / "SoundTestSetup/credits_freesound.json", HERE / "extra_sfx/credits_freesound.json"):
        ids |= set(json.loads(p.read_text(encoding="utf-8")))
    return ids


def pubg_eval_clip(file):
    """True for a clip that is one of the PUBG-BGG evaluation recordings (real_game/pubg_bgg): the HF gunshot set
    repackages BGG as <gun>_<n>_<bgg stem>, e.g. daewoo-k2_009_k2_0m_center_0540 = k2_0m_center_0540.mp3."""
    if not hasattr(pubg_eval_clip, "names"):
        lab = HERE / "real_game/pubg_bgg/labels.csv"
        pubg_eval_clip.names = {Path(r["file"]).stem for r in csv.DictReader(open(lab, encoding="utf-8"))} if lab.exists() else set()
    m = re.search(r"_\d+_([a-z0-9]+_\d+m_[a-z]+_\d+)$", Path(file).stem)
    return bool(m and m.group(1) in pubg_eval_clip.names)


def search(q, page):
    url = "https://freesound.org/search/?" + urllib.parse.urlencode(
        {"q": q, "f": 'license:"Creative Commons 0"', "s": "Downloads", "g": "1", "page": page})
    t = get(url, 30).decode("utf-8", "ignore")
    out = []
    for sid, body in re.findall(r'data-sound-id="(\d+)"(.*?)(?=data-sound-id="|\Z)', t, re.S):
        mp3 = re.search(r'data-mp3="([^"]+)"', body)
        title = re.search(r'data-title="([^"]*)"', body)
        dur = re.search(r'data-duration="([^"]*)"', body)
        user = re.search(r'/people/([^/]+)/sounds/%s/' % sid, t)
        if mp3 and dur:
            out.append(dict(id=sid, mp3=mp3.group(1).replace("-lq.mp3", "-hq.mp3"),
                            title=html.unescape(title.group(1)) if title else "", duration=float(dur.group(1)),
                            author=urllib.parse.unquote(user.group(1)) if user else "?"))
    return out


def cmd_freesound(a):
    dest = OUT / "freesound"
    dest.mkdir(parents=True, exist_ok=True)
    meta_path = OUT / "freesound_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    skip = test_ids()
    for m in meta.values():  # clips collected under the old classes take the class of their search query
        if m["class"] in OLD_CLASSES or m["class"] in MERGED:
            m["class"] = QUERY_CLASS[m["cls_query"]]
    taken = {m["id"] for m in meta.values()}
    for cls, queries in QUERIES.items():
        have = sum(1 for m in meta.values() if m["class"] == cls)
        for q in queries:
            for page in range(1, a.pages + 1):
                if have >= a.per_class:
                    break
                try:
                    res = search(q, page)
                except Exception as e:  # keep going: one failed page only costs those results
                    print(f"  search failed {q!r} p{page}: {e}", file=sys.stderr)
                    continue
                time.sleep(a.delay)
                for r in res:
                    if have >= a.per_class:
                        break
                    if r["id"] in skip or r["id"] in taken or not (0.3 <= r["duration"] <= 30) or SKIP_TITLE.search(r["title"]):
                        continue
                    path = dest / f"{r['id']}.mp3"
                    if not path.exists():
                        try:
                            path.write_bytes(get(r["mp3"]))
                        except Exception as e:
                            print(f"  download failed {r['id']}: {e}", file=sys.stderr)
                            continue
                        time.sleep(a.delay)
                    meta[r["id"]] = dict(r, cls_query=q, **{"class": cls})
                    taken.add(r["id"])
                    have += 1
                meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{cls:<11} {have}", flush=True)


def cmd_esc50(a):
    dest = OUT / "esc50"
    dest.mkdir(parents=True, exist_ok=True)
    zpath = OUT / "ESC-50-master.zip"
    if not zpath.exists():
        print("downloading ESC-50 (~600 MB) ...", flush=True)
        zpath.write_bytes(get(ESC50_ZIP, 600))
    with zipfile.ZipFile(zpath) as z:
        rows = list(csv.DictReader(z.read("ESC-50-master/meta/esc50.csv").decode().splitlines()))
        keep = [r for r in rows if r["category"] in ESC50_MAP]
        for r in keep:
            p = dest / r["filename"]
            if not p.exists():
                p.write_bytes(z.read(f"ESC-50-master/audio/{r['filename']}"))
        bg = {}
        for kind, cats in ESC50_BG.items():
            (OUT / "esc50_bg" / kind).mkdir(parents=True, exist_ok=True)
            for r in rows:
                if r["category"] in cats:
                    p = OUT / "esc50_bg" / kind / r["filename"]
                    if not p.exists():
                        p.write_bytes(z.read(f"ESC-50-master/audio/{r['filename']}"))
                    bg.setdefault(kind, []).append(f"esc50_bg/{kind}/{r['filename']}")
    (OUT / "esc50_bg.json").write_text(json.dumps(bg, indent=1), encoding="utf-8")
    (OUT / "esc50_meta.json").write_text(json.dumps(keep, indent=1), encoding="utf-8")
    print(f"ESC-50: {len(keep)} clips in {len(ESC50_MAP)} categories")


def relabel(r):
    """Class of a manifest row under the current class list (old Throwable/Impact rows get a new class or None)."""
    if r["cls"] in MERGED:
        return MERGED[r["cls"]]
    if r["cls"] not in OLD_CLASSES:
        return r["cls"]
    if r["source"] == "freesound":
        return QUERY_CLASS.get(r.get("query"))
    import collect_hf

    if r["source"] == "fsd50k":  # title holds the FSD50K labels
        lmap = collect_hf.fsd_label_map()
        return collect_hf.resolve({lmap[l] for l in r["title"].split(",") if l in lmap})
    if r["source"] in ("epidemic", "sonniss"):
        return collect_hf.classify_text(r["title"])
    return None


TRUSTED = {"fsd50k", "esc50", "urbansound"}  # human-labelled datasets; the only sources the test split uses
SOURCE_ORDER = ["freesound", "fsd50k", "esc50", "urbansound", "epidemic", "sonniss", "gunshots"]


def cmd_manifest(a):
    import soundfile as sf

    skip = test_ids()
    rows = []
    if (OUT / "freesound_meta.json").exists():
        for sid, m in json.loads((OUT / "freesound_meta.json").read_text(encoding="utf-8")).items():
            rows.append(dict(id=f"fs{sid}", cls=m["class"], source="freesound", file=f"freesound/{sid}.mp3",
                             query=m["cls_query"], title=m["title"], author=m["author"], fs_src=sid,
                             url=f"https://freesound.org/people/{m['author']}/sounds/{sid}/", license="CC0 1.0"))
    if (OUT / "esc50_meta.json").exists():
        for r in json.loads((OUT / "esc50_meta.json").read_text(encoding="utf-8")):
            rows.append(dict(id=f"esc{r['filename'][:-4]}", cls=ESC50_MAP[r["category"]], source="esc50",
                             file=f"esc50/{r['filename']}", query=r["category"], title=r["category"], author="",
                             fs_src=r["src_file"], url=f"https://freesound.org/s/{r['src_file']}/", license="CC BY-NC (ESC-50)"))
    for f in sorted(OUT.glob("*_rows.json")):  # collect_hf.py sources
        rows += json.loads(f.read_text(encoding="utf-8"))
    for r in rows:
        r["cls"] = relabel(r)
    n_unsplit = sum(r["cls"] is None for r in rows)
    rows = [r for r in rows if r["cls"]]
    print(f"relabel: {n_unsplit} old Throwable clips had no unambiguous new class and were left out")
    n0 = len(rows)
    rows = [r for r in rows if not r.get("fs_src") or str(r["fs_src"]) not in skip]  # never train on a test source
    n_test = n0 - len(rows)
    # one Freesound recording can arrive through several datasets: keep it from the first source only
    owner = {}
    for r in sorted(rows, key=lambda r: SOURCE_ORDER.index(r["source"])):
        if r.get("fs_src"):
            owner.setdefault(str(r["fs_src"]), r["source"])
    rows = [r for r in rows if not r.get("fs_src") or owner[str(r["fs_src"])] == r["source"]]
    n_dup = n0 - n_test - len(rows)
    bad = []
    for r in rows:  # drop files that do not decode or are too short to hold an event
        try:
            r["duration"] = round(sf.info(str(OUT / r["file"])).duration, 3)
            if r["duration"] < 0.2:
                bad.append(r["id"])
        except Exception:
            bad.append(r["id"])
    rows = [r for r in rows if r["id"] not in bad]
    flags = OUT / "clap_flags.csv"  # clap_flags.py: rank of the own class among all classes (keyword sources)
    rank = {f["id"]: int(f["clap_rank"]) for f in csv.DictReader(open(flags, encoding="utf-8"))} if flags.exists() else {}
    # split by source recording: slices of one recording (ESC-50, UrbanSound8K) stay on one side
    rng = random.Random(a.seed)
    groups = {}
    for r in rows:
        groups.setdefault((r["cls"], str(r.get("fs_src") or r["id"])), []).append(r)
    by_cls = {}
    for (cls, _), g in sorted(groups.items()):
        by_cls.setdefault(cls, []).append(g)
    for cls, gs in by_cls.items():
        rng.shuffle(gs)
        # test: ~a.test of the recordings, only from human-labelled sources so test labels are clean
        trusted = [g for g in gs if all(r["source"] in TRUSTED for r in g)]
        n_hold = max(1, round(len(gs) * a.test))
        if len(trusted) < n_hold:  # e.g. MetalHit: no FSD50K label; use CLAP-confirmed keyword clips
            trusted += [g for g in gs if g not in trusted and all(0 < rank.get(r["id"], 99) <= 3 for r in g)]
            for g in trusted[:n_hold]:
                for r in g:
                    r["test_source"] = "clap-verified" if r["source"] not in TRUSTED else "trusted"
        held = {id(g) for g in trusted[:n_hold]}
        rest = [g for g in gs if id(g) not in held]
        n_val = max(1, round(len(rest) * a.val))
        for g in gs:
            for r in g:
                r["split"] = "test"
        for k, g in enumerate(rest):
            for r in g:
                r["split"] = "val" if k < n_val else "train"
    # clap_flags.py ranks keyword-selected clips; rank > 6 of 14 = audio clearly unlike its label -> not used
    n_drop = 0
    if rank:
        for r in rows:
            r["clap_rank"] = rank.get(r["id"], "")
            if rank.get(r["id"], 0) > a.clap_max_rank:
                r["split"] = "drop"
                n_drop += 1
    print(f"CLAP check: {n_drop} keyword-selected clips moved to split=drop (own class ranked below {a.clap_max_rank})")
    # after the split so every other clip keeps its side; these files are the PUBG test set itself
    n_pubg = 0
    for r in rows:
        if r["split"] != "drop" and pubg_eval_clip(r["file"]):
            r["split"] = "drop"
            n_pubg += 1
    print(f"PUBG check: {n_pubg} clips that are PUBG-BGG evaluation recordings moved to split=drop")
    cols = ["id", "cls", "split", "source", "file", "duration", "query", "title", "author", "url", "license", "fs_src",
            "clap_rank", "test_source"]
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["cls"], r["split"], r["id"])))
    print(f"manifest: {len(rows)} clips (dropped {n_test} test-set sources, {n_dup} cross-source duplicates, {len(bad)} unreadable/short)")
    srcs = sorted({r["source"] for r in rows}, key=SOURCE_ORDER.index)
    print(f"  {'class':<11}{'train':>6}{'val':>5}{'test':>5}  " + " ".join(f"{s[:8]:>8}" for s in srcs))
    for cls in sorted(by_cls):
        n = [r for r in rows if r["cls"] == cls]
        print(f"  {cls:<11}{sum(r['split'] == 'train' for r in n):6d}{sum(r['split'] == 'val' for r in n):5d}"
              f"{sum(r['split'] == 'test' for r in n):5d}  "
              + " ".join(f"{sum(r['source'] == s for r in n):8d}" for s in srcs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("freesound")
    p.add_argument("--per-class", type=int, default=120)
    p.add_argument("--pages", type=int, default=3)
    p.add_argument("--delay", type=float, default=0.5, help="seconds between requests (be polite to Freesound)")
    sub.add_parser("esc50")
    p = sub.add_parser("manifest")
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--clap-max-rank", type=int, default=6)
    p.add_argument("--test", type=float, default=0.15, help="share of recordings per class held out as test (trusted sources)")
    a = ap.parse_args()
    {"freesound": cmd_freesound, "esc50": cmd_esc50, "manifest": cmd_manifest}[a.cmd](a)


if __name__ == "__main__":
    main()

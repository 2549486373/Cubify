"""Download random freely licensed indoor photos from Wikimedia Commons for a qualitative CuTR demo.

One random photo per room type. Only real camera photos are kept: JPEG, EXIF camera model present (excludes
paintings and scans), long side >= 1200 px, aspect <= 2 (no panoramas). Writes the images, scaled to a
1280 px long side by Wikimedia's thumbnailer, plus credits.json: author, license, source page, and the EXIF
35 mm-equivalent focal length when present (used for the intrinsics).

  python -I repro/scripts/fetch_online_images.py data/online_images --seed 0
  # after viewing them: redraw unusable picks (outdoor shot, escalator, blurry scan), keeping the rest
  python -I repro/scripts/fetch_online_images.py data/online_images --seed 1 --redo 2 5 8
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = "cubify-repro-demo/0.1 (research reproduction; python urllib)"
ROOMS = ["living room", "kitchen", "bedroom", "office interior", "classroom", "dining room", "bathroom",
         "conference room", "hotel room", "study room desk"]


def get_json(params):
    url = API + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
        return json.load(r)


def strip_html(s):
    return re.sub(r"<[^>]+>", "", s or "").strip()


def candidates(query):
    d = get_json(dict(action="query", format="json", generator="search", gsrsearch=f"{query} filetype:bitmap",
                      gsrnamespace=6, gsrlimit=50, prop="imageinfo",
                      iiprop="url|size|mime|extmetadata|metadata", iiurlwidth=1280))
    out = []
    for page in d.get("query", {}).get("pages", {}).values():
        ii = (page.get("imageinfo") or [{}])[0]
        meta = {m["name"]: m["value"] for m in (ii.get("metadata") or []) if isinstance(m, dict) and "name" in m}
        w, h = ii.get("width", 0), ii.get("height", 0)
        if ii.get("mime") != "image/jpeg" or "Model" not in meta or max(w, h) < 1200 or max(w, h) > 2 * min(w, h):
            continue
        em = ii.get("extmetadata", {})
        out.append(dict(title=page["title"], page=ii.get("descriptionurl"), thumb=ii.get("thumburl"),
                        width=w, height=h, camera=str(meta.get("Model")),
                        focal_35mm=meta.get("FocalLengthIn35mmFilm"),
                        author=strip_html(em.get("Artist", {}).get("value")),
                        license=em.get("LicenseShortName", {}).get("value"),
                        license_url=em.get("LicenseUrl", {}).get("value")))
    return sorted(out, key=lambda c: c["title"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--redo", type=int, nargs="*", default=None, help="room indices to redraw; others are kept")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    old = json.loads((out / "credits.json").read_text(encoding="utf-8")) if args.redo else []
    used = {c["title"] for c in old} | {t for c in old for t in c.get("rejected", [])}
    credits = [c for c in old if int(c["file"][:2]) not in args.redo] if args.redo else []
    for i, room in enumerate(ROOMS):
        if args.redo is not None and i not in args.redo:
            continue
        prev = [c for c in old if int(c["file"][:2]) == i]
        rejected = [c["title"] for c in prev] + [t for c in prev for t in c.get("rejected", [])]
        cands = [c for c in candidates(room) if c["title"] not in used]
        if not cands:
            print(f"{room}: no candidates")
            continue
        c = rng.choice(cands)
        name = f"{i:02d}_{room.replace(' ', '_')}.jpg"
        req = urllib.request.Request(c["thumb"], headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as r:
            (out / name).write_bytes(r.read())
        c.update(file=name, room=room, n_candidates=len(cands), rejected=rejected)
        credits.append(c)
        print(f"{name}: {c['title']} | {c['camera']} | f35={c['focal_35mm']} | {c['license']} | {len(cands)} candidates")
        time.sleep(1.0)
    credits.sort(key=lambda c: c["file"])
    (out / "credits.json").write_text(json.dumps(credits, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

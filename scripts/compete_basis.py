#!/usr/bin/env python3
"""Basis Universal: mipple vs Binomial's basisu, in two parts.

verify  Does basisu load mipple's files, and does mipple load basisu's? Each encoder writes UASTC and ETC1S KTX2
        files with every mip; `basisu -unpack` decodes them, and every pixel of every level must equal what `mipple
        decode` makes of the same file. For ETC1S that is basisu's RGBA output. For UASTC it is basisu's ASTC file, decoded
        as sRGB like GPUs do and like mipple decodes UASTC; basisu's own RGBA output rounds the linear way, so it may
        be 1 off (for its own files too). basisu also transcodes them to each GPU format, and the PSNR of its
        BC7, ASTC, BC1/BC3 and ETC1/ETC2 results is reported beside the RGBA one. A normal map (a picture named
        "normal...") is also stored as X in RGB and Y in alpha, and basisu's BC5 and EAC RG11 of it must hold X and Y.
        Fails on any difference.
bench   Whole KTX2 file size against RGB and luma PSNR over the images, top level only, for a sweep of each encoder's
        rate setting, and the Bjøntegaard delta rate of the two curves. basisu runs at its usual effort, and slower
        ("slow": UASTC level 3 and a 64 KiB RDO dictionary; ETC1S -comp_level 5). Its ETC1S weights are perceptual by
        default (best luma) and equal with -linear (best RGB PSNR): each is compared on what it aims for.

Needs Pillow and numpy.

Usage: python scripts/compete_basis.py verify IMAGES... --mipple target/release/mipple --basisu basisu
"""

import argparse
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bdrate import bd_rate


def run(cmd):
    t = time.perf_counter()
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))}\n{(r.stdout + r.stderr).strip()[-2000:]}")
    return r.stdout, time.perf_counter() - t


def pixels(path):
    return np.asarray(Image.open(path).convert("RGBA")).astype(np.int32)


def psnr(a, b, channels=slice(0, 3)):
    mse = np.mean((a[..., channels] - b[..., channels]) ** 2)
    return math.inf if mse == 0 else 10 * math.log10(255**2 / mse)


def luma_psnr(a, b):
    w = np.array([0.2126, 0.7152, 0.0722])
    mse = np.mean(((a[..., :3] - b[..., :3]) @ w) ** 2)
    return math.inf if mse == 0 else 10 * math.log10(255**2 / mse)


def images_of(paths):
    out = []
    for p in paths:
        out += sorted(q for q in p.iterdir() if q.suffix.lower() == ".png") if p.is_dir() else [p]
    return out


def verify(a, tmp):
    files = [
        ("mipple uastc", lambda i, o: [a.mipple, "encode", i, "-o", o, "-f", "uastc"]),
        ("mipple uastc λ2, no zstd", lambda i, o: [a.mipple, "encode", i, "-o", o, "-f", "uastc", "-l", "2", "--zstd", "0"]),
        ("mipple uastc e9", lambda i, o: [a.mipple, "encode", i, "-o", o, "-f", "uastc", "-e", "9", "--no-mips"]),
        ("mipple etc1s", lambda i, o: [a.mipple, "encode", i, "-o", o, "-f", "etc1s"]),
        ("mipple etc1s λ0.5", lambda i, o: [a.mipple, "encode", i, "-o", o, "-f", "etc1s", "-l", "0.5"]),
        ("mipple etc1s λ30", lambda i, o: [a.mipple, "encode", i, "-o", o, "-f", "etc1s", "-l", "30"]),
        ("mipple astc-4x4", lambda i, o: [a.mipple, "encode", i, "-o", o, "-f", "astc-4x4"]),
        ("basisu uastc", lambda i, o: [a.basisu, "-uastc", "-mipmap", "-file", i, "-output_file", o]),
        ("basisu etc1s", lambda i, o: [a.basisu, "-mipmap", "-file", i, "-output_file", o]),
    ]
    normals = [
        ("mipple uastc, X and Y", lambda i, o: [a.mipple, "encode", i, "-o", o, "-f", "uastc", "--role", "normal"]),
        ("mipple uastc λ2, X and Y", lambda i, o: [a.mipple, "encode", i, "-o", o, "-f", "uastc", "--role", "normal", "-l", "2"]),
        ("mipple etc1s λ1, X and Y", lambda i, o: [a.mipple, "encode", i, "-o", o, "-f", "etc1s", "--role", "normal", "-l", "1"]),
    ]
    bad = 0
    xy_rows = []
    shown = ["RGBA32", "BC7_RGBA", "ASTC_LDR_4X4_RGBA", "BC1_RGB", "BC3_RGBA", "ETC1_RGB", "ETC2_RGBA"]
    print(f"| image | file | levels | same pixels | {' | '.join(s.split('_RGB')[0] for s in shown)} |")
    print("|---" * (4 + len(shown)) + "|")
    for img in images_of(a.images):
        src = pixels(img)
        for k, (label, cmd) in enumerate(files + (normals if img.stem.startswith("normal") else [])):
            d = tmp / f"{img.stem}-{k}"
            d.mkdir()
            f = d / "t.ktx2"
            try:
                run(cmd(img, f))
                run([a.basisu, "-unpack", "-no_ktx", "-file", f, "-output_path", d])
                level = re.compile(r"_level_(\d+)")
                rgba = {int(level.search(p.name)[1]): p for p in d.glob("*_unpacked_rgba_RGBA32_level_*.png")}
                if not rgba:
                    raise RuntimeError("basisu wrote no RGBA32 pictures: " + ", ".join(p.name for p in d.iterdir()))
                worst, off = 0, 0
                uastc = "uastc" in label
                for n, p in sorted(rgba.items()):
                    ours = d / f"ours{n}.png"
                    run([a.mipple, "decode", f, "-o", ours, "--level", n])
                    x, y = pixels(p), pixels(ours)
                    if x.shape != y.shape:
                        raise RuntimeError(f"level {n}: {x.shape} vs {y.shape}")
                    if uastc:
                        if np.abs(x - y).max() > 1:
                            raise RuntimeError(f"level {n}: RGBA32 is more than 1 off")
                        level_n = f"level_{n}_" if len(rgba) > 1 else ""
                        (p,) = d.glob(f"*_unpacked_ASTC_LDR_4X4_RGBA_{level_n}face_0_*.astc")
                        theirs = d / f"theirs{n}.png"
                        run([a.mipple, "decode", p, "-o", theirs])
                        x = pixels(theirs)[: y.shape[0], : y.shape[1]]
                    diff = np.abs(x - y)
                    worst, off = max(worst, int(diff.max())), off + int((diff.max(axis=2) > 0).sum())
                same = "yes" if worst == 0 else f"**NO**: {off} pixels, by up to {worst}"
                bad += worst > 0
                if "X and Y" in label:
                    # As a loader hands them to a shader: X in red, Y in green.
                    xy = []
                    for s in ("BC5_RG", "ETC2_EAC_RG11"):
                        p = [q for q in d.glob(f"*_unpacked_*_{s}_*.png") if "_level_0_" in q.name]
                        if len(p) != 1:
                            raise RuntimeError(f"{len(p)} pictures of {s}")
                        y = pixels(p[0])[: src.shape[0], : src.shape[1]]
                        xy.append(psnr(src, y, slice(0, 2)))
                    xy_rows.append(f"| {img.stem} | {label} | {' | '.join(f'{v:.2f}' for v in xy)} |")
                    if min(xy) < 25:
                        raise RuntimeError(f"BC5 and EAC RG11 do not hold X and Y: {xy} dB")
                cells = []
                for s in shown:
                    kind = "rgb" if s.endswith("_RGB") else "rgba"
                    p = sorted(d.glob(f"*_unpacked_{kind}_{s}_*.png"), key=lambda p: (len(p.name), p.name))
                    p = [q for q in p if "_level_" not in q.name or "_level_0_" in q.name]
                    if not p:
                        cells.append("")
                        continue
                    y = pixels(p[0])[: src.shape[0], : src.shape[1]]
                    # A pixel no one sees may hold any colour.
                    seen = src[..., 3] > 0
                    cells.append(f"{psnr(src[seen], y[seen]):.2f}")
                print(f"| {img.stem} | {label} | {len(rgba)} | {same} | {' | '.join(cells)} |", flush=True)
            except RuntimeError as e:
                bad += 1
                print(f"| {img.stem} | {label} | | **FAILED** | {' | ' * (len(shown) - 1)} |", flush=True)
                print(f"\n{img.stem}, {label}: {e}\n", file=sys.stderr, flush=True)
    if xy_rows:
        print("\n| image | file | X and Y in BC5 | in EAC RG11 |\n|---|---|---|---|")
        print("\n".join(xy_rows))
    print(f"\n{'All files load, to the same pixels.' if not bad else f'{bad} files FAILED.'}")
    return bad == 0


def bench(a, tmp):
    efforts = a.efforts.split(",")
    sets = []  # (family, encoder, setting, command)
    for e in efforts:
        for lam in a.uastc_lambdas.split(","):
            sets.append(("UASTC", f"mipple e{e}", f"λ{lam}", lambda i, o, e=e, lam=lam: [
                a.mipple, "encode", i, "-o", o, "-f", "uastc", "-e", e, "-l", lam, "--no-mips"]))
        for lam in a.etc1s_lambdas.split(","):
            sets.append(("ETC1S", f"mipple e{e}", f"λ{lam}", lambda i, o, e=e, lam=lam: [
                a.mipple, "encode", i, "-o", o, "-f", "etc1s", "-e", e, "-l", lam, "--no-mips"]))
    for name, slow in (("basisu", ["-uastc_level", "2"]), ("basisu slow", ["-uastc_level", "3", "-uastc_rdo_d", "65536"])):
        for rdo in a.uastc_rdo.split(","):
            r = [] if float(rdo) == 0 else ["-uastc_rdo_l", rdo, "-uastc_rdo_m"]
            sets.append(("UASTC", name, f"rdo {rdo}", lambda i, o, r=r, x=slow: [
                a.basisu, "-uastc", "-ktx2_zstandard_level", "19", *x, *r, "-file", i, "-output_file", o]))
    for name, extra in (("basisu", ["-comp_level", "2"]), ("basisu -linear", ["-comp_level", "2", "-linear"]),
                        ("basisu slow -linear", ["-comp_level", "5", "-linear"])):
        for q in a.etc1s_q.split(","):
            sets.append(("ETC1S", name, f"q{q}", lambda i, o, q=q, x=extra: [
                a.basisu, "-q", q, *x, "-file", i, "-output_file", o]))
    imgs = images_of(a.images)[: a.limit or None]

    def one(job):
        n, img, (fam, enc, setting, cmd) = job
        f, png = tmp / f"{n}.ktx2", tmp / f"{n}.png"
        _, secs = run(cmd(img, f))
        run([a.mipple, "decode", f, "-o", png])
        src, dec = pixels(img), pixels(png)
        row = (fam, enc, setting, f.stat().st_size * 8 / (src.shape[0] * src.shape[1]), psnr(src, dec),
               luma_psnr(src, dec), secs)
        f.unlink()
        png.unlink()
        return row

    jobs = [(n, img, s) for n, (img, s) in enumerate((i, s) for s in sets for i in imgs)]
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(one, jobs))
    mean = defaultdict(list)
    for r in rows:
        mean[r[:3]].append(r[3:])
    mean = {k: tuple(sum(v) / len(v) for v in zip(*vs)) for k, vs in mean.items()}
    for fam in ("UASTC", "ETC1S"):
        print(f"\n### {fam}, mean of {len(imgs)} images\n")
        print("| encoder | setting | bits per pixel | RGB PSNR | luma PSNR | seconds |\n|---|---|---:|---:|---:|---:|")
        for (f, enc, setting), (bpp, rgb, luma, secs) in mean.items():
            if f == fam:
                print(f"| {enc} | {setting} | {bpp:.3f} | {rgb:.2f} | {luma:.2f} | {secs:.2f} |")
        print()

        def curve(enc, col):
            return [(v[0], v[col]) for k, v in mean.items() if k[0] == fam and k[1] == enc]

        for e in efforts:
            refs = {"UASTC": [("basisu", 1, "RGB"), ("basisu", 2, "luma"), ("basisu slow", 1, "RGB")],
                    "ETC1S": [("basisu -linear", 1, "RGB"), ("basisu", 2, "luma"), ("basisu slow -linear", 1, "RGB")]}
            for ref, col, what in refs[fam]:
                d = bd_rate(curve(ref, col), curve(f"mipple e{e}", col))
                print(f"- mipple e{e} vs {ref}, {what} PSNR: "
                      + ("no common range" if d is None else f"{d:+.1f}% bits at equal quality"))
    print(f"\nSeconds are per image, whole process, {a.jobs} at a time.")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["verify", "bench"])
    ap.add_argument("images", type=Path, nargs="+", help="PNG files or directories of them")
    ap.add_argument("--mipple", type=Path, required=True)
    ap.add_argument("--basisu", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="bench: first N images only")
    ap.add_argument("--efforts", default="5")
    ap.add_argument("--uastc-lambdas", default="0,0.5,1,2,4")
    ap.add_argument("--etc1s-lambdas", default="0.5,2,3,5,10,20,40")
    ap.add_argument("--uastc-rdo", default="0,0.5,1,2,4")
    ap.add_argument("--etc1s-q", default="16,64,128,192,255")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    a.mipple, a.basisu = a.mipple.resolve(), a.basisu.resolve()
    with tempfile.TemporaryDirectory() as t:
        ok = (verify if a.part == "verify" else bench)(a, Path(t))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""From the repo root, with nvcc and a C++17 host compiler on PATH."""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

OUT = Path(".build/sleeve")
HERE = Path("bench/sleeve")
WIN = os.name == "nt"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", default="native")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--link-only", action="store_true", help="reuse detector objects for solver edits")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    base = ["nvcc", "-std=c++17", "-O3", "-arch=" + args.arch, "--cudart", "shared",
            "-Iinclude", "-Icuda/include", "-Icore/include", "-Icore/src",
            "-ISources/FastCollision/Resources", "-Icuda/src"]
    if WIN:
        base += ["-allow-unsupported-compiler", "-Xcompiler", "/O2 /MD /EHsc"]
    sources = [Path("core/src") / (s + ".cpp") for s in ("collision_mesh", "fcd_core", "meshlet_build")]
    sources += [Path("cuda/src") / (s + ".cu") for s in ("grid_hash", "bvh8", "st_knn", "meshlet_knn")]
    sources += [HERE / "engine.cu"]

    def build(job):
        src, obj, defs = job
        log = obj.with_suffix(".log")
        with log.open("w") as f:
            result = subprocess.run([*base, "--use_fast_math", *defs, "-c", src, "-o", obj],
                                    stdout=f, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(log.read_text(errors="replace"))

    links = []
    for k in (4, 8):
        flags = [f"-DFCD_BVH_TOP_K={k}", f"-DFCD_ST_KNN_SLOTS={k}"]
        jobs = [(src, OUT / (src.stem + str(k) + ".obj"), flags) for src in sources]
        if not args.link_only:
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(build, jobs))
        exe = OUT / (f"sleeve{k}" + (".exe" if WIN else ""))
        links.append((exe, flags, jobs))
    for exe, flags, jobs in links:
        subprocess.run([*base, *flags, HERE / "main.cpp", *(j[1] for j in jobs), "-o", exe], check=True)
        print("Built", exe, flush=True)


if __name__ == "__main__":
    main()

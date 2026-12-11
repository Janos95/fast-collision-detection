"""Collect one process per trajectory. Call from the repo root."""
import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

ROOT = Path(".build/sleeve")
ARMS = ["native", "bvh4", "hash4", "bvh8", "hash8"]


def executable(k):
    return ROOT / ("sleeve" + str(k) + (".exe" if os.name == "nt" else ""))


def sample(pid, graphics):
    root = ET.fromstring(subprocess.check_output(["nvidia-smi", "-q", "-x"]))
    gpu, = root.findall("gpu")
    other = desktop = 0
    for proc in gpu.findall("processes/process_info"):
        ident = int(proc.findtext("pid"))
        if ident == pid:
            continue
        if ident in graphics and proc.findtext("type") in ("G", "C+G"):
            desktop += 1
        else:
            other += 1
    ac = None
    if os.name == "nt":
        buf = ctypes.create_string_buffer(20)
        if not ctypes.windll.kernel32.GetSystemPowerStatus(buf):
            raise RuntimeError("Cannot read AC status")
        ac = buf.raw[0] == 1
    thermal = [gpu.findtext("clocks_event_reasons/clocks_event_reason_" + mode + "_thermal_slowdown")
               for mode in ("hw", "sw")]
    return dict(other=other, graphics=desktop, ac=ac, thermal=thermal,
                temp=int(gpu.findtext("temperature/gpu_temp").split()[0]),
                load=int(gpu.findtext("utilization/gpu_util").split()[0]),
                gpu=gpu.findtext("product_name"), driver=root.findtext("driver_version"))


def clean(s):
    return not s["other"] and s["ac"] is not False and s["thermal"] == ["Not Active"] * 2


def collect(folder, name, arm, args, audit=False):
    cmd = [executable(arm[-1] if arm in ARMS[1:] else "4"), arm.rstrip("48")]
    if audit:
        cmd.append("audit")
    deadline = time.monotonic() + 360
    for attempt in range(1, 10):
        samples = []
        if args.monitor and not audit:
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError("No idle GPU window for " + name)
                s = sample(None, args.graphics)
                if clean(s) and s["load"] <= 8 and s["temp"] <= 70:
                    samples.append(s)
                    break
                time.sleep(1)
        with (folder / (name + ".csv")).open("wb") as f, subprocess.Popen(cmd, stdout=f) as proc:
            if samples:
                while proc.poll() is None:
                    samples.append(sample(proc.pid, args.graphics))
                    time.sleep(.35)
            if proc.wait():
                raise RuntimeError("Simulation failed for " + name)
        if samples:
            meta = folder / (name + ".json")
            meta.write_text(json.dumps(samples, indent=1) + "\n")
            if not all(map(clean, samples)):
                for ext in (".json", ".csv"):
                    (folder / (name + ext)).rename(folder / f"rejected-{attempt}-{name}{ext}")
                print("Competing load or power event, retained and retrying", name, flush=True)
                continue
        rows = list(csv.DictReader((folder / (name + ".csv")).read_text().splitlines()))
        assert len(rows) == 144
        hits = [int(r["cloth_edge"])+int(r["rigid_edge"]) for r in rows]
        print(name, "crossing frames", sum(n > 0 for n in hits), "peak", max(hits), flush=True)
        return
    raise RuntimeError("Too many interrupted attempts for " + name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--monitor", action="store_true", help="single dedicated NVIDIA GPU")
    p.add_argument("--graphics", type=int, nargs="*", default=[], help="verified desktop graphics PIDs")
    args = p.parse_args()
    folder = args.folder
    folder.mkdir(parents=True)
    manifest = {"revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "nvcc": subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1],
                "monitored": args.monitor}
    for path in [executable(4), executable(8), *sorted(Path("bench/sleeve").glob("*"))]:
        if path.is_file() and path.suffix in {"", ".exe", ".cu", ".hpp", ".cpp", ".py"}:
            manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1)+"\n")
    for k in (4, 8):
        subprocess.run([executable(k), "test"], check=True)
    collect(folder, "none", "none", args)
    for rep in range(5):
        for arm in ARMS[rep:] + ARMS[:rep]:
            collect(folder, f"run-{rep}-{arm}", arm, args)
    for arm in ARMS[1:]:
        collect(folder, "audit-" + arm, arm, args, audit=True)


if __name__ == "__main__":
    main()

"""Single-device Newton VBD fine crumple. One detector active at a time."""

import argparse
import ctypes as ct
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench/closed_loop"))
import closed_loop as cl
import fast_collision
import warp as wp

POLICIES = {"stock": 0, "split1": 1, "split2": 2, "guard2": 3, "tight2": 4}
ARMS = ["st-knn", "meshlet", "meshlet-high"]


class Split(cl.SwappedDetector):
    policy = 0

    def __init__(self, *args):
        super().__init__(*args)
        if not self.device.is_cuda:
            raise ValueError("Requires CUDA")
        lib = self.det._lib
        lib.configure_rings.argtypes = [ct.c_uint32, ct.c_uint32, ct.c_void_p, ct.c_int]
        lib.configure_rings.restype = ct.c_int
        lib.append_rings.argtypes = [
            ct.c_void_p,
            ct.c_float,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_uint32,
            ct.c_void_p,
        ]
        lib.append_rings.restype = ct.c_int
        edges = self.det.edges
        if not edges.flags.c_contiguous or edges.itemsize != 4:
            raise ValueError("Unexpected edge layout")
        self.extra = lib.configure_rings(
            self.det.vertex_count, len(edges), edges.ctypes.data, 2 if self.policy == 4 else self.policy
        )
        if self.extra < 0:
            raise RuntimeError("Ring setup failed")
        if self.extra:
            self.ee = tuple(
                wp.zeros(self.det.max_ee_pairs + self.extra, dtype=wp.int32, device=self.device)
                for _ in range(2)
            )

    def search_cuda(self, q):
        super().search_cuda(q)
        local_radius = min(self.radius, 0.0024) if self.policy == 4 else self.radius
        if self.extra and self.det._lib.append_rings(
            q.ptr,
            local_radius,
            self.ee[0].ptr,
            self.ee[1].ptr,
            self.counters.ptr,
            self.extra,
            wp.get_stream(self.device).cuda_stream,
        ):
            raise RuntimeError("Local pass failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("k", type=int, choices=(4, 8))
    p.add_argument("policy", choices=POLICIES)
    p.add_argument("out", type=Path)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--timing", action="store_true")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    wp.config.quiet = True
    # Set the isolated library before constructing the first detector.
    name = "stock" if args.policy == "stock" else "split"
    fast_collision._find_library = lambda: ROOT / ".build/ring-split" / str(args.k) / (name + ".so")
    if name == "split":
        Split.policy = POLICIES[args.policy]
        cl.SwappedDetector = Split
    opt = SimpleNamespace(
        n=180,
        size=0.6,
        mesh="right",
        gap=0.0055,
        device="cuda:0",
        frames=60,
        rows=128,
        rounds=1,
        per_iteration=False,
        every=0,
        timing=100,
    )
    for trial in range(args.runs):
        for arm in args.arms[trial % len(args.arms) :] + args.arms[: trial % len(args.arms)]:
            measure = cl.measure_time if args.timing else cl.measure_penetration
            result = measure("crumple", arm, opt)
            row = dict(
                arm=arm,
                k=args.k,
                policy=args.policy,
                trial=trial,
                scene="crumple",
                n=opt.n,
                size=opt.size,
                gap=opt.gap,
                rows=opt.rows,
                **result,
            )
            with args.out.open("a") as f:
                print(json.dumps(row), file=f)
            print(
                arm,
                args.policy,
                args.k,
                trial,
                result.get("frame_ms", result.get("worst")),
                result.get("dropped_contacts"),
                flush=True,
            )
            wp.synchronize()
            gc.collect()


if __name__ == "__main__":
    main()

"""Time independent Warp detector worlds with separate caches and CUDA graphs."""
import argparse
import json
import statistics

import warp as wp

from bench_warp import check_pairs
from fast_collision_warp import WarpCollisionDetector
from meshlet_knn_warp import WarpMeshletCollisionDetector
from warp_benchmark import ReferenceSuite, pair_keys


def measure(detectors, graphs, workers, repeats):
    primary = wp.get_stream()
    start, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    times = []
    for _ in range(repeats + 1):
        for detector in detectors:
            detector.reset()
        wp.record_event(start)
        for stream in workers:
            stream.wait_stream(primary)
        streams = [primary, *workers]
        for i, graph in enumerate(graphs):
            wp.capture_launch(graph, stream=streams[i % len(streams)])
        for stream in workers:
            primary.wait_stream(stream)
        wp.record_event(end)
        wp.synchronize()
        times.append(wp.get_event_elapsed_time(start, end))
    return statistics.median(times[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--scene", type=int, choices=range(13), default=0)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--top-k", type=int, choices=(4, 8), default=4)
    parser.add_argument("--backend", choices=("hash", "meshlet"), default="hash")
    args = parser.parse_args()
    if min(*args.worlds, args.streams, args.steps, args.repeats) < 1:
        parser.error("worlds, streams, steps and repeats must be positive")
    wp.set_device("cuda")
    name, rest, faces, radius, frames, _ = ReferenceSuite().scene(args.scene)
    cls = WarpCollisionDetector if args.backend == "hash" else WarpMeshletCollisionDetector
    detectors, graphs, inputs = [], [], []
    for n in sorted(set(args.worlds)):
        while len(detectors) < n:
            detector = cls(rest, faces, radius, top_k=args.top_k)
            detectors.append(detector)
            trajectory = [wp.array(x, dtype=wp.vec3) for x in frames[:args.steps]]
            inputs.append(trajectory)  # Graphs store raw pointers.
            for frame in trajectory:
                detector.encode(frame)
            with wp.ScopedCapture() as capture:
                for frame in trajectory:
                    detector.encode(frame)
            graphs.append(capture.graph)
        for count in sorted({1, min(n, args.streams)}):
            workers = [wp.Stream() for _ in range(count - 1)]
            ms = measure(detectors, graphs, workers, args.repeats) / len(trajectory)
            # Hash insertion can pick different representatives under contention.
            # Report the worst final pair-set agreement with world zero.
            agreement = 1.0
            for i, detector in enumerate(detectors):
                vt, ee = detector.pairs()
                if check_pairs(vt, ee, faces, detector.edges, len(rest), args.top_k):
                    raise RuntimeError(f"invalid contacts in world {i}")
                pairs = [set(pair_keys(x).tolist()) for x in (vt, ee)]
                if i == 0:
                    reference = pairs
                for a, b in zip(reference, pairs):
                    if a or b:
                        agreement = min(agreement, len(a & b) / len(a | b))
            print(json.dumps(dict(scene=name, backend=args.backend, k=args.top_k, worlds=n,
                                  steps=len(trajectory), streams=count, batch_ms=ms,
                                  world_us=1000 * ms / n, min_jaccard=agreement,
                                  final_counts=list(map(len, reference)))))


if __name__ == "__main__":
    main()

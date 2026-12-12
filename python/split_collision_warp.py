"""Independent Warp self and external searches, with optional stream overlap."""

import numpy as np
import warp as wp

from fast_collision import SearchConfig
from fast_collision_warp import WarpCollisionDetector
from meshlet_knn_warp import WarpMeshletCollisionDetector


class WarpSplitCollisionDetector:
    """Use one handle per trajectory. Consume outputs on the submitting stream."""

    def __init__(self, rest_positions, faces, body_ids, *, self_contact: SearchConfig | None = None,
                 external_contact: SearchConfig | None = None, device="cuda", parallel=True):
        if self_contact is None and external_contact is None:
            raise ValueError("Enable at least one search")
        labels = np.asarray(body_ids)
        if (labels.shape != (len(rest_positions),) or labels.dtype.kind not in "iu"
                or np.any(labels < 0) or np.any(labels > 0xFFFFFFFF)):
            raise ValueError("Expected one uint32 body label per vertex")
        self.device = wp.get_device(device)
        shared = None
        searches = []
        for external, spec in enumerate((self_contact, external_contact)):
            if spec is None:
                searches.append(None)
                continue
            config = spec._native()  # Validate the common config. No native library is loaded.
            if spec.meshlet_high_recall:
                raise ValueError("Warp Meshlet does not yet support high recall")
            backend = WarpCollisionDetector if config.backend == 0 else WarpMeshletCollisionDetector
            search = backend(rest_positions, faces, spec.query_radius, device=self.device,
                             top_k=spec.k, stride=spec.stride, _shared=shared)
            if shared is None:
                shared = search
                ids = labels[np.asarray(faces)]
                if np.any(ids != ids[:, :1]):
                    raise ValueError("A triangle cannot span multiple bodies")
                # Equality is preserved across the full uint32 range.
                self.labels = wp.array(labels.astype(np.uint32).view(np.int32), dtype=int, device=self.device)
            search.rings.labels = self.labels
            search.rings.external = external
            searches.append(search)

        self.self_contacts, self.external_contacts = searches
        self.edges = shared.edges
        self.positions = shared.positions
        self._stream = wp.Stream(self.device) if parallel and all(searches) else None
        self._searches = searches

    def reset(self):
        for search in self._searches:
            if search is not None:
                search.reset()

    def encode(self, positions):
        """Submit both searches and join on the caller's Warp stream without a host wait."""
        a, b = self._searches
        if self._stream is None:
            for search in self._searches:
                if search is not None:
                    search.encode(positions)
            return
        primary = wp.get_stream(self.device)
        self._stream.wait_stream(primary)
        a.encode(positions)
        with wp.ScopedStream(self._stream, sync_enter=False):
            b.encode(positions)
        primary.wait_stream(self._stream)

    def pairs(self):
        return tuple(s.pairs() if s is not None else None for s in self._searches)

    def detect(self, positions):
        positions = np.asarray(positions, np.float32)
        if positions.shape != (len(self.positions), 3) or not np.isfinite(positions).all():
            raise ValueError("Expected a finite (vertex_count, 3) position array")
        self.positions.assign(positions)
        self.encode(self.positions)
        return self.pairs()

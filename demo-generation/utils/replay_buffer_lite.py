"""Lightweight ReplayBuffer for DemoGen when optional deps are missing."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np


class ReplayBufferLite:
    """Minimal in-memory ReplayBuffer compatible with DemoGen usage.

    Supports:
    - meta['episode_ends']
    - n_episodes
    - get_episode(i)
    """

    def __init__(self, root: Dict[str, Any]):
        self.meta = dict(root.get("meta", {}))
        self.data = dict(root.get("data", {}))

        ends = self.meta.get("episode_ends", None)
        if ends is None:
            n = None
            for v in self.data.values():
                try:
                    n = len(v)
                    break
                except Exception:
                    continue
            if n is None:
                n = 0
            ends = np.array([n], dtype=np.int64)
            self.meta["episode_ends"] = ends

        self._episode_ends = np.asarray(ends, dtype=np.int64)
        self.n_episodes = int(len(self._episode_ends))

    def get_episode(self, idx: int) -> Dict[str, Any]:
        if idx < 0 or idx >= self.n_episodes:
            raise IndexError(f"episode index out of range: {idx}")
        start = 0 if idx == 0 else int(self._episode_ends[idx - 1])
        end = int(self._episode_ends[idx])
        ep: Dict[str, Any] = {}
        for k, v in self.data.items():
            try:
                ep[k] = v[start:end]
            except Exception:
                ep[k] = v
        return ep

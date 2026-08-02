"""Content-addressed cache for verbatim source responses.

The cache is the reproducibility substrate. Connectors store exactly what a
source returned, before any cleaning; `Provenance.raw_cache_ref` points here.
That makes runs offline-repeatable, lets harmonization decisions be revisited
without re-fetching, and means a reviewer can check a number against what the
source actually said.

See `docs/specs/data-sources.md` section 1 and ADR-0004.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def fingerprint(source: str, endpoint: str, params: dict[str, Any]) -> str:
    """Stable hash of a request.

    Sorted keys so that logically identical requests fingerprint identically
    regardless of dict ordering -- otherwise the cache would miss on requests it
    already holds.
    """
    payload = json.dumps(
        {"source": source, "endpoint": endpoint, "params": params},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class CachedResponse:
    """A verbatim source response plus the request that produced it."""

    fingerprint: str
    source: str
    endpoint: str
    params: dict[str, Any]
    retrieved_at: datetime
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body)


class RawCache:
    """Filesystem cache keyed by request fingerprint.

    Layout: ``<root>/<source>/<fp[:2]>/<fp>.{json,meta.json}``. The two-character
    shard keeps directory sizes manageable once bulk sources land.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def _paths(self, source: str, fp: str) -> tuple[Path, Path]:
        d = self.root / source / fp[:2]
        return d / f"{fp}.json", d / f"{fp}.meta.json"

    def get(self, source: str, fp: str) -> CachedResponse | None:
        body_path, meta_path = self._paths(source, fp)
        if not body_path.exists() or not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return CachedResponse(
            fingerprint=fp,
            source=source,
            endpoint=meta["endpoint"],
            params=meta["params"],
            retrieved_at=datetime.fromisoformat(meta["retrieved_at"]),
            body=body_path.read_bytes(),
        )

    def put(
        self,
        source: str,
        endpoint: str,
        params: dict[str, Any],
        body: bytes,
        retrieved_at: datetime | None = None,
    ) -> CachedResponse:
        fp = fingerprint(source, endpoint, params)
        retrieved_at = retrieved_at or datetime.now(UTC)
        body_path, meta_path = self._paths(source, fp)
        body_path.parent.mkdir(parents=True, exist_ok=True)
        body_path.write_bytes(body)
        meta_path.write_text(
            json.dumps(
                {
                    "endpoint": endpoint,
                    "params": params,
                    "retrieved_at": retrieved_at.isoformat(),
                    "bytes": len(body),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return CachedResponse(fp, source, endpoint, params, retrieved_at, body)

    def ref(self, source: str, fp: str) -> str:
        """The reference stored in `Provenance.raw_cache_ref`."""
        return f"{source}/{fp}"

    def stats(self) -> dict[str, int]:
        """Entry count and total bytes per source."""
        out: dict[str, int] = {}
        if not self.root.exists():
            return out
        for src_dir in sorted(self.root.iterdir()):
            if src_dir.is_dir():
                files = list(src_dir.rglob("*.json"))
                bodies = [f for f in files if not f.name.endswith(".meta.json")]
                out[src_dir.name] = len(bodies)
        return out

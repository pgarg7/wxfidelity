"""Read public GCS Zarr v2 stores via HTTPS, without credentials or listings.

``PublicStore`` is copied from the revision's data_pipeline/public_zarr.py. ``read_array`` and ``read_block`` decode
stored blocks with numcodecs alone, so the data preparation needs no zarr library (``wxfidelity convert`` uses zarr 3
through xarray).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class MissingSourceChunk(RuntimeError):
    """A missing source chunk must not silently become an all-fill array."""


class PublicStore(Mapping):
    def __init__(self, uri: str, metadata_path: Path | None = None):
        self.uri = uri.removeprefix("gs://").rstrip("/")
        self.base_url = "https://storage.googleapis.com/" + self.uri
        self._local = threading.local()
        if metadata_path is not None:
            self.metadata_bytes = metadata_path.read_bytes()
        else:
            self.metadata_bytes = self._get(".zmetadata")
        self.metadata = json.loads(self.metadata_bytes)["metadata"]

    def session(self):
        if not hasattr(self._local, "session"):
            session = requests.Session()
            retry = Retry(total=5, connect=5, read=5, backoff_factor=0.8,
                          status_forcelist=[429, 500, 502, 503, 504])
            adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=8)
            session.mount("https://", adapter)
            self._local.session = session
        return self._local.session

    def _get(self, key):
        response = self.session().get(self.base_url + "/" + key, timeout=(20, 180))
        if response.status_code == 404:
            if key.startswith(".") or key.endswith(("/.zarray", "/.zattrs", "/.zgroup")):
                raise KeyError(key)
            raise MissingSourceChunk(f"Missing data chunk: gs://{self.uri}/{key}")
        response.raise_for_status()
        return response.content

    def __getitem__(self, key):
        if key == ".zmetadata":
            return self.metadata_bytes
        if key in self.metadata:
            return json.dumps(self.metadata[key]).encode()
        return self._get(key)

    def __iter__(self):
        return iter([".zmetadata", *self.metadata])

    def __contains__(self, key):
        # BaseStore.getitems checks membership before reading. Do not download
        # large chunks twice; a missing payload is an error in __getitem__.
        if key == ".zmetadata" or key in self.metadata:
            return True
        if key.startswith(".") or key.endswith(("/.zarray", "/.zattrs", "/.zgroup")):
            return False
        return True

    def __len__(self):
        return len(self.metadata) + 1


def array_meta(store: PublicStore, name: str) -> dict:
    return store.metadata[f"{name}/.zarray"]


def read_block(store: PublicStore, name: str, index: tuple) -> np.ndarray:
    """One stored block of a Zarr v2 array (block indices along every dimension), decoded with numcodecs."""
    import numcodecs
    m = array_meta(store, name)
    sep = m.get("dimension_separator", ".")
    raw = store[f"{name}/" + sep.join(str(int(i)) for i in index)]
    for f in reversed(m.get("filters") or []):
        raw = numcodecs.get_codec(f).decode(raw)
    if m.get("compressor"):
        raw = numcodecs.get_codec(m["compressor"]).decode(raw)
    a = np.frombuffer(raw, dtype=np.dtype(m["dtype"]))
    return a.reshape(m["chunks"], order=m.get("order", "C"))


def read_array(store: PublicStore, name: str) -> np.ndarray:
    """A whole small array that is stored as one block (coordinates such as latitude or level)."""
    m = array_meta(store, name)
    if any(c < s for c, s in zip(m["chunks"], m["shape"])):
        raise ValueError(f"{name} has more than one block")
    a = read_block(store, name, (0,) * len(m["shape"]))
    return a[tuple(slice(0, s) for s in m["shape"])]

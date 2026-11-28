"""Disk-indexed JSON and token records shared by ranks and data-loader workers."""

import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import ijson
import numpy as np
from tqdm import tqdm

from .runtime import cache_lock, get_dist_info


class JsonRecords:
    def __init__(self, source, cache_dir=".cache", *, progress=False):
        source = Path(source).resolve()
        stat = source.stat()
        identity = f"{source}:{stat.st_size}:{stat.st_mtime_ns}:v1"
        key = hashlib.sha256(identity.encode()).hexdigest()

        def read():
            with source.open("rb") as src:
                if source.suffix == ".jsonl":
                    yield from (json.loads(line) for line in src if line.strip())
                else:
                    yield from ijson.items(src, "item", use_float=True)

        self._open_cache(
            Path(cache_dir) / "records" / key,
            read,
            desc="Indexing records",
            progress=progress,
        )

    @classmethod
    def mapped(cls, rows, transform, cache_dir, key, *, progress=False):
        cache = cls.__new__(cls)
        cache._open_cache(
            Path(cache_dir) / "tokens" / key,
            lambda: map(transform, rows),
            desc="Tokenizing conversations",
            total=len(rows),
            progress=progress,
        )
        return cache

    def _open_cache(self, directory, read, *, desc, total=None, progress=False):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "rows.jsonl"
        self._index_path = directory / "offsets.npy"
        digest_path = directory / "sha256"

        def ready():
            return (
                self.path.exists()
                and self._index_path.exists()
                and digest_path.exists()
            )

        built = False
        if not ready():
            with cache_lock(directory / "build.lockdir"):
                if not ready():
                    # Only the cache builder displays this progress bar, even
                    # when several ranks start together.
                    with TemporaryDirectory(dir=directory) as temp:
                        temporary = Path(temp)
                        offsets = []
                        digest = hashlib.sha256()
                        with (temporary / "rows.jsonl").open("wb") as dst:
                            for row in tqdm(
                                read(),
                                total=total,
                                desc=desc,
                                unit="sample",
                                disable=not progress,
                                dynamic_ncols=True,
                                mininterval=1,
                            ):
                                offsets.append(dst.tell())
                                line = (
                                    json.dumps(
                                        row, ensure_ascii=False, separators=(",", ":")
                                    )
                                    + "\n"
                                ).encode()
                                digest.update(line)
                                dst.write(line)
                        np.save(
                            temporary / "offsets.npy",
                            np.asarray(offsets, dtype=np.int64),
                        )
                        (temporary / "sha256").write_text(digest.hexdigest())
                        os.replace(temporary / "rows.jsonl", self.path)
                        os.replace(temporary / "sha256", digest_path)
                        os.replace(temporary / "offsets.npy", self._index_path)
                    built = True
        self._offsets = np.load(self._index_path, mmap_mode="r")
        self.fingerprint = digest_path.read_text()
        self._file = None
        self._pid = None
        if progress and not built and get_dist_info()[0] == 0:
            print(
                f"{desc}: {len(self):,} samples (cached)", file=sys.stderr, flush=True
            )

    @property
    def offsets(self):
        if self._offsets is None:
            self._offsets = np.load(self._index_path, mmap_mode="r")
        return self._offsets

    def __len__(self):
        return len(self.offsets)

    def __iter__(self):
        with self.path.open("rb") as rows:
            yield from map(json.loads, rows)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._file is None or self._pid != os.getpid():
            if self._file is not None:
                self._file.close()
            self._file = self.path.open("rb")
            self._pid = os.getpid()
        self._file.seek(int(self.offsets[index]))
        return json.loads(self._file.readline())

    def __getstate__(self):
        # Workers reopen the mmap and record file instead of copying the index.
        return dict(self.__dict__, _file=None, _pid=None, _offsets=None)

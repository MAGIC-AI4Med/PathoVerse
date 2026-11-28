"""Stratified sampling of slide queries for multitask training."""

import hashlib
import json
import logging
import math
import random
import re
from array import array
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import reduce
from itertools import accumulate, chain
from operator import add, ge, gt
from os.path import basename, splitext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np
from torch.utils.data import Sampler
from tqdm import tqdm

from .runtime import cache_lock, get_dist_info

_FAMILY_WEIGHTS = {"mcqa": 0.55, "regression": 0.35, "survival": 0.10}
_PATIENT = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")
_CHOICE = re.compile(r"([A-Z])\)")


def _unit(row, patient, use_slide):
    sample_id = str(row.get("id", "unknown"))
    path = row.get("image") or row.get("image_file") or row.get("wsi_features")
    if isinstance(path, (list, tuple)):
        path = path[0] if path else None
    if patient:
        match = _PATIENT.search(f"{path or ''} {sample_id}")
        if match:
            return match[0]
    return splitext(basename(path))[0] if use_slide and path else sample_id


def _answer(row):
    messages = row.get("conversations") or []
    last = messages[-1] if isinstance(messages, (list, tuple)) and messages else {}
    answer = last.get("value", "") if isinstance(last, dict) else ""
    answer = str(answer).strip()
    choice = _CHOICE.match(answer)
    return choice[1] if choice else answer.lower()[:64] or "unknown"


def _subfamily(category):
    family, _, target = category.partition("::")
    if family == "regression":
        target = target.lower()
        for prefix, name in (
            ("rna_", "RNA"),
            ("protein_", "protein"),
            ("immune_", "immune_infil"),
        ):
            if target.startswith(prefix):
                return name
        return "openTME"
    return "all"


class _Index(NamedTuple):
    # Group-to-unit and unit-to-row offsets.
    categories: np.ndarray
    group_offsets: np.ndarray
    unit_offsets: np.ndarray
    rows: np.ndarray
    weights: np.ndarray


def _offsets(sizes):
    return np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))


def _index_rows(records, patient, use_slide, label_power, min_units, *, progress=False):
    groups = defaultdict(lambda: defaultdict(list))
    label_ids = {}
    labels = array("I")
    for i, row in enumerate(
        tqdm(
            records,
            total=len(records),
            desc="Building sampling index",
            unit="sample",
            disable=not progress,
            dynamic_ncols=True,
            mininterval=1,
        )
    ):
        category = row.get("category") or ""
        family = category.partition("::")[0]
        if family not in _FAMILY_WEIGHTS:
            raise ValueError(f"Unsupported task category: {category}")
        project = (row.get("project") or "default") if family == "survival" else ""
        key = _unit(row, patient and family == "survival", use_slide)
        groups[category, project][key].append(i)
        if label_power and family == "mcqa":
            labels.append(label_ids.setdefault(_answer(row), len(label_ids)))
        else:
            labels.append(0)

    label_array = np.asarray(labels)
    keys = sorted(groups)
    counts, lengths, rows, weights = [], [], [], []
    for category, project in keys:
        members = groups.pop((category, project))
        units = [members[name] for name in sorted(members)]
        sizes = np.fromiter(map(len, units), dtype=np.int64, count=len(units))
        indices = np.fromiter(
            chain.from_iterable(units), dtype=np.int64, count=int(sizes.sum())
        )
        mass = np.ones(len(units))
        if (
            label_power
            and category.partition("::")[0] == "mcqa"
            and len(units) >= min_units
        ):
            codes = label_array[indices]
            frequency = np.bincount(codes)
            if np.count_nonzero(frequency) > 1:
                by_label = [int(n) ** -label_power if n else 0.0 for n in frequency]
                mass = np.fromiter(
                    (
                        sum(by_label[labels[i]] for i in unit) / len(unit)
                        for unit in units
                    ),
                    dtype=float,
                    count=len(units),
                )
        counts.append(len(units))
        lengths.append(sizes)
        rows.append(indices)
        weights.append(mass)
    return _Index(
        np.asarray([category for category, _ in keys]),
        _offsets(counts),
        _offsets(np.concatenate(lengths)),
        np.concatenate(rows),
        np.concatenate(weights),
    )


def _cached_index(directory, identity, build):
    directory = Path(directory) / "sampling-v2"
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    path = directory / f"{key}.npz"

    def read():
        try:
            with np.load(path, allow_pickle=False) as stored:
                return _Index(*(stored[name] for name in _Index._fields))
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            return None

    index = read()
    if index is not None:
        return index, True
    with cache_lock(path.with_suffix(".lock")):
        index = read()
        if index is not None:
            return index, True
        index = build()
        with TemporaryDirectory(dir=directory) as temp:
            temporary = Path(temp) / "index.npz"
            np.savez(temporary, **index._asdict())
            temporary.replace(path)
        return index, False


def _size_weights(sizes, mix, alpha, threshold, cap):
    tempered = sizes**alpha
    weights = mix * sizes / sizes.sum() + (1 - mix) * tempered / tempered.sum()
    small = sizes < threshold
    if small.any() and not small.all() and weights[small].sum() > cap:
        weights[small] *= cap / weights[small].sum()
        weights[~small] *= (1 - cap) / weights[~small].sum()
    return weights / weights.sum()


def _group_cdf(categories, sizes, mix, alpha, threshold, cap, subfamilies):
    buckets = defaultdict(list)
    for i, category in enumerate(categories):
        buckets[_subfamily(category) if subfamilies else "all"].append(i)
    budgets = {name: max(0, subfamilies.get(name, 1.0)) for name in buckets}
    if not any(budgets.values()):
        weights = _size_weights(sizes, mix, alpha, threshold, cap)
    else:
        weights = np.zeros(len(sizes))
        for name, indices in buckets.items():
            weights[indices] = budgets[name] * _size_weights(
                sizes[indices], mix, alpha, threshold, cap
            )
    return weights.cumsum().tolist()


def _pick(cdf, rng, search=bisect_right):
    return search(cdf, rng.random() * cdf[-1], hi=len(cdf) - 1)


class _UnitPool:
    """Draw by weight, removing units at their quota until the group is exhausted."""

    def __init__(self, weights, quota, replay=False):
        self.weights = weights.tolist()
        self.cdf = list(accumulate(self.weights))
        self.quota = quota
        self.counts = [0] * len(weights) if quota is not None else None
        self.active = len(weights)
        self.leaves = 1 << (len(weights) - 1).bit_length()
        self.tree = None
        self.replay = replay
        self.skip_left = gt if replay else ge
        if replay:
            self._replay_tree()

    def _replay_tree(self):
        # Preserve version-1 checkpoint replay, including floating-point rounding.
        size = len(self.weights)
        self.tree = [0.0] * (2 * self.leaves)
        self.total_nodes = []
        width = 1
        while width <= self.leaves:
            level = self.leaves // width
            for offset in range(0, size, width):
                stop = offset + width
                self.tree[level + offset // width] = (
                    reduce(add, self.weights[offset:stop], 0.0)
                    if stop <= size
                    else math.inf
                )
            if size & width:
                self.total_nodes.append(level + size // width - 1)
            width *= 2

    def _remove(self, unit):
        if self.tree is None:
            # Preserve unit order across lookup methods.
            self.tree = [0.0] * (2 * self.leaves)
            self.tree[self.leaves : self.leaves + len(self.weights)] = self.weights
            for node in reversed(range(1, self.leaves)):
                self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]
        node = self.leaves + unit
        if self.replay:
            while node:
                self.tree[node] -= self.weights[unit]
                node //= 2
        else:
            self.tree[node] = 0.0
            while node > 1:
                node //= 2
                self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]
        self.active -= 1

    def draw(self, rng):
        total = 0.0
        if self.replay:
            total = reduce(add, (self.tree[i] for i in self.total_nodes), 0.0)
        elif self.active and self.tree is not None:
            total = self.tree[1]
        if total > 0:
            node = 1
            position = rng.random() * total
            while node < self.leaves:
                node *= 2
                if self.skip_left(position, self.tree[node]) and (
                    self.replay or self.tree[node + 1] > 0
                ):
                    position -= self.tree[node]
                    node += 1
            unit = min(node - self.leaves, len(self.weights) - 1)
        elif (
            self.active
            and (self.tree is not None or self.cdf[-1] == 0)
            and self.counts is not None
        ):
            unit = rng.choice(
                [i for i, count in enumerate(self.counts) if count < self.quota]
            )
        elif self.cdf[-1]:
            unit = _pick(self.cdf, rng, bisect_left if self.replay else bisect_right)
        else:
            unit = rng.randrange(len(self.weights))
        if self.counts is not None and self.active:
            self.counts[unit] += 1
            if self.counts[unit] == self.quota:
                self._remove(unit)
        return unit


class EffectiveBalancedSampler(Sampler[int]):
    """Sample a task family, a task, a slide or patient, then one of its query rows."""

    version = 2

    def __init__(
        self,
        dataset,
        batch_size=1,
        shuffle=True,
        seed=None,
        round_up=True,
        family_weights=None,
        size_alpha=0.5,
        original_mix_by_family=None,
        subfamily_weights_by_family=None,
        balance_mcqa_labels=True,
        label_balance_power=0.5,
        min_group_size_for_label_balance=32,
        tiny_group_size=32,
        tiny_group_max_fraction=0.1,
        max_unit_repeats_per_epoch=4,
        survival_unit="patient",
        default_unit="slide",
        mix_within_batch=True,
        cache_dir=None,
        verbose=True,
    ):
        self.dataset = dataset
        self.rank, self.world_size = get_dist_info()
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if round_up:
            batches = math.ceil(len(dataset) / (self.world_size * self.batch_size))
            self.num_samples = self.batch_size * batches
        else:
            self.num_samples = len(range(self.rank, len(dataset), self.world_size))
        self.total_size = self.num_samples * self.world_size
        self.seed = 42 if seed is None else seed
        self.set_epoch(0)
        self.shuffle = shuffle
        self.mix_within_batch = mix_within_batch
        self.quota = (
            None
            if max_unit_repeats_per_epoch is None
            else max(1, math.ceil(max_unit_repeats_per_epoch))
        )
        self.family_weights = family_weights or _FAMILY_WEIGHTS
        self.family_mix = original_mix_by_family or {}
        self.subfamilies = subfamily_weights_by_family or {}
        self.alpha = float(size_alpha)
        self.tiny_size = tiny_group_size
        self.tiny_cap = min(1.0, max(0.0, tiny_group_max_fraction))
        self.index_options = (
            survival_unit == "patient",
            default_unit == "slide",
            float(label_balance_power) if balance_mcqa_labels else 0.0,
            min_group_size_for_label_balance,
        )
        self.cache_dir = cache_dir
        self.verbose = verbose
        self.index = None

    def prepare(self):
        if not self.num_samples or self.index is not None:
            return

        def build():
            return _index_rows(
                self.dataset.rows,
                *self.index_options,
                progress=self.verbose
                and (self.cache_dir is not None or self.rank == 0),
            )

        cached = False

        if self.cache_dir:
            identity = (
                self.dataset.text_cache_key,
                len(self.dataset),
                *self.index_options,
            )
            index, cached = _cached_index(self.cache_dir, identity, build)
        else:
            index = build()
        by_family = defaultdict(list)
        for group, category in enumerate(index.categories):
            by_family[category.partition("::")[0]].append(group)
        families = [
            f for f, w in self.family_weights.items() if f in by_family and w > 0
        ]
        families = families or sorted(by_family)
        weights = [max(0, self.family_weights.get(f, 1)) for f in families]
        self.family_cdf = list(
            accumulate(weights if any(weights) else [1] * len(families))
        )
        sizes = np.diff(index.group_offsets).astype(float)
        self.choices = []
        for family in families:
            groups = by_family[family]
            mix = min(1.0, max(0.0, self.family_mix.get(family, 0.0)))
            cdf = _group_cdf(
                index.categories[groups],
                sizes[groups],
                mix,
                self.alpha,
                self.tiny_size,
                self.tiny_cap,
                self.subfamilies.get(family, {}),
            )
            self.choices.append((groups, cdf))
        if self.verbose and self.rank == 0:
            logging.getLogger(__name__).info(
                "Sampling index: %s queries across %s groups%s",
                f"{len(index.rows):,}",
                f"{len(index.categories):,}",
                " (cached)" if cached else "",
            )
        self.index = index

    def __iter__(self):
        if self.num_samples == 0:
            return
        self.prepare()
        index = self.index
        epoch_seed = self.seed + 1009 * self.epoch
        tasks, samples = (
            random.Random(epoch_seed),
            random.Random(epoch_seed + self.rank),
        )
        pools = {}
        search = bisect_left if self.version == 1 else bisect_right
        for draw in range(self.num_samples):
            if self.mix_within_batch or draw % self.batch_size == 0:
                groups, cdf = self.choices[_pick(self.family_cdf, tasks, search)]
                group = groups[_pick(cdf, tasks, search)]
            if group not in pools:
                first, stop = map(int, index.group_offsets[group : group + 2])
                pools[group] = (
                    first,
                    _UnitPool(index.weights[first:stop], self.quota, self.version == 1),
                )
            first, pool = pools[group]
            unit = first + pool.draw(samples)
            row = int(index.unit_offsets[unit])
            if self.shuffle:
                row = samples.randrange(row, int(index.unit_offsets[unit + 1]))
            yield int(index.rows[row])

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

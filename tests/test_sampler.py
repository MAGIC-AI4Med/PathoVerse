from concurrent.futures import ThreadPoolExecutor

import numpy as np

import pathoverse.sampler as sampling
from pathoverse.sampler import EffectiveBalancedSampler


class Queries(list):
    text_cache_key = "weighted-query-fixture"

    @property
    def rows(self):
        return self


def grade_queries():
    queries = Queries()
    for slide, repeats in enumerate((8, 5, 7, 4)):
        for _ in range(repeats):
            queries.append(
                dict(
                    category="mcqa::grade",
                    image=[f"case-{slide}.h5"],
                    conversations=[{"value": "A)" if slide else "B)"}],
                )
            )
    return queries


def test_slide_quota_and_checkpoint_replay():
    records = grade_queries()
    sampler = EffectiveBalancedSampler(
        records,
        seed=17,
        original_mix_by_family={"mcqa": 0.6},
        max_unit_repeats_per_epoch=1,
        min_group_size_for_label_balance=1,
    )
    draws = list(sampler)
    slides = [records[i]["image"][0] for i in draws]
    assert len(set(slides[:4])) == len(set(slides[4:])) == 4
    sampler.version = 1
    assert list(sampler)[4:12] == [23, 22, 23, 20, 21, 21, 20, 20]


def test_patient_units_and_distributed_batches(monkeypatch):
    records = Queries()
    for project in ("X", "Y"):
        for patient in ("1111", "2222", "3333"):
            for slide in range(4):
                records.append(
                    dict(
                        category="survival::os",
                        project=project,
                        image=[f"TCGA-AB-{patient}-{slide}.h5"],
                    )
                )
    records.pop()
    schedules = []
    for rank in (0, 1):
        monkeypatch.setattr(sampling, "get_dist_info", lambda: (rank, 2))
        sampler = EffectiveBalancedSampler(
            records,
            seed=42,
            batch_size=3,
            max_unit_repeats_per_epoch=1,
            mix_within_batch=False,
        )
        draws = list(sampler)
        assert len(draws) == len(sampler) == 12
        projects = [records[i]["project"] for i in draws]
        schedules.append(projects)
        for project in set(projects):
            patients = [
                records[i]["image"][0].split("-")[2]
                for i in draws
                if records[i]["project"] == project
            ]
            assert len(set(patients[:3])) == 3
        assert all(
            len(set(projects[start : start + 3])) == 1 for start in range(0, 12, 3)
        )
        assert len(EffectiveBalancedSampler(records, round_up=False)) == 12 - rank
        assert list(EffectiveBalancedSampler(Queries())) == []
    assert schedules[0] == schedules[1]


def test_index_reuse_and_recovery(tmp_path):
    records = grade_queries()

    def epoch(size):
        return list(
            EffectiveBalancedSampler(
                records, seed=13, cache_dir=tmp_path, batch_size=size, round_up=False
            )
        )

    with ThreadPoolExecutor(2) as workers:
        first, second = workers.map(epoch, [2, 5])
    assert first == second
    (index,) = tmp_path.rglob("*.npz")
    index.write_bytes(b"incomplete")
    assert epoch(2) == first


def test_regression_subfamily_budget_and_tiny_cap():
    categories = [
        "regression::rna_small",
        "regression::rna_large",
        "regression::protein_x",
    ]
    sizes = np.array([1, 4, 1], dtype=float)
    cdf = sampling._group_cdf(
        categories, sizes, 1.0, 0.5, 2, 0.1, {"RNA": 1, "protein": 3}
    )
    np.testing.assert_allclose(np.diff([0, *cdf]) / cdf[-1], [0.025, 0.225, 0.75])

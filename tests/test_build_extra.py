import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _mod():
    spec = importlib.util.spec_from_file_location("build_extra", os.path.join(ROOT, "scripts", "build_extra.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _listing():
    hard = _mod().HARD
    listing = {g: [f"{g}_{i}.jpg" for i in range(40)] for g in hard}
    # ảnh trùng giữa nhóm khó, như CCPD thật
    for i in range(15):
        listing["challenge"].append(f"blur_{i}.jpg")
        listing["tilt"].append(f"fn_{i}.jpg")
    listing["base"] = [f"base_{i}.jpg" for i in range(100)]
    listing["np"] = [f"np_{i}.jpg" for i in range(20)]
    return listing


def test_group_pool_multilabel():
    tags = _mod().group_pool(_listing())
    assert tags["blur_3.jpg"] == {"blur", "challenge"}
    assert tags["fn_20.jpg"] == {"fn"}
    assert len(tags) == 7 * 40 + 100 + 20


def test_select_splits_disjoint_and_quota():
    m = _mod()
    tags = m.group_pool(_listing())
    split = m.select_splits(tags, test_per_group=10, test_base=30, test_np=5,
                            train_per_group=12, train_base=40, train_total=150)
    test = {n for n, s in split.items() if s == "test_ck"}
    train = {n for n, s in split.items() if s == "train_ck"}
    assert not test & train
    for g in m.HARD:
        assert sum(1 for n in test if g in tags[n]) >= 10
        assert sum(1 for n in train if g in tags[n]) >= 12
    assert sum(1 for n in test if tags[n] == {"base"}) == 30
    assert sum(1 for n in test if "np" in tags[n]) == 5
    assert not any("np" in tags[n] for n in train)
    assert len(train) == 150


def test_select_splits_deterministic():
    m = _mod()
    tags = m.group_pool(_listing())
    args = dict(test_per_group=10, test_base=30, test_np=5, train_per_group=12, train_base=40, train_total=150)
    assert m.select_splits(tags, **args) == m.select_splits(dict(reversed(list(tags.items()))), **args)

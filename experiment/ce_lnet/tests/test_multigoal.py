"""Multi-goal reader (ce_ibvs/multigoal.py), NumPy + h5py only:  python tests/test_multigoal.py"""
import os
import pickle
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import h5py
import numpy as np

from ce_ibvs.geometry import DEFAULT_INTRINSICS, pixel_to_feature, pixel_to_uv
from ce_ibvs.multigoal import MultiGoalStore, peek

TMP = tempfile.mkdtemp()


def make_file(name, G=4, per_run=20, CAP=10, seed=0, goal_s=True, empty_goals=False, zero_images=False):
    """A file with the layout written by build_labels_multi_fixed.py (images shrunk to 8x8)."""
    rng = np.random.default_rng(seed)
    N = 3 * per_run
    run_of = np.repeat(np.arange(3), per_run).astype(np.int32)
    goal_src = [0, 5, per_run, 2 * per_run]                                  # pooled index of each goal's source sample
    spec = ["0:orig", "0:sample:5", "1:orig", "2:orig"][:G]
    valid = rng.random((G, N, CAP)) > 0.5
    delta = rng.normal(size=(G, N, 6)).astype(np.float32) * 0.05
    for g in range(G):
        delta[g, goal_src[g]] = 0.0                                          # a goal compared with itself
    d = dict(
        images=(rng.integers(1, 255, (N, 19, 3, 8, 8), dtype=np.uint8) if not zero_images else np.zeros((N, 19, 3, 8, 8), np.uint8)),
        run_of=run_of, delta=delta, delta_goal=-delta, valid=valid,
        s=rng.normal(size=(G, N, CAP, 2)).astype(np.float32), uv=rng.uniform(-1, 1, (G, N, CAP, 2)).astype(np.float32),
        eye_idx=rng.integers(0, 19, (G, N, CAP)).astype(np.int32))
    gm = dict(goal_images=rng.integers(1, 255, (G, 19, 3, 8, 8), dtype=np.uint8), goal_uv=rng.uniform(-1, 1, (G, CAP, 2)).astype(np.float32),
              goal_valid=rng.random((G, CAP)) > 0.3, goal_eye_idx=rng.integers(0, 19, (G, CAP)).astype(np.int32),
              goal_L=rng.normal(size=(G, CAP, 2, 6)).astype(np.float32))
    if goal_s:
        gm["goal_s"] = rng.normal(size=(G, CAP, 2)).astype(np.float32)
    if empty_goals:
        gm = {k: v[:0] for k, v in gm.items()}                               # the original script left them empty
    path = os.path.join(TMP, name)
    with h5py.File(path, "w") as f:
        for k, v in {**d, **gm}.items():
            f.create_dataset(k, data=v)
        f.create_dataset("goal_spec", data=np.array(spec, dtype=h5py.string_dtype()))
    return path, d, gm


def expected_pairs(d, min_valid=4, min_disp=1e-3):
    dl = np.linalg.norm(d["delta"], axis=-1)
    return np.argwhere((d["valid"].sum(-1) >= min_valid) & (dl > min_disp))


def test_peek_and_pair_selection_and_items():
    p, d, gm = make_file("a.h5")
    info = peek(p)
    assert info == dict(multi=True, G=4, N=60, CAP=10, runs=[0, 1, 2])
    st = MultiGoalStore([p], verbose=False)
    exp = expected_pairs(d)
    assert st.n_pairs == len(exp) > 50
    assert not any(((exp[:, 0] == g) & (exp[:, 1] == n)).any() for g, n in [(0, 0), (1, 5), (2, 20), (3, 40)])   # goal vs itself dropped
    for i in [0, 7, st.n_pairs // 2, st.n_pairs - 1]:
        g, n = exp[i]
        it = st.get(i)
        assert np.array_equal(it["images"], d["images"][n]) and np.array_equal(it["valid"], d["valid"][g, n])
        assert np.allclose(it["s"], d["s"][g, n]) and np.allclose(it["uv"], d["uv"][g, n]) and np.array_equal(it["eye_idx"], d["eye_idx"][g, n])
        assert np.allclose(it["delta"], d["delta"][g, n]) and np.allclose(it["delta_goal"], d["delta_goal"][g, n])
        assert np.allclose(it["s_star"], gm["goal_s"][g]) and np.allclose(it["goal_uv"], gm["goal_uv"][g])
        assert np.array_equal(it["goal_images"], gm["goal_images"][g]) and np.allclose(it["L_star"], gm["goal_L"][g])
        assert it["eye_idx"].dtype == np.int64 and it["valid"].dtype == bool
    sc = st.l_scale()
    assert sc.shape == (6,) and sc[0] == sc[1] == sc[2] and sc[3] == sc[4] == sc[5]


def test_distance_filters():
    p, d, _ = make_file("b.h5", seed=1)
    base = MultiGoalStore([p], verbose=False).n_pairs
    t = MultiGoalStore([p], max_trans=0.05, verbose=False)
    r = MultiGoalStore([p], max_rot_deg=3.0, verbose=False)
    assert t.n_pairs < base and r.n_pairs < base
    assert (np.linalg.norm(t.delta[:, :3], axis=1) <= 0.05 + 1e-6).all()
    assert (np.linalg.norm(r.delta[:, 3:], axis=1) <= np.deg2rad(3.0) + 1e-6).all()


def test_run_split_has_no_leakage():
    p, d, _ = make_file("c.h5", seed=2)
    goal_run = np.array([0, 0, 1, 2])
    for runs in ([0], [1, 2], [2]):
        st = MultiGoalStore([p], runs=runs, verbose=False)
        n = st.pair_n
        assert np.isin(d["run_of"][n], runs).all()                           # every image belongs to the selected runs
        g = st.pair_goal
        assert np.isin(goal_run[g], runs).all()                              # ... and so does every goal
    tr = MultiGoalStore([p], runs=[0, 1], verbose=False)
    va = MultiGoalStore([p], runs=[2], verbose=False)
    assert not set(tr.pair_n.tolist()) & set(va.pair_n.tolist())             # no image shared between train and validation


def test_several_scenes_are_padded_and_offset():
    pa, da, ga = make_file("s1.h5", CAP=10, seed=3)
    pb, db, gb = make_file("s2.h5", CAP=8, seed=4)
    st = MultiGoalStore([pa, pb], verbose=False)
    ea, eb = expected_pairs(da), expected_pairs(db)
    assert st.n_pairs == len(ea) + len(eb) and st.cap == 10
    assert st.s.shape[1] == st.valid.shape[1] == st.goal_uv.shape[1] == st.goal_L.shape[1] == 10
    i = len(ea) + 3                                                           # a pair of the second scene (padded 8 -> 10)
    it = st.get(i)
    g, n = eb[3]
    assert st.pair_file[i] == 1 and st.pair_goal[i] == 4 + g                 # global goal index = offset + local index
    assert np.allclose(it["s"][:8], db["s"][g, n]) and not it["s"][8:].any() and not it["valid"][8:].any()
    assert np.array_equal(it["images"], db["images"][n]) and np.allclose(it["s_star"][:8], gb["goal_s"][g])
    # a validation store padded to the capacity of the training one
    assert MultiGoalStore([pb], pad_to=10, verbose=False).cap == 10


def test_goal_s_is_derived_when_absent():
    p, d, gm = make_file("d.h5", goal_s=False, seed=5)
    st = MultiGoalStore([p], intrinsics=DEFAULT_INTRINSICS, verbose=False)
    u, v = 60.0, 30.0
    uv = pixel_to_uv(u, v, DEFAULT_INTRINSICS)
    s = pixel_to_feature(u, v, DEFAULT_INTRINSICS, mirror=True)
    derived = (-uv * np.array([DEFAULT_INTRINSICS[2] / DEFAULT_INTRINSICS[0], DEFAULT_INTRINSICS[3] / DEFAULT_INTRINSICS[1]])).astype(np.float32)
    assert np.allclose(derived, s, atol=1e-6)                                # same formula as the controller convention
    assert np.allclose(st.goal_s[0, :10], -gm["goal_uv"][0] * np.array([DEFAULT_INTRINSICS[2] / DEFAULT_INTRINSICS[0]] * 2), atol=1e-6)
    try:
        MultiGoalStore([p], verbose=False)
        raise AssertionError("should need intrinsics")
    except ValueError as e:
        assert "intrinsics" in str(e)


def expect_error(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), str(e)
        return
    raise AssertionError("no error raised, expected: " + text)


def test_clear_errors_for_bad_files():
    p, _, _ = make_file("e.h5", empty_goals=True)
    expect_error(lambda: MultiGoalStore([p], verbose=False), "EMPTY")
    p, _, _ = make_file("f.h5", zero_images=True)
    expect_error(lambda: MultiGoalStore([p], verbose=False), "zeros")
    p, _, _ = make_file("g.h5")
    expect_error(lambda: MultiGoalStore([p], min_valid=999, verbose=False), "no (goal, sample) pair")


def test_pickle_roundtrip_for_worker_processes():
    p, d, _ = make_file("h.h5", seed=6)
    st = MultiGoalStore([p], verbose=False)
    st.get(0)                                                                # opens the file handle
    st2 = pickle.loads(pickle.dumps(st))                                     # handles are dropped, reopened lazily
    assert st2._h == {} and np.array_equal(st2.get(1)["images"], st.get(1)["images"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)

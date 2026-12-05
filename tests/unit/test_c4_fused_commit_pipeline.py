# SPDX-License-Identifier: Apache-2.0
"""C4 fused commit pipeline (GPU): tiled Mobius + coset-row LDE + batched coset leaves are bit-identical to the
reference zero-padded length-8N NTT path and to the per-request interleaved Merkle leaves."""
import numpy as np
import pytest

from prover.fpn_prover.backend import cuda_engine as CE
from prover.fpn_prover.backend.field import P


@pytest.fixture(scope="module")
def cp():
    return pytest.importorskip("cupy")


@pytest.fixture(scope="module")
def eng(cp):
    try:
        return CE.CudaEngine()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no CUDA device: {exc}")


@pytest.mark.parametrize("log_n,batch", [(10, 1), (11, 3), (13, 2), (16, 1), (17, 4), (20, 2)])
def test_fused_lde_matches_reference(cp, eng, log_n, batch):
    rng = np.random.default_rng(log_n * 31 + batch)
    cells = rng.integers(0, P, size=(batch, 1 << log_n, 3), dtype=np.uint64)
    cells[:, :5] = np.array([0, 1, P - 1], dtype=np.uint64)     # edge limbs
    d = cp.asarray(cells)
    ref = CE._encode_lde_reference(eng, d)
    got = CE._encode_lde_cuda(eng, d)
    assert got.shape == ref.shape
    assert bool(cp.all(got == ref))
    # single-request entry point routes through the same kernels
    one = CE.encode_codeword_dev(eng, d[0])
    assert bool(cp.all(one == ref[0]))


@pytest.mark.parametrize("log_n,batch", [(10, 1), (12, 3)])
def test_batched_leaves_match_interleaved_and_single_trees(cp, eng, log_n, batch):
    rng = np.random.default_rng(7 + log_n)
    cells = cp.asarray(rng.integers(0, P, size=(batch, 1 << log_n, 3), dtype=np.uint64))
    codes = CE.encode_codeword_batch_dev(eng, cells)
    levels = CE.build_batched_coset_merkle_trees(eng, codes)
    for b in range(batch):
        single = CE.merkle_levels_dev(eng, codes[b])
        assert len(single) == len(levels)
        for lv_b, lv_s in zip(levels, single):
            assert bool(cp.all(lv_b[b] == lv_s))


def test_device_group_assembly_matches_host_layout(cp, eng):
    from prover.fpn_prover.backend import folded_engine as FE
    from prover.fpn_prover.backend import multi_pcs as MP
    from prover.fpn_prover.circuit import dsl as Z
    rng = np.random.default_rng(5)
    ng, queries = 14, 128
    vecs = []
    v0 = Z.Vec(0, "b_i16", 12, 3000, 1)
    v0.vals = rng.integers(-2000, 2000, size=2900).astype(np.int16)        # n_raw < content: zero gap
    v1 = Z.Vec(1, "b_u64", 11, 2048 - 64, 1)
    v1.vals = rng.integers(0, P, size=2048 - 64, dtype=np.uint64)
    v2 = Z.Vec(2, "ext", 10, 900, 1)
    v2.is_ext = True
    v2.vals = rng.integers(0, P, size=(3, 900), dtype=np.uint64)
    v3 = Z.Vec(3, "b_i64", 9, 480, 1)
    v3.vals = rng.integers(-(1 << 40), 1 << 40, size=480).astype(np.int64)
    items = [(v0, 0), (v1, 4096), (v2, 6144), (v3, 7168)]
    dev_fn = FE._device_group_assembler(items, ng, queries, eng)
    cells = cp.asnumpy(dev_fn())
    again = cp.asnumpy(dev_fn())
    np.testing.assert_array_equal(cells, again)                             # deterministic regeneration
    part = cp.asnumpy(dev_fn(5000, 1500))
    np.testing.assert_array_equal(part, cells[5000:6500])                   # sliced regeneration
    assert int(cells.max()) < P
    host = FE._materialize_group_cells(items, 1 << ng)
    for v, off in items:
        sz = 1 << v.nbits
        nd = min(v.vals.shape[-1], v.content)
        np.testing.assert_array_equal(cells[off:off + nd], host[off:off + nd])          # exact data
        np.testing.assert_array_equal(cells[off + nd:off + v.content], 0)               # zero gap
        tail = cells[off + v.content:off + sz]
        assert len(tail) == 0 or np.count_nonzero(tail) > 0.99 * tail.size              # uniform blinding
    np.testing.assert_array_equal(cells[7680:(1 << ng) - MP.tail_len_for(queries)], 0)  # unused capacity
    pcs_tail = cells[(1 << ng) - MP.tail_len_for(queries):]
    assert np.count_nonzero(pcs_tail) > 0.99 * pcs_tail.size
    # top bit of the reduced limbs is balanced (uniform over F_p)
    frac = float((pcs_tail.ravel() >> np.uint64(63)).mean())
    assert 0.4 < frac < 0.6, frac


def test_fold_multi_and_eq_table_batch_match_single_kernels(cp, eng):
    from prover.fpn_prover.backend import field_gpu as FG
    rng = np.random.default_rng(11)
    B = 3
    rs = [tuple(int(x) for x in rng.integers(0, P, size=3, dtype=np.uint64)) for _ in range(B)]
    tabs = [cp.asarray(rng.integers(0, P, size=(B, 3, n), dtype=np.uint64)) for n in (2, 8, 64, 2, 1024)]
    got = FG.GpuBackend.fold_multi(tabs, rs)
    for t, g in zip(tabs, got):
        assert bool(cp.all(g == FG.GpuBackend.fold_batch(t, rs)))
    pts = [[tuple(int(x) for x in rng.integers(0, P, size=3, dtype=np.uint64)) for _ in range(9)] for _ in range(B)]
    eb = FG.GpuBackend.eq_table_batch(pts)
    for b in range(B):
        assert bool(cp.all(eb[b] == FG.GpuBackend.eq_table(pts[b])))

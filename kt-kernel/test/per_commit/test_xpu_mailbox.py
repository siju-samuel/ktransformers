#!/usr/bin/env python
# coding=utf-8
"""GPU-initiated CPU expert hand-off for Intel XPU (kt_kernel.kt_xpu_mailbox).

A dispatch kernel writes a layer's tokens and routing into a mailbox, a CPU proxy thread runs the layer's CPU
experts through MOE.forward_entry(), and a combine kernel waits for the answer and adds it to the GPU output. The
test checks, for both placements of the completion word (KT_XPU_MAILBOX_DONE=device|host):

* every round trip returns exactly the output of a direct kt-kernel forward on the same inputs;
* the exchange records into an XPU graph and stays correct over many replays with changing inputs;
* no wait timed out and no CPU step failed.

And how a request fails: a timeout or a failing CPU forward adds nothing to the GPU output, refuses
the hand-offs after it until reset(), and makes check() raise; two same-shaped models keep their
own weights; a layer's capacity is enforced at dispatch and at the native entry point.

Requires an XPU build of the extension with the mailbox module (icpx), an Intel GPU and an AMX CPU.
"""

import ctypes
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=120, suite="default")

_SKIP = None
try:
    import torch
    import kt_kernel

    kt_kernel_ext = kt_kernel.kt_kernel_ext
    from kt_kernel import kt_xpu_mailbox  # noqa: E402

    if not (getattr(torch, "xpu", None) and torch.xpu.is_available()):
        _SKIP = "no Intel GPU visible to torch"
    elif not hasattr(kt_kernel_ext.moe, "AMXBF16_MOE"):
        _SKIP = "kt_kernel built without AMX BF16"
except Exception as e:  # noqa: BLE001
    _SKIP = f"kt_xpu_mailbox unavailable: {type(e).__name__}: {e}"

pytestmark = pytest.mark.skipif(_SKIP is not None, reason=_SKIP or "")

E, K, H, I = 16, 4, 1024, 768


class _Layer:
    """A small BF16 MoE layer on the CPU with seeded random weights."""

    def __init__(self, seed, max_len=16):
        g = torch.Generator().manual_seed(seed)
        self.gate = (torch.randn((E, I, H), generator=g) / 10).to(torch.bfloat16).contiguous()
        self.up = (torch.randn((E, I, H), generator=g) / 10).to(torch.bfloat16).contiguous()
        self.down = (torch.randn((E, H, I), generator=g) / 10).to(torch.bfloat16).contiguous()
        self.cpu = kt_kernel_ext.CPUInfer(32)
        cfg = kt_kernel_ext.moe.MOEConfig(E, K, H, I, 0)
        cfg.max_len = max_len
        cfg.gate_proj, cfg.up_proj, cfg.down_proj = self.gate.data_ptr(), self.up.data_ptr(), self.down.data_ptr()
        cfg.gate_scale = cfg.up_scale = cfg.down_scale = 0
        cfg.pool = self.cpu.backend_
        self.moe = kt_kernel_ext.moe.AMXBF16_MOE(cfg)
        p2l = torch.arange(E, dtype=torch.int64)
        self.cpu.submit(self.moe.load_weights_task(p2l.data_ptr()))
        self.cpu.sync()

    def direct(self, x, ids, w):
        """Reference: kt-kernel's own forward on host copies of the inputs."""
        q = x.shape[0]
        xc, ic, wc = x.cpu().contiguous(), ids.cpu().to(torch.int64).contiguous(), w.cpu().contiguous()
        y = torch.empty((q, H), dtype=torch.bfloat16)
        bsz = torch.tensor([q], dtype=torch.int32)
        self.cpu.submit(
            self.moe.forward_task(bsz.data_ptr(), K, ic.data_ptr(), wc.data_ptr(), xc.data_ptr(), y.data_ptr(), False)
        )
        self.cpu.sync()
        return y


def _inputs(g, q, dev):
    x = (torch.randn((q, H), generator=g) / 100).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(q)])
    w = torch.softmax(torch.rand((q, K), generator=g), dim=-1)
    return x.to(dev), ids.to(dev), w.to(dev)


@pytest.fixture(params=["device", "host"])
def mailbox(request, monkeypatch):
    # The placement is read when a mailbox is created; a new shape forces a new mailbox per placement.
    monkeypatch.setenv("KT_XPU_MAILBOX_DONE", request.param)
    dev = torch.device("xpu", 0)
    max_tokens = 8 if request.param == "device" else 9
    box = kt_xpu_mailbox.create(torch.xpu.current_stream(dev).sycl_queue, max_tokens, H, K)
    layer = _Layer(seed=1 if request.param == "device" else 2)
    handle = kt_xpu_mailbox.register_layer(box, layer.moe)
    kt_xpu_mailbox.check(box)  # an earlier test must not leave the mailbox failed
    yield box, handle, layer, dev, request.param
    kt_xpu_mailbox.release(box, handle)
    torch.xpu.synchronize()
    kt_xpu_mailbox.reset(box)  # a failed test must not fail the ones after it


def _round_trip(box, handle, x, ids, w, y, queue, max_polls=4_000_000):
    kt_xpu_mailbox.dispatch(
        queue, box, handle, x.data_ptr(), ids.data_ptr(), 8 * ids.element_size(), w.data_ptr(), x.shape[0]
    )
    kt_xpu_mailbox.combine(queue, box, y.data_ptr(), x.shape[0], max_polls)


def _same(y, want):
    return torch.equal(y.cpu().view(torch.int16), want.view(torch.int16))


def _failures(box):
    """(timeouts, CPU errors) so far. The counters are cumulative and a mailbox outlives a test (there is one
    per context and shape), so each test compares against the values it started with."""
    st = kt_xpu_mailbox.stats(box)
    return st["timeouts"], st["errors"]


@pytest.mark.xpu
def test_round_trips_match_direct_forward(mailbox):
    box, handle, layer, dev, where = mailbox
    failures0 = _failures(box)
    stats = kt_xpu_mailbox.stats(box)
    assert stats["done_on_device"] == (1 if where == "device" else 0)
    g = torch.Generator().manual_seed(7)
    q_ = torch.xpu.current_stream(dev).sycl_queue
    for it in range(40):
        q = 1 + it % 4
        x, ids, w = _inputs(g, q, dev)
        y = torch.zeros((q, H), dtype=torch.bfloat16, device=dev)
        _round_trip(box, handle, x, ids, w, y, q_)
        torch.xpu.synchronize()
        want = layer.direct(x, ids, w)
        assert _same(y, want), f"round trip {it} (q={q}) differs"
    kt_xpu_mailbox.check(box)
    assert _failures(box) == failures0, kt_xpu_mailbox.stats(box)


@pytest.mark.xpu
def test_round_trips_record_into_a_graph(mailbox):
    box, handle, layer, dev, _ = mailbox
    failures0 = _failures(box)
    g = torch.Generator().manual_seed(11)
    q = 2
    x, ids, w = _inputs(g, q, dev)
    y = torch.zeros((q, H), dtype=torch.bfloat16, device=dev)
    filler = torch.randn((H, H), device=dev, dtype=torch.bfloat16) / 100
    side = torch.empty((q, H), device=dev, dtype=torch.bfloat16)
    _round_trip(box, handle, x, ids, w, y, torch.xpu.current_stream(dev).sycl_queue)  # eager, on its own slot
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        gq = torch.xpu.current_stream(dev).sycl_queue
        y.zero_()
        _round_trip(box, handle, x, ids, w, y, gq)
        side.copy_(x @ filler)  # GPU work recorded between round trips
    torch.xpu.synchronize()
    served0 = kt_xpu_mailbox.stats(box)["served"]
    replays = 30
    for r in range(replays):
        nx, nids, nw = _inputs(g, q, dev)
        x.copy_(nx)
        ids.copy_(nids)
        w.copy_(nw)
        graph.replay()
        torch.xpu.synchronize()
        want = layer.direct(x, ids, w)
        assert _same(y, want), f"replay {r} differs"
    kt_xpu_mailbox.check(box)
    st = kt_xpu_mailbox.stats(box)
    assert st["served"] - served0 == replays, st
    assert _failures(box) == failures0, st
    assert st["slots"] >= 2, "the capture queue must have its own slot, apart from the eager queue's"


@pytest.mark.xpu
def test_two_same_shaped_models_keep_their_own_weights(mailbox):
    box, handle, layer, dev, _ = mailbox
    other = _Layer(seed=99)
    other_handle = kt_xpu_mailbox.register_layer(box, other.moe)
    try:
        assert other_handle != handle
        assert kt_xpu_mailbox.register_layer(box, layer.moe) == handle  # the same layer again: same handle
        g = torch.Generator().manual_seed(5)
        q_ = torch.xpu.current_stream(dev).sycl_queue
        for it in range(6):
            for h, lyr in ((handle, layer), (other_handle, other)):
                x, ids, w = _inputs(g, 3, dev)
                y = torch.zeros((3, H), dtype=torch.bfloat16, device=dev)
                _round_trip(box, h, x, ids, w, y, q_)
                torch.xpu.synchronize()
                assert _same(y, lyr.direct(x, ids, w)), f"round {it}: handle {h} got another model's experts"
        kt_xpu_mailbox.check(box)
    finally:
        kt_xpu_mailbox.release(box, other_handle)


@pytest.mark.xpu
def test_forced_timeout_then_new_input_adds_nothing_until_reset(mailbox):
    box, handle, layer, dev, _ = mailbox
    g = torch.Generator().manual_seed(21)
    q_ = torch.xpu.current_stream(dev).sycl_queue
    timeouts0 = kt_xpu_mailbox.stats(box)["timeouts"]
    sentinel = torch.full((2, H), 1.5, dtype=torch.bfloat16, device=dev)

    # max_polls=0: the GPU gives up at once while the CPU is still working on the request.
    x, ids, w = _inputs(g, 2, dev)
    y = sentinel.clone()
    _round_trip(box, handle, x, ids, w, y, q_, max_polls=0)
    # A different input right behind it, on the same slot, with a normal wait.
    x2, ids2, w2 = _inputs(g, 2, dev)
    y2 = sentinel.clone()
    _round_trip(box, handle, x2, ids2, w2, y2, q_)
    torch.xpu.synchronize()
    assert torch.equal(y, sentinel), "a timed-out request must not add the CPU output (late or stale)"
    assert torch.equal(y2, sentinel), "a request after a failure must be refused, not served from the busy slot"
    with pytest.raises(RuntimeError, match="hand-off failed"):
        kt_xpu_mailbox.check(box)
    st = kt_xpu_mailbox.stats(box)
    assert st["timeouts"] == timeouts0 + 1 and st["refused"] >= 1, st

    kt_xpu_mailbox.reset(box)
    kt_xpu_mailbox.check(box)
    x3, ids3, w3 = _inputs(g, 2, dev)
    y3 = torch.zeros((2, H), dtype=torch.bfloat16, device=dev)
    _round_trip(box, handle, x3, ids3, w3, y3, q_)
    torch.xpu.synchronize()
    assert _same(y3, layer.direct(x3, ids3, w3)), "the first request after reset() got a stale answer"
    kt_xpu_mailbox.check(box)


class _FailingLayer:
    """Registers a C entry point that fails like a forward that threw."""

    def __init__(self, capacity):
        self.capacity = capacity

    def forward_entry(self):
        return kt_xpu_mailbox._failing_entry(self.capacity, H, K)


@pytest.mark.xpu
def test_failing_cpu_forward_fails_the_request(mailbox):
    box, handle, layer, dev, _ = mailbox
    bad = kt_xpu_mailbox.register_layer(box, _FailingLayer(8))
    try:
        g = torch.Generator().manual_seed(31)
        q_ = torch.xpu.current_stream(dev).sycl_queue
        timeouts0, errors0 = _failures(box)
        x, ids, w = _inputs(g, 2, dev)
        sentinel = torch.full((2, H), -2.0, dtype=torch.bfloat16, device=dev)
        y = sentinel.clone()
        _round_trip(box, bad, x, ids, w, y, q_)
        torch.xpu.synchronize()
        assert torch.equal(y, sentinel), "a failed CPU forward must add nothing, not zeros or stale output"
        with pytest.raises(RuntimeError, match="failed \\(status 2\\)"):
            kt_xpu_mailbox.check(box)
        st = kt_xpu_mailbox.stats(box)
        assert _failures(box) == (timeouts0, errors0 + 1) and st["cpu_errors_seen"] >= 1, st
        kt_xpu_mailbox.reset(box)
        y = torch.zeros((2, H), dtype=torch.bfloat16, device=dev)
        _round_trip(box, handle, x, ids, w, y, q_)
        torch.xpu.synchronize()
        assert _same(y, layer.direct(x, ids, w))
        kt_xpu_mailbox.check(box)
    finally:
        kt_xpu_mailbox.release(box, bad)


@pytest.mark.xpu
def test_layer_capacity_is_enforced_with_a_larger_mailbox():
    dev = torch.device("xpu", 0)
    q_ = torch.xpu.current_stream(dev).sycl_queue
    box = kt_xpu_mailbox.create(q_, 12, H, K)  # takes more tokens than the layer below
    layer = _Layer(seed=3, max_len=8)
    fn, obj, capacity, hidden, topk = layer.moe.forward_entry()
    assert (capacity, hidden, topk) == (8, H, K)
    handle = kt_xpu_mailbox.register_layer(box, layer.moe)
    try:
        g = torch.Generator().manual_seed(41)
        x, ids, w = _inputs(g, 8, dev)  # at the layer's limit
        y = torch.zeros((8, H), dtype=torch.bfloat16, device=dev)
        _round_trip(box, handle, x, ids, w, y, q_)
        torch.xpu.synchronize()
        assert _same(y, layer.direct(x, ids, w))

        served = kt_xpu_mailbox.stats(box)["served"]
        x9, ids9, w9 = _inputs(g, 9, dev)  # one row over it
        with pytest.raises(ValueError, match="outside \\[1, 8\\]"):
            kt_xpu_mailbox.dispatch(
                q_, box, handle, x9.data_ptr(), ids9.data_ptr(), 8 * ids9.element_size(), w9.data_ptr(), 9
            )
        torch.xpu.synchronize()
        assert kt_xpu_mailbox.stats(box)["served"] == served, "a refused dispatch must not reach the CPU"
        kt_xpu_mailbox.check(box)
    finally:
        kt_xpu_mailbox.release(box, handle)

    # The native entry point checks too, without touching the output: it is the last line of defence.
    entry = ctypes.CFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    )(fn)
    xc = x9.cpu().contiguous()
    ic = ids9.cpu().to(torch.int64).contiguous()
    wc = w9.cpu().contiguous()
    out = torch.full((9, H), 7.0, dtype=torch.bfloat16)
    for qlen, k, status in ((9, K, 1), (8, K + 1, 1), (0, K, 1)):
        n = ctypes.c_int(qlen)
        assert entry(obj, ctypes.byref(n), k, ic.data_ptr(), wc.data_ptr(), xc.data_ptr(), out.data_ptr()) == status
        assert bool((out == 7.0).all()), f"qlen={qlen}, k={k}: a rejected call must not write the output"
    n = ctypes.c_int(8)
    assert entry(obj, ctypes.byref(n), K, ic.data_ptr(), wc.data_ptr(), xc.data_ptr(), out.data_ptr()) == 0
    assert _same(out[:8], layer.direct(x9[:8], ids9[:8], w9[:8]))


@pytest.mark.xpu
def test_registration_and_queue_usage_are_checked(mailbox):
    box, handle, layer, dev, _ = mailbox
    q_ = torch.xpu.current_stream(dev).sycl_queue

    class WrongShape:
        def forward_entry(self):
            return kt_xpu_mailbox._failing_entry(8, H + 1, K)

    with pytest.raises(ValueError, match="hidden size"):
        kt_xpu_mailbox.register_layer(box, WrongShape())
    with pytest.raises(ValueError, match="registered handle"):
        kt_xpu_mailbox.dispatch(q_, box, 12345, 0, 0, 64, 0, 1)
    y = torch.zeros((2, H), dtype=torch.bfloat16, device=dev)
    with pytest.raises(RuntimeError, match="without a dispatch"):
        kt_xpu_mailbox.combine(q_, box, y.data_ptr(), 2, 1000)
    g = torch.Generator().manual_seed(51)
    x, ids, w = _inputs(g, 2, dev)
    kt_xpu_mailbox.dispatch(q_, box, handle, x.data_ptr(), ids.data_ptr(), 8 * ids.element_size(), w.data_ptr(), 2)
    with pytest.raises(RuntimeError, match="twice on one queue"):
        kt_xpu_mailbox.dispatch(q_, box, handle, x.data_ptr(), ids.data_ptr(), 8 * ids.element_size(), w.data_ptr(), 2)
    with pytest.raises(ValueError, match="after a dispatch"):
        kt_xpu_mailbox.combine(q_, box, y.data_ptr(), 1, 4_000_000)
    kt_xpu_mailbox.combine(q_, box, y.data_ptr(), 2, 4_000_000)
    torch.xpu.synchronize()
    assert _same(y, layer.direct(x, ids, w))
    kt_xpu_mailbox.check(box)


if __name__ == "__main__":
    if _SKIP:
        print(f"SKIP: {_SKIP}")
        sys.exit(0)
    sys.exit(pytest.main([__file__, "-q"]))

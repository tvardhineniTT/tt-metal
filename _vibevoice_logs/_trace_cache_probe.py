"""De-risk the Phase-2 core mechanism WITHOUT the model:

Can a captured trace accumulate a KV-cache IN PLACE across execute_trace replays,
using a masked-add write whose position comes from a staged one-hot buffer?

  cache = cache*(1 - onehot) + k_new*onehot   ; then copy back into the persistent cache
  per step: stage k_new + onehot (host->device copy into resident buffers), execute_trace

If rows 0,1,2 of the cache end up equal to the three staged tokens, the mechanism works and
the whole traceable-decode approach is viable with only basic elementwise ops (no sharded
decode stack, no paged caches, f32-exact)."""
import sys
import torch

sys.path.insert(0, "/local/ttuser/teja/tt-metal")
import ttnn

KV, HD, C = 2, 128, 128
_TILE = ttnn.TILE_LAYOUT
_DRAM = ttnn.DRAM_MEMORY_CONFIG


def _tt(t, d):
    return ttnn.from_torch(t.float().contiguous(), dtype=ttnn.float32, layout=_TILE, device=d, memory_config=_DRAM)


def _stage(host, buf):  # host->device copy into a resident buffer (allocation-free on device)
    src = ttnn.from_torch(host.float().contiguous(), dtype=ttnn.float32, layout=_TILE)
    ttnn.copy_host_to_device_tensor(src, buf)


def main():
    d = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=50_000_000)
    try:
        cache_buf = _tt(torch.zeros(1, KV, C, HD), d)
        k_new_buf = _tt(torch.zeros(1, KV, 1, HD), d)
        onehot_buf = _tt(torch.zeros(1, 1, C, 1), d)

        def _write_step():
            inv = ttnn.add(ttnn.multiply(onehot_buf, -1.0), 1.0)  # 1 - onehot, [1,1,C,1]
            kept = ttnn.multiply(cache_buf, inv)  # [1,KV,C,HD]
            written = ttnn.multiply(k_new_buf, onehot_buf)  # broadcast -> [1,KV,C,HD]
            new = ttnn.add(kept, written)
            ttnn.copy(new, cache_buf)  # in-place update of the persistent buffer

        # warmup (compile) then capture
        toks = [torch.randn(1, KV, 1, HD) for _ in range(3)]

        def onehot(pos):
            o = torch.zeros(1, 1, C, 1)
            o[0, 0, pos, 0] = 1.0
            return o

        _stage(toks[0], k_new_buf)
        _stage(onehot(0), onehot_buf)
        _write_step()  # compile
        ttnn.synchronize_device(d)
        # reset cache to zeros so the traced replays do the real writes
        ttnn.copy(_tt(torch.zeros(1, KV, C, HD), d), cache_buf)

        tid = ttnn.begin_trace_capture(d, cq_id=0)
        _write_step()
        ttnn.end_trace_capture(d, tid, cq_id=0)

        for pos in range(3):
            _stage(toks[pos], k_new_buf)
            _stage(onehot(pos), onehot_buf)
            ttnn.execute_trace(d, tid, cq_id=0, blocking=True)

        back = ttnn.to_torch(cache_buf).float()
        for pos in range(3):
            err = (back[:, :, pos : pos + 1, :] - toks[pos].reshape(1, KV, 1, HD)).abs().max().item()
            print(f"row {pos}: err={err:.3e}  OK={err < 1e-4}", flush=True)
        rest = back[:, :, 3:, :].abs().max().item()
        print(f"rows>=3 stay zero: max={rest:.3e}  OK={rest < 1e-4}", flush=True)
        ttnn.release_trace(d, tid)
    finally:
        ttnn.close_device(d)


if __name__ == "__main__":
    main()

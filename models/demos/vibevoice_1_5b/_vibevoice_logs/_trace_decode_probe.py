"""Phase 2 validation: a TRACED 28-layer LM decode step must reproduce the committed
eager fixed-capacity decode, at every position, with a single captured trace.

Reference  : eager decode using `update_cache` (the committed path, HF-validated @0.9999).
Under test : `write_onehot` masked-add decode captured ONCE as a trace and REPLAYED per step,
             feeding the changing RoPE / mask / one-hot / embed through RESIDENT buffers only
             (host->device copy, no device allocation in the loop).

Gate: PCC(traced_hidden, eager_hidden) >= 0.99 for every decode step, and no hang.
"""
import sys

import torch

sys.path.insert(0, "/local/ttuser/teja/tt-metal")
import ttnn
from models.demos.vibevoice_1_5b._stubs.qwen2_decoder_layer import build as build_layer
from models.demos.vibevoice_1_5b.tt._golden import reference as R

_TILE = ttnn.TILE_LAYOUT
_DRAM = ttnn.DRAM_MEMORY_CONFIG

L, K = 32, 4  # prompt tokens, decode steps to check


def _pcc(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def _tt(t, d):
    return ttnn.from_torch(t.float().contiguous(), dtype=ttnn.float32, layout=_TILE, device=d, memory_config=_DRAM)


def _stage(host, buf):
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(host.float().contiguous(), dtype=ttnn.float32, layout=_TILE), buf)


def main():
    model = R.load_reference_model()
    lm = model.model.language_model
    layers = list(lm.layers)
    NL = len(layers)
    hd = layers[0].self_attn.head_dim
    kv = layers[0].self_attn.k_proj.weight.shape[0] // hd
    H = lm.embed_tokens.weight.shape[1]
    inv_freq = lm.rotary_emb.inv_freq.detach().float()
    ascale = float(getattr(lm.rotary_emb, "attention_scaling", 1.0))
    eps = float(lm.norm.variance_epsilon)
    C = ((L + K + 8 + 31) // 32) * 32
    print(f"NL={NL} kv={kv} hd={hd} H={H} C={C}", flush=True)

    torch.manual_seed(0)
    prompt = torch.randn(1, L, H) * 0.1
    decs = [torch.randn(1, 1, H) * 0.1 for _ in range(K)]

    def rope(p0, T):
        pos = torch.arange(p0, p0 + T, dtype=torch.float32).unsqueeze(0)
        ang = torch.cat([torch.einsum("bt,d->btd", pos, inv_freq)] * 2, dim=-1)
        cos = (ang.cos() * ascale).reshape(1, 1, T, hd).contiguous()
        sin = (ang.sin() * ascale).reshape(1, 1, T, hd).contiguous()
        return cos, sin

    def causal(T):
        m = torch.triu(torch.full((T, T), -1e9), diagonal=1)
        return m.reshape(1, 1, T, T).contiguous()

    def dmask(p):  # decode: block capacity rows > p
        m = torch.zeros(C)
        m[p + 1 :] = -1e9
        return m.reshape(1, 1, 1, C).contiguous()

    d = ttnn.open_device(device_id=0, l1_small_size=24576, trace_region_size=200_000_000)
    try:
        fwds = [build_layer(d, ly) for ly in layers]
        fnw = ttnn.from_torch(
            lm.norm.weight.detach().float().reshape(1, 1, -1).contiguous(), dtype=ttnn.float32, layout=_TILE, device=d
        )

        def caches():
            return [(_tt(torch.zeros(1, kv, C, hd), d), _tt(torch.zeros(1, kv, C, hd), d)) for _ in range(NL)]

        def prefill(kvb):
            cos, sin = rope(0, L)
            h = _tt(prompt, d)
            ct, st, mt = _tt(cos, d), _tt(sin, d), _tt(causal(L), d)
            for i, f in enumerate(fwds):
                h = f(h, position_embeddings=(ct, st), attention_mask=mt, kv_buf=kvb[i], cache_pos=0)

        # ---------- reference: eager update_cache decode ----------
        kv_e = caches()
        prefill(kv_e)
        eager = []
        for s in range(K):
            p = L + s
            cos, sin = rope(p, 1)
            h = _tt(decs[s], d)
            ct, st, mt = _tt(cos, d), _tt(sin, d), _tt(dmask(p), d)
            for i, f in enumerate(fwds):
                h = f(h, position_embeddings=(ct, st), attention_mask=mt, kv_buf=kv_e[i], cache_pos=p)
            out = ttnn.rms_norm(h, epsilon=eps, weight=fnw, memory_config=_DRAM)
            eager.append(ttnn.to_torch(out).float())

        # ---------- under test: traced masked-add decode ----------
        kv_t = caches()
        prefill(kv_t)
        emb_b = _tt(torch.zeros(1, 1, H), d)
        cos_b, sin_b = _tt(torch.zeros(1, 1, 1, hd), d), _tt(torch.zeros(1, 1, 1, hd), d)
        mask_b = _tt(torch.zeros(1, 1, 1, C), d)
        oh_b = _tt(torch.zeros(1, 1, C, 1), d)
        out_b = _tt(torch.zeros(1, 1, H), d)

        def step():
            h = emb_b
            for i, f in enumerate(fwds):
                h = f(h, position_embeddings=(cos_b, sin_b), attention_mask=mask_b, kv_buf=kv_t[i], write_onehot=oh_b)
            ttnn.copy(ttnn.rms_norm(h, epsilon=eps, weight=fnw, memory_config=_DRAM), out_b)

        def onehot(p):
            o = torch.zeros(1, 1, C, 1)
            o[0, 0, p, 0] = 1.0
            return o

        def stage(s):
            p = L + s
            cos, sin = rope(p, 1)
            _stage(decs[s], emb_b)
            _stage(cos, cos_b)
            _stage(sin, sin_b)
            _stage(dmask(p), mask_b)
            _stage(onehot(p), oh_b)

        stage(0)
        step()  # compile (also writes row L; step-0 replay overwrites it identically)
        ttnn.synchronize_device(d)
        tid = ttnn.begin_trace_capture(d, cq_id=0)
        step()
        ttnn.end_trace_capture(d, tid, cq_id=0)

        traced = []
        for s in range(K):
            stage(s)
            ttnn.execute_trace(d, tid, cq_id=0, blocking=True)
            traced.append(ttnn.to_torch(out_b).float())
        ttnn.release_trace(d, tid)

        ok = True
        for s in range(K):
            pcc = _pcc(traced[s], eager[s])
            good = pcc >= 0.99
            ok = ok and good
            print(f"step {s} (pos {L+s}): PCC(traced, eager)={pcc:.6f}  OK={good}", flush=True)
        print(f"PHASE2_TRACE_DECODE {'PASS' if ok else 'FAIL'}", flush=True)
    finally:
        ttnn.close_device(d)


if __name__ == "__main__":
    main()

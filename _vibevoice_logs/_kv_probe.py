"""Probe ttnn.update_cache / fill_cache shape conventions for our batch-1 GQA
(kv_heads=2, head_dim=128). Goal: learn exactly how to write one token's K at a
given seq position into a fixed-capacity [1, kv_heads, C, head_dim] cache, in place."""
import sys
import torch

sys.path.insert(0, "/local/ttuser/teja/tt-metal")
import ttnn

KV, HD, C = 2, 128, 128


def _tt(t, d):
    return ttnn.from_torch(t.float().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=d)


def main():
    d = ttnn.open_device(device_id=0, l1_small_size=24576)
    try:
        # fixed-capacity cache, zeroed
        cache_host = torch.zeros(1, KV, C, HD)
        # ---- fill_cache: write a prompt block [1,KV,L,HD] at batch_idx=0 ----
        L = 40
        prompt = torch.randn(1, KV, L, HD)
        cache = _tt(cache_host, d)
        try:
            ttnn.fill_cache(cache, _tt(prompt, d), 0)
            back = ttnn.to_torch(cache).float()
            err = (back[:, :, :L, :] - prompt).abs().max().item()
            print(
                f"fill_cache([1,{KV},{C},{HD}], prompt[1,{KV},{L},{HD}], 0): filled_err={err:.3e}  OK={err<1e-3}",
                flush=True,
            )
        except Exception as e:
            print("fill_cache FAILED:", type(e).__name__, e, flush=True)

        # ---- update_cache: write ONE token's K at seq position t ----
        # Try convention A: input shaped [1, KV, 1, HD] (batch=1 in dim0, seq=1 in dim2)
        for shape_desc, mk in [
            ("[1,KV,1,HD]", lambda tok: tok.reshape(1, KV, 1, HD)),
            (
                "[1,KV,32,HD](row0)",
                lambda tok: torch.cat([tok.reshape(1, KV, 1, HD), torch.zeros(1, KV, 31, HD)], dim=2),
            ),
        ]:
            cache = _tt(cache_host, d)
            ttnn.fill_cache(cache, _tt(prompt, d), 0)
            t = L  # write new token at position L
            tok = torch.randn(1, KV, 1, HD)
            try:
                ttnn.update_cache(cache, _tt(mk(tok), d), t)
                back = ttnn.to_torch(cache).float()
                errt = (back[:, :, t : t + 1, :] - tok.reshape(1, KV, 1, HD)).abs().max().item()
                # also verify prefill block untouched
                errp = (back[:, :, :L, :] - prompt).abs().max().item()
                print(
                    f"update_cache in={shape_desc} @t={t}: token_err={errt:.3e} prompt_intact_err={errp:.3e} OK={errt<1e-3 and errp<1e-3}",
                    flush=True,
                )
            except Exception as e:
                print(f"update_cache in={shape_desc} FAILED:", type(e).__name__, str(e)[:160], flush=True)
    finally:
        ttnn.close_device(d)


if __name__ == "__main__":
    main()

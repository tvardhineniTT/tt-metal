# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Native TTNN port of `l_s_t_m` (hexgrad/Kokoro-82M
`predictor.text_encoder.lstms.0`, a single-layer bidirectional `nn.LSTM`).

Reference: `nn.LSTM(input_size=640, hidden_size=256, batch_first=True,
bidirectional=True)`. Returns `(output, (h_n, c_n))`; the PCC test compares the
`output` tensor `[B, T, 2*hidden]`.

Native ttnn: the LSTM is unrolled cell-by-cell —
`gate = xᵀWih + hᵀWhh + b`; `i/f/o = sigmoid`, `g = tanh`; `c = f·c + i·g`;
`h = o·tanh(c)` — forward and (if bidirectional) reverse directions concatenated.
All fp32 (HiFi4 matmuls) for a clean PCC.
"""

from __future__ import annotations

import ttnn

_DRAM = ttnn.DRAM_MEMORY_CONFIG


HF_MODEL_ID = "hexgrad/Kokoro-82M"


def build(device, torch_module):
    """Bind LSTM gate weights and return a native ttnn forward closure."""
    m = torch_module
    if int(getattr(m, "num_layers", 1)) != 1:
        raise RuntimeError("l_s_t_m native port supports a single LSTM layer only")
    H = int(m.hidden_size)
    bidirectional = bool(m.bidirectional)

    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    def _t(x):
        return ttnn.from_torch(
            x.contiguous().float(),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=_DRAM,
        )

    def _dir(suffix):
        wih = getattr(m, f"weight_ih_l0{suffix}").detach().float()  # [4H, in]
        whh = getattr(m, f"weight_hh_l0{suffix}").detach().float()  # [4H, H]
        bih = getattr(m, f"bias_ih_l0{suffix}").detach().float()
        bhh = getattr(m, f"bias_hh_l0{suffix}").detach().float()
        return {"wih_t": _t(wih.t()), "whh_t": _t(whh.t()), "bias": _t((bih + bhh).reshape(1, 1, -1))}

    fwd = _dir("")
    rev = _dir("_reverse") if bidirectional else None

    def _run_dir(xproj, whh_t, T, reverse):
        h = ttnn.zeros((1, 1, H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        c = ttnn.zeros((1, 1, H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        order = range(T - 1, -1, -1) if reverse else range(T)
        outs = {}
        for t in order:
            xp_t = ttnn.slice(xproj, [0, t, 0], [1, t + 1, 4 * H])
            gate = ttnn.add(xp_t, ttnn.matmul(h, whh_t, compute_kernel_config=compute_config))
            i = ttnn.sigmoid(ttnn.slice(gate, [0, 0, 0], [1, 1, H]))
            f = ttnn.sigmoid(ttnn.slice(gate, [0, 0, H], [1, 1, 2 * H]))
            g = ttnn.tanh(ttnn.slice(gate, [0, 0, 2 * H], [1, 1, 3 * H]))
            o = ttnn.sigmoid(ttnn.slice(gate, [0, 0, 3 * H], [1, 1, 4 * H]))
            c = ttnn.add(ttnn.multiply(f, c), ttnn.multiply(i, g))
            h = ttnn.multiply(o, ttnn.tanh(c))
            outs[t] = h
        return ttnn.concat([outs[t] for t in range(T)], dim=1, memory_config=_DRAM)

    def forward(x, *args, **kwargs):
        if not isinstance(x, ttnn.Tensor):
            x = _t(x)
        if x.get_dtype() != ttnn.float32:
            x = ttnn.typecast(x, ttnn.float32)
        # x: [B, T, in]
        T = int(x.shape[1])
        xproj_f = ttnn.linear(x, fwd["wih_t"], bias=fwd["bias"], compute_kernel_config=compute_config)
        hf = _run_dir(xproj_f, fwd["whh_t"], T, reverse=False)
        if not bidirectional:
            return hf
        xproj_r = ttnn.linear(x, rev["wih_t"], bias=rev["bias"], compute_kernel_config=compute_config)
        hr = _run_dir(xproj_r, rev["whh_t"], T, reverse=True)
        return ttnn.concat([hf, hr], dim=-1, memory_config=_DRAM)

    return forward


def l_s_t_m(*args, **kwargs):
    raise RuntimeError(
        "l_s_t_m requires build(device, torch_module) to bind trained weights; " "the bare callable has no parameters."
    )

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

import os

import ttnn

_DRAM = ttnn.DRAM_MEMORY_CONFIG


def _trace_capacity(T: int) -> int:
    """Fixed trace capacity for the unrolled LSTM, or 0 to keep the dynamic (non-trace) path.

    Opt-in via env so the default gate behaviour is byte-identical:
      - KOKORO_LSTM_TRACE_CAP=<int>  -> pad every LSTM to this absolute capacity
      - KOKORO_LSTM_TRACE_PAD=<int>  -> pad to T + this many frames (forces the reverse pass to
        traverse padded tail frames first — the exact condition that collapses an UNMASKED bi-LSTM)
    A capacity < T is ignored (never truncate real frames)."""
    cap = int(os.environ.get("KOKORO_LSTM_TRACE_CAP", "0") or "0")
    pad = int(os.environ.get("KOKORO_LSTM_TRACE_PAD", "0") or "0")
    if pad > 0:
        return T + pad
    if cap > T:
        return cap
    return 0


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

    def _cell(xp_t, h, c, whh_t):
        gate = ttnn.add(xp_t, ttnn.matmul(h, whh_t, compute_kernel_config=compute_config))
        i = ttnn.sigmoid(ttnn.slice(gate, [0, 0, 0], [1, 1, H]))
        f = ttnn.sigmoid(ttnn.slice(gate, [0, 0, H], [1, 1, 2 * H]))
        g = ttnn.tanh(ttnn.slice(gate, [0, 0, 2 * H], [1, 1, 3 * H]))
        o = ttnn.sigmoid(ttnn.slice(gate, [0, 0, 3 * H], [1, 1, 4 * H]))
        c_new = ttnn.add(ttnn.multiply(f, c), ttnn.multiply(i, g))
        h_new = ttnn.multiply(o, ttnn.tanh(c_new))
        return h_new, c_new

    def _run_dir(xproj, whh_t, T, reverse):
        h = ttnn.zeros((1, 1, H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        c = ttnn.zeros((1, 1, H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        order = range(T - 1, -1, -1) if reverse else range(T)
        outs = {}
        for t in order:
            xp_t = ttnn.slice(xproj, [0, t, 0], [1, t + 1, 4 * H])
            h, c = _cell(xp_t, h, c, whh_t)
            outs[t] = h
        return ttnn.concat([outs[t] for t in range(T)], dim=1, memory_config=_DRAM)

    def _run_dir_masked(xproj, whh_t, C, T_valid, reverse):
        """Fixed-capacity (trace-shaped) unrolled scan: run the SAME C cells every call and gate the
        state with a per-timestep validity mask m_t = (t < T_valid). On a padded frame the update is a
        no-op (state carries unchanged), so a reverse pass keeps the initial zero state until it reaches
        the true last frame T_valid-1 — reproducing the dynamic-length pass exactly, but with a
        capacity-fixed op sequence that CAN be trace-captured. m_t is a host scalar here (T_valid known
        per call); the trace version reads it from a resident T_valid buffer via ttnn.lt(t, T_valid)."""
        h = ttnn.zeros((1, 1, H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        c = ttnn.zeros((1, 1, H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        order = range(C - 1, -1, -1) if reverse else range(C)
        outs = {}
        for t in order:
            xp_t = ttnn.slice(xproj, [0, t, 0], [1, t + 1, 4 * H])
            h_cand, c_cand = _cell(xp_t, h, c, whh_t)
            # trace: replace host scalar with ttnn.lt(t, T_valid_buffer). KOKORO_LSTM_TRACE_NOMASK=1 is
            # a debug control that disables the mask to demonstrate the unmasked-padding PCC collapse.
            nomask = os.environ.get("KOKORO_LSTM_TRACE_NOMASK") == "1"
            m = 1.0 if (nomask or t < T_valid) else 0.0
            c = ttnn.add(ttnn.multiply(c_cand, m), ttnn.multiply(c, 1.0 - m))
            h = ttnn.add(ttnn.multiply(h_cand, m), ttnn.multiply(h, 1.0 - m))
            if t < T_valid:
                outs[t] = h
        return ttnn.concat([outs[t] for t in range(T_valid)], dim=1, memory_config=_DRAM)

    def _pad_seq(xproj, T, C, bias=None):
        # Default: pad the PROJECTED gate input with zeros (benign — a zero-input cell from zero state
        # is a fixed point). KOKORO_LSTM_TRACE_BIASPAD=1 instead fills padded gates with `bias`, which
        # emulates padding x BEFORE the linear (so the bias leaks into padded frames) — the realistic
        # trace scenario that pollutes an UNMASKED bidirectional backward pass.
        if bias is not None and os.environ.get("KOKORO_LSTM_TRACE_BIASPAD") == "1":
            ones = ttnn.ones((1, C - T, 4 * H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
            pad = ttnn.multiply(ones, bias)
        else:
            pad = ttnn.zeros((1, C - T, 4 * H), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
        return ttnn.concat([xproj, pad], dim=1, memory_config=_DRAM)

    def forward(x, *args, **kwargs):
        if not isinstance(x, ttnn.Tensor):
            x = _t(x)
        if x.get_dtype() != ttnn.float32:
            x = ttnn.typecast(x, ttnn.float32)
        # x: [B, T, in]
        T = int(x.shape[1])
        C = _trace_capacity(T)  # 0 => dynamic path (default); C>T => masked fixed-capacity path
        xproj_f = ttnn.linear(x, fwd["wih_t"], bias=fwd["bias"], compute_kernel_config=compute_config)
        if C:
            xproj_f = _pad_seq(xproj_f, T, C, bias=fwd["bias"])
            hf = _run_dir_masked(xproj_f, fwd["whh_t"], C, T, reverse=False)
        else:
            hf = _run_dir(xproj_f, fwd["whh_t"], T, reverse=False)
        if not bidirectional:
            return hf
        xproj_r = ttnn.linear(x, rev["wih_t"], bias=rev["bias"], compute_kernel_config=compute_config)
        if C:
            xproj_r = _pad_seq(xproj_r, T, C, bias=rev["bias"])
            hr = _run_dir_masked(xproj_r, rev["whh_t"], C, T, reverse=True)
        else:
            hr = _run_dir(xproj_r, rev["whh_t"], T, reverse=True)
        return ttnn.concat([hf, hr], dim=-1, memory_config=_DRAM)

    return forward


def l_s_t_m(*args, **kwargs):
    raise RuntimeError(
        "l_s_t_m requires build(device, torch_module) to bind trained weights; " "the bare callable has no parameters."
    )

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Native TTNN port of `feed_forward_network` of microsoft/VibeVoice-1.5B.

Reference submodule: `model.prediction_head.layers.0.ffn`, a
`vibevoice.modular.modular_vibevoice_diffusion_head.FeedForwardNetwork` — a
SwiGLU FFN (no biases):

    gate = SiLU(gate_proj(x))
    up = up_proj(x)
    return down_proj(gate * up)
"""

from __future__ import annotations

import ttnn

_DRAM = ttnn.DRAM_MEMORY_CONFIG


def build(device, torch_module):
    """Bind the trained SwiGLU-FFN weights and return a native ttnn forward closure."""
    m = torch_module
    gate_w = m.gate_proj.weight.detach().float()  # [ffn_dim, dim]
    up_w = m.up_proj.weight.detach().float()  # [ffn_dim, dim]
    down_w = m.down_proj.weight.detach().float()  # [dim, ffn_dim]

    gate_proj_w = ttnn.from_torch(gate_w.t().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    up_proj_w = ttnn.from_torch(up_w.t().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    down_proj_w = ttnn.from_torch(down_w.t().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    compute_config = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    def forward(x, *args, **kwargs):
        if x.get_dtype() != ttnn.float32:
            x = ttnn.typecast(x, ttnn.float32)
        gate = ttnn.matmul(x, gate_proj_w, compute_kernel_config=compute_config, memory_config=_DRAM)
        gate = ttnn.silu(gate, memory_config=_DRAM)
        up = ttnn.matmul(x, up_proj_w, compute_kernel_config=compute_config, memory_config=_DRAM)
        h = ttnn.mul(gate, up, memory_config=_DRAM)
        return ttnn.matmul(h, down_proj_w, compute_kernel_config=compute_config, memory_config=_DRAM)

    return forward


def feed_forward_network(*args, **kwargs):
    raise RuntimeError(
        "feed_forward_network requires build(device, torch_module) to bind trained weights; the bare callable has no parameters."
    )

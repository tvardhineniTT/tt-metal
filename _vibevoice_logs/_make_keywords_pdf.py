# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Render the VibeVoice-1.5B tt_hw_planner keyword cheat-card as a simple plain-text PDF."""
from fpdf import FPDF

OUT = "/local/ttuser/teja/tt-metal/_vibevoice_logs/VibeVoice_1.5B_keywords.pdf"

# (kind, text)  kind: title, sub, section, item
CONTENT = [
    ("title", "VibeVoice-1.5B  -  tt_hw_planner Keyword Cheat-Card"),
    ("sub", "Quick definitions for Q&A. Numbers marked are from our actual run logs."),
    ("section", "Process / tool terms"),
    ("item", "Component - a logical building block of the model. VibeVoice = 25 components."),
    (
        "item",
        "Leaf module - the smallest layers; ~1,001 leaves group into the 25 components "
        "(e.g. one decoder layer is reused 28x to build the LM).",
    ),
    (
        "item",
        "REUSE / ADAPT / NEW - REUSE = tested TT code already exists (imported unchanged); "
        "ADAPT = exists but needs tweaks; NEW = ported from scratch. Ours: 6 REUSE, 0 ADAPT, 19 NEW.",
    ),
    (
        "item",
        "Stub - the per-component file the agent fills in. Starts as PyTorch-on-CPU placeholder, "
        "ends as native TTNN.",
    ),
    (
        "item",
        "PCC (Pearson Correlation Coefficient) - correctness metric vs the original model. "
        "Gate = >= 0.99 per component, >= 0.95 end-to-end. Ours ended at 0.9998 e2e.",
    ),
    (
        "item",
        "Input capture - running the real model once to record real input/output tensors per "
        "component, so tests use realistic data (not random).",
    ),
    ("item", "Graduate - a component passed its PCC gate on device -> now native and locked in."),
    (
        "item",
        "Overlay - the saved code-change for a graduated component; lets 'promote' skip done work "
        "and preserves work across runs.",
    ),
    ("section", "The loop / budget / safety"),
    ("item", "cc engine - the component-completion loop: agent writes TTNN -> test -> gate, repeat."),
    ("item", "Round - one full pass of the loop over pending components. Bring-up finished in rounds=1."),
    (
        "item",
        "Iteration budget - the cap on how much the loop tries before stopping. Bounded per "
        "component and overall; when agents keep failing/wedging it reports INCOMPLETE instead of "
        "looping forever. (Why auto-up stopped at 10/25 - 'budget capped', not a crash.)",
    ),
    (
        "item",
        "cc-watchdog - detects a wedged (stuck) agent and kills+retries it. Real numbers: "
        "triggered on qwen2_decoder_layer after ~60 min / 171 tool calls; abandons a component "
        "after 2 consecutive wedges (consecutive=2/2).",
    ),
    ("item", "Wedge - an agent session that exceeds the time/effort limit without a passing result."),
    ("section", "The four commands"),
    ("item", "auto-up - run the whole bring-up loop from scratch. (-> 10/25, then budget-capped.)"),
    ("item", "promote - same loop, skips graduated components via overlays; finishes the rest. (-> 25/25.)"),
    ("item", "emit-e2e - assemble graduated components into the full pipeline and grade it end-to-end."),
    ("item", "optimize - performance tuning stage (profiling + kernel/precision levers)."),
    ("section", "How the tool budgets (time & rounds, NOT tokens)"),
    (
        "item",
        "The tool budgets by wall-clock time and rounds, not by tokens. It runs the Claude CLI "
        "(claude -p) once per round against an MCP tool server, wrapped in a time watchdog.",
    ),
    (
        "item",
        "Per-round timeout - default 3600 s (1 hour) per agent round; env-tunable via "
        "TT_HW_PLANNER_CC_AGENT_TIMEOUT_S. Exceeding it = the 'wedge' the watchdog kills.",
    ),
    ("item", "Max rounds - upper bound on how many passes of the loop."),
    (
        "item",
        "Max consecutive wedges = 2 - after 2 back-to-back timeouts the loop abandons (halted). "
        "A round that finishes on its own resets the counter to 0.",
    ),
    (
        "item",
        "No token cap - the agent launch has no --max-turns / max_tokens; the agent runs until it "
        "finishes the task or the time watchdog fires.",
    ),
    (
        "item",
        "Tokens / cost are measured and displayed for visibility (e.g. 'tok 19685/997 · $0.05') but "
        "never enforced. It uses 'claude' login credentials (no ANTHROPIC_API_KEY), i.e. a "
        "subscription, not metered API - so there's no per-token budget to cap.",
    ),
    (
        "item",
        "One-liner: budgets by TIME (1-hr round timeout) + ROUNDS + STRIKES (2 consecutive wedges), "
        "not tokens; token/cost is tracked but not capped.",
    ),
    ("section", "Grading / correctness terms"),
    (
        "item",
        "Gate 1 / 2 / 3 (emit-e2e) - 1: no CPU fallback (native TTNN); 2: every component invoked; "
        "3: end-to-end PCC >= 0.95. All passed.",
    ),
    (
        "item",
        "host aten ops - CPU (PyTorch) ops sneaking into the forward pass. '0 host aten ops' = "
        "proof it's truly all on device.",
    ),
    ("section", "Performance terms"),
    (
        "item",
        "Eager vs trace - eager = CPU dispatches every op (slow, host-bound); trace = record the "
        "device sequence once, replay with one command.",
    ),
    ("item", "Host-free - a sequence with no CPU handoffs mid-run; precondition for tracing."),
    ("item", "2CQ (two command queues) - overlap uploading next-frame inputs with current-frame compute."),
    ("item", "device_ms - the metric optimize tuned: op-level device time (ours 336 -> 310 ms, +7.8%)."),
    (
        "item",
        "Roofline - the theoretical best time for the hardware; optimize targeted an achievable " "floor (~261 ms).",
    ),
    ("item", "Fidelity / HiFi4 - the math precision mode; HiFi4 = full fp32-grade accuracy " "(confirms we ran fp32)."),
    (
        "item",
        "RTF (Real-Time Factor) - generation time / audio duration; < 1 = faster than real-time. "
        "Ours: eager 2.03 -> traced+2CQ 1.01.",
    ),
]


class PDF(FPDF):
    def header(self):
        pass

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")


pdf = PDF(orientation="P", unit="mm", format="A4")
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()
L = 15
W = 180

for kind, text in CONTENT:
    if kind == "title":
        pdf.set_font("Helvetica", "B", 15)
        pdf.set_text_color(20)
        pdf.multi_cell(W, 8, text)
        pdf.ln(1)
    elif kind == "sub":
        pdf.set_font("Helvetica", "I", 10)
        pdf.set_text_color(110)
        pdf.multi_cell(W, 5.5, text)
        pdf.ln(2)
    elif kind == "section":
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(90, 60, 160)
        pdf.multi_cell(W, 6.5, text)
        pdf.set_draw_color(200, 190, 220)
        pdf.line(L, pdf.get_y(), L + W, pdf.get_y())
        pdf.ln(1.5)
    elif kind == "item":
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(30)
        y0 = pdf.get_y()
        pdf.set_x(L)
        pdf.cell(4, 5.2, "-")
        pdf.set_x(L + 5)
        pdf.multi_cell(W - 5, 5.2, text)
        pdf.ln(0.8)

pdf.output(OUT)
print("wrote", OUT)

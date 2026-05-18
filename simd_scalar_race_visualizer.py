#!/usr/bin/env python3
"""
SIMD vs Scalar Race Visualizer — Windows desktop demo (Tkinter + NumPy + Matplotlib).

Dependencies::

    pip install numpy matplotlib

Run::

    python simd_scalar_race_visualizer.py

Architecture: :class:`RaceAnimation` holds the compressed timeline model, :class:`BenchmarkEngine`
runs timed NumPy comparisons, and :class:`SimdScalarRaceApp` is the Tk UI that ties them together.
"""

from __future__ import annotations

import csv
import math
import time
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import dataclass
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple

import numpy as np

import matplotlib as mpl

mpl.rcParams.update(
    {
        "figure.facecolor": "#121826",
        "axes.facecolor": "#1a2233",
        "axes.edgecolor": "#3d4f6f",
        "axes.labelcolor": "#dbe7ff",
        "axes.titlecolor": "#f2f6ff",
        "text.color": "#dbe7ff",
        "xtick.color": "#c9d6f0",
        "ytick.color": "#c9d6f0",
        "grid.color": "#2f3d5a",
        "grid.alpha": 0.55,
        "font.family": "Segoe UI",
        "font.size": 10,
    }
)
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

try:
    import winsound  # type: ignore[import-not-found]

    _HAS_WINSOUND = True
except Exception:  # noqa: BLE001
    winsound = None  # type: ignore[assignment]
    _HAS_WINSOUND = False


# ---------------------------------------------------------------------------
# Theme & shared types
# ---------------------------------------------------------------------------

THEME: Dict[str, str] = {
    "bg": "#0c1018",
    "panel": "#121826",
    "panel2": "#161d2c",
    "text": "#e9f0ff",
    "muted": "#9fb0d0",
    "scalar": "#4cc4ff",
    "scalar_dim": "#1e3a52",
    "scalar_hot": "#ffcc00",
    "scalar_hot2": "#ff9500",
    "simd": "#5cf0a8",
    "simd_dim": "#1a4a38",
    "simd_flash": "#e8fff0",
    "accent": "#ffd36a",
    "danger": "#ff6b8a",
    "track": "#1b2436",
    "track_lane": "#0f1724",
    "finish": "#f0f0f0",
    "asphalt": "#252f45",
}

OperationKey = str  # "add" | "mul" | "dot"

OP_LABEL_TO_KEY = {
    "Vector Add": "add",
    "Array Multiply": "mul",
    "Dot Product": "dot",
}
OP_KEY_TO_LABEL = {v: k for k, v in OP_LABEL_TO_KEY.items()}

RACE_TIPS: List[str] = [
    "Grids show element progress; the racetrack below shows tick-based motion (SIMD fewer ticks to the line).",
    "Scalar visits one index per beat; SIMD lights a whole chunk — watch the green flash each chunk.",
    "The ‘cycles saved’ counter is a simple scalar−SIMD gap on this teaching model (not hardware counters).",
    "After timing, the big SPEEDUP badge is the headline number from your real NumPy measurement.",
]


def ceil_div(a: int, b: int) -> int:
    """Return ceil(a / b) for positive integers."""
    return (a + b - 1) // b


def logical_scalar_cycles(n: int, op: OperationKey) -> int:
    """Scalar-side logical cycle budget for animation pacing (``dot`` counts mul+add)."""
    if op == "dot":
        return n * 2
    return n


def logical_simd_cycles(n: int, width: int, op: OperationKey) -> int:
    """SIMD-side logical cycle budget: ``ceil(n/width)`` chunks plus a small dot-reduction term."""
    chunks = ceil_div(n, width)
    if op == "dot":
        return chunks + max(0, int(math.ceil(math.log2(width))))
    return chunks


def education_text(width: int, isa: str) -> str:
    """Return static explanatory prose about SIMD, SSE/AVX, and why vectorization helps."""
    return (
        "TL;DR\n"
        'SIMD is "one instruction, many numbers at once." Think of scalar as picking up one '
        "grocery item per trip, and SIMD as carrying a basket.\n\n"
        "What is SIMD?\n"
        "SIMD (Single Instruction, Multiple Data) applies one instruction to several data "
        "elements at once — like a conveyor belt carrying multiple boxes through the same "
        "machine step. A scalar loop visits one element per iteration; SIMD visits a whole "
        "small batch per instruction.\n\n"
        f"What are SSE / AVX?\n"
        "SSE (Streaming SIMD Extensions) historically processed 128-bit vectors — commonly "
        "4 single-precision floats at a time. AVX widened registers to 256 bits (often 8 "
        "floats) and AVX-512 goes further on supporting CPUs. This demo uses width "
        f"{width} to stand in for {isa}-style parallelism.\n\n"
        "Why is vectorized code faster?\n"
        "1) Fewer loop iterations and instruction overhead per element.\n"
        "2) CPUs expose dedicated vector execution ports and deep pipelines.\n"
        "3) Memory bandwidth is amortized: one load can feed multiple lanes.\n"
        "Real speedups depend on problem size, alignment, memory bandwidth, and whether "
        "the hot loop is compute- or memory-bound.\n"
    )


def pseudocode_scalar(op: OperationKey) -> str:
    """Return a short scalar-loop pseudocode snippet for ``op``."""
    if op == "add":
        return (
            "# Scalar vector add\n"
            "for i in range(n):\n"
            "    c[i] = a[i] + b[i]\n"
        )
    if op == "mul":
        return (
            "# Scalar element-wise multiply\n"
            "for i in range(n):\n"
            "    c[i] = a[i] * b[i]\n"
        )
    return (
        "# Scalar dot product\n"
        "sum = 0.0\n"
        "for i in range(n):\n"
        "    sum += a[i] * b[i]\n"
    )


def pseudocode_simd(op: OperationKey, width: int) -> str:
    """Return a short SIMD pseudocode snippet for ``op`` and vector ``width``."""
    if op == "add":
        return (
            f"# SIMD vector add ({width}-wide conceptual)\n"
            "for chunk in range(0, n, WIDTH):\n"
            "    va = load a[chunk:chunk+WIDTH]\n"
            "    vb = load b[chunk:chunk+WIDTH]\n"
            "    vc = va + vb          # one vector add instruction\n"
            "    store c[chunk:chunk+WIDTH] = vc\n"
        ).replace("WIDTH", str(width))
    if op == "mul":
        return (
            f"# SIMD element-wise multiply ({width}-wide)\n"
            "for chunk in range(0, n, WIDTH):\n"
            "    va = load a[chunk:chunk+WIDTH]\n"
            "    vb = load b[chunk:chunk+WIDTH]\n"
            "    vc = va * vb\n"
            "    store c[chunk:chunk+WIDTH] = vc\n"
        ).replace("WIDTH", str(width))
    return (
        f"# SIMD dot product ({width}-wide sketch)\n"
        "partial = vector_zeros()\n"
        "for chunk in range(0, n, WIDTH):\n"
        "    va = load a[chunk:chunk+WIDTH]\n"
        "    vb = load b[chunk:chunk+WIDTH]\n"
        "    partial += va * vb    # fused multiply-add / reduction chain\n"
        "sum = horizontal_add(partial)  # tree reduction across lanes\n"
    ).replace("WIDTH", str(width))


# ---------------------------------------------------------------------------
# RaceAnimation — compressed timeline model (no I/O)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RaceFrameState:
    """Snapshot of logical progress for one animation frame."""

    scalar_elems: int
    simd_elems: int
    scalar_cycles: int
    simd_cycles: int


class RaceAnimation:
    """
    Compute element and logical-cycle progress for the teaching animation.

    The scalar lane reaches ``N`` elements over ``anim_frames`` frames. SIMD reaches ``N``
    sooner because its logical cycle budget is smaller (``logical_simd_cycles``).
    """

    def __init__(self, anim_frames: int) -> None:
        """Create a pacing model with ``anim_frames`` steps for the scalar lane to finish."""
        self.anim_frames = max(1, int(anim_frames))

    def progress(self, frame: int, n: int, width: int, op: OperationKey) -> RaceFrameState:
        """Return :class:`RaceFrameState` for animation frame index ``frame`` (0-based)."""
        F = self.anim_frames
        sf = min(1.0, frame / F)
        scalar_elems = min(n, int(math.floor(n * sf + 1e-9)))

        sc = logical_scalar_cycles(n, op)
        vc = max(1, logical_simd_cycles(n, width, op))
        simd_f = min(1.0, sf / (vc / sc))
        simd_elems = min(n, int(math.floor(n * simd_f + 1e-9)))

        scalar_cycles = min(sc, int(math.floor(sc * sf + 1e-9)))
        simd_cycles = min(vc, int(math.ceil(vc * simd_f + 1e-9)))

        return RaceFrameState(scalar_elems, simd_elems, scalar_cycles, simd_cycles)

    def cycles_saved(self, state: RaceFrameState) -> int:
        """
        Return a simple teaching metric: how many more logical scalar cycles than SIMD cycles.

        This is not a hardware performance counter; it mirrors the gap between the two
        budgets on the same compressed timeline so students see SIMD “paying” fewer steps.
        """
        return max(0, state.scalar_cycles - state.simd_cycles)


# ---------------------------------------------------------------------------
# BenchmarkEngine — NumPy timing (no Tk)
# ---------------------------------------------------------------------------


def _pick_repeats(n: int, scalar: bool) -> int:
    """Pick repeat counts so benchmarks finish quickly but remain measurable."""
    if scalar:
        if n <= 256:
            return 400
        if n <= 4096:
            return 80
        if n <= 65536:
            return 8
        return 2
    if n <= 4096:
        return 2000
    if n <= 65536:
        return 500
    return 120


class BenchmarkEngine:
    """
    Measure a pure-Python scalar loop against NumPy expression-style vector code for the same ``N``.

    Scalar paths write into a preallocated ``c`` with a Python ``for`` loop. Vector paths use
    allocating expressions (e.g. ``c = a + b``) so timing reflects typical high-level NumPy use
    and differs clearly from the scalar loop on large ``N``.
    """

    def measure(self, n: int, op: OperationKey) -> Tuple[float, float]:
        """Return ``(t_scalar_seconds, t_vector_seconds)`` for one operation at size ``n``."""
        if op == "add":
            return self._bench_add(n)
        if op == "mul":
            return self._bench_mul(n)
        return self._bench_dot(n)

    def _bench_add(self, n: int) -> Tuple[float, float]:
        """Benchmark add: scalar ``c[i]=...`` loop vs vector ``c = a + b`` (new array each iter)."""
        a = np.random.rand(n).astype(np.float64)
        b = np.random.rand(n).astype(np.float64)
        c = np.empty_like(a)
        rs, rv = _pick_repeats(n, True), _pick_repeats(n, False)
        t0 = time.perf_counter()
        for _ in range(rs):
            for i in range(n):
                c[i] = a[i] + b[i]
        t_scalar = (time.perf_counter() - t0) / rs
        t0 = time.perf_counter()
        for _ in range(rv):
            c = a + b
        t_vec = (time.perf_counter() - t0) / rv
        _ = c.nbytes
        return t_scalar, t_vec

    def _bench_mul(self, n: int) -> Tuple[float, float]:
        """Benchmark multiply: scalar loop vs ``c = a * b`` (new array each iter)."""
        a = np.random.rand(n).astype(np.float64)
        b = np.random.rand(n).astype(np.float64)
        c = np.empty_like(a)
        rs, rv = _pick_repeats(n, True), _pick_repeats(n, False)
        t0 = time.perf_counter()
        for _ in range(rs):
            for i in range(n):
                c[i] = a[i] * b[i]
        t_scalar = (time.perf_counter() - t0) / rs
        t0 = time.perf_counter()
        for _ in range(rv):
            c = a * b
        t_vec = (time.perf_counter() - t0) / rv
        _ = c.nbytes
        return t_scalar, t_vec

    def _bench_dot(self, n: int) -> Tuple[float, float]:
        """Benchmark dot: scalar accumulation loop vs repeated ``np.dot(a, b)`` expression."""
        a = np.random.rand(n).astype(np.float64)
        b = np.random.rand(n).astype(np.float64)
        rs, rv = _pick_repeats(n, True), _pick_repeats(n, False)
        acc = 0.0
        t0 = time.perf_counter()
        for _ in range(rs):
            s = 0.0
            for i in range(n):
                s += float(a[i] * b[i])
            acc += s
        t_scalar = (time.perf_counter() - t0) / rs
        t0 = time.perf_counter()
        out = 0.0
        for _ in range(rv):
            out += float(np.dot(a, b))
        t_vec = (time.perf_counter() - t0) / rv
        _ = acc + out
        return t_scalar, t_vec


# ---------------------------------------------------------------------------
# UI — SimdScalarRaceApp
# ---------------------------------------------------------------------------


class SimdScalarRaceApp(tk.Tk):
    """
    Main window: controls, animated race canvas, education text, scrollable results, exports.

    Composes :class:`RaceAnimation` for frame math and :class:`BenchmarkEngine` for post-race
    timings. Drawing stays here so instructors can follow one Tk file top-to-bottom.
    """

    ANIM_FRAMES = 150
    REFRESH_MS = 10
    DISPLAY_COLS = 22
    SIMD_FLASH_FRAMES = 10

    def __init__(self) -> None:
        """Build fonts, theme, engines, and the full widget tree."""
        super().__init__()
        self.title("SIMD vs Scalar — Race Visualizer")
        self.geometry("1260x900")
        self.minsize(1020, 760)
        self.configure(bg=THEME["bg"])

        self._anim = RaceAnimation(self.ANIM_FRAMES)
        self._bench = BenchmarkEngine()

        self._array_size = tk.IntVar(value=10_000)
        self._operation = tk.StringVar(value="Vector Add")
        self._simd_width = tk.IntVar(value=8)
        self._sounds = tk.BooleanVar(value=True)
        self._step_mode = tk.BooleanVar(value=False)

        self._race_active = False
        self._phase = "idle"
        self._countdown_step = -1
        self._frame_i = 0
        self._after_id: Optional[str] = None

        self._pulse = 0
        self._tip_idx = 0
        self._simd_finish_announced = False
        self._prev_simd_chunk = -1
        self._simd_flash_remaining = 0

        self._t0_wall: Optional[float] = None
        self._measured_scalar: Optional[float] = None
        self._measured_simd: Optional[float] = None

        self._celebrate_step = 0
        self._celebrate_after: Optional[str] = None

        self._title_font = tkfont.Font(family="Segoe UI", size=20, weight="bold")
        self._subtitle_font = tkfont.Font(family="Segoe UI", size=11)
        self._hud_font = tkfont.Font(family="Segoe UI", size=11, weight="bold")
        self._speedup_font = tkfont.Font(family="Segoe UI", size=28, weight="bold")

        # Line tags for pseudocode highlighting (1-based line index within each block)
        self._scalar_line_tags: Dict[str, int] = {}
        self._simd_line_tags: Dict[str, int] = {}

        self._configure_styles()
        self._build_ui()

    def _configure_styles(self) -> None:
        """Apply ttk styles for a dark layout consistent with :data:`THEME`."""
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        bg, panel, fg = THEME["bg"], THEME["panel"], THEME["text"]
        st.configure(".", background=bg, foreground=fg)
        st.configure("TFrame", background=bg)
        st.configure("TLabelframe", background=panel, foreground=THEME["accent"])
        st.configure("TLabelframe.Label", background=panel, foreground=THEME["accent"], font=("Segoe UI", 10, "bold"))
        st.configure("TLabel", background=panel, foreground=fg)
        st.configure("TRadiobutton", background=panel, foreground=fg)
        st.configure("TCheckbutton", background=panel, foreground=fg)
        st.configure("TButton", background="#2c3a59", foreground=fg, padding=(12, 6))
        st.map("TButton", background=[("active", "#3a4d75")])
        st.configure("Accent.TButton", background="#3b82f6", foreground="#071018", font=("Segoe UI", 10, "bold"))
        st.map("Accent.TButton", background=[("active", "#60a5fa")])

    def _build_ui(self) -> None:
        """Lay out header, controls, race canvas, education, and a scrollable bottom section."""
        outer = tk.Frame(self, bg=THEME["bg"])
        outer.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        header = tk.Frame(outer, bg=THEME["panel"], highlightbackground="#243152", highlightthickness=1)
        header.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            header,
            text="SIMD vs Scalar — Race Visualizer",
            font=self._title_font,
            bg=THEME["panel"],
            fg=THEME["text"],
        ).pack(anchor="w", padx=14, pady=(10, 0))
        tk.Label(
            header,
            text="Watch the two-lane track, then scroll down for the measured SPEEDUP badge and chart.",
            font=self._subtitle_font,
            bg=THEME["panel"],
            fg=THEME["muted"],
        ).pack(anchor="w", padx=14, pady=(2, 10))

        ctrl = ttk.LabelFrame(outer, text="Controls", padding=10)
        ctrl.pack(fill=tk.X)

        ttk.Label(ctrl, text="Array size:").grid(row=0, column=0, sticky="w")
        size_frame = ttk.Frame(ctrl)
        size_frame.grid(row=0, column=1, padx=6, sticky="w")
        for val, label in ((1_000, "1K"), (10_000, "10K"), (100_000, "100K")):
            ttk.Radiobutton(size_frame, text=label, value=val, variable=self._array_size).pack(side=tk.LEFT, padx=4)

        ttk.Label(ctrl, text="Operation:").grid(row=0, column=2, padx=(16, 0), sticky="w")
        op_box = ttk.Combobox(
            ctrl,
            textvariable=self._operation,
            values=list(OP_LABEL_TO_KEY.keys()),
            state="readonly",
            width=16,
        )
        op_box.grid(row=0, column=3, padx=6, sticky="w")
        op_box.set("Vector Add")
        op_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_education_text())

        ttk.Label(ctrl, text="SIMD width:").grid(row=0, column=4, padx=(16, 0), sticky="w")
        w_frame = ttk.Frame(ctrl)
        w_frame.grid(row=0, column=5, padx=6, sticky="w")
        ttk.Radiobutton(w_frame, text="SSE (4-wide)", value=4, variable=self._simd_width).pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(w_frame, text="AVX (8-wide)", value=8, variable=self._simd_width).pack(side=tk.LEFT, padx=4)
        for child in w_frame.winfo_children():
            if isinstance(child, ttk.Radiobutton):
                child.configure(command=self._refresh_education_text)

        ttk.Checkbutton(ctrl, text="Race sounds", variable=self._sounds).grid(row=0, column=6, padx=(14, 0))
        ttk.Checkbutton(ctrl, text="Step mode", variable=self._step_mode).grid(row=0, column=7, padx=(8, 0))

        btn_frame = ttk.Frame(ctrl)
        btn_frame.grid(row=0, column=8, padx=(12, 0), sticky="e")
        ttk.Button(btn_frame, text="Run Race", style="Accent.TButton", command=self.start_race).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="Step +1", command=self.step_once).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="Reset", command=self.reset_race).pack(side=tk.LEFT, padx=4)

        mid = tk.Frame(outer, bg=THEME["bg"])
        mid.pack(fill=tk.BOTH, expand=True, pady=10)

        race_panel = ttk.LabelFrame(mid, text="Race board", padding=10)
        race_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._cycles_saved_label = tk.Label(
            race_panel,
            text="Cycles saved (model): —",
            font=("Segoe UI", 10, "bold"),
            bg=THEME["panel"],
            fg=THEME["accent"],
            anchor="w",
        )
        self._cycles_saved_label.pack(fill=tk.X, pady=(0, 4))

        self._delta_label = tk.Label(
            race_panel,
            text="Live: start a race to see who is ahead on elements processed.",
            font=("Segoe UI", 10, "bold"),
            bg=THEME["panel"],
            fg=THEME["accent"],
            justify=tk.LEFT,
            wraplength=720,
        )
        self._delta_label.pack(fill=tk.X, pady=(0, 6))

        self._grid_canvas = tk.Canvas(race_panel, height=300, bg="#0b1220", highlightthickness=0)
        self._grid_canvas.pack(fill=tk.BOTH, expand=True)

        spacer = tk.Frame(race_panel, bg=THEME["panel"], height=20)
        spacer.pack(fill=tk.X, pady=0)
        spacer.pack_propagate(False)

        ttk.Separator(race_panel, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(0, 8))

        self._track_section_label = tk.Label(
            race_panel,
            text=(
                "Racetrack — separate from the grids above. "
                "Cars advance by animation tick; SIMD needs ~1/width as many ticks as scalar to reach the line."
            ),
            font=("Segoe UI", 9, "bold"),
            bg=THEME["panel"],
            fg=THEME["muted"],
            anchor="w",
            justify=tk.LEFT,
            wraplength=780,
        )
        self._track_section_label.pack(fill=tk.X, pady=(0, 4))

        self._track_canvas = tk.Canvas(race_panel, height=158, bg="#0b1220", highlightthickness=0)
        self._track_canvas.pack(fill=tk.X, pady=(0, 4))

        hud_wrap = tk.Frame(race_panel, bg=THEME["panel"])
        hud_wrap.pack(fill=tk.X, pady=(8, 0))
        self._scalar_hud = tk.Label(
            hud_wrap,
            text="Scalar: idle",
            font=self._hud_font,
            bg=THEME["panel"],
            fg=THEME["scalar"],
            anchor="w",
        )
        self._scalar_hud.pack(fill=tk.X)
        self._simd_hud = tk.Label(
            hud_wrap,
            text="SIMD: idle",
            font=self._hud_font,
            bg=THEME["panel"],
            fg=THEME["simd"],
            anchor="w",
        )
        self._simd_hud.pack(fill=tk.X)

        self._tip_label = tk.Label(
            race_panel,
            text="Tip: enable Step mode to advance one frame at a time.",
            font=("Segoe UI", 9),
            bg=THEME["panel"],
            fg=THEME["muted"],
            wraplength=760,
            justify=tk.LEFT,
        )
        self._tip_label.pack(fill=tk.X, pady=(6, 0))

        edu = ttk.LabelFrame(mid, text="Learn + pseudocode (synced)", padding=10, width=410)
        edu.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        edu.pack_propagate(False)

        self._edu_box = tk.Text(
            edu,
            wrap="word",
            height=26,
            font=("Consolas", 10),
            bg="#0f1420",
            fg=THEME["text"],
            insertbackground=THEME["text"],
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#2a3550",
        )
        self._edu_box.pack(fill=tk.BOTH, expand=True)
        self._edu_box.tag_configure("h1", foreground=THEME["accent"], font=("Segoe UI", 11, "bold"))
        self._edu_box.tag_configure("h2", foreground=THEME["scalar"], font=("Segoe UI", 10, "bold"))
        self._edu_box.tag_configure("code", foreground="#b7c7ff")
        self._edu_box.tag_configure("ph_scalar", background="#3a2f00", foreground="#fff8cc", font=("Consolas", 10, "bold"))
        self._edu_box.tag_configure("ph_simd", background="#0d3d28", foreground="#cfffec", font=("Consolas", 10, "bold"))

        # Scrollable bottom: badge + chart + arch + exports always reachable
        scroll_outer = ttk.LabelFrame(outer, text="Results (scroll)", padding=6)
        scroll_outer.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

        self._scroll_canvas = tk.Canvas(
            scroll_outer,
            bg=THEME["panel"],
            highlightthickness=0,
            height=420,
        )
        sb = ttk.Scrollbar(scroll_outer, orient=tk.VERTICAL, command=self._scroll_canvas.yview)
        self._scroll_canvas.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._scroll_inner = tk.Frame(self._scroll_canvas, bg=THEME["panel"])
        self._scroll_win = self._scroll_canvas.create_window((0, 0), window=self._scroll_inner, anchor="nw")

        def _on_inner_configure(_evt: tk.Event) -> None:
            """Update scrollregion when the inner frame changes size."""
            self._scroll_canvas.configure(scrollregion=self._scroll_canvas.bbox("all"))

        def _on_canvas_configure(evt: tk.Event) -> None:
            """Keep inner frame width matched to the visible canvas width."""
            self._scroll_canvas.itemconfigure(self._scroll_win, width=evt.width)

        self._scroll_inner.bind("<Configure>", _on_inner_configure)
        self._scroll_canvas.bind("<Configure>", _on_canvas_configure)

        def _wheel(evt: tk.Event) -> str:
            """Scroll the results pane when the wheel is used over it (Windows delta ±120)."""
            delta = int(getattr(evt, "delta", 0) or 0)
            self._scroll_canvas.yview_scroll(-1 if delta > 0 else 1, "units")
            return "break"

        self._scroll_canvas.bind("<MouseWheel>", _wheel)
        self._scroll_inner.bind("<MouseWheel>", _wheel)

        self._winner_banner = tk.Label(
            self._scroll_inner,
            text="",
            font=("Segoe UI", 16, "bold"),
            bg=THEME["panel"],
            fg=THEME["simd"],
            pady=8,
        )
        self._winner_banner.pack(fill=tk.X)

        self._speedup_badge = tk.Label(
            self._scroll_inner,
            text="",
            font=self._speedup_font,
            bg="#1a1204",
            fg=THEME["accent"],
            pady=16,
            relief=tk.RIDGE,
            borderwidth=3,
            highlightthickness=2,
            highlightbackground=THEME["accent"],
        )
        self._speedup_badge.pack(fill=tk.X, padx=8, pady=8)

        self._result_label = ttk.Label(
            self._scroll_inner,
            text="After the animation, NumPy timing runs and the chart appears below.",
            font=("Segoe UI", 10),
            wraplength=1100,
            justify=tk.LEFT,
        )
        self._result_label.pack(anchor="w", padx=6, pady=4)

        self._fig = Figure(figsize=(6.2, 3.0), dpi=100, facecolor=THEME["panel"])
        self._ax = self._fig.add_subplot(111)
        self._canvas_mpl = FigureCanvasTkAgg(self._fig, master=self._scroll_inner)
        wdg = self._canvas_mpl.get_tk_widget()
        wdg.configure(bg=THEME["panel"], height=320)
        wdg.pack(fill=tk.X, padx=6, pady=8)

        export_row = ttk.Frame(self._scroll_inner)
        export_row.pack(fill=tk.X, padx=6, pady=4)
        ttk.Button(export_row, text="Export CSV…", command=self.export_csv).pack(side=tk.LEFT, padx=2)
        ttk.Button(export_row, text="Save chart PNG…", command=self.save_chart_png).pack(side=tk.LEFT, padx=2)
        ttk.Button(export_row, text="Save window screenshot…", command=self.save_screenshot).pack(side=tk.LEFT, padx=2)

        self._arch_canvas = tk.Canvas(
            self._scroll_inner,
            height=130,
            bg=THEME["panel2"],
            highlightthickness=1,
            highlightbackground="#2f3d5a",
        )
        self._arch_canvas.pack(fill=tk.X, padx=6, pady=10)
        self._arch_canvas.bind("<Configure>", lambda _e: self._draw_arch_diagram())
        self._draw_arch_diagram()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._refresh_education_text()

    def _on_close(self) -> None:
        """Cancel pending timers and destroy the main window."""
        self._cancel_after()
        if self._celebrate_after is not None:
            try:
                self.after_cancel(self._celebrate_after)
            except Exception:  # noqa: BLE001
                pass
        self.destroy()

    def _cancel_after(self) -> None:
        """Cancel the single main animation ``after`` handle if present."""
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:  # noqa: BLE001
                pass
            self._after_id = None

    def _beep(self, freq: int, ms: int) -> None:
        """Optionally play a Windows beep (no-op if disabled or unavailable)."""
        if not self._sounds.get() or not _HAS_WINSOUND or winsound is None:
            return
        try:
            winsound.Beep(freq, ms)
        except Exception:  # noqa: BLE001
            pass

    def _n(self) -> int:
        """Return the selected array size ``N``."""
        return int(self._array_size.get())

    def _width(self) -> int:
        """Return the selected SIMD width (4 or 8 for this demo)."""
        return int(self._simd_width.get())

    def _op(self) -> OperationKey:
        """Map the combobox label to an internal operation key."""
        return OP_LABEL_TO_KEY.get(self._operation.get(), "add")

    def _refresh_education_text(self) -> None:
        """Fill the education text and record per-line tags for pseudocode highlighting."""
        w = int(self._simd_width.get())
        isa = "SSE (128-bit class)" if w == 4 else "AVX (256-bit class)"
        op = self._op()
        self._edu_box.delete("1.0", tk.END)
        self._scalar_line_tags.clear()
        self._simd_line_tags.clear()

        self._edu_box.insert(tk.END, "Concept cheat-sheet\n", ("h1",))
        self._edu_box.insert(tk.END, education_text(w, isa))
        self._edu_box.insert(tk.END, "\n")
        self._edu_box.insert(tk.END, "Scalar pseudocode\n", ("h2",))

        s_lines = pseudocode_scalar(op).splitlines()
        scalar_start = int(self._edu_box.index("end").split(".")[0])
        for i, line in enumerate(s_lines, start=1):
            self._edu_box.insert(tk.END, line + "\n", ("code", f"sl{i}"))
        if op in ("add", "mul"):
            self._scalar_line_tags["for"] = scalar_start + 1
            self._scalar_line_tags["body"] = scalar_start + 2
        else:
            self._scalar_line_tags["for"] = scalar_start + 2
            self._scalar_line_tags["body"] = scalar_start + 3

        self._edu_box.insert(tk.END, "\nSIMD pseudocode\n", ("h2",))
        s2_lines = pseudocode_simd(op, w).splitlines()
        simd_start = int(self._edu_box.index("end").split(".")[0])
        for i, line in enumerate(s2_lines, start=1):
            self._edu_box.insert(tk.END, line + "\n", ("code", f"ml{i}"))

        if op in ("add", "mul"):
            self._simd_line_tags.update(
                {
                    "for": simd_start + 1,
                    "load_a": simd_start + 2,
                    "load_b": simd_start + 3,
                    "compute": simd_start + 4,
                    "store": simd_start + 5,
                }
            )
        else:
            self._simd_line_tags.update(
                {
                    "for": simd_start + 2,
                    "load_a": simd_start + 3,
                    "load_b": simd_start + 4,
                    "compute": simd_start + 5,
                    "reduce": simd_start + 6,
                }
            )

    def _highlight_pseudocode(self, op: OperationKey, se: int, ve: int, _width: int) -> None:
        """Highlight the scalar loop / body and a SIMD line matching the current micro-phase."""
        self._edu_box.tag_remove("ph_scalar", "1.0", tk.END)
        self._edu_box.tag_remove("ph_simd", "1.0", tk.END)

        if se <= 0:
            sl = self._scalar_line_tags.get("for")
            if sl:
                self._edu_box.tag_add("ph_scalar", f"{sl}.0", f"{sl}.end")
        else:
            sl = self._scalar_line_tags.get("body")
            if sl:
                self._edu_box.tag_add("ph_scalar", f"{sl}.0", f"{sl}.end")

        if ve <= 0:
            return

        phase_order = ("for", "load_a", "load_b", "compute", "store")
        if op == "dot":
            phase_order = ("for", "load_a", "load_b", "compute", "reduce")

        idx = self._pulse % len(phase_order)
        key = phase_order[idx]
        if op in ("add", "mul") and key == "reduce":
            key = "store"
        line = self._simd_line_tags.get(key)
        if line:
            self._edu_box.tag_add("ph_simd", f"{line}.0", f"{line}.end")

    def reset_race(self) -> None:
        """Stop timers, clear measurement state, and redraw idle UI."""
        self._cancel_after()
        if self._celebrate_after is not None:
            try:
                self.after_cancel(self._celebrate_after)
            except Exception:  # noqa: BLE001
                pass
            self._celebrate_after = None

        self._race_active = False
        self._phase = "idle"
        self._countdown_step = -1
        self._frame_i = 0
        self._pulse = 0
        self._tip_idx = 0
        self._simd_finish_announced = False
        self._prev_simd_chunk = -1
        self._simd_flash_remaining = 0
        self._t0_wall = None
        self._measured_scalar = None
        self._measured_simd = None
        self._celebrate_step = 0

        self._scalar_hud.config(text="Scalar: idle")
        self._simd_hud.config(text="SIMD: idle")
        self._cycles_saved_label.config(text="Cycles saved (model): —")
        self._delta_label.config(text="Live: start a race to see who is ahead on elements processed.", fg=THEME["accent"])
        self._tip_label.config(text="Tip: enable Step mode to advance one frame at a time.")
        self._winner_banner.config(text="")
        self._speedup_badge.config(text="", bg="#1a1204")
        self._result_label.config(text="After the animation, NumPy timing runs and the chart appears below.")
        self._ax.clear()
        self._canvas_mpl.draw_idle()
        self._grid_canvas.delete("all")
        self._track_canvas.delete("all")
        self._refresh_education_text()

    def start_race(self) -> None:
        """Begin countdown; after GO the animation frames run (or single-step if enabled)."""
        if self._race_active:
            return
        self.reset_race()
        self._refresh_education_text()
        self._race_active = True
        self._phase = "countdown"
        self._countdown_step = -1
        self._simd_finish_announced = False
        self._countdown_tick()

    def step_once(self) -> None:
        """Advance exactly one animation frame while in Step mode during the race phase."""
        if not self._race_active or self._phase != "race":
            return
        if not self._step_mode.get():
            return
        self._run_single_frame()

    def _countdown_tick(self) -> None:
        """Show 3…2…1…GO! then transition to the race phase."""
        self._after_id = None
        if not self._race_active or self._phase != "countdown":
            return

        self._countdown_step += 1
        words = ["3 …", "2 …", "1 …", "GO!"]
        if self._countdown_step < len(words):
            self._draw_countdown_overlay(words[self._countdown_step])
            self._beep(700, 40)
            self._after_id = self.after(380, self._countdown_tick)
            return

        self._phase = "race"
        self._frame_i = 0
        self._t0_wall = time.perf_counter()
        self._beep(1040, 70)
        if self._step_mode.get():
            self._run_single_frame()
        else:
            self._after_id = self.after(self.REFRESH_MS, self._tick)

    def _draw_countdown_overlay(self, word: str) -> None:
        """Paint countdown on the grid canvas; clear the track canvas."""
        self._track_canvas.delete("all")
        c = self._grid_canvas
        c.delete("all")
        cw = max(520, c.winfo_width())
        ch = max(360, c.winfo_height())
        c.create_rectangle(0, 0, cw, ch, fill="#0b1220", outline="")
        c.create_text(cw / 2, ch / 2 - 10, text=word, fill=THEME["accent"], font=("Segoe UI", 72, "bold"))
        c.create_text(
            cw / 2,
            ch / 2 + 62,
            text="Same N. SIMD takes wider steps.",
            fill=THEME["muted"],
            font=("Segoe UI", 12),
        )

    def _tick(self) -> None:
        """Timer-driven frame advance (continuous mode)."""
        if not self._race_active or self._phase != "race":
            return
        self._run_single_frame()
        if self._race_active and self._phase == "race":
            self._after_id = self.after(self.REFRESH_MS, self._tick)

    def _run_single_frame(self) -> None:
        """Compute one frame: HUD, canvas draw, optional finish + benchmark."""
        self._pulse += 1
        f = self._frame_i
        n = self._n()
        w = self._width()
        op = self._op()
        F = self.ANIM_FRAMES
        simd_tick_frac = min(1.0, (f + 1) * w / F)
        scalar_tick_frac = min(1.0, (f + 1) / F)
        simd_ticks_done_at_finish = max(1, int(math.ceil(F / w)))

        st = self._anim.progress(f, n, w, op)
        se, ve, sc, vc = st.scalar_elems, st.simd_elems, st.scalar_cycles, st.simd_cycles

        simd_chunk = ceil_div(max(ve, 1), w) - 1 if ve > 0 else 0
        if simd_chunk != self._prev_simd_chunk:
            self._simd_flash_remaining = self.SIMD_FLASH_FRAMES
            self._prev_simd_chunk = simd_chunk

        if self._simd_flash_remaining > 0:
            self._simd_flash_remaining -= 1

        if simd_tick_frac >= 1.0 and scalar_tick_frac < 1.0 and not self._simd_finish_announced:
            self._simd_finish_announced = True
            self._beep(988, 90)

        now = time.perf_counter()
        if self._t0_wall is None:
            self._t0_wall = now
        wall = now - self._t0_wall

        tick_ms = float(self.REFRESH_MS)
        scalar_model_ms = (f + 1) * tick_ms
        simd_model_ms = (f + 1) * tick_ms / max(w, 1)
        wall_ms = wall * 1000.0

        self._scalar_hud.config(
            text=(
                f"Scalar — model {scalar_model_ms:.1f} ms  |  wall {wall_ms:.1f} ms  |  "
                f"tick {f + 1}/{F}  |  "
                f"logical cycles {sc:,}/{logical_scalar_cycles(n, op):,}  |  "
                f"elements {se:,}/{n:,}"
            )
        )
        self._simd_hud.config(
            text=(
                f"SIMD — model {simd_model_ms:.1f} ms  |  wall {wall_ms:.1f} ms  |  "
                f"reaches line by tick ~{simd_ticks_done_at_finish} (width {w})  |  "
                f"logical cycles {vc:,}/{logical_simd_cycles(n, w, op):,}  |  "
                f"elements {ve:,}/{n:,}"
            )
        )

        saved = self._anim.cycles_saved(st)
        self._cycles_saved_label.config(
            text=f"Cycles saved (model): {saved:,}  (scalar logical cycles − SIMD logical cycles, same frame)"
        )

        ahead = ve - se
        if ahead > 0:
            pct = 100.0 * ahead / max(n, 1)
            self._delta_label.config(
                text=f"Live: SIMD is ahead by {ahead:,} elements (~{pct:.1f}% of N).",
                fg=THEME["simd"],
            )
        elif ahead < 0:
            self._delta_label.config(text="Live: tied or scalar ahead briefly — keep watching.", fg=THEME["scalar"])
        else:
            self._delta_label.config(text="Live: same element progress (start).", fg=THEME["accent"])

        if self._pulse % 28 == 0:
            self._tip_idx = (self._tip_idx + 1) % len(RACE_TIPS)
            self._tip_label.config(text=f"Tip: {RACE_TIPS[self._tip_idx]}")

        self._draw_grids(se, ve, n, w, op, scalar_tick_frac, simd_tick_frac)
        self._draw_track(scalar_tick_frac, simd_tick_frac, w)
        self._highlight_pseudocode(op, se, ve, w)

        F = self.ANIM_FRAMES
        finished = f >= F and se >= n
        if finished:
            self._race_active = False
            self._phase = "idle"
            self._after_id = None
            self._beep(660, 80)
            self._finish_race_and_benchmark()
            return

        self._frame_i += 1
        if self._step_mode.get() and self._race_active and self._phase == "race":
            pass

    def _blend_hex(self, a: str, b: str, t: float) -> str:
        """Linear blend between two ``#RRGGBB`` colors (``t`` in 0..1)."""
        def hx(s: str) -> Tuple[int, int, int]:
            s = s.lstrip("#")
            return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)

        ar, ag, ab = hx(a)
        br, bg, bb = hx(b)
        r = int(ar + (br - ar) * t)
        g = int(ag + (bg - ag) * t)
        b2 = int(ab + (bb - ab) * t)
        return f"#{r:02x}{g:02x}{b2:02x}"

    def _draw_car(self, c: tk.Canvas, x: float, y_mid: float, body_w: int, body_h: int, color: str) -> None:
        """Draw a simple car: rectangle body + two wheel circles."""
        x0, y0 = x, y_mid - body_h / 2
        x1, y1 = x + body_w, y_mid + body_h / 2
        c.create_rectangle(x0, y0, x1, y1, fill=color, outline="#0b1220", width=2)
        wr, wy = 5, y1 - 2
        c.create_oval(x0 + 3 - wr, wy - wr, x0 + 3 + wr, wy + wr, fill="#111", outline="#333", width=1)
        c.create_oval(x1 - 3 - wr, wy - wr, x1 - 3 + wr, wy + wr, fill="#111", outline="#333", width=1)

    def _draw_dual_racetrack(
        self,
        c: tk.Canvas,
        cw: int,
        ch: int,
        scalar_frac: float,
        simd_frac: float,
    ) -> None:
        """
        Draw two stacked lanes and cars. ``scalar_frac`` / ``simd_frac`` are 0..1 positions
        from animation ticks (SIMD uses ``(f+1)*width/F`` so it finishes in ~F/width ticks).
        """
        margin_l, margin_r = 28, 28
        lane_h = min(40, max(28, (ch - 50) // 3))
        gap = 8
        lane_top = 22
        lane_w = cw - margin_l - margin_r
        finish_x = margin_l + lane_w - 4

        for _i, (y0, label, col) in enumerate(
            [
                (lane_top, "Scalar lane", THEME["scalar"]),
                (lane_top + lane_h + gap, "SIMD lane", THEME["simd"]),
            ]
        ):
            y1 = y0 + lane_h
            c.create_rectangle(margin_l, y0, margin_l + lane_w, y1, fill=THEME["track_lane"], outline="#2f3d5a", width=2)
            for dash in range(0, lane_w, 26):
                c.create_line(
                    margin_l + dash,
                    (y0 + y1) / 2,
                    margin_l + dash + 14,
                    (y0 + y1) / 2,
                    fill="#2a3550",
                    width=2,
                )
            c.create_text(margin_l, y0 - 14, anchor="w", text=label, fill=col, font=("Segoe UI", 9, "bold"))

        c.create_line(finish_x, lane_top - 4, finish_x, lane_top + 2 * lane_h + gap + 4, fill=THEME["finish"], width=4)
        cs = 6
        for yy in range(0, min(24, int(lane_h * 2 + gap)), cs):
            for xx in range(0, 18, cs):
                alt = ((xx // cs) + (yy // cs)) % 2 == 0
                c.create_rectangle(
                    finish_x + 4 + xx,
                    lane_top + yy,
                    finish_x + 4 + xx + cs,
                    lane_top + yy + cs,
                    fill=THEME["finish"] if alt else "#222831",
                    outline="",
                )

        car_w, car_h = 38, 20
        max_x = lane_w - car_w - 10
        sx = margin_l + 6 + max_x * scalar_frac
        vx = margin_l + 6 + max_x * simd_frac
        self._draw_car(c, sx, lane_top + lane_h / 2, car_w, car_h, THEME["scalar_hot"])
        self._draw_car(c, vx, lane_top + lane_h + gap + lane_h / 2, car_w, car_h, THEME["simd"])

        c.create_text(
            cw / 2,
            6,
            text="Tick-based race (SIMD fewer ticks to finish)",
            fill=THEME["muted"],
            font=("Segoe UI", 8, "bold"),
        )

    def _draw_grids(
        self,
        scalar_e: int,
        simd_e: int,
        n: int,
        simd_width: int,
        op: OperationKey,
        scalar_tick_frac: float,
        simd_tick_frac: float,
    ) -> None:
        """Draw scalar/SIMD element grids and optional mid-race banner (not the racetrack)."""
        c = self._grid_canvas
        c.delete("all")
        cw = max(520, c.winfo_width())
        ch = max(220, c.winfo_height())

        for gx in range(0, cw, 34):
            c.create_line(gx, 0, gx, ch, fill="#101a2b", width=1)
        for gy in range(0, ch, 34):
            c.create_line(0, gy, cw, gy, fill="#101a2b", width=1)

        cols = min(self.DISPLAY_COLS, max(4, n))
        cell_w = min(30, (cw - 100) // max(cols, 1))
        cell_gap = 5

        def lane_title(y: int, title: str, color: str) -> None:
            c.create_text(14, y + 12, text=title, fill=color, anchor="w", font=("Segoe UI", 12, "bold"))

        y_scalar = 14
        lane_title(y_scalar, "Scalar grid (current index)", THEME["scalar_hot"])
        base_y = y_scalar + 30

        def window_start(done: int) -> int:
            half = cols // 2
            return max(0, min(n - cols, done - half))

        s_start = window_start(scalar_e)
        for j in range(cols):
            idx = s_start + j
            x0 = 26 + j * (cell_w + cell_gap)
            active = idx == min(scalar_e, n - 1) if scalar_e > 0 and scalar_e <= n else (scalar_e == 0 and j == 0)
            hot = THEME["scalar_hot"] if (self._pulse // 2) % 2 == 0 else THEME["scalar_hot2"]
            fill = hot if active else THEME["scalar_dim"]
            outline = "#fff2a6" if active else "#5c4a1a"
            ow = 4 if active else 1
            c.create_rectangle(x0, base_y, x0 + cell_w, base_y + cell_w, fill=fill, outline=outline, width=ow)
            c.create_text(
                x0 + cell_w / 2,
                base_y + cell_w / 2,
                text=str(idx),
                fill="#1a1200" if active else "#dbe7ff",
                font=("Consolas", 8, "bold" if active else "normal"),
            )

        y_simd = base_y + cell_w + 36
        lane_title(y_simd, f"SIMD grid ({simd_width} lanes)", THEME["simd"])
        grid_top = y_simd + 28

        simd_chunk = ceil_div(max(simd_e, 1), simd_width) - 1 if simd_e > 0 else 0
        base_index = simd_chunk * simd_width
        s2 = window_start(base_index)
        flash_t = self._simd_flash_remaining / float(self.SIMD_FLASH_FRAMES)

        for r in range(simd_width):
            row_y = grid_top + r * (cell_w + cell_gap)
            for j in range(cols):
                idx = s2 + j
                x0 = 26 + j * (cell_w + cell_gap)
                in_chunk = base_index <= idx < min(n, base_index + simd_width)
                active = in_chunk and simd_e > 0
                if active:
                    t = flash_t * (0.5 + 0.5 * math.sin(self._pulse * 0.9))
                    fill = self._blend_hex(THEME["simd"], THEME["simd_flash"], min(1.0, t + 0.25))
                    outline = self._blend_hex("#b8ffd0", "#ffffff", min(1.0, t))
                    ow = 3 + int(2 * flash_t)
                else:
                    fill = THEME["simd_dim"]
                    outline = "#2d6a52"
                    ow = 1
                c.create_rectangle(x0, row_y, x0 + cell_w, row_y + cell_w, fill=fill, outline=outline, width=ow)
                c.create_text(
                    x0 + cell_w / 2,
                    row_y + cell_w / 2,
                    text=str(idx),
                    fill="#061018" if active else "#dbe7ff",
                    font=("Consolas", 7, "bold" if active else "normal"),
                )

        if simd_tick_frac >= 1.0 and scalar_tick_frac < 1.0:
            c.create_rectangle(cw / 2 - 260, 36, cw / 2 + 260, 108, fill="#1a1206", outline=THEME["accent"], width=3)
            c.create_text(
                cw / 2,
                64,
                text="SIMD car finished (tick race) — scalar still crawling",
                fill=THEME["accent"],
                font=("Segoe UI", 12, "bold"),
            )
            c.create_text(
                cw / 2,
                90,
                text="Grids above show element progress; track below shows tick-based finish.",
                fill=THEME["muted"],
                font=("Segoe UI", 9),
            )

    def _draw_track(self, scalar_frac: float, simd_frac: float, simd_width: int) -> None:
        """Draw only the racetrack canvas using tick-derived car positions."""
        c = self._track_canvas
        c.delete("all")
        cw = max(400, c.winfo_width())
        ch = max(120, c.winfo_height())
        self._draw_dual_racetrack(c, cw, ch, scalar_frac, simd_frac)
        c.create_text(
            cw - 8,
            ch - 8,
            text=f"width={simd_width}",
            fill=THEME["muted"],
            anchor="se",
            font=("Segoe UI", 8),
        )

    def _finish_race_and_benchmark(self) -> None:
        """Run NumPy benchmarks, update labels, chart, and start the winner/speedup celebration."""
        n = self._n()
        op = self._op()
        w = self._width()

        self._result_label.config(text="Measuring with NumPy (scalar Python loop vs vectorized)…")
        self.update_idletasks()

        ts, tv = self._bench.measure(n, op)
        self._measured_scalar = ts
        self._measured_simd = tv
        speed = ts / tv if tv > 0 else float("inf")

        op_name = OP_KEY_TO_LABEL[op]
        self._result_label.config(
            text=(
                f"{op_name}  |  N={n:,}  |  SIMD model width={w}\n"
                f"Measured scalar: {ts*1000:.3f} ms   |   vectorized: {tv*1000:.3f} ms"
            )
        )
        self._plot_bar(ts, tv, op_name)

        rounded = min(9999.0, speed) if math.isfinite(speed) else 0.0
        self._winner_banner.config(text=f"SIMD wins!  ~{rounded:.1f}x faster on this run (NumPy vectorized vs Python loop)")
        self._speedup_badge.config(text=f"SPEEDUP: {rounded:.2f}x", fg=THEME["accent"], bg="#2a1f05")
        self._scroll_canvas.update_idletasks()
        self._scroll_canvas.yview_moveto(0.0)

        self._celebrate_step = 0
        self._animate_celebration()

    def _animate_celebration(self) -> None:
        """Pulse the speedup badge colors for a short post-race emphasis."""
        if self._measured_scalar is None or self._measured_simd is None:
            self._celebrate_after = None
            return
        sp = self._measured_scalar / self._measured_simd if self._measured_simd > 0 else 0.0
        if self._celebrate_step >= 14:
            self._celebrate_after = None
            return
        self._celebrate_step += 1
        alt = self._celebrate_step % 2 == 0
        self._speedup_badge.config(
            fg=THEME["simd"] if alt else THEME["accent"],
            bg="#1f2a18" if alt else "#2a1f05",
            highlightbackground=THEME["simd"] if alt else THEME["accent"],
        )
        self._speedup_badge.config(text=f"SPEEDUP: {sp:.2f}x")
        self._celebrate_after = self.after(160, self._animate_celebration)

    def _draw_arch_diagram(self) -> None:
        """Draw a simplified CPU block diagram on the architecture canvas."""
        cv = self._arch_canvas
        cv.delete("all")
        w = int(cv.winfo_width() or 800)

        def box(x1: float, y1: float, x2: float, y2: float, text: str, fill: str, outline: str) -> None:
            cv.create_rectangle(x1, y1, x2, y2, fill=fill, outline=outline, width=2)
            cv.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=text, font=("Segoe UI", 9, "bold"), fill="#0b1220")

        cv.create_text(12, 10, anchor="w", text="Where SIMD lives (cartoon)", font=("Segoe UI", 10, "bold"), fill=THEME["text"])
        x0, y0, bw, bh = 18, 30, max(120, (w - 70) // 4), 74
        titles = [
            ("Front-end\n(fetch/decode)", "#dbe7ff", "#2f3d5a"),
            ("Scalar\nALUs", "#dbe7ff", "#2f3d5a"),
            ("Load/Store\n+ caches", "#dbe7ff", "#2f3d5a"),
            ("SIMD / FPU\n(SSE/AVX)", "#ffd36a", "#6b4b16"),
        ]
        for i, (title, fill, outline) in enumerate(titles):
            box(x0 + i * (bw + 12), y0, x0 + i * (bw + 12) + bw, y0 + bh, title, fill, outline)

    def _plot_bar(self, t_scalar: float, t_vec: float, title_suffix: str) -> None:
        """Render the dark-themed bar chart and refresh the FigureCanvasTkAgg widget."""
        ax = self._ax
        ax.clear()
        ax.set_facecolor("#1a2233")
        labels = ["Scalar\n(Python loop)", "Vectorized\n(NumPy)"]
        vals = [t_scalar * 1000, t_vec * 1000]
        colors = [THEME["scalar_hot"], THEME["simd"]]
        ax.bar(labels, vals, color=colors, edgecolor="#0b1220", linewidth=1.4, width=0.55)
        ax.set_ylabel("Time (ms)")
        ax.set_title(f"Measured on your machine — {title_suffix}", pad=12)
        vmax = max(vals) if vals else 1.0
        for i, v in enumerate(vals):
            ax.text(i, v + vmax * 0.03, f"{v:.3f} ms", ha="center", fontsize=10, color="#f2f6ff", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)
        self._fig.tight_layout()
        self._canvas_mpl.draw_idle()
        self._scroll_canvas.update_idletasks()
        self._scroll_canvas.configure(scrollregion=self._scroll_canvas.bbox("all"))

    def export_csv(self) -> None:
        """Write the last measurement row to a user-selected CSV file."""
        if self._measured_scalar is None or self._measured_simd is None:
            messagebox.showwarning("No data", "Run a race first to generate measurements.", parent=self)
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")],
            title="Export results as CSV",
        )
        if not path:
            return
        n = self._n()
        op = self._op()
        w = self._width()
        ts, tv = self._measured_scalar, self._measured_simd
        speed = ts / tv if tv and tv > 0 else 0.0
        with open(path, "w", newline="", encoding="utf-8") as f:
            wtr = csv.writer(f)
            wtr.writerow(["array_size", "operation", "simd_width_model", "scalar_seconds", "vector_seconds", "speedup"])
            wtr.writerow([n, OP_KEY_TO_LABEL.get(op, op), w, f"{ts:.9f}", f"{tv:.9f}", f"{speed:.6f}"])
        messagebox.showinfo("Exported", f"Wrote:\n{path}", parent=self)

    def save_chart_png(self) -> None:
        """Save the matplotlib figure to a PNG path chosen by the user."""
        if self._measured_scalar is None:
            messagebox.showwarning("No chart", "Run a race first to build the chart.", parent=self)
            return
        path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("All files", "*.*")],
            title="Save bar chart",
        )
        if not path:
            return
        self._fig.savefig(path, dpi=160, bbox_inches="tight")
        messagebox.showinfo("Saved", f"Chart saved to:\n{path}", parent=self)

    def save_screenshot(self) -> None:
        """Capture the Tk toplevel with GDI BitBlt and save a 32-bit BMP (Windows, stdlib ctypes)."""
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.WinDLL("user32", use_last_error=True)
            gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
            hwnd = int(self.winfo_id())

            class RECT(ctypes.Structure):
                _fields_ = [
                    ("left", wintypes.LONG),
                    ("top", wintypes.LONG),
                    ("right", wintypes.LONG),
                    ("bottom", wintypes.LONG),
                ]

            rect = RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                raise OSError("GetWindowRect failed")
            ww = int(rect.right - rect.left)
            hh = int(rect.bottom - rect.top)
            if ww <= 0 or hh <= 0:
                raise OSError("Invalid window size")

            hdc_win = user32.GetWindowDC(hwnd)
            if not hdc_win:
                raise OSError("GetWindowDC failed")
            hdc_mem = gdi32.CreateCompatibleDC(hdc_win)
            hbmp = gdi32.CreateCompatibleBitmap(hdc_win, ww, hh)
            if not hdc_mem or not hbmp:
                if hbmp:
                    gdi32.DeleteObject(hbmp)
                if hdc_mem:
                    gdi32.DeleteDC(hdc_mem)
                user32.ReleaseDC(hwnd, hdc_win)
                raise OSError("CreateCompatibleDC/Bitmap failed")

            old_obj = gdi32.SelectObject(hdc_mem, hbmp)
            SRCCOPY = 0x00CC0020
            if not gdi32.BitBlt(hdc_mem, 0, 0, ww, hh, hdc_win, 0, 0, SRCCOPY):
                gdi32.SelectObject(hdc_mem, old_obj)
                gdi32.DeleteObject(hbmp)
                gdi32.DeleteDC(hdc_mem)
                user32.ReleaseDC(hwnd, hdc_win)
                raise OSError("BitBlt failed")

            class BITMAPFILEHEADER(ctypes.Structure):
                _fields_ = [
                    ("bfType", wintypes.WORD),
                    ("bfSize", wintypes.DWORD),
                    ("bfReserved1", wintypes.WORD),
                    ("bfReserved2", wintypes.WORD),
                    ("bfOffBits", wintypes.DWORD),
                ]

            class BITMAPINFOHEADER(ctypes.Structure):
                _fields_ = [
                    ("biSize", wintypes.DWORD),
                    ("biWidth", wintypes.LONG),
                    ("biHeight", wintypes.LONG),
                    ("biPlanes", wintypes.WORD),
                    ("biBitCount", wintypes.WORD),
                    ("biCompression", wintypes.DWORD),
                    ("biSizeImage", wintypes.DWORD),
                    ("biXPelsPerMeter", wintypes.LONG),
                    ("biYPelsPerMeter", wintypes.LONG),
                    ("biClrUsed", wintypes.DWORD),
                    ("biClrImportant", wintypes.DWORD),
                ]

            bmp_header = BITMAPINFOHEADER()
            bmp_header.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmp_header.biWidth = ww
            bmp_header.biHeight = hh
            bmp_header.biPlanes = 1
            bmp_header.biBitCount = 32
            bmp_header.biCompression = 0

            row_bytes = ((ww * 32 + 31) // 32) * 4
            image_size = row_bytes * hh
            bmp_header.biSizeImage = image_size

            pixels = ctypes.create_string_buffer(image_size)
            lines = gdi32.GetDIBits(hdc_mem, hbmp, 0, hh, pixels, ctypes.byref(bmp_header), 0)
            if lines == 0:
                gdi32.SelectObject(hdc_mem, old_obj)
                gdi32.DeleteObject(hbmp)
                gdi32.DeleteDC(hdc_mem)
                user32.ReleaseDC(hwnd, hdc_win)
                raise OSError("GetDIBits failed")

            file_header = BITMAPFILEHEADER()
            file_header.bfType = 0x4D42
            file_header.bfOffBits = ctypes.sizeof(BITMAPFILEHEADER) + ctypes.sizeof(BITMAPINFOHEADER)
            file_header.bfSize = file_header.bfOffBits + image_size

            path = filedialog.asksaveasfilename(
                parent=self,
                defaultextension=".bmp",
                filetypes=[("BMP", "*.bmp"), ("All files", "*.*")],
                title="Save window screenshot",
            )
            if not path:
                gdi32.SelectObject(hdc_mem, old_obj)
                gdi32.DeleteObject(hbmp)
                gdi32.DeleteDC(hdc_mem)
                user32.ReleaseDC(hwnd, hdc_win)
                return

            def struct_bytes(obj: ctypes.Structure) -> bytes:
                return ctypes.string_at(ctypes.byref(obj), ctypes.sizeof(obj))

            with open(path, "wb") as f:
                f.write(struct_bytes(file_header))
                f.write(struct_bytes(bmp_header))
                f.write(pixels)

            gdi32.SelectObject(hdc_mem, old_obj)
            gdi32.DeleteObject(hbmp)
            gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(hwnd, hdc_win)

            messagebox.showinfo("Saved", f"Screenshot saved as BMP:\n{path}", parent=self)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(
                "Screenshot failed",
                "Could not capture the window automatically.\n"
                f"Reason: {exc}\n\n"
                "Tip: use Win+Shift+S or 'Save chart PNG' for the matplotlib figure.",
                parent=self,
            )


def main() -> None:
    """Entry point: construct the app and enter the Tk main loop."""
    app = SimdScalarRaceApp()
    app.mainloop()


if __name__ == "__main__":
    main()

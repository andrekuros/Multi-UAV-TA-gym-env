"""Publication-quality top-down rendering of recorded episodes (vector PDF/SVG, PNG, MP4/GIF).

A *view* selects whose information is drawn:

* ``"global"``          ground truth: every open task is known;
* ``"team"``            fused team picture: union of the UAVs' known-task sets;
* ``"local:<name>"``    one UAV's own picture (its known-task set).

Tasks outside the view's picture are drawn hollow and dashed, so a reader sees what
the planner of that view cannot. UAV positions are always drawn (own-force tracking is
assumed in every model, as in the simulator).

Encoding (shape is the primary channel, colour the secondary):
  UAVs blue (fighter ▲, reconnaissance ●); intercepts / threats red ▼;
  static pop-ups aqua (reconnaissance ◆, attack ■); threat entry sectors grey ⌂;
  thin line = current assignment; faint line = last few steps of track;
  recently closed tasks carry ✓ (on time) or ✗ (missed).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

# Palette validated (dataviz validator, all-pairs, light surface): CVD dE >= 10.2,
# normal-vision dE >= 23. Aqua sits below 3:1 on white, so every mark gets a dark edge.
C_UAV = "#257de0"
C_THREAT = "#ec4647"
C_POPUP = "#00b894"
INK = "#191919"
INK2 = "#666666"
GRID = "#d9d9d9"
SENSE = "#257de0"

FIGHTERS = ("F1", "F2")
TASK_MARK = {"Int": "v", "Rec": "D", "Att": "s", "Det": "^"}
TASK_COLOR = {"Int": C_THREAT, "Rec": C_POPUP, "Att": C_POPUP}
TRAIL = 10          # steps of track drawn behind each UAV
RECENT = 12         # steps a closed task keeps its outcome glyph

STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "TeX Gyre Termes", "Liberation Serif",
                   "Nimbus Roman", "DejaVu Serif"],
    "font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 6.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
}


# -- helpers --------------------------------------------------------------------------------
def _frame_at(trace: Dict[str, Any], t: int) -> int:
    for i, f in enumerate(trace["frames"]):
        if f["t"] >= t:
            return i
    return len(trace["frames"]) - 1


def known_set(frame: Dict[str, Any], view: str) -> Optional[Set[int]]:
    """Task ids known under ``view``; ``None`` means everything is known."""
    if view == "global" or frame.get("known") is None:
        return None
    known = frame["known"]
    if view == "team":
        out: Set[int] = set()
        for ids in known.values():
            out |= set(ids)
        return out
    if view.startswith("local:"):
        return set(known.get(view.split(":", 1)[1], []))
    raise ValueError(f"unknown view {view!r}")


def view_title(view: str) -> str:
    if view == "global":
        return "Global picture (ground truth)"
    if view == "team":
        return "Team picture (union of UAV pictures)"
    name = view.split(":", 1)[1]
    kind = "fighter" if name.startswith("F") else "recon. UAV"
    return f"Local picture of one {kind} (circled)"


def view_counts(trace: Dict[str, Any], i: int, view: str):
    f = trace["frames"][i]
    open_ids = {t["id"] for t in f["tasks"] if t["open"] and t["type"] != "Det"}
    k = known_set(f, view)
    n_known = len(open_ids) if k is None else len(open_ids & k)
    return n_known, len(open_ids)


# -- drawing --------------------------------------------------------------------------------
def draw_frame(ax, trace: Dict[str, Any], i: int, view: str = "global", *,
               show_sensing: Optional[bool] = None, show_labels: bool = False,
               title: Optional[str] = None, clock: bool = True) -> None:
    frames = trace["frames"]
    f = frames[i]
    w, h = trace["area"]
    R = float(trace.get("meta", {}).get("sense_radius", 0.0) or 0.0)
    k = known_set(f, view)
    focal = view.split(":", 1)[1] if view.startswith("local:") else None
    if show_sensing is None:
        show_sensing = view != "global" and R > 0

    ax.set_xlim(-8, w + 8)
    ax.set_ylim(-8, h + 8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.add_patch(Rectangle((0, 0), w, h, fill=False, lw=0.6, ec=INK2, zorder=0))
    for gx in range(200, int(w), 200):
        ax.plot([gx, gx], [0, h], lw=0.3, color=GRID, zorder=0)
    for gy in range(200, int(h), 200):
        ax.plot([0, w], [gy, gy], lw=0.3, color=GRID, zorder=0)
    ax.plot([w / 2, w / 2], [0, h], lw=0.6, ls=(0, (4, 3)), color=INK2, zorder=0)

    agents = {a["name"]: a for a in f["agents"]}
    tasks = {t["id"]: t for t in f["tasks"]}

    # sensing footprints
    if show_sensing:
        for a in f["agents"]:
            if not a["alive"] or (focal is not None and a["name"] != focal):
                continue
            ax.add_patch(Circle((a["x"], a["y"]), R, fc=SENSE, ec="none",
                                alpha=0.10 if focal is None else 0.16, zorder=1))
            if focal is not None:
                ax.add_patch(Circle((a["x"], a["y"]), R, fill=False, ec=SENSE, lw=0.6,
                                    ls=(0, (2, 2)), zorder=1))

    # tracks
    lo = max(0, i - TRAIL)
    for name, a in agents.items():
        xs = [fr["agents"][j]["x"] for fr in frames[lo:i + 1]
              for j in [_idx(fr, name)] if j is not None]
        ys = [fr["agents"][j]["y"] for fr in frames[lo:i + 1]
              for j in [_idx(fr, name)] if j is not None]
        if len(xs) > 1:
            ax.plot(xs, ys, lw=0.5, color=C_UAV if a["alive"] else INK2, alpha=0.35,
                    solid_capstyle="round", zorder=2)

    # assignment lines
    for a in f["agents"]:
        tgt = tasks.get(a["target"])
        if a["alive"] and tgt is not None and tgt["open"]:
            ax.plot([a["x"], tgt["x"]], [a["y"], tgt["y"]], lw=0.45, color=INK, alpha=0.55,
                    zorder=3)

    # tasks
    for t in f["tasks"]:
        if t["type"] == "Det":
            ax.scatter([t["x"]], [t["y"]], marker="^", s=16, fc="white", ec=INK2, lw=0.6,
                       zorder=3)
            continue
        if not t["open"]:
            continue
        known = k is None or t["id"] in k
        col = TASK_COLOR.get(t["type"], INK2)
        size = 20 if t["type"] == "Int" else 15
        if known:
            ax.scatter([t["x"]], [t["y"]], marker=TASK_MARK.get(t["type"], "o"), s=size,
                       fc=col, ec=INK, lw=0.5, zorder=5)
        else:
            ax.scatter([t["x"]], [t["y"]], marker=TASK_MARK.get(t["type"], "o"), s=size,
                       fc="white", ec="#9c9c9c", lw=0.6, zorder=4)

    # outcomes of recently closed windowed tasks (ground-truth annotation in every view)
    last_pos = _last_positions(frames, i)
    for tid, o in trace.get("outcomes", {}).items():
        if f["t"] - RECENT < o["t"] <= f["t"] and tid in last_pos:
            x, y = last_pos[tid]
            ax.text(x + 16, y + 16, "✓" if o["on_time"] else "✗", ha="center", va="center",
                    fontsize=6.5, color=INK if o["on_time"] else INK2, zorder=6,
                    fontfamily="DejaVu Sans")

    # UAVs
    for a in f["agents"]:
        is_f = a["type"] in FIGHTERS
        if not a["alive"]:
            ax.scatter([a["x"]], [a["y"]], marker="x", s=12, color=INK2, lw=0.7, zorder=6)
            continue
        ax.scatter([a["x"]], [a["y"]], marker="^" if is_f else "o", s=22 if is_f else 17,
                   fc=C_UAV, ec=INK, lw=0.5, zorder=7)
        if a["name"] == focal:
            ax.scatter([a["x"]], [a["y"]], marker="o", s=95, fc="none", ec=INK, lw=0.8,
                       zorder=7)
        if show_labels:
            ax.annotate(a["name"].replace("_agent", "-"), (a["x"], a["y"]), xytext=(3, 3),
                        textcoords="offset points", fontsize=5, color=INK2)

    for b in trace.get("bases", []):
        ax.scatter([b[0]], [b[1]], marker="s", s=22, fc="white", ec=INK, lw=0.7, zorder=6)

    if title is None:
        title = view_title(view)
    if title:
        nk, no = view_counts(trace, i, view)
        ax.set_title(f"{title}\n{nk} of {no} open tasks known", loc="left", pad=2.5,
                     color=INK, linespacing=1.15)
    if clock:
        ax.text(w - 6, h - 6, f"t = {f['t']}", ha="right", va="top", fontsize=6.5, color=INK,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), zorder=8)


def _idx(frame, name):
    for j, a in enumerate(frame["agents"]):
        if a["name"] == name:
            return j
    return None


def _last_positions(frames, i):
    pos = {}
    for fr in frames[max(0, i - RECENT - 2):i + 1]:
        for t in fr["tasks"]:
            if t["open"]:
                pos[t["id"]] = (t["x"], t["y"])
    return pos


def legend_handles() -> List[Line2D]:
    def m(marker, fc, label, ec=INK, ls="-", size=4.2):
        return Line2D([], [], marker=marker, ls="none", mfc=fc, mec=ec, mew=0.5,
                      ms=size, label=label)
    return [
        m("^", C_UAV, "Fighter UAV"), m("o", C_UAV, "Recon. UAV"),
        m("v", C_THREAT, "Threat (intercept task)"), m("D", C_POPUP, "Recon. pop-up", size=3.6),
        m("s", C_POPUP, "Attack pop-up"), m("D", "white", "Not in this picture", ec="#9c9c9c",
                                            size=3.6),
        m("^", "white", "Threat entry sector", ec=INK2, size=3.6),
        m("x", INK2, "Lost UAV", ec=INK2), m("s", "white", "Base", size=3.8),
        Line2D([], [], color=INK, lw=0.6, alpha=0.6, label="Assignment"),
        Line2D([], [], color=C_UAV, lw=4, alpha=0.18, label="Sensing footprint"),
        Line2D([], [], ls="none", marker="$✓$", color=INK, ms=4.5, label="Closed on time"),
        Line2D([], [], ls="none", marker="$✗$", color=INK2, ms=4.5, label="Missed"),
    ]


# -- figures --------------------------------------------------------------------------------
def snapshot_figure(trace: Dict[str, Any], t: int, views: Sequence[str],
                    out: Optional[str] = None, *, width_in: float = 7.16,
                    panel_letters: bool = True, legend: bool = True):
    """Side-by-side views of the same instant (IEEE double-column width by default)."""
    with plt.rc_context(STYLE):
        n = len(views)
        w, h = trace["area"]
        ph = width_in / n * h / w
        fig, axes = plt.subplots(1, n, figsize=(width_in, ph + (0.62 if legend else 0.2)))
        axes = [axes] if n == 1 else list(axes)
        i = _frame_at(trace, t)
        for j, (ax, v) in enumerate(zip(axes, views)):
            ttl = view_title(v)
            if panel_letters:
                ttl = f"({chr(97 + j)}) {ttl}"
            draw_frame(ax, trace, i, v, title=ttl, clock=(j == n - 1))
        if legend:
            fig.legend(handles=legend_handles(), loc="lower center", ncol=7, frameon=False,
                       handletextpad=0.3, columnspacing=1.0, borderaxespad=0.1)
        fig.subplots_adjust(left=0.005, right=0.995, top=1 - 0.30 / (ph + 0.62),
                            bottom=(0.46 / (ph + 0.62)) if legend else 0.02, wspace=0.03)
        if out:
            fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
        return fig


def animate(trace: Dict[str, Any], out: str, views: Sequence[str] = ("team",), *,
            fps: int = 8, width_in: float = 7.16, dpi: int = 160,
            t_range: Optional[Iterable[int]] = None) -> str:
    """Write an MP4 (ffmpeg) or GIF (pillow) of the episode under the given views."""
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    with plt.rc_context(STYLE):
        n = len(views)
        w, h = trace["area"]
        ph = width_in / n * h / w
        fig, axes = plt.subplots(1, n, figsize=(width_in, ph + 0.62))
        axes = [axes] if n == 1 else list(axes)
        idx = list(range(len(trace["frames"]))) if t_range is None else \
            [_frame_at(trace, t) for t in t_range]
        fig.legend(handles=legend_handles(), loc="lower center", ncol=7, frameon=False,
                   handletextpad=0.3, columnspacing=1.0)
        fig.subplots_adjust(left=0.005, right=0.995, top=1 - 0.30 / (ph + 0.62),
                            bottom=0.46 / (ph + 0.62), wspace=0.03)

        def upd(k):
            for j, (ax, v) in enumerate(zip(axes, views)):
                ax.clear()
                draw_frame(ax, trace, idx[k], v, clock=(j == n - 1))
            return axes

        anim = FuncAnimation(fig, upd, frames=len(idx), blit=False)
        if out.endswith(".gif"):
            anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
        else:
            anim.save(out, writer=FFMpegWriter(fps=fps, bitrate=2400,
                                               extra_args=["-pix_fmt", "yuv420p"]), dpi=dpi)
        plt.close(fig)
    return out

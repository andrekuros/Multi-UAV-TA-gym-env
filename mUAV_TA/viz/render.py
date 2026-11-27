"""Publication-quality top-down rendering of recorded episodes (vector PDF/SVG, PNG, MP4/GIF).

A *view* selects whose information is drawn:

* ``"global"``          ground truth: every open task is known;
* ``"team"``            fused team picture: union of the UAVs' known-task sets;
* ``"local:<name>"``    one UAV's own picture (its known-task set).

Tracks absent from the view's picture are drawn with a dashed, unfilled frame, so a reader
sees what the planner of that view cannot. Own-force positions are drawn in every view.

Symbology follows APP-6 / MIL-STD-2525 frame conventions (see ``symbols.py``):
friendly air = UAVs (F fighter, R reconnaissance); hostile air = threats (intercept tasks);
hostile ground = attack pop-ups; unknown ground = reconnaissance pop-ups; friendly ground = base.
A ring around a windowed task is a clock: the dark arc is the share of its window left.
A short arrow from a threat points at the UAV it is pursuing.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.lines  # noqa: E402,F401
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402

from .symbols import ABSENT, FRAME, draw_symbol, window_ring  # noqa: E402

import logging  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # font fallbacks are expected

INK = "#191919"
INK2 = "#666666"
GRID = "#e3e3e3"
SENSE = "#3a8fd6"
TRACK = "#3a8fd6"
ARROW = "#b42828"

FIGHTERS = ("F1", "F2")
TASK_KIND = {"Int": "hostile_air", "Att": "hostile_ground", "Rec": "unknown_ground"}
TRAIL = 10          # steps of track drawn behind each UAV
RECENT = 10         # steps a closed task keeps its outcome glyph
PURSUIT_LEN = 60.0  # data units of the pursuit arrow

STYLE = {
    # explicit names (not the generic "serif"), so text keeps its font when saved later
    "font.family": ["Times New Roman", "Times", "TeX Gyre Termes", "Liberation Serif",
                    "Nimbus Roman", "DejaVu Serif"],
    "font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 6.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
}


# -- data helpers ---------------------------------------------------------------------------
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


def view_counts(trace: Dict[str, Any], i: int, view: str):
    f = trace["frames"][i]
    open_ids = {t["id"] for t in f["tasks"] if t["open"] and t["type"] != "Det"}
    k = known_set(f, view)
    return (len(open_ids) if k is None else len(open_ids & k)), len(open_ids)


def _uav_label(name: str) -> str:
    return "F" if name.startswith("F") else "R"


def view_title(view: str) -> str:
    if view == "global":
        return "Ground truth"
    if view == "team":
        return "Team picture"
    return "Local picture of the circled UAV"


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


# -- map ------------------------------------------------------------------------------------
def _map_furniture(ax, trace, frame):
    w, h = trace["area"]
    ax.set_xlim(-10, w + 10)
    ax.set_ylim(-58, h + 10)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.add_patch(Rectangle((0, 0), w, h, fc="#fbfbfb", ec=INK2, lw=0.6, zorder=0))
    for gx in range(100, int(w), 100):
        ax.plot([gx, gx], [0, h], lw=0.25, color=GRID, zorder=0.1)
    for gy in range(100, int(h), 100):
        ax.plot([0, w], [gy, gy], lw=0.25, color=GRID, zorder=0.1)
    ax.plot([w / 2, w / 2], [0, h], lw=0.6, ls=(0, (5, 3)), color=INK2, zorder=0.2)
    for x, txt in ((w * 0.19, "WEST FRONT"), (w * 0.75, "EAST FRONT")):
        ax.text(x, h - 14, txt, ha="center", va="top", fontsize=5.4, color=INK2,
                fontweight="bold", zorder=0.3)
    # threat axes: entry sectors of the threat groups (persistent Det markers)
    for t in frame["tasks"]:
        if t["type"] == "Det":
            ax.add_patch(FancyArrowPatch((t["x"], -52), (t["x"], -6), arrowstyle="-|>",
                                         mutation_scale=6, lw=0.8, color=ARROW, zorder=0.4,
                                         clip_on=False))
    ax.text(4, -30, "threat axes", ha="left", va="center", fontsize=5.2, color=ARROW,
            style="italic")
    # scale bar
    x0, y0 = w - 230, -30
    ax.plot([x0, x0 + 200], [y0, y0], color=INK, lw=1.2, solid_capstyle="butt")
    for xx in (x0, x0 + 100, x0 + 200):
        ax.plot([xx, xx], [y0 - 6, y0 + 6], color=INK, lw=0.6)
    ax.text(x0 + 100, y0 - 9, "200 units  (5 F1 steps)", ha="center", va="top", fontsize=5.2,
            color=INK)


def draw_frame(ax, trace: Dict[str, Any], i: int, view: str = "global", *,
               title: Optional[str] = None, clock: bool = True,
               counts: bool = True) -> None:
    frames = trace["frames"]
    f = frames[i]
    now = f["t"]
    W = int(trace.get("meta", {}).get("window", 0) or 0)
    R = float(trace.get("meta", {}).get("sense_radius", 0.0) or 0.0)
    k = known_set(f, view)
    focal = view.split(":", 1)[1] if view.startswith("local:") else None
    _map_furniture(ax, trace, f)
    agents = {a["name"]: a for a in f["agents"]}
    tasks = {t["id"]: t for t in f["tasks"]}

    # sensing footprints (what feeds the picture)
    if view != "global" and R > 0:
        for a in f["agents"]:
            if a["alive"] and (focal is None or a["name"] == focal):
                ax.add_patch(Circle((a["x"], a["y"]), R, fc=SENSE, ec="none",
                                    alpha=0.09 if focal is None else 0.13, zorder=1))
                if focal is not None:
                    ax.add_patch(Circle((a["x"], a["y"]), R, fill=False, ec=SENSE, lw=0.6,
                                        ls=(0, (2, 2)), zorder=1))

    # tracks
    lo = max(0, i - TRAIL)
    for name, a in agents.items():
        pts = [(fr["agents"][j]["x"], fr["agents"][j]["y"]) for fr in frames[lo:i + 1]
               for j in [_idx(fr, name)] if j is not None]
        if len(pts) > 1:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, lw=0.7, color=TRACK if a["alive"] else ABSENT, alpha=0.45,
                    solid_capstyle="round", zorder=2)

    # assignments
    for a in f["agents"]:
        tgt = tasks.get(a["target"])
        if a["alive"] and tgt is not None and tgt["open"]:
            ax.plot([a["x"], tgt["x"]], [a["y"], tgt["y"]], lw=0.5, color=INK, alpha=0.6,
                    zorder=3)

    # tasks, window clocks, pursuit arrows
    for t in f["tasks"]:
        if t["type"] not in TASK_KIND or not t["open"]:
            continue
        absent = k is not None and t["id"] not in k
        if t["type"] == "Int" and t.get("pursuing") in agents:
            tg = agents[t["pursuing"]]
            d = np.array([tg["x"] - t["x"], tg["y"] - t["y"]])
            n = float(np.linalg.norm(d))
            if n > 1e-6:
                end = np.array([t["x"], t["y"]]) + d / n * min(PURSUIT_LEN, n)
                ax.add_patch(FancyArrowPatch((t["x"], t["y"]), tuple(end), arrowstyle="-|>",
                                             mutation_scale=5, lw=0.6, shrinkA=6, shrinkB=0,
                                             color=ABSENT if absent else ARROW, zorder=4))
        if t.get("deadline") is not None and W > 0:
            window_ring(ax, t["x"], t["y"], (t["deadline"] - now) / W,
                        color=ABSENT if absent else FRAME)
        draw_symbol(ax, t["x"], t["y"], TASK_KIND[t["type"]], absent=absent, s=0.048)

    # outcomes of recently closed windowed tasks (ground truth in every view)
    last = _last_positions(frames, i)
    for tid, o in trace.get("outcomes", {}).items():
        if now - RECENT < o["t"] <= now and tid in last:
            x, y = last[tid]
            ax.text(x, y, "✓" if o["on_time"] else "✗", ha="center", va="center",
                    fontsize=7, color=INK if o["on_time"] else INK2, zorder=6,
                    fontfamily="DejaVu Sans")

    # base and UAVs
    for b in trace.get("bases", []):
        draw_symbol(ax, b[0], b[1], "friend_ground", label="B", s=0.042)
    for a in f["agents"]:
        draw_symbol(ax, a["x"], a["y"], "friend_air", label=_uav_label(a["name"]),
                    destroyed=not a["alive"], s=0.05, z=7,
                    fill=None if a["alive"] else "#d6d6d6")
        if a["name"] == focal:
            ax.add_patch(Circle((0, 0), 0.10, transform=ax.figure.dpi_scale_trans +
                                matplotlib.transforms.ScaledTranslation(a["x"], a["y"],
                                                                        ax.transData),
                                fill=False, ec=INK, lw=0.9, zorder=8))

    w, h = trace["area"]
    if title is None:
        title = view_title(view)
    if counts:
        nk, no = view_counts(trace, i, view)
        title = f"{title}: {no} open tasks" if k is None else \
            f"{title}: {nk} of {no} open tasks known"
    if title:
        ax.set_title(title, loc="left", pad=2.5, color=INK)
    if clock:
        ax.set_title(f"t = {now}", loc="right", pad=2.5, color=INK2, fontsize=6.8)


# -- timeline -------------------------------------------------------------------------------
def draw_timeline(ax, trace: Dict[str, Any], views: Sequence[str], t_mark: Optional[int] = None,
                  title: Optional[str] = "Open tasks in each picture") -> None:
    ts = [f["t"] for f in trace["frames"]]
    styles = {"global": ("-", 1.1), "team": ((0, (4, 2)), 1.0)}
    lab = {"global": "ground truth", "team": "team picture"}
    handles = []
    for v in views:
        ys = [view_counts(trace, i, v)[0] for i in range(len(ts))]
        ls, lw = styles.get(v, ((0, (1, 1.4)), 1.1))
        ax.plot(ts, ys, color=INK, ls=ls, lw=lw, zorder=3)
        handles.append(matplotlib.lines.Line2D([], [], color=INK, ls=ls, lw=lw,
                                               label=lab.get(v, "circled UAV")))
        if v.startswith("local:"):
            nm = v.split(":", 1)[1]
            dead = next((f["t"] for f in trace["frames"]
                         for a in f["agents"] if a["name"] == nm and not a["alive"]), None)
            if dead is not None:
                y = ys[_frame_at(trace, dead)]
                ax.plot([dead], [y], marker="x", color=INK, ms=4, mew=0.8, zorder=4)
                ax.annotate("circled UAV lost", (dead, y), xytext=(-5, 5), ha="right",
                            textcoords="offset points", fontsize=5.4, color=INK2,
                            bbox=dict(fc="white", ec="none", pad=0.2))
    reps = [f["t"] for f in trace["frames"] if f.get("replan")]
    ymax = ax.get_ylim()[1]
    ax.set_ylim(-0.9, ymax * 1.05)
    ax.vlines(reps, -0.9, -0.15, color=INK2, lw=0.5, zorder=2)
    ax.text(1, -0.55, "replans", fontsize=5.2, color=INK2, va="center", ha="left",
            bbox=dict(fc="white", ec="none", pad=0.3))
    if t_mark is not None:
        ax.axvline(t_mark, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.text(t_mark + 1.5, ax.get_ylim()[1] * 0.97, f"t = {t_mark}", fontsize=5.6,
                color=INK2, va="top")
    ax.set_xlim(0, ts[-1])
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=6,
              handlelength=2.6, borderaxespad=0.2)
    ax.set_xlabel("Time step", labelpad=1)
    ax.set_ylabel("Open tasks known", labelpad=1)
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.5)
        ax.spines[s].set_color(INK2)
    ax.tick_params(width=0.5, length=2, color=INK2, labelsize=6, pad=1.5)
    ax.grid(axis="y", lw=0.3, color=GRID)
    if title:
        ax.set_title(title, loc="left", pad=2.5, color=INK)


# -- legend ---------------------------------------------------------------------------------
def draw_legend(ax) -> None:
    """Legend as a 5-column grid grouped by meaning (own force, threats, pop-ups, outcomes)."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def sym(kind, **kw):
        s_ = kw.pop("s", 0.046)
        return lambda x, y: draw_symbol(ax, x, y, kind, s=s_, **kw)

    def clock(x, y):
        window_ring(ax, x, y, 0.6)
        draw_symbol(ax, x, y, "hostile_ground", s=0.046)

    def arrow(x, y):
        ax.add_patch(FancyArrowPatch((x - 0.014, y), (x + 0.01, y), arrowstyle="-|>",
                                     mutation_scale=5, lw=0.6, color=ARROW))

    def line(x, y):
        ax.plot([x - 0.014, x + 0.01], [y, y], color=INK, lw=0.5, alpha=0.6)

    def patch(x, y):
        ax.add_patch(Rectangle((x - 0.014, y - 0.09), 0.024, 0.18, fc=SENSE, alpha=0.13,
                               ec="none"))

    def glyph(ch, col):
        return lambda x, y: ax.text(x, y, ch, ha="center", va="center", fontsize=7,
                                    color=col, fontfamily="DejaVu Sans")

    cols = [
        [(sym("friend_air", label="F"), "Fighter UAV"), (sym("friend_air", label="R"),
                                                          "Reconnaissance UAV"),
         (sym("friend_air", label="R", destroyed=True, fill="#d6d6d6"), "Lost UAV")],
        [(sym("friend_ground", label="B", s=0.04), "Base"), (line, "Assignment"),
         (patch, "Sensing footprint")],
        [(sym("hostile_air"), "Threat (intercept task)"), (arrow, "Threat pursuit"),
         (clock, "Window clock (arc: time left)")],
        [(sym("hostile_ground"), "Attack pop-up"), (sym("unknown_ground"), "Recon. pop-up"),
         (sym("unknown_ground", absent=True), "Absent from this picture")],
        [(glyph("\u2713", INK), "Closed on time"), (glyph("\u2717", INK2), "Missed window")],
    ]
    for c, items in enumerate(cols):
        for r, (draw, txt) in enumerate(items):
            x, y = 0.012 + c * 0.2, 0.84 - r * 0.34
            draw(x, y)
            ax.text(x + 0.02, y, txt, va="center", fontsize=6.3, color=INK)


# -- figures --------------------------------------------------------------------------------
def snapshot_figure(trace: Dict[str, Any], t: int, views: Sequence[str],
                    out: Optional[str] = None, *, width_in: float = 7.16,
                    timeline: bool = True, panel_letters: bool = True):
    """Views of one instant. With ``timeline`` and three views: a 2x2 layout whose fourth
    panel tracks the size of each picture over the episode (IEEE double-column width)."""
    with plt.rc_context(STYLE):
        w, h = trace["area"]
        i = _frame_at(trace, t)
        n = len(views)
        cols = 2 if (timeline or n > 3) else n
        panels = n + (1 if timeline else 0)
        rows = int(np.ceil(panels / cols))
        pw = width_in / cols
        ph = pw * (h + 68) / (w + 20)
        fig = plt.figure(figsize=(width_in, rows * (ph + 0.22) + 0.52))
        gs = fig.add_gridspec(rows + 1, cols, height_ratios=[ph + 0.22] * rows + [0.52],
                              hspace=0.12, wspace=0.08, left=0.01, right=0.99, top=0.985,
                              bottom=0.0)
        letter = iter("abcdefgh")
        for j, v in enumerate(views):
            ax = fig.add_subplot(gs[j // cols, j % cols])
            ttl = view_title(v)
            draw_frame(ax, trace, i, v, title=f"({next(letter)}) {ttl}" if panel_letters
                       else ttl)
        if timeline:
            j = n
            ax = fig.add_subplot(gs[j // cols, j % cols])
            pos = ax.get_position()
            ax.set_position([pos.x0 + 0.06, pos.y0 + 0.045, pos.width - 0.075,
                             pos.height - 0.07])
            draw_timeline(ax, trace, views, t_mark=t,
                          title=f"({next(letter)}) Open tasks known in each picture"
                          if panel_letters else None)
        draw_legend(fig.add_subplot(gs[rows, :]))
        if out:
            fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
        return fig


def animate(trace: Dict[str, Any], out: str, views: Sequence[str] = ("team",), *,
            fps: int = 8, width_in: float = 7.16, dpi: int = 160,
            t_range: Optional[Iterable[int]] = None) -> str:
    """Write an MP4 (ffmpeg) or GIF (pillow) of the episode: map views plus the timeline."""
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
    with plt.rc_context(STYLE):
        idx = list(range(len(trace["frames"]))) if t_range is None else \
            [_frame_at(trace, t) for t in t_range]
        fig = snapshot_figure(trace, trace["frames"][idx[0]]["t"], views, None,
                              width_in=width_in)
        axes = fig.axes
        n = len(views)

        def upd(kk):
            i = idx[kk]
            t = trace["frames"][i]["t"]
            for j, v in enumerate(views):
                axes[j].clear()
                draw_frame(axes[j], trace, i, v, title=f"({'abcdefgh'[j]}) {view_title(v)}")
            if len(axes) > n + 1:
                pos = axes[n].get_position()
                axes[n].clear()
                axes[n].set_position(pos)
                draw_timeline(axes[n], trace, views, t_mark=t,
                              title=f"({'abcdefgh'[n]}) Open tasks known in each picture")
            return axes

        anim = FuncAnimation(fig, upd, frames=len(idx), blit=False)
        if out.endswith(".gif"):
            anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
        else:
            anim.save(out, writer=FFMpegWriter(fps=fps, bitrate=3000,
                                               extra_args=["-pix_fmt", "yuv420p"]), dpi=dpi)
        plt.close(fig)
    return out

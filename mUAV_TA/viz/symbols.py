"""APP-6 / MIL-STD-2525-style frame symbols drawn as matplotlib patches.

Frames carry the standard identity (shape is the primary channel, as in the standards):
  friendly air    semicircular dome          hostile air     half diamond ("roof")
  friendly ground rectangle                  hostile ground  diamond
  unknown ground  quatrefoil
Fills are the APP-6 light ("crystal") colours. Each frame has a black outline, so identity
never rests on fill colour (the light fills sit below 3:1 on white; the frames carry contrast).
A dashed, unfilled frame marks a track that is absent from the picture being drawn, and a
diagonal cross marks a destroyed unit.

Sizes are in inches and the symbols are anchored at a data point, so they stay legible at
any zoom: ``transform = fig.dpi_scale_trans + ScaledTranslation(x, y, ax.transData)``.
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.transforms import ScaledTranslation

FRIEND = "#80e0ff"
HOSTILE = "#ff8080"
UNKNOWN = "#ffff80"
FRAME = "#191919"
ABSENT = "#8c8c8c"


def _poly(pts, closed=True) -> Path:
    pts = np.asarray(pts, float)
    codes = [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1)
    if closed:
        pts = np.vstack([pts, pts[:1]])
        codes.append(Path.CLOSEPOLY)
    return Path(pts, codes)


def frame_path(kind: str, s: float) -> Path:
    """Unit frame scaled to half-width ``s`` (inches), centred on the anchor."""
    if kind == "friend_air":                      # dome, flat base
        th = np.linspace(0, np.pi, 33)
        pts = np.c_[s * np.cos(th), -0.45 * s + 1.1 * s * np.sin(th)]
        return _poly(pts)
    if kind == "hostile_air":                     # half diamond
        return _poly([(-s, -0.45 * s), (0, 0.95 * s), (s, -0.45 * s)])
    if kind == "friend_ground":
        return _poly([(-1.2 * s, -0.8 * s), (1.2 * s, -0.8 * s), (1.2 * s, 0.8 * s),
                      (-1.2 * s, 0.8 * s)])
    if kind == "hostile_ground":
        return _poly([(0, -s), (s, 0), (0, s), (-s, 0)])
    if kind == "unknown_ground":                  # quatrefoil from four arcs
        r = 0.52 * s
        pts = []
        for cx, cy, a0 in ((0, 0.48 * s, -10), (-0.48 * s, 0, 80), (0, -0.48 * s, 170),
                           (0.48 * s, 0, 260)):
            th = np.radians(np.linspace(a0, a0 + 200, 18))
            pts += list(zip(cx + r * np.cos(th), cy + r * np.sin(th)))
        return _poly(pts)
    raise ValueError(kind)


def anchor(ax, x, y):
    return ax.figure.dpi_scale_trans + ScaledTranslation(x, y, ax.transData)


def draw_symbol(ax, x, y, kind, *, s=0.052, fill=None, absent=False, label=None,
                destroyed=False, lw=0.6, z=6, fontsize=4.6):
    """Draw one frame symbol; returns the patch."""
    tr = anchor(ax, x, y)
    if fill is None:
        fill = {"friend": FRIEND, "hostile": HOSTILE, "unknown": UNKNOWN}[kind.split("_")[0]]
    path = frame_path(kind, s)
    ec = ABSENT if absent else FRAME
    ls = (0, (1.6, 1.1)) if absent else "-"
    if kind.endswith("_air"):
        # air frames are open at the bottom (APP-6): fill the shape, stroke all but the base
        p = PathPatch(path, transform=tr, zorder=z, clip_on=True,
                      fc="white" if absent else fill, ec="none")
        ax.add_patch(p)
        ax.add_patch(PathPatch(Path(path.vertices[:-1]), transform=tr, zorder=z + 0.05,
                               clip_on=True, fill=False, ec=ec, lw=lw, ls=ls,
                               capstyle="butt", joinstyle="miter"))
    else:
        p = PathPatch(path, transform=tr, zorder=z, clip_on=True,
                      fc="white" if absent else fill, ec=ec, lw=lw, ls=ls)
        ax.add_patch(p)
    if label:
        ax.text(0, -0.04 * s if "air" in kind else 0, label, transform=tr, ha="center",
                va="center", fontsize=fontsize, color=ABSENT if absent else FRAME, zorder=z + 0.1,
                fontweight="bold", clip_on=True)
    if destroyed:
        for a, b in (((-s, -s), (s, s)), ((-s, s), (s, -s))):
            ax.add_patch(PathPatch(_poly([a, b], closed=False), transform=tr, fill=False,
                                   ec=FRAME, lw=0.7, zorder=z + 0.2, clip_on=True))
    return p


def window_ring(ax, x, y, frac, *, r=0.07, lw=0.75, z=5.5, color=FRAME, track="#d0d0d0"):
    """Clock-style ring: the dark arc is the fraction of the window still remaining."""
    tr = anchor(ax, x, y)
    th = np.radians(np.linspace(90, 90 - 360, 61))
    ax.add_patch(PathPatch(_poly(np.c_[r * np.cos(th), r * np.sin(th)], closed=False),
                           transform=tr, fill=False, ec=track, lw=lw * 0.8, zorder=z,
                           clip_on=True))
    frac = float(np.clip(frac, 0.0, 1.0))
    if frac > 0:
        th = np.radians(np.linspace(90, 90 - 360 * frac, max(3, int(61 * frac))))
        ax.add_patch(PathPatch(_poly(np.c_[r * np.cos(th), r * np.sin(th)], closed=False),
                               transform=tr, fill=False, ec=color, lw=lw, zorder=z + 0.05,
                               capstyle="butt", clip_on=True))

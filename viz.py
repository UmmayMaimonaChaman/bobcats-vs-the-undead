"""viz.py — pictures only: the campus map, outbreaks, GIFs, and flowchart diagrams. Nothing here changes the model."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from campus_sim import *

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "figure.dpi": 130,
                     "savefig.dpi": 130, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
SCALE = 8
EXTENT = (-0.5, W - 0.5, H - 0.5, -0.5)
GROUND = {RIVER: "#4A90D9", WALL: "#8E8E8E", QUAD: "#E3EDB8", TREES: "#9CC58A", HALLS: "#CDB39A"}
AGE, AGE_RGB = [0, 1, 3, 6], ["#C6FF3D", "#5BD12E", "#2F6B2A", "#353535"]       # fresh zombie -> collapsed
BARRICADE, INK, BLUE, PINK, GREEN = "#FF4FA3", "#222222", "#2A78D6", "#FF4FA3", "#3FA34D"

def hex_rgb(c):
    return np.array([int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)])

def upsample(a, s=SCALE):
    h, w = a.shape
    r = np.clip((np.arange(h * s) + 0.5) / s - 0.5, 0, h - 1); c = np.clip((np.arange(w * s) + 0.5) / s - 0.5, 0, w - 1)
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    r1, c1, fr, fc = np.minimum(r0 + 1, h - 1), np.minimum(c0 + 1, w - 1), (r - r0)[:, None], (c - c0)[None, :]
    return a[r0][:, c0] * (1 - fr) * (1 - fc) + a[r1][:, c0] * fr * (1 - fc) + a[r0][:, c1] * (1 - fr) * fc + a[r1][:, c1] * fr * fc

def _base_map():
    kinds = [RIVER, WALL, QUAD, TREES, HALLS]
    g = np.where(CAMPUS["ground"] == LIBRARY, QUAD, CAMPUS["ground"])
    kind_up = np.array(kinds)[np.stack([upsample((g == k).astype(float)) for k in kinds]).argmax(0)]
    rgb = np.zeros(kind_up.shape + (3,))
    for k in kinds:
        rgb[kind_up == k] = hex_rgb(GROUND[k])
    light = upsample(LightSource(azdeg=315, altdeg=40).hillshade(CAMPUS["elev"], vert_exag=8, dx=CELL, dy=CELL))
    shaded = np.clip(rgb * (0.55 + 0.6 * light[..., None]), 0, 1)
    shaded[kind_up == RIVER] = hex_rgb(GROUND[RIVER])
    return shaded, kind_up

BASE_MAP, KIND_UP = _base_map()
LIB_CELLS = [(r, c) for r in range(LIB[0].start, LIB[0].stop) for c in range(LIB[1].start, LIB[1].stop)]

def _paint(img, r, c, fill, edge, inset=1):
    s = SCALE
    img[r * s + inset - 1:(r + 1) * s - inset + 1, c * s + inset - 1:(c + 1) * s - inset + 1] = hex_rgb(edge)
    img[r * s + inset:(r + 1) * s - inset, c * s + inset:(c + 1) * s - inset] = hex_rgb(fill)

def render(bitten=None, t=None, blocked=None):
    img = BASE_MAP.copy()
    if bitten is not None:
        t = bitten.max() if t is None else t
        mask = upsample(((bitten >= 0) & (bitten <= t)).astype(float)) > 0.5
        when = upsample(np.where((bitten >= 0) & (bitten <= t), bitten, t).astype(float))
        paint = np.stack([np.interp(t - when, AGE, [hex_rgb(c)[i] for c in AGE_RGB]) for i in range(3)], -1)
        mask &= KIND_UP != RIVER
        img[mask] = 0.12 * img[mask] + 0.88 * paint[mask]
    if blocked is not None:
        for r, c in zip(*np.nonzero(blocked)):
            _paint(img, r, c, BARRICADE, INK)
    for r, c in LIB_CELLS:
        lost = bitten is not None and 0 <= bitten[r, c] <= t
        _paint(img, r, c, "#8B0000" if lost else "#FFFFFF", "#FF3B3B" if lost else "#3A3A3A", inset=2)
    return img

def noise_arrow(ax, toward, at=(8.5, 4.2), label="noise"):
    a = np.radians(COMPASS[toward]) if isinstance(toward, str) else toward
    dx, dy = 3.2 * np.cos(a), 3.2 * np.sin(a)
    for color, lw, ms in (("white", 2.6, 15), (INK, 1.3, 12)):
        ax.annotate("", xy=(at[0] + dx, at[1] + dy), xytext=(at[0] - dx, at[1] - dy),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=ms))
    ax.text(at[0], at[1] + 4.6, label, ha="center", fontsize=7, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))

BOX = dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.8)

def draw(ax, bitten=None, t=None, blocked=None, title="", labels=False, noise=None):
    im = ax.imshow(render(bitten, t, blocked), extent=EXTENT, interpolation="antialiased")
    ax.contour(CAMPUS["elev"], levels=range(10, 140, 10), colors="#4A4A4A", linewidths=0.35, alpha=0.3)
    ax.text(56.5, 29.3, "library (36 survivors)", ha="center", va="bottom", fontsize=6.5, bbox=BOX)
    if labels:
        for name, rows in BRIDGES.items():
            ax.text(CAMPUS["river"][rows[0]] + 3.4, rows[0] + 1.5, f"{name} bridge", fontsize=7, va="center", bbox=BOX)
        ax.plot(ZERO[1], ZERO[0], marker="*", color="#C6FF3D", markersize=14, markeredgecolor=INK)
        ax.text(ZERO[1] + 2, ZERO[0], "patient zero (chem lab)", fontsize=7, va="center", bbox=BOX)
    if noise is not None:
        noise_arrow(ax, noise)
    ax.set_title(title, fontsize=9, loc="left"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#888888"); s.set_linewidth(0.6)
    return im

def legend(fig, zombies=True, barricades=False, y=0.0):
    sq = lambda c, e="#888888": Line2D([], [], marker="s", linestyle="none", markersize=8, markerfacecolor=c, markeredgecolor=e)
    items = [("quad", sq(GROUND[QUAD])), ("trees", sq(GROUND[TREES])), ("halls", sq(GROUND[HALLS])), ("walls", sq(GROUND[WALL])),
             ("river", sq(GROUND[RIVER])), ("survivor", sq("#FFFFFF", "#3A3A3A"))]
    if zombies:
        items += [("survivor bitten", sq("#8B0000", "#FF3B3B")), ("fresh zombie", sq(AGE_RGB[0], AGE_RGB[1])), ("collapsed", sq(AGE_RGB[3]))]
    if barricades:
        items += [("barricade", sq(BARRICADE, INK))]
    fig.legend([h for _, h in items], [n for n, _ in items], loc="lower center", bbox_to_anchor=(0.5, y), ncol=len(items),
               frameon=False, fontsize=7.5, handletextpad=0.2, columnspacing=1.0)

def tidy(ax, grid="y"):
    ax.grid(axis=grid, color="#E4E4E4", linewidth=0.6); ax.set_axisbelow(True)
    ax.tick_params(length=0, colors="#555555"); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_color("#AAAAAA")

def gif(panels, path, steps=None, fps=8):
    """Save a GIF of one or more outbreaks side by side. panels: list of (title, bitten, barricaded_at or None)."""
    steps = list(range(0, HORIZON + 1)) if steps is None else list(steps)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 4.1), squeeze=False, dpi=80)
    ims = [draw(ax, b, 0, None, title) for ax, (title, b, _) in zip(axes[0], panels)]
    clock = fig.text(0.5, 0.95, "", ha="center", fontsize=11, weight="bold")
    legend(fig, barricades=any(c is not None for *_, c in panels)); fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    def frame(t):
        for im, (_, b, cat) in zip(ims, panels):
            im.set_data(render(b, t, None if cat is None else (cat >= 0) & (cat <= t)))
        clock.set_text(f"step {t} of {HORIZON}")
        return ims
    animation.FuncAnimation(fig, frame, frames=steps).save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)

# ---------------------------------------------------------------- flowchart diagrams
def diagram(boxes, arrows, path, size=(9, 4), title=None, notes=()):
    """boxes: {key: (x, y, text, facecolor)}; arrows: [(from, to, label, rad)]; coordinates in 0..10 x 0..5."""
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
    for key, (x, y, text, fc, *wh) in boxes.items():
        w, h = wh if wh else (1.9, 0.9)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.18",
                                    fc=fc, ec=INK, lw=1.3))
        ax.text(x, y, text, ha="center", va="center", fontsize=9.5, weight="bold" if "\n" not in text else "normal")
    sx, sy = size[0] / 10, size[1] / 5                                   # data units -> inches, so curves bend evenly

    def edge(key, tx, ty):
        """Point where the ray from box `key`'s centre toward (tx, ty) leaves the box (plus a small gap)."""
        spec = boxes[key]; x, y = spec[0], spec[1]
        w, h = spec[4:6] if len(spec) > 4 else (1.9, 0.9)
        dx, dy = (tx - x) * sx, (ty - y) * sy
        t = min((w / 2 * sx + 0.06) / abs(dx) if dx else np.inf, (h / 2 * sy + 0.06) / abs(dy) if dy else np.inf)
        return x + dx * t / sx, y + dy * t / sy

    for a, b, label, rad in arrows:
        (xa, ya), (xb, yb) = boxes[a][:2], boxes[b][:2]
        mx, my = (xa + xb) / 2 * sx, (ya + yb) / 2 * sy
        cx, cy = mx + rad * (yb - ya) * sy, my - rad * (xb - xa) * sx      # arc3 control point, in inches
        x1, y1 = edge(a, cx / sx, cy / sy); x2, y2 = edge(b, cx / sx, cy / sy)
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=16, shrinkA=0, shrinkB=0,
                                    connectionstyle=f"arc3,rad={rad}"))
        if label:
            m1x, m1y = (x1 + x2) / 2 * sx, (y1 + y2) / 2 * sy
            qx, qy = m1x + rad * (y2 - y1) * sy, m1y - rad * (x2 - x1) * sx
            ax.text((m1x + qx) / 2 / sx, (m1y + qy) / 2 / sy, label, ha="center", va="center", fontsize=8, style="italic",
                    color="#444444", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    for x, y, text, kw in notes:
        ax.text(x, y, text, **{"ha": "center", "va": "center", "fontsize": 8.5, "color": "#444444", **kw})
    if title:
        ax.set_title(title, fontsize=11, weight="bold", loc="left")
    fig.savefig(path); plt.close(fig)

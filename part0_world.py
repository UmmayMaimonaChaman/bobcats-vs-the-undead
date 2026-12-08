"""Part 0 · The world: the campus, one outbreak, two hundred outbreaks, and the conditions we do not control."""
from pathlib import Path
from viz import *

IMG = Path(__file__).resolve().parent.parent / "medium_series" / "images"; IMG.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(7.4, 5.1))
draw(ax, title="Campus map: ground type, hills (10 m contours), the river and its three bridges", labels=True, noise=TOWARD)
legend(fig, zombies=False); fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(IMG / "p1_campus_map.png"); plt.close(fig)

one = simulate(n=1, seed=1)[0]
fig, axes = plt.subplots(1, 4, figsize=(14, 2.9))
for ax, t in zip(axes, (10, 25, 40, 55)):
    draw(ax, one, t, title=f"step {t}", noise=TOWARD if t == 10 else None)
legend(fig); fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(IMG / "p1_outbreak_strip.png"); plt.close(fig)
print("one outbreak, seed 1: survivors bitten", int(survivors_lost(one[None])[0]), "of 36")
gif([("One outbreak: concert noise to the east, nobody intervenes", one, None)], IMG / "p1_outbreak.gif", fps=9)

ENSEMBLE = simulate(n=200, seed=0); N = len(ENSEMBLE)
lost = survivors_lost(ENSEMBLE)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.7), gridspec_kw={"width_ratios": [1.35, 1, 1]})
ax = axes[0]
prob = upsample((ENSEMBLE >= 0).mean(0).astype(float))
ax.imshow(0.35 * BASE_MAP.mean(-1, keepdims=True).repeat(3, -1) + 0.62, extent=EXTENT)
im = ax.imshow(np.ma.masked_where((prob < 0.02) | (KIND_UP == RIVER), prob), cmap="Greens", vmin=0, vmax=1, alpha=0.9, extent=EXTENT)
ax.add_patch(plt.Rectangle((LIB[1].start - 0.5, LIB[0].start - 0.5), 6, 6, fill=False, ec=INK, lw=1.2))
ax.set_title(f"Chance each block is overrun by step {HORIZON}", fontsize=9, loc="left"); ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02).set_label("share of the 200 runs")
ax = axes[1]
ts = np.arange(HORIZON + 1)
growth = np.stack([((ENSEMBLE >= 0) & (ENSEMBLE <= t)).sum((1, 2)) for t in ts], 1)
q10, q25, q50, q75, q90 = np.percentile(growth, [10, 25, 50, 75, 90], axis=0)
ax.fill_between(ts, q10, q90, color=GREEN, alpha=0.15, lw=0, label="10th–90th percentile")
ax.fill_between(ts, q25, q75, color=GREEN, alpha=0.3, lw=0, label="25th–75th percentile")
ax.plot(ts, q50, color=GREEN, lw=2, label="median")
ax.set_xlabel("step"); ax.set_ylabel("blocks overrun"); ax.set_title("Horde growth across 200 runs", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=7.5); tidy(ax)
ax = axes[2]
ax.hist(lost, bins=np.arange(-0.5, 37.5, 2), color=GREEN, edgecolor="white", lw=1.5)
ax.set_xlabel("survivors bitten (of 36)"); ax.set_ylabel("runs"); ax.set_title("Damage to the library across 200 runs", fontsize=9, loc="left"); tidy(ax)
fig.tight_layout(); fig.savefig(IMG / "p1_ensemble.png"); plt.close(fig)

k = int((lost > 0).sum()); lo, hi = wilson(k, N)
print(f"library breached in {k} of {N} runs: {k / N:.0%} (95% CI {lo:.0%} to {hi:.0%}); {lost.mean():.1f} survivors bitten on average")
for name in BRIDGES:
    a = bridge_arrival(ENSEMBLE, name); h = np.isfinite(a)
    print(f"  {name:6s} bridge: reached in {h.mean():4.0%} of runs; median step {np.median(a[h]):.0f} "
          f"(10th–90th {np.percentile(a[h], 10):.0f} to {np.percentile(a[h], 90):.0f})")

noises, panics = [2, 4, 6, 8, 10], [0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
nn, pp = np.meshgrid(noises, panics)
sweep = simulate(n=30 * nn.size, noise=np.repeat(nn.ravel(), 30).astype(float), panic=np.repeat(pp.ravel(), 30), seed=5)
mean_lost = survivors_lost(sweep).reshape(len(panics), len(noises), 30).mean(2)
fig, ax = plt.subplots(figsize=(5.4, 3.5))
ax.imshow(mean_lost, cmap="Greens", vmin=0, vmax=36, origin="lower", aspect="auto")
ax.set_xticks(range(len(noises)), noises); ax.set_yticks(range(len(panics)), panics)
ax.set_xlabel("concert noise (pull strength), toward east"); ax.set_ylabel("panic level")
for i in range(len(panics)):
    for j in range(len(noises)):
        ax.text(j, i, f"{mean_lost[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if mean_lost[i, j] > 20 else INK)
ax.set_title("Survivors bitten (mean of 30 runs), no intervention", fontsize=9, loc="left"); ax.spines[:].set_visible(False); ax.tick_params(length=0)
fig.tight_layout(); fig.savefig(IMG / "p1_sweep.png"); plt.close(fig)
print("sweep (rows = panic 0.6..1.1, cols = noise 2..10):\n", np.round(mean_lost, 1))
np.save(Path(__file__).parent / "_ensemble.npy", ENSEMBLE)

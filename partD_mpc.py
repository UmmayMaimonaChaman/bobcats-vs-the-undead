"""Part D · An agent with no language model: forecast -> policy -> act -> the campus responds, repeated.
The concert noise swings from north-east to south-east (a fire alarm goes off) at a step nobody knows in advance."""
from pathlib import Path
from viz import *
from agent_core import ScriptedLLM

IMG = Path(__file__).resolve().parent.parent / "medium_series" / "images"
BASE = bite_base(CAMPUS["ground"], CAMPUS["elev"])

def forecast_arrival(state, noise, toward, panic, blocked=None):
    """Minimum-travel-time forecast (Finney 2002 style): earliest step the horde could reach each cell if each move took 1/p steps."""
    passable = (state == HUMAN) & (BASE[0] > 0) & (True if blocked is None else ~blocked)
    cost = [np.where(passable, 1 / np.clip(BASE[i] * np.exp(noise * (C1 + C2 * (np.cos(np.arctan2(dr, dc) - toward) - 1))) * panic, 1e-3, 1), np.inf)
            for i, (dr, dc) in enumerate(OFFSETS)]
    T = np.full((H + 2, W + 2), np.inf); inner = T[1:-1, 1:-1]; inner[state == ZOMBIE] = 0
    for _ in range(80):
        for i, (dr, dc) in enumerate(OFFSETS):
            np.minimum(inner, T[1 - dr:H + 1 - dr, 1 - dc:W + 1 - dc] + cost[i], out=inner)
    return inner.copy()

ens = np.load(Path(__file__).parent / "_ensemble.npy")
start = np.zeros((H, W), np.int8); start[ZERO] = ZOMBIE
fc = forecast_arrival(start, NOISE, np.radians(COMPASS["E"]), PANIC)
usually = ((ens >= 0).mean(0) > 0.5) & np.isfinite(fc)
x, yv = fc[usually], np.nanmedian(np.where(ens >= 0, ens, np.nan)[:, usually], axis=0)
scale = float(x @ yv / (x @ x))
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.7), gridspec_kw={"width_ratios": [1.35, 1]})
ax = axes[0]
im = ax.imshow(np.where(np.isfinite(fc), fc, np.nan), cmap="Greens_r", vmin=0, vmax=90, extent=EXTENT)
cs_ = ax.contour(np.where(np.isfinite(fc), fc, 200), levels=range(10, 80, 10), colors=INK, linewidths=0.6, alpha=0.7); ax.clabel(cs_, fmt="%d", fontsize=6.5)
ax.plot(ZERO[1], ZERO[0], marker="*", color="#C6FF3D", markersize=12, markeredgecolor=INK); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Forecast: step at which the horde is expected to arrive", fontsize=9, loc="left")
fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02).set_label("forecast arrival step (dark = soon)")
ax = axes[1]
ax.scatter(x, yv, s=6, color=GREEN, alpha=0.35, lw=0)
ax.plot([0, 70], [0, 70], color=INK, lw=1, label="perfect forecast")
ax.plot([0, 90], [0, 90 * scale], color=PINK, lw=2, label=f"best fit: simulated = {scale:.2f} × forecast")
ax.set_xlim(0, 90); ax.set_ylim(0, 60); ax.set_xlabel("forecast arrival step"); ax.set_ylabel("simulated arrival (median of 200 runs)")
ax.legend(frameon=False, fontsize=8); ax.set_title("Forecast vs simulation, one dot per block", fontsize=9, loc="left"); tidy(ax, "both")
fig.tight_layout(); fig.savefig(IMG / "p5_forecast.png"); plt.close(fig)
print(f"forecast check: correlation {np.corrcoef(x, yv)[0, 1]:.2f}; horde arrives in about {scale:.0%} of forecast time")

def open_rows(blocked, b): return [r for r in BRIDGES[b] if not blocked[r, CAMPUS["river"][r]]]
def bridge_forecast(state, toward, blocked, protect):
    T = forecast_arrival(state, NOISE, toward, PANIC, blocked)
    return {b: min(T[r, CAMPUS["river"][r]] for r in open_rows(blocked, b)) for b in protect if open_rows(blocked, b)}
def policy(state, toward, blocked, protect):
    eta = bridge_forecast(state, toward, blocked, protect)
    return min(eta, key=eta.get) if eta else None

TEAM_RATE = 4
def episode(mode, seed, protect=tuple(BRIDGES)):
    rng = np.random.default_rng(seed)
    swing_at = np.random.default_rng(1000 + seed).integers(8, 18)
    state = np.zeros((1, H, W), np.int8); state[0, ZERO[0], ZERO[1]] = ZOMBIE; age = np.zeros_like(state)
    built_at, order, target, targets = np.full((H, W), -1), None, None, []
    bitten = np.where(state[0] == ZOMBIE, 0, -1)
    for t in range(HORIZON):
        blocked = built_at >= 0
        toward = np.radians(COMPASS["NE" if t < swing_at else "SE"])           # observe the noise
        if mode == "re-forecast" and t % 2 == 0:
            target = policy(state[0], toward, blocked, protect)
        elif mode == "plan once":
            if order is None:
                eta = bridge_forecast(state[0], toward, blocked, protect); order = sorted(eta, key=eta.get)
            target = next((b for b in order if open_rows(blocked, b)), None)
        if target and t % TEAM_RATE == TEAM_RATE - 1:
            r = open_rows(blocked, target)[0]; built_at[r, CAMPUS["river"][r]:CAMPUS["river"][r] + 2] = t
        state, age = step(state, age, BASE, np.array([NOISE]), np.array([toward]), np.array([PANIC]), rng, (built_at >= 0)[None])
        targets.append(target)
        bitten[(state[0] == ZOMBIE) & (bitten < 0)] = t + 1
    return bitten, built_at, targets, swing_at

MODES, EPISODES = ("none", "plan once", "re-forecast"), range(24)
results = {m: [episode(m, s) for s in EPISODES] for m in MODES}
lost = {m: np.array([survivors_lost(r[0][None])[0] for r in results[m]]) for m in MODES}
for m in MODES:
    k = int((lost[m] > 0).sum()); lo, hi = wilson(k, 24)
    print(f"{m:12s}: library breached in {k:2d} of 24 ({k / 24:.0%}, 95% CI {lo:.0%}-{hi:.0%}); {lost[m].mean():.1f} bitten on average")
diff = lost["plan once"] - lost["re-forecast"]
boot = np.random.default_rng(1).choice(diff, (5000, len(diff))).mean(1)
print(f"re-forecasting saves {diff.mean():.1f} survivors per outbreak (bootstrap 95% CI {np.percentile(boot, 2.5):.1f} to {np.percentile(boot, 97.5):.1f})")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw={"width_ratios": [1, 1.1]})
ax = axes[0]; jit = np.random.default_rng(0).uniform(-0.17, 0.17, 24)
for i, m in enumerate(MODES):
    ax.scatter(i + jit, lost[m], s=30, color=GREEN, alpha=0.5, edgecolor="white", lw=0.6)
    ax.hlines(lost[m].mean(), i - 0.3, i + 0.3, color=INK, lw=2); ax.text(i + 0.34, lost[m].mean(), f"mean {lost[m].mean():.1f}", va="center", fontsize=8)
ax.set_xticks(range(3), ["no team", "plan once", "re-forecast"]); ax.set_xlim(-0.5, 2.95); ax.set_ylabel("survivors bitten (of 36)")
ax.set_title("24 outbreaks, each with its own noise swing", fontsize=9, loc="left"); tidy(ax)
ax = axes[1]
ax.hist(diff, bins=np.arange(-38, 42, 4), color=GREEN, edgecolor="white", lw=1.5); ax.axvline(0, color=INK, lw=1)
ax.set_xlabel("survivors saved by re-forecasting, outbreak by outbreak"); ax.set_ylabel("outbreaks")
ax.set_title("Paired: same outbreak, same noise swing, same dice", fontsize=9, loc="left"); tidy(ax)
fig.tight_layout(); fig.savefig(IMG / "p5_policies.png"); plt.close(fig)

worst = int(np.argmax(diff))
gif([(m.capitalize(), results[m][worst][0], results[m][worst][1]) for m in ("plan once", "re-forecast")],
    IMG / "p5_plan_vs_reforecast.gif", steps=range(0, HORIZON + 1, 2), fps=5)
print(f"GIF outbreak #{worst}: plan once lost {lost['plan once'][worst]}, re-forecast lost {lost['re-forecast'][worst]}; noise swung at step {results['plan once'][worst][3]}")

GOAL = "Protect the library. The dorms behind the north bridge were evacuated hours ago."
reply = ScriptedLLM(["PROTECT: middle, south"])([{"role": "user", "content": GOAL}])
protect = tuple(b for b in BRIDGES if b in reply.split("PROTECT:")[-1])
focused = np.array([survivors_lost(episode("re-forecast", s, protect=protect)[0][None])[0] for s in EPISODES])
gain = lost["re-forecast"] - focused; boot = np.random.default_rng(2).choice(gain, (5000, 24)).mean(1)
print(f"LLM reads goal -> {reply} -> protect {protect}")
print(f"defending {' and '.join(protect)} only: {focused.mean():.1f} bitten vs {lost['re-forecast'].mean():.1f} defending all three; "
      f"saves {gain.mean():.1f} (95% CI {np.percentile(boot, 2.5):.1f} to {np.percentile(boot, 97.5):.1f})")

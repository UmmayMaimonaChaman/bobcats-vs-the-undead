"""campus_sim.py — a zombie outbreak on a hilly campus split by a river.

A probabilistic cellular automaton on a 48 x 72 grid (one cell = one 100 m block). Same skeleton as the
workshop's wildfire model (Alexandridis et al., 2008 style), re-skinned and with three rule changes:

  * zombies are pulled TOWARD NOISE (a concert, a siren) the way fire is pushed by wind;
  * zombies are SLOWER UPHILL (fire is faster uphill) — the campus stairs finally save lives;
  * a zombie stays active for LIFE steps, then collapses (fire burns out after one step);
  * now and then a zombie grabs an e-scooter and lands several blocks closer to the noise ("scooter spotting").

    from campus_sim import *
    outbreak = simulate(n=100)                      # today: noise 6 toward E, panic 0.9, 55 steps
    survivors_lost(outbreak).mean()                 # of the 36 survivors in the library, how many were bitten
    simulate(n=100, barricaded=("middle",))         # with the middle bridge barricaded
    bridge_arrival(outbreak, "middle")              # step at which the horde reached each bridge (inf = never)
    wilson(k, n)                                    # 95% interval for a proportion
"""
import math
import numpy as np

B0, C1, C2, A_SLOPE, CELL = 0.50, 0.045, 0.131, 0.060, 100.0       # base bite chance, noise pull, slope penalty, metres
LIFE = 2                                                           # steps a zombie stays active before collapsing
SCOOTER_RATE, SCOOTER_REACH = 0.0004, 0.4                          # scooter spotting: rare, reach grows with noise
HUMAN, ZOMBIE, DOWN = 0, 1, 2
RIVER, WALL, QUAD, TREES, HALLS, LIBRARY = 0, 1, 2, 3, 4, 5
CROWD = {QUAD: (-0.4, 0.0), TREES: (0.4, -0.3), HALLS: (0.4, 0.0), LIBRARY: (-0.4, 0.0)}   # (p_crowd, p_density)
OFFSETS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

def shift(a, dr, dc, fill=0):
    """Move every value in the grid(s) `a` by (dr, dc) cells; cells that scroll in get `fill`."""
    out = np.full_like(a, fill); h, w = a.shape[-2:]
    out[..., max(dr, 0):h + min(dr, 0), max(dc, 0):w + min(dc, 0)] = a[..., max(-dr, 0):h + min(-dr, 0), max(-dc, 0):w + min(-dc, 0)]
    return out

def bite_base(ground, elev):
    """Bite probability from each of the 8 neighbours with no noise: crowd and slope terms. Shape (8, H, W)."""
    crowd = np.zeros(ground.shape, np.float32)
    for kind, (p_c, p_d) in CROWD.items():
        crowd[ground == kind] = (1 + p_c) * (1 + p_d)
    base = np.zeros((8,) + ground.shape, np.float32)
    for i, (dr, dc) in enumerate(OFFSETS):
        rise = elev - shift(elev, dr, dc)                                  # this cell minus the zombie's cell
        slope = np.degrees(np.arctan(rise / (CELL * np.hypot(dr, dc))))    # positive when the zombie must climb
        base[i] = B0 * crowd * np.exp(-A_SLOPE * slope)                    # uphill is SLOWER for zombies
    return base

def step(state, age, base, noise, toward, panic, rng, blocked=None, scooters=True):
    """One time step for a batch of N outbreaks. state, age: (N, H, W). noise, toward (radians), panic: (N,)."""
    active = state == ZOMBIE
    can_bite = (state == HUMAN) & (base[0] > 0)
    if blocked is not None:
        can_bite &= ~blocked                                               # barricades
    safe = np.ones(state.shape, np.float32)                                # chance that no neighbour bites the cell
    for i, (dr, dc) in enumerate(OFFSETS):
        p_noise = np.exp(noise * (C1 + C2 * (np.cos(np.arctan2(dr, dc) - toward) - 1)))
        p = np.minimum(base[i] * (p_noise * panic).astype(np.float32)[:, None, None], 1)
        safe *= 1 - p * shift(active, dr, dc)
    new, new_age = state.copy(), age.copy()
    bitten = can_bite & (rng.random(state.shape, dtype=np.float32) > safe)
    new[bitten], new_age[bitten] = ZOMBIE, 0
    new_age[active] += 1
    new[active & (new_age >= LIFE)] = DOWN                                 # zombies collapse after LIFE steps
    if scooters:                                                           # a zombie on an e-scooter, carried toward the noise
        n, r, c = np.nonzero(active & (rng.random(state.shape) < SCOOTER_RATE * noise[:, None, None]))
        dist, angle = rng.exponential(SCOOTER_REACH * noise[n]), toward[n] + rng.normal(0, 0.25, len(n))
        rr, cc = np.round(r + dist * np.sin(angle)).astype(int), np.round(c + dist * np.cos(angle)).astype(int)
        ok = (rr >= 0) & (rr < state.shape[1]) & (cc >= 0) & (cc < state.shape[2])
        n, rr, cc = n[ok], rr[ok], cc[ok]
        lands = can_bite[n, rr, cc] & (new[n, rr, cc] == HUMAN)
        new[n[lands], rr[lands], cc[lands]] = ZOMBIE; new_age[n[lands], rr[lands], cc[lands]] = 0
    return new, new_age

def run_outbreak(ground, elev, patient_zero, steps, n=1, noise=6.0, toward=0.0, panic=1.0, blocked=None, seed=0, scooters=True):
    """Run n outbreaks. Returns `bitten`: for every run and cell, the step at which it turned (-1 = never)."""
    rng, base = np.random.default_rng(seed), bite_base(ground, elev)
    noise, toward, panic = (np.broadcast_to(np.asarray(v, float), (n,)) for v in (noise, toward, panic))
    state = np.zeros((n,) + ground.shape, np.int8); state[:, patient_zero[0], patient_zero[1]] = ZOMBIE
    age = np.zeros_like(state)
    bitten = np.where(state == ZOMBIE, 0, -1).astype(np.int16)
    for t in range(1, steps + 1):
        state, age = step(state, age, base, noise, toward, panic, rng, blocked, scooters)
        bitten[(state == ZOMBIE) & (bitten < 0)] = t
    return bitten

# %% ------------------------------------------------------------------ the campus
H, W = 48, 72
BRIDGES = {"north": range(6, 10), "middle": range(22, 26), "south": range(38, 42)}
LIB, ZERO = (slice(31, 37), slice(54, 60)), (24, 8)               # the library (36 survivors) and the chemistry lab
COMPASS = {"E": 0, "SE": 45, "S": 90, "SW": 135, "W": 180, "NW": 225, "N": 270, "NE": 315}   # direction the NOISE is
NOISE, TOWARD, PANIC, HORIZON = 6.0, "E", 0.9, 55                # tonight: a concert east of the river

def blur(a, times):
    for _ in range(times):
        a = (a + np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 5
    return a

def make_campus(seed=3):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    river = (36 + np.round(3 * np.sin(np.arange(H) / 7))).astype(int)
    d = xx - river[:, None]
    elev = 60 * (1 - np.exp(-(d / 22) ** 2))                                   # a gentle river valley
    for r, c, height, size in [(10, 14, 45, 7), (34, 20, 35, 8), (14, 58, 40, 7), (40, 64, 50, 7), (26, 4, 25, 6)]:
        elev += height * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / (2 * size ** 2))   # the hills (and their stairs)
    rough = blur(rng.standard_normal((H, W)), 8)
    elev = np.maximum(elev + 4 * rough / rough.std(), 0)
    patch = blur(rng.standard_normal((H, W)), 5); patch /= patch.std()
    ground = np.full((H, W), TREES)
    ground[elev + 12 * patch > 55] = HALLS
    ground[(np.abs(d) < 5) & (patch < 0.3)] = QUAD
    walls = blur(rng.standard_normal((H, W)), 2)
    ground[(walls > 2.2 * walls.std()) & (elev > 40)] = WALL
    for r in range(H):
        ground[r, river[r]:river[r] + 2] = RIVER
    for rows in BRIDGES.values():
        for r in rows:
            ground[r, river[r]:river[r] + 2] = QUAD
    ground[29:39, 51:63] = np.where(ground[29:39, 51:63] == RIVER, RIVER, QUAD)   # the open lawn around the library
    ground[LIB] = LIBRARY
    return dict(ground=ground, elev=elev, river=river)

CAMPUS = make_campus()

def barricade(*names):
    """Cells blocked by the team: the named bridges."""
    mask = np.zeros((H, W), bool)
    for name in names:
        for r in BRIDGES[name]:
            mask[r, CAMPUS["river"][r]:CAMPUS["river"][r] + 2] = True
    return mask

def simulate(n=1, steps=None, noise=None, toward=None, panic=None, barricaded=(), seed=0):
    """Run n outbreaks under tonight's conditions unless told otherwise. Returns bite steps, shape (n, H, W)."""
    toward = np.radians(COMPASS[toward or TOWARD]) if isinstance(toward or TOWARD, str) else toward
    return run_outbreak(CAMPUS["ground"], CAMPUS["elev"], ZERO, steps or HORIZON, n, NOISE if noise is None else noise, toward,
                        PANIC if panic is None else panic, barricade(*barricaded)[None] if barricaded else None, seed)

# what we measure
def survivors_lost(bitten): return (bitten[:, LIB[0], LIB[1]] >= 0).sum((1, 2))
def area_overrun(bitten):   return (bitten >= 0).sum((1, 2))                       # blocks overrun
def bridge_arrival(bitten, name):
    """Step at which each run's horde reached the named bridge (inf = never)."""
    a = np.stack([bitten[:, r, CAMPUS["river"][r]] for r in BRIDGES[name]], 1).astype(float)
    return np.where(a >= 0, a, np.inf).min(1)

def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion k/n."""
    p, den = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)

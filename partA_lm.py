"""Part A · A language model from scratch: counted, learned, then with attention — trained on a survival log."""
import random
from pathlib import Path
from viz import *

IMG = Path(__file__).resolve().parent.parent / "medium_series" / "images"

SURVIVAL_LOG = """
the horde started at the chem lab west of the river at dusk . the noise pulled the horde east toward the library .
the horde moved east and reached the river . the horde crossed the river at the middle bridge .
the team blocked the middle bridge before the horde reached the river . the horde stopped at the river .
the noise moved south and the horde moved toward the south bridge . the team ran to the south bridge .
the team blocked the south bridge and the horde stopped . a zombie on a scooter crossed the river and bit a student .
the horde collapsed at dawn . the library did not fall .
"""
words = SURVIVAL_LOG.split()

follows = {}
for a, b in zip(words, words[1:]):
    follows.setdefault(a, []).append(b)

def tiny_lm(prompt, n_words=18, seed=0):
    rng, word, out = random.Random(seed), prompt.split()[-1], []
    for _ in range(n_words):
        word = rng.choice(follows.get(word, words)); out.append(word)
    return " ".join(out)

after_the = pd_counts = {w: follows["the"].count(w) for w in sorted(set(follows["the"]))}
print("after 'the', the counting model has seen:", after_the)
for seed in range(3):
    print(f"the team -> {tiny_lm('the team', seed=seed)}")

fig, ax = plt.subplots(figsize=(6.4, 2.8))
items = sorted(after_the.items(), key=lambda kv: -kv[1]); total = sum(after_the.values())
ax.bar([k for k, _ in items], [v / total for _, v in items], color=GREEN, edgecolor="white")
for i, (_, v) in enumerate(items):
    ax.text(i, v / total + 0.01, f"{v}×", ha="center", fontsize=8)
ax.set_ylabel("P(next word | 'the')"); ax.set_title("The counting model: everything it knows about what follows 'the'", fontsize=9, loc="left"); tidy(ax)
fig.tight_layout(); fig.savefig(IMG / "p2_bigram_counts.png"); plt.close(fig)

# learned, one word of context
sentences = [s.split() + ["."] for s in SURVIVAL_LOG.split(" .") if s.strip()]
vocab = sorted({w for s in sentences for w in s}); V = len(vocab)
tokens = [np.array([vocab.index(w) for w in s]) for s in sentences]
pairs = np.array([(a, b) for t in tokens for a, b in zip(t[:-1], t[1:])]); first, nxt = pairs[:, 0], pairs[:, 1]

def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

counts = np.zeros((V, V)); np.add.at(counts, (first, nxt), 1)
p_count = counts / counts.sum(1, keepdims=True).clip(1)
count_loss = -np.mean(np.log(p_count[first, nxt]))
rng = np.random.default_rng(0)
E1, U1 = rng.normal(0, 0.1, (V, 16)), rng.normal(0, 0.1, (16, V)); hist1 = []
for _ in range(800):
    p = softmax(E1[first] @ U1)
    hist1.append(-np.mean(np.log(p[np.arange(len(pairs)), nxt])))
    p[np.arange(len(pairs)), nxt] -= 1; p /= len(pairs)
    gE = np.zeros_like(E1); np.add.at(gE, first, p @ U1.T); gU = E1[first].T @ p
    E1 -= 1.0 * gE; U1 -= 1.0 * gU
print(f"{len(sentences)} sentences, {V} words, {len(pairs)} pairs")
print(f"learned model loss: {hist1[0]:.2f} -> {hist1[-1]:.2f}; counting model loss: {count_loss:.2f}")

# attention
def attn_forward(params, t):
    E, A, U = params; X = E[t]; n, d = X.shape
    earlier = np.tril(np.ones((n, n), bool), -1)
    w = softmax(np.where(earlier, X @ A @ X.T / np.sqrt(d), -1e9)) * earlier
    Hh = X + w @ X
    return X, w, Hh, softmax(Hh @ U)

def attn_grad(params, toks):
    E, A, U = params; gE, gA, gU = np.zeros_like(E), np.zeros_like(A), np.zeros_like(U); tot = cnt = 0
    for t in toks:
        X, w, Hh, prob = attn_forward(params, t); n, d = X.shape; rows = np.arange(n - 1)
        tot -= np.log(prob[rows, t[1:]]).sum(); cnt += n - 1
        ds = prob.copy(); ds[rows, t[1:]] -= 1; ds[-1] = 0
        gU += Hh.T @ ds; dH = ds @ U.T; dX = dH + w.T @ dH; dw = dH @ X.T
        dS = w * (dw - (w * dw).sum(1, keepdims=True))
        gA += X.T @ dS @ X / np.sqrt(d); dX += (dS @ (X @ A.T) + dS.T @ (X @ A)) / np.sqrt(d)
        np.add.at(gE, t, dX)
    return tot / cnt, [g / cnt for g in (gE, gA, gU)]

rng = np.random.default_rng(0)
att = [rng.normal(0, 0.1, (V, 16)), rng.normal(0, 0.1, (16, 16)), rng.normal(0, 0.1, (16, V))]; hist2 = []
for _ in range(800):
    loss, grads = attn_grad(att, tokens); hist2.append(loss)
    for p_, g in zip(att, grads):
        p_ -= 2.0 * g

example = "the team blocked the middle bridge before the horde reached the river .".split()
t = np.array([vocab.index(w) for w in example]); _, weights, _, prob = attn_forward(att, t)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1, 1.3]})
ax = axes[0]
ax.axhline(count_loss, color="#777777", lw=1); ax.text(790, count_loss + 0.07, "counting model", ha="right", fontsize=8, color="#555")
ax.plot(hist1, color=BLUE, lw=2); ax.plot(hist2, color=PINK, lw=2)
ax.text(805, hist1[-1] + 0.02, "learned,\nsees one word", fontsize=8, va="bottom"); ax.text(805, hist2[-1], "with attention", fontsize=8, va="center")
ax.set_xlim(0, 1010); ax.set_ylim(0, 3.9); ax.set_xlabel("training step"); ax.set_ylabel("loss (average surprise at the next word)")
ax.set_title("Training: the loss falls as the numbers are nudged", fontsize=9, loc="left"); tidy(ax)
ax = axes[1]; n = len(example) - 1
ax.imshow(np.where(np.tril(np.ones((n, n), bool), -1), weights[:n, :n], np.nan), cmap="Greens", vmin=0, vmax=1, aspect="auto")
for i in range(n):
    for j in range(i):
        if weights[i, j] >= 0.15:
            ax.text(j, i, f"{weights[i, j]:.0%}", ha="center", va="center", fontsize=7, color="white" if weights[i, j] > 0.55 else INK)
    ax.text(n - 0.2, i, f"→ {vocab[prob[i].argmax()]}", va="center", fontsize=8)
ax.set_xticks(range(n), example[:n], rotation=45, ha="right"); ax.set_yticks(range(n), example[:n]); ax.set_xlim(-0.5, n + 2.2)
ax.set_xlabel("...looks back at this earlier word", loc="left"); ax.set_ylabel("when the model is at this word...")
ax.set_title("Attention in one sentence (right: the word it predicts next)", fontsize=9, loc="left"); ax.tick_params(length=0); ax.spines[:].set_visible(False)
fig.tight_layout(); fig.savefig(IMG / "p2_loss_attention.png"); plt.close(fig)

top2 = lambda pr: ", ".join(f"{vocab[i]} {pr[i]:.0%}" for i in np.argsort(pr)[::-1][:2])
print(f"loss with attention: {hist2[-1]:.2f} (counting: {count_loss:.2f})")
print(f"after 'the' — counting model, whatever came before: {top2(p_count[vocab.index('the')])}")
for ctx in ("the team blocked the", "the team blocked the middle bridge before the", "the team blocked the middle bridge before the horde reached the"):
    c = np.array([vocab.index(w) for w in ctx.split()])
    print(f"  attention after '...{' '.join(ctx.split()[-2:])}': {top2(attn_forward(att, c)[3][-1])}")

def sample_learned(prompt, n_words=16, seed=0):
    r, out, w = np.random.default_rng(seed), [], vocab.index(prompt.split()[-1])
    for _ in range(n_words):
        w = r.choice(V, p=softmax(E1[w] @ U1)); out.append(vocab[w])
    return " ".join(out)

def sample_attn(prompt, n_words=16, seed=0):
    r, tt = np.random.default_rng(seed), [vocab.index(w) for w in prompt.split()]
    for _ in range(n_words):
        tt.append(r.choice(V, p=attn_forward(att, np.array(tt))[3][-1]))
    return " ".join(vocab[i] for i in tt[len(prompt.split()):])

for seed in range(2):
    print(f"counted  : the team {tiny_lm('the team', 16, seed)}")
    print(f"learned  : the team {sample_learned('the team', seed=seed)}")
    print(f"attention: the team {sample_attn('the team', seed=seed)}\n")

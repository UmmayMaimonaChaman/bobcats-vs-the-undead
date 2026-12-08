"""Render the posts' equations as PNGs (Medium has no LaTeX support)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IMG = Path(__file__).resolve().parent.parent / "medium_series" / "images"
plt.rcParams.update({"mathtext.fontset": "cm", "savefig.dpi": 200})

EQS = {
    "eq_bite": (r"$p_{\mathrm{bite}} = \beta_0\,(1+p_{\mathrm{crowd}})(1+p_{\mathrm{dens}})\;\cdot\;"
                r"e^{\,V\,(c_1 + c_2(\cos\theta - 1))}\;\cdot\;e^{-a\,\theta_s}\;\cdot\;\mathrm{panic}$",
                "crowd  x  noise pull (V = loudness, theta = angle to the noise)  x  stairs (theta_s = slope)  x  panic"),
    "eq_escape": (r"$P(\mathrm{still\ human}) = \prod_{i=1}^{8}\left(1 - p_i\,z_i\right)$",
                  "z_i = 1 if neighbour i is an active zombie"),
    "eq_wilson": (r"$\frac{\hat p + z^2/2n}{1+z^2/n}\;\pm\;\frac{z}{1+z^2/n}\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}},"
                  r"\qquad \hat p = k/n$",
                  "the Wilson 95% interval (z = 1.96)"),
    "eq_softmax": (r"$P(w_{t+1}=j \mid w_t) = \frac{e^{s_j}}{\sum_k e^{s_k}},\qquad "
                   r"\mathcal{L} = -\frac{1}{N}\sum \log P(\mathrm{true\ next\ word})$",
                   "softmax turns scores into probabilities; the loss is average surprise"),
    "eq_attention": (r"$\alpha_{ij} = \mathrm{softmax}_j\!\left(\frac{x_i^{\top} A\, x_j}{\sqrt{d}}\right)\;(j<i),\qquad "
                     r"h_i = x_i + \sum_{j<i} \alpha_{ij}\, x_j$",
                     "each word scores the earlier words, then mixes them into itself"),
    "eq_szr": (r"$\mathrm{bites}_t = \beta\,\frac{S_t Z_t}{N},\qquad Z_{t+1} = Z_t + \mathrm{bites}_t - \gamma Z_t,"
               r"\qquad R_0 = \frac{\beta}{\gamma} = \frac{0.42}{0.20} = 2.1$",
               "the SZR model behind bites.csv"),
    "eq_travel": (r"$T(\mathrm{cell}) = \min_{\mathrm{neighbours}\ n}\left[\,T(n) + \frac{1}{p_{n\to \mathrm{cell}}}\right]$",
                  "minimum travel time: the forecast in Part 5"),
}

for name, (tex, caption) in EQS.items():
    fig = plt.figure(figsize=(9, 1.25))
    fig.text(0.5, 0.62, tex, ha="center", va="center", fontsize=17)
    fig.text(0.5, 0.12, caption, ha="center", va="center", fontsize=10, color="#555555", style="italic")
    fig.savefig(IMG / f"{name}.png", bbox_inches="tight", pad_inches=0.15, facecolor="white"); plt.close(fig)
print("equations written:", ", ".join(EQS))

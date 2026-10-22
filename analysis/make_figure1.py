"""Figure 1: the two-stage hybrid selection protocol, drawn for a reader who starts from a new dataset.

Black and white, 7.48 in wide, Arial, no text smaller than 8.5 pt.

    python3 make_figure1.py
"""
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams.update({
    "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "pdf.fonttype": 42,
})

W, H = 7.48, 8.3
LEFT, RIGHT = 1.72, 6.02          # step boxes
MID = (LEFT + RIGHT) / 2
BOX_H, GAP = 0.64, 0.30
TITLE, BODY = 10.5, 9

STEPS = [
    ("1. Extract features", r"run the feature extractor on the texts; one row per text"),
    ("2. Clean the feature table", r"drop incomplete rows and constant columns; $z$-score the features"),
    ("3. Screen by correlation", r"rank features by $|r|$ with the quality score; keep the top $k$"),
    ("4. Remove collinear features", r"drop the highest-VIF feature until every VIF < 10"),
    ("5. Fit the elastic net", r"tune by 10-fold cross-validation, then fit to the features that remain"),
    ("6. Choose the model", r"the $k$ with the highest adjusted $R^2$; report every feature in that fit"),
]

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x0, x1, yc, h, title, body, rounded=False, body_lines=1):
    if rounded:
        patch = FancyBboxPatch((x0 + 0.08, yc - h / 2 + 0.08), x1 - x0 - 0.16, h - 0.16,
                               boxstyle="round,pad=0.08,rounding_size=0.14", fc="white", ec="black", lw=1.1)
    else:
        patch = Rectangle((x0, yc - h / 2), x1 - x0, h, fc="white", ec="black", lw=1.1)
    ax.add_patch(patch)
    shift = 0.13 if body_lines == 1 else 0.21
    ax.text((x0 + x1) / 2, yc + shift, title, ha="center", va="center", fontsize=TITLE, fontweight="bold")
    ax.text((x0 + x1) / 2, yc - (0.15 if body_lines == 1 else 0.13), body, ha="center", va="center", fontsize=BODY, linespacing=1.25)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="black", shrinkA=0, shrinkB=0, mutation_scale=11))


# input
y = H - 0.45
box(LEFT, RIGHT, y, 0.62, "Your texts and scores", "plain text as written (errors left uncorrected); one quality score per text", rounded=True)
centers = []
prev_bottom = y - 0.31
for title, body in STEPS:
    yc = prev_bottom - GAP - BOX_H / 2
    arrow(MID, prev_bottom, MID, yc + BOX_H / 2)
    box(LEFT, RIGHT, yc, BOX_H, title, body)
    centers.append(yc)
    prev_bottom = yc - BOX_H / 2

# a feature table from another tool joins at Step 2
xs = RIGHT + 0.76
ax.text(xs, centers[0] + 0.02, "or a feature table\nfrom another tool", ha="center", va="center", fontsize=BODY, linespacing=1.25)
ax.plot([xs, xs], [centers[0] - 0.22, centers[1]], color="black", lw=1.1)
arrow(xs, centers[1], RIGHT, centers[1])

# stage brackets on the left
def bracket(y_top, y_bottom, label, sub):
    x = LEFT - 0.2
    ax.plot([x + 0.09, x, x, x + 0.09], [y_top, y_top, y_bottom, y_bottom], color="black", lw=1.1)
    ax.text(x - 0.1, (y_top + y_bottom) / 2 + 0.11, label, ha="right", va="center", fontsize=TITLE, fontweight="bold")
    ax.text(x - 0.1, (y_top + y_bottom) / 2 - 0.11, sub, ha="right", va="center", fontsize=BODY)


bracket(centers[2] + BOX_H / 2, centers[3] - BOX_H / 2, "Stage 1", "filtering")
bracket(centers[4] + BOX_H / 2, centers[4] - BOX_H / 2, "Stage 2", "regularization")

# loop over k on the right: from step 4 back to step 2
xr = RIGHT + 0.42
ax.plot([RIGHT, xr, xr], [centers[4], centers[4], centers[2]], color="black", lw=1.1)
arrow(xr, centers[2], RIGHT, centers[2])
ax.text(xr + 0.14, (centers[2] + centers[4]) / 2, "repeat for $k$ = 5, 10, 15, 20, 25", rotation=90, ha="left", va="center", fontsize=BODY)

# checks
y_checks = 0.6
h_checks = 0.84
split = prev_bottom - 0.3
ax.plot([MID, MID], [prev_bottom, split], color="black", lw=1.1)
xa, xb = 0.3, 3.62
xc, xd = 3.86, 7.18
ax.plot([(xa + xb) / 2, (xc + xd) / 2], [split, split], color="black", lw=1.1)
arrow((xa + xb) / 2, split, (xa + xb) / 2, y_checks + h_checks / 2)
arrow((xc + xd) / 2, split, (xc + xd) / 2, y_checks + h_checks / 2)
ax.text(xa, y_checks + h_checks / 2 + 0.12, "Check the model", ha="left", va="bottom", fontsize=TITLE, fontweight="bold")
box(xa, xb, y_checks, h_checks, "Bootstrap stability",
    "refit the chosen model in 1,000 resamples;\nper feature, share of resamples with |β| > 0.05", rounded=True, body_lines=2)
box(xc, xd, y_checks, h_checks, "Nested cross-validation",
    "repeat Steps 2–6 within each training fold;\nout-of-sample $R^2$ from the held-out texts", rounded=True, body_lines=2)

fig_dir = pathlib.Path(__file__).resolve().parent.parent / "docs" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(fig_dir / "figure1_protocol.png", dpi=500)
fig.savefig(fig_dir / "figure1_protocol.pdf")
print(f"Saved: {fig_dir / 'figure1_protocol.png'}")
print(f"Saved: {fig_dir / 'figure1_protocol.pdf'}")

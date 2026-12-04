"""Draw the counting model and the study design (figures/fig_model.png).

The figure is drawn at its printed width (4.9 in; the builder places it at 3.4 in x 1.45) with sans-serif lettering of at least
8.5 pt, as Springer asks for 8-12 pt Helvetica/Arial at the final size. The page is laid out top-down in data units of equal scale
in x and y, and the figure height is set from the finished layout.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'figures', 'fig_model.png')
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 8.5})
WIDTH_IN, X0, X1 = 4.9, -1.5, 101.5
U = WIDTH_IN * 72 / (X1 - X0)            # points per data unit, the same in x and y
FS, FS_TITLE = 8.5, 9.0
STEP = 1.3 * FS / U                     # line spacing in data units
PAD = 1.7                               # space above and below the text inside a box
fig = plt.figure(figsize=(WIDTH_IN, 6))
ax = fig.add_axes([0, 0, 1, 1])
ax.axis('off')
BLUE, ORANGE, GREEN, GREY = ('#eef3fa', '#2f4b7c'), ('#fdf1e7', '#b5651d'), ('#eaf6ec', '#2e7d32'), ('#f1f1f1', '#555555')


def height(n):
    return n * STEP + 2 * PAD


def box(x, top, w, text, col=BLUE, bold_first=True, h=None):
    """A rounded box whose top edge is at `top`; returns its bottom edge."""
    lines = text.split('\n')
    h = h or height(len(lines))
    ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle='round,pad=0,rounding_size=1.4', fc=col[0], ec=col[1], lw=0.8))
    y0 = top - h / 2 + STEP * (len(lines) - 1) / 2
    for i, ln in enumerate(lines):
        bold = bold_first and i == 0
        ax.text(x + w / 2, y0 - i * STEP, ln, ha='center', va='center', fontsize=FS_TITLE if bold else FS,
                fontweight='bold' if bold else 'normal')
    return top - h


def note(x, y, text, ha='center'):
    ax.text(x, y, text, ha=ha, va='center', fontsize=FS, style='italic', linespacing=1.3)


def arrow(x1, y1, x2, y2, dashed=False):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#333333', shrinkA=0, shrinkB=0,
                                                                  mutation_scale=8, linestyle=(0, (3, 2)) if dashed else '-'))


# ---- the model (top part)
top = 100.0
h1 = height(3)
box(0, top - (h1 - height(2)) / 2, 18, 'Image\n3 × H × W', GREY)
arrow(18, top - h1 / 2, 24, top - h1 / 2)
b1 = box(24, top, 40, 'Pretrained backbone\n(the only part that\nchanges between runs)', ORANGE)
note(83, top - h1 / 2, 'feature maps at\n1/8, 1/16 and 1/32\nof the image size')
top2 = b1 - 7
cw, cx = 27, (0, 36.5, 73)
b2 = top2 - height(3)
for x, lab in zip(cx, ('1/8', '1/16', '1/32')):
    box(x, top2, cw, '1 × 1 conv\n128 ch.\nscale %s' % lab, BLUE, bold_first=False)
for xs, x in zip((34, 44, 54), cx):
    arrow(xs, b1, x + cw / 2, top2)
mid = (top2 + b2) / 2
for x in (cx[1], cx[2]):                 # upsample the coarser map and add it to the finer one
    arrow(x, mid, x - (cx[1] - cw), mid)
    ax.text(x - (cx[1] - cw) / 2, mid + 2.2, '×2, +', ha='center', va='center', fontsize=FS)
    ax.text(x - (cx[1] - cw) / 2, mid - 2.4, 'fuse', ha='center', va='center', fontsize=FS, style='italic')
top3 = b2 - 6
arrow(cw / 2, b2, cw / 2, top3)
b3 = box(0, top3, 50, 'Two dilated depthwise-\nseparable 3 × 3 convolutions', BLUE, bold_first=False)
box(58, top3, 42, 'Density map (1/8)\ncount = sum of the map', GREEN)
arrow(50, (top3 + b3) / 2, 58, (top3 + b3) / 2)
note(50, b3 - 2.2 - STEP / 2, '×2, +: upsample by two and add.\nDecoder and head are the same for every backbone.')
# ---- the study (bottom part)
sep = b3 - 3.8 - 2 * STEP
ax.plot([0, 100], [sep, sep], color='#999999', lw=0.5, ls=(0, (3, 2)))
top4 = sep - 2.5
b4 = box(0, top4, 100, 'Training: 5 seeds, learning rate chosen on 10% held-out\ntraining images, weights after the last step\n'
                       '(no checkpoint or rate is chosen on test images)', GREY, bold_first=False)
top5 = b4 - 5
tw, tx = 24, (0, 25.33, 50.67, 76)
tests = ('1  Own test set\nMAE, RMSE,\npaired tests', '2  Other data\nno adaptation,\nweather, Hajj', '3  Corruptions\n9 kinds × 3\nseverities',
         '4  CPU test\nONNX Runtime,\n8-bit integers')
for i, (x, t) in enumerate(zip(tx, tests)):
    arrow(x + tw / 2, b4, x + tw / 2, top5, dashed=i == 3)
    b5 = box(x, top5, tw, t, GREEN, h=height(3) + 1.5)
note(50, b5 - 2.2 - STEP / 2, 'Tests 1–3: every trained model.\nTest 4 (dashed arrow): the first-seed model of each backbone on Part B.')
bottom = b5 - 3.2 - 2 * STEP
ax.set_xlim(X0, X1)
ax.set_ylim(bottom, top + 1.5)
fig.set_size_inches(WIDTH_IN, (top + 1.5 - bottom) * U / 72)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=400, bbox_inches='tight', pad_inches=0.02)
print('saved', OUT, '%.2f in wide' % (plt.imread(OUT).shape[1] / 400))

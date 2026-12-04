"""Draw the counting model and the study design (figures/fig_model.png), single-column width."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'figures', 'fig_model.png')
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 7})
fig, ax = plt.subplots(figsize=(3.45, 3.55))
ax.set_xlim(-1.5, 101.5)
ax.set_ylim(0, 103.5)
ax.axis('off')
BLUE, ORANGE, GREEN, GREY = ('#eef3fa', '#2f4b7c'), ('#fdf1e7', '#b5651d'), ('#eaf6ec', '#2e7d32'), ('#f1f1f1', '#555555')


def box(x, y, w, h, text, col=BLUE, size=6.5, bold_first=True, step=3.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.4', fc=col[0], ec=col[1], lw=0.8))
    lines = text.split('\n')
    y0 = y + h / 2 + step * (len(lines) - 1) / 2
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y0 - i * step, ln, ha='center', va='center', fontsize=size, fontweight='bold' if (bold_first and i == 0) else 'normal')


def arrow(x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#333333', shrinkA=0, shrinkB=0, mutation_scale=7))


# ---- the model (top part)
box(0, 90, 20, 10, 'Image\n3 × H × W', GREY)
arrow(20, 95, 26, 95)
box(26, 87, 36, 15, 'Pretrained backbone\n(the only part that\nchanges between runs)', ORANGE)
ax.text(82, 94.5, 'feature maps at\n1/8, 1/16 and 1/32\nof the image size', ha='center', va='center', fontsize=6, style='italic', linespacing=1.25)
for x, lab in ((0, '1/8'), (36, '1/16'), (72, '1/32')):
    box(x, 69, 28, 11, '1 × 1 conv\n128 ch., scale %s' % lab, BLUE, bold_first=False)
arrow(34, 87, 14, 80)
arrow(44, 87, 50, 80)
arrow(54, 87, 86, 80)
arrow(72, 74.5, 64, 74.5)
arrow(36, 74.5, 28, 74.5)
ax.text(68, 77.4, '×2, +', ha='center', va='center', fontsize=6)
ax.text(32, 77.4, '×2, +', ha='center', va='center', fontsize=6)
ax.text(68, 71.3, 'fuse', ha='center', va='center', fontsize=5.6, style='italic')
ax.text(32, 71.3, 'fuse', ha='center', va='center', fontsize=5.6, style='italic')
arrow(14, 69, 14, 64)
box(0, 52, 50, 12, 'Two dilated depthwise-\nseparable 3 × 3 convolutions', BLUE, bold_first=False)
arrow(50, 58, 56, 58)
box(56, 52, 44, 12, 'Density map (1/8)\ncount = sum of the map', GREEN)
ax.text(50, 47.6, '×2, +: upsample by two and add. Decoder and head are the same for every backbone.', ha='center', va='center', fontsize=5.9,
        style='italic')
# ---- the study (bottom part)
ax.plot([0, 100], [44.3, 44.3], color='#999999', lw=0.5, ls=(0, (3, 2)))
box(0, 30, 100, 11.5, 'Training: 5 seeds, learning rate chosen on 10% held-out training images,\nweights after the last step (test images are never used for a choice)', GREY, bold_first=False, size=5.9)
for x in (12, 37.5, 62.5, 88):
    arrow(x, 30, x, 26)
box(0, 6.5, 23.5, 19.5, 'Own test set\nMAE, RMSE,\npaired tests', GREEN, size=6.0)
box(25.5, 6.5, 23.5, 19.5, 'Other data\nno adaptation,\nweather, Hajj', GREEN, size=6.0)
box(51, 6.5, 23.5, 19.5, 'Corruptions\n9 kinds × 3\nseverities', GREEN, size=6.0)
box(76.5, 6.5, 23.5, 19.5, 'CPU test\nONNX Runtime,\n8-bit integers', GREEN, size=6.0)
ax.text(50, 2.4, 'Every trained model passes through the four tests', ha='center', va='center', fontsize=6, style='italic')
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=400, bbox_inches='tight', pad_inches=0.02)
print('saved', OUT)

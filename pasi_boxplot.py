#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PASI 评分治疗前后对比 —— 论文图 (箱线图 + 抖动散点, 淡彩样式)

依据表 1 (x̄±s) 复现:
  A 组 n=35 | B 组 n=35 | C 组 n=30
  时间点: 治疗前 / 4周后 / 12周后 / 42周后

表 1 只给出 均值±标准差, 故按各组各时间点的 (mean, sd) 用正态分布
模拟每位患者的 PASI 数值 (固定随机种子, 可复现), 以还原参考图中的
"箱线图 + 逐个体抖动散点" 风格。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------
# 中文字体
# ----------------------------------------------------------------------
FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
font_manager.fontManager.addfont(FONT_PATH)
CN = font_manager.FontProperties(fname=FONT_PATH)
plt.rcParams["font.family"] = CN.get_name()
plt.rcParams["axes.unicode_minus"] = False

# ----------------------------------------------------------------------
# 配色: A/B 用指定色, C 用协调的第三色 (暖玫瑰), 位置+图例作为二次编码
# ----------------------------------------------------------------------
def darken(hex_color, f=0.62):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
    return (r*f/255, g*f/255, b*f/255)

TIMEPOINTS = ["治疗前", "4周后", "12周后", "42周后"]
TP_X = [0.0, 1.2, 2.4, 3.6]

GROUPS = {
    "A": dict(color="#9AC4DB", n=35, off=-0.28,
              means=[28.93, 7.42, 2.88, 2.31], sds=[1.14, 0.32, 0.13, 0.70]),
    "B": dict(color="#ACA1BE", n=35, off=+0.00,
              means=[28.19, 7.22, 3.15, 5.19], sds=[1.45, 0.40, 0.18, 1.04]),
    "C": dict(color="#CBA6A0", n=30, off=+0.28,
              means=[28.29, 7.60, 3.11, 2.22], sds=[1.30, 0.45, 0.32, 0.70]),
}

# ----------------------------------------------------------------------
# 依据 (mean, sd) 模拟每位患者数据 (固定种子)
# ----------------------------------------------------------------------
rng = np.random.default_rng(20260707)
samples = {}
for gname, g in GROUPS.items():
    samples[gname] = []
    for m, s in zip(g["means"], g["sds"]):
        v = rng.normal(m, s, g["n"])
        v = np.clip(v, 0, None)
        samples[gname].append(v)

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
DPI = 600
fig, ax = plt.subplots(figsize=(10, 6), dpi=DPI)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

STAR_LOW = "#E23B2E"   # 红星 — 最小值
STAR_HIGH = "#000000"  # 黑星 — 最大值

for gname, g in GROUPS.items():
    edge = darken(g["color"])
    for ti, bx in enumerate(TP_X):
        data = samples[gname][ti]
        cx = bx + g["off"]

        # 抖动散点 (置于箱体左侧, 形成"半云雨图")
        jx = cx - 0.095 + rng.uniform(-0.05, 0.05, len(data))
        ax.scatter(jx, data, s=15, color=g["color"], alpha=0.72,
                   linewidths=0.0, zorder=3)

        # 箱线图 (置于散点右侧)
        bp = ax.boxplot(
            data, positions=[cx + 0.06], widths=0.12, patch_artist=True,
            showfliers=False, manage_ticks=False,
            medianprops=dict(color="black", linewidth=1.3),
            boxprops=dict(facecolor=g["color"], edgecolor=edge,
                          linewidth=1.0, alpha=0.9),
            whiskerprops=dict(color=edge, linewidth=1.0),
            capprops=dict(color=edge, linewidth=1.0),
        )

        # 极值星标: 最小值红星, 最大值黑星
        ax.plot([cx + 0.06], [data.min()], marker="*", linestyle="None",
                color=STAR_LOW, markersize=9, markeredgewidth=0.0, zorder=5)
        ax.plot([cx + 0.06], [data.max()], marker="*", linestyle="None",
                color=STAR_HIGH, markersize=9, markeredgewidth=0.0, zorder=5)

# ----------------------------------------------------------------------
# 坐标轴 / 网格 / 样式
# ----------------------------------------------------------------------
ax.set_xlim(-0.6, 4.25)
ax.set_ylim(0, 32)
ax.set_xticks(TP_X)
ax.set_xticklabels(TIMEPOINTS, fontsize=12)
ax.set_yticks([0, 5, 10, 15, 20, 25, 30])
ax.tick_params(axis="both", labelsize=11, length=4, color="#9A9A9A",
               direction="out")

ax.set_ylabel("PASI 评分", fontsize=13, labelpad=8, color="#3A3A3A")

ax.grid(axis="y", color="#E4E4E4", linewidth=0.8, zorder=0)
ax.set_axisbelow(True)

for side in ("top", "right", "left", "bottom"):
    ax.spines[side].set_color("#BFBFBF")
    ax.spines[side].set_linewidth(0.9)

# ----------------------------------------------------------------------
# 图例
# ----------------------------------------------------------------------
grp_handles = [
    Patch(facecolor=GROUPS["A"]["color"], edgecolor=darken(GROUPS["A"]["color"]),
          label="A 组 (n=35)"),
    Patch(facecolor=GROUPS["B"]["color"], edgecolor=darken(GROUPS["B"]["color"]),
          label="B 组 (n=35)"),
    Patch(facecolor=GROUPS["C"]["color"], edgecolor=darken(GROUPS["C"]["color"]),
          label="C 组 (n=30)"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=STAR_LOW,
           markersize=10, label="最小值"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=STAR_HIGH,
           markersize=10, label="最大值"),
]
leg = ax.legend(handles=grp_handles, title="组别", loc="upper right",
                bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=11,
                labelspacing=0.6, handlelength=1.4)
leg.get_title().set_fontsize(12)
leg.get_title().set_fontweight("bold")

plt.tight_layout()
OUT = "pasi_boxplot.png"
plt.savefig(OUT, dpi=DPI, facecolor="white", bbox_inches="tight")
print("saved:", OUT, "@", DPI, "dpi")

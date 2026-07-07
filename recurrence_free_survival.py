#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
无复发生存率 (Recurrence-free survival) Kaplan-Meier 曲线
复现 SPSS 生存分析输出样式。

三组:
  A 常规治疗组          n=35  复发 5 (14.29%)
  B 减量治疗组          n=35  复发 13 (31.43%)
  C 延长时间间隔治疗组  n=30  复发 4 (13.33%)

每组绘制一条生存阶梯曲线, 并叠加删失(检剔后)标记 "+"。
曲线坐标依据原图读取重建, 用于复现图形样式。
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------
# 中文字体 (文泉驿正黑)
# ----------------------------------------------------------------------
FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
font_manager.fontManager.addfont(FONT_PATH)
CN = font_manager.FontProperties(fname=FONT_PATH)
plt.rcParams["font.family"] = CN.get_name()
plt.rcParams["axes.unicode_minus"] = False

# ----------------------------------------------------------------------
# SPSS 默认三色
# ----------------------------------------------------------------------
COL_A = "#2E6FB0"   # 蓝  - A 常规治疗组
COL_B = "#C0143C"   # 绛红 - B 减量治疗组
COL_C = "#2E9B57"   # 绿  - C 延长时间间隔治疗组

# ----------------------------------------------------------------------
# 各组 Kaplan-Meier 阶梯坐标 (观察时间, 累积生存率)
# steps-post: 生存率保持到下一事件时刻再阶梯下降
# ----------------------------------------------------------------------
# A 组: 5 次复发, 末端降到 0 (t≈26)
A_x = [0, 12, 13, 14, 14.5, 26]
A_y = [1.00, 0.92, 0.83, 0.75, 0.69, 0.00]

# B 组: 13 次复发, 平台 0.32, 末端降到 0 (t≈24)
B_x = [0, 10, 11, 12, 13, 13.5, 16, 17, 24]
B_y = [1.00, 0.90, 0.76, 0.63, 0.55, 0.48, 0.40, 0.32, 0.00]

# C 组: 4 次复发, 平台 0.74, 末端删失(不降到 0)
C_x = [0, 10, 11, 11.5, 12, 23.5]
C_y = [1.00, 0.96, 0.90, 0.82, 0.74, 0.74]

# 删失(检剔后) "+" 标记位置: (观察时间, 累积生存率)
A_cens = [(7, 1.00), (19, 0.69), (24, 0.69)]
B_cens = [(8, 1.00), (19, 0.32), (22, 0.32)]
C_cens = [(9, 1.00), (15, 0.74), (21, 0.74), (23, 0.74)]

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
DPI = 600
fig, ax = plt.subplots(figsize=(11, 6), dpi=DPI)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

LW = 1.3
for x, y, c in [(A_x, A_y, COL_A), (B_x, B_y, COL_B), (C_x, C_y, COL_C)]:
    ax.plot(x, y, drawstyle="steps-post", color=c, linewidth=LW,
            solid_capstyle="butt", zorder=3)

# 删失标记
for pts, c in [(A_cens, COL_A), (B_cens, COL_B), (C_cens, COL_C)]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(xs, ys, linestyle="None", marker="+", markersize=8,
            markeredgewidth=1.4, color=c, zorder=4)

# ----------------------------------------------------------------------
# 坐标轴 / 网格 / 标题
# ----------------------------------------------------------------------
ax.set_xlim(-0.5, 32)
ax.set_ylim(-0.02, 1.05)
ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.tick_params(axis="both", which="both", labelsize=11, length=4,
               color="#888888", direction="out")

ax.grid(True, which="major", color="#D9D9D9", linewidth=0.8, zorder=0)
ax.set_axisbelow(True)

for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#888888")
    ax.spines[side].set_linewidth(0.9)

ax.set_title("无复发生存率", fontsize=15, pad=14, color="black")
ax.set_xlabel("观察时间", fontsize=13, labelpad=8)
# y 轴标签: 竖排(每字一行, 直立)
ax.set_ylabel("累\n积\n生\n存\n率", fontsize=13, rotation=0,
              labelpad=18, va="center", linespacing=1.4)

# ----------------------------------------------------------------------
# 图例 (组别) — 6 项: 3 条曲线 + 3 个删失标记
# ----------------------------------------------------------------------
handles = [
    Line2D([0], [0], color=COL_A, lw=LW, label="A常规治疗组"),
    Line2D([0], [0], color=COL_B, lw=LW, label="B减量治疗组"),
    Line2D([0], [0], color=COL_C, lw=LW, label="C延长时间间隔治疗组"),
    Line2D([0], [0], color=COL_A, lw=LW, marker="+", markersize=8,
           markeredgewidth=1.4, label="A常规治疗组- 检剔后"),
    Line2D([0], [0], color=COL_B, lw=LW, marker="+", markersize=8,
           markeredgewidth=1.4, label="B减量治疗组- 检剔后"),
    Line2D([0], [0], color=COL_C, lw=LW, marker="+", markersize=8,
           markeredgewidth=1.4, label="C延长时间间隔治疗组- 检剔后"),
]
leg = ax.legend(handles=handles, title="组别", loc="upper left",
                bbox_to_anchor=(1.01, 1.0), frameon=False,
                fontsize=11, handlelength=2.4, labelspacing=0.7,
                borderaxespad=0.0)
leg.get_title().set_fontsize(13)
leg.get_title().set_fontweight("bold")

plt.tight_layout()
plt.subplots_adjust(right=0.78)
OUT = "recurrence_free_survival.png"
plt.savefig(OUT, dpi=DPI, facecolor="white", bbox_inches="tight")
print("saved:", OUT, "@", DPI, "dpi")

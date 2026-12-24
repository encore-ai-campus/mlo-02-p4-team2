"""README 차트 2개를 만든다. 값은 README 표와 각 팀원 결과 파일에서 옮긴 것.
실행: python docs/images/make_readme_charts.py docs/images  (Pretendard 글꼴이 ~/Library/Fonts 에 있어야 함)"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
home = Path.home() / "Library/Fonts"
for f in ("Pretendard-Regular.otf", "Pretendard-Bold.otf"):
    fm.fontManager.addfont(str(home / f))
plt.rcParams.update({"font.family": "Pretendard", "font.size": 11, "axes.unicode_minus": False})

TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
S1, S2 = "#257de0", "#f47230"

def style(ax):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)

# 1) 1차 비교: 모델별 Validation 불량 F1 (실험 5개)
exps = ["김형준", "박은서", "설호현", "황유민", "이종연"]
val = {  # HistGB, RF, DT, ET, LR
    "HistGB":        [0.1764, 0.1700, 0.1258, 0.1266, 0.1628],
    "랜덤포레스트":   [0.1696, 0.1675, 0.1590, 0.1176, 0.1674],
    "결정나무":       [0.1682, 0.1257, 0.1104, 0.0995, 0.1098],
    "엑스트라 트리":  [0.1671, 0.1602, 0.0163, 0.0109, 0.1603],
    "로지스틱 회귀":  [0.0404, 0.0424, 0.0110, 0.0216, 0.1490],
}
models = list(val)[::-1]
fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200, facecolor=SURF)
style(ax)
for i, m in enumerate(models):
    v = val[m]; c = S1 if m in ("HistGB", "랜덤포레스트") else "#9c9c9c"
    ax.plot([min(v), max(v)], [i, i], color=c, lw=2, alpha=.35, solid_capstyle="round")
    ax.scatter(v, [i]*len(v), s=60, color=c, edgecolor=SURF, linewidth=2, zorder=3)
    med = sorted(v)[2]
    ax.text(max(v) + .006, i, f"중앙값 {med:.3f}", va="center", color=TEXT2, fontsize=10)
ax.set_yticks(range(len(models)), models, color=TEXT, fontsize=11)
ax.set_xlim(0, .215); ax.set_xlabel("Validation 불량 F1 (점 하나 = 팀원 실험 하나)", color=TEXT2)
ax.set_title("알고리즘 비교 — HistGB·랜덤포레스트는 실험마다 고르게 높음", loc="left", color=TEXT, fontweight="bold", fontsize=13, pad=12)
fig.tight_layout(); fig.savefig(out / "screening_val_f1.png", facecolor=SURF); plt.close(fig)

# 2) Validation vs Test 불량 F1 (1·2위 모델)
rows = [
    ("김형준 · HistGB", .1764, .0872), ("김형준 · 랜덤포레스트", .1696, .0888),
    ("박은서 · HistGB", .1700, .0979), ("박은서 · 랜덤포레스트", .1675, .0964995),
    ("이종연 · HistGB", .1628, .0993), ("이종연 · 랜덤포레스트", .1674, .0862),
    ("설호현 · HistGB", .1258, .0764), ("설호현 · 랜덤포레스트", .1590, .0918),
    ("황유민 · HistGB", .1266, .0748), ("황유민 · 랜덤포레스트", .1176, .0676),
][::-1]
fig, ax = plt.subplots(figsize=(8, 5.3), dpi=200, facecolor=SURF)
style(ax)
h = .36
for i, (name, v, t) in enumerate(rows):
    ax.barh(i + h/2 + .01, v, height=h, color=S1, edgecolor=SURF, linewidth=1)
    ax.barh(i - h/2 - .01, t, height=h, color=S2, edgecolor=SURF, linewidth=1)
    ax.text(v + .003, i + h/2, f"{v:.3f}", va="center", fontsize=9, color=TEXT2)
    ax.text(t + .003, i - h/2, f"{t:.3f}", va="center", fontsize=9, color=TEXT2)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=TEXT, fontsize=10)
ax.set_xlim(0, .205); ax.set_xlabel("불량 F1", color=TEXT2)
ax.legend(handles=[plt.Rectangle((0,0),1,1,color=S1), plt.Rectangle((0,0),1,1,color=S2)],
          labels=["Validation", "Test"], loc="lower right", frameon=False, labelcolor=TEXT)
ax.set_title("Test F1은 Validation의 절반 수준", loc="left", color=TEXT, fontweight="bold", fontsize=13, pad=12)
fig.tight_layout(); fig.savefig(out / "val_vs_test_f1.png", facecolor=SURF); plt.close(fig)
print("ok")

"""real_capture.py 결과로 그림 두 장을 만듭니다.

    python real_capture_figure.py 결과폴더 obj2_pr.bmp      # 사진은 정렬 그림에 쓸 한 장
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from real_capture import BAD_LENS, MIRROR, R, REGIONS

plt.rcParams.update({"font.family": ["NanumGothic", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 10,
                     "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.edgecolor": "#e7e7e7"})
COLORS = ["#257de0", "#f47230", "#00b894"]
MARKS = ["o", "s", "^"]


def show(ax, im, title, **kw):
    ax.imshow(im, **kw)
    ax.set_title(title, fontsize=10)
    ax.set_axis_off()


def alignment(out, photo, al, rep):
    img = np.array(Image.open(photo).convert("L"))
    k = list(rep["tests"]).index(os.path.basename(photo))
    st, c = al[f"s{k}"], al["centers"][k]
    fig = plt.figure(figsize=(13, 7.6), layout="constrained")
    g = fig.add_gridspec(2, 4, width_ratios=[1.35, 1.35, 1, 1])
    ax = fig.add_subplot(g[:, :2])
    show(ax, (img[60:2000:2, 560:2540:2] / 170.0) ** 0.5, "원본 사진: 찾은 중심(+)과 실제로 맞는 필터 번호",
         cmap="gray", vmin=0, vmax=1)
    for v, (i, j) in enumerate(c):
        x, y = (j - 560) / 2, (i - 60) / 2
        ax.plot(x, y, "+", color=COLORS[1], ms=9)
        ax.text(x - 62, y - 48, str(MIRROR[v] + 1) + (" 제외" if v in BAD_LENS else ""), color="white", fontsize=9)
    use = np.setdiff1d(np.arange(36), BAD_LENS)
    n = st / st[:, 60:140, 60:140].mean((1, 2), keepdims=True)
    kw = dict(cmap="gray", vmin=0, vmax=1.9)
    show(fig.add_subplot(g[0, 2]), n[14], "한 장만 (렌즈 3행 3열)", **kw)
    show(fig.add_subplot(g[0, 3]), n[use].mean(0), "35장을 겹친 평균", **kw)
    a = fig.add_subplot(g[1, 2:])
    t = rep["loo"]["order"]
    names = {"rot0": "예상한 순서 (왼쪽 위부터)", "mirror+rot0": "좌우로 뒤집은 순서", "rot180": "180도 돌린 순서",
             "mirror+rot180": "상하로 뒤집은 순서"}
    order = ["mirror+rot0", "rot0", "rot180", "mirror+rot180"]
    val = [np.mean(t[o]) for o in order]
    a.barh(range(4), val, height=0.5, color=[COLORS[0]] + ["#c4c4c4"] * 3)
    a.set_yticks(range(4), [names[o] for o in order], color="#191919")
    a.invert_yaxis()
    for i, v in enumerate(val):
        a.text(v + 0.4, i, f"{v:.1f}%", va="center")
    a.set_title("필터 순서별 밝기 예측 오차 (작을수록 맞음, 사진 3장 평균)", fontsize=10)
    a.set_xlim(0, 34)
    a.set_xticks([])
    a.tick_params(length=0)
    a.spines[:].set_visible(False)
    fig.savefig(os.path.join(out, "1_alignment.png"), dpi=150)


def spectra(out, al, cubes, rep):
    wl = cubes["wavelength_nm"]
    names = [k for k in cubes.files if k not in ("wavelength_nm", "light_relative")]
    bands = [500, 550, 600, 650, 700, 750]
    fig = plt.figure(figsize=(15, 9.6), layout="constrained")
    g = fig.add_gridspec(len(names), 9, width_ratios=[1.25, 1.25] + [0.82] * 6 + [2.5])
    for k, name in enumerate(names):
        cube, gray = cubes[name], np.delete(al[f"s{k}"], BAD_LENS, 0).mean(0)
        win = np.s_[40:196, 28:172]
        ref = np.percentile(cube.mean(2), 99.5)
        ax = fig.add_subplot(g[k, 0])
        show(ax, gray[win], f"{name.replace('_pr', '')} (사진 평균)", cmap="gray")
        for c, (x, y, h) in zip(COLORS, REGIONS[k].values()):
            ax.add_patch(Rectangle((x - h - 28.5, y - h - 40.5), 2 * h + 1, 2 * h + 1, fill=False, ec=c, lw=1.8))
        rgb = np.stack([cube[..., (wl >= a) & (wl <= b)].mean(-1) for a, b in ((620, 680), (550, 590), (500, 520))], -1)
        show(fig.add_subplot(g[k, 1]), np.clip(rgb[win] / ref, 0, 1) ** (1 / 1.8), "복원 가상 색*")
        for b, w in enumerate(bands):
            show(fig.add_subplot(g[k, 2 + b]), cube[..., np.argmin(abs(wl - w))][win], f"{w} nm" if k == 0 else "",
                 cmap="gray", vmin=0, vmax=1.15 * ref)
        ax = fig.add_subplot(g[k, 8])
        for c, m, r in zip(COLORS, MARKS, REGIONS[k]):
            s = rep["regions"][f"{name}/{r}"]
            f = np.array(s["all"])
            h = np.array(s["half"]) / np.mean(s["half"], 1, keepdims=True)
            ax.fill_between(wl, h.min(0), h.max(0), color=c, alpha=0.18, lw=0)
            ax.plot(wl, f / f.mean(), color=c, lw=2, marker=m, markevery=5, ms=6, label=r)
        ax.set(ylim=(0, 2), xlim=(500, 750))
        ax.grid(color="#e7e7e7", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor="#666666")
        if k == 0:
            ax.set_title("상대 반사율 (평균 1로 맞춤)", fontsize=10)
        if k == len(names) - 1:
            ax.set_xlabel("파장 (nm)")
    fig.supxlabel("* 가상 색: 빨강 620~680, 초록 550~590, 파랑 500~520 nm. 파란빛(500 nm 미만)을 쓰지 않아 실제 색과 다릅니다.   "
                  "옅은 띠: 렌즈를 절반씩 나눠 따로 복원한 두 결과 사이.   obj4의 흰 껍질을 '흰색'으로 가정했습니다.",
                  fontsize=9, color="#666666")
    fig.savefig(os.path.join(out, "2_spectra.png"), dpi=150)


if __name__ == "__main__":
    folder, photo_path = sys.argv[1:3]
    with open(os.path.join(folder, "report.json")) as fh:
        raw = json.load(fh)
    info = {"tests": [k for k in raw if k.endswith(".bmp")], "loo": raw["tests_loo_percent"], "regions": raw["regions"]}
    aligned = np.load(os.path.join(folder, "aligned.npz"))
    alignment(folder, photo_path, aligned, info)
    spectra(folder, aligned, np.load(os.path.join(folder, "cubes_500_750.npz")), info)

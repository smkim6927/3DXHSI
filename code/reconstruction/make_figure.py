"""할로겐 조명에서 정답, 시차 추정, 차단 필터 유무에 따른 복원을 한 장으로 비교."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mta_model as M
import synthetic as S
from run_check import H, SCALE, K, DR, setup


# 할로겐 조명에서 차단 필터가 없을 때와 있을 때를 비교
def solve(band):
    spectra, wl, Pm, P, basis = setup("measured", band, K, 0.0)
    layers = S.make_scene(H, seed=1, spectra=spectra, wl=wl)
    gt, d_gt = S.ground_truth(layers, H, SCALE)
    y = S.measure(layers, Pm, H)
    B = basis(K)
    d = M.estimate_disparity(y, P, B, DR)
    ops, masks = M.view_operators(d, SCALE)
    e = y.max() / 8000
    x = M.reconstruct(y.reshape(36, -1), P, B, ops, masks, gt.shape[:2],
                      prior=(y.mean() * e + (3 * e) ** 2) / SCALE ** 2)
    return y, gt, d_gt, d, x.clip(0, 1.2)


def rgb(x):
    return (x[..., [22, 15, 6]].clip(0, 1)) ** (1 / 1.6)          # 620, 550, 460 nm


y, gt, d_gt, d, x = solve("full")
cut = solve("cut")[4]
raw = np.block([[y[r * 6 + c] for c in range(6)] for r in range(6)])
fig, ax = plt.subplots(2, 3, figsize=(12, 8.2))
panels = [(raw, "36 raw sub-images (input)", "gray"), (rgb(gt), "Ground truth (620/550/460 nm)", None),
          (rgb(x), "Halogen, no NIR-cut filter", None),
          (d_gt, "True disparity (px per lens)", "viridis"), (d, "Estimated disparity", "viridis"),
          (rgb(cut), "Halogen + 700 nm cut filter", None)]
for a, (im, t, cm) in zip(ax.ravel(), panels):
    a.imshow(im, cmap=cm, **(dict(vmin=0, vmax=2.6) if cm == "viridis" else {}))
    a.set_title(t, fontsize=11)
    a.axis("off")
plt.tight_layout()
plt.savefig(sys.argv[1], dpi=130)

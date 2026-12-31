"""렌즈 36개 중 14개만 골라, 필터 배치가 깊이 정확도를 좌우하는지 실제 사진으로 시험합니다.

    python lens_subset_test.py 결과폴더      # real_capture.py 다음에 실행, 약 20초

남는 깊이 정보: 렌즈 위치 x 밝기 벡터에서 스펙트럼으로 설명되는 부분을 뺀 뒤 남는 비율 (필터 실측값으로 미리 계산).
렌즈 수와 렌즈 사이 간격(투영 전 크기)이 비슷한 조합끼리만 비교합니다.
깊이 오차는 정답이 아니라 35개 렌즈를 모두 쓴 깊이와의 차이입니다.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from real_depth import (HERE, MIRROR, OFFSETS, USE, WHITE, np, object_mask, plt, prepare,
                        read_phi, region_mean, smooth_fit, solve, spectral_basis)
from scipy.stats import spearmanr

N, TRIALS, GROUP = 14, 6000, 10


def retained(s, basis, signals):
    """(투영 전 크기, 투영 후 크기), 각각 위아래/좌우 방향."""
    U = np.linalg.qr(basis[s])[0]
    raw, kept = [], []
    for a in (0, 1):
        t = signals[:, s] * OFFSETS[s, a]
        raw.append((t ** 2).sum(1).mean())
        kept.append(((t - (t @ U) @ U.T) ** 2).sum(1).mean())
    return raw, kept


def depth(s, stacks, basis, masks):
    sel = np.zeros(len(USE), bool)
    sel[s] = True
    return solve([prepare(x, basis, sel, OFFSETS, F) for x, F in zip(stacks, masks)], iters=6)[0]


def main(folder):
    al = np.load(os.path.join(folder, "aligned.npz"))
    stacks = [al[f"s{k}"][USE].astype(float) for k in range(3)]
    basis, masks = spectral_basis(stacks), [object_mask(s.mean(0)) for s in stacks]
    _, Phi = read_phi(os.path.join(HERE, "..", "data", "phi_400_1000.csv"))
    X = np.load(os.path.join(HERE, "..", "data", "usgs_reflectance_400_1000.npz"), allow_pickle=True)["X"].astype(float)
    P = Phi[MIRROR][USE]
    yw = np.mean([region_mean(stacks[k], x, y, h) for k, x, y, h in WHITE], 0)
    light = smooth_fit(yw / yw.mean(), P, 1.0)
    G = (X * light) @ (P * ((yw / yw.mean()) / (P @ light))[:, None]).T
    G /= np.linalg.norm(G, axis=1, keepdims=True)

    rng = np.random.default_rng(1)
    combos = [np.sort(rng.choice(len(USE), N, False)) for _ in range(TRIALS)]
    q = np.array([retained(s, basis, G) for s in combos])
    raw, ratio = q[:, 0], (q[:, 1] / q[:, 0]).mean(1)
    same = (abs(raw / np.median(raw, 0) - 1) < 0.12).all(1) & (abs(raw.sum(1) / np.median(raw.sum(1)) - 1) < 0.04)
    ix = np.where(same)[0]
    ix = ix[np.argsort(ratio[ix])]
    pick = np.r_[ix[:GROUP], ix[np.linspace(len(ix) * 0.3, len(ix) * 0.7, GROUP).astype(int)], ix[-GROUP:]]
    run = partial(depth, stacks=stacks, basis=basis, masks=masks)
    with ProcessPoolExecutor(4) as ex:
        full, *maps = ex.map(run, [np.arange(len(USE))] + [combos[i] for i in pick])
    with open(os.path.join(folder, "depth_report.json")) as f:
        mm = json.load(f)["scale"]["depth_mm_per_disparity_px"]
    err = mm * np.array([[np.sqrt(np.nanmean((z - f) ** 2)) for z, f in zip(m, full)] for m in maps]).mean(1)
    rho = spearmanr(ratio[pick], err)[0]
    for name, a in (("낮음", 0), ("중간", GROUP), ("높음", 2 * GROUP)):
        g = slice(a, a + GROUP)
        print(f"{name}: 남는 정보 {ratio[pick][g].mean():.2f}, 깊이 차이 {err[g].mean():.2f} mm")
    print(f"후보 {len(ix)}개, 순위상관 {rho:.2f}")

    fig, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    ax.plot(100 * ratio[pick], err, "o", color="#257de0", ms=8, mec="white")
    ax.set(xlabel="필터 배치로 미리 계산한, 남는 깊이 정보 (%)", ylabel="깊이 차이 (mm, 전체 렌즈 결과 기준)",
           xlim=(0, 100), ylim=(0, None))
    ax.set_title(f"렌즈 {N}개만 쓴 조합 {len(pick)}가지, 실제 사진 3장 평균", fontsize=11)
    ax.grid(color="#e7e7e7", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(os.path.join(folder, "4_lens_subsets.png"), dpi=150)


if __name__ == "__main__":
    main(sys.argv[1])

"""실제 촬영 사진(3072x2048, 6x6 서브이미지)에서 500~750 nm 분광 큐브를 복원합니다.

    python real_capture.py 결과폴더 obj2_pr.bmp obj3_pr.bmp obj4_pr.bmp

1) 36개 서브이미지의 중심을 0.02화소 수준까지 맞추고 잘라서 겹침
2) 필터 순서(좌우/상하 뒤집힘 8가지)와 파장 범위별 예측 오차 비교 (렌즈 하나를 빼고 맞춰 보기)
3) 마지막 사진의 밝은 기준 영역(WHITE)을 '흰색'으로 가정해 조명과 렌즈별 밝기 차이를 보정
4) 화소마다 400~1000 nm를 함께 풀고 500~750 nm만 저장 (근적외선이 섞여 들어오기 때문)

WHITE와 REGIONS는 이 사진 세 장에 맞춘 좌표이므로 다른 사진에서는 바꿔야 합니다.
"""
import json
import os
import sys

import numpy as np
import scipy.ndimage as ndi
import scipy.optimize as so
from PIL import Image
from skimage.registration import phase_cross_correlation

from measured_phi import read_phi

HERE = os.path.dirname(os.path.abspath(__file__))
R = 100                       # 잘라낼 반경(화소)
BAD_LENS = [2]                # 먼지로 가려진 렌즈 (사진 1행 3열)
VIS = (500, 750)
LAM = 10.0                    # 분광 매끄러움
# 이름: (사진 번호, x, y, 반경), 180도 돌려 바로 세운 201x201 영상 기준
WHITE = [(2, 62, 148, 4), (2, 130, 140, 4)]
REGIONS = {
    0: {"이마": (115, 108, 5), "귀 안쪽": (62, 82, 4)},
    1: {"이마": (95, 92, 5), "볼": (64, 122, 3)},
    2: {"머리": (95, 85, 5), "삼각 무늬": (96, 166, 2), "동그라미 무늬": (107, 148, 2)},
}
MIRROR = np.arange(36).reshape(6, 6)[:, ::-1].ravel()   # 사진 위치 -> 필터 번호(0부터)


def find_centers(img):
    """밝은 물체 36개를 찾고, 고역 성분의 위상상관으로 중심을 맞춤. (36, 2) = (행, 열)."""
    s = ndi.uniform_filter(img, 41)
    m = np.zeros_like(s)
    m[180:1860, 660:2440] = s[180:1860, 660:2440]
    pts = []
    for _ in range(36):
        i, j = np.unravel_index(m.argmax(), m.shape)
        pts.append((i, j))
        m[max(0, i - 120):i + 120, max(0, j - 120):j + 120] = 0
    pts = np.array(sorted(pts), float).reshape(6, 6, 2)
    pts = np.array([r[np.argsort(r[:, 1])] for r in pts]).reshape(36, 2)
    c = np.arange(6) - 2.5
    G = np.c_[np.ones(36), np.stack(np.meshgrid(c, c, indexing="ij"), -1).reshape(36, 2)]
    w = np.ones(36)
    for _ in range(10):
        fit = np.linalg.lstsq(G * w[:, None], pts * w[:, None], rcond=None)[0]
        w = 1 / (1 + np.linalg.norm(pts - G @ fit, axis=1) / 3)
    p = G @ fit
    win = np.outer(np.hanning(2 * R + 1), np.hanning(2 * R + 1))
    for _ in range(5):
        H = []
        for x in crop(img, p):
            x = x / x[60:140, 60:140].mean()
            x = x - ndi.gaussian_filter(x, 12)
            H.append(win * x / np.linalg.norm(x))
        ref = np.median(H, 0)
        d = np.array([phase_cross_correlation(ref, h, upsample_factor=50, normalization=None)[0] for h in H])
        p = p - d
    fit = np.linalg.lstsq(np.delete(G, BAD_LENS, 0), np.delete(p, BAD_LENS, 0), rcond=None)[0]
    return p, fit, p - G @ fit, np.abs(d).max()


def crop(img, centers):
    ii, jj = np.mgrid[-R:R + 1, -R:R + 1]
    return np.array([ndi.map_coordinates(img, [ii + a, jj + b], order=1) for a, b in centers])


def smooth_fit(y, A, lam):
    """2차 차분으로 매끄러움을 주고 음수를 막은 최소제곱."""
    n = A.shape[1]
    D = np.diff(np.eye(n), 2, axis=0) * lam * np.linalg.norm(A) / np.sqrt(n)
    return so.nnls(np.r_[A, D], np.r_[y, np.zeros(n - 2)])[0]


def smooth_inverse(A, lam):
    """smooth_fit의 선형 버전 (화소마다 빠르게 적용). 결과의 음수는 0으로 자름."""
    n = A.shape[1]
    D = np.diff(np.eye(n), 2, axis=0) * lam * np.linalg.norm(A) / np.sqrt(n)
    return np.linalg.solve(A.T @ A + D.T @ D, A.T)


def loo_error(y, P, lam=1.0):
    """렌즈 하나를 빼고 맞춘 뒤 그 렌즈의 밝기를 예측했을 때의 상대 오차(%)."""
    y, e = y / y.mean(), []
    for i in range(len(y)):
        q = np.arange(len(y)) != i
        e.append(P[i] @ smooth_fit(y[q], P[q], lam) / y[i] - 1)
    return float(100 * np.sqrt(np.mean(np.square(e))))


def region_mean(stack, x, y, h):
    return stack[:, y - h:y + h + 1, x - h:x + h + 1].mean((1, 2))


def main(out, paths):
    os.makedirs(out, exist_ok=True)
    wl, Phi = read_phi(os.path.join(HERE, "..", "data", "phi_400_1000.csv"))
    use = np.setdiff1d(np.arange(36), BAD_LENS)
    vis = (wl >= VIS[0]) & (wl <= VIS[1])
    report, stacks, centers = {}, [], []
    for path in paths:
        img = np.array(Image.open(path).convert("L")).astype(np.float32)
        p, fit, resid, last = find_centers(img)
        st = np.maximum(crop(img, p) - 1, 0)                        # 검은 값 1을 뺌
        st = ndi.gaussian_filter(st, (0, 0.8, 0.8))[:, ::-1, ::-1]  # 상이 뒤집혀 맺히므로 바로 세움
        stacks.append(st)
        centers.append(p)
        report[os.path.basename(path)] = {
            "lens_pitch_px": [float(np.hypot(*fit[1])), float(np.hypot(*fit[2]))],
            "grid_deviation_px_max": float(np.linalg.norm(resid[use], axis=1).max()),
            "last_update_px": float(last)}

    # 필터 순서와 파장 범위 시험
    idx = np.arange(36).reshape(6, 6)
    orders = {("mirror+" if f else "") + f"rot{90 * r}": np.rot90(idx[:, ::-1] if f else idx, r).ravel()
              for f in (0, 1) for r in range(4)}
    bands = {"400-1000": (400, 1000), "500-1000": (500, 1000), "400-750": (400, 750), "500-750": (500, 750)}
    tests = {"order": {}, "band": {}}
    means = []
    for st in stacks:
        m = st.mean(0)
        means.append(np.median(st[:, m > np.percentile(m, 99.5) * 0.55], 1)[use])
    for name, o in orders.items():
        tests["order"][name] = [loo_error(y, Phi[o][use]) for y in means]
    for name, (lo, hi) in bands.items():
        k = (wl >= lo) & (wl <= hi)
        tests["band"][name] = [loo_error(y, Phi[MIRROR][use][:, k]) for y in means]
    report["tests_loo_percent"] = tests

    # 기준 영역으로 조명 x 렌즈별 밝기 보정
    P = Phi[MIRROR][use]
    yw = np.mean([region_mean(stacks[k], x, y, h)[use] for k, x, y, h in WHITE], 0)
    light = smooth_fit(yw / yw.mean(), P, 1.0)
    gain = (yw / yw.mean()) / (P @ light)
    A = P * gain[:, None] * light
    report["lens_gain_sd_percent"] = float(100 * gain.std())
    inv = smooth_inverse(A, LAM)

    save = {"wavelength_nm": wl[vis], "light_relative": light[vis] / light[vis].max()}
    spectra = {}
    for k, (path, st) in enumerate(zip(paths, stacks)):
        name = os.path.splitext(os.path.basename(path))[0]
        y = st[use].reshape(len(use), -1) / yw.mean()
        cube = np.maximum(inv @ y, 0)[vis].T.reshape(2 * R + 1, 2 * R + 1, -1)
        save[name] = cube.astype(np.float32)
        for region, (x, yy, h) in REGIONS.get(k, {}).items():
            q = region_mean(st, x, yy, h)[use] / yw.mean()
            full = smooth_fit(q, A, LAM)[vis]
            half = [smooth_fit(q[a::2], A[a::2], LAM)[vis] for a in (0, 1)]
            spectra[f"{name}/{region}"] = {"all": full.tolist(), "half": [h.tolist() for h in half],
                                          "half_corr": float(np.corrcoef(half)[0, 1])}
    report["regions"] = spectra
    np.savez_compressed(os.path.join(out, "cubes_500_750.npz"), **save)
    np.savez_compressed(os.path.join(out, "aligned.npz"), centers=np.array(centers),
                        **{f"s{k}": s.astype(np.float32) for k, s in enumerate(stacks)})
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "regions"}, indent=1))
    print({k: round(v["half_corr"], 2) for k, v in spectra.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])

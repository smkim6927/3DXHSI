"""실제 사진에서 렌즈 사이의 미세한 위치 차이(시차)로 깊이를 구하고, 분광 큐브와 합쳐 3D 점으로 저장합니다.

    python real_depth.py 결과폴더 [물체거리_mm] [물체크기_mm]      # 먼저 real_capture.py를 같은 폴더에 실행

d(x): 이웃 렌즈 한 칸당 시차(화소). 클수록 카메라에 가깝습니다. 물체마다 평균 0인 상대값입니다.
측정 모델: I_v(x) = [분광 부분공간 안의 값](x) - d(x) * (o_v · 기울기) + 렌즈별 오차
렌즈별 오차(확대율, 회전은 세 사진 공통 / 이동, 밝기는 사진별)를 d와 번갈아 추정합니다.
확대율이 렌즈 열을 따라 조금씩 변하는데, 빼지 않으면 물체가 기울어진 것처럼 보입니다.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from measured_phi import read_phi
from real_capture import BAD_LENS, HERE, MIRROR, R, WHITE, region_mean, smooth_fit
from real_capture_figure import plt      # 한글 글꼴 설정이 적용된 pyplot

PIXEL_MM = 0.0024             # IMX178
PITCH_PX = 295.9              # 서브이미지 간격
K, HIGHPASS, LAM = 6, 8, 30.0  # 분광 기저 수, 고역 필터 폭(화소), 깊이 매끄러움
USE = np.setdiff1d(np.arange(36), BAD_LENS)
_c = np.arange(6) - 2.5
OFFSETS = -np.stack(np.meshgrid(_c, _c, indexing="ij"), -1).reshape(36, 2)[USE]  # 상을 180도 돌렸으므로 부호 반대


def spectral_basis(stacks):
    wl, Phi = read_phi(os.path.join(HERE, "..", "data", "phi_400_1000.csv"))
    P = Phi[MIRROR][USE]
    yw = np.mean([region_mean(stacks[k], x, y, h) for k, x, y, h in WHITE], 0)
    light = smooth_fit(yw / yw.mean(), P, 1.0)
    A = P * ((yw / yw.mean()) / (P @ light))[:, None] * light
    t = (wl - 400) / 600
    return A @ np.array([np.cos(np.pi * j * t) for j in range(K)]).T


def object_mask(m):
    F = ndi.binary_opening(m > np.percentile(m, 99.5) * 0.3, iterations=2)
    lab, n = ndi.label(F)
    return np.isin(lab, 1 + np.where(ndi.sum(F, lab, range(1, n + 1)) > 60)[0])


def prepare(stack, basis, sel, offsets, mask):
    I, o = stack[sel], offsets[sel]
    U = np.linalg.qr(basis[sel])[0]
    proj = lambda X: np.tensordot(U @ U.T, X, 1)
    high = lambda X: X - ndi.gaussian_filter(X, (0, HIGHPASS, HIGHPASS))
    M = proj(I)
    gy, gx = np.gradient(M, axis=1), np.gradient(M, axis=2)
    yy, xx = (np.mgrid[:2 * R + 1, :2 * R + 1] - R) / 100.0
    rest = lambda X: high(X - proj(X))                # 분광으로 설명되는 성분을 제거
    return {"D": rest(I), "ty": rest(-o[:, 0][:, None, None] * gy), "tx": rest(-o[:, 1][:, None, None] * gx),
            "N": np.stack([high(-(xx * gx + yy * gy)), high(yy * gx - xx * gy), high(-gx), high(-gy), high(M)], 1),
            "W": 1 / np.maximum(I.mean(0), 5), "F": mask}


def smooth_map(num, den, F):
    idx = -np.ones(F.shape, int)
    idx[F] = np.arange(F.sum())
    L = 0
    for a, b in ((idx[:-1], idx[1:]), (idx[:, :-1], idx[:, 1:])):
        q = (a >= 0) & (b >= 0)
        n = q.sum()
        E = sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[:n, :n], np.r_[a[q], b[q]])), shape=(n, F.sum()))
        L = L + E.T @ E
    s = np.median(den[F])
    out = np.full(F.shape, np.nan)
    out[F] = spl.spsolve((sp.diags(den[F] / s) + LAM * L).tocsc(), num[F] / s)
    return out


def solve(data, mode="both", iters=12):
    """mode: both, row(위아래 렌즈 간격만), col(좌우 렌즈 간격만)."""
    J, n = len(data[0]["D"]), len(data)
    common, own = np.zeros((J, 2)), np.zeros((n, J, 3))
    T = [p["ty"] * (mode != "col") + p["tx"] * (mode != "row") for p in data]
    for _ in range(iters):
        maps = []
        for p, t, c in zip(data, T, own):
            r = p["D"] - (p["N"] * np.c_[common, c][:, :, None, None]).sum(1)
            maps.append(smooth_map(p["W"] * (t * r).sum(0), p["W"] * (t * t).sum(0), p["F"]))
        for v in range(J):
            G, g = np.zeros((2 + 3 * n,) * 2), np.zeros(2 + 3 * n)
            for a, (p, t, z) in enumerate(zip(data, T, maps)):
                F, ix = p["F"], np.r_[0, 1, 2 + 3 * a:5 + 3 * a]
                N, w = p["N"][v][:, F], p["W"][F]
                G[np.ix_(ix, ix)] += (N * w) @ N.T
                g[ix] += (N * w) @ (p["D"][v][F] - t[v][F] * z[F])
            x = np.linalg.solve(G, g)
            common[v], own[:, v] = x[:2], x[2:].reshape(n, 3)
    return [z - np.nanmean(z) for z in maps], common


def write_ply(path, pts, rgb):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(f, np.c_[pts, rgb], fmt="%.2f %.2f %.2f %d %d %d")


def main(folder, distance_mm=250.0, size_mm=45.0):
    al, cubes = np.load(os.path.join(folder, "aligned.npz")), np.load(os.path.join(folder, "cubes_500_750.npz"))
    names = [k for k in cubes.files if k not in ("wavelength_nm", "light_relative")]
    stacks = [al[f"s{k}"][USE].astype(float) for k in range(len(names))]
    basis = spectral_basis(stacks)
    masks = [object_mask(s.mean(0)) for s in stacks]
    every, even = np.ones(len(USE), bool), np.arange(len(USE)) % 2 == 0
    rng = np.random.default_rng(0)
    # 이름: (사용할 렌즈, 방향, 렌즈 위치). shuffle은 렌즈 위치를 뒤섞은 대조 시험
    jobs = {"all": (every, "both", OFFSETS), "row": (every, "row", OFFSETS), "col": (every, "col", OFFSETS),
            "even": (even, "both", OFFSETS), "odd": (~even, "both", OFFSETS)}
    for i in range(4):
        o = OFFSETS[rng.permutation(len(USE))]
        jobs[f"shuffle{i}"], jobs[f"shuffle{i}_row"], jobs[f"shuffle{i}_col"] = (
            (every, "both", o), (every, "row", o), (every, "col", o))
    with ProcessPoolExecutor(4) as ex:
        fut = {n: ex.submit(solve, [prepare(s, basis, sel, o, F) for s, F in zip(stacks, masks)], mode)
               for n, (sel, mode, o) in jobs.items()}
        res = {n: f.result() for n, f in fut.items()}

    corr = lambda a, b, k: float(np.corrcoef(res[a][0][k][masks[k]], res[b][0][k][masks[k]])[0, 1])
    report = {}
    for k, name in enumerate(names):
        d, F = res["all"][0][k], masks[k]
        report[name] = {
            "disparity_p5_p95_px": np.percentile(d[F], [5, 95]).tolist(),
            "noise_sd_px": float((res["even"][0][k] - res["odd"][0][k])[F].std() / 2),
            "even_odd_corr": corr("even", "odd", k), "row_col_corr": corr("row", "col", k),
            "shuffled_sd_ratio": [float(res[f"shuffle{i}"][0][k][F].std() / d[F].std()) for i in range(4)],
            "shuffled_row_col_corr": [corr(f"shuffle{i}_row", f"shuffle{i}_col", k) for i in range(4)]}
    # 같은 자리에서 찍었으므로 배율은 세 물체 공통: 가장 긴 변의 평균이 size_mm라고 봄
    extent = [max(np.ptp(i) for i in np.where(F)) + 1 for F in masks]
    mm_px = size_mm / np.mean(extent)
    # dZ = 거리 * d / (렌즈 간격 * 배율),  배율 = 화소 크기 / mm_px
    depth_mm = distance_mm * mm_px / (PITCH_PX * PIXEL_MM)     # 시차 1화소당 깊이(mm)
    report["scale"] = {"distance_mm": distance_mm, "size_mm": size_mm, "longest_side_px": [int(e) for e in extent],
                       "mm_per_px": float(mm_px), "depth_mm_per_disparity_px": float(depth_mm),
                       "implied_focal_length_mm": float(distance_mm * PIXEL_MM / mm_px)}
    for k, name in enumerate(names):
        lo, hi = report[name]["disparity_p5_p95_px"]
        report[name]["relief_p5_p95_mm"] = (hi - lo) * depth_mm
        report[name]["noise_sd_mm"] = report[name]["noise_sd_px"] * depth_mm
    print(json.dumps(report, indent=1))
    with open(os.path.join(folder, "depth_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    np.savez_compressed(os.path.join(folder, "depth.npz"), **{n: res["all"][0][k] for k, n in enumerate(names)},
                        **{f"{n}_mm": res["all"][0][k] * depth_mm for k, n in enumerate(names)}, mm_per_px=mm_px)

    wl = cubes["wavelength_nm"]
    fig = plt.figure(figsize=(16, 10.5), layout="constrained")
    for k, name in enumerate(names):
        cube, F = cubes[name], masks[k]
        d = ndi.gaussian_filter(np.where(F, res["all"][0][k], 0), 1.5) / np.maximum(ndi.gaussian_filter(F * 1.0, 1.5), 1e-6)
        ref = np.percentile(cube.mean(2), 99.5)
        rgb = np.stack([cube[..., (wl >= a) & (wl <= b)].mean(-1) for a, b in ((620, 680), (550, 590), (500, 520))], -1)
        rgb = ndi.gaussian_filter(np.clip(rgb / ref, 0, 1) ** (1 / 1.8), (0.7, 0.7, 0))
        relief = d * distance_mm / (PITCH_PX * PIXEL_MM)       # 가로세로와 같은 단위(화소)의 앞뒤 깊이
        yy, xx = np.where(F)
        write_ply(os.path.join(folder, f"{name}_3d.ply"), np.c_[xx - R, R - yy, relief[F]] * mm_px, (rgb[F] * 255).astype(int))
        win = np.s_[45:190, 28:172]
        lim = np.percentile(np.abs(d[F]), 97) * depth_mm
        for c, (im, title) in enumerate((
                (rgb[win], f"{name.replace('_pr', '')} 복원 가상 색"),
                (np.where(F, d, np.nan)[win] * depth_mm, "깊이 (mm, 밝을수록 가까움)"),
                (np.where(F, res["row"][0][k], np.nan)[win] * depth_mm, "위아래 렌즈로만"),
                (np.where(F, res["col"][0][k], np.nan)[win] * depth_mm, "좌우 렌즈로만"))):
            ax = fig.add_subplot(len(names), 6, 6 * k + c + 1)
            h = ax.imshow(im, cmap="Blues_r", vmin=-lim, vmax=lim)
            ax.set_title(title, fontsize=10)
            ax.set_axis_off()
            if c == 1:
                fig.colorbar(h, ax=ax, shrink=0.7, location="left").ax.tick_params(labelsize=8)
        face = np.where(F[..., None], rgb, np.nan)
        Z = np.where(F, relief, np.nan)
        gy, gx = np.mgrid[:2 * R + 1, :2 * R + 1] - R
        for c, az in enumerate((-40, 40)):
            ax = fig.add_subplot(len(names), 6, 6 * k + 5 + c, projection="3d")
            ax.plot_surface(gx[win], Z[win], -gy[win], facecolors=np.nan_to_num(face[win]), rstride=1, cstride=1,
                            linewidth=0, antialiased=False, shade=False)
            ax.view_init(elev=12, azim=90 + az)
            ax.invert_xaxis()
            ax.set_box_aspect((144, max(np.nanmax(Z) - np.nanmin(Z), 1), 145), zoom=1.45)
            ax.set_axis_off()
            ax.set_title("3D, 오른쪽에서" if az > 0 else "3D, 왼쪽에서", fontsize=10)
    fig.supxlabel(f"깊이는 물체마다 평균을 0으로 둔 상대값(mm)입니다. 물체 거리 {distance_mm:.0f} mm, 크기 {size_mm:.0f} mm로 환산했습니다.",
                  fontsize=9, color="#666666")
    fig.savefig(os.path.join(folder, "3_depth.png"), dpi=130)


if __name__ == "__main__":
    main(sys.argv[1], *(float(a) for a in sys.argv[2:4]))

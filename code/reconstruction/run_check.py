"""합성 복원 시험. 사용법: python run_check.py <조건 이름 ...>  (인자 없으면 전체)"""
import json
import sys
import time
import numpy as np
import scipy.ndimage as ndi
from scipy.ndimage import zoom
from skimage.metrics import structural_similarity
import mta_model as M
import synthetic as S
from measured_phi import read_phi

H, SCALE, K = 96, 2, 6
DR = np.arange(0, 2.61, 0.1)


def far_from_edges(d_gt, scale, dist=4):
    """깊이 경계에서 저해상 dist화소 이상 떨어진 곳 (고해상 마스크)."""
    w = 2 * dist + 1
    flat = ndi.maximum_filter(d_gt, w) == ndi.minimum_filter(d_gt, w)
    return np.kron(flat, np.ones((scale, scale))) > 0


def metrics(x, gt, inside=None, b=12):
    x, gt = x[b:-b, b:-b], gt[b:-b, b:-b]
    mse = ((x - gt) ** 2).mean((0, 1))
    cos = (x * gt).sum(-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(gt, axis=-1) + 1e-9)
    ssim = np.mean([structural_similarity(gt[..., i], x[..., i], data_range=1.0)
                    for i in range(gt.shape[-1])])
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    out = dict(psnr=float(np.mean(-10 * np.log10(mse))), ssim=float(ssim), sam=float(ang.mean()))
    if inside is not None:
        k = inside[b:-b, b:-b]
        mse = ((x[k] - gt[k]) ** 2).mean(0)
        out.update(psnr_in=float(np.mean(-10 * np.log10(mse))), sam_in=float(ang[k].mean()))
    return out


def setup(phi, band, k, shift_nm, light=3000, light_err=0, cut_leak=0.0):
    """(장면 반사율, 장면 파장, 측정 Phi, 복원 Phi, 분광 기저). 측정 Phi에만 파장 오차를 넣음.

    조명 스펙트럼을 Phi에 곱해 두므로 복원되는 x는 반사율입니다.
    band  full: 차단 필터 없음, 400~1000 nm 복원 / cut: 700 nm 차단 필터, 400~700 nm 복원
          leak: 차단 필터가 없는데 400~700 nm만 있다고 가정 / vis: ColorChecker 장면의 이전 기준 조건
    light 할로겐 색온도(K) 또는 "flat".  light_err: 실제 색온도와 가정한 값의 차이(K)
    cut_leak: 차단 필터가 700 nm 너머에서 통과시키는 비율 (복원기는 모름)
    """
    if phi == "virtual":
        return None, S.WL, S.fake_phi(shift_nm=shift_nm), S.fake_phi(), S.training_basis
    wl, P = read_phi(S.DATA / "phi_400_1000.csv")
    vis = wl <= 700
    # 파장 오차: 곡선 전체를 shift_nm만큼 이동 (QE까지 함께 이동하는 근사)
    Pm = np.array([np.interp(wl - shift_nm, wl, p) for p in P])
    if light != "flat":
        flat_sum = (P if band == "full" else P[:, vis]).sum(1).max()
        true, known = S.halogen(wl, light + light_err), S.halogen(wl, light)
        # 백색판으로 맞추는 것과 같게 두 조명의 밝기를 일치시키고, 신호 크기는 평탄광과 같게 둠
        true = true * (P[:, vis] @ known[vis]).sum() / (P[:, vis] @ true[vis]).sum()
        g = flat_sum / ((P * known) if band == "full" else (P * known)[:, vis]).sum(1).max()
        P, Pm = P * known * g, Pm * true * g
    if band == "vis":
        return None, wl[vis], Pm[:, vis], P[:, vis], S.training_basis
    train, test = S.usgs()
    scene = S.pick_materials(test, wl)
    if band == "full":
        return scene, wl, Pm, P, lambda n: S.pca_basis(train, n)
    if band == "cut":
        Pm = Pm * np.where(vis, 1.0, cut_leak)
    return scene, wl, Pm, P[:, vis], lambda n: S.pca_basis(train[:, vis], n)


def run(name, scene, depth="est", phi_noise=0.0, shift_nm=0.0, offset_err=0.0,
        full_well=8000, method="joint", k=K, phi="measured", band="full", lam=0.1,
        light=3000, light_err=0, cut_leak=0.0, prior=1.0):
    t = time.time()
    spectra, wl, Pm, P, basis = setup(phi, band, k, shift_nm, light, light_err, cut_leak)
    layers = S.make_scene(H, seed=scene, spectra=spectra, wl=wl)
    gt, d_gt = S.ground_truth(layers, H, SCALE)
    y = S.measure(layers, Pm, H, offset_err=offset_err, full_well=full_well)
    gt = gt[..., :P.shape[1]]
    # 복원기가 아는 Phi에 보정 오차를 넣음
    P = P * (1 + phi_noise * np.random.default_rng(9).normal(size=P.shape))
    B = basis(k)
    e = y.max() / full_well                   # 전자 1개에 해당하는 신호. 실측에서는 카메라 이득으로 구함
    noise = prior * (y.mean() * e + (3 * e) ** 2)
    res = {}
    if depth == "oracle":
        d = d_gt
    elif depth == "flat":
        d = np.full_like(d_gt, np.median(d_gt))
    else:
        d = M.estimate_disparity(y, P, basis(K), DR, spectral=depth != "intensity")
        e = abs(d - d_gt)[6:-6, 6:-6]
        res.update(disp_mae=float(e.mean()), disp_bad02=float((e > .2).mean() * 100))
    if method == "ideal":                     # 참고선: 잡음 없는 저해상 정답 큐브를 바이큐빅 확대
        lr = gt.reshape(H, SCALE, H, SCALE, -1).mean((1, 3))
        x = zoom(lr, (SCALE, SCALE, 1), order=3, grid_mode=True, mode="nearest")
    elif method == "joint":
        ops, masks = M.view_operators(d, SCALE)
        x = M.reconstruct(y.reshape(36, -1), P, B, ops, masks, (H * SCALE, H * SCALE), lam=lam,
                          prior=noise / SCALE ** 2)   # 저해상 화소 하나에 사전정보가 한 번만 걸리게 함
    else:                                     # 정합 -> 화소별 최소제곱 -> 바이큐빅 확대
        off = M.lens_offsets()
        i, j = np.mgrid[:H, :H]
        al = np.stack([ndi.map_coordinates(im, (i + d * o[0], j + d * o[1]), order=1, mode="nearest")
                       for im, o in zip(y, off)]).reshape(36, -1)
        A = P @ B.T
        c = np.linalg.solve(A.T @ A + (noise + 1e-6) * np.eye(k), A.T @ al)
        x = np.stack([zoom(b, SCALE, order=3, grid_mode=True, mode="nearest")
                      for b in (c.T @ B).T.reshape(-1, H, H)], -1)
    res.update(metrics(x.clip(0, 1.2), gt, far_from_edges(d_gt, SCALE)), sec=round(time.time() - t, 1), name=name, scene=scene)
    if band == "full":
        res["vis_only"] = metrics(x[..., :31].clip(0, 1.2), gt[..., :31], far_from_edges(d_gt, SCALE))
    return res


# 기준 조건: 할로겐 3000 K, 차단 필터 없음, 400~1000 nm 복원
CASES = {
    "ideal_bicubic": dict(depth="oracle", method="ideal"),
    "joint_oracle": dict(depth="oracle"),
    "joint_est": dict(),
    "joint_flat": dict(depth="flat"),
    "twostep_oracle": dict(depth="oracle", method="pix"),
    "twostep_est": dict(method="pix"),
    "phi_2pct": dict(phi_noise=.02), "phi_5pct": dict(phi_noise=.05),
    "phi_10pct": dict(phi_noise=.10),
    "shift_2nm": dict(shift_nm=2), "shift_5nm": dict(shift_nm=5),
    "center_0.25px": dict(offset_err=.25), "center_0.5px": dict(offset_err=.5),
    "low_light": dict(full_well=500),
    "k4": dict(k=4), "k8": dict(k=8), "k10": dict(k=10),
    "no_prior": dict(prior=0.0),
    "light_+100K": dict(light_err=100), "light_-100K": dict(light_err=-100),
    "nir_leak": dict(band="leak"),
    # 700 nm 차단 필터를 추가한 경우. same_exposure는 노출 시간을 늘리지 않은 경우
    "cut": dict(band="cut"),
    "cut_same_exposure": dict(band="cut", full_well=8000 / 2.5),
    "cut_leak_1pct": dict(band="cut", cut_leak=.01), "cut_leak_5pct": dict(band="cut", cut_leak=.05),
    "cut_phi_5pct": dict(band="cut", phi_noise=.05),
    "cut_center_0.25px": dict(band="cut", offset_err=.25),
    "cut_no_prior": dict(band="cut", prior=0.0),
    # 청색이 더 강한 조명 (5500 K 흑체)과 평탄한 조명. 비교용
    "5500K_full": dict(light=5500), "5500K_cut": dict(light=5500, band="cut"),
    "flat_full": dict(light="flat"), "flat_cut": dict(light="flat", band="cut"),
}
if __name__ == "__main__":
    for c in sys.argv[1:] or CASES:
        for sc in (0, 1):
            print(json.dumps(run(c, sc, **CASES[c])), flush=True)

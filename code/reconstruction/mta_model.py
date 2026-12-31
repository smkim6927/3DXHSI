"""6x6 마이크로렌즈 + MTA 필터 카메라의 측정 모델과 모델 기반 복원.

    y_v = D · H · W_v(d) · x · phi_v + n      (v = 1..36)

x      : 기준 시점(가상 중앙 시점)의 고해상 분광 큐브 (H*W, L)
phi_v  : v번째 렌즈의 분광 응답 = MTA 투과율 tau_v(λ) × 센서 QE(λ)  -> Phi (36, L)
W_v(d) : 시차 d에 따른 워핑,  H: 광학 블러,  D: 화소 적분(다운샘플)

실측으로 바꿀 때는 Phi, 렌즈 중심 위치(offsets), blur_sigma만 교체하면 됩니다.
시차 d의 단위는 "이웃 렌즈 한 칸당 저해상 화소 수"입니다.
"""
import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp

N_LENS = 6


def lens_offsets(n=N_LENS):
    """배열 중심을 기준으로 한 렌즈 좌표 (36, 2) = (행, 열)."""
    c = np.arange(n) - (n - 1) / 2
    return np.stack(np.meshgrid(c, c, indexing="ij"), -1).reshape(-1, 2)


def _visible_source(disp_hr, off, scale):
    """시점 v의 각 고해상 화소가 보는 시차. 가려짐은 z-buffer로 처리, 못 채운 곳은 nan."""
    H, W = disp_hr.shape
    i, j = np.mgrid[:H, :W]
    ti = np.floor(i + scale * disp_hr * off[0] + 0.5).astype(int)
    tj = np.floor(j + scale * disp_hr * off[1] + 0.5).astype(int)
    ok = (ti >= 0) & (ti < H) & (tj >= 0) & (tj < W)
    out = np.full((H, W), -np.inf)
    np.maximum.at(out, (ti[ok], tj[ok]), disp_hr[ok])      # 가까운 물체(큰 시차)가 이김
    out[np.isinf(out)] = np.nan
    # 반올림 때문에 생긴 1화소 틈만 메움. 큰 구멍(가려졌던 영역)은 미관측으로 남김
    near = ndi.generic_filter(out, lambda a: np.nanmax(a) if np.isfinite(a).sum() >= 6 else np.nan, size=3)
    return np.where(np.isnan(out), near, out)


def _gauss_matrix(H, W, sigma):
    if sigma <= 0:
        return sp.identity(H * W, format="csr")
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()

    def one(n):
        m = sp.diags(k, np.arange(-r, r + 1), shape=(n, n), format="csr")
        return sp.diags(1 / np.asarray(m.sum(1)).ravel()) @ m
    return sp.kron(one(H), one(W), format="csr")


def view_operators(disp_lr, scale=2, blur_sigma=0.4, offsets=None):
    """시점별 희소행렬 (저해상 화소 x 고해상 화소)와 유효 화소 마스크."""
    offsets = lens_offsets() if offsets is None else offsets
    h, w = disp_lr.shape
    H, W = h * scale, w * scale
    disp_hr = np.kron(disp_lr, np.ones((scale, scale)))
    G = _gauss_matrix(H, W, blur_sigma * scale)
    i, j = np.mgrid[:H, :W]
    box = sp.kron(sp.kron(sp.identity(h), np.ones((1, scale)) / scale),
                  sp.kron(sp.identity(w), np.ones((1, scale)) / scale), format="csr")
    ops, masks = [], []
    for off in offsets:
        d = _visible_source(disp_hr, off, scale)
        si, sj = i - scale * d * off[0], j - scale * d * off[1]
        ok = np.isfinite(d) & (si >= 0) & (si <= H - 1) & (sj >= 0) & (sj <= W - 1)
        # 깊이 경계의 화소는 앞뒤 물체가 섞여 모델이 맞지 않으므로 제외
        dv = np.where(np.isnan(d), -9, d)
        ok &= ndi.maximum_filter(dv, 2 * scale + 1) - ndi.minimum_filter(dv, 2 * scale + 1) < 0.25
        si, sj = np.where(ok, si, 0), np.where(ok, sj, 0)
        i0 = np.minimum(si.astype(int), H - 2)
        j0 = np.minimum(sj.astype(int), W - 2)
        fi, fj = si - i0, sj - j0
        row = np.arange(H * W)
        parts = [(0, 0, (1 - fi) * (1 - fj)), (0, 1, (1 - fi) * fj),
                 (1, 0, fi * (1 - fj)), (1, 1, fi * fj)]
        V = sum(sp.csr_matrix(((wgt * ok).ravel(), (row, ((i0 + a) * W + j0 + b).ravel())),
                              shape=(H * W, H * W)) for a, b, wgt in parts)
        S = box @ G
        ops.append((S @ V).tocsr())
        masks.append((S @ ok.ravel().astype(float)) > 0.999)
    return ops, np.array(masks)


def _grad_ops(H, W):
    d = lambda n: sp.diags([-1.0, 1.0], [0, 1], shape=(n - 1, n))
    return (sp.kron(d(H), sp.identity(W), format="csr"),
            sp.kron(sp.identity(H), d(W), format="csr"))


def reconstruct(y, Phi, basis, ops, masks, shape_hr, lam=0.1, outer=4, inner=25, eps=0.1,
                prior=0.0):
    """저차원 분광 기저 + TV(IRLS) 정규화 최소제곱 복원.

    y (36, h*w), basis (K, L): 분광 PCA 기저. 반환 (H, W, L).
    prior: 측정 잡음 분산 / scale^2. 0보다 크면 분광 계수의 크기를 학습 자료 수준(제곱평균 1)으로 묶어,
    조명이 약한 파장에서 잡음이 커지는 것을 막음.
    """
    # 분광 방향을 백색화(QR)해야 켤레기울기법이 빨리 수렴함: Phi·basis^T = P·R
    P, Rq = np.linalg.qr(Phi @ basis.T)                     # P (36, K), 열 직교
    basis = np.linalg.solve(Rq.T, basis)
    Ri = np.linalg.inv(Rq)
    Sp = prior * Ri.T @ Ri + 1e-6 * np.eye(len(basis))
    Gr = _grad_ops(*shape_hr)
    n, K = shape_hr[0] * shape_hr[1], basis.shape[0]
    M = masks.astype(float)
    ATs = [(A.T).tocsr() for A in ops]
    sq = [AT.multiply(AT).tocsr() for AT in ATs]
    C = np.zeros((n, K))
    wts = [np.ones(g.shape[0]) for g in Gr]
    for it in range(outer):
        if it:
            # 채널 공통 가중치: 모든 분광 계수의 경계가 같은 위치에 생기도록 함
            wts = [1 / np.sqrt((np.asarray(g @ C) ** 2).sum(1) + eps ** 2) for g in Gr]
        else:
            wts = [w / 0.1 for w in wts]
            # 데이터 항도 큰 잔차(정합 실패, 반사광)의 영향을 줄임 (Huber)
            res = np.array([yv - A @ (C @ p) for A, yv, p in zip(ops, y, P)])
            s = 1.48 * np.median(np.abs(res[masks])) + 1e-9
            M = masks * np.minimum(1, 2 * s / np.maximum(np.abs(res), 1e-12))
        R = sum(g.T @ sp.diags(w) @ g for g, w in zip(Gr, wts)).tocsr() * lam

        def normal(X):
            out = R @ X
            for A, AT, m, p in zip(ops, ATs, M, P):
                out += np.outer(AT @ (m * (A @ (X @ p))), p)
            return out + X @ Sp
        rhs = sum(np.outer(AT @ (m * yv), p) for AT, m, yv, p in zip(ATs, M, y, P))
        diag = sum(np.outer(q2 @ m, p ** 2) for q2, m, p in zip(sq, M, P))
        pre = 1 / (diag + R.diagonal()[:, None] + np.diag(Sp))
        r = rhs - normal(C)
        z = pre * r
        q, rz = z.copy(), (r * z).sum()
        for _ in range(inner):
            Aq = normal(q)
            a = rz / (q * Aq).sum()
            C += a * q
            r -= a * Aq
            z = pre * r
            rz, old = (r * z).sum(), rz
            q = z + rz / old * q
    return (C @ basis).reshape(*shape_hr, -1)


def _warp_stack(y_img, d, offsets):
    """모든 시점 영상을 시차 d(스칼라)로 기준 시점에 정렬."""
    return np.stack([ndi.shift(im, (-d * o[0], -d * o[1]), order=1, mode="nearest")
                     for im, o in zip(y_img, offsets)])


def estimate_disparity(y_img, Phi, basis, d_range, offsets=None, win=5, spectral=True):
    """분광 부분공간 일관성으로 하는 plane sweep.

    필터가 모두 달라 시점끼리 밝기를 직접 비교할 수 없으므로, 정렬된 36개 값이
    span(Phi·basis^T) 안에 들어오는지(잔차)를 정합 비용으로 씁니다.
    spectral=False는 시점별 밝기만 맞춘 뒤 분산을 보는 단순 기준선입니다.
    """
    offsets = lens_offsets() if offsets is None else offsets
    if spectral:
        U, _, _ = np.linalg.svd(Phi @ basis.T, full_matrices=False)
        Q = np.eye(len(Phi)) - U @ U.T
    else:
        y_img = y_img / y_img.mean((1, 2), keepdims=True)
        Q = np.eye(len(Phi)) - 1 / len(Phi)
    cost = []
    for d in d_range:
        s = _warp_stack(y_img, d, offsets).reshape(len(Phi), -1)
        cost.append(ndi.uniform_filter(((Q @ s) ** 2).sum(0).reshape(y_img.shape[1:]), win))
    cost = np.array(cost)
    k = np.clip(cost.argmin(0), 1, len(d_range) - 2)
    a, b, c = (np.take_along_axis(cost, (k + o)[None], 0)[0] for o in (-1, 0, 1))
    frac = np.clip(0.5 * (a - c) / np.maximum(a - 2 * b + c, 1e-12), -0.5, 0.5)
    step = d_range[1] - d_range[0]
    return ndi.median_filter(d_range[0] + (k + frac) * step, 5)

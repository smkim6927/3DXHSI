"""Phi로 화소 하나의 반사율 스펙트럼을 몇 차원까지 복원할 수 있는지 계산.

학습용 USGS 반사율의 PCA K차원 계수를 가중 최소제곱으로 풀고, 처음 보는 물질의 SAM 중앙값을 냅니다.
마지막 열(LMMSE)은 차원을 정하지 않고 학습용 반사율의 공분산을 사전정보로 쓴 결과입니다.
흰 표면을 볼 때 가장 밝은 필터가 full_well 전자가 되도록 노출하고, Phi 보정 오차는 1%로 둡니다.
"""
import numpy as np
import synthetic as S
from measured_phi import read_phi

DIMS = (4, 5, 6, 8, 10, 12, 16)


def sam(a, b):
    c = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def recover(P, train, test, full_well, cal=0.01, read=3.0, seed=1):
    """P는 조명까지 곱한 행렬. 반환: 차원별 복원 반사율 목록 (마지막은 LMMSE)."""
    rng = np.random.default_rng(seed)
    e = P.sum(1).max() / full_well                             # 전자 1개에 해당하는 신호
    y0 = test @ (P * (1 + cal * rng.normal(size=P.shape))).T
    y = (rng.poisson(np.maximum(y0 / e, 0)) + rng.normal(0, read, y0.shape)) * e
    var = y.mean(0) * e + (read * e) ** 2
    w = 1 / np.sqrt(var)
    out = []
    for K in DIMS:
        B = S.pca_basis(train, K)
        out.append(np.linalg.lstsq((P @ B.T) * w[:, None], (y * w).T, rcond=None)[0].T @ B)
    m, C = train.mean(0), np.cov(train.T)
    G = np.linalg.solve(P @ C @ P.T + np.diag(var), P @ C)
    return out + [m + (y - P @ m) @ G]


if __name__ == "__main__":
    wl, P = read_phi(S.DATA / "phi_400_1000.csv")
    train, test = S.usgs()
    vis, every = wl <= 700, wl > 0
    E = S.halogen(wl)
    Q = P * E
    gain = Q.sum(1).max() / Q[:, vis].sum(1).max()             # 차단 필터를 달면 늘릴 수 있는 노출
    r = Q[:, ~vis].sum(1) / Q.sum(1)
    print("근적외선(700 nm 초과) 비율, 할로겐 3000 K: 평균 %.3f, 필터별 %.2f~%.2f" % (r.mean(), r.min(), r.max()))
    print("차단 필터를 달 때 같은 밝기까지 늘릴 수 있는 노출: %.2f배" % gain)
    print("조건", "평가", *DIMS, "LMMSE", sep="\t")
    for name, A, k, fw in (("평탄광, 차단 없음", P, every, 8000), ("할로겐, 차단 없음", Q, every, 8000),
                           ("할로겐, 차단, 노출 보정", Q, vis, 8000), ("할로겐, 차단, 노출 그대로", Q, vis, 8000 / gain),
                           ("5500 K, 차단 없음", P * S.halogen(wl, 5500), every, 8000),
                           ("5500 K, 차단", P * S.halogen(wl, 5500), vis, 8000)):
        for pool in (1, 16):
            R = recover(A[:, k], train[:, k], test[:, k], fw * pool)
            for band, b in (("전체", slice(None)), ("400-700", slice(0, vis.sum()))):
                if band == "전체" or k is every:
                    print(f"{name}, {pool}화소", band, *(f"{np.median(sam(x[:, b], test[:, k][:, b])):.1f}" for x in R), sep="\t")
        B = S.pca_basis(train[:, k], 6)
        B /= np.linalg.norm(B, axis=1, keepdims=True)
        print(name, "6차원 조건수 %.1f" % np.linalg.cond(A[:, k] @ B.T))

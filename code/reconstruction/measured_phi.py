"""실측 투과율(xlsx)과 센서 QE(csv)로 측정 행렬 Phi를 만듭니다.

    python measured_phi.py 투과율.xlsx qe.csv phi_400_1000.csv

xlsx: 첫 열 파장(nm), 이후 36열이 필터 1~36의 투과율(%).  csv: wavelength, qe (상대값).
Phi[v, b] = 밴드 b 구간에서 평균한 tau_v × QE. 행 순서는 xlsx의 필터 번호 순서입니다.
필터 번호와 렌즈 위치가 다르면 order로 재배열해야 합니다.
"""
import sys
import numpy as np


def load_curves(xlsx, qe_csv):
    import openpyxl
    ws = openpyxl.load_workbook(xlsx, data_only=True, read_only=True).worksheets[0]
    a = np.array([r for r in ws.iter_rows(min_row=2, values_only=True) if r[0] is not None], float)
    return a[:, 0], a[:, 1:].T / 100, np.genfromtxt(qe_csv, delimiter=",", skip_header=1)


def build_phi(xlsx, qe_csv, wl, shift_nm=0.0, order=None):
    """wl은 등간격 밴드 중심. shift_nm은 필터 곡선이 장파장 쪽으로 밀린 정도(오차 시험용)."""
    w, tau, qe = load_curves(xlsx, qe_csv)
    half = (wl[1] - wl[0]) / 2
    T = np.array([tau[:, (w + shift_nm >= c - half) & (w + shift_nm < c + half)].mean(1) for c in wl]).T
    phi = T * np.interp(wl, qe[:, 0], qe[:, 1])
    return phi if order is None else phi[np.asarray(order)]


def read_phi(path):
    """저장한 Phi csv -> (파장, Phi)."""
    a = np.genfromtxt(path, delimiter=",", skip_header=1)
    return a[:, 0], a[:, 1:].T


if __name__ == "__main__":
    wl = np.arange(400, 1001, 10)
    phi = build_phi(sys.argv[1], sys.argv[2], wl)
    head = "wavelength_nm," + ",".join(f"filter_{i}" for i in range(1, len(phi) + 1))
    np.savetxt(sys.argv[3], np.c_[wl, phi.T], delimiter=",", header=head, comments="", fmt="%.6g")
    s = np.linalg.svd(phi, compute_uv=False)
    print(phi.shape, "조건수 %.3g" % (s[0] / s[-1]))

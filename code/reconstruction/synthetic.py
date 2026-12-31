"""합성 장면, 분광 자료, 측정값 생성.

fake_phi는 실측 전에 쓰던 가상 값으로, 비교용으로만 남겨 두었습니다.
측정값은 복원에 쓰는 연산자와 다른 경로(4배 과표본 + 층 합성)로 만들어
"같은 모델로 만들고 같은 모델로 푸는" 낙관적 결과를 피합니다.
"""
from pathlib import Path
import numpy as np
import scipy.ndimage as ndi
import colour
import skimage.data
from skimage.transform import resize
from mta_model import lens_offsets

DATA = Path(__file__).resolve().parent.parent / "data"
WL = np.arange(400, 701, 10)                                # 31밴드


def _sd(sd):
    return np.interp(WL, sd.wavelengths, sd.values)


def checker_spectra():
    """시험용: ColorChecker(BabelColor 평균) 24색 반사율."""
    return np.array([_sd(s) for s in colour.SDS_COLOURCHECKERS["BabelColor Average"].values()])


def training_basis(K):
    """시험 장면과 겹치지 않는 CIE 2017 99개 반사율로 만든 분광 기저."""
    from colour.quality.cfi2017 import load_TCS_CIE2017
    shape = colour.SpectralShape(400, 700, 5)
    sds = load_TCS_CIE2017(shape)
    return pca_basis(np.array([np.interp(WL, sds.wavelengths, s) for s in sds.values.T]), K)


def fake_phi(seed=0, shift_nm=0.0):
    """36개 박막형 투과율 × 대략적인 실리콘 QE 곡선. shift_nm은 필터 중심 파장 오차."""
    rng = np.random.default_rng(seed)
    wl = WL - shift_nm
    out = []
    for _ in range(36):
        t = np.zeros(len(wl))
        for _ in range(3):
            opl, ph, a = rng.uniform(800, 4500), rng.uniform(0, 2 * np.pi), rng.uniform(.4, 1)
            t += a * np.cos(2 * np.pi * opl / wl + ph)
        out.append(0.45 + 0.4 * t / 3 / 0.6)
    qe = np.exp(-0.5 * ((WL - 530) / 130) ** 2)
    return np.clip(out, 0.02, 0.98) * qe


def usgs(path=DATA / "usgs_reflectance_400_1000.npz"):
    """USGS splib07 실측 반사율 (400~1000 nm, 10 nm). 반환: 학습용, 시험용.

    같은 물질이 양쪽에 섞이지 않도록 이름의 첫 단어로 나눴습니다.
    """
    z = np.load(path)
    return z["X"][~z["is_test"]], z["X"][z["is_test"]]


def halogen(wl, T=3000.0):
    """할로겐 조명의 상대 광자 수 (색온도 T의 흑체 근사, 최댓값 1). 실제 램프는 분광기로 측정해 바꿔야 합니다."""
    e = wl ** -4.0 / (np.exp(1.4388e7 / (wl * T)) - 1)
    return e / e.max()


def primaries(S, wl):
    return np.stack([S[:, (wl >= 600) & (wl <= 700)].mean(1),
                     S[:, (wl >= 500) & (wl < 600)].mean(1), S[:, wl < 500].mean(1)], 1)


def pick_materials(S, wl, n=24):
    """색이 고르게 퍼지도록 시험용 물질 n개를 고름 (최원점 선택)."""
    p = primaries(S, wl)
    pick = [int(p.sum(1).argmax())]
    while len(pick) < n:
        pick.append(int(((p[:, None] - p[pick][None]) ** 2).sum(-1).min(1).argmax()))
    return S[pick]


def pca_basis(S, K):
    """분광 PCA 기저. 학습 자료에서 계수의 제곱평균이 1이 되도록 크기를 맞춰 사전정보로도 쓸 수 있게 함."""
    _, s, V = np.linalg.svd(S, full_matrices=False)
    return V[:K] * s[:K, None] / np.sqrt(len(S))


def _spectral_texture(rgb, S, wl):
    """사진 질감에 반사율 S를 섞어 화소별 스펙트럼을 부여."""
    prim = primaries(S, wl)
    flat = rgb.reshape(-1, 3)
    d2 = ((flat[:, None] - prim[None]) ** 2).sum(-1)
    w = np.exp(-d2 / 0.01 + d2.min(1, keepdims=True) / 0.01)
    w /= w.sum(1, keepdims=True)
    gain = flat.mean(1) / np.maximum((w @ prim).mean(1), 1e-3)
    return ((w @ S) * np.clip(gain, 0.3, 1.5)[:, None]).reshape(*rgb.shape[:2], -1)


def make_scene(h=96, over=4, seed=0, spectra=None, wl=WL):
    """3개 깊이 층. 반환: [(시차, 분광 질감, 마스크)] 뒤에서 앞 순서, 과표본 격자."""
    n = h * over
    spectra = checker_spectra() if spectra is None else spectra
    names = [("coffee", "astronaut", "chelsea"), ("chelsea", "coffee", "astronaut"),
             ("astronaut", "chelsea", "coffee")][seed % 3]        # 2번은 정규화 세기 조정용
    imgs = [resize(getattr(skimage.data, m)()[..., :3], (n, n), anti_aliasing=True) for m in names]
    i, j = np.mgrid[:n, :n] / n
    masks = [np.ones((n, n)),
             ((i - .62) ** 2 + (j - .32) ** 2 < .23 ** 2).astype(float),
             ((abs(i - .38) < .17) & (abs(j - .70) < .15)).astype(float)]
    return [(d, _spectral_texture(im, spectra, wl), m) for d, im, m in zip((0.4, 1.1, 1.9), imgs, masks)]


def ground_truth(layers, h, scale):
    """기준 시점의 고해상 큐브와 저해상 시차 지도."""
    n = layers[0][2].shape[0]
    x, d = np.zeros_like(layers[0][1]), np.zeros((n, n))
    for disp, tex, m in layers:
        x, d = np.where(m[..., None] > 0, tex, x), np.where(m > 0, disp, d)
    f, g = n // (h * scale), n // h
    return (x.reshape(h * scale, f, h * scale, f, -1).mean((1, 3)),
            d[g // 2::g, g // 2::g])


def measure(layers, Phi, h, blur_sigma=0.4, full_well=8000, read=3.0, offset_err=0.0, seed=0):
    """36개 저해상 서브이미지 (36, h, h), 광자 잡음 + 읽기 잡음. blur는 저해상 화소 단위."""
    rng = np.random.default_rng(seed)
    n = layers[0][2].shape[0]
    f = n // h
    out = []
    for off, phi in zip(lens_offsets(), Phi):
        jit = rng.normal(0, offset_err, 2) * f if offset_err else np.zeros(2)
        im = np.zeros((n, n))
        for d, tex, m in layers:
            s = np.array(off) * d * f + jit
            t = ndi.shift(tex @ phi, s, order=1, mode="nearest")
            a = ndi.shift(m, s, order=1, mode="nearest" if m.all() else "constant")
            im = a * t + (1 - a) * im
        im = ndi.gaussian_filter(im, blur_sigma * f)
        out.append(im.reshape(h, f, h, f).mean((1, 3)))
    y = np.array(out)
    g = full_well / y.max()
    return (rng.poisson(np.maximum(y, 0) * g) + rng.normal(0, read, y.shape)) / g

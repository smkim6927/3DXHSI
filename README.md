# 3DXHSI: 3D 장면 표현 × 초분광영상(HSI) 연구 방향 정리

> GIST INFONET 연구실(이흥노 교수)의 HSI 연구를 출발점으로, 3D 표현(NeRF, 3D Gaussian Splatting)과 HSI를 결합하는 연구를 어떻게 시작하고 빌드할지 정리한 문서입니다.
> 작성일: 2026-12-21. 논문은 학회 공식 페이지나 arXiv에서 **직접 확인한 것만** 제목과 링크를 달았고, 확인하지 못한 항목은 **(추정)** 으로 표시했습니다.

---

## 1. INFONET 연구실의 HSI 연구 요약

출처: [INFONET Projects](https://heungno.net/?page_id=28728), [INFONET 국내 발표 목록](https://heungno.net/?page_id=27958)

| 축 | 내용 | 근거 |
|---|---|---|
| 계산 분광기(computational spectrometer) | 다층 박막 필터 + CMOS 센서, 단일 촬영으로 압축된 측정값을 U-Net으로 스펙트럼 복원 (4.5×4.5 mm², 500–850 nm) | [Deep learning-based single-shot computational spectrometer using multilayer thin films, Sci. Rep. 2025](https://www.nature.com/articles/s41598-025-06691-6) ([arXiv:2204.02669](https://arxiv.org/abs/2204.02669)) |
| 랜덤 투과율 필터 기반 분광 | 랜덤 투과율 필터 모듈, 투과율 검출, 압축센싱 복원, 입사각 변화에 강건한 분광기(조인트 희소 모델) | 특허 P-12, P-13, P-18, P-26 / 학회 C-76 (발표 목록) |
| 저가·소형 초분광 영상 장치 | 2D 공간 + 파장의 3D 신호를 획득하는 저가 휴대형 HSI 장치, "하이퍼스펙트럴 이미지 장치" 특허 | 과제 목록, 특허 P-25 |
| HSI 인식 응용 | 소형 초분광 카메라 기반 얼굴 인식, 초분광 얼굴 데이터 증강, 초분광 얼굴 위변조 탐지(CNN-MoE) | 학회 C-100(2024), 논문지 J-15(2024), 학회 C-103(2026) |
| 신호 복원·분류 과제 | "RF Fingerprinting 및 초분광 영상을 위한 지능형 신호 복원·분류" (NRF, 2021–2024) | 과제 목록 |
| 서베이 | HSI 멀티모달 융합, 딥러닝, LLM 연계 정리. 본문에서 hyperspectral stereo imaging(3D 공간+분광)과 동적 HSI를 언급 | [AI-Driven HSI: Multimodality, Fusion, Challenges, and the Deep Learning Revolution (arXiv:2502.06894)](https://arxiv.org/abs/2502.06894) |

**핵심 관찰:** 연구실의 강점은 (1) **필터 투과율 행렬로 표현되는 측정 모델(forward model)과 그 역문제 복원**, (2) **저가·소형 하드웨어**, (3) **얼굴 HSI 데이터와 인식 응용**입니다. 3D 쪽 연구 이력은 아직 서베이 수준의 언급(stereo HSI)에 머물러 있어, 3D 결합은 새로운 축이 됩니다.

---

## 2. 3D × HSI 가닥을 잡을 요소

연구실 강점과 최근 3D 연구 흐름이 만나는 지점을 5가지로 정리했습니다.

1. **측정 모델을 렌더러 안에 넣기 (가장 유력)**
   지금 3DGS/NeRF 기반 HSI 연구는 대부분 "이미 복원된 HSI 큐브"를 다시점으로 입력받습니다. 반면 연구실의 필터 기반 카메라는 **압축 측정값 y = T·s** 를 얻습니다. 3D 표현이 스펙트럼 s를 렌더링하고, 연구실의 투과율 행렬 T를 곱해 **원시 측정값과 직접 비교**하도록 만들면, 시점별 복원 없이 3D가 여러 시점의 측정을 하나로 묶는 강한 사전(prior) 역할을 합니다. CASSI로 같은 아이디어를 낸 DAH-GS(아래 표)가 가장 가까운 선행 연구이며, 필터 어레이/박막 필터 카메라로 옮기는 것이 차별점입니다.
2. **보정(calibration)과 입사각 변화의 공동 추정**
   연구실이 이미 다룬 "입사각에 강건한 분광기" 문제는 3D에서 자연스럽게 나타납니다. 시점마다 광선의 입사각이 바뀌어 필터 투과율이 달라지므로, 카메라 포즈로부터 입사각을 계산해 T(θ)를 렌더링 단계에서 보정하는 것이 연구실 고유의 기여가 될 수 있습니다.
3. **센서·밴드에 무관한(band-agnostic) 스펙트럼 표현**
   가우시안마다 고정 밴드 수의 값을 저장하는 대신, 연속 파장 인코딩이나 저차원 스펙트럼 잠재 벡터를 두면 다른 필터/카메라 사이를 오갈 수 있습니다. 2026년 학회에서 센서 무관 HSI 모델이 여럿 나왔습니다(OneHSI, LESSViT, SSA).
4. **RGB 다시점 + 소수 HSI 측정의 결합**
   기하는 RGB(또는 저가 카메라) 다시점으로 안정적으로 얻고, 스펙트럼은 소수의 HSI/필터 측정으로 채우는 구조가 하드웨어 비용 측면에서 연구실 방향과 맞습니다. 비지도 RGB→HSI 복원(SpectralGS)과 RGB-열화상 3DGS(Dual-Opacity GS)가 참고가 됩니다.
5. **응용: 3D 초분광 얼굴(위변조 탐지·인식)**
   연구실의 얼굴 HSI 데이터 축과 연결하면, 3D 기하(깊이·법선)와 피부 반사 스펙트럼을 함께 쓰는 위변조 탐지가 명확한 응용 목표가 됩니다. 마스크·디스플레이 공격은 기하 또는 스펙트럼 한쪽만으로는 놓치는 경우가 있어 결합 효과를 보여 주기 좋습니다.

---

## 3. 학회별 근거 논문

### ECCV 2026 (공식 가상 포스터 페이지에서 확인)

| 논문 | 연결 요소 | 쓸 점 |
|---|---|---|
| [Physically Grounded Dual-Opacity Gaussian Splatting for Joint RGB-TIR Reconstruction](https://eccv.ecva.net/virtual/2026/poster/5920) | 4 | 기하는 공유하고 모달리티별 불투명도를 따로 두는 구조. HSI 밴드 간 가시성 차이에도 응용 가능 |
| [Filterless Snapshot Hyperspectral Imaging using Guided Patch Diffusion](https://eccv.ecva.net/virtual/2026/poster/3834) | 1 | PSF 물리 일관성으로 확산 모델 추론을 묶는 방식, 픽셀별 불확실성 추정 |
| [Compact Low-Cost Hyperspectral Imaging via Angular-to-Spectral Diversity Conversion](https://eccv.ecva.net/virtual/2026/poster/3677) | 1, 2 | 다시점(각도) 다양성을 분광 다양성으로 바꾸는 저가 카메라, 조건수 기반 필터 설계. 연구실 하드웨어 방향과 가장 닮음 |
| [OneHSI: A Unified Hyperspectral Foundation Model with Physical Consistency](https://eccv.ecva.net/virtual/2026/poster/4477) | 3 | 연속 파장 공간으로 채널을 사상하는 센서 무관 HSI 파운데이션 모델 |

### ICML 2026 (공식 가상 포스터 페이지에서 확인)

| 논문 | 연결 요소 | 쓸 점 |
|---|---|---|
| [Hyperspectral Image Fusion with Spectral-Band and Fusion-Scale Agnosticism](https://icml.cc/virtual/2026/poster/65192) | 3 | 밴드 수 가변 연산자 + 암묵적 신경 표현(INR). 3D 표현의 스펙트럼 디코더 설계에 참고 |
| [Structure-Aware Riemannian Flow Matching for Registration and Fusion of Hyperspectral and Multispectral Images](https://icml.cc/virtual/2026/poster/61254) | 4 | HSI-MSI 정합과 융합을 함께 푸는 방식. 서로 다른 카메라의 다시점 정합 문제에 참고 |
| [SSDCN: Spatial-Spectral Dual-Clustering-based Network for Hyperspectral Image Super-resolution](https://icml.cc/virtual/2026/poster/64984) | 4 | HSI 초해상도 (검색 결과로 존재만 확인, 상세 미검토) |

### NeurIPS 2026 (공식 가상 포스터 페이지에서 확인)

| 논문 | 연결 요소 | 쓸 점 |
|---|---|---|
| [LESSViT: Robust Hyperspectral Representation Learning under Spectral Configuration Shift](https://neurips.cc/virtual/2026/poster/154948) | 3 | 파장 인식 위치 인코딩, 채널 무관 패치 임베딩, HSI MAE 사전학습 |

> NeurIPS 2026에서 **3D(NeRF/3DGS)와 HSI를 직접 결합한 논문은 찾지 못했습니다.** 이 조합 자체가 NeurIPS 기준으로는 비어 있는 영역일 가능성이 있습니다 (추정).

### ICLR 2027 (아직 결정 전, 모두 추정)

2026-12-21 기준 ICLR 2027 채택 결과는 공개되지 않은 것으로 보입니다. 아래는 ICLR 2027 투고로 소개된 논문이며 **채택 여부는 확인하지 못했습니다.**

| 논문 | 상태 | 연결 요소 |
|---|---|---|
| [Super-Resolving Unseen Hyperspectral Sensors at Any Scale via Spatial Operators (OmniHSR)](https://arxiv.org/abs/2609.39926) | ICLR 2027 투고 (추정, [OpenReview](https://openreview.net/forum?id=7X5bkYR9dA)) | 3. 2D 가우시안 지지 + 밴드 공유 연산자, 미학습 센서로의 zero-shot 일반화 |
| [Hyperspectral Gaussian Splatting](https://arxiv.org/abs/2505.21890) | OpenReview에 포럼이 있으나 학회·결정 확인 실패 (추정) | 1, 3 |

### 대상 학회 밖이지만 반드시 볼 3D × HSI 선행 연구

| 논문 | 출처 | 메모 |
|---|---|---|
| [DAH-GS: Degradation-Aware Hyperspectral Gaussian Splatting from Compressive Spectral Measurements](https://arxiv.org/abs/2612.08164) | arXiv 2026-12 (학회 미정) | 다시점 CASSI 측정에서 직접 HSI 3DGS 학습 + 영상 파라미터·프레임별 기하 보정 공동 추정. **요소 1·2의 직접 경쟁 연구** |
| [HyperGS: Hyperspectral 3D Gaussian Splatting](https://arxiv.org/abs/2412.12849) | CVPR 2025 (학회명은 기억에 근거, 추정) | 잠재 공간 스펙트럼 표현 기반 HSI 3DGS 베이스라인 |
| [SpectralGS: Spectral Gaussian Splatting for Unsupervised Spectral Super-Resolution](https://arxiv.org/abs/2611.29388) | arXiv 2026-11 | 센서 분광응답(SRF)으로 RGB를 다시 렌더링해 HSI 없이 학습 |
| [MSGS: Multispectral 3D Gaussian Splatting](https://arxiv.org/abs/2604.13340) | ISMAR 2025 Adjunct (DOI 기준, 추정) | 가우시안별 밴드 SH. 가장 단순한 베이스라인 |
| BRF-GS: Hyperspectral Bidirectional Reflectance Factor (arXiv:2608.31159) | 내용 미확인 (추정) | 검색에서 제목만 확인. 반사 모델 관련으로 보여 추후 확인 필요 |

---

## 4. 제안 빌드 방향

### 연구 질문 (한 줄)
**"저가 필터 기반 스냅샷 분광 카메라의 압축 측정만으로, 시점별 HSI 복원 없이 3D 초분광 장면을 직접 학습할 수 있는가?"**

### 단계별 계획

**Stage 0. 데이터**
- 공개 다시점 HSI 데이터셋(HyperGS 등 선행 연구가 쓴 데이터)으로 베이스라인 재현.
- 연구실 박막/랜덤 필터 카메라로 소규모 다시점 촬영 세트 구축 (탁상 물체 → 얼굴). 필터 투과율 행렬 T를 각도별로 측정해 둡니다.
- 시뮬레이션: 공개 HSI 큐브 + T를 곱해 가상 측정값을 만들어 정답이 있는 실험 환경 확보.

**Stage 1. 베이스라인 재현**
- MSGS 방식(가우시안별 밴드 SH)과 HyperGS 방식(잠재 스펙트럼 + 디코더)을 같은 데이터에서 비교.
- 평가: PSNR/SSIM(밴드별), SAM(스펙트럼 각도), 렌더링 속도.

**Stage 2. 측정 모델 내장 3DGS (핵심 기여)**
- 렌더링한 스펙트럼 s에 연구실의 T를 곱해 y_hat = T·s, 원시 측정 y와 손실 계산.
- 비교 대상: "시점별 U-Net 복원 → 3DGS 학습" 2단계 파이프라인 vs. 직접 학습. DAH-GS(CASSI)와 다른 측정 시스템이라는 점을 강조.
- 시점 수, 필터 수(압축률)에 따른 성능 곡선이 주요 결과 그림이 됩니다.

**Stage 3. 각도 의존 투과율과 보정**
- 카메라 포즈 → 광선 입사각 θ → T(θ) 보간. 연구실의 입사각 강건 분광기 연구를 3D로 확장.
- 투과율 오차·포즈 오차를 공동 최적화 (DAH-GS의 보정 아이디어 참고).

**Stage 4. 밴드 무관 스펙트럼 표현**
- 가우시안에 저차원 스펙트럼 잠재 벡터를 두고, 연속 파장 인코딩 디코더(OneHSI, LESSViT, SSA 참고)로 임의 파장을 질의.
- 서로 다른 필터 카메라 측정을 한 장면에 함께 쓰는 실험.

**Stage 5. 응용: 3D 초분광 얼굴 위변조 탐지**
- 얼굴 다시점 측정 → 3D 기하 + 피부 스펙트럼 → 위변조 분류 (연구실 CNN-MoE 위변조 탐지와 비교).
- 2D HSI만, 3D만, 3D+HSI 세 조건의 비교가 핵심 표가 됩니다.

### 학회 타깃 제안 (추정)
- Stage 2–3 (측정 모델 내장 + 보정): 비전 학회(CVPR/ECCV/ICCV) 성격이 강함.
- Stage 4 (밴드 무관 표현, 이론/표현 학습 강조): ICLR/NeurIPS/ICML에 맞춤.
- Stage 5: 응용 중심이라 비전 학회 또는 생체인식 워크숍.

### 리스크와 대응
- **경쟁:** DAH-GS가 같은 아이디어를 CASSI로 먼저 냈습니다. 필터 어레이/박막 카메라, 각도 의존 T(θ), 저가 하드웨어로 차별화해야 합니다.
- **데이터:** 다시점 HSI 실측 데이터가 적습니다. Stage 0 시뮬레이션 환경을 먼저 만들어 두는 것이 안전합니다.
- **얼굴 데이터:** 개인정보·생체정보 동의 절차를 미리 준비해야 합니다.

---

## 5. 다음 할 일

- [ ] DAH-GS, HyperGS 논문 정독 및 코드 공개 여부 확인
- [ ] 공개 다시점 HSI 데이터셋 목록 정리
- [ ] 연구실 필터 카메라의 각도별 투과율 측정 가능 여부 확인
- [ ] Stage 1 베이스라인 코드 (gsplat 등 3DGS 구현 위에 밴드 확장)
- [ ] ICLR 2027 결과 발표 후 3장 표 갱신

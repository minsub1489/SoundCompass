# SoundCompass 사용 기법·모델·논문 총정리 가이드

> **대상 범위**: Unreal Engine 5.8 C++ 인게임 시각화(`Game/Source/SoundCompass/`), 네이티브 Direct3D 11/Direct2D 외부 오버레이(`HaloOverlay/overlay/`), Python 3.12 실시간 오디오 분석기 및 2026 SELD/분류/음원분리 파이프라인(`HaloOverlay/analyzer/`), 그리고 본 프로젝트에서 참조·적용·검증한 논문 **28편(로컬 PDF 완비)** 및 **4편의 고전 표준 문헌**.
>
> 모든 다운로드 논문 PDF는 [`Docs/papers/`](./papers/) 디렉터리에 보관되어 있으며, 본 문서의 각 절 및 마지막 카탈로그 표에서 원문 PDF로 바로 열 수 있습니다.

---

## 0. 전체 시스템 아키텍처 한눈에 보기

```mermaid
flowchart LR
    Game["PC 게임 / UE 5.8 출력 (2ch Stereo 또는 5.1/7.1 Surround)"] -->|"WASAPI Loopback (48 kHz, Ring Buffer)"| Cap["audio.py · Windower (1.0 s 창, 0.05–0.10 s 홉)"]
    Cap -->|"2ch 스테레오 입력"| StereoBranch["Stereo SELD / 하이브리드<br/>head_strong_hybrid_seld<br/>frame_stereo_seld v1/v2<br/>GCC-PHAT + separate_stereo_tf"]
    Cap -->|"6ch/8ch 서라운드 입력"| SurrBranch["7.1/5.1 물리+AI 하이브리드<br/>head_surround71_hybrid<br/>frame_surround71_seld(_ue)<br/>surround_peaks + separate_surround_tf"]
    StereoBranch -->|"선택: OnsetGate 또는 --streaming<br/>(Median-3 + Hysteresis 0.65 + Causal 4f)"| Track["Tracker (grace_hops=2) + LevelDistance / Model Dist"]
    SurrBranch -->|"fb=1.0 (360° 정밀 방위 + 거리 m)"| Track
    Track -->|"UDP JSON v1 (127.0.0.1:47800)"| Overlay["HaloOverlay C++ (Win32 / D3D11 / DComposition / D2D<br/>Waitable SwapChain + IDWriteTextLayout Cache)"]
    Game -->|"UE 콘솔 SoundCompass.ExternalOverlay 1"| UESend["SoundOverlaySender (30 Hz GT 비교 프레임)"]
    UESend -->|"UDP JSON (src: ue)"| Overlay
```

---

## 1. 오디오 분류 및 파운데이션 백본

### 1.1 EAT — Efficient Audio Transformer (`EAT-large` 309M) + LoRA + `AttentiveTokenPool`
- **논문**: Chen et al., *EAT: Self-Supervised Pre-Training with Efficient Audio Transformer* (IJCAI 2024, [01_EAT_2401.03497.pdf](./papers/01_EAT_2401.03497.pdf)) · Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* ([05_LoRA_2106.09685.pdf](./papers/05_LoRA_2106.09685.pdf))
- **핵심 원리**:
  - **EAT**는 AudioSet-2M (200만 클립)을 자기지도 학습(Bootstrap/Masked Latent Prediction + Utterance-Frame Objective)으로 사전학습한 ViT 계열 오디오 파운데이션 모델입니다.
  - 원래 10초(1024프레임 × 128 Kaldi fbank) 고정 길이 2D 위치 임베딩(`pos_embed`)을 사용하지만, 실시간 게임 오디오 분석에서는 1.0초(100프레임) 창을 써야 하므로 패치 그리드(`6 × 8` 등)에 맞게 **2D 위치 임베딩을 동적 슬라이싱·보간**하고 **FP32 Kaldi 호환 GPU Mel 프론트엔드(`EatMelFrontend`)**를 결합했습니다.
  - 거대한 309M `EAT-large` 전체 가중치를 미세조정하면 과적합·메모리 부담이 커지므로, Attention `qkv`/`proj` 가중치 \(W = W_0 + \frac{\alpha}{r} B A\) (`r=16, α=32`)만 학습하는 **LoRA** + 마지막 2개 Transformer 블록 언프리즈 + 시간/주파수 토큰 가중 집계 **Attention Pooling**을 적용했습니다.
- **구현 위치**:
  - [`HaloOverlay/analyzer/halo_analyzer/models/eat_backbone.py`](../HaloOverlay/analyzer/halo_analyzer/models/eat_backbone.py) (`EatMelFrontend`, `AltAttention`, `AttentiveTokenPool`, `apply_eat_lora`, `load_eat_from_snapshot`)
  - [`HaloOverlay/analyzer/halo_analyzer/models/head_strong_ensemble.py`](../HaloOverlay/analyzer/halo_analyzer/models/head_strong_ensemble.py)
  - 로컬 가중치: `HaloOverlay/training/weights/eat_strong_ft.pt` (112.9 MB, gitignored)
- **실측 성능**: RTX 4070 Ti SUPER 기준 BF16 + `F.scaled_dot_product_attention` 프로브에서 `k=1` 1.0초 창 **`11.07 ms`, 1,198 MB VRAM**(예산 ≤ 15 ms, ≤ 4 GB 통과). 2시간 온라인 합성 + `data_train` + UE 파인튜닝으로 `data_val` Top-1 **`0.6558`**, Macro-F1 **`0.5474`** 달성.

### 1.2 EfficientAT (`mn10_as` 4.88M & `mn40_as_ext` 68M) + Frozen-BN 규칙
- **논문**: Schmid et al., *Efficient Large-Scale Audio Tagging via MobileNets and Knowledge Distillation* (ICASSP 2023, [02_EfficientAT_2211.04772.pdf](./papers/02_EfficientAT_2211.04772.pdf))
- **핵심 원리**:
  - ImageNet-MobileNetV3 기반 경량 CNN(`mn10`, 폭 배율 `width_mult=1.0`, 4.88M) 및 대형 고성능 CNN(`mn40_as_ext`, `width_mult=4.0`, 68M, AudioSet mAP 0.487)이 PaSST 앙상블로부터 Knowledge Distillation으로 학습된 백본입니다.
  - **핵심 엔지니어링 교훈(Frozen BatchNorm)**: 사전학습 MobileNetV3의 `BatchNorm2d` 러닝 평균/분산을 게임 합성 데이터 미세조정 중 `model.train()`으로 함께 갱신하면 분포 붕괴(전체 예측이 100% `Footstep`으로 쏠리는 현상)가 발생했습니다. 모든 `_BatchNorm` 레이어를 `.eval()`로 고정(`requires_grad_(False)`)하고 상위 스테이지·분류 헤드만 차등 학습률(`5e-5` / `5e-4`)로 학습해 안정성을 확보했습니다.
- **구현 위치**: [`HaloOverlay/analyzer/halo_analyzer/models/efficientat/`](../HaloOverlay/analyzer/halo_analyzer/models/efficientat/), [`head_efficientat_mn10_game.py`](../HaloOverlay/analyzer/halo_analyzer/models/head_efficientat_mn10_game.py), [`head_efficientat_mn10_short.py`](../HaloOverlay/analyzer/halo_analyzer/models/head_efficientat_mn10_short.py)

### 1.3 CLAP & HTS-AT (`laion/larger_clap_general`)
- **논문**: Wu et al., *Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation* (ICASSP 2023, [03_CLAP_2211.06687.pdf](./papers/03_CLAP_2211.06687.pdf)) · Chen et al., *HTS-AT: A Hierarchical Token-Semantic Audio Transformer* (ICASSP 2022, [04_HTSAT_2202.00874.pdf](./papers/04_HTSAT_2202.00874.pdf))
- **핵심 원리**: **HTS-AT**의 Swin-like 계층형 윈도우 어텐션 오디오 인코더를 48 kHz 10초 대조학습으로 훈련한 **CLAP**의 512차원 오디오 임베딩을 사용합니다. GPU STFT에서 FP16 오버플로를 피하기 위해 **STFT 로그멜 변환은 FP32로, HTS-AT 본체는 BF16으로 분리(`_ClapGpuFrontend`)**했습니다.
- **구현 위치**: [`head_clap_general_game.py`](../HaloOverlay/analyzer/halo_analyzer/models/head_clap_general_game.py), [`head_gpu_ensemble.py`](../HaloOverlay/analyzer/halo_analyzer/models/head_gpu_ensemble.py) (`gpu_ensemble_ft.pt` 5.03 MB).

### 1.4 동적 게이트 기반 이기종 백본 앙상블 (`GatedFusionHead`, `StrongGatedFusionHead`)
- **구현 원리**: Transformer 계열(`EAT-large`, 글로벌 문맥·임펄스)과 CNN 계열(`EfficientAT mn40_as_ext`, 국소 스펙트로그램 텍스처) 임베딩을 각각 `LayerNorm + GELU` 투영한 뒤 입력별 **소프트맥스 게이트 가중합 + 잔차 블록**으로 결합합니다.
- **성과 비교**:
  - 1세대(`mn10_ft + clap_ft`, [`head_gpu_ensemble.py`](../HaloOverlay/analyzer/halo_analyzer/models/head_gpu_ensemble.py)): `data_test2` Overall **`0.606–0.620`**, Macro-F1 `0.482–0.493`
  - 2세대(`EAT-large + mn40_ft`, [`head_strong_ensemble.py`](../HaloOverlay/analyzer/halo_analyzer/models/head_strong_ensemble.py)): `data_val` Top-1 **`0.6600`**, Macro-F1 **`0.5840`**, `data_test2` (`binaural/pan/sadie`) Overall **`0.6417 / 0.6375 / 0.6396`**, Macro-F1 **`0.5478–0.5542`** (+11.3 pp Macro-F1 on `data_val`).
  - 단, `head_strong_ensemble + gcc` 단독 조합은 실녹음 `collect_map` 발소리 탐지가 약해(`10/340`) **반드시 `frame_stereo_seld`와 결합한 `head_strong_hybrid_seld` 형태**로 사용하도록 권장합니다.

---

## 2. 공간 음향 · 방향(DOA) · 거리 추정(SELD) 기법

### 2.1 고전 신호처리 공간 단서: 서브밴드 `GCC-PHAT`, Woodworth ITD, ILD, VBAP 에너지 벡터
- **참고 문헌**: Knapp & Carter (1976, *Generalized Correlation Method for Estimation of Time Delay*, IEEE TASSP) · Pulkki (1997, *Virtual Sound Source Positioning Using Vector Base Amplitude Panning*, JAES) · Armstrong et al. (2018, *SADIE II HRTF Database*)
- **2ch 스테레오 ([`gcc_phat.py`](../HaloOverlay/analyzer/halo_analyzer/models/gcc_phat.py))**:
  - 200 Hz–4 kHz를 **12개 로그 서브밴드**로 분할해 **GCC-PHAT(Phase Transform)** 교차상관을 계산하고(포물선 서브샘플 보간), **Woodworth 구형 머리 모델** \(\tau(\theta) = \frac{a}{c}(\theta + \sin\theta)\) (`a = 0.0875 m`, `c = 343 m/s`)로 측면 방위각 \([-90^\circ, +90^\circ]\)을 역산합니다.
  - 게임 엔진의 **진폭 패닝(Amplitude Panning)** 음원은 ITD가 0 샘플(`|ITD| < 1.5/sr`)에 걸리므로 `pan_lateral_deg()`(Constant-Power Pan Law 역변환)으로 전환하고, 잔향으로 PHAT 피크가 낮을 때는 `> 2 kHz` ILD 폴백과 `±20°` NMS를 수행합니다.
  - **2ch 스테레오 한계**: 전방과 후방이 동일한 양이 ITD/ILD를 가지므로 물리적으로 **앞뒤 구분 불가(`fb = 0.0`)**이며 오버레이에 앞뒤 거울 마커 2개를 함께 표시합니다.
- **5.1 / 7.1 서라운드 ([`surround.py`](../HaloOverlay/analyzer/halo_analyzer/surround.py))**:
  - Windows 7.1 스피커 배치 `LAYOUT_71` (`FL -30°, FR +30°, FC 0°, BL -150°, BR +150°, SL -90°, SR +90°`, LFE 제외)의 24개 로그 대역별 에너지와 스피커 단위벡터 \((\cos\theta_s, \sin\theta_s)\)를 합산해 **360° 방향 에너지 히스토그램** 피크(`±15°` NMS, `0.25 s` 온셋 슬라이스)를 구합니다. `fb = 1.0`으로 전후방 혼동이 0%입니다.

### 2.2 스테레오/서라운드 SELD: ACCDOA, 3D 거리 추정, NGCC-PHAT 공간 특징, FDY-Conv
- **핵심 논문**:
  - Shimada et al., *ACCDOA: Activity-Coupled Cartesian Direction of Arrival* (ICASSP 2021, [06_ACCDOA_2010.10307.pdf](./papers/06_ACCDOA_2010.10307.pdf)) & *Multi-ACCDOA* (ICASSP 2022, [07_MultiACCDOA_2110.07124.pdf](./papers/07_MultiACCDOA_2110.07124.pdf))
  - Krause et al., *Sound Event Detection and Localization with Distance Estimation* (EUSIPCO 2024, [08_DistanceSELD_2403.11827.pdf](./papers/08_DistanceSELD_2403.11827.pdf))
  - Shimada et al., *Stereo SELD with Onscreen/Offscreen Classification (DCASE 2025 Task 3)* ([09_DCASE2025_StereoSELD_2507.12042.pdf](./papers/09_DCASE2025_StereoSELD_2507.12042.pdf))
  - Hu et al., *PSELDNets* (2024, [10_PSELDNets_2411.06399.pdf](./papers/10_PSELDNets_2411.06399.pdf))
  - Nam et al., *Frequency Dynamic Convolution (FDY-Conv)* (Interspeech 2022, [11_FDYConv_2203.15296.pdf](./papers/11_FDYConv_2203.15296.pdf))
  - Berg et al., *NGCC-PHAT* (Interspeech 2022, [12_NGCC_PHAT_2208.04654.pdf](./papers/12_NGCC_PHAT_2208.04654.pdf)) & *Multi-Target NGCC-PHAT* (2024, [13_MultiTarget_NGCC_2408.17166.pdf](./papers/13_MultiTarget_NGCC_2408.17166.pdf))
- **구현 기법**:
  1. **주파수 적응형 합성곱 (`FDYConv2d`)**: 시간축과 달리 **주파수축은 평행 이동 불변성이 성립하지 않으므로**, 4개 기저 커널을 주파수 프로파일별 소프트맥스 어텐션으로 조합해 비정상(non-stationary) 충격음/경보음 특징 손실을 막습니다.
  2. **6ch 스테레오 공간-음향 특징 (`StereoSpatialExtractor`, `frame_stereo_seld.py`)**: 1.0초 32 kHz STFT(100 프레임 × 64 mel)에서 `[Mid log-mel, Side log-mel, M-S Intensity Vector Real, M-S IV Imag, ILD, 3-프레임 평활 MSC(Magnitude-Squared Coherence)]` 6채널을 추출합니다. MSC는 직접음 대 잔향비(Direct-to-Reverb Ratio) 단서로 거리(`dist_m`) 추정 accuracy를 크게 높여줍니다(`collect_map` `dist_bin_acc`: 기존 `0.348–0.401` → **`0.671`**).
  3. **Zero-Target SAD & 단일 게이트 원칙**: DCASE 2026 Task 4 규격에 따라 배경음 전용(Zero-Target) 구간을 분리하는 프레임 단위 **Sound Activity Detection(SAD)** 헤드를 두되, **추론 시 `sed_p * sad_p` 이중 곱셈을 절대 금지**하고 `sad_max >= sad_threshold(0.25)`이면 무감쇠 점수를 내보내는 단일 게이트만 사용해 실녹음 리콜 붕괴를 해결했습니다.
  4. **50 ms 프레임 SELD v1 → v2 (`frame_stereo_seld_v2.py`)**:
     - `v1`(`mn10` 백본) vs `v2`(`Frozen-BN mn40_as_ext` + 중간층 320ch 풀링 + 2층 BiGRU + 2층 Fused-SDPA `_MHSABlock`):
     - 단독 성능: `data_val` `0.4492 → 0.4975 (+4.83 pp)`, `test2_binaural` `0.4594 → 0.4990` (다중음원 `0.4781 → 0.5688`), CUDAGraph `k=1` **`3.97 ms`**.
     - 하이브리드 결합(`head_strong_hybrid_seld`): 이미 `mn40`을 쓰는 `head_strong_ensemble`과 특징 중복을 피하기 위해 `seld_version="auto"`에서는 다양성·단일방위각(`11.33°` vs `15.75°`)이 앞선 `v1`을 기본 결합해 `test2_binaural` **`0.6427` / mF1 `0.5535`** 달성.
  5. **7.1/5.1 네이티브 SELD (`frame_surround71_seld.py`) vs 물리+AI 하이브리드 (`head_surround71_hybrid.py`)**:
     - 순수 7.1 신경망 `frame_surround71_seld`는 10ch 공간 특징(7개 방향 스피커 mel + 정규화 에너지 벡터 \(E_x, E_y\) + 방향 집중도) + 360° `accdoa_360 (cos, sin, log_dist)`를 예측합니다. 그러나 순수 합성 2시간 학습만으로는 `data71`에서 `0.5067` (multi-az `52.40°`)에 그쳐 물리 피크(`10.29°`)를 이기지 못했습니다.
     - **해법 (`head_surround71_hybrid`)**: 물리적 `surround_peaks + separate_surround_tf`로 360° 방향 분리·피크를 잡고, 그 빔에 `head_strong_ensemble` 분류 + `frame_surround71_seld`의 SAD·거리(m)를 결합한 결과 `data71`에서 **Overall `0.7133` (+4.16 pp vs 휴리스틱 `0.6717`), Macro-F1 `0.6170` (+4.94 pp)**로 최고 성능을 달성했습니다.
     - 또한 실제 8ch UE 녹음(`surround71/collect_train`, 30분)으로 도메인 적응한 `frame_surround71_seld_ue.pt`는 완전 분리 평가셋 `surround71/collect_test`에서 Top-1 **`0.2889 → 0.4222 (+13.33 pp)`**, **120 s 8ch UDP 리플레이 스모크 테스트**에서 1,191패킷 100% `mode="surround"`, `fb=1.0`, **Recall `0.8085`, `class_acc 0.6842`, `az_mae 11.58°`**(`22.41 ms/hop`)를 입증했습니다.

---

## 3. 음원 분리 및 표적 음원 추출(Separation / JSS / Spatial TSE)

### 3.1 STFT DSP 공간 마스킹 및 Wiener 배경 억제 (`separation.py`)
- **원리**: 추가 학습 파라미터 없이 ~1–2 ms CPU 연산만으로 2개 이상 음원 겹침을 완화합니다.
  - `separate_stereo_tf`: 각 TF 빈의 ILD 패닝 각도 벡터 유사도와 `200 Hz–2.5 kHz` 관측 IPD 코사인 유사도를 곱해 Soft TF 마스크(`floor=0.12`)를 생성하고 빔포밍 후 iSTFT 복원합니다. (`test2_binaural multi` acc **`0.7094`**)
  - `separate_surround_tf`: 7.1 스피커 에너지 벡터 방향과 목표 방위각 내적(`sharpness=3.0, floor=0.10`)으로 8ch 서라운드를 방향별 모노 스템으로 분리합니다.
  - `extract_foreground_wiener`: `OnsetGate`의 3초 롤링 중앙값 배경 스펙트럼 \(B(f)\)을 이용해 스펙트럼 차감/Wiener 이득을 적용합니다 (단일음원 과억제 부작용 방지 위해 기본 `off` 유지).

### 3.2 신경망 3-스템 분리(`SuDoRM-RF`) & Joint Separation-SED (`JSS`)
- **관련 논문**:
  - Tzinis et al., *SuDoRMRF: Efficient Networks for Universal Audio Source Separation* (MLSP 2020, [15_SuDoRM_RF_2007.06833.pdf](./papers/15_SuDoRM_RF_2007.06833.pdf))
  - Le Roux et al., *SDR – Half-baked or Well Done?* (ICASSP 2019, SI-SDR 정의, [16_SISDR_1811.02508.pdf](./papers/16_SISDR_1811.02508.pdf))
  - Kolbæk et al., *Multitalker Speech Separation with Utterance-level Permutation Invariant Training (uPIT)* (IEEE TASLP 2017, [17_uPIT_1703.06284.pdf](./papers/17_uPIT_1703.06284.pdf))
  - Wisdom et al., *Differentiable Consistency Constraints for Improved Deep Speech Enhancement* (ICASSP 2019, Mixture Consistency, [18_MixtureConsistency_1811.08521.pdf](./papers/18_MixtureConsistency_1811.08521.pdf))
  - DCASE 2025/2026 Task 4 (S5: Spatial Semantic Segmentation): Baseline ([19_DCASE_S5_Baseline_2503.22088.pdf](./papers/19_DCASE_S5_Baseline_2503.22088.pdf)), Task 4 2025 ([20_DCASE2025_Task4_S5_2506.10676.pdf](./papers/20_DCASE2025_Task4_S5_2506.10676.pdf)), Task 4 2026 ([21_DCASE2026_Task4_S5_2604.00776.pdf](./papers/21_DCASE2026_Task4_S5_2604.00776.pdf))
- **구현 (`neural_separator.py`, `jss_separator.py`)**:
  - 2채널 입력에서 K=3 스템을 추출하면서 혼합 일관성 투영 \(\hat{s}_k \leftarrow \hat{s}_k + \frac{1}{K}(x_{\text{mono}} - \sum_j \hat{s}_j)\)을 강제합니다. 단독 분리기(`neural_sep_3stem.pt`, 7.45 MB)는 **`SI-SDRi +3.85 ~ +4.91 dB` (`5.40 ms` CUDAGraph)**를 기록했으나, 독립 분류기에 그대로 넣으면 분리 아티팩트 도메인 갭으로 오탐(`absent_fps` 298→380)이 늘었습니다.
  - DCASE 2025/2026 S5 원칙을 반영해 **분리기 + 스템 활성 게이트(`act_head`) + 공유 분류기(`sed_head`)를 PIT `SI-SDR + MR-STFT + Stem SED`로 결합 학습(`--jss`)**한 결과, Stage 2 대비 오탐을 줄이고(`380 → 336`) `collect_map` 클래스 정확도를 소폭 높였으나(`23.8% → 25.0%`), 홉 지연이 2배(`21.1 → 46.8 ms`) 늘고 `test2 multi` 이득이 없어 **opt-in(`--jss`)**으로만 유지했습니다.

### 3.3 방향 조건부 표적 음원 추출 (`SpatialTSE` w/ FiLM Conditioning)
- **관련 논문**: Jenrungrot et al., *The Cone of Silence* (NeurIPS 2020, [22_ConeOfSilence_2010.06007.pdf](./papers/22_ConeOfSilence_2010.06007.pdf)) · Quan & Li, *SpatialNet* (ICASSP 2024, [23_SpatialNet_2307.16516.pdf](./papers/23_SpatialNet_2307.16516.pdf)) · Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer* (AAAI 2018, [24_FiLM_1709.07871.pdf](./papers/24_FiLM_1709.07871.pdf)) · Williamson et al., *Complex Ratio Masking for Monaural Speech Separation* (IEEE TASLP 2016)
- **구현 및 정량적 결론 (`spatial_tse.py`)**:
  - 6ch 스테레오 STFT(`[L_re, L_im, R_re, R_im, cos(IPD), sin(IPD)]`)에 목표 방위각 \((\cos\theta, \sin\theta)\)을 **FiLM** \(\text{FiLM}(h) = (1+\gamma)h + \beta\)으로 주입해 양채널 복소 마스크 `M_L * Z_L + M_R * Z_R`를 예측하는 3.07M 경량 UNet입니다(`k1=3.19 ms`, 2h 합성 검증 `SI-SDR -0.75 → +10.36 dB`).
  - **핵심 실험 결론**: 파형 복원 `SI-SDR`이 `+10.36 dB`로 높아도 **블라인드/TSE 신경망 재합성 과정에서 분류기가 기대하는 미세 고역·과도응답 특성이 변형**되기 때문에, held-out `test2_binaural multi` 분류 정확도에서는 **위상 왜곡이 적은 DSP `separate_stereo_tf`(`0.7094`)가 `SpatialTSE`(`0.5562`)를 크게 앞섰습니다**. 따라서 스테레오 겹침 마스킹의 실전 해법은 무거운 2ch 신경망 분리가 아니라 **DSP 분리 또는 7.1 입력 전환**이라는 명확한 결론을 얻었습니다.

---

## 4. 실시간 스트리밍 · 트래킹 · GPU 추론 가속

### 4.1 `OnsetGate` 한계와 End-to-End Streaming Mode (`--streaming --causal-frames 4`)
- **기존 `OnsetGate`의 병목 ([`gate.py`](../HaloOverlay/analyzer/halo_analyzer/gate.py))**:
  - 3초 배경 중앙값 대비 `9.0 dB` 에너지 상승을 기다리고 `onset_grace_s=0.5 s` 바깥의 신규 클래스 시작을 차단하기 때문에, 배경음 위에서 겹쳐 나는 약한 발소리나 연속 사건의 **리콜을 깎고(`0.304`) 지연(~650 ms)을 유발**했습니다. (`_hop_window`에 `tukey(0.25)`를 적용해 스펙트럼 누설은 개선함)
- **End-to-End 스트리밍 (`pipeline.py::_process_streaming`)**:
  - `OnsetGate`를 완전히 우회하고 매 홉(50~100 ms) 프레임 SELD 확률을 추출 → **최근 3-hop 중앙값 필터(단발 오탐 억제)** → **이중 임계값 히스테리시스(활성 시 `on_th`, 유지 시 `0.65 * on_th`로 깜빡임·분절 억제)**.
  - **`--causal-frames 4`**: 1.0초 창 전체의 `max` 대신 마지막 4프레임(200 ms)의 프레임 확률만 판독하고, `--streaming` + `emit_pending` 시 클래스 확정 전 방향 `pending=True` 마커를 즉시 방출합니다.
  - **실측 효과 (`collect_map` `fair_180s`, `head_hybrid_seld`)**:
    - `OnsetGate` (`0.1s` hop): F1 `0.3856`, Precision `0.5283`, 클래스 정확도 `0.3135 (excl_other 0.3450)`, 발소리 `35/340`
    - **`--streaming --hop 0.05`**: **F1 `0.4713 (+8.6 pp)`, Precision `0.6184 (+9.0 pp)`, 클래스 정확도 `0.3671 (excl_other 0.4173, +7.2 pp)`, 발소리 `69/340 (~2배)`**, 홉 연산 `12.23 ms`.

### 4.2 트래킹(`Tracker`), 거리 추정(`LevelDistance`) & GPU 가속 (`SDPA` + `CUDAGraph`)
- **트래킹·거리 ([`tracker.py`](../HaloOverlay/analyzer/halo_analyzer/tracker.py), [`distance.py`](../HaloOverlay/analyzer/halo_analyzer/distance.py))**: 동일 클래스·`±20°` 이내 최근접 매칭 + `grace_hops=2` ID 유지를 적용하고, 모델 `dist_m`이 없을 때는 클래스별 180초 롤링 `95th percentile` 피크 대비 상대 dB(`near <= 6 dB`, `mid <= 18 dB`)로 시스템 볼륨에 무관한 거리를 추정합니다.
- **GPU 추론 가속 ([`v4_all9_ab.json`](../HaloOverlay/training/diagnosis/v4_all9_ab.json))**:
  - Windows 환경에 `triton`이 없어 `torch.compile(backend="inductor")` 대신 **`F.scaled_dot_product_attention` + 수동 `torch.cuda.CUDAGraph` (`k=1..3`)** vs `torch.compile(backend="cudagraphs")`를 비교했습니다.
  - 수동 `CUDAGraph`가 **수치 오차 `0.0` (완전 일치)**으로 가장 빨랐습니다: `head_strong_ensemble` **`23.18 → 9.11 ms` (2.54x)**, `frame_stereo_seld_v2` **`15.30 → 3.97 ms` (3.86x)**, `spatial_tse` **`5.21 → 3.19 ms` (1.63x)**.

---

## 5. 학습 데이터 · 손실 함수 · 도메인 적응 · 무누수 검증

- **2시간/Epoch 온라인 합성 (`online_synth_2h.py`)**: `train_sfx/manifest.csv` (`split=="train"`) + `esc50_bg`만 RAM에 올려 매 epoch **7,200 × 1.0 s (2시간)** 장면을 실시간 생성(`354 scenes/s` 스테레오+3스템, `571 scenes/s` 7.1). `1~3음원 중첩` · `동일클래스 겹침` · `15% Zero-Target` · `1~34 m 거리감쇠` · `방 잔향/차폐 LPF` 및 **7.1/스테레오 좌우 반전 증강(ACS)** 적용 ([14_SELD_Augmentation_ACS_2101.02919.pdf](./papers/14_SELD_Augmentation_ACS_2101.02919.pdf), [27_SpecAugment_1904.08779.pdf](./papers/27_SpecAugment_1904.08779.pdf)).
- **불균형·분리 손실**:
  - **Asymmetric Loss (`ASL`)** ([25_ASL_2009.14119.pdf](./papers/25_ASL_2009.14119.pdf)): 16개 클래스 다중 라벨 중 음성 클래스가 압도적인 문제를 비대칭 focusing으로 해결해 발소리/수류탄 등 희소 클래스 리콜을 유지했습니다.
  - **Multi-Resolution STFT + PIT SI-SDR** ([26_ParallelWaveGAN_MRSTFT_1910.11480.pdf](./papers/26_ParallelWaveGAN_MRSTFT_1910.11480.pdf)): 스템/TSE 파형 복원 시 시간-주파수 다해상도 위상·진폭 일관성을 동시에 최적화했습니다.
- **실게임 도메인 적응 & Pseudo-Labeling (`train_domain_adapt.py`)**:
  - **Mean Teacher** ([28_MeanTeacher_1703.01780.pdf](./papers/28_MeanTeacher_1703.01780.pdf)) 및 **EMA**: 모델 가중치 지수이동평균(EMA) 안정화와 더불어, `EAT-large` Teacher가 비라벨 8ch 실제 UE 녹음(`surround71/ue_solo2`)에서 `p >= 0.80` 고신뢰 의사 라벨(`173/199`)을 채굴했습니다.
  - **엄격한 무누수 원칙**: `data71`은 `SoundTestSetup` 기반이므로 순수 합성 7.1 모델만 평가하고(`train_surround71_seld.py`에서 UE 녹음 완전 배제, 파일명 중복 **0건**), 실제 8ch UE 녹음으로 파인튜닝한 `frame_surround71_seld_ue.pt`는 별도로 분리해 held-out 8ch **`surround71/collect_test` (`N=315`)** 에서만 검증했습니다 (`top1 0.2889 → 0.4222`, +13.33 pp).

---

## 6. UE 5.8 C++ 및 Native D3D11/D2D Overlay 엔지니어링

| 계층 | 적용 기법 | 핵심 구현 및 검증 효과 |
|---|---|---|
| **UE 5.8 C++ 오디오/UI** (`Game/Source/SoundCompass/`) | 오디오 스레드/게임 스레드 분리 & **30 Hz 위젯 스로틀링** | `USoundHaloWidget`, `SoundVisualizationSubsystem`에서 매 프레임 과부하 방지 및 `FSender::~FSender()` 안전 해제 |
| **UE Raycast Occlusion** | 경로 차단 조기 프루닝 & **음량 35% + LPF 1,500 Hz (0.15 s 보간)** | `GetSourceFrames` 레이캐스트 최적화로 CPU 부하 절감 (`UE 5.8.3 Editor` 빌드·`47+32` 단위 테스트 0 경고 통과) |
| **Native D3D11/D2D Overlay** (`HaloOverlay/overlay/`) | **DXGI Waitable Swap Chain** (`DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT`) + **D2D 정적 링 지오메트리 & `IDWriteTextLayout` 캐시** | 입력/렌더 지연 최소화, 다중 모니터 DPI 변경(`WM_DPICHANGED`/`MonitorRect(0)`) 및 D3D11/D2D Device-Lost 자동 복구 (`ctest 6/6, 49 subtests` 통과) |

---

## 7. 다운로드 논문 전체 카탈로그 (28편 PDF + 4편 표준 문헌)

### A. 로컬 다운로드 완료 arXiv 논문 (28편 · 총 58.58 MB, [`Docs/papers/`](./papers/))

| # | 파일 (클릭하여 열기) | 논문 제목 & 저자/학회 | arXiv ID | SoundCompass 적용 지점 |
|---:|---|---|---:|---|
| 1 | [01_EAT_2401.03497.pdf](./papers/01_EAT_2401.03497.pdf) | *EAT: Self-Supervised Pre-Training with Efficient Audio Transformer* (Chen et al., IJCAI 2024) | `2401.03497` | 최강 스테레오 백본 (`EAT-large 309M`, `eat_backbone.py`, `head_strong_ensemble.py`) |
| 2 | [02_EfficientAT_2211.04772.pdf](./papers/02_EfficientAT_2211.04772.pdf) | *Efficient Large-Scale Audio Tagging via MobileNets and Knowledge Distillation* (Schmid et al., ICASSP 2023) | `2211.04772` | `mn10_as` 기본기·`mn40_as_ext (68M)` 백본 · Frozen-BN 파인튜닝 |
| 3 | [03_CLAP_2211.06687.pdf](./papers/03_CLAP_2211.06687.pdf) | *Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion...* (Wu et al., ICASSP 2023) | `2211.06687` | `larger_clap_general` 대조학습 오디오 인코더 (`head_gpu_ensemble.py`) |
| 4 | [04_HTSAT_2202.00874.pdf](./papers/04_HTSAT_2202.00874.pdf) | *HTS-AT: A Hierarchical Token-Semantic Audio Transformer for Sound Classification and Detection* (Chen et al., ICASSP 2022) | `2202.00874` | CLAP 내부 Swin-like 계층형 스펙트로그램 트랜스포머 구조 |
| 5 | [05_LoRA_2106.09685.pdf](./papers/05_LoRA_2106.09685.pdf) | *LoRA: Low-Rank Adaptation of Large Language Models* (Hu et al., ICLR 2022) | `2106.09685` | `EAT-large` Attention `qkv`/`proj` 저랭크 적응(`r=16, α=32`) |
| 6 | [06_ACCDOA_2010.10307.pdf](./papers/06_ACCDOA_2010.10307.pdf) | *ACCDOA: Activity-Coupled Cartesian Direction of Arrival Representation for SELD* (Shimada et al., ICASSP 2021) | `2010.10307` | SED와 방위각 벡터를 결합한 단일 출력 표현 설계 기초 |
| 7 | [07_MultiACCDOA_2110.07124.pdf](./papers/07_MultiACCDOA_2110.07124.pdf) | *Multi-ACCDOA: Localizing and Detecting Overlapping Sounds from the Same Class with ADPIT* (Shimada et al., ICASSP 2022) | `2110.07124` | 클래스별 공간 좌표 & 동일 클래스 동시 발생 처리 원리 |
| 8 | [08_DistanceSELD_2403.11827.pdf](./papers/08_DistanceSELD_2403.11827.pdf) | *Sound Event Detection and Localization with Distance Estimation* (Krause et al., EUSIPCO 2024) | `2403.11827` | 3D SELD 방위각+미터 거리(`dist_m`) 공동 회귀 헤드 |
| 9 | [09_DCASE2025_StereoSELD_2507.12042.pdf](./papers/09_DCASE2025_StereoSELD_2507.12042.pdf) | *Stereo Sound Event Localization and Detection with Onscreen/Offscreen Classification* (Shimada et al., DCASE 2025) | `2507.12042` | 2ch 스테레오 SELD(`frame_stereo_seld v1/v2`) 정식화 근거 |
| 10 | [10_PSELDNets_2411.06399.pdf](./papers/10_PSELDNets_2411.06399.pdf) | *PSELDNets: Pre-trained Neural Networks on a Large-scale Synthetic Dataset for SELD* (Hu et al., 2024) | `2411.06399` | 대규모 합성 공간음향 사전학습 및 `OnlineSynth2H` 2시간 온라인 합성 설계 |
| 11 | [11_FDYConv_2203.15296.pdf](./papers/11_FDYConv_2203.15296.pdf) | *Frequency Dynamic Convolution: Frequency-Adaptive Pattern Recognition for SED* (Nam et al., Interspeech 2022) | `2203.15296` | `FDYConv2d`: 주파수 대역 적응형 공간/음향 인코더 |
| 12 | [12_NGCC_PHAT_2208.04654.pdf](./papers/12_NGCC_PHAT_2208.04654.pdf) | *Extending GCC-PHAT using Shift Equivariant Neural Networks* (Berg et al., Interspeech 2022) | `2208.04654` | 잔향/소음 환경 신경 시간차 단서 이론 (`gcc_phat.py` 개선 근거) |
| 13 | [13_MultiTarget_NGCC_2408.17166.pdf](./papers/13_MultiTarget_NGCC_2408.17166.pdf) | *Learning Multi-Target TDOA Features for Sound Event Localization and Detection* (Berg et al., 2024) | `2408.17166` | 다중 음원 TDOA·서브밴드 피크 추출 원리 |
| 14 | [14_SELD_Augmentation_ACS_2101.02919.pdf](./papers/14_SELD_Augmentation_ACS_2101.02919.pdf) | *A Study on Data Augmentation Methods for Sound Event Localization and Detection* (Wang et al., ICASSP 2021) | `2101.02919` | 스테레오/7.1 좌우 대칭 회전 증강(Audio Channel Swapping, ACS) |
| 15 | [15_SuDoRM_RF_2007.06833.pdf](./papers/15_SuDoRM_RF_2007.06833.pdf) | *SuDoRMRF: Efficient Networks for Universal Audio Source Separation* (Tzinis et al., MLSP 2020) | `2007.06833` | `SuDoRMRF3Stem` 3-스템 실시간 32 kHz 음원 분리기 (`neural_separator.py`) |
| 16 | [16_SISDR_1811.02508.pdf](./papers/16_SISDR_1811.02508.pdf) | *SDR – Half-baked or Well Done?* (Le Roux et al., ICASSP 2019) | `1811.02508` | 스케일 불변 음원 분리 손실·지표 SI-SDR 정의 |
| 17 | [17_uPIT_1703.06284.pdf](./papers/17_uPIT_1703.06284.pdf) | *Multitalker Speech Separation with Utterance-level Permutation Invariant Training* (Kolbæk et al., TASLP 2017) | `1703.06284` | 발화/창 단위 순열 불변 학습(PIT)으로 블라인드 3스템 매칭 |
| 18 | [18_MixtureConsistency_1811.08521.pdf](./papers/18_MixtureConsistency_1811.08521.pdf) | *Differentiable Consistency Constraints for Improved Deep Speech Enhancement* (Wisdom et al., ICASSP 2019) | `1811.08521` | 분리 스템 합이 원 신호와 같도록 보장하는 Mixture Consistency 투영층 |
| 19 | [19_DCASE_S5_Baseline_2503.22088.pdf](./papers/19_DCASE_S5_Baseline_2503.22088.pdf) | *Baseline Systems and Evaluation Metrics for Spatial Semantic Segmentation of Sound Scenes* (2025) | `2503.22088` | Spatial Semantic Segmentation(S5) 공동 분리-분류 베이스라인 규격 |
| 20 | [20_DCASE2025_Task4_S5_2506.10676.pdf](./papers/20_DCASE2025_Task4_S5_2506.10676.pdf) | *Description and Discussion on DCASE 2025 Challenge Task 4: Spatial Semantic Segmentation* (2025) | `2506.10676` | 분리 후 분류 도메인 갭 완화 및 S5 평가 설계 |
| 21 | [21_DCASE2026_Task4_S5_2604.00776.pdf](./papers/21_DCASE2026_Task4_S5_2604.00776.pdf) | *Description and Discussion on DCASE 2026 Challenge Task 4: Spatial Semantic Segmentation* (2026) | `2604.00776` | Zero-Target 배경 구간 억제(SAD) + 동일 클래스 겹침 처리 근거 (`JSS`) |
| 22 | [22_ConeOfSilence_2010.06007.pdf](./papers/22_ConeOfSilence_2010.06007.pdf) | *The Cone of Silence: Speech Separation by Localization* (Jenrungrot et al., NeurIPS 2020) | `2010.06007` | 방위각 조건부 표적 음원 추출(`SpatialTSE`) 영감 |
| 23 | [23_SpatialNet_2307.16516.pdf](./papers/23_SpatialNet_2307.16516.pdf) | *SpatialNet: Extensively Learning Spatial Information for Multichannel Joint Separation...* (Quan & Li, ICASSP 2024) | `2307.16516` | 복소 STFT 좁은밴드/교차밴드 공간 특징 설계 참조 |
| 24 | [24_FiLM_1709.07871.pdf](./papers/24_FiLM_1709.07871.pdf) | *FiLM: Visual Reasoning with a General Conditioning Layer* (Perez et al., AAAI 2018) | `1709.07871` | `SpatialTSEUNet`에 목표 방위각 `(cos, sin)`을 주입하는 `_FiLMResBlock` |
| 25 | [25_ASL_2009.14119.pdf](./papers/25_ASL_2009.14119.pdf) | *Asymmetric Loss For Multi-Label Classification* (Ridnik et al., ICCV 2021) | `2009.14119` | 16클래스 다중 라벨 불균형 완화 비대칭 손실 |
| 26 | [26_ParallelWaveGAN_MRSTFT_1910.11480.pdf](./papers/26_ParallelWaveGAN_MRSTFT_1910.11480.pdf) | *Parallel WaveGAN: A Fast Waveform Generation Model...* (Yamamoto et al., ICASSP 2020) | `1910.11480` | Multi-Resolution STFT 음향 스펙트럼/위상 보조 손실 |
| 27 | [27_SpecAugment_1904.08779.pdf](./papers/27_SpecAugment_1904.08779.pdf) | *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition* (Park et al., Interspeech 2019) | `1904.08779` | 시간/주파수 마스킹을 통한 백본 강건성 증강 |
| 28 | [28_MeanTeacher_1703.01780.pdf](./papers/28_MeanTeacher_1703.01780.pdf) | *Mean teachers are better role models: Weight-averaged consistency targets...* (Tarvainen & Valpola, NeurIPS 2017) | `1703.01780` | EMA 가중치 안정화 및 `EAT-large` Teacher → Student `ue_solo2` 의사라벨 학습 |

### B. 비-arXiv 고전·표준 문헌 (4편)
1. **GCC-PHAT**: C. H. Knapp and G. C. Carter, *"The generalized correlation method for estimation of time delay,"* *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 24, no. 4, pp. 320–327, 1976.
2. **VBAP (7.1 벡터 패닝/측정)**: V. Pulkki, *"Virtual sound source positioning using vector base amplitude panning,"* *J. Audio Eng. Soc.*, vol. 45, no. 6, pp. 456–466, 1997.
3. **Complex Ratio Mask (CRM)**: D. S. Williamson, Y. Wang, and D. Wang, *"Complex ratio masking for monaural speech separation,"* *IEEE/ACM Trans. Audio, Speech, Language Process.*, vol. 24, no. 3, pp. 483–492, 2016.
4. **SADIE II HRTF 평가셋**: C. Armstrong, L. Thresh, D. Murphy, and G. Kearney, *"A perceptual evaluation of individual and non-individual HRTFs: A case study of the SADIE II database,"* *Applied Sciences*, vol. 8, no. 11, 2029, 2018.

---

## 8. 실전 사용 권장 구성 요약

- **7.1 서라운드 출력 환경 (최고 성능 · 전후방 혼동 0%)**:
  ```powershell
  .\HaloOverlay\analyzer\.venv\Scripts\python.exe -m halo_analyzer --input loopback --classifier head_surround71_hybrid --spatial head_surround71_hybrid --streaming --causal-frames 4 --hop 0.05
  ```
- **2채널 스테레오 출력 환경**:
  ```powershell
  .\HaloOverlay\analyzer\.venv\Scripts\python.exe -m halo_analyzer --input loopback --classifier head_strong_hybrid_seld --spatial head_strong_hybrid_seld --streaming --causal-frames 4 --hop 0.05
  ```
- **로컬 전용 대형 체크포인트 유무**: 저장소에는 `< 15 MB` 가중치([`HaloOverlay/analyzer/halo_analyzer/models/weights/`](../HaloOverlay/analyzer/halo_analyzer/models/weights/))만 포함되며, `HaloOverlay/training/weights/`의 대용량 체크포인트(`eat_strong_ft.pt`, `efficientat_mn40_ft.pt`, `frame_stereo_seld*.pt`, `frame_surround71_seld*.pt`, `jss_sep_sed.pt`, `spatial_tse.pt`)가 없는 클린 체크아웃에서는 추적 가중치 및 DSP/물리 폴백 모드로 안전하게 동작합니다.

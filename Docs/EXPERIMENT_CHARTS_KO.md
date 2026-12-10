# SoundCompass 전체 실험 데이터 시각화 갤러리 (12종)

> `HaloOverlay/training/diagnosis/`에 축적된 모든 벤치마크 JSON·CSV 결과(`gpu_*.json`, `seld_2026_ab_v2.json`, `neural_sep_ab.json`, `v3_comprehensive_ab.json`, `v4_all9_ab.json`, `h1~h7/latency *.csv`)를 기반으로 생성한 종합 그래프 모음입니다.
> 재생성 스크립트: [`HaloOverlay/training/diagnosis/plot_all_experiments.py`](../HaloOverlay/training/diagnosis/plot_all_experiments.py)

---

## 1. 모델 세대별 성능 진화 (`data_test2` 3종)
![모델 세대별 성능 진화](./charts/01_model_evolution_test2.png)
- 초기 `EfficientAT mn10_game` (`50.5%` / Macro-F1 `42.1%`)에서 시작해 `CLAP FT` (`59.6%`) → `GPU Ensemble` (`61.4%`) → v4 **`head_strong_hybrid_seld` (`64.3%` / Macro-F1 `55.4%`)**까지 **정확도 +13.8 pp, Macro-F1 +13.3 pp** 성장했습니다.

## 2. 속도 · 정확도 · VRAM 파레토 프론티어
![속도 정확도 VRAM 파레토 프론티어](./charts/02_pareto_accuracy_latency_vram.png)
- 수동 CUDA Graph 가속을 적용한 `Strong Hybrid (v4)`(`12.45 ms`, `1,525 MB`)와 `Hybrid SELD (v3)`(`11.13 ms`, `837 MB`), 초경량 `Frame SELD v2`(`3.97 ms`, `309 MB`) 모두 실시간 **15 ms 목표 선 안쪽**에서 최고 파레토 전선을 형성합니다.

## 3. 공간 음향(방위각·거리) 및 Zero-Target 오탐 억제
![공간 음향 및 Zero-Target 오탐 억제](./charts/03_spatial_az_dist_ztfpr.png)
- 기존 `GCC-PHAT` 대비 **단일 방위각 MAE `18.5° → 11.3°`**, **다중 방위각 `50.5° → 34.5°`**로 정밀해졌고, `level`-only에서 불가능했던 **1–34 m 거리 추정(`6.21 m` MAE)**과 **Zero-Target 오탐률 `73.2% → 8.9%` (-64.3 pp)** 억제를 달성했습니다.

## 4. 실제 UE 녹음(`collect_map 180s`) 스트리밍 모드 개선 효과
![collect_map 스트리밍 A/B](./charts/04_collect_map_streaming_ab.png)
- `OnsetGate`를 우회하고 3-hop 메디안 + `0.65` 히스테리시스를 적용한 `--streaming --hop 0.05`에서 `Hybrid SELD` F1 **`0.386 → 0.471 (+8.6 pp)`**, 매칭 클래스 정확도(`excl_other`) **`34.5% → 41.7%`**, `Footstep` 탐지 **`35 → 69/340` (~2배)**로 개선되었습니다.

## 5. 7.1 서라운드 8채널 벤치마크 (`data71`, `collect_test`, UDP 스모크)
![7.1 서라운드 벤치마크](./charts/05_surround71_benchmark.png)
- 순수 합성 7.1 SELD(`0.507`)보다 물리 피크(`surround_peaks`) + `head_strong_ensemble` + 7.1 SELD 거리를 결합한 **`head_surround71_hybrid`가 무누수 `data71`에서 `0.713` (Macro-F1 `0.617`)**로 압도했고, 실제 8ch UE 녹음 `collect_test`에서는 UE 도메인 적응(`frame_surround71_seld_ue.pt`)으로 `28.9% → 42.2%`, **120초 UDP 리플레이에서 `Recall 80.8%`, `Class Acc 68.4%`, 360° `az_mae 11.58°`, 전후 혼동 `0%`**를 입증했습니다.

## 6. 음원 분리 기법 비교 (파형 `SI-SDR` vs 실제 분류 정확도 · 지연)
![음원 분리 기법 비교](./charts/06_separation_jss_tse_ab.png)
- `SuDoRM-RF`(`+3.85~+4.91 dB`)와 `SpatialTSE`(`-0.75 → +10.36 dB`) 모두 파형 복원 점수는 크게 오르지만, 재합성 아티팩트로 인해 다운스트림 `test2 multi` 분류는 경량 **DSP `separate_stereo_tf`(`70.9%`)**가 `SpatialTSE`(`55.6%`)를 압도했고 `--jss`도 `46.8 ms`로 2배 느려져, **2ch 신경망 분리 대신 7.1 입력 전환이 정답**임을 보여줍니다.

## 7. GPU 추론 가속 (Eager vs `torch.compile` vs 수동 `CUDAGraph`)
![GPU 추론 가속](./charts/07_gpu_acceleration_cudagraph.png)
- Windows Triton 부재 환경에서 Fused SDPA + 수동 `CUDAGraph`를 적용해 **수치 오차 `0.0`**을 유지하면서 `head_strong_ensemble` **`23.18 → 9.11 ms` (2.55x)**, `frame_stereo_seld_v2` **`15.30 → 3.97 ms` (3.86x)**, `SpatialTSE` **`5.21 → 3.19 ms` (1.63x)** 가속을 달성했습니다.

## 8. 클래스별 세부 성능 히트맵 & 실제 UE 단일 클립(`collect_test`)
![클래스별 세부 성능](./charts/08_per_class_heatmap_and_collect.png)
- `Alarm`/`Dog`/`Gunshot`/`Voice`/`Hiss`는 80~100%로 안정적인 반면, 250 ms 이하 짧은 충격음(`MetalHit`, `Whoosh`, `Door`)이 UE 클립에서 가장 어려운 클래스로 확인됩니다.

## 9. 16×16 혼동 행렬 (`h1_confusion_test2`)
![16x16 혼동 행렬](./charts/09_confusion_matrix_test2.png)
- 대부분의 오분류가 물리적으로 스펙트럼이 유사한 `Door ↔ Impact`, `MetalHit ↔ GlassBreak/Alarm`, `Reload ↔ Vehicle/MetalHit` 쌍에 집중됨을 확인할 수 있습니다.

## 10. 학습 수렴 곡선 (`h2_curves`) 및 창 길이 · 음향 조건 민감도 (`h3`, `latency`)
![학습 곡선 및 창 길이](./charts/10_training_curves_and_chunk_length.png)
- `MLP` 헤드가 초기 최고점을 찍은 뒤 과적합으로 하락하는 경향(조기 종료/EMA 필요)과, 벽 차폐(`occluded`) 및 `0.25 s` 초단창에서 정확도가 급감하는 음향 민감도를 보여줍니다.

## 11. 공간 음향 물리 한계 진단 (`h4_azimuth`, `h5_h6_frontback`, `h5_distance_cues`)
![공간 음향 물리 한계 진단](./charts/11_azimuth_frontback_and_distance_cues.png)
- **(B) 핵심 증명**: `dcase2025_seld`, `EINV2`, `DSpAST`, `PSELDNets`, `SpatialAST`, `GCC-PHAT` 등 **스테레오 2채널 입력 모델은 모두 전후방 오차율이 ~46~52%(동전 던지기)**에 고정됨을 실측해, 전후방 혼동 0% 해결에는 **7.1 서라운드 입력**이 필수임을 증명했습니다.

## 12. v4 세부 절제(`Ablation`): Causal 프레임 수 스윕 & SELD `v1` vs `v2`
![Causal 스윕 및 SELD v1 vs v2](./charts/12_causal_frames_and_seld_v1_v2.png)
- `causal_frames=4 (200 ms)`에서 `collect_map` 클래스 정확도(`27.5% → 29.4%`)·Precision(`68.7%`)이 개선됐고, `SELD v2`는 단독 성능을 크게 끌어올렸으나(`+4.0~4.8 pp`) `head_strong_hybrid_seld` 결합 시에는 `mn10` 기반 `v1`과의 앙상블 다양성이 더 우수함을 확인했습니다.

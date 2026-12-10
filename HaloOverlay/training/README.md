# 모델 학습·평가 (`HaloOverlay/training`)

게임 출력 오디오에서 소리 종류, 방위, 거리를 추정하는 모델을 같은 합성 데이터로 비교하고 학습하는 코드입니다. 분석기(`HaloOverlay/analyzer`)가 쓰는 모델은 모두 이 폴더의 스크립트로 만들었습니다. 후보 모델 조사는 `Docs/EXTERNAL_AUDIO_MODEL_SURVEY_KO.md`에 있습니다.

스크립트는 이 폴더를 작업 폴더로 써서 데이터를 읽고 결과를 씁니다. 저장소에는 코드와 결과 종합표(`results*/COMPARISON*.md`, `diagnosis/*.json`)만 들어 있고, 아래 항목은 용량 때문에 넣지 않았습니다(`.gitignore` 참고).

| 폴더 | 내용 | 크기 |
|---|---|---|
| `SoundTestSetup/` | 평가용 원본 효과음(CC0)과 출처 기록 | 약 0.9 GB |
| `train_sfx/`, `data_train/`, `data_val/`, `data*/` | 학습용 효과음과 생성한 합성 장면 | 약 19 GB |
| `real_game/` | 실제 게임 녹음(평가 전용) | 약 1 GB |
| `weights/`, `hf-cache/` | 학습한 체크포인트와 사전학습 모델 캐시 | 약 9 GB |
| `repos/` | 비교한 외부 모델 저장소 클론 | 약 0.4 GB |

분석기는 `weights/`에 대용량 체크포인트가 있으면 그것을 쓰고, 없으면 저장소에 들어 있는 작은 가중치로 자동 전환합니다.

## 실행

```powershell
cd HaloOverlay\training
.venv\Scripts\python gen_scenes.py --n 600 --seed 1234      # data\scenes\*.wav + data\labels.csv (약 20초)
.venv\Scripts\python evaluate.py gcc_phat                   # results\gcc_phat\summary.md
.venv\Scripts\python selftest.py                            # 지표와 기준선 검증
.venv\Scripts\python play.py 17                             # 장면 17 재생(헤드폰)
```

모델 어댑터는 `repos/`(각 모델의 git clone)와 `weights/`(체크포인트)가 있어야 돕니다. 전체 평가 순서는 `run.sh`, `run_v2.sh`, `run_v3.sh`에 있고, 장치는 `evaluate.py <어댑터> --device cuda|cpu`로 고릅니다. YAMNet은 TensorFlow 환경이 따로 필요하며 `run.sh`에서 환경 변수 `PY_TF`로 지정합니다.

venv를 새로 만들 때는 `py -3.12 -m venv .venv` 후 `.venv\Scripts\python -m pip install -r requirements.txt`를 실행합니다. 장면 렌더링에는 Steam Audio(HRTF 바이노럴) 렌더러가 필요하며, 경로는 환경 변수 `STEAM_AUDIO_SKILL`로 지정합니다. UE 수집 스크립트(`diagnosis/surround71/scripts/collect.sh`)는 언리얼 에디터 경로를 환경 변수 `UE_EDITOR`로 받습니다.

## 구성

| 파일 | 역할 |
|---|---|
| `gen_scenes.py` | 합성 장면 생성기. 장면마다 `(seed, index)` 시드를 써서 개별 재생성과 병렬 생성 결과가 같습니다 |
| `evaluate.py` | 평가 하네스. `adapters/<이름>.py`의 `Adapter.predict(audio, sr)`를 장면마다 호출합니다 |
| `adapters/gcc_phat.py` | 비ML 기준선. 방위는 GCC-PHAT ITD, 위상이 같은(ITD 0) 입력은 정출력 팬 법칙 역산, 피크가 약하면 ILD로 냅니다. 거리는 청크 음량을 `data_val`에서 맞춘 역거리 직선(`diagnosis/fit_level_distance.py`)으로 냅니다 |
| `adapters/efficientat_*.py`, `panns_*.py`, `ast.py`, `eat.py`, `yamnet.py` | AudioSet 분류 모델. 527개 라벨을 `_common.AUDIOSET_MAP`으로 14개 클래스에 묶습니다. 1초 청크를 10초로 0 패딩합니다(짧은 입력에서 EfficientAT 출력이 무너짐) |
| `adapters/clap_*.py` | CLAP zero-shot. `_common.PROMPTS`의 문장과 오디오 임베딩의 유사도로 고릅니다 |
| `adapters/dcase2025_seld.py`, `spatial_ast.py`, `dspast.py` | 공간 모델(방위, 거리, 일부 클래스). 방위 부호는 dry 장면으로 맞췄습니다 |
| `compare.py` | 모든 `results/<어댑터>_<장치>/`를 모아 `results/COMPARISON.md`를 만듭니다 |
| `play.py` | 장면 재생. loopback 캡처를 붙일 지점은 주석으로 표시했습니다 |
| `selftest.py` | 각도 함수, 매칭, GCC 부호, Steam Audio 왕복, 오라클 만점 검사 |
| `extra_sfx/` | 장전 10개와 차량 6개 추가 소리(Freesound CC0, 출처는 `credits_freesound.json`) |
| `data_test/` | `selftest.py`가 쓰는 12장면 소형 세트 |
| `collect_sfx.py`, `collect_hf.py` | 학습 클립 수집(Freesound CC0, ESC-50, FSD50K, UrbanSound8K, Epidemic, Sonniss, HF 총성)과 `train_sfx/manifest.csv` 생성. 테스트 원본 제외, 원본 녹음 단위 train/val 분할, CLAP 의심 클립과 PUBG 평가 녹음(`real_game/pubg_bgg`)과 같은 클립은 split=drop |
| `clap_flags.py` | 키워드로 고른 학습 클립을 CLAP으로 검사해 `train_sfx/clap_flags.csv`를 씁니다 |
| `data_train/`, `data_val/` | `gen_scenes.py --catalog train --seed 2001 --n 6000`, `--catalog val --seed 3001 --n 1200`로 렌더한 학습/검증 장면 |
| `train_head.py`, `adapters/head*.py` | 고정 임베딩(EfficientAT mn10, CLAP) 위 분류 헤드 학습과 평가 어댑터. 헤드는 `weights/heads/`, 임베딩 캐시는 `features/` |
| `data_test2_{binaural,sadie,pan}/`, `run_v2.sh`, `compare_v2.py` | 수정된 테스트 환경(v2). 학습과 겹치지 않는 사람 라벨 녹음 테스트 분할(`--catalog test2 --seed 4001 --n 960`)을 기본 HRTF, SADIE H12 HRTF(`hrtf/sadie_h12.sofa`), 스테레오 음량 패닝(`--layout sadie|pan`)으로 렌더. `run_v2.sh`가 헤드 재학습과 전 어댑터 평가를 하고 `compare_v2.py`가 `results_v2/COMPARISON_v2.md`를 만듭니다 |
| `run_v3.sh`, `results_v2/` | 클래스 변경 파이프라인(CLAP 재검사 → 매니페스트 → 재렌더 → `run_v2.sh`). 현재 16클래스(Throwable → Whoosh/MetalHit/Hiss, Impact 유지) 결과가 `results_v2/`, 이전 결과는 `results_v2_14cls/`(14클래스), `results_v3_17cls/`(Impact도 Thud/Scrape로 나눈 17클래스) |
| `make_pubg_labels.py`, `real_game/pubg_bgg/` | PUBG 실제 게임 총성(BGG)을 평가 형식으로 변환. `evaluate.py <어댑터> --data real_game/pubg_bgg --out results_pubg/...` |

## 데이터 규약

- 방위: 0° 정면, +90° 오른쪽, ±180° 뒤. 고도: + 위쪽. 거리 구간: near 5m 미만, mid 5~15m, far 15m 이상.
- 재현성: 라벨과 dry/atten 장면은 같은 시드면 바이트 단위로 같습니다. room/occluded 장면은 Steam Audio 반사음 레이 트레이서가 내부 난수를 써서(스레드 1개로 해도 마찬가지) 실행마다 잔향이 조금 다릅니다. 지금 `data/`가 기준 테스트셋이고, 다시 만들면 모든 평가를 다시 돌려야 합니다.
- 난이도 축: `condition`(single, bg, multi), `acoustics`(dry, atten, room, occluded), `snr_db`(inf, 20, 10, 5, 0, -5), `bg_type`(music, ambience, crowd, interferer). 장면 번호를 기준으로 축을 순환시켜 600장면이면 모든 조합이 고르게 들어갑니다.
- 원본 클립은 활성 구간 RMS -26 dBFS(1m 기준)로 맞추고 ±3 dB를 흔듭니다. 마스터 레벨은 고정이며 클리핑할 때만 줄이고 `master_gain_db`에 기록합니다.
- 배경 음악은 라이선스 문제가 없도록 절차적으로 합성한 스테레오 BGM입니다. 앰비언스는 공간화하지 않은 스테레오 베드이고, crowd는 4방향 분산 음원, interferer(착암기)는 라벨 없는 점음원입니다.
- `labels.csv`의 `side_check`는 렌더러가 ITD와 ILD 부호로 판정한 값입니다. Explosion, Fire, Impact처럼 저역 위주인 소리는 ILD가 작아 False가 많이 나오지만, 기준선 GCC-PHAT의 좌우 판정은 이 소리들도 대부분 맞습니다. 렌더 오류로 보지 않습니다.
- 5.1/7.1은 렌더러가 바이노럴 스테레오만 출력해서 만들지 않았습니다.

## 평가 규약

- 장면마다 첫 onset 50ms 전부터 `--chunk`초(기본 1.0초)를 잘라 한 번 `predict`합니다. ms/청크는 이 호출 시간이고, 처음 3회는 워밍업으로 빼고 잽니다. VRAM은 어댑터가 torch를 CUDA로 쓸 때만 `max_memory_allocated`로 잽니다.
- 예측은 dict 하나 또는 dict 리스트입니다. 같은 클래스 우선, 그다음 방위 오차가 작은 순으로 정답 이벤트와 탐욕 매칭하고, 매칭되지 않은 정답은 놓친 것으로 셉니다(`event_recall`).
- 앞뒤 혼동은 예측이 정답보다 정답의 앞뒤 거울상(180° - az)에 더 가까운 경우이며, ±90° 근처 15° 이내 정답은 제외합니다. `az_folded_mae`는 앞뒤를 접은 뒤의 오차라 스테레오 단서로 풀 수 있는 부분만 봅니다.
- `recall_cap`은 장면마다 낸 예측 수로 도달할 수 있는 재현율 상한입니다. 예측을 하나만 내는 모델은 다중 장면에서 1/n_events에 묶입니다. `class_acc`는 놓친 이벤트를 오답으로 세고, `class_acc_matched`는 매칭된 이벤트만 셉니다.
- `front_back_bal_acc`는 정답이 앞인 경우와 뒤인 경우의 반구 정확도 평균입니다. 한쪽 반구만 내는 모델은 0.5이고, 이때 `front_back_rate`는 정답 중 뒤쪽 비율과 같아집니다. 패닝 렌더에는 앞뒤 단서가 없습니다.
- PUBG 세트는 모든 이벤트가 Gunshot이라 그 정확도는 Gunshot 재현율입니다.
- 지표를 바꾼 뒤에는 `evaluate.py --rescore <결과 폴더...>`로 저장된 `per_event.csv`에서 summary를 다시 씁니다.
- 어댑터가 내지 않는 값(None)은 0점이 아니라 NaN으로 표시합니다.

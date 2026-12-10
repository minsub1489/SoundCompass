# SoundCompass 스테레오 리플레이 (2026-12-01)

김민섭이 만든 `SoundCompass_Stereo_Icon_Report.pdf`와 `SoundCompass_Experiment_Replay` ZIP의 재현 코드와 결과를 팀 저장소에 옮긴 사본입니다. 원본은 `SoundCompass ca8c484`의 SoundWave를 48 kHz PCM16으로 복원해 스테레오로 다시 섞고, 두 가지 아이콘 표시 규칙을 비교합니다.

## 폴더 내용

| 파일 | 내용 |
| --- | --- |
| `experiment.py` | 원본 실험 코드. 40개 에셋, 3개 배경, 4-fold 그룹 교차 검증, 240회 재생 |
| `results/` | `trials.csv`, `controls.csv`, `scores.csv`, `assets.csv`, `summary.json`, `icon_replay.wav` |
| `icon_replay.html` | WAV와 추론 로그를 품은 오프라인 데모. 브라우저에서 바로 열 수 있음 |
| `policy.py` | `direct` / `direction_first` 정책과 상태 기반 `ConfirmationGate`를 뽑아 둔 모듈 |
| `test_policy.py` | 정책 단위 테스트 |
| `REPLAY_README.md` | 원본 ZIP의 README |
| `AUDIO_CREDITS.md` | 원본 음원 출처 (CC0/퍼블릭 도메인) |
| `requirements.txt` | 원본 실행 환경 (numpy 2.0.2, scipy 1.13.1, scikit-learn 1.6.1) |

`input/`의 WAV 43개(약 33 MB)는 저장소를 가볍게 유지하려고 넣지 않았습니다. 다시 돌릴 때는 원본 ZIP의 `SoundCompass_stereo/input`을 `--input`으로 지정합니다. `results/`는 원본 그대로라 숫자 확인은 재실행 없이 됩니다.

## 재현

```sh
python -m pip install -r requirements.txt
python experiment.py --input <원본 ZIP>/SoundCompass_stereo/input --output <출력 폴더>
```

2026-12-05에 Windows, numpy 2.2.6 / scipy 1.15.2 / scikit-learn 1.7.1로 다시 돌려 `rows`, `class`, `controls`가 원본과 소수점까지 같게 나왔습니다. `demo`의 confidence만 마지막 자리가 달랐습니다. 원본 `summary.json`의 host는 macOS입니다.

정책 테스트는 `python -m pytest test_policy.py`로 돌립니다.

## 결과 요약

clean 80회 기준입니다.

| 정책 | 정답 | 오표시 | 미표시 |
| --- | ---: | ---: | ---: |
| direct | 54 | 26 | 0 |
| direction_first | 55 | 16 | 9 |

`26 → 16`은 맞지만, 이 감소는 중립 방향 마커가 아니라 **종류 아이콘에 붙인 `0.65 이상 2연속` 게이트**에서 나옵니다. 두 정책은 같은 추론 trace를 쓰고, 게이트만 다릅니다. clean 전이를 풀면 오표시 26건 중 5건만 정답으로 바뀌고, 5건은 미표시, 4건은 원래 정답이 미표시로 갑니다. 즉 "오표시 -10"의 절반은 고침이 아니라 숨김입니다.

4-fold를 풀면 clean 효과가 한 패밀리에 몰려 있는 것도 보입니다.

| fold | held-out 발소리 | n | direct (정답/오표시/미표시) | direction_first (정답/오표시/미표시) |
| --- | --- | ---: | ---: | ---: |
| 1 | Concrete | 24 | 15/9/0 | 13/6/5 |
| 2 | Gravel | 20 | 12/8/0 | 10/6/4 |
| 3 | Heels | 18 | 11/7/0 | 16/2/0 |
| 4 | Wood | 18 | 16/2/0 | 16/2/0 |

clean에서 오표시→정답으로 바뀐 5건이 전부 Heels이고, 원본 데모 후보 5건도 전부 Heels입니다. fold 1/2는 오표시→정답이 0건이며 오표시 3/2건과 정답 2/2건을 미표시로 바꿨습니다. fold 4는 변화가 없습니다. `26 → 16`을 전체 효과로 일반화하면 안 됩니다.

잡음에서는 이득이 없고 손해가 납니다. +5 dB에서 정답 35→32, 오표시 16→17, -5 dB에서 정답 22→18, 오표시 23→23입니다. 정답→오표시 전이가 +5에서 4건, -5에서 6건으로 오표시→정답(3건, 2건)보다 많습니다. 0.65 게이트가 잡음에서는 맞던 첫 판단을 나중에 틀린 판단으로 바꾸는 쪽으로 작동합니다.

배경은 SNR보다 종류가 더 큰 변수입니다. 대화 배경은 46회 중 39회가 목표 전에 트리거돼 사실상 측정 불가였고, 군중은 60회 중 53회 정상 검출됐습니다. 배경만 있는 대조군도 대화 46/46, 빗소리·교통 43/54, 군중 2/60에서 아이콘이 떴고, 대화는 24건이 발소리, 13건이 폭발로 분류됐습니다. 0.65 게이트는 대화를 46→46으로 하나도 못 걸렀습니다.

방향 큐는 clean에서 80/80 좌우 정답, 중앙값 15.6 ms로 가장 단단한 결과입니다. 다만 잡음 160회 중 56회는 목표 전에 트리거됐고(42회 좌우 판정 불가, 8회 반대 방향), 7회는 미검출입니다. `175/177`은 0.6초 안에 검출된 경우만의 조건부 숫자입니다.

## 가져올 것

1. **방향 우선 UI 상태**: 검출 시점에 중립 방향 마커, 종류가 확인되면 기존 종류 아이콘. `policy.py`의 `DIRECTION_FIRST`와 `ConfirmationGate`가 그 규칙입니다. 라이브 오버레이 프로토콜에는 아직 "종류 미정" 상태가 없으므로 `Event`에 `pending: bool`을 추가하거나 별도 중립 클래스를 두는 변경이 필요합니다.
2. **확인 게이트는 옵션으로**: `floor=0.65`, `streak=2`는 clean의 특정 패밀리에서만 검증됐습니다. 기본값이 아니라 precision mode나 설정값으로 두고, 팀의 기존 `default_threshold=0.4`, `class_delay_s=0.1`과 비교 실험으로 정합니다.
3. **평가 하네스와 지표**: `experiment.py`의 그룹 4-fold, SHA-256, `trials.csv`/`controls.csv` 스키마를 팀 실험 틀로 씁니다. 여기에 per-family/per-fold 표, 클러스터 신뢰구간, background-only FP rate, early trigger 후 re-arm, `first_correct_type_rate@600ms`를 추가합니다.

## 가져오지 말 것

- `26 → 16`을 전체 효과로 발표하는 것. Heels 한 패밀리 효과입니다.
- `0.65/2`를 검증된 제품 기본값으로 쓰는 것. 잡음에서는 정답이 줄어듭니다.
- 로지스틱 회귀 분류기를 기존 EfficientAT/메타데이터 분류기 대체로 쓰는 것. 전체 정답 46.25%이고 발소리/폭발 혼동이 큽니다.
- 이 실험 수치를 `Docs/MODEL_EXPERIMENTS_KO.pdf`의 EfficientAT/7.1 결과와 직접 비교하는 것. 입력과 모델이 다릅니다.

## 라이브 분석기에 붙일 때

현재 `halo_analyzer`는 `ClassGate`로 창마다 점수 문턱만 봅니다. `direction_first`를 넣으려면 다음 순서가 자연스럽습니다.

1. `protocol.Event`에 `pending` 필드를 추가하고, `Scene`/`Painter`에서 `pending`이면 중립 방향 마커를 그립니다.
2. `OnsetGate`가 열린 시점에 `pending` 이벤트를 보내 방향을 먼저 표시합니다.
3. `ConfirmationGate`가 같은 클래스를 `streak`회 연속 확인하면 `pending=False`인 종류 이벤트를 보냅니다. 같은 `id`를 유지해야 마커가 교체됩니다.
4. 배경/none 클래스나 speech/rain rejection을 먼저 넣습니다. 지금 상태로는 대화 46/46, 빗소리 43/54에서 마커가 뜹니다.
5. early trigger 후 re-arm해서 목표가 나중에 잡히면 같은 트랙을 갱신합니다.

## 출처

- 실험/보고서: 김민섭, 2026-12-01, `SoundCompass ca8c484` 기준.
- 원본 ZIP: `SoundCompass_Experiment_Replay/SoundCompass_stereo`.
- 음원: `AUDIO_CREDITS.md` 참고. 모두 CC0 1.0 또는 퍼블릭 도메인.

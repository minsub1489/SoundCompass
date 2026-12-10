# Halo Overlay 종단 측정 보고서

측정일: 2026-11-30 (Asia/Seoul)
측정 코드: 메인 체크아웃 `C:\Users\Home\Documents\Github\SoundCompass`, HEAD `2ace843` ("Analyzer: class threshold 0.4 for the game-data head")
보고서 위치: `Docs/HALO_OVERLAY_E2E_KO.md`
코드 수정 없음, 커밋·푸시 없음. 측정용 스크립트는 모두 `%TEMP%\halo_e2e\`에 두었다.

> 이 보고서의 측정은 `2ace843` 기준입니다. 이후 통합 브랜치에서 분석기 백로그 드롭·온셋 게이트·거리/8ch 보정과 오버레이 검증 보강이 적용되었습니다. 콜드 스타트 2.8초와 클래스 정확도 수치는 그대로 참고하되, 통합 코드에서 다시 측정하지는 않았습니다. 통합 결과는 `Docs/VERIFICATION.md`에 정리했습니다.

## 1. 요약

| 항목 | 측정값 | 상태 |
|---|---|---|
| 파일 입력 600장면 이벤트 recall | 597/904 = **66.0%** | 측정 |
| 같은 실행의 class accuracy (매칭된 이벤트) | **37.2%** (222/597), 전체 라벨 기준 24.6% (222/904) | 측정 |
| 같은 실행의 방위 MAE (앞뒤 접힘) | **7.59°** (중앙값 4.87°) | 측정 |
| 같은 실행의 검출 지연 (라벨 onset → 트랙) | 중앙값 **278 ms**, p90 561 ms | 측정 (알고리즘 지연) |
| UE 세션 `ue_run` recall | **10.8%** (98/904), `Other` 제외 12.2% | 측정 (HEAD가 만든 세션 아님) |
| UE 세션 class accuracy | **7.1%** (7/98), `Other` 제외 8.3% | 측정 |
| UE 세션 지연 (클래스까지 맞은 쌍) | 중앙값 **308 ms**, p90 914 ms (n=7) | 측정 |
| 28.5초 실시간 파일 입력, 웜 경로 지연 | 중앙값 **7.0 ms**, p90 **14.1 ms** | 측정 |
| 같은 실행의 최대 메시지 간격 | **120 ms** (홉 100 ms) | 측정 |
| 콜드 스타트(첫 추론) | **2.8초 정지**, 경로 지연 p90 465 ms, 최대 간격 2.92 s | 측정 |
| Analyzer 처리 시간 (28.5초 실행) | 중앙값 **13.5 ms/윈도**, p90 20.8 ms | 측정 |
| Analyzer CPU | 27.6초 중 **8.1%** (한 코어 기준) | 측정 |
| 오버레이 paint | 1.23~1.24 ms/프레임 (기존 로그, 현재 코드 재측정 아님) | 기존 기록 인용 |
| 게임 FPS 하락, 화면 정렬 | — | **미측정** (사용자 확인 필요) |

가장 중요한 결과는 두 가지다. 첫째, 파일 입력에서 이벤트를 3분의 2는 찾지만 클래스는 37%만 맞고, 같은 소리를 여러 번 재검출해 정밀도가 24.6%에 그친다. 둘째, 정상 상태 지연은 작지만(경로 7 ms, 검출 278 ms) 첫 추론에서 2.8초 정지가 발생해 그 뒤 4~6초 동안 백로그가 남는다.

## 2. 환경과 데이터

### 2.1 실행 환경

- Windows 11 10.0.26300, Python 3.12.6, torch 2.14.1+cu126, CUDA 12.6
- GPU: NVIDIA GeForce RTX 4070 Ti SUPER
- CPU: AMD Ryzen 9 9900X (UE 로그 기준)
- Analyzer 가상환경: `HaloOverlay\analyzer\.venv` (soundfile 0.14.0, numpy 2.5.5, pandas 3.1.1)
- 모델: `head_efficientat_mn10_game` (저장소 내장 head, `HaloOverlay/analyzer/halo_analyzer/models/weights/efficientat_mn10_game.pt`, SHA-256 `C6359D12…D979F`). `HaloOverlay/training/weights/heads/efficientat_mn10_game.pt`와 같은 파일이다.
- 방위: `gcc_phat` (스테레오 ITD/ILD, `fb=0.0`, 앞뒤 접힘)
- 설정 `HaloOverlay/analyzer/analyzer.json`: `rise_db=12.0`, `default_threshold=0.4`, `class_delay_s=0.1`, `near_db=8.0`, `mid_db=24.0`, `max_events=3`, `class_map={Whoosh,MetalHit,Hiss→Throwable}`

### 2.2 파일 입력 데이터

`HaloOverlay/training/data`:

- 장면 600개, 각 4.5초, 48 kHz 스테레오(HRTF 바이너럴)
- 라벨 이벤트 904개
- 라벨 클래스 16개: Alarm, Dog, Door, Explosion, Fire, Footstep, GlassBreak, Gunshot, Hiss, Impact, Item, MetalHit, Reload, Vehicle, Voice, Whoosh
- `meta.json`에는 14클래스로 적혀 있지만 실제 `labels.csv`에는 16클래스가 있다. Hiss(12), MetalHit(41), Whoosh(6)는 오버레이에서 Throwable로 매핑되므로, 클래스 정확도는 이 59개를 Throwable로 바꾼 뒤 계산했다.

### 2.3 UE 세션

- `HaloOverlay/training/diagnosis/surround71/ue_run/session.jsonl`: 2026-11-29 16:44 시작, 440초, 7.1 서라운드(`mode=surround`), UE 정답 904개, 모델 메시지 4,047개, 서로 다른 모델 이벤트 id 459개
- `.../collect_test/session.jsonl`: UE 메시지 20,630개, **모델 메시지 0개**. 모델 대 정답 비교에 쓸 수 없다.

## 3. 방법

### 3.1 파일 입력 평가 (Task 1)

기존 하네스 `HaloOverlay/training/tune_gates.py`가 있지만 HEAD에는 그대로 쓸 수 없다. 이 하네스는 윈도 전체(1초)에 대한 분류기 점수를 미리 캐시하고, 재생할 때 그 점수를 그대로 쓴다. 반면 HEAD의 `Analyzer._since_onset()`은 온셋 이후 구간을 앞으로 당겨 0으로 채운 클립을 분류기에 넣는다(`pipeline.py:45-54`). 그래서 캐시 재생은 HEAD와 다른 이벤트를 만든다.

실제로 장면 0~4를 두 방식으로 돌려 확인했다.

| 장면 | 직접 실행(HEAD) | tune_gates 캐시 재생 |
|---|---|---|
| 0 | 1개 | 1개 |
| 1 | 2개 | 4개 |
| 2 | 18개 | 19개 |

(이 확인용 직접 실행은 t를 0.1초 늦게 잡는 오차가 있어 시각은 비교하지 않고 개수만 비교했다. 본 측정 스크립트는 `end = next_emit - (m-j)·hop`으로 고쳤다.)

채점에 쓴 트랙 자체도 검증했다. `file_eval.pkl`의 장면 0~4 트랙을 같은 코드로 다시 돌린 결과와 비교했고, 트랙 수(1, 2, 18, 1, 5개)와 시각·클래스·방위가 모두 일치했다.

따라서 Task 1은 `%TEMP%\halo_e2e\eval_file.py`로 HEAD 파이프라인을 직접 돌렸다. CLI 프로세스(`python -m halo_analyzer`) 자체를 띄우지는 않았고 같은 모듈을 직접 호출했다. UDP 전송과 실시간 페이싱은 3.3에서 실제로 돌렸다. 장면마다 1.5초 무음을 앞에 붙여 온셋 게이트의 배경을 만들고, 10 ms 블록으로 `halo_analyzer.audio.Windower`(1.0초 창, 0.1초 홉)에 넣은 뒤 `Analyzer.process()`를 호출했다. 타임스탬프는 벽시계 대신 오디오 클록(창 끝 샘플/샘플레이트 − 1.5초)을 썼다. `FileSource`도 같은 `soundfile` 읽기와 10 ms 블록을 쓰므로, 파일을 미리 읽는 것 외에는 `__main__.py`의 파일 입력 경로와 같다. 장면마다 Analyzer를 새로 만들었고 모델은 한 번만 로드했다.

채점 규칙은 `HaloOverlay/tools/compare_streams.py`와 같은 형태다.

- 라벨 onset 이후 1.0초 안에 생긴, 아직 쓰지 않은 같은 장면의 새 트랙을 고른다.
- 방위 오차가 30° 이내여야 한다. `fb<0.5`(gcc_phat)이면 앞뒤 거울(180°−az)도 허용하고, 오차는 접힌 값으로 잰다.
- recall = 매칭된 라벨 / 전체 라벨
- class accuracy = 매칭된 쌍에서 예측 클래스 == 라벨 클래스(위 매핑 적용)
- precision = 매칭 / (매칭 + 같은 클래스가 아직 재생 중이 아닌 트랙). 재검출은 오탐으로 세지 않는다(`tune_gates.score()`와 같은 규칙).
- 검출 지연 = 트랙 시각 − 라벨 onset. 벽시계가 아니라 오디오 클록 기준이다.

정확한 명령:

```powershell
$PY = "C:\Users\Home\Documents\Github\SoundCompass\HaloOverlay\analyzer\.venv\Scripts\python.exe"
& $PY "$env:TEMP\halo_e2e\eval_file.py" "$env:TEMP\halo_e2e\file_eval.pkl"
& $PY "$env:TEMP\halo_e2e\score_file_eval.py" "$env:TEMP\halo_e2e\file_eval.pkl"
```

### 3.2 UE 세션 비교 (Task 2)

저장소 도구를 그대로 썼다.

```powershell
& $PY "C:\Users\Home\Documents\Github\SoundCompass\HaloOverlay\tools\compare_streams.py" `
  "C:\Users\Home\Documents\Github\SoundCompass\HaloOverlay\training\diagnosis\surround71\ue_run\session.jsonl"
```

기본값(1.0초 창, 30° 허용)이다. `Other` 제외 수치와 혼동 행렬은 `%TEMP%\halo_e2e\session_report.py`, `session_confusion.py`로 따로 계산했다.

### 3.3 28.5초 실시간 파일 입력 (Task 3)

`HaloOverlay/training/data`의 장면 0~5를 이어 붙여 1.5초 무음 + 27초 = 28.5초 스테레오 WAV를 `%TEMP%\halo_e2e\latency_clip.wav`로 만들었다(라벨 9개). `FileSource`(실시간 페이싱) → `Windower` → `Analyzer` → `encode` → `Sender` 순서로 `__main__.py`와 같게 돌리고, 로컬 UDP 수신 스레드에서 도착 시각을 쟀다.

- 경로 지연 = 메시지 수신 시각 − (시작 시각 + 창 끝 오디오 시각)
- 처리 시간 = `Analyzer.process()` + `encode` + `sendto` 구간의 벽시계 시간
- 메시지 간격 = 연속 UDP 수신 시각 차이
- 콜드 실행: CLI처럼 워밍업 없이 시작
- 웜 실행: 같은 조건에서 분류기·공간 모델을 3회 더미 추론해 첫 추론 비용을 미리 지불한 뒤 시작. 정상 상태만 분리하기 위한 측정이며, CLI 기본 동작은 콜드 쪽이다.

```powershell
& $PY "$env:TEMP\halo_e2e\latency_run.py" "$env:TEMP\halo_e2e\latency_clip.wav" "$env:TEMP\halo_e2e"
$env:WARM = "1"
& $PY "$env:TEMP\halo_e2e\latency_run.py" "$env:TEMP\halo_e2e\latency_clip.wav" "$env:TEMP\halo_e2e"
```

두 실행 모두 오디오 28.5초를 넣었고, 첫 윈도가 1.0초에 끝나므로 메시지는 27.6초 구간에 276개가 나왔다. 30초를 넘지 않았고, 실행 후 프로세스는 남기지 않았다.

경로 지연에 −6 ms가 섞이는 이유: `FileSource`는 10 ms 블록을 블록 시작 시각에 맞춰 내보내고, 창 끝은 블록 끝이다. 그래서 창 끝 오디오 시각을 기준으로 재면 최대 10 ms만큼 메시지가 먼저 도착한 것처럼 보인다. 이 보고서는 그 편향을 보정하지 않고 그대로 적었다.

### 3.4 성능 (Task 4)

`build\Release\HaloOverlay.exe --stats`는 전체 화면 투명 창을 열어 포커스를 가져갈 수 있어 실행하지 않았다. 대신 저장소에 이미 있는 `HaloOverlay/overlay/build/Release/halo_stats.log`(2026-11-25 07:10)를 인용하고, Analyzer의 윈도당 처리 시간과 CPU 점유를 직접 쟀다. `HaloOverlay.exe`의 빌드 시각은 2026-11-25 19:10:32로, 오버레이 소스 마지막 커밋 `c3b559c`(19:11:09) 직전 빌드다.

## 4. 결과

### 4.1 파일 입력 600장면 (측정)

| 지표 | 값 |
|---|---|
| 장면 / 라벨 이벤트 | 600 / 904 |
| 분석 윈도 | 30,600 (장면당 51개) |
| 새 트랙 | 3,494 |
| 매칭 | 597 |
| recall | **66.0%** (597/904) |
| precision | **24.6%** (597 / (597+1,831)) |
| F1 | 0.358 |
| class accuracy (매칭 597쌍, 라벨 매핑 적용) | **37.2%** (222/597) |
| 클래스까지 맞는 이벤트 / 전체 라벨 | **24.6%** (222/904) |
| 방위 MAE / 중앙값 | **7.59°** / 4.87° |
| 검출 지연 중앙값 / p90 / 최대 | **278 ms** / 561 ms / 992 ms |
| 윈도 처리 시간 중앙값 / p90 | 11.4 ms / 13.8 ms (최대 2.62 s, 첫 추론) |

클래스별 recall:

| 클래스 | 맞힘/전체 | 클래스 | 맞힘/전체 |
|---|---:|---|---:|
| Alarm | 36/66 | Item | 43/53 |
| Dog | 45/63 | Reload | 37/55 |
| Door | 49/60 | Throwable | 38/59 |
| Explosion | 49/69 | Vehicle | 44/68 |
| Fire | 34/70 | Voice | 36/62 |
| Footstep | 47/72 | Impact | 37/68 |
| GlassBreak | 53/70 | Gunshot | 49/69 |

혼동의 방향은 뚜렷하다. 예측 클래스 분포는 Item 80, Throwable 70, Voice 62, Gunshot 59인데, 실제 Fire는 70개 중 34개만 찾았고 그중 10개를 Explosion으로, 7개를 Impact로 분류했다. GlassBreak 70개 중 12개를 Item, 9개를 Gunshot으로 분류했다. 즉 검출은 비교적 자주 하지만, Item/Throwable 쪽으로 쏠리는 오분류가 class accuracy를 끌어내린다.

recall 66.0%는 "어떤 이벤트든 1초 안에 30° 이내에서 새로 생겼는가"이고, class accuracy 37.2%는 그중 클래스까지 맞은 비율이다. 둘을 곱하면 222/904 = 24.6%가 "클래스까지 맞는 이벤트"의 비율이다.

### 4.2 UE 세션 `ue_run` (측정, 단 HEAD 설정 아님)

`compare_streams.py` 기본값 결과(정답 onset은 도구 정의대로 "새 id의 첫 메시지"):

| 지표 | 전체 | `Other` 제외 |
|---|---:|---:|
| 정답 onset | 904 | 690 |
| 모델 고유 이벤트 | 459 | 459 |
| 매칭 | 98 | 84 |
| recall | **10.8%** | **12.2%** |
| class accuracy | **7.1%** (7/98) | **8.3%** (7/84) |
| 방위 MAE | 7.37° | — |
| 앞뒤 혼동률 | 0.000 | — |
| 지연 중앙값 / p90 | 308.3 ms / 914.2 ms (n=7) | — |

- UE 정답의 214/904(23.7%)가 `Other`다. `Other`는 UE 쪽 `SoundOverlaySender.cpp:20-22`에만 있는 클래스이고 오버레이 14클래스에는 없다. 따라서 이 세션에서 클래스까지 맞는 비율의 상한은 76.3%다. (검출은 클래스를 보지 않고 매칭하므로 `Other`도 매칭될 수 있어, recall 상한은 아니다.)
- 매칭된 98쌍 중 56쌍(57%)의 예측이 Voice다. GlassBreak→Voice 17, Door→Voice 13, Alarm→Voice 8, Footstep→Voice 4, Throwable→Voice 3 등이다.
- 지연 통계는 클래스까지 맞은 7쌍만 센 값이다. p90은 사실상 최댓값(914 ms)이다.
- 모델 메시지 최대 간격은 17.6초(t≈267→284.6)였다. 그 외 3.55초 간격이 한 번 더 있는데, 이때 `t`는 288.2→288.3으로 거의 변하지 않아 수신 쪽 지연(기록기 정지 또는 지연 도착 데이터그램)으로 보인다. 원인은 세션에 남아 있지 않다.

HEAD와의 설정 차이(관측값과 커밋 시각으로 판단):

| 항목 | `ue_run` 세션 | HEAD |
|---|---|---|
| 클래스 임계값 | 0.08 (최소 `conf` 0.0802, `analyzer.json`@`8d0a3f4`와 일치) | 0.4 |
| `class_delay_s` | 없음 (0.0) | 0.1 |
| 무음 바닥 | 없음 | 있음 (`silence_db=-75`) |
| 분류 입력 | 윈도 전체 | 온셋 이후 클립(`_since_onset`) |
| 채널/방위 | 7.1 서라운드, `fb=1.0` | 기본 스테레오 gcc, `fb=0.0` |
| 분류기 | 세션에 기록 없음. 14클래스 출력과 Voice 우세로 볼 때 `78d6dae` 이전 계열로 추정 | `head_efficientat_mn10_game` |

세션은 2026-11-29 16:44에 시작했고, `78d6dae`(17:42, 무음 바닥·7.1 분류)와 `be7c892`(19:52, `class_delay`·온셋 클립), `2ace843`(11-30 03:15, 임계값 0.4)보다 앞선다. 그러므로 이 수치는 HEAD의 성능이 아니라 "HEAD 이전 설정으로 기록된 세션을 HEAD 도구로 채점한 값"이다. `ue_run`에는 루프백 WAV가 없어 HEAD로 다시 돌릴 수 없다. (`ue_solo`는 더 오래된 세션으로 recall 31.0%, class accuracy 6.5%, 지연 782/925 ms였다.)

`collect_test/session.jsonl`은 모델 메시지가 0개라 `compare_streams.py`가 `n_model=0`, recall 0을 낸다. 비교 불가다.

### 4.3 28.5초 실시간 파일 입력: 지연과 백로그 (측정)

콜드 실행(CLI와 같은 조건):

| 지표 | 전체 27.6초 | 6초 이후 |
|---|---:|---:|
| 경로 지연 중앙값 | 6.66 ms | 6.38 ms |
| 경로 지연 p90 | 465.3 ms | 14.04 ms |
| 경로 지연 최대 | 2,816 ms | 18.14 ms |
| 최대 메시지 간격 | **2,921.9 ms** | 115.7 ms |
| 메시지 간격 중앙값 | 99.94 ms | 100.01 ms |

웜 실행(첫 추론 비용을 미리 지불):

| 지표 | 값 |
|---|---:|
| 경로 지연 중앙값 / p90 / 최대 | **7.00 ms / 14.13 ms / 15.07 ms** |
| 최대 메시지 간격 / 중앙값 | **120.07 ms** / 99.97 ms |
| Analyzer 처리 시간 중앙값 / p90 / 최대 | 13.52 ms / 20.75 ms / 21.73 ms |
| 루프 점유(벽시계) | 10.8% |
| 프로세스 CPU 점유 | **8.1%** (한 코어 기준) |
| 모델 로드 | 2.47 s |
| 이벤트가 있는 메시지 | 153/276 (55%) |

콜드 실행에서 첫 추론이 2.82초 걸려 그동안 메시지가 끊겼고(최대 간격 2.92초), 밀린 오디오를 따라잡는 데 약 6초가 걸렸다. 6초 이후에는 중앙값 6.4 ms, p90 14.0 ms로 안정됐다. 웜 실행에서는 백로그가 없었고 최대 간격이 120 ms(홉 100 ms + 처리)였다.

라벨 9개에 대한 온셋→메시지 지연(웜, 클래스 무관하게 30° 이내 첫 이벤트):

- 7개 검출, 그중 클래스까지 맞은 것은 4개
- 지연: 47.7, 82.9, 244.1, 290.1, 610.2, 811.1, 1,688.6 ms (중앙값 290 ms)
- 라벨 대비 창 끝 지연(`since_onset`)은 0.033~1.682초였다.

표본이 7개뿐이고 3개는 클래스가 틀렸으므로 이 값은 참고용이다. 파일 입력 전체의 검출 지연 중앙값 278 ms와 같은 범위다.

이벤트가 있는 메시지가 55%라는 점도 함께 봐야 한다. 28.5초 동안 153개 윈도에서 이벤트를 냈다는 뜻이고, Task 1의 트랙 3,494개(장면당 5.8개)와 같은 성향이다. 임계값 0.4에서도 게임 head가 자주 문턱을 넘는다.

### 4.4 성능 (측정 + 기존 기록)

기존 `halo_stats.log`:

```text
fps=54.545 paint_ms_mean=1.2311 paint_ms_max=4.4099
fps=59.9555 paint_ms_mean=1.24028 paint_ms_max=2.0669
```

이 로그는 2026-11-25 07:10에 쓰였고, 현재 `Painter.cpp`의 마지막 커밋(2026-11-25 10:21, `ddf8ed4`)과 `HaloOverlay.exe` 빌드(19:11)보다 앞선다. 즉 지금 코드의 paint 비용을 다시 잰 값이 아니라, 그 이전 빌드가 남긴 기록이다. 60 fps 예산 16.67 ms에서 paint 평균 1.24 ms는 7.4%다. 54.5 fps 줄은 같은 로그의 다른 실행으로, paint 자체는 1.23 ms였다.

Analyzer는 웜 실행에서 윈도당 13.5 ms(중앙값), 20.8 ms(p90)를 썼고, 프로세스 CPU는 27.6초 중 8.1%였다. 12코어로 단순 환산하면 시스템 전체의 약 0.7%다. 파일 입력 600장면 실행의 윈도 처리 시간은 중앙값 11.4 ms, p90 13.8 ms였고, 첫 추론 1회만 2.62초였다.

paint 평균 1.24 ms는 60 fps 예산의 7.4%이고, analyzer는 한 코어의 8.1%를 쓴다. 두 값을 더해 프레임 예산의 10%라고 말할 수는 없다. 둘은 같은 순간에 경합하고 게임 렌더링과 GPU를 공유하는데, 그 경합은 측정하지 않았다.

## 5. 해석

1. **검출은 되지만 클래스가 약하다.** 파일 입력에서 66%를 찾지만 클래스까지 맞는 것은 37%, 오탐을 포함한 정밀도는 24.6%다. 특히 Item/Throwable로의 쏠림과 Fire/GlassBreak의 낮은 재현율이 눈에 띈다. 오버레이가 "무슨 소리인지"를 보여주는 용도라면 이 수치가 현재 병목이다.
2. **방위는 스테레오에서 접힌 각도 기준으로 쓸 만하다.** MAE 7.59°, 중앙값 4.87°다. 다만 gcc_phat은 앞뒤를 구분하지 못하므로(fb=0) 뒤쪽 소리를 앞으로 표시한다. 이 데이터의 앞뒤 혼동은 오류가 아니라 구조적 한계다.
3. **정상 상태 지연은 작고, 콜드 스타트가 문제다.** 경로 7 ms, 검출 278 ms는 실시간 사용에 무리 없는 범위다. 그러나 첫 추론에서 2.8초 멈추고 4~6초 백로그가 남는다. 세션에서 관측된 17.6초 정지도 같은 종류의 정지일 가능성이 있지만 원인은 확인하지 못했다.
4. **세션 수치를 HEAD 성능으로 읽으면 안 된다.** `ue_run`은 임계값 0.08, `class_delay` 없음, 7.1 서라운드로 기록됐다. HEAD는 0.4/0.1/스테레오 gcc다. 같은 데이터에서 HEAD 파일 입력이 recall 66%를 낸 것과 세션 10.8%를 직접 비교할 수 없다. 세션은 HEAD 이전 파이프라인의 실제 게임 출력에서의 결과로만 봐야 한다.
5. **CPU 예산은 여유가 있다.** Analyzer 8.1%, paint 1.24 ms/프레임이다. 다만 GPU를 쓰는 모델이라 게임과의 GPU 경합, 그리고 위 콜드 스타트가 실제 플레이에서 어떤 체감을 주는지는 별도 측정이 필요하다.

## 6. 측정하지 않은 것

아래 항목은 이번 측정에 포함되지 않았다. 수치를 만들어 넣지 않았다.

- **게임 FPS 하락**: 게임과 오버레이를 동시에 띄우고 프레임을 재지 않았다. paint 시간만으로 FPS 영향을 단정할 수 없다.
- **화면 정렬**: 모니터 해상도·시야·창 위치에 따른 아이콘 정렬은 눈으로 확인해야 한다. 실행하지 않았다.
- **`HaloOverlay.exe --stats` 재실행**: 전체 화면 투명 창을 열어 포커스를 가져갈 수 있어 피했다. 위 paint 수치는 저장소에 있던 로그 인용이다.
- **WASAPI 루프백 라이브 경로**: 파일 입력(`FileSource`)만 측정했다. 실제 스피커 출력을 캡처하는 `LoopbackSource` 경로는 이번에 돌리지 않았다.
- **UE 라이브 → Analyzer → 오버레이 전체 경로**: 기록된 세션을 채점했을 뿐, 게임을 띄워 실시간으로 왕복시키지 않았다.
- **1분 이상 장기 실행**: 28.5초(메시지 구간 27.6초)만 돌렸다. 메모리 증가, 장시간 백로그, 발열은 미측정이다.
- **게임과의 GPU 경합**: 모델이 CUDA를 쓰므로 게임 렌더링과 경합한다. 동시 실행 측정은 없다.
- **CPU 디바이스 추론**: 문서에 적힌 CPU 40 ms/윈도는 재현하지 않았다. 이번 수치는 모두 CUDA다.
- **거리 정확도와 클래스별 F1 전체**: 요청 지표(recall, class accuracy, az MAE, 지연)만 계산했다. 거리 구간 정확도는 채점하지 않았다.

## 7. 재현

### 7.1 공통

```powershell
$PY = "C:\Users\Home\Documents\Github\SoundCompass\HaloOverlay\analyzer\.venv\Scripts\python.exe"
```

측정 스크립트는 저장소 밖 `%TEMP%\halo_e2e\`에 있다. 저장소를 수정하지 않기 위해서다. 아래는 각 스크립트의 핵심 루프다.

### 7.2 파일 입력 평가 (Task 1)

`eval_file.py`의 핵심:

```python
cfg = json.loads((AN / "analyzer.json").read_text())
labels = pd.read_csv(DATA / "labels.csv")
clf = load_adapter("head_efficientat_mn10_game", ME, "cuda")
spatial = load_adapter("gcc_phat", ME, "cuda")
for scene, g in labels.groupby("scene"):
    x, sr = sf.read(str(DATA / g.wav.iloc[0]), dtype="float32", always_2d=True)
    audio = np.concatenate([np.zeros((int(1.5 * sr), x.shape[1]), np.float32), x])
    an, win, seen = Analyzer(clf, spatial, "gcc_phat", AnalyzerConfig(**cfg)), Windower(), set()
    hop = int(round(win.hop_s * sr))
    for i in range(0, len(audio), int(round(0.01 * sr))):
        out = win.push(audio[i:i + int(round(0.01 * sr))], sr)
        for j, w in enumerate(out, start=1):
            end = win.next_emit - (len(out) - j) * hop
            _, events = an.process(w, sr, end / sr - 1.5)
            for e in events:
                if e.id not in seen:
                    seen.add(e.id)
                    tracks.append(dict(scene=int(scene), t=end / sr - 1.5, cls=e.cls, az=e.az, fb=e.fb))
```

채점은 라벨 onset 후 1.0초, 방위 30°(fb<0.5면 거울 포함), 라벨의 Hiss/MetalHit/Whoosh를 Throwable로 매핑한다.

### 7.3 UE 세션 (Task 2)

```powershell
& $PY "C:\Users\Home\Documents\Github\SoundCompass\HaloOverlay\tools\compare_streams.py" `
  "C:\Users\Home\Documents\Github\SoundCompass\HaloOverlay\training\diagnosis\surround71\ue_run\session.jsonl"
```

### 7.4 실시간 28.5초 (Task 3)

클립 생성: 장면 0~5를 1.5초 무음 뒤에 이어 붙인다(`make_clip.py`). `latency_run.py`의 핵심:

```python
port = free_port()                      # 127.0.0.1 UDP 수신 스레드가 recv 시각을 기록
source, windower = FileSource(CLIP), Windower()
start = time.perf_counter()
for block, sr in source:
    n += len(block)
    for window in windower.push(block, sr):
        t0 = time.perf_counter()
        mode, events = analyzer.process(window, sr, t0 - start)
        payload = encode(events, mode, t0 - start)
        sender.send(payload)
        # audio_end = n / sr, process_ms = time.perf_counter() - t0
```

경로 지연 = 수신 시각 − (시작 + `audio_end`). 웜 실행은 시작 전에 `classifier.predict(np.zeros((48000,1)), 48000)`를 3회 호출한다.

### 7.5 성능 (Task 4)

```powershell
Get-Content "C:\Users\Home\Documents\Github\SoundCompass\HaloOverlay\overlay\build\Release\halo_stats.log"
```

`--stats`는 실행하지 않았다. Analyzer 수치는 7.4의 실행에서 `process_ms`와 `time.process_time()`으로 얻었다.

## 8. 측정 파일

| 파일 | 내용 |
|---|---|
| `%TEMP%\halo_e2e\file_eval.pkl`, `file_eval.json` | 600장면 트랙 3,494개, 윈도 30,600개, 채점 결과 |
| `%TEMP%\halo_e2e\latency_result_cold.json`, `latency_messages_cold.jsonl` | 콜드 실행 276개 메시지 |
| `%TEMP%\halo_e2e\latency_result.json`, `latency_messages.jsonl` | 웜 실행 276개 메시지 |
| `%TEMP%\halo_e2e\score_cache_bin.json` | 기존 `tune_gates` 캐시(기본 head)를 HEAD 규칙으로 채점한 참고값. HEAD 하네스로 쓰지 않았다. |
| `HaloOverlay\overlay\build\Release\halo_stats.log` | 2026-11-25 paint 로그(기존 파일) |

이 보고서의 모든 수치는 위 실행에서 나온 값이다. 측정하지 않은 항목은 6절에 따로 적었다.

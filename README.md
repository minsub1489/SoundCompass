# SoundCompass

게임에서 여러 소리가 동시에 날 때 소리의 방향과 종류를 화면에 표시해, 소리를 듣기 어려운 플레이어를 돕는 시각화 시스템입니다. 최종 결과물은 게임 내부 정보 없이 출력 오디오만 분석해 어떤 PC 게임 위에든 표시하는 외부 오버레이입니다.

이 저장소는 세 부분으로 이루어져 있습니다.

1. 외부 오버레이 `HaloOverlay/` (최종 결과물): Windows의 출력 오디오를 분석해 소리의 방향과 종류를 투명 창에 표시합니다.
2. 학습·평가 코드 `HaloOverlay/training/`: 오버레이가 쓰는 소리 분류·위치 추정 모델을 만들고 비교한 코드입니다.
3. Unreal Engine 5.8 프로젝트 `Game/` (중간 발표 기준): 엔진의 소리 정보를 직접 읽어 HUD로 표시한 중간 발표 시제품입니다. 최종 단계에서는 오버레이를 평가하는 테스트 맵과 정답 위치 송신에 썼습니다.

![외부 오버레이 화면: 원근 3D 링, 거리 링, 소리 종류 아이콘](Docs/media/halo_widget_live_poster.png)

## 저장소 구성

```
SoundCompass/
├─ Game/          Unreal Engine 5.8 프로젝트
├─ HaloOverlay/   외부 오버레이: 분석기, 오버레이 창, 실험 도구, 모델 학습 코드
└─ Docs/          최종 보고서·발표 자료, 문서, 실험 그래프, 시연 영상
```

| 경로 | 내용 |
| --- | --- |
| `Game/SoundCompass.uproject` | UE 프로젝트 파일 |
| `Game/Source/SoundCompass/` | UE C++ 모듈. 소리 수집, 중요도 계산, HUD 위젯, raycast 소리 감쇠 |
| `Game/Content/`, `Game/Config/` | UE 에셋, 테스트 맵, 기본 설정 |
| `Game/Tests/` | 엔진 없이 도는 독립 C++ 테스트 |
| `HaloOverlay/analyzer/` | 오디오 분석기(Python). 루프백 입력을 받아 소리 이벤트를 UDP로 보냅니다 |
| `HaloOverlay/overlay/` | 투명 오버레이 창(C++, Direct3D 11) |
| `HaloOverlay/tools/` | 녹음, 재생, 비교 같은 실험 도구 |
| `HaloOverlay/training/` | 모델 학습·평가 스크립트와 결과 요약 |
| `HaloOverlay/experiments/` | 스테레오 아이콘 표시 규칙 비교 실험(재현 코드와 결과) |
| `Docs/` | 설계, 실험, 검증 문서 |
| `Docs/report/` | 최종 보고서(hwpx, Markdown)와 최종 발표 자료(pptx) |
| `Docs/videos/` | 실제 맵에서 녹화한 HUD 동작 영상 25개 |
| `Docs/media/` | 7.1과 스테레오 비교 시연, 오버레이 실시간 시연 영상 |

## 외부 오버레이 (Windows)

테두리 없는 창 모드로 실행한 PC 게임의 출력 오디오(WASAPI 루프백, 스테레오와 5.1/7.1 서라운드)를 분석해 투명하고 클릭이 통과하는 최상위 창에 표시합니다. 설치와 실행 방법은 [HaloOverlay 안내](HaloOverlay/README.md)에 있습니다.

처음 한 번 `HaloOverlay\setup_halo.bat`으로 Python 환경과 오버레이를 준비하고, 이후에는 `HaloOverlay\launch_halo.bat`으로 분석기와 오버레이를 함께 실행합니다.

- 분석기는 `127.0.0.1:47800`으로 UDP JSON 이벤트를 보냅니다. 기본 분류기는 EfficientAT mn10 게임 헤드이고, CUDA가 있으면 `head_hybrid_seld`처럼 방위·거리 추정과 분류를 한 번에 하는 모드도 쓸 수 있습니다.
- 오버레이 단축키는 Ctrl+Alt+L(라벨), Ctrl+Alt+V(표시/숨김), Ctrl+Alt+B(중요 소리 선별), Ctrl+Alt+Q(종료)입니다. 색각 이상 팔레트(`deuteranopia`, `protanopia`, `tritanopia`)를 지원합니다.
- UE 콘솔에서 `SoundCompass.ExternalOverlay 1`을 켜면 엔진이 아는 정답 위치를 `src: "ue"`로 보냅니다. 분석기 출력과 정답을 비교할 때 씁니다.

저장소에는 15 MB 미만의 기본 가중치만 들어 있습니다. 대용량 체크포인트(`HaloOverlay/training/weights/`)가 없는 환경에서는 분석기가 저장소에 있는 가중치와 DSP 방식으로 자동 전환합니다.

## UE 프로젝트 (중간 발표 기준)

`Game/`은 중간 발표 기준 버전입니다. 최종 단계에서는 외부 오버레이를 평가하는 환경으로 썼습니다. 평가용 수집 맵은 `Game/Content/Scratch/`에 있고, 정답 위치 송신 방법은 위 외부 오버레이 절에 있습니다.

![중간 발표 UE HUD: 검증용 동시 소리 6개 중 3개 선별](Docs/SoundCompass-preview.png)

### 실행

`Game/SoundCompass.uproject`를 열고 `ThirdPerson/Lvl_ThirdPerson` 맵에서 Play를 누릅니다. 처음 열 때 C++ 모듈을 다시 빌드합니다.

| 키 | 기능 |
| --- | --- |
| B | 중요 소리만 표시(`ImportantOnly`) ↔ 들리는 소리 전체 표시(`AllAudible`) |
| F1 | 마커 이름·거리 라벨 전환. 레거시 위젯에서는 파형·주파수 분석 화면 |
| V | 시각화 전체 켜기/끄기 |

기본 HUD는 `USoundHaloWidget`입니다. 캐릭터 주위에 원근 3D 링, 거리 링(5·15·30 m, 40 m 이상은 점선), 3D 방향 포인터, 화면 가장자리 아이콘을 그립니다. `ASoundCompassPlayerController`에서 `bUseSoundHalo = false`로 바꾸면 2D 방향 파형 HUD(`USoundVisualizationWidget`)를 쓸 수 있습니다. 두 HUD 모두 짧은 소리를 마지막 감지 후 0.6초 동안 유지하고 0.8초에 걸쳐 흐리게 지웁니다.

기본 설정(`Game/Config/DefaultGame.ini`)은 중요도 0.50 이상인 소리 중 상위 3개를 표시합니다. 중요도는 소리 종류별 기본값에 거리와 크기를 반영해 계산하므로, 큰 환경음보다 조용한 위험 소리가 먼저 표시될 수 있습니다.

공간 음원에는 raycast 기반 소리 감쇠를 기본으로 적용합니다. 벽이나 닫힌 문이 청취 경로를 막으면 음량을 35%로 낮추고 1,500 Hz 저역 통과 필터를 겁니다. 경로가 다시 열리면 0.15초에 걸쳐 원래 소리로 돌아갑니다. 시각화의 크기·중요도 추정에도 같은 감쇠를 반영합니다.

## 모델 학습과 실험

학습·평가 스크립트는 `HaloOverlay/training/`에 있습니다. 합성 장면 생성(`gen_scenes.py`), 평가 하네스(`evaluate.py`), 모델별 어댑터(`adapters/`), 각 실험의 학습·평가 스크립트(`diagnosis/`)로 구성됩니다. 데이터셋(약 19 GB)과 체크포인트(약 9 GB)는 용량 때문에 저장소에 넣지 않았으며, 실행 방법과 폴더 구성은 [training 안내](HaloOverlay/training/README.md)에 정리했습니다. 실험별 결과 종합표는 `HaloOverlay/training/results*/COMPARISON*.md`에 있습니다.

## 빌드와 테스트

- 독립 C++ 테스트(`Game/Tests/signal_analysis_test.cpp` 47개, `Game/Tests/sound_presentation_test.cpp` 32개)
  - Windows(MSVC x64 개발자 프롬프트): `cl /nologo /std:c++17 /EHsc /W4 Game\Tests\signal_analysis_test.cpp`
  - macOS/Linux: `clang++ -std=c++17 -O2 -Wall -Wextra -pedantic Game/Tests/signal_analysis_test.cpp -o soundcompass-tests`
- 분석기와 도구: `HaloOverlay\analyzer\.venv\Scripts\python.exe -m pytest HaloOverlay/analyzer HaloOverlay/tools -v`
- 오버레이: `cmake -S HaloOverlay/overlay -B HaloOverlay/overlay/build`, `cmake --build HaloOverlay/overlay/build --config Release`, `ctest --test-dir HaloOverlay/overlay/build -C Release --output-on-failure`

## 문서

| 문서 | 내용 |
| --- | --- |
| [최종 보고서](Docs/report/SoundCompass_최종보고서_KO.md) | 최종 보고서 본문. 제출본은 [hwpx](Docs/report/SoundCompass_최종보고서.hwpx), 발표 자료는 [pptx](Docs/report/SoundCompass_최종발표.pptx) |
| [EXPERIMENT_CHARTS_KO.md](Docs/EXPERIMENT_CHARTS_KO.md) | 실험 결과 그래프 12개와 해설(그림은 `Docs/charts/`) |
| [SOUND_VISUALIZATION_KO.md](Docs/SOUND_VISUALIZATION_KO.md) | UE 기능, 설정, UI 연결, 외부 오버레이 안내 |
| [TECHNIQUES_AND_PAPERS_KO.md](Docs/TECHNIQUES_AND_PAPERS_KO.md) | 사용한 기법, 모델, 참고 논문 28편 정리(arXiv 링크) |
| [EXTERNAL_AUDIO_MODEL_SURVEY_KO.md](Docs/EXTERNAL_AUDIO_MODEL_SURVEY_KO.md) | 후보 오디오 모델 조사 |
| [MODEL_EXPERIMENTS_KO.pdf](Docs/MODEL_EXPERIMENTS_KO.pdf) | 모델 실험 결과 |
| [HALO_OVERLAY_E2E_KO.md](Docs/HALO_OVERLAY_E2E_KO.md) | 오버레이 종단 지연·정확도 측정 |
| [VERIFICATION.md](Docs/VERIFICATION.md) | 빌드, 실제 맵, 오디오 스레드 검증 기록 |
| [CHANGES_2026-12-06_KO.md](Docs/CHANGES_2026-12-06_KO.md) | 브랜치 통합과 개선 내역 |

음원 출처는 [음원 크레딧](Game/Content/SoundTest/CREDITS.md), 외부 라이브러리와 모델의 라이선스는 [HaloOverlay 제3자 고지](HaloOverlay/THIRD_PARTY_NOTICES.md)에 있습니다.

참고 논문 원문(PDF)은 저작권 때문에 저장소에 넣지 않았습니다. 프로젝트에서 참고한 논문 28편의 목록과 arXiv 링크는 [TECHNIQUES_AND_PAPERS_KO.md](Docs/TECHNIQUES_AND_PAPERS_KO.md)의 7절에 있습니다.

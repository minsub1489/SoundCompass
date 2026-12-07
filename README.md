# SoundCompass

게임공학 프로젝트의 **동시 발생 소리의 중요도 선별 시각화** 기능입니다. Unreal Engine **5.8**과 Windows 외부 오버레이(`HaloOverlay`)를 지원합니다.

기본 인게임 HUD는 캐릭터 주위에 원근 3D 링과 거리 링(5·15·30 m, 40 m+ 점선), 3D 방향 포인터, 가장자리 아이콘을 그리는 **`USoundHaloWidget`**(`bUseSoundHalo = true`)입니다. 기존 `main`과 `AHNINTAE`의 마커·아이콘·머티리얼을 연결한 **2D 방향 파형 HUD(`USoundVisualizationWidget`)** 도 함께 포함되어 있으며, `ASoundCompassPlayerController`에서 `bUseSoundHalo = false`로 전환해 사용할 수 있습니다. 두 모드 모두 짧은 소리를 마지막 감지 후 **0.6초 유지하고 0.8초 동안 부드럽게 감쇠**합니다.

## 실행

`SoundCompass.uproject`를 열고 `ThirdPerson/Lvl_ThirdPerson` 맵에서 **Play**를 누릅니다. 처음 열 때 C++ 모듈을 재빌드합니다.

| 키 | 기능 |
| --- | --- |
| **B** | 중요 소리 선별(`ImportantOnly`) ↔ 전체 소리 표시(`AllAudible`) |
| **F1** | 기본 `USoundHaloWidget`: 마커 이름·거리 라벨 전환 / 레거시 `USoundVisualizationWidget`: 파형·주파수·후보 소리 분석 화면 |
| **V** | 시각화 전체 켜기/끄기 |

기본 설정(`Config/DefaultGame.ini`)은 **중요도 0.50 이상, 상위 3개**입니다(`USoundHaloWidget`의 가장자리 아이콘 상한 `MaxEdgeMarkers`는 4개, 기본 아이콘 크기 40). 종류별 중요도에 거리·크기를 반영하며, 큰 환경음보다 조용한 위험 소리를 우선할 수 있습니다. `bUseSoundHalo = false`로 전환한 레거시 위젯은 소리 방향 중심 50° 파형, 기본 아이콘 크기 52, F1 전체 출력 PCM/FFT 분석 화면을 표시합니다.

등록된 공간 음원은 **raycast 기반 소리 감쇠**를 기본 사용합니다. 벽이나 닫힌 문이 청취 경로를 막으면 음량을 **35%**, 저역 통과 필터를 **1,500 Hz**로 조절합니다. 문을 열거나 장애물 밖으로 이동하면 **0.15초** 동안 원래 소리로 복원합니다. 시각화의 추정 크기·중요도에도 같은 가림 설정을 반영합니다. 음원에 이미 설정된 occlusion 값은 유지하며, UI·비공간 소리에는 기본 감쇠를 추가하지 않습니다.

![실제 맵 실행 화면: 검증용 동시 소리 6개 중 3개 선별](Docs/SoundCompass-preview.png)

[기능·설정·UI 연결·외부 오버레이·검증 안내](Docs/SOUND_VISUALIZATION_KO.md) · [사용 기법·모델·논문 총정리 (PDF 28편 포함)](Docs/TECHNIQUES_AND_PAPERS_KO.md)

## 외부 Sound Halo 오버레이 (`HaloOverlay/`, Windows)

테두리 없는 창 모드로 실행한 PC 게임의 시스템 출력 오디오(WASAPI 루프백 2ch 스테레오 및 5.1/7.1 서라운드)를 분석해 투명·클릭 통과 최상위 창으로 띄우는 외부 오버레이입니다. 별도 UE 실행 없이 실험할 수 있는 React/WebAudio 기반 [`WebTestbed/`](WebTestbed/README.md)도 함께 제공합니다. 자세한 설치·실행·설정·한계는 [HaloOverlay 안내](HaloOverlay/README.md)를 참고하세요.

- **분석기 (`HaloOverlay/analyzer/`)**: Python 3.12 가상환경에서 `python -m halo_analyzer`로 실행합니다(`--hop` 기본 `0.1`초, CUDA 저지연 시 `0.05` 가능). 기본 분류기는 `EfficientAT mn10` 게임 헤드이며, `127.0.0.1:47800` UDP JSON(`src: "model"`)으로 이벤트를 송신합니다.
  - **하이브리드 SELD (`head_hybrid_seld`)**: CUDA 저지연·고정밀 모드에서는 `python -m halo_analyzer --input loopback --classifier head_hybrid_seld --spatial head_hybrid_seld --hop 0.05` 단일 패스로 `frame_stereo_seld`(방위·거리·SAD 게이트)와 `head_gpu_ensemble` 분류를 결합해 실행할 수 있습니다.
  - **v4 · UX 확장 모드 및 로컬 가중치 안내**: `--streaming --causal-frames 4`(200 ms 인과적 프레임 슬라이싱 + 중앙값·히스테리시스 + `pending` 방향 핑), `--direction-first`(Unknown 방향 즉시 표시 후 2연속 확신 시 승격), `SurroundBackground` 7.1 정상배경 차감, 폐색 힌트(`muffled`), `head_strong_hybrid_seld` / `frame_stereo_seld_v2`(CUDAGraph 3.97 ms, `test2_binaural` 단독 0.4990 / 하이브리드 0.6427), `head_surround71_hybrid`(7.1/5.1 360° 하이브리드: `data71` 0.7133, 실제 8ch `collect_test` UDP 스모크 recall 0.8085 · 방위 MAE 11.58°), 선택 `--jss`·`--spatial-tse`를 지원합니다. Git 저장소에는 `HaloOverlay/analyzer/halo_analyzer/models/weights/`(`strong_ensemble_ft.pt` 포함 `< 15 MB`)만 추적되며, `Saved/ModelEval/weights/`의 대용량 로컬 전용 체크포인트(`eat_strong_ft.pt`, `efficientat_mn40_ft.pt`, `frame_stereo_seld*.pt`, `frame_surround71_seld*.pt`, `jss_sep_sed.pt`, `spatial_tse.pt`)가 없는 클린 체크아웃에서는 추적 가중치(`head_efficientat_mn10_game`, `NeuralSeparator`, DSP `separate_stereo_tf`, 물리 `surround_peaks`)로 자동 폴백됩니다.
- **오버레이 (`HaloOverlay/overlay/`)**: Win32 / Direct3D 11 / DirectComposition / Direct2D 네이티브 C++ 앱입니다. `halo_overlay.json` 기본값은 `port: 47800`, `src: "model"`, `max_markers: 6`(스테레오 거울 마커 포함 최대 3개 음원 표시), `stereo_mode`(`mirror` / `left_right`), 색각 이상 팔레트(`default` / `deuteranopia` / `protanopia` / `tritanopia`)를 지원하며, 전역 단축키 **Ctrl+Alt+L**로 라벨 전환, **Ctrl+Alt+V**로 오버레이 표시/숨김, **Ctrl+Alt+B**로 중요 소리 선별, **Ctrl+Alt+Q**로 종료합니다.
- **UE 정답 비교 송신**: UE 콘솔에서 `SoundCompass.ExternalOverlay 1`(기본 `0`, 포트 `SoundCompass.ExternalOverlayPorts` 기본 `47800`)을 켜면 리스너 기준 정답 프레임(`src: "ue"`)을 송신하며, `halo_overlay.json`의 `"src"`를 `"ue"`로 바꾸면 오버레이에서 바로 확인할 수 있습니다.

## 빌드 및 테스트

- **독립 C++ 테스트** (`Tests/signal_analysis_test.cpp` 47개, `Tests/sound_presentation_test.cpp` 32개):
  - Windows (MSVC x64 개발자 프롬프트): `cl /nologo /std:c++17 /EHsc /W4 Tests\signal_analysis_test.cpp` 및 `Tests\sound_presentation_test.cpp` (임시 폴더에 출력 권장)
  - Mac / clang++: `clang++ -std=c++17 -O2 -Wall -Wextra -pedantic Tests/signal_analysis_test.cpp -o /tmp/soundcompass-tests`
- **HaloOverlay 테스트 (Windows)**:
  - Python 분석기·도구: `HaloOverlay\analyzer\.venv\Scripts\python.exe -m pytest HaloOverlay/analyzer HaloOverlay/tools -v`
  - 네이티브 C++ 오버레이: `cmake -S HaloOverlay/overlay -B HaloOverlay/overlay/build` 후 `cmake --build HaloOverlay/overlay/build --config Release`, `ctest --test-dir HaloOverlay/overlay/build -C Release --output-on-failure`

Mac(UE 5.8.2) 빌드·실제 맵·오디오 스레드 검증, Windows(UE 5.8.3) 맵 비주얼·녹화 작업 및 `HaloOverlay` 검증 기록은 [검증 기록](Docs/VERIFICATION.md)을 참고하세요. 음원 출처는 [기존 음원 크레딧](Content/SoundTest/CREDITS.md)을 참고하세요.

# HaloOverlay

게임 밖에서 시스템 출력 오디오를 분석해, 게임 안 Sound Halo와 같은 규칙의 표시를 투명 오버레이로 띄우는 Windows용 도구입니다. 게임 프로세스의 메모리·렌더링·입력에는 접근하지 않습니다. 게임은 테두리 없는 창 모드로 실행해야 하며, 독점 전체화면에서는 표시되지 않습니다.

구성은 두 프로세스와 개발 도구로 나뉩니다.

```text
[게임] ── 출력 오디오 ──> WASAPI 루프백
                              │
                    [분석기 analyzer, Python]
                     ├ 2ch   → 스테레오 경로
                     └ 6/8ch → 서라운드 경로
                              │ UDP 127.0.0.1:47800, JSON
[UE 테스트 맵] ─ 정답 프레임 ─┤ (같은 형식, 개발용)
                              ▼
                    [오버레이 overlay, C++]
                     투명, 클릭 통과, 최상위 창
```

메시지는 UDP 데이터그램 하나에 JSON 하나입니다. `v`, `src`, `mode`, `t`, `events`를 담고, 이벤트마다 `id`, `cls`, `conf`, `az`, `fb`, `dist_m`, `dist_bin`, `dist_src`, `elev_m`, `level`을 보냅니다. 자세한 형식은 [설계 문서](../Docs/superpowers/specs/2026-11-25-external-sound-halo-overlay-design.md) 6절에 있습니다.

## 구성

| 경로 | 역할 |
| --- | --- |
| `HaloOverlay/analyzer/` | Python 분석기. 기본 출력 장치의 WASAPI 루프백 또는 WAV 파일을 1초 창·100 ms 홉으로 분석해 이벤트를 보냅니다. |
| `HaloOverlay/overlay/` | C++20 오버레이. Win32, Direct3D 11, DirectComposition, Direct2D로 투명 창을 만들고 UDP 메시지를 그립니다. |
| `HaloOverlay/tools/` | 메시지 기록·재생, 데모 송신, 정답/모델 비교, 아이콘 내보내기 도구입니다. |

분석기는 입력(`audio.py`), 소리 있음 판정(`gate.py`), 방향(`surround.py`, `models/gcc_phat.py`), 거리(`distance.py`), 추적(`tracker.py`), 모델 불러오기(`adapters.py`), 조립(`pipeline.py`), 송신(`protocol.py`)으로 나뉩니다. 오버레이는 메시지 해석(`Protocol`), 기하(`Geometry`), 표시 상태(`Scene`), 그리기(`Painter`), 창·입력(`Config`, `UdpReceiver`, `OverlayWindow`, `main`)으로 나뉩니다.

## 준비물

- Windows 10/11 64비트.
- Python 3.12. `requirements.txt`가 numpy, scipy, soundfile, PyAudioWPatch, pytest, torch, torchaudio, torchvision 버전을 고정합니다.
- Visual Studio 2022와 Windows 10/11 SDK, CMake 3.20 이상. Visual Studio에 포함된 CMake를 써도 됩니다. C++ 워크로드에서 "Desktop development with C++"를 설치해야 합니다.
- Unreal Engine 5.8은 정답 송신과 아이콘 내보내기에만 필요합니다. 오버레이와 분석기 실행에는 필요하지 않습니다.
- GTX급 이상 GPU를 권장합니다. CUDA가 없으면 CPU로도 동작하지만 추론이 느려집니다.
- 7.1 출력 장치가 있으면 360° 방위를 쓸 수 있습니다. 스테레오만 있으면 좌우 방위만 믿고 앞뒤는 접어서 표시합니다.

## 한 번에 설치

처음 한 번은 `HaloOverlay/setup_halo.bat`을 실행합니다. Python 3.12 가상 환경과 의존성을 준비하고, CMake로 오버레이를 빌드하고, 첫 분석에 필요한 mn10 백본을 torch 허브 캐시에 미리 받습니다.

```powershell
HaloOverlay/setup_halo.bat
```

NVIDIA GPU가 있으면 자동으로 인식해 CUDA 12.6용 PyTorch를 설치합니다. GPU가 없거나 CUDA 빌드 내려받기가 실패하면 CPU용으로 넘어갑니다. 이미 CPU용 PyTorch가 설치돼 있으면 CUDA 빌드로 다시 설치합니다. `--cpu`로 CPU용을 강제하고, `--cuda`로 CUDA 빌드를 강제합니다.

```powershell
HaloOverlay/setup_halo.bat --cpu
HaloOverlay/setup_halo.bat --cuda
```

다시 실행해도 이미 끝난 단계는 건너뜁니다. 의존성만 건너뛰거나 빌드만 건너뛰려면 `--skip-pip`, `--skip-build`, `--skip-model`을 씁니다. 준비물이 갖춰지지 않았으면 어느 단계에서 무엇이 빠졌는지 출력하고 멈춥니다. 설치가 끝나면 `launch_halo.bat`만 실행하면 됩니다. 분석기의 `--device auto`가 CUDA를 먼저 쓰므로, CUDA로 설치했다면 런처에서 따로 지정할 필요가 없습니다.

## 분석기 설치

`setup_halo.bat`을 쓰지 않고 손으로 설치하려면 저장소 루트에서 가상 환경을 만들고 의존성을 설치합니다.

```powershell
py -3.12 -m venv HaloOverlay/analyzer/.venv
HaloOverlay/analyzer/.venv/Scripts/python -m pip install -U pip
HaloOverlay/analyzer/.venv/Scripts/python -m pip install -r HaloOverlay/analyzer/requirements.txt
```

CUDA 12.6용 PyTorch를 쓰려면 `requirements.txt` 주석의 안내대로 추가 인덱스를 지정합니다.

```powershell
HaloOverlay/analyzer/.venv/Scripts/python -m pip install -r HaloOverlay/analyzer/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

CUDA용 PyTorch와 런타임은 수 GB를 내려받습니다. CUDA가 없거나 용량이 부담되면 CPU용 PyTorch로도 실행할 수 있고, 분석기의 `--device auto`가 CUDA 사용 가능 여부를 보고 고릅니다.

## 분석기 실행

작업 폴더를 `HaloOverlay/analyzer`로 두고 모듈을 실행합니다. 기본 입력은 `loopback`입니다. Windows 기본 출력이 6채널 이상이면 그 장치를 잡고, 기본 출력이 스테레오면 6채널 이상을 노출하는 루프백 중 채널이 가장 많은 장치를 고릅니다. 그래서 기본 출력이 2채널 모니터여도 7.1 장치가 있으면 그 장치로 8채널 입력을 받습니다. 이때 게임 오디오도 그 장치로 나가야 하며, 시작할 때 고른 장치와 채널 수를 로그로 남깁니다.

```powershell
cd HaloOverlay/analyzer
.venv/Scripts/python -m halo_analyzer --input loopback --ports 47800
```

WAV 파일을 실시간 속도로 흘려 시험할 수도 있습니다. 파일 입력은 파일을 끝까지 재생한 뒤 종료합니다.

```powershell
.venv/Scripts/python -m halo_analyzer --input C:\audio\scene71.wav --ports 47800
```

WAV의 채널 수가 경로를 정합니다. 6채널은 5.1, 8채널은 7.1 서라운드 경로이고, 2채널과 1채널은 스테레오 경로입니다. 파일 입력은 Windows 출력 장치 구성과 무관하게 파일의 채널 수를 그대로 따르므로, 서라운드 시험에는 6채널 또는 8채널 WAV를 씁니다.

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--input` | `loopback` | `loopback` 또는 WAV 파일 경로입니다. WAV는 실시간 속도로 재생합니다. |
| `--classifier` | `head_efficientat_mn10_game` | 소리 종류를 정하는 어댑터입니다. 저장소에 포함된 기본 헤드를 씁니다. |
| `--spatial` | `gcc_phat` | 방향을 정하는 어댑터입니다. `none`이면 방향을 내지 않습니다. 분류기와 같은 이름을 주면 한 번만 불러옵니다. |
| `--modeleval` | `<저장소>/HaloOverlay/training` | 저장소에 없는 실험 어댑터를 불러올 경로입니다. 기본 어댑터에는 쓰이지 않습니다. |
| `--device` | `auto` | `auto`, `cuda`, `cpu` 중 하나입니다. `auto`는 torch가 있고 CUDA가 되면 `cuda`를 씁니다. |
| `--ports` | `47800` | 쉼표로 구분한 UDP 포트 목록입니다. 오버레이와 기록 도구에 동시에 보낼 수 있습니다. |
| `--config` | `HaloOverlay/analyzer/analyzer.json` | 분석기 설정 파일입니다. |

분석기는 1초 창을 100 ms마다 처리합니다. 새 소리는 onset 관문을 통과해야 하고, 클래스 점수가 임계값을 넘어야 이벤트가 됩니다. 소리가 이어지는 동안에는 같은 `id`를 유지합니다.

## 오버레이 빌드와 실행

Visual Studio 2022 개발자 프롬프트나 일반 PowerShell에서 CMake로 빌드합니다.

```powershell
cmake -S HaloOverlay/overlay -B HaloOverlay/overlay/build -G "Visual Studio 17 2022" -A x64
cmake --build HaloOverlay/overlay/build --config Release
```

빌드가 끝나면 `halo_overlay.json`과 `icons` 폴더가 실행 파일 옆으로 복사됩니다.

```powershell
HaloOverlay/overlay/build/Release/HaloOverlay.exe
```

오버레이는 설정한 모니터 전체를 덮는 투명 창을 만들고, 보이는 소리가 있을 때만 약 60 Hz로 다시 그립니다. 소리가 없으면 빈 링을 한 번 그린 뒤 멈춥니다. 창은 포커스와 입력을 가져가지 않으며 작업 표시줄에도 나타나지 않습니다. 종료는 기본 단축키 `Ctrl+Alt+Q`입니다.

`HaloOverlay/launch_halo.bat`은 분석기·오버레이·선택적 녹화기를 한 창에서 함께 실행합니다. 이 창을 닫거나 런처를 끝내면 자식 프로세스도 함께 종료됩니다(Windows job object, kill-on-close).

| 실행 옵션 | 설명 |
| --- | --- |
| `--selftest-window` | 창을 만든 뒤 오버레이 확장 스타일과 포그라운드 미점유를 확인하고 종료 코드 0(통과) 또는 1을 반환합니다. |
| `--stats` | 보이는 동안 10초마다 `halo_stats.log`에 `fps`, `paint_ms_mean`, `paint_ms_max`를 덧붙입니다. 파일은 실행 파일 옆에 생깁니다. |

## 설정

### 오버레이 `halo_overlay.json`

실행 파일 옆의 설정을 시작할 때 한 번 읽습니다. 파일이 없거나 깨졌거나 값의 형식이 틀리면 그 항목은 기본값을 씁니다. 수정한 뒤에는 오버레이를 다시 시작해야 합니다. 빌드 폴더에서 직접 실행한다면 `HaloOverlay/overlay/halo_overlay.json`을 고친 뒤 다시 빌드하거나 `build/Release/halo_overlay.json`을 직접 고칩니다.

| 키 | 기본값 | 설명 |
| --- | --- | --- |
| `port` | `47800` | UDP 수신 포트입니다. 분석기의 `--ports`와 같아야 합니다. |
| `monitor` | `0` | `0`은 주 모니터입니다. 1 이상은 `EnumDisplayMonitors` 순서이고, 범위를 벗어나면 주 모니터를 씁니다. |
| `labels_hotkey` | `Ctrl+Alt+L` | 이름·거리 라벨을 켜고 끄는 전역 단축키입니다. |
| `quit_hotkey` | `Ctrl+Alt+Q` | 오버레이를 끝내는 전역 단축키입니다. |
| `view_pitch_degrees` | `30.0` | 정면을 볼 때의 가상 카메라 피치입니다. 마우스 피치나 UE의 `cam_pitch`가 있으면 땅을 볼수록 88°(바로 위에서 본 모습)까지, 하늘을 볼수록 −88°(아래에서 올려다본 모습, 앞뒤 반전)까지 기웁니다. 링이 일자가 되는 ±15° 사이는 건너뛰고 바로 뒤집힙니다. `mouse_pitch_degrees_per_count`가 0이고 `cam_pitch`도 없으면 이 값에 고정됩니다. |
| `mouse_pitch_degrees_per_count` | `0.022` | 마우스 세로 이동 1카운트당 게임 카메라가 움직이는 각도입니다. 오버레이는 커서가 숨겨진 동안의 마우스 이동으로 피치를 추정합니다. 게임 감도에 맞추고, 반전 마우스는 음수, 0이면 끕니다. |
| `mouse_pitch_hidden_cursor_only` | `true` | `false`로 바꾸면 커서가 보일 때의 마우스 이동도 피치로 반영합니다. 게임 없이 바탕화면에서 확인할 때 씁니다. `launch_halo.bat`은 시작할 때 게임 모드(1)와 바탕화면 모드(2) 중 하나를 묻고 이 값을 덮어씁니다(`--mouse-pitch game|desktop`으로 지정하면 묻지 않습니다). 이 상태로 게임을 하면 메뉴에서 움직인 양까지 섞입니다. |
| `recenter_hotkey` | `Ctrl+Alt+C` | 게임 카메라를 수평으로 둔 상태에서 누르면 추정 피치를 0으로 다시 맞춥니다. 리스폰처럼 게임이 카메라를 직접 돌린 뒤에 씁니다. |
| `src` | `model` | 이 `src`의 메시지만 그립니다. `model`은 분석기, `ue`는 언리얼 정답입니다. |
| `vehicle_icon` | `wheel` | Vehicle 클래스 아이콘입니다. `wheel` 또는 `airplane`입니다. |

단축키는 `Ctrl`, `Alt`, `Shift`, `Win` 조합과 `A`~`Z`, `0`~`9`, `F1`~`F24`를 받습니다. 대소문자는 구분하지 않습니다. 종료 단축키가 잘못됐거나 다른 프로그램이 이미 쓰면 오류 상자를 띄우고 종료합니다. 라벨 단축키만 실패하면 라벨 없이 계속 실행합니다.

### 분석기 `analyzer.json`

`AnalyzerConfig` 필드와 같은 키를 씁니다. 파일에 없는 키는 코드 기본값을 씁니다. 저장소의 현재 값은 게임 데이터 헤드에 맞춰 조정한 값입니다.

| 키 | 현재 값 | 설명 |
| --- | --- | --- |
| `fb` | `{"gcc_phat": 0.0}` | 공간 어댑터별 앞뒤 신뢰도입니다. 1이면 360°를 그대로 믿고, 1 미만이면 앞쪽 반원으로 접습니다. |
| `class_thresholds` | `{}` | 클래스별 최소 점수입니다. |
| `default_threshold` | `0.4` | 클래스별 값이 없을 때 쓰는 최소 점수입니다. |
| `max_events` | `3` | 한 홉에서 낼 최대 이벤트 수입니다. |
| `reference_db` | `{}` | 클래스별 거리 기준 크기의 시작값입니다. 비어 있으면 실행 중 관측으로 채웁니다. |
| `rise_db` | `12.0` | 배경보다 이만큼 올라야 onset으로 봅니다. |
| `near_db` | `8.0` | 기준보다 이 dB 이내면 near입니다. |
| `mid_db` | `24.0` | 기준보다 이 dB 이내면 mid, 그보다 작으면 far입니다. |
| `onset_grace_s` | `0.5` | onset 뒤 이 시간 안에는 새 클래스가 시작할 수 있습니다. |
| `class_delay_s` | `0.1` | onset 직후 분류를 이만큼 늦춰 창에 소리가 차게 합니다. |
| `silence_db` | `-75.0` | 1초 창 전체 전력이 이보다 작으면 무음으로 보고 분류기를 부르지 않습니다. |
| `class_map` | `{"Whoosh": "Throwable", "MetalHit": "Throwable", "Hiss": "Throwable"}` | 모델 라벨을 오버레이 클래스로 바꿉니다. |

오버레이 클래스는 `Alarm`, `Dog`, `Door`, `Explosion`, `Fire`, `Footstep`, `GlassBreak`, `Gunshot`, `Impact`, `Item`, `Reload`, `Throwable`, `Vehicle`, `Voice`, `Other` 15개입니다. 분석기는 그중 `Other`를 내지 않고 14개만 보냅니다. 현재 헤드는 `Hiss`, `MetalHit`, `Whoosh`를 따로 내지만 `class_map`이 모두 `Throwable`로 바꿉니다. `Other`는 언리얼 정답 송신에서만 나옵니다.

거리 구간은 공간 어댑터가 거리를 내면 그 값을 쓰고, 아니면 클래스별 기준 크기와의 차이로 near/mid/far를 정합니다. 기준은 최근 180초 관측의 95번째 백분위이고, 관측이 3번 미만이고 `reference_db`에도 값이 없으면 `dist_bin`은 `null`입니다.

## 사용 순서

1. 오버레이를 실행합니다.
2. 분석기를 루프백 입력으로 실행합니다. 정답 비교까지 하려면 분석기와 언리얼 모두 `47800,47801` 두 포트로 보내고, `record.py`를 47801에 둡니다.
3. 게임을 테두리 없는 창 모드로 실행합니다.
4. 소리가 나면 오버레이에 방향·종류·거리 표시가 나타납니다. `Ctrl+Alt+L`로 라벨을 켜고, `Ctrl+Alt+Q`로 끝냅니다.

게임이나 분석기 없이 오버레이만 확인하려면 데모 송신을 씁니다.

```powershell
py -3.12 HaloOverlay/tools/send_demo.py --ports 47800
```

데모는 1초마다 총성, 발소리, 문, 대화를 앞·오른쪽·뒤·왼쪽에 돌려 보내고, 앞뒤를 모르는 소리와 거리 없는 소리를 섞습니다. 기본 `src`는 `model`이므로 오버레이 설정도 `model`이어야 합니다.

### 기록과 재생

```powershell
py -3.12 HaloOverlay/tools/record.py --port 47801 --out session.jsonl
py -3.12 HaloOverlay/tools/replay.py session.jsonl --ports 47800
```

`record.py`는 받은 시각과 메시지를 JSON Lines로 남깁니다. `replay.py`는 기록된 간격을 지켜 다시 보냅니다. 분석기와 언리얼은 같은 메시지를 여러 포트로 보낼 수 있으므로, 오버레이는 47800, 기록 도구는 47801을 쓰는 식으로 나눕니다. Windows 유니캐스트 UDP는 한 소켓만 받으므로 한 포트를 두 프로그램이 함께 듣지는 못합니다.

### 정답과 모델 비교

```powershell
py -3.12 HaloOverlay/tools/compare_streams.py session.jsonl
```

언리얼 정답(`src = "ue"`)의 onset과 1초 안에 도착한 모델 onset을 방위 30° 이내로 짝지어 재현율, 클래스 정확도, 방위 오차, 앞뒤 혼동률, 지연 중앙값·90번째 백분위를 출력합니다. 지연은 클래스가 같은 짝만 셉니다.

### 언리얼 정답 송신

개발·비교용입니다. Unreal Engine 5.8에서 프로젝트를 빌드하고 PIE를 시작한 뒤 콘솔에 다음을 입력합니다.

```text
SoundCompass.ExternalOverlay 1
SoundCompass.ExternalOverlayPorts 47800,47801
```

서브시스템이 약 30 Hz로 첫 로컬 플레이어 컨트롤러의 리스너 기준 프레임을 보냅니다. 오버레이 설정을 `"src": "ue"`로 바꾸면 정답을 그립니다. 게임 안 Halo는 캐릭터 기준이고 송신은 리스너 기준이라, 가까운 소리일수록 방향이 조금 다를 수 있습니다. 이 기능은 출시 빌드에서 꺼 두는 개발용입니다.

## 테스트

분석기 테스트는 GPU와 torch 없이 대부분 돌아갑니다. `HaloOverlay/training`이 없는 작업 트리에서는 내장 헤드와 실험 어댑터를 비교하는 테스트 1개를 건너뜁니다. 통합 기준 결과는 78 passed, 1 skipped입니다.

```powershell
py -3.12 -m pytest HaloOverlay/analyzer -q
```

도구 테스트는 표준 라이브러리만 씁니다.

```powershell
py -3.12 -m unittest discover -s HaloOverlay/tools -p "test_*.py" -v
```

C++ 테스트는 `selftest_window`, `test_protocol`, `test_geometry`, `test_scene`, `test_config`, `test_udp`, `test_painter` 7개입니다. `test_painter`는 WIC 비트맵에 실제로 그려 픽셀을 확인하고 `painter_sample.png`를 남깁니다.

```powershell
cmake -S HaloOverlay/overlay -B HaloOverlay/overlay/build -G "Visual Studio 17 2022" -A x64
cmake --build HaloOverlay/overlay/build --config Release
ctest --test-dir HaloOverlay/overlay/build -C Release --output-on-failure
```

오버레이 창 자체는 다음으로 확인합니다. 종료 코드 0이면 통과입니다.

```powershell
$p = Start-Process -FilePath HaloOverlay/overlay/build/Release/HaloOverlay.exe -ArgumentList --selftest-window -Wait -PassThru
$p.ExitCode
```

## 모델

기본 분류기는 EfficientAT mn10(AudioSet 사전학습) 임베딩 위에 게임 소리 헤드를 얹은 `head_efficientat_mn10_game`입니다.

- 헤드 가중치 `HaloOverlay/analyzer/halo_analyzer/models/weights/efficientat_mn10_game.pt`(약 1 MB)는 저장소에 들어 있습니다.
- mn10 백본 `mn10_as_mAP_471.pt`(약 20 MB)는 첫 실행 때 EfficientAT GitHub 릴리스 v0.0.1에서 내려받아 PyTorch 허브 캐시에 둡니다. 기본 위치는 `%USERPROFILE%\.cache\torch\hub\checkpoints`이고, `TORCH_HOME`을 설정하면 그 아래를 씁니다.
- 첫 실행에 인터넷이 없으면 백본 다운로드가 실패합니다. 오프라인 PC에서는 같은 파일을 미리 받아 캐시에 넣거나, 인터넷이 되는 곳에서 한 번 실행해 캐시를 복사해야 합니다.
- 헤드는 공개 장면과 언리얼로 렌더한 게임 소리로 학습했습니다. 데이터 출처와 라이선스 확인 상태는 [제3자 고지](THIRD_PARTY_NOTICES.md)와 [모델 실험 보고서](../Docs/MODEL_EXPERIMENTS_KO.pdf), [모델 조사](../Docs/EXTERNAL_AUDIO_MODEL_SURVEY_KO.md)에 정리했습니다.
- 구현 주석 기준 추론 비용은 1초 창 하나에 CUDA 약 17 ms, CPU 약 40 ms입니다. EfficientAT은 1초 입력을 10초로 0 패딩하므로 홉마다 10초 길이를 추론합니다. 이 수치는 저장소에 벤치마크로 남아 있지 않습니다.
- 방향 기본값 `gcc_phat`은 학습 모델이 아니라 ITD/ILD 기준선입니다. 스테레오에서 앞뒤를 구분하지 못해 방위를 앞쪽 반원(-90°~90°)으로 접고 `fb`를 0으로 보냅니다. 진폭 패닝 스테레오에서는 레벨 차이로 좌우를 읽습니다. 거리는 장면 레벨로 맞춘 근사식이라 게임마다 보정이 필요합니다.
- `--modeleval`로 `HaloOverlay/training`의 실험 어댑터를 불러올 수 있습니다. 이 폴더는 저장소에 포함되지 않습니다.

## 문제 해결

| 증상 | 확인할 것 |
| --- | --- |
| 게임 위에 아무것도 안 보임 | 독점 전체화면은 지원하지 않습니다. 테두리 없는 창 모드로 바꿉니다. `monitor` 값과 다른 최상위 창도 확인합니다. |
| `Cannot listen on 127.0.0.1:47800` | 같은 포트를 오버레이, `record.py`, 다른 분석기가 이미 쓰고 있습니다. 한 포트에는 한 수신자만 둡니다. |
| 종료 단축키 오류 상자 | 다른 프로그램이 단축키를 선점했습니다. `halo_overlay.json`의 `quit_hotkey`를 바꾸고 다시 실행합니다. |
| 라벨 단축키가 안 먹음 | 단축키가 잘못됐거나 선점됐습니다. 오버레이는 라벨 없이 계속 실행됩니다. DebugView로 `OutputDebugString` 메시지를 확인합니다. |
| 이벤트가 하나도 안 나옴 | 먼저 `send_demo.py`로 오버레이만 확인합니다. 그다음 기본 출력 장치, 게임 볼륨, `default_threshold`(0.4), `rise_db`(12 dB), `silence_db`를 봅니다. |
| 방향이 앞뒤로 이상함 | 스테레오 경로는 앞뒤를 모르므로 `fb` 0으로 접고 거울상 두 곳에 절반 투명도로 그립니다. 360°가 필요하면 Windows 출력을 7.1로 맞춥니다. |
| 분석기가 첫 실행에서 멈춤 | mn10 백본 다운로드입니다. 인터넷 연결이나 허브 캐시를 확인합니다. |
| CUDA 오류 또는 메모리 부족 | `--device cpu`로 실행합니다. CPU는 느리지만 동작합니다. |
| 7.1로 안 잡힘 | 분석기 로그의 `capturing loopback of ...` 줄에서 고른 장치와 채널을 확인합니다. 기본 출력이 2채널이면 6채널 이상 장치를 자동으로 고르므로, 게임 오디오가 그 장치로 나가는지 봅니다. 6채널 이상 장치가 없으면 Windows 사운드 설정에서 출력 장치를 7.1로 구성해야 합니다. |
| 설정을 바꿨는데 반영 안 됨 | 오버레이 설정은 시작할 때 한 번만 읽습니다. 다시 실행합니다. 빌드 폴더에서 실행 중이면 그 옆의 복사본을 고칩니다. |
| 아이콘이 파형으로만 보임 | 실행 파일 옆 `icons` 폴더가 없습니다. 다시 빌드하면 복사됩니다. |

## 알려진 한계

- 독점 전체화면, DirectX 후킹, 안티치트 우회는 지원하지 않습니다. 게임은 테두리 없는 창 모드여야 합니다.
- 스테레오에서는 앞뒤 구분이 사실상 불가능합니다. 앞뒤가 불확실한 소리는 두 후보를 절반 투명도로 함께 그립니다. 고도도 추정하지 않습니다.
- 7.1 경로도 같은 클래스의 겹친 음원을 분리하지 않습니다. 방향 봉우리마다 분류하고, 같은 클래스가 방위 20° 이내면 한 트랙으로 합칩니다.
- 거리는 near/mid/far 세 구간의 근사값입니다. 게임마다 감쇠 곡선이 달라 보정 없이는 정확하지 않고, 보정 UI도 없습니다.
- 분석 창 1초, 홉 100 ms, 10초 패딩 때문에 지연이 큽니다. 2026-11-30 파일 입력 측정은 검출 지연 중앙값 278 ms, 정상 상태 경로 지연 7 ms였고, 콜드 스타트 첫 추론은 2.8초 걸렸습니다. 200 ms 목표는 아직 넘습니다. 자세한 기록은 [검증 기록](../Docs/VERIFICATION.md)에 있습니다.
- 오버레이 그리기 CPU 시간은 기존 로그에서 평균 1.2311 ms, 최대 4.4099 ms였고, 통합 빌드의 합성 벤치마크는 평균 1.290~1.318 ms, 최대 4.605~4.937 ms였습니다([PERF_KO.md](overlay/PERF_KO.md)). 설계 목표는 GPU 그리기 1 ms 이하였고, 게임 FPS 하락은 아직 재지 않았습니다.
- Windows 전용입니다. 설정 UI, 설치 프로그램, 게임별 프로필은 없습니다.
- 모델은 게임 상태를 보지 않고 출력 오디오만 봅니다. 학습 데이터에 없는 소리나 겹친 소리의 정확도는 낮을 수 있습니다.
- 화면 표시 육안 확인, 게임 FPS 영향, 스테레오 파일 입력 정확도 평가는 아직 검증되지 않았습니다. [검증 기록](../Docs/VERIFICATION.md)의 미확인 항목을 참고합니다.

## 참고 문서

- [게임 밖 Sound Halo 오버레이 설계](../Docs/superpowers/specs/2026-11-25-external-sound-halo-overlay-design.md)
- [표시부 구현 계획](../Docs/superpowers/plans/2026-11-25-halo-overlay-display.md)
- [분석기 구현 계획](../Docs/superpowers/plans/2026-11-25-halo-overlay-analyzer.md)
- [검증 기록](../Docs/VERIFICATION.md)
- [종단 측정 보고서](../Docs/HALO_OVERLAY_E2E_KO.md)
- [모델 실험 보고서](../Docs/MODEL_EXPERIMENTS_KO.pdf)
- [모델 조사](../Docs/EXTERNAL_AUDIO_MODEL_SURVEY_KO.md)
- [제3자 고지](THIRD_PARTY_NOTICES.md)

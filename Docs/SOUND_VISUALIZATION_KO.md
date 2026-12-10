# SoundCompass 소리 시각화 기능

## 원래 프로젝트 목적과 구현 범위

게임공학 프로젝트의 「위험도 기반 소리 조절 논문」 대화에서 확인한 목표는 **게임에서 동시에 발생하는 소리에 우선순위를 매겨 중요한 정보만 시각화하는 것**입니다. 캐릭터 중심으로 원형 파형을 배치하고, 선별된 소리의 아이콘을 방향에 맞춰 원 위에 표시합니다.

참고 연구는 Jain et al., *Towards Sound Accessibility in Virtual Reality*, ICMI 2021, [원문 PDF](https://www.microsoft.com/en-us/research/wp-content/uploads/2021/08/towards_sound_accessibility_in_virtual_reality_icmi_2021.pdf), DOI: [10.1145/3462244.3479946](https://doi.org/10.1145/3462244.3479946)입니다. 연구는 모든 소리를 우선순위에 따라 표시하는 프로토타입을 제시하고, 동시 피드백의 인지 부하 문제를 후속 연구 과제로 다룹니다.

이 프로젝트에서는 이를 바탕으로 **전체 표시 조건과 중요도 기준·상위 K개 선별 조건**을 비교할 수 있게 구현했습니다. 아래 점수식·가중치·상위 3개는 프로젝트 구현을 위한 초기 설정이며, 논문에서 검증한 수치나 기존 대화에서 확정한 실험 결과가 아닙니다. 공간 음원에는 아래의 raycast 기반 가림 감쇠를 적용합니다.

## 실행과 화면

1. Unreal Engine **5.8**에서 `Game/SoundCompass.uproject`를 열고 C++ 모듈을 재빌드합니다. Windows에서는 UE 5.8에 맞는 Visual Studio C++ 개발 도구가 필요합니다.
2. 기존 `/Game/ThirdPerson/Lvl_ThirdPerson` 맵에서 **Play**를 누릅니다.
3. 기본 HUD는 **`USoundHaloWidget`**(`ASoundCompassPlayerController::bUseSoundHalo = true`)입니다. 캐릭터 발밑을 둘러싼 원근 3D 링과 거리 링(5·15·30 m 실선, 40 m+ 점선), 3D 사면체 방향 포인터, 화면 가장자리 타원 위의 아이콘(`MaxEdgeMarkers = 4`, 기본 `IconSize = 40`, 시작 파동 후 `IconOpacity = 0.10`)으로 소리의 방향·거리·고도를 표시합니다. 같은 종류가 `MergeRadiusMeters = 3.0` m 이내에 겹치면 하나의 마커로 합쳐집니다.
4. **B**로 전체/선별 조건(`AllAudible` / `ImportantOnly`), **V**로 시각화 전체를 전환합니다. **F1**은 기본 `USoundHaloWidget`에서 마커 이름·거리·고도 라벨(`ToggleLabels()`, `VerticalThresholdMeters = 2.0` m 이상 시 `↑`/`↓`)을 켜고 끕니다. 이동·카메라 조작은 기존 프로젝트와 같습니다.

`ASoundCompassPlayerController`에서 `bUseSoundHalo = false`로 설정하면 기존 2D 컴퍼스 HUD인 **`USoundVisualizationWidget`**이 활성화됩니다. 이 모드에서는 **F1**이 전체 출력 파형·주파수 스펙트럼·후보 목록 분석 화면(`ToggleDiagnostics()`)을 전환합니다.

원 중심은 플레이어 캐릭터의 월드 위치를 매 프레임 UI 좌표로 투영한 위치입니다(`USoundHaloWidget`의 경우 캐릭터 위치와 카메라 회전 기준으로 방위를 재계산합니다). 화면 크기와 DPI를 반영하며 카메라 이동에도 캐릭터를 따라갑니다. 레거시 `USoundVisualizationWidget`은 소리별 최근 64개 엔벌로프 측정값을 그 소리 방향을 중심으로 ±25° 범위에 배치하며, 양끝은 기준 원으로 부드럽게 이어집니다. 소리 크기는 파형 높이에 반영하고 레거시 아이콘은 조용한 소리도 기본 52 크기로 유지합니다(`WaveformGain=12`는 기본 시각화 배율이며 오디오 볼륨을 바꾸지 않습니다).

마지막 가청 엔벌로프를 받은 뒤 `MarkerHoldSeconds=0.6` 동안 모양과 아이콘을 유지합니다. 이후 `MarkerFadeSeconds=0.8` 동안 smoothstep 곡선으로 파형 높이·투명도와 아이콘 크기·투명도를 줄이고 제거합니다. 새 소리가 들어오면 유지 시간을 다시 시작합니다. 측정 콜백에서 기록하므로 두 UI 갱신 사이에 끝난 짧은 소리도 보존됩니다. 유지 중에는 마지막 측정 피크를 사용하며, 표시 감쇠 때문에 낮은 소리가 선별 기준 아래로 떨어져 일찍 사라지지 않도록 감쇠 가중치를 중요도와 분리했습니다. 상위 K개 선별 규칙은 계속 적용되므로 더 중요한 소리가 생기면 유지 중인 소리도 교체될 수 있습니다. 모든 유지·감쇠가 끝나면 얇은 기준 원만 남습니다.

| 소리 종류 | 아이콘 배지·방향 파형 색상 |
| --- | --- |
| 총소리 | 빨강 |
| 폭발 | 주황 |
| 발소리 | 초록 |
| 문소리 | 파랑 |
| 대화 | 보라 |
| 경고음·사이렌 | 노랑 |
| 유리 깨짐 | 흰색 |
| 투척물 | 갈색 |
| 그 외 소음 | 청록 |
| 환경음·음악 | 분홍 |

원본 텍스처의 검은 선은 그대로 사용하고, 종류별 색상 원형 배지와 어두운 테두리를 뒤에 배치해 밝은 게임 화면에서도 아이콘을 구분합니다. 배지와 파형은 같은 색을 사용합니다. 벽이나 닫힌 문에 가려진 소리는 색상(hue)을 유지한 채 채도를 30%, 명도를 60%로 낮춰 회색빛으로 표시하므로 종류를 알아보면서도 가려진 상태를 구분할 수 있습니다. 기준 원 머티리얼은 투명도를 낮춰 방향 정보가 먼저 보이게 했습니다.

`main`의 맵·외부 액터·음원 파일은 변경하지 않았습니다. `AHNINTAE`의 `Game/Content/Ariel_NewMaterial` 10개 파일을 원본 그대로 가져왔습니다. `Ariel_WBP_Marker`의 `Image_Icon`, 원형 머티리얼과 아이콘을 네이티브 `SoundVisualizationWidget`에서 재사용합니다. 기존 `Image_Wave`의 반복 애니메이션은 숨기고 소리별 방향 파형을 직접 그립니다. 전체 화면 Blueprint `Ariel_WBP_SoundCompass`의 그래프는 수정하지 않았습니다.

## 중요도 선별

먼저 실제 가청 엔벌로프가 들어온 재생 인스턴스를 후보로 수집합니다. 일시정지·가상화된 소리는 새 측정을 반영하지 않으며, 직전에 가청 신호가 있었다면 유지·감쇠를 마친 뒤 사라집니다. 거리·가림을 적용한 보존 측정값이 `SourceThresholdDb`보다 작은 소리는 두 표시 조건에서 모두 제외합니다. 등록만 됐거나 재생되지 않은 소리를 임의의 크기로 표시하지 않습니다.

기본 점수식은 다음과 같습니다. 결과 범위는 0~1이며 UI에서는 0~100으로 표시합니다.

```text
거리 점수 = clamp(1 - 거리(m) / 20, 0, 1)
크기 점수 = clamp((추정 청취 dB + 60) / 60, 0, 1)
중요도 = 0.70 × 종류별 중요도 + 0.20 × 거리 점수 + 0.10 × 크기 점수
```

가중치를 변경하면 합계로 나누어 정규화합니다. 모든 가중치가 0이면 종류별 중요도를 사용합니다. 같은 점수에서는 재생 인스턴스 ID로 순서를 고정합니다.

| 종류 | 기본 중요도 |
| --- | ---: |
| 폭발 | 1.00 |
| 총소리 | 0.95 |
| 경고음·사이렌 | 0.90 |
| 유리 깨짐 | 0.80 |
| 발소리 | 0.75 |
| 대화 | 0.70 |
| 투척물 | 0.60 |
| 문소리 | 0.55 |
| 그 외 소음 | 0.35 |
| 환경음·음악 | 0.10 |

종류는 맵의 `SoundCategory` 등 제작자가 지정한 메타데이터로 구분합니다. 파형으로 소리 종류나 실제 위험을 인식하는 AI 분류기는 아닙니다. 프로젝트 실험에서 소리가 의미하는 위험·목표 관련성에 맞춰 이 값을 조정해야 합니다.

- **중요 소리 선별**: 중요도 `0.50` 이상 후보 중 상위 `3`개만 표시합니다. 기준을 넘는 소리가 없으면 아이콘을 표시하지 않습니다.
- **전체 소리 표시**: 동일한 가청 후보를 모두 표시합니다. 우선순위 정렬·종류·방향·아이콘 표현은 같습니다. 상위 6개만 요약 목록에 나오며, 원 위의 아이콘은 모든 후보를 표시합니다.

큰 환경음의 최대 기본 점수는 `0.37`이고, 조용하고 먼 총소리도 종류 점수만으로 `0.665`를 확보하므로 음량만으로 순위를 결정하지 않습니다. 선별 기능은 화면 정보만 바꾸며 실제 소리 재생에는 영향을 주지 않습니다.

## 방향·크기·신호의 의미

- **방향**: 실제 오디오 리스너의 수평 방향을 기준으로 앞 0°, 오른쪽 +90°, 왼쪽 -90°, 뒤 ±180°입니다. 카메라 회전에 맞춰 아이콘도 회전합니다.
- **거리**: 오디오 리스너부터 재생 위치까지의 3차원 거리(m)입니다. 원의 시각적 중심은 캐릭터이고 측정 기준은 엔진의 실제 오디오 리스너입니다.
- **크기**: 소리별 측정 엔벌로프의 보존 피크에 거리 감쇠 곡선과 가림 검사를 적용한 추정값입니다. 방향 파형 높이와 분석 화면의 막대에 반영합니다. 아이콘 기본 크기는 음량에 따라 축소하지 않고, 사라질 때만 줄입니다. 물리적인 음압(dB SPL)이 아니며 모든 믹서 효과를 포함하는 정확한 소리별 출력 측정값은 아닙니다.
- **가림**: 소리 Attenuation의 Occlusion이 켜져 있고 동일 Trace Channel로 벽·닫힌 문을 감지한 경우입니다.
- **방향 파형**: 해당 재생 인스턴스의 측정 엔벌로프 이력을 표시하는 양쪽 진폭 윤곽입니다. 시간별 크기 변화를 표현하며 실제 signed PCM 파형과는 다릅니다. 원 둘레 전체를 움직이지 않으며, 서로 다른 소리의 측정 이력을 섞지 않습니다.
- **F1 분석 파형**: 전체 출력 오디오의 최근 2,048 프레임에서 가장 강한 채널을 256개 점으로 축약합니다. 48 kHz에서 약 42.7 ms입니다. 원래 PCM 진폭을 사용합니다.
- **주파수**: 채널별 FFT로 분석한 32개 로그 대역입니다. Hann 창과 DC 제거를 적용합니다. 40 Hz~16 kHz 또는 Nyquist 범위이며, 낮은 대역은 창 길이에 따른 분해능 제한이 있습니다.
- **dBFS**: 전체 출력의 RMS 디지털 레벨입니다. 바닥값은 -80 dB입니다. 가장 강한 FFT 빈을 주요 주파수로 표시합니다.

아이콘과 방향 파형은 선별된 개별 소리 데이터, F1 파형·주파수는 전체 출력 데이터입니다. 선별에서 빠진 환경음과 등록하지 않은 게임 소리도 F1 전체 출력 분석에는 포함됩니다. 반대 위상 스테레오나 오른쪽 채널만 있는 소리가 단순 다운믹스로 사라지지 않도록 채널을 각각 분석합니다.

## 기존 맵에 연결된 소리

`SoundTestEmitter`의 반복음·랜덤 단발음·발소리, `SoundTestDoor`의 문 열기·닫기 소리와 `AmbientSound`가 자동으로 등록됩니다. 그 밖에 재생 중이고 거리 감쇠가 있는 모든 Audio Component(Blueprint 컴포넌트, `SpawnSoundAtLocation`·`SpawnSoundAttached`)도 0.1초마다 찾아 등록합니다. 종류는 사운드 에셋 이름으로 정합니다(`glass`·`window` → 유리 깨짐, `throw`·`bounce` → 투척물 등). 감쇠가 없는 2D 소리(UI·음악)는 방향이 없어 제외합니다. `PlaySoundAtLocation`은 컴포넌트를 만들지 않아 찾을 수 없으므로 `PlayVisualizedSound`로 바꿔야 하며, 0.1초보다 짧은 단발음은 놓칠 수 있습니다. 움직이는 반복음은 Audio Component 위치를 따라가며 단발음·발소리·문소리는 재생 시 위치를 유지합니다. 종료한 소리는 엔벌로프가 감쇠하며 사라집니다. 일시정지·가상화된 반복음은 재개를 위해 등록을 유지합니다.

이미 재생 중인 환경음은 엔벌로프 업데이트를 켜서 추적하며 재생을 다시 시작하지 않습니다. 오디오 스레드에서는 PCM 버퍼만 갱신하고 게임 스레드에서 초당 최대 30회 분석·소리 데이터를 갱신합니다. 캐릭터 투영 위치는 매 프레임 갱신해 화면 이동을 따라갑니다.

게임 실행에서 제거되는 에디터 전용 `MoveAreaPreview`를 기존 `OnConstruction`이 참조하던 충돌도 null 확인으로 수정했습니다.

## 조정 방법

`Game/Config/DefaultGame.ini`의 `[/Script/SoundCompass.SoundVisualizationSubsystem]` 설정에서 조정합니다.

| 설정 | 기본값 | 의미 |
| --- | ---: | --- |
| `DisplayMode` | ImportantOnly | 시작 표시 조건. AllAudible도 가능 |
| `MaxImportantSources` | 3 | 선별 표시 수, 1~8 |
| `ImportanceThreshold` | 0.50 | 선별 최소 점수, 0~1 |
| `SemanticWeight` | 0.70 | 의미 중요도 가중치 |
| `ProximityWeight` | 0.20 | 거리 가중치 |
| `LoudnessWeight` | 0.10 | 크기 가중치 |
| `ProximityRangeMeters` | 20 | 거리 점수가 0이 되는 거리 |
| `CategoryImportance` | 위 표 | 종류별 중요도 맵 |
| `SourceThresholdDb` | -60 | 두 조건 공통의 가청 후보 기준 |
| `MarkerHoldSeconds` | 0.60 | 마지막 가청 신호 후 모양·아이콘을 유지하는 시간 |
| `MarkerFadeSeconds` | 0.80 | 유지 후 크기·투명도를 부드럽게 줄이는 시간 |
| `MaxTrackedSources` | 128 | 동시 추적 인스턴스 수 제한 |

특정 `SoundTestEmitter`의 **Sound Test > Visualization > Visualization Importance**에 0~1을 지정하면 반복음·단발음의 종류별 기본값을 대체합니다. 기본값 -1은 자동 규칙입니다. 해당 액터의 발소리는 별도 Footstep 규칙을 사용합니다. API 등록에도 `ImportanceOverride`를 지정할 수 있습니다.

위젯의 `RingRadius`·`WaveformGain`으로 원 크기와 파형 배율, `WaveformArcDegrees`로 방향 범위(기본 50°, 10~120°), `IconSize`로 아이콘 크기(기본 52, 32~96)를 바꿀 수 있습니다. PlayerController Blueprint의 **Sound Compass**에서 네이티브 위젯의 자식 클래스를 지정해 조정하거나 자체 위젯으로 대체할 수 있습니다.

## Raycast 기반 실제 소리 감쇠

`RegisterAudioComponent`와 `PlayVisualizedSound`로 등록된 공간 음원에 Unreal의 native occlusion을 적용합니다. 청취자와 음원 사이를 line trace로 검사해 벽이나 닫힌 문이 경로를 막으면 실제 재생 음량과 저역 통과 필터를 조절합니다. 가림이 해제되면 원래 음량과 필터로 부드럽게 복원합니다. 기본값은 다음과 같으며 `Game/Config/DefaultGame.ini`의 `SoundVisualizationSubsystem` 섹션에서 바꿀 수 있습니다.

| 설정 | 기본값 | 용도 |
| --- | --- | --- |
| `bEnableRaycastOcclusion` | `True` | 가림 설정이 없는 공간 음원에 기본 감쇠 추가 |
| `OcclusionTraceChannel` | `ECC_Visibility` | 경로를 막는 충돌 채널 |
| `OccludedVolumeMultiplier` | `0.35` | 가려졌을 때 음량 배율, 약 −9.1 dB |
| `OccludedLowPassFrequencyHz` | `1500` | 가려졌을 때 고음역을 줄이는 필터 주파수 |
| `OcclusionInterpolationSeconds` | `0.15` | 가림 변화 시 보간 시간 |
| `OcclusionCheckIntervalSeconds` | `0.10` | 재생 중 경로 재검사 간격 |
| `bUseComplexOcclusionCollision` | `False` | 단순 충돌 사용, 필요 시 복잡 충돌로 변경 |

설정은 **등록 시** 적용됩니다. 소리가 시작되기 전에 연결하므로 짧은 단발음도 최초 재생부터 검사합니다. 이미 재생 중인 환경음도 재시작 없이 적용합니다. 기존 거리 감쇠·음량 배율을 유지하고, 거리 설정이 없는 소리에는 새로운 거리 falloff를 추가하지 않습니다. 음원에 `bEnableOcclusion`이 이미 켜져 있으면 해당 음원의 채널·음량·필터·보간 설정을 그대로 사용합니다. UI 소리와 공간화가 꺼진 음원에는 기본 감쇠를 추가하지 않습니다. 추적 해제 시 임시 설정을 복원합니다.

벽과 문 패널의 충돌 응답은 설정 채널에 **Block**이어야 합니다. `SoundTestDoor`의 문 패널은 Visibility를 막고, 이동만 제한하는 보조 Box는 Visibility를 무시하므로 열린 문으로 소리가 통과합니다. 단발음도 원래 소리를 낸 액터를 native 검사에서 제외해 문이 자기 자신의 문소리를 막지 않습니다.

`GetSourceFrames`의 `bOccluded`, `OcclusionGain`, `OcclusionLowPassHz`는 UI trace에서 얻은 **목표값**입니다. `EstimatedListenerLevel`은 거리와 가림 배율을 각각 한 번 적용한 추정값이며 중요도와 방향 파형 높이에 반영합니다. 실제 재생은 오디오 엔진에서 별도로 검사·보간하므로 전환 중에는 추정값과 잠시 차이가 날 수 있습니다. 전체 출력 PCM 분석은 감쇠 후 실제 소리입니다. 이 기능은 경로의 차단 여부를 검사하며, 벽 두께·재질·다중 반사·회절을 계산하지 않습니다. Unreal의 [공식 occlusion 설명](https://dev.epicgames.com/documentation/unreal-engine/sound-attenuation-in-unreal-engine)을 참고하세요.

Development 게임 콘솔에서 `SoundCompass.OcclusionTest`를 실행하면 장애물 생성·채널 무시·제거, 실제 오디오 스레드의 음량·필터, 재생 전/후 등록, 음원 자신의 충돌 제외, 기존 설정 보존과 복원을 검사합니다. `-SoundCompassExitAfterOcclusionTest`를 지정하면 검사 후 종료합니다. `SoundCompass.Dump` 로그에는 가림 배율과 필터 주파수도 출력됩니다.

## UI 담당자용 Blueprint API

`Get World Subsystem` → `SoundVisualizationSubsystem`을 사용합니다.

| API | 용도 |
| --- | --- |
| `Get Source Frames(PlayerController)` | 가청·유지·감쇠 중인 후보. 종류·각도·거리·크기·가림·OcclusionGain·OcclusionLowPassHz·중요도·VisualAlpha·EnvelopeHistory 포함 |
| `Select Source Frames(Candidates)` | 현재 표시 조건에 따라 후보 배열 선별 |
| `Get Visualization Frames(PlayerController)` | 가청 후보 수집과 선별을 한 번에 수행 |
| `Get Signal Frame()` | 전체 출력의 RMS·Peak·dBFS·주파수·Waveform·SpectrumDb·FrequenciesHz |
| `Toggle Display Mode()` | 전체 표시/중요 소리 선별 전환 |
| `On Visualization Updated` | 초당 최대 30회 데이터 갱신 알림 |
| `Register Audio Component(Audio, Category, SourceOwner, ImportanceOverride)` | 기존 재생 컴포넌트 등록. 가능하면 Play 전에 호출 |
| `Unregister Audio Component(Audio)` | 추적 해제 |
| `Play Visualized Sound(...)` | 분석을 연결한 뒤 공간 소리를 한 번 재생 |

`SourceId`는 재생 인스턴스마다 다릅니다. 동일 액터의 단발음이 겹쳐도 각 위치를 유지합니다. 선별 배열로 아이콘을 만들고, 각도를 라디안으로 바꿔 `X=sin(angle)*radius`, `Y=-cos(angle)*radius`로 캐릭터 투영 위치 주위에 배치하면 됩니다.

`VisualAlpha`는 유지 중 1, 감쇠 중 1→0인 표시 가중치입니다. `EnvelopeHistory`는 소리별 측정 이력이며 종료 후에도 보존합니다. 자체 Blueprint UI에서는 이 값을 크기와 투명도에 반영합니다. `SourceEnvelope`와 청취 레벨은 표시를 위해 보존한 측정 피크이며, 감쇠 가중치를 곱하기 전 값입니다. 추적을 명시적으로 해제하면 해당 UI도 제거됩니다.

## 외부 Sound Halo 오버레이 (`HaloOverlay/`, Windows)

`USoundHaloWidget`의 표시 규칙을 게임 밖으로 옮겨, 테두리 없는 창 모드의 임의의 PC 게임 위에 띄우는 분리형 프로세스 구성입니다. `SoundPresentation.h`와 `SoundImportancePolicy.h`는 UE 소스에서 직접 include해 공유합니다.

- **입력 및 분석기 (`HaloOverlay/analyzer/`)**: Windows 기본 출력 장치의 WASAPI 루프백(2ch 스테레오 또는 5.1/7.1 서라운드)을 1초 창 / 기본 0.1초 홉(`--hop`, CUDA 저지연 시 `0.05` 설정 가능)으로 분석합니다. 기본 분류기는 `EfficientAT mn10` 게임 헤드(`--classifier auto`)이며, 스테레오 방향 추정은 다중 음원 서브밴드 지원 GCC-PHAT + ILD/패닝 폴백(`--spatial gcc_phat`, 앞뒤 신뢰도 `fb = 0.0`이므로 앞뒤 거울 후보를 함께 표시), 5.1/7.1은 스피커 에너지 가중치로 360° 방위(`fb = 1.0`)를 계산합니다.
  - **하이브리드 SELD (`head_hybrid_seld`)**: CUDA 환경에서 `python -m halo_analyzer --input loopback --classifier head_hybrid_seld --spatial head_hybrid_seld --hop 0.05`를 지정하면 단일 패스로 `frame_stereo_seld`(50 ms SAD 게이트, 클래스별 방위·`dist_m`)와 `head_gpu_ensemble` 분류를 융합하며(`sad_max < sad_threshold` 구간은 앙상블 추론 생략), 경량 단독 모드(`--classifier frame_stereo_seld --spatial frame_stereo_seld`)도 지원합니다.
  - **v4 업그레이드 (`--streaming`, `--causal-frames`, `v2`, 7.1 하이브리드, `--spatial-tse`)**:
    - **인과적 스트리밍**: `--streaming --causal-frames 4`(200 ms 말단 50 ms 프레임 4개 슬라이싱 + 중앙값/히스테리시스 + 클래스 확정 전 방향 `pending` 마커)로 `collect_map` 180 s 스트리밍 F1 **0.6812**(단독 `frame_stereo_seld_v2` 홉 평균 **5.08 ms**)를 달성했습니다.
    - **스테레오 SELD v2 & 최강 하이브리드**: `frame_stereo_seld_v2`(`mn40_as_ext` Frozen-BN + 6ch FDY-ResNet + BiGRU + 2층 SDPA MHSA, CUDAGraph **3.97 ms**)가 `v1` 대비 `data_val` top1 `0.4492 → 0.4975`, `test2_binaural` `0.4594 → 0.4990`(multi `0.4781 → 0.5688`)으로 향상되었고, `head_strong_hybrid_seld`는 `v1` 다양성과 결합해 `test2_binaural` **0.6427** / macro-F1 **0.5535** / `az_s` **11.33°**를 유지합니다.
    - **7.1/5.1 하이브리드 & 실제 UE 적응**: `head_surround71_hybrid`는 물리 `surround_peaks + separate_surround_tf`와 앙상블·7.1 SELD를 결합해 `data71` 전체 정확도 **0.7133**(기존 휴리스틱 0.6717 대비 +4.16 pp)을 기록했고, `ue_solo2` Teacher pseudo-label(173/199) + `surround71/collect_train` 8ch 도메인 적응을 거친 `frame_surround71_seld_ue.pt`는 실제 8ch `surround71/collect_test` top1을 `0.2889 → 0.4222`(+13.33 pp)로 끌어올렸으며 120 s 실제 8ch UDP 리플레이 스모크에서 recall **0.8085**·방위 MAE **11.58°**를 확인했습니다.
    - **신경망 분리/TSE 및 폴백**: `--jss`(`jss_sep_sed.pt`) 및 `--spatial-tse`(`spatial_tse.pt`, 3.07M FiLM UNet, `k1=3.19 ms`, `val SI-SDR +10.36 dB`; `test2 multi`는 DSP `separate_stereo_tf` 0.7094가 우세해 선택 옵션으로 유지)는 모두 `HaloOverlay/training/weights/` 로컬 전용 가중치를 사용하며, 클린 체크아웃에서 로컬 대용량 가중치가 없을 경우 추적 가중치(`< 15 MB`, `HaloOverlay/analyzer/halo_analyzer/models/weights/`) 및 `NeuralSeparator` / DSP `separate_stereo_tf` / `head_efficientat_mn10_game`으로 안전하게 폴백됩니다.
- **UDP 메시지 규격 (`v = 1`)**: `127.0.0.1:47800`(기본 포트)으로 JSON 데이터그램을 전송합니다. 이벤트마다 `id`, `cls`(15종: `Alarm`, `Dog`, `Door`, `Explosion`, `Fire`, `Footstep`, `GlassBreak`, `Gunshot`, `Impact`, `Item`, `Reload`, `Throwable`, `Vehicle`, `Voice`, `Other`), `conf`, `az`(정면 0°, 오른쪽 +90°, 뒤 ±180°), `fb`, `dist_m`/`dist_bin`/`dist_src`, `elev_m`, `level`((dB + 60) / 60), 선택 `pending`(종류 확정 전 중립 방향 링 표시)을 포함합니다.
- **네이티브 오버레이 (`HaloOverlay/overlay/`)**: Win32(`WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE`) + Direct3D 11 + DirectComposition + Direct2D로 렌더링합니다. `halo_overlay.json` 기본값은 `port: 47800`, `monitor: 0`, `labels_hotkey: "Ctrl+Alt+L"`, `quit_hotkey: "Ctrl+Alt+Q"`, `view_pitch_degrees: 30.0`, `src: "model"`, `max_markers: 6`(스테레오 거울 마커 포함 3개 음원 아이콘 수용)입니다.
- **UE 정답 스트림 비교**: UE 콘솔 변수 `SoundCompass.ExternalOverlay 1`(포트 `SoundCompass.ExternalOverlayPorts`, 기본 `47800`)을 활성화하면 `SoundOverlaySender`가 약 30 Hz로 `src: "ue"`, `mode: "ground_truth"` 프레임을 송신합니다(오디오 리스너 기준 방위). 오버레이에서 UE 정답만 보려면 `halo_overlay.json`의 `"src"`를 `"ue"`로 변경하고, 모델 출력과 정답 비교는 `HaloOverlay/tools/record.py` 및 `compare_streams.py`(recall, precision, F1, fragmentation, 방위 MAE, dist_bin 정확도, 클래스별 지표 출력)를 사용합니다.

## 실험 비교와 검증

**B**로 전체 표시와 선별 표시를 같은 실행에서 비교하고 **V**로 시각화 없는 상태도 볼 수 있습니다. 실제 사용자 실험에서는 음원·위치·재생 순서·볼륨을 동일하게 준비하고 조건 순서를 교차 배치해야 합니다. 현재 맵에는 랜덤 이동·재생이 있으므로 단순히 서로 다른 실행을 비교하면 통제된 실험이 되지 않습니다. 탐지 정확도·방향 판단 시간·주관적인 정보 과부하 등을 평가할 수 있지만, 이번 구현에는 참가자 실험 결과가 없습니다.

검증된 항목:

- UE **5.8.2 / Mac Development Editor** 빌드 및 `SoundCompass.OcclusionTest`·`SoundCompass.SmokeTest` 통과(2026-10).
- UE **5.8.3 / Windows** 에디터에서 `Lvl_ThirdPerson` 머티리얼·소품 보강 및 음원별 25개 PIE 녹화 확인(2026-11).
- 표준 C++ 테스트 **47개**(`signal_analysis_test.cpp`) + 표시 테스트 **32개**(`sound_presentation_test.cpp`) Mac `clang++` 및 Windows MSVC(`/W4`) 통과.
- `HaloOverlay` Python 분석기·도구 `pytest` 및 C++ 오버레이 `cmake`/`ctest` Windows 통과.
- 참가자 대상 청취/인지 부하 실험은 아직 수행하지 않았습니다.

```powershell
# Windows: 독립 C++ 테스트 (VS 2022 Developer Command Prompt, 임시 폴더에 빌드)
cl /nologo /std:c++17 /EHsc /W4 /Fe:"%TEMP%\signal_analysis_test.exe" /Fo:"%TEMP%\signal_analysis_test.obj" Game\Tests\signal_analysis_test.cpp
%TEMP%\signal_analysis_test.exe
cl /nologo /std:c++17 /EHsc /W4 /Fe:"%TEMP%\sound_presentation_test.exe" /Fo:"%TEMP%\sound_presentation_test.obj" Game\Tests\sound_presentation_test.cpp
%TEMP%\sound_presentation_test.exe

# Windows: HaloOverlay Python & C++ 테스트
HaloOverlay\analyzer\.venv\Scripts\python.exe -m pytest HaloOverlay/analyzer HaloOverlay/tools -v
cmake -S HaloOverlay/overlay -B HaloOverlay/overlay/build
cmake --build HaloOverlay/overlay/build --config Release
ctest --test-dir HaloOverlay/overlay/build -C Release --output-on-failure
```

```sh
# Mac / clang++: 독립 C++ 테스트
clang++ -std=c++17 -O2 -Wall -Wextra -pedantic Game/Tests/signal_analysis_test.cpp -o /tmp/soundcompass-tests
/tmp/soundcompass-tests
clang++ -std=c++17 -O2 -Wall -Wextra -pedantic Game/Tests/sound_presentation_test.cpp -o /tmp/soundcompass-presentation-tests
/tmp/soundcompass-presentation-tests
```

Development 실행 콘솔의 `SoundCompass.Dump`는 후보의 중요도·위치·레벨과 선별 개수를 로그에 출력합니다. `SoundCompass.SmokeTest`는 기본 `USoundHaloWidget`과 레거시 `USoundVisualizationWidget` 모두를 지원하며 서로 다른 종류로 지정한 반복음 5개를 추가해 방향·선별·아이콘/라벨 전환을 검사하고 `Game/Saved/SoundCompassSmokeTest.png`를 저장합니다. 준비 2초·검사 4초·캡처 대기 3초 후 반복음을 멈추고 짧은 발소리를 한 번 재생합니다. 발소리 재생 객체가 끝난 뒤 유지·감쇠·제거를 검사하고 `Game/Saved/SoundCompassHold.png`와 `Game/Saved/SoundCompassFade.png`를 저장합니다. 종료 시 표시 조건과 이동/카메라 입력을 복원합니다. `-SoundCompassExitAfterSmokeTest` 명령줄 옵션을 쓰면 검사 후 게임이 종료됩니다.

첨부 미리보기는 실제 맵에서 검증음을 추가한 검사 화면입니다. 배포 폴더에는 엔진·생성된 빌드 캐시·Git 메타데이터가 포함되지 않습니다. 원본 출처 브랜치는 main `61eb93d`, UI `AHNINTAE` `4a73c7b`입니다.

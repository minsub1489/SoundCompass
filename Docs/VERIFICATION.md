# 검증 기록

## 발소리 개선 후속 실험 — 2026-12-05 (Asia/Seoul)

- 발소리 재학습에 이어 세 가지를 더 시도했습니다.
- HaloTest의 겹친 발소리 클립 269개를 학습에 추가: held-out mixed 발소리 3/68로 변화가 없었습니다(이전과 동일).
- 스펙트럼·엔벨로프 특징 + RandomForest 검출기: HaloTest의 다른 클래스 119개를 전부 발소리로 오탐해(맵 negative 오탐률 99%) 사용할 수 없었습니다.
- EfficientAT 백본 마지막 두 블록과 16클래스 분류기를 미세조정: val top-1 0.156, 합성 100장면 0.22, held-out mixed 68/68은 전부 Footstep으로 찍는 붕괴였습니다. HaloTest의 다른 클래스 119/119도 Footstep으로 오탐했습니다.
- 세 방법 모두 목표 맵의 발소리 문제를 해결하지 못했습니다. 기본 헤드는 이전 것으로 유지합니다. 실험 가중치는 `Saved/ModelEval/weights/heads/`, 수집·학습 스크립트는 `Saved/ModelEval/diagnosis/`에 남겼습니다.
- 원인은 소리가 겹치는 맵의 도메인과 발소리·다른 클래스 특징의 중첩으로 보입니다. 다음은 균형 잡힌 hard-negative 데이터로 이진 검출기를 만드는 쪽이 맞습니다.

## 발소리 재학습 실험 — 2026-12-05 (Asia/Seoul)

- HaloTest에서 발소리 정답 163개 중 모델이 Footstep으로 맞힌 것은 2개였습니다. 발소리 데이터를 늘리면 나아지는지 확인하기 위해 발소리 전용 맵(`/Game/Scratch/Lvl_FootstepTest`, Concrete/Gravel/Heels)을 만들어 5분 동안 루프백 오디오와 UE 정답을 기록했습니다.
- clean45 발소리 100개를 잘라 `collect_train`에 80개를 추가하고 EfficientAT mn10 게임 헤드를 다시 학습했습니다. 나머지 20개는 held-out 검증에 썼습니다.
- 합성 100장면: class_acc 0.396 → 0.422, macro F1 0.364 → 0.407, game test top-1 0.628 → 0.634, Wood 발소리 3/7 → 6/7. held-out 발소리는 8/20으로 같았습니다.
- 같은 HaloTest 오디오를 두 헤드가 동시에 분석한 A/B: 이전 헤드 recall 0.474, 지연 중앙 421 ms, 발소리 2/163; 재학습 헤드 recall 0.372, 지연 658 ms, 발소리 0/163.
- 깨끗한 발소리 데이터는 소리가 겹치는 HaloTest 믹스로 전이되지 않았습니다. 재학습 헤드는 채택하지 않았고 기본 헤드를 유지합니다. 재학습 가중치는 `Saved/ModelEval/weights/heads/efficientat_mn10_game_footstep.pt`에 실험용으로 남겼습니다.
- 다음 후보: HaloTest의 겹친 클립 자체로 미세조정, 클래스 prior·임계값 보정, 발소리 전용 검출기.

## 외부 분석기 분류기 비교 — 2026-12-05 (Asia/Seoul)

- 테스트 환경: `/Game/SoundTest/Lvl_HaloTest`(제자리에서 주변 소리를 확인하는 맵). 스테레오 출력, 48 kHz, 106초.
- 같은 순간의 루프백 오디오를 EfficientAT mn10 게임 헤드와 CLAP larger_general 게임 헤드가 동시에 분석했습니다. UE 정답 스트림은 별도 포트로 기록한 뒤 각 모델 기록과 합쳐 비교했습니다.
- 정답 소스 493개 중 41%가 발소리(Footstep 201)였고, 그다음이 Other 118, Throwable 46, Gunshot 34, Door 29, GlassBreak 27, Alarm 21, Explosion 16이었습니다.
- 같은 정답과 같은 오디오로 비교한 결과입니다.

| 모델 | recall | class_acc | 방위 MAE | 앞뒤 혼동률 | 지연 중앙 / p90 |
| --- | --- | --- | --- | --- | --- |
| EfficientAT mn10 + 게임 헤드 | 0.444 | 0.027 | 17.1° | 0.055 | 579 / 653 ms |
| CLAP + 게임 헤드 | 0.345 | 0.035 | 22.7° | 0.088 | 650 / 995 ms |

- 방위와 재현율은 EfficientAT가 앞섰습니다. 클래스 정확도는 둘 다 3% 수준이었습니다. 이 맵은 여러 소리가 겹쳐 울리고 정답 id가 소리마다 생기므로, 시간·방위만으로 짝을 짓는 비교 도구에서는 클래스 지표가 실제보다 낮게 나옵니다(추정). 그래도 발소리 201개 중 모델이 Footstep으로 맞힌 것은 두 모델 모두 3개뿐이었습니다.
- 합성 장면 100개에서는 CLAP의 class_acc가 0.448로 EfficientAT(0.396)보다 높았습니다. 그러나 이 게임 맵에서는 재현율·방위·지연이 모두 나빠 기본 분류기로 채택하지 않았습니다. CLAP은 `--classifier head_clap_general_game` 옵션으로 남깁니다.
- CLAP 백본(740MB, Apache-2.0)은 첫 실행 때 Hugging Face에서 받고, 헤드(0.5MB)는 저장소에 포함했습니다. EfficientAT 백본은 기존처럼 20MB를 받습니다.

## 사운드 테스트 맵 비주얼 개선과 음원별 작동 영상 — 2026-11-04 (Asia/Seoul)

- Unreal Engine 5.8.3 / Windows 에디터에서 `Lvl_ThirdPerson`을 수정했습니다. 맵 체크 결과는 오류 0회, 경고 0회입니다.
- 벽과 바닥 80개를 Poly Haven CC0 텍스처 기반 월드 투영 머티리얼(`M_SoundTest_Surface`)로 바꿨습니다. 반복 무늬가 보이지 않도록 회전·축소한 두 번째 샘플을 노이즈로 섞었고, 벽돌과 마루는 패턴 방향이 틀어지지 않도록 섞지 않았습니다.
- 맵 바깥 지면, Room 7 마당 울타리, 소품을 추가했습니다. 소품과 숨은 차단벽은 Visibility·Camera 채널을 무시하므로 Raycast 소리 감쇠 결과에는 영향을 주지 않습니다.
- 임시 도형이던 이미터 8개(개, 경찰차, 헬기, 폭발 2곳, 총소리 지점, 착암기, 2층 이웃 소음)의 메시를 교체하고, 사수 3명의 오른손(`hand_r`)에 권총 또는 소총을 붙였습니다.
- 음원마다 PIE를 새로 시작하고 시점을 좌우로 돌리며 SoundCompass HUD와 엔진 출력 오디오를 함께 녹화했습니다. 영상은 `Docs/Videos/`에 있으며 프레임은 약 6 fps, 길이는 12~20초입니다.
- 에디터 창이 포커스를 잃으면 오디오가 꺼지므로(`UnfocusedVolumeMultiplier=0.0`) 녹화 중에는 에디터를 전면에 두었습니다.
- 자동화 테스트(`SoundCompass.OcclusionTest`, smoke test)는 이번에 다시 실행하지 않았습니다.

| 영상 | 음원 |
|---|---|
| 01 | Room 1 빗소리·교통 앰비언스 |
| 02 | Room 2 대화 |
| 03~05 | Room 3 발소리(콘크리트, 자갈, 하이힐) |
| 06~08 | Room 4 권총 단발, 소총 연사, 순간이동 총소리 |
| 09 | Room 5 폭발 |
| 10~11 | Room 6 군중(밀집, 웅성거림) |
| 12~15 | Room 6 개, 헬기, 경찰 사이렌, 광장 사수 |
| 16~18 | Room 6 서쪽 착암기, 자갈 발소리, 구석 폭발 |
| 19~20 | Room 6 부스 대화, 안전실 문 |
| 21~23 | Room 7 1층 구급상자, 1층에서 듣는 2층 발소리와 소음 |
| 24~25 | Room 7 유리창 파손, 옥상 투척물 |

## Raycast 소리 감쇠 — 2026-10-13 (Asia/Seoul)

- 기준 브랜치: `codex/directional-sound-ui` / `c70943b`. 최신 `main` 커밋 `c551f2a`는 문서 변경으로, 최신 게임 기능을 가진 브랜치에서 이어서 구현했습니다.
- Unreal Engine 5.8.2 / SoundCompassEditor / Mac / Development 빌드 성공.
- 기존 표준 C++ 검사: 신호·중요도 47개, 방향 표시·유지·감쇠 32개 모두 통과.
- 기존 맵의 실제 게임 실행: 출력 PCM·방향·HUD·중요도 선별·짧은 발소리 유지·감쇠 회귀 검사 통과.
- `SoundCompass.OcclusionTest`: 실제 오디오 스레드의 재생 gain·필터를 읽어 검사. 재생 전 등록과 이미 재생 중인 음원 등록 모두 통과.
- 기존 거리 설정·볼륨·명시적 occlusion 보존, UI·비공간 음원 제외, 중복 등록, 기본 감쇠 비활성화, 추적 해제 시 설정 복원 검사 통과.
- 벽·문과 동일한 Visibility 차단용 Box, 채널 무시, 제거, 소리 발생 액터 자신의 충돌 제외 검사 통과. UI 추정 배율은 가림 감쇠를 한 번만 반영.
- Windows 빌드와 참가자 평가는 이번 검증에 포함되지 않음.

```text
SoundCompass occlusion stage: clear PASS nativeGain=1.000 lateGain=1.000 lowpass=20000Hz frameGain=1.000
SoundCompass occlusion stage: blocked PASS nativeGain=0.350 lateGain=0.350 lowpass=1500Hz frameGain=0.350
SoundCompass occlusion stage: channel-ignore PASS nativeGain=1.000 lateGain=1.000 lowpass=20000Hz frameGain=1.000
SoundCompass occlusion stage: removed PASS nativeGain=1.000 lateGain=1.000 lowpass=20000Hz frameGain=1.000
SoundCompass occlusion test: PASS
SoundCompass smoke test: PASS audio=1 direction=1 hud=1 priority=1 baseline=1 characterCenter=1 diagnostics=1 categoryRules=1 readableIcons=1 candidates=6 selected=3 RMS=0.03885 rate=48000 channels=2
SoundCompass retention test: PASS hold=1 fade=1 removed=1
```

위 결과는 제어된 런타임 검사이며, 벽 재질·회절을 포함한 물리적 음향 시뮬레이션이나 청취 실험 결과는 아닙니다.

## 방향 파형과 표시 유지·감쇠 — 2026-10-05

- 검증일: 2026-10-05 (Asia/Seoul)
- 엔진: Unreal Engine 5.8.2
- 빌드: SoundCompassEditor / Mac / Development — Succeeded
- 신호 및 중요도 계산: 47 checks passed
- 방향 범위 및 표시 유지·감쇠: 32 presentation checks passed
- 방향 파형: 소리별 엔벌로프 이력, 기본 50° 고정 범위
- 표시 수명: 마지막 가청 측정 후 0.6초 유지 + 0.8초 smoothstep 감쇠
- 아이콘: 기본 52 크기, 종류별 색상 배지, 배지 테두리도 함께 감쇠
- 실제 게임 실행: 기존 main 맵, 1440×900 화면, 실제 출력 오디오 48 kHz / 2채널
- main 기존 Content 파일 변경 없음. UI 파일 10개는 origin/AHNINTAE의 Git blob과 일치.

```text
SoundCompass smoke test: PASS audio=1 direction=1 hud=1 priority=1 baseline=1 characterCenter=1 diagnostics=1 categoryRules=1 readableIcons=1 candidates=6 selected=3 RMS=0.03116 rate=48000 channels=2
SoundCompass priority check: important=0.908 envelope=0.0050; ambience=0.311 envelope=0.0350
SoundCompass controlled source: angle=90.00 distance=1.500m
SoundCompass retention stage: hold PASS stopped=1 alpha=1.000 samples=9
SoundCompass retention stage: fade PASS stopped=1 alpha=0.726 samples=9
SoundCompass retention test: PASS hold=1 fade=1 removed=1
```

검증 화면은 [동시 소리·색상 아이콘](SoundCompass-preview.png), [짧은 발소리 유지](SoundCompass-hold.png), [짧은 발소리 감쇠](SoundCompass-fade.png)입니다. 반복음에 총소리·폭발·발소리 종류를 지정한 제어된 검사 화면이며, 참가자 평가 결과는 아닙니다. 유지·감쇠 검사는 실제 짧은 발소리를 한 번 재생하고 오디오 컴포넌트가 종료된 상태에서 확인했습니다. 다른 맵 소리가 계속 재생되어도 해당 소리의 이력과 감쇠는 독립적으로 유지됩니다.

Windows 빌드 및 패키징은 이번 검증에 포함되지 않았습니다.

프로젝트 ZIP에는 소스·설정·맵·음원·UI·문서가 포함되며, Git 메타데이터와 생성된 빌드 파일은 제외합니다.

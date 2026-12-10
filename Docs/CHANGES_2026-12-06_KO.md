# SoundCompass 통합·개선·확장 변경 내역 정리

- **작업일**: 2026-12-06 (Asia/Seoul)
- **로컬 저장소 위치**: `/Users/minsub/Documents/SoundCompass/SoundCompass`
- **작업 브랜치**: `integration/full-upgrade-2026-12-06` (`main` `6a1a818` + `origin/pine/integration-2026-11-30` `105d9ad` 무충돌 병합 기반)
- **참고 문서**: `게임공학_중간발표.pptx`, `MODEL_EXPERIMENTS_KO.pdf`, `SoundCompass_Stereo_Icon_Report.pdf`, `Docs/HALO_OVERLAY_E2E_KO.md`, `Docs/VERIFICATION.md`

---

## 1. 브랜치 통합 (저장소 구조 단일화)

| 구분 | 변경 전 | 변경 후 |
| --- | --- | --- |
| `main` vs `pine/integration-2026-11-30` | 분기(Diverged: ahead 38 / behind 19) — `main`에는 `WebTestbed`만, 통합 브랜치에는 `HaloOverlay`·`SoundOverlaySender`만 존재 | `integration/full-upgrade-2026-12-06` 브랜치에서 `origin/pine/integration-2026-11-30`을 `main`에 **충돌 없이 병합**하여 UE 프로젝트 + `WebTestbed` + `HaloOverlay` 단일 트리 구성 |

---

## 2. `HaloOverlay/analyzer` (Python 분석기) 변경 사항

### 2.1 7.1 배경음 에너지 차감 (Excess-Energy 방향 추정)
- **파일**: `HaloOverlay/analyzer/halo_analyzer/surround.py`, `pipeline.py`
- **문제**: 지속적인 배경음·BGM(특히 정면 채널에 에너지가 실린 경우)이 1초 창 에너지 벡터를 오염시켜 뒤쪽/측면 소리의 방위를 정면 쪽으로 끌어당김.
- **변경**:
  - `SurroundBackground` 클래스를 추가해 스피커별·주파수 대역별(24밴드) 이동 중앙값 배경 에너지 바닥을 추적.
  - `surround_peaks(..., background=...)`가 배경 바닥을 차감한 초과 에너지(excess energy)로 방위 피크를 계산하도록 확장(신호가 바닥 이하일 때는 기존 방식으로 안전 폴백).

### 2.2 강한 신규 온셋 재트리거(Re-trigger) & 클래스 히스테리시스
- **파일**: `HaloOverlay/analyzer/halo_analyzer/gate.py`, `pipeline.py`
- **문제**: `SoundCompass_Stereo_Icon_Report.pdf`에서 확인된 것처럼 배경 변화가 온셋 게이트를 먼저 열면 0.5초(`onset_grace_s`) 동안 실제 목표 소리가 들어와도 `onset_t`가 갱신되지 않음. 또한 분류 점수가 임계값 경계에서 1홉만 흔들려도 트랙이 끊김.
- **변경**:
  - `OnsetGate.update_rise()` 추가(상승 폭 `rise_db` 반환). `AnalyzerConfig.retrigger_margin_db`(기본 `analyzer.json`: `6.0 dB`) 이상 강한 신규 온셋이 들어오면 유예 기간 중에도 `onset_t`와 창을 즉시 재설정.
  - `ClassGate.passes_tracked()` 및 `maintain_ratio`(`0.75`) 추가: 이미 추적 중인 클래스는 진입 임계값보다 25% 낮은 유지 임계값을 적용해 깜빡임 방지.

### 2.3 트랙 코스팅(TTL) 및 중립(`Unknown`) → 클래스 승격 추적
- **파일**: `HaloOverlay/analyzer/halo_analyzer/tracker.py`
- **문제**: `HALO_OVERLAY_E2E_KO.md`에서 같은 소리가 반복 재검출되어 Precision이 24.6%에 그쳤고, 재발급된 `id`가 `LevelDistance` 기준을 중복 오염시킴.
- **변경**:
  - `Tracker(max_gap_deg=20.0, ttl_hops=...)`에 `ttl_hops`(운영 설정 `2`홉 = 0.2초) 코스팅을 추가해 일시적 드롭아웃 동안 동일 트랙 `id`와 거리 구간을 유지.
  - 2단계 표시에서 `Unknown` 트랙이 확정 클래스로 바뀔 때 각도 오차(`20°`) 이내면 새 트랙을 만들지 않고 **기존 `id`를 그대로 승격(promote)**.

### 2.4 2단계 "방향 우선 표시(Direction-First)" 파이프라인 & 프로토콜 확장
- **파일**: `HaloOverlay/analyzer/halo_analyzer/protocol.py`, `pipeline.py`, `__main__.py`
- **근거**: `MODEL_EXPERIMENTS_KO.pdf`(첫 아이콘 정답률 0.47) 및 `SoundCompass_Stereo_Icon_Report.pdf`(깨끗한 조건 첫 오표시 26→16건 감소).
- **변경**:
  - `CLASSES`에 중립 상태 `"Unknown"` 추가, `Event`에 선택 필드 `stage` (`"direction" | "classified"`) 및 `muffled` (`0.0..1.0`) 추가(미사용 시 기존 v1 JSON 키와 100% 동일).
  - `direction_first=True` (또는 CLI `--direction-first`) 시: 온셋 즉시(`class_delay_s` 이전에도) 방향 정보만으로 `"Unknown"`(`stage="direction"`)을 송신하고, 동일 클래스가 `confirm_threshold`(`0.65`) 이상을 `confirm_hops`(`2`회) 연속 통과하면 해당 트랙을 확정 클래스(`stage="classified"`)로 승격.
  - CLI `--hop` 옵션 추가(예: `--hop 0.05`로 50 ms 홉 실행 가능).

### 2.5 콜드 스타트 2.8초 정지 제거 & 리샘플러 캐싱
- **파일**: `HaloOverlay/analyzer/halo_analyzer/__main__.py`, `models/head_efficientat_mn10_game.py`
- **변경**:
  - `head_efficientat_mn10_game.Adapter`가 샘플레이트별 `torchaudio.transforms.Resample` 인스턴스를 캐싱하고 `warmup()` 메서드 제공.
  - `__main__.py` 시작 시 스트림 클록을 열기 전에 `warmup_models()`로 더미 추론 2회를 선행 실행(`--no-warmup`으로 비활성화 가능)해 첫 사운드 2.8초 멈춤 제거.

### 2.6 차폐/가림(Muffled) 스펙트럼 힌트 & 본인 소리 억제 옵션 & 설정값 튜닝
- **파일**: `HaloOverlay/analyzer/halo_analyzer/distance.py`, `pipeline.py`, `analyzer.json`
- **변경**:
  - `muffled_score(window, sr, cutoff_hz=1500.0)` 추가: UE 및 `WebTestbed`의 차폐 저역통과 필터(`1,500 Hz`)를 기준으로 `2~8 kHz` 대 `150~1,500 Hz` 에너지 비를 계산해 `0.0(선명) ~ 1.0(가려짐)` 스코어 송출.
  - `suppress_self_center_db`, `suppress_self_cone_deg` 옵션 추가(필요 시 정면 초근거리 플레이어 본인 사격/발소리 억제 가능, 기본 비활성 `null`).
  - 비어 있던 `analyzer.json`의 `reference_db`(10개 주요 클래스 초기 기준 dBFS)와 `class_thresholds`(게임 헤드 기준 클래스별 임계값) 채움 → 게임 시작 직후 첫 3개 소리부터 거리 구간(`dist_bin`) 즉시 표시.

---

## 3. `HaloOverlay/overlay` (C++20 Windows 오버레이) 변경 사항

### 3.1 프로토콜·트랙 승격·스테레오 모드·중요도 필터
- **파일**: `Protocol.h`, `Protocol.cpp`, `Scene.h`, `Scene.cpp`
- **변경**:
  - `kClasses`에 `"Unknown"` 추가, 선택 필드 `stage` (`EventStage::Direction | Classified`) 및 `muffled` (`0..1` 클램핑) 파싱.
  - `Scene::Apply()`에서 `"Unknown"` 트랙이 동일 `senderId` 또는 `mergeDegrees` 이내의 확정 클래스로 갱신될 때 기존 트랙 `key`·`onset`·`trail`을 유지한 채 **인플레이스 승격**.
  - `StereoMode::LeftRightOnly` 추가(`"stereo_mode": "left_right"`): 스테레오 입력(`fb < 0.5`)에서 앞/뒤 미러 마커 2개를 중복 생성하지 않고 좌/우(`±90°` 또는 정면 `0°`) 단일 큐로 표시.
  - `importantOnly` / `minImportance`(`0.50`) 필터 추가(UE 버전의 `B` 키 기능과 일관성 확보; `"Unknown"` 방향 우선 마커는 항상 유지).

### 3.2 누락 아이콘 7종 제작 & 색각 이상(접근성) 팔레트 프리셋 & 차폐 표시
- **파일**: `Classes.h`, `Painter.h`, `Painter.cpp`, `HaloOverlay/overlay/icons/*.png`
- **변경**:
  - 기존 파형 폴백으로 처리되던 6개 클래스 + 중립 상태용 512×512 RGBA 흑백 실루엣 아이콘 7종 생성 및 연결:
    - `Reload.png`, `Voice.png`, `Item.png`, `Dog.png`, `Fire.png`, `Impact.png`, `Unknown.png`
  - `Palette` 프리셋 5종(`default`, `deuteranopia`, `protanopia`, `tritanopia`, `high_contrast`)을 `Classes.h`에 구현(Okabe-Ito 기반 적록·청황 색맹 안전 색상).
  - `Painter.cpp`의 `StyledColorOf()`: `muffled >= 0.35`일 때 UE 인게임 차폐 회색조와 동일하게 채도·명도를 낮추고, 라벨 표시 시 `(Muffled)` 표기, `"Unknown"` 방향 우선 단계는 `"Sound"`로 표시.

### 3.3 정적 거리 링 `ID2D1PathGeometry` 캐싱 (그리기 CPU 시간 최적화)
- **파일**: `Painter.h`, `Painter.cpp`
- **문제**: 기존 `Painter::Paint()`가 매 프레임마다 4개 정적 거리 링(5m, 15m, 30m, 40m+)의 480개 세그먼트마다 `CreatePathGeometry` COM 객체를 새로 생성·파괴해 평균 1.3 ms(최대 4.9 ms) CPU 시간이 소요됨.
- **변경**: `BuildLoopGeometry()` + `RebuildRangeRingCache()`를 도입해 정적 거리 링의 그림자·채움·외곽선 `ID2D1PathGeometry`와 라벨 좌표를 캐싱하고, 해상도·DPI·`viewPitchDegrees`가 바뀔 때만 재생성.

### 3.4 런타임 단축키 확장 & 설정 검증
- **파일**: `Config.h`, `Config.cpp`, `main.cpp`, `halo_overlay.json`
- **변경**:
  - `toggle_hotkey` (기본 `Ctrl+Alt+V`): 오버레이를 종료하지 않고 즉시 숨김/복원(UE `V` 키 대응).
  - `mode_hotkey` (기본 `Ctrl+Alt+B`): 중요 소리 선별 ↔ 전체 소리 표시 실시간 전환(UE `B` 키 대응).
  - `halo_overlay.json`에 `stereo_mode`, `palette`, `important_only`, `min_importance`, `toggle_hotkey`, `mode_hotkey` 항목 추가 및 `Config.cpp` 유효성 검증·폴백 처리 완료.

---

## 4. `HaloOverlay/tools` (평가 도구 & 원클릭 런처) 변경 사항

### 4.1 비교 평가 도구 고도화 (`compare_streams.py`)
- **파일**: `HaloOverlay/tools/compare_streams.py`, `test_compare.py`
- **변경**:
  - **거리 구간 정확도(`dist_bin_acc`, `n_dist_pairs`)** 및 **Precision(`precision`)** 지표 추가.
  - **2단계 표시 지연 분리 측정**: 첫 방향 표시 지연(`direction_latency_ms_median`)과 최종 클래스 확정 지연(`latency_ms_median`, `latency_ms_p90`)을 각각 계산.
  - `--truth-src webtestbed` 옵션 추가로 `WebTestbed`가 내보낸 정답 JSONL 스트림을 그대로 평가 가능.
  - `--per-class` 옵션으로 클래스별 recall/accuracy 표 출력.

### 4.2 통합 원클릭 런처 추가
- **파일**: `HaloOverlay/tools/launcher.py`, `HaloOverlay/launch_halo.bat`, `test_tools.py`
- **기능**: 분석기(`halo_analyzer`) + 오버레이(`HaloOverlay.exe`) + 선택적 녹화기(`record.py`)를 한 번에 실행하고, 한쪽 종료 또는 `Ctrl+C` 시 모든 자식 프로세스를 깔끔하게 정리. `--direction-first`, `--hop`, `--device`, `--stats`, `--record` 옵션 지원.

---

## 5. `WebTestbed` (사용자 실험용 3D 테스트 게임) 변경 사항

### 5.1 7.1 배경음/BGM 공간 편향 버그 수정
- **파일**: `WebTestbed/src/audio/engine.js`
- **문제**: 7.1 출력에서 `startBed()`가 환경음·BGM을 `FL(0)`·`FR(1)`에만 연결해 `HaloOverlay`의 방향 피크를 정면(`0°`)으로 왜곡시킴.
- **변경**: L 채널을 `FL(0), BL(4), SL(6)`에, R 채널을 `FR(1), BR(5), SR(7)`에 각각 `1/√3` 이득으로 균등 분산(총 전력 동일, 순수 방향 벡터 0).

### 5.2 정량 사용자 실험 지표(반응 시간·유예 대응률) 및 정답 JSONL 로그 추가
- **파일**: `WebTestbed/src/round.js`, `bots.js`, `main.js`, `results.js`, `ui.js`
- **변경**:
  - **소리 반응 시간(Time-to-Orient)**: 화면 밖 봇이 사격·칼 휘두르기·근거리 발소리를 낸 시점부터 플레이어 시야가 해당 봇 방향(±30°)으로 돌아올 때까지의 시간(ms)을 측정해 평균(`mean_orient_ms`), 중앙값(`median_orient_ms`), 표본 수(`orient_samples`)를 CSV에 기록.
  - **10초 유예 구간 대응률**: 봇의 비치사 유예 공격 시작(`grace_engagements`) 대비 유예 종료 후 피격 없이 처치하거나 회피해 순찰로 되돌린 횟수(`grace_survived`)를 CSV에 기록.
  - **정답 이벤트 로그(JSONL) 내보내기**: 모든 인게임 소리의 리스너 기준 방위(`az`), 거리(`dist_m`, `dist_bin`), 고도(`elev_m`), 차폐 여부(`muffled`), 오버레이 매핑 클래스(`cls`)를 `HaloOverlay` 호환 JSONL(`src: "webtestbed"`)로 기록하고 결과 화면에서 **"이벤트 로그(JSONL) 저장"** 버튼으로 다운로드 가능.

---

## 6. 자동화 테스트 및 빌드 검증 결과 (macOS 환경)

| 모듈 | 실행 명령 / 테스트 대상 | 결과 |
| --- | --- | --- |
| `HaloOverlay/analyzer` | `pytest HaloOverlay/analyzer -q -rs` (기존 + 신규 `test_upgrades.py` 10개) | **87 passed, 2 skipped** (`HaloOverlay/training`, Windows Core Audio) |
| `HaloOverlay/tools` | `unittest discover -s HaloOverlay/tools` (기존 + `dist_bin`/2단계/런처 테스트) | **12 passed (OK)** |
| `HaloOverlay/overlay` (C++20) | `clang++ -std=c++20 -Wall -Wextra` (`test_protocol`, `test_geometry`, `test_scene`) | **전항목 PASS (경고 0)** |
| UE 독립 C++ 테스트 | `Game/Tests/signal_analysis_test.cpp`, `Game/Tests/sound_presentation_test.cpp` | **47 + 32 checks PASS** |
| `WebTestbed` | `npm test` (Vitest 13개 파일) & `npm run build` (Vite 프로덕션 번들) | **69 passed / 빌드 성공** |

---

## 7. Windows PC에서 추가로 확인·실행할 항목 (하드웨어/OS 의존)

현재 작업 환경(macOS)에서는 Win32/Direct2D 컴파일, WASAPI 7.1 루프백, RTX GPU 게임 동시 실행이 불가능하므로 Windows 환경에서 아래 명령을 실행해 최종 수치를 갱신하면 됩니다.

1. **C++ 오버레이 Release 빌드 및 `ctest` (7/7 + 신규 `test_config` 검증)**
   ```powershell
   cmake -S HaloOverlay/overlay -B HaloOverlay/overlay/build -A x64
   cmake --build HaloOverlay/overlay/build --config Release
   ctest --test-dir HaloOverlay/overlay/build -C Release --output-on-failure
   ```
2. **정적 링 캐싱 적용 후 그리기 CPU 시간 재측정 (`PERF_KO.md` 갱신)**
   ```powershell
   HaloOverlay/overlay/build/Release/HaloOverlay.exe --selftest-window --stats
   Get-Content HaloOverlay/overlay/build/Release/halo_stats.log
   ```
3. **원클릭 런처로 2단계 방향 우선 모드 + 녹화 동시 테스트 (`WebTestbed` 또는 실제 게임)**
   ```powershell
   .\HaloOverlay\launch_halo.bat --direction-first --hop 0.05 --stats --record session_live.jsonl
   ```
4. **녹화 세션 정확도·지연·거리 구간 비교 (`compare_streams.py`)**
   ```powershell
   py -3.12 HaloOverlay/tools/compare_streams.py session_live.jsonl --truth-src webtestbed --per-class
   ```
5. **육안 및 FPS 하락 확인**: 테두리 없는 창 모드 게임(PUBG / `WebTestbed`)에서 클릭 통과, 포커스 유지, `Ctrl+Alt+V`(숨김)/`Ctrl+Alt+B`(중요도 모드)/`Ctrl+Alt+L`(라벨) 동작 및 평균 FPS 하락(목표 ≤5%) 측정.

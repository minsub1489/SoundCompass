# HaloOverlay 그리기 성능 측정

측정일: 2026-11-30. 작업 트리 HEAD `2ace843` 기반, Release 빌드.

## 목적

`Painter::Paint`가 프레임마다 쓰는 CPU 시간의 평균과 최댓값을 잰다. 전체 프레임 시간이 아니라 그리기 호출 한 번의 시간이며, `Present` 대기(vsync)와 메시지 수신 비용은 포함하지 않는다.

## 방법

`--selftest-window`와 `--stats`를 함께 주면 `SelfTestWindow`가 실제 스왑체인 위에 고정 장면 180프레임을 그린다. 이 경로는 전체 화면 오버레이를 방치하지 않고 끝나며, 결과는 평소 `--stats`와 같은 형식으로 `halo_stats.log`에 남는다. 측정 장면은 Gunshot, Footstep, Door, Explosion 네 마커이고, 각각 거리와 방위가 다르며 아이콘과 링을 모두 그린다. 라벨은 끈 상태다.

```powershell
# 3회 실행, halo_stats.log에 누적
1..3 | ForEach-Object {
    Start-Process -FilePath "HaloOverlay/overlay/build/Release/HaloOverlay.exe" `
        -ArgumentList "--selftest-window","--stats" -Wait -PassThru
}
Get-Content "HaloOverlay/overlay/build/Release/halo_stats.log"
```

측정 환경:

- CPU: AMD Ryzen 9 9900X (12코어)
- GPU: NVIDIA GeForce RTX 4070 Ti SUPER, 드라이버 32.0.16.1088
- 모니터: 2560x1440 주 모니터, 벤치마크는 리사이즈 전 전체 크기에서 실행
- OS: Windows, MSVC 19.44, CMake 4.0.1, Visual Studio 17 2022 x64
- DPI 배율: 실행 시 `GetDpiForWindow` 값 사용(측정 로그에는 배율을 따로 남기지 않음)

## 결과

| 실행 | 프레임 | paint_ms_mean | paint_ms_max |
|---|---:|---:|---:|
| 1 | 180 | 1.317 | 4.893 |
| 2 | 180 | 1.290 | 4.937 |
| 3 | 180 | 1.318 | 4.605 |

세 번의 평균은 약 1.29~1.32 ms, 최댓값은 4.6~4.9 ms였다. 최댓값은 첫 프레임의 셰이더/리소스 준비와 OS 스케줄링이 섞인 값이라 평균보다 변동이 크다. 60 Hz 예산 16.7 ms 안에 들어간다.

## 한계

- 이 수치는 `--selftest-window`의 합성 장면이다. 실제 분석기 메시지 파싱, UDP 수신, 4개를 넘는 마커, 라벨 표시는 포함하지 않는다.
- `Present`가 vsync를 기다리는 시간은 제외했다. 실제 화면에서는 60 Hz로 제한된다.
- 측정 PC 한 대의 결과다. 다른 GPU나 4K 모니터에서는 달라질 수 있다.
- 정상 실행의 `--stats`는 10초마다 같은 형식으로 `halo_stats.log`에 기록하므로, 게임 중 측정은 그 경로로 한다.

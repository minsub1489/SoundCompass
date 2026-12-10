# SoundCompass 스테레오 출력 아이콘 실험

- 작성 김민섭 · 2026-12-01
- 자산 기준 [SoundCompass ca8c484](https://github.com/minsub1489/SoundCompass/commit/ca8c4847ddd49b5e5022b83099c141668cf934c5)
- 스테레오 디지털 혼합 PCM 리플레이 실험. 실제 출력 장치나 UE 실시간 HUD 측정이 필요한 경우 별도 실행이 필요하다.

## 표시 예시 보기

압축을 풀고 `icon_replay.html`을 브라우저에서 연다. 재생을 누르면 동일한 스테레오 발소리를 기준으로 두 표시 규칙의 첫 마커가 나타난다. WAV와 추론 로그가 HTML에 포함되어 인터넷 연결 없이 실행된다.

## 수치 재생성

Python 3.9~3.12 환경에서 이 폴더를 열고 실행한다.

```sh
python3 -m pip install -r requirements.txt
python3 experiment.py
```

`input/`에 제공된 WAV는 48 kHz 16비트 원본 PCM이다. UE 5.8.2의 Oodle 디코더와 UEWavComp로 프로젝트 SoundWave에 저장된 음원 payload를 복원했다. 각 WAV의 SHA-256과 검증 폴드는 `results/assets.csv`에서 확인할 수 있다. 음원 출처는 `AUDIO_CREDITS.md`를 참고한다.

## 결과 파일

| 파일 | 내용 |
| --- | --- |
| results/trials.csv | 240회 × 2개 표시 규칙. 시간은 목표 소리 시작 기준이고, 음수는 목표 시작 전에 발생한 첫 검출 또는 표시다. |
| results/controls.csv | 목표를 섞기 전 배경 160회와 완전 무음 80회. 각 클립 길이는 2초다. |
| results/scores.csv | 첫 검출 이후 50 ms 간격의 1순위 분류 결과와 모델 점수. |
| results/assets.csv | 목표 음원의 파일, 유형, 원본 그룹, 평가 폴드, SHA-256. |
| results/summary.json | 표·그림에 사용한 요약 통계와 예시의 이벤트 시각. |
| results/icon_replay.wav | 재현 화면이 재생하는 스테레오 혼합 PCM. |

# 제3자 고지

HaloOverlay에 포함했거나 실행할 때 쓰는 제3자 코드·모델·이미지의 출처와 라이선스입니다. 저장소에서 확인한 사실만 적었고, 저장소에 근거가 없는 항목은 **확인 필요**로 표시했습니다. 이 문서는 법률 검토를 대신하지 않습니다.

## EfficientAT

- 위치: `HaloOverlay/analyzer/halo_analyzer/models/efficientat/`
- 원본: <https://github.com/fschmid56/EfficientAT>
- 라이선스: MIT
- 저작권 표시: Copyright (c) 2022 Florian Schmid
- 라이선스 전문은 같은 폴더의 `LICENSE`에 있습니다.
- `preprocess.py`에는 CPJKU/kagglebirds2020 커밋에서 적응했다는 주석이 있고, `model.py`와 `utils.py`에는 pytorch/vision과 tensorflow/models의 구현을 참고했다는 주석이 있습니다. 해당 원본들의 라이선스 파일은 이 폴더에 함께 들어 있지 않습니다. **확인 필요**

```text
MIT License

Copyright (c) 2022 Florian Schmid

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### mn10 사전학습 가중치

- 파일: `mn10_as_mAP_471.pt`(약 20 MB). 저장소에 포함하지 않고 첫 실행 때 EfficientAT GitHub 릴리스 v0.0.1에서 내려받습니다. 다운로드 주소는 `halo_analyzer/models/efficientat/model.py`에 있습니다.
- 코드 라이선스는 MIT이지만, 가중치 자체의 라이선스는 저장소에 적혀 있지 않습니다. **확인 필요**
- 이 가중치는 AudioSet으로 학습했습니다. `Docs/EXTERNAL_AUDIO_MODEL_SURVEY_KO.md`는 AudioSet 원본 데이터의 권리 문제가 남아 있어 상용 배포 전 법무 확인이 필요하다고 적고 있습니다. **확인 필요**

### 게임 데이터 헤드

- 파일: `HaloOverlay/analyzer/halo_analyzer/models/weights/efficientat_mn10_game.pt`(약 1 MB). 이 프로젝트에서 학습해 저장소에 포함했습니다.
- 학습 코드는 저장소에 커밋되지 않은 `HaloOverlay/training/diagnosis/train_game_head.py`에 있었고, `Game/Saved/`는 Git 추적 대상이 아닙니다. 어댑터 설명은 "공개 장면과 언리얼로 렌더한 게임 소리"로 학습했다고 적고 있습니다.
- 학습 데이터 출처는 `Docs/EXTERNAL_AUDIO_MODEL_SURVEY_KO.md`의 "게임 소리로 학습한 분류 헤드" 절에 FSD50K, ESC-50, UrbanSound8K, Epidemic Sound·Sonniss 효과음, Freesound CC0, HF 총성 데이터로 적혀 있습니다. 데이터셋별 라이선스와 표기 의무는 저장소에 정리되어 있지 않습니다. **확인 필요**
- 학습 클립 목록과 원본 파일은 저장소에 포함되어 있지 않습니다.
- 실험 결과와 데이터 설명은 `Docs/MODEL_EXPERIMENTS_KO.pdf`에 있습니다.

## nlohmann/json

- 위치: `HaloOverlay/overlay/third_party/nlohmann/json.hpp`
- 버전: 3.11.3
- 원본: <https://github.com/nlohmann/json>
- 라이선스: MIT (`SPDX-License-Identifier: MIT`)
- 저작권 표시: Copyright (c) 2013-2023 Niels Lohmann

```text
MIT License

Copyright (c) 2013-2023 Niels Lohmann

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 아이콘

`HaloOverlay/overlay/icons/`의 PNG 8개는 `HaloOverlay/tools/export_icons.py`로 언리얼 에셋 `/Game/Ariel_NewMaterial/Ariel_{Airplane,Bullet,Door,Footprint,GlassBreak,Grenade,Throw,Wheel}`을 내보낸 것입니다.

- 원본 에셋 위치: `Game/Content/Ariel_NewMaterial/`
- `Docs/SOUND_VISUALIZATION_KO.md`는 이 에셋들을 `AHNINTAE`에서 원본 그대로 가져왔다고 적고 있습니다.
- 아이콘 제작자, 원본 출처, 라이선스는 저장소에 기록되어 있지 않습니다. **확인 필요**
- 저장소에 포함된 파일은 위 8개 PNG입니다. 언리얼 원본 `.uasset`은 게임 프로젝트 에셋입니다.

## 프로젝트 음원

`Game/Content/SoundTest/CREDITS.md`는 게임 안 사운드 테스트 맵에 쓴 음원과 Poly Haven 텍스처의 출처를 기록합니다. 이 음원들은 HaloOverlay가 실행할 때 쓰는 파일이 아닙니다. 모델 학습 데이터의 출처는 위 "게임 데이터 헤드" 절과 `Docs/EXTERNAL_AUDIO_MODEL_SURVEY_KO.md`를 따로 봅니다.

## 실행 환경 의존성

다음 패키지는 `HaloOverlay/analyzer/requirements.txt`로 설치하며 저장소에 코드를 포함하지 않습니다. 각 패키지의 라이선스는 해당 배포물을 따릅니다.

- numpy, scipy, soundfile, PyAudioWPatch, pytest
- torch, torchaudio, torchvision

오버레이는 Windows SDK의 Direct3D 11, DXGI, DirectComposition, Direct2D, DirectWrite, WIC, Win32 API를 씁니다. 이들은 운영체제 구성 요소이고 저장소에 재배포하지 않습니다. Visual Studio 2022와 Windows SDK, CMake, Unreal Engine 5.8도 저장소에 포함하지 않습니다.

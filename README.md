# 드론 실시간 탐지 및 방향 자동 추적 시스템

영상(RT-DETR-L)과 오디오(Mel-Spectrogram CNN)를 **AND 룰로 융합**해 드론과 새를 구분하고, Arduino Pan/Tilt 서보 짐벌이 드론 방향을 자동 추적하는 Anti-Drone PoC (개인 프로젝트).

```
카메라/영상 ─▶ RT-DETR-L 탐지(타일링) ─┐
                                       ├─▶ AND 룰 융합 ─▶ 시리얼 ─▶ Arduino Pan/Tilt 추적
마이크/음원 ─▶ AudioCNN 드론 확률 ─────┘
```

## 결과

| 모델 | 지표 | 값 |
|---|---|---|
| RT-DETR-L (3-class: drone/bird/branch) | mAP50 (val, epoch 39/44) | **0.6959** |
| RT-DETR-L | mAP50 (test) | 0.6713 |
| AudioCNN (드론 음향 이진 분류) | F1 / Accuracy (val) | 0.9208 / 0.9821 |

- 판정 규칙: 영상 드론 신뢰도 ≥ 0.40 **그리고** 오디오 드론 확률 > 0.10일 때만 추적 → 새를 드론으로 오인하는 경우를 억제.
- 소형 드론 대응: 640×640 타일링(overlap 0.25) 추론 옵션.
- 비교 실험: YOLOv11l(2-class) 학습·비교 스크립트 포함(`day7*`).

## 구성

| 파일 | 내용 |
|---|---|
| `src/day1_setup.py` | 환경 점검(CUDA·패키지) |
| `src/day2_remap.py` | 원본 9개 클래스 → drone/bird/branch 3개로 리매핑 |
| `src/day3_rtdetr.py` | RT-DETR-L 파인튜닝(early stopping, `--resume`) |
| `src/day4_detect.py` | 정지 이미지·영상 추론 시각화, test 세트 mAP |
| `src/day5_audio.py` | Mel-Spectrogram(16kHz, 1초, 128 mel) 기반 드론 음향 분류기 |
| `src/day6_fusion.py` | **통합 실시간 데모** — 영상+오디오 융합, 시리얼로 서보 제어 |
| `src/day7_yolo.py` · `day7a_remap_2class.py` · `day7b_compare.py` | YOLOv11l 2-class 학습과 RT-DETR 비교 |
| `src/make_balanced_dataset.py` | drone/bird 각 4,000장 균형 데이터셋 생성 |
| `tools/mux_audio.py` | 시연 영상에 음원 합성(ffmpeg) |
| `arduino/` | Pan/Tilt 스케치(`pan_tilt.ino`), Wokwi 시뮬레이션(`diagram.json`, `wokwi.toml`, 빌드된 펌웨어) |

## 실행

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt

# 통합 데모 (웹캠 0번, 시리얼 없이)
.venv\Scripts\python.exe src\day6_fusion.py --source 0

# 영상 파일 + 영상 속 음원 사용 + Arduino(Wokwi RFC2217) 연결
.venv\Scripts\python.exe src\day6_fusion.py --source video.mp4 --audio-from-source --tile --port rfc2217://localhost:4000
```

- Wokwi: VS Code Wokwi 확장에서 `arduino/diagram.json`을 열면 `wokwi.toml`의 RFC2217 포트(4000)로 연결된다.
- 실물 Arduino: `--port COM3`처럼 지정.

## 저장소에 포함하지 않은 것

- **학습 데이터**: Roboflow drone-vs-bird 데이터셋(이미지 약 3.5만 장), 드론 음향 데이터 — 각 배포처에서 받는다.
- **모델 가중치**(`*.pt`, 100MB 이상), 시연·테스트 영상, 음원, ffmpeg 실행 파일.
- 학습하면 `results/runs/<실험명>/weights/best.pt`가 생긴다. `day6_fusion.py`는 `yolo11l_drone` 가중치가 있으면 그것을, 없으면 `rtdetr_drone` 가중치를 기본으로 쓴다(`--weights`로 지정 가능). 오디오 모델은 `models/audio_cnn.pt`(`day5_audio.py`로 생성).

## 기술 스택

Python 3.12 · PyTorch · Ultralytics(RT-DETR, YOLO) · librosa · OpenCV · pyserial · Arduino · Wokwi

## 참고

- 발표 자료: `드론 탐지 및 방향 자동 추적 시스템.pdf`
- 개발 기록: `ViT_model_explanation.md`

# ViT(Vision Transformer) 기반 모델 설명

> 본 프로젝트에서 사용한 **RT-DETR-L** 은 ViT의 핵심 구조인 Self-Attention을 탐지기에 적용한 모델이다.

---

## 1. ViT (Vision Transformer) 란?

### 배경
기존 컴퓨터 비전은 CNN(Convolutional Neural Network) 중심으로 발전해왔다.  
2021년 Google이 발표한 논문 **"An Image is Worth 16×16 Words"** 에서 ViT를 제안하며, NLP에서 성공한 Transformer 구조를 이미지 인식에 그대로 적용했다.

### 핵심 아이디어: 이미지를 단어처럼 처리한다

```
원본 이미지 (224×224)
      ↓
패치 분할 (16×16 패치 → 196개 조각)
      ↓
각 패치를 1D 벡터로 변환 (Patch Embedding)
      ↓
위치 정보 추가 (Positional Encoding)
      ↓
Transformer Encoder 통과 (Self-Attention)
      ↓
분류/탐지 결과 출력
```

### 패치 임베딩 (Patch Embedding)

이미지를 고정 크기의 패치(조각)로 나누고, 각 패치를 1차원 벡터로 펼쳐 선형 변환한다.

```
이미지 크기  : H × W × C  (예: 224 × 224 × 3)
패치 크기    : P × P       (예: 16 × 16)
패치 개수    : N = (H/P) × (W/P) = 196개
각 패치 벡터 : P² × C = 768차원
```

CNN이 픽셀 인접성(지역성)을 중시하는 것과 달리,  
ViT는 196개의 패치를 NLP의 단어(토큰)처럼 취급하여 **전역적 관계(Global Context)** 를 학습한다.

---

## 2. Self-Attention: ViT의 핵심 원리

### 직관적 설명

"드론을 탐지하려면 드론 자체뿐 아니라, 배경(하늘, 나무)과의 관계도 봐야 한다."  
Self-Attention은 **모든 패치 쌍 사이의 관련도**를 계산하여 중요한 관계에 집중한다.

### 수식

각 패치 벡터를 세 가지 행렬로 변환한다:

| 벡터 | 역할 | 비유 |
|------|------|------|
| **Q** (Query) | "나는 무엇을 찾고 있나?" | 검색 질의 |
| **K** (Key)   | "나는 어떤 정보를 갖고 있나?" | 검색 인덱스 |
| **V** (Value) | "실제로 전달할 정보" | 검색 결과 |

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

- $QK^T$: 모든 패치 쌍의 유사도 계산 (196×196 행렬)
- $\sqrt{d_k}$: 스케일링 (기울기 소실 방지)
- softmax: 유사도를 확률로 변환 → 중요한 패치에 높은 가중치

### Multi-Head Self-Attention (MHSA)

Attention을 여러 개 병렬로 수행하여 다양한 관점에서 관계를 학습한다.

```
Head 1: 형태(edge, texture) 관련 패치 관계 학습
Head 2: 색상/밝기 관련 패치 관계 학습
Head 3: 위치/방향 관련 패치 관계 학습
    ...
→ 모든 Head 결과를 합쳐(Concat) 최종 표현 생성
```

---

## 3. ViT vs CNN 비교

| 항목 | CNN | ViT |
|------|-----|-----|
| 특징 추출 방식 | 지역 필터(커널) 슬라이딩 | 전역 패치 간 Attention |
| 귀납적 편향 | 강함 (위치 불변성, 지역성) | 약함 (데이터에서 학습) |
| 장거리 의존성 | 레이어 쌓아야 가능 | 1 레이어에서 직접 포착 |
| 소규모 데이터 | 유리 | 불리 (데이터 많이 필요) |
| 대규모 데이터 | 포화 | 계속 향상 |
| 연산 복잡도 | O(N) | O(N²) — N=패치 수 |

---

## 4. RT-DETR-L: 본 프로젝트에서 사용한 모델

### 개요

**RT-DETR (Real-Time DEtection TRansformer)** 은 바이두(Baidu)가 2023년 발표한 실시간 객체 탐지 모델이다.  
기존 DETR(Detection Transformer)의 느린 속도 문제를 해결하며, YOLOv8 수준의 속도로 Transformer 기반 탐지를 실현했다.

> 논문: *"DETRs Beat YOLOs on Real-time Object Detection"* (Zhang et al., 2023)

### RT-DETR-L 아키텍처

```
입력 이미지 (512×512)
      ↓
┌─────────────────────────────┐
│  Backbone: HGNetv2-L        │  ← CNN 기반 특징 추출 (다중 스케일)
│  (Hierarchical Graph Net)   │
└─────────────┬───────────────┘
              │ 다중 스케일 특징맵 (S, M, L)
              ↓
┌─────────────────────────────┐
│  Hybrid Encoder             │
│  ┌─────────────────────┐   │
│  │ AIFI                │   │  ← ViT의 Self-Attention 적용 부분
│  │ (Attention-based    │   │    (단일 스케일 내 전역 관계 학습)
│  │  Intra-scale Feature│   │
│  │  Interaction)       │   │
│  └─────────────────────┘   │
│  ┌─────────────────────┐   │
│  │ CCFM                │   │  ← 다중 스케일 특징 융합 (CNN)
│  │ (Cross-scale Feature│   │
│  │  Fusion Module)     │   │
│  └─────────────────────┘   │
└─────────────┬───────────────┘
              │
              ↓
┌─────────────────────────────┐
│  Transformer Decoder        │  ← Object Query 기반 탐지
│  (Object Queries + Cross-   │    (각 쿼리가 하나의 객체 담당)
│   Attention + Self-Attention│
└─────────────┬───────────────┘
              │
              ↓
    bbox 좌표 + 클래스 확률
```

### ViT가 적용된 핵심 부분: AIFI

RT-DETR-L에서 ViT의 Self-Attention이 직접 적용되는 부분은 **AIFI** 모듈이다.

```python
# AIFI 동작 원리 (개념 코드)
# 가장 큰 특징맵(저해상도, 고수준 의미)에 Self-Attention 적용

feature_map = backbone_output["large"]   # (B, C, H/32, W/32)
# 특징맵 → 시퀀스로 변환 (ViT의 패치 임베딩과 동일한 발상)
tokens = flatten(feature_map)            # (B, H*W, C)
# Self-Attention: 모든 위치 쌍의 관계 학습
attended = multi_head_self_attention(tokens, tokens, tokens)
# 다시 특징맵 형태로 복원
output = reshape(attended)               # (B, C, H/32, W/32)
```

**CNN(CCFM)** 은 저수준 특징과 다중 스케일 융합을 담당하고,  
**ViT Attention(AIFI)** 은 고수준 의미 관계(드론 vs 새 vs 나뭇가지)를 전역적으로 학습한다.

---

## 5. 본 프로젝트 적용 결과

### 데이터셋

| 분류 | 클래스 | 이미지 수 | 바운딩박스 수 |
|------|--------|----------|--------------|
| 학습 | drone / bird / branch | 30,222장 | drone 16,221 / bird 88,343 / branch 26,652 |
| 검증 | 동일 | 3,222장 | — |
| 테스트 | 동일 | 1,328장 | — |

원본 9개 클래스를 3개(drone=0 / bird=1 / branch=2)로 리매핑하여 사용.

### 학습 설정

```yaml
model     : rtdetr-l.pt (사전학습 가중치)
epochs    : 50 (조기 종료 patience=20, 실제 ep44에서 수동 중단)
batch     : 4
imgsz     : 512
mosaic    : 0.0   # RTX 3070 Laptop 8GB VRAM 제약으로 비활성
cache     : disk  # 23GB .npy 캐시 → epoch2부터 GPU 활용률 대폭 향상
workers   : 4
freeze    : 10    # Backbone 하위 10 레이어 고정 (Fine-tuning)
cos_lr    : True  # 코사인 어닐링 스케줄
device    : CUDA (RTX 3070 Laptop, 8GB VRAM)
```

**VRAM 최적화 포인트**: `mosaic=0.0` 필수.  
mosaic 활성 시 이미지 4장을 1024×1024로 합성 → VRAM 9.69GB 초과 크래시.  
`mosaic=0.0` + `imgsz=512` 조합으로 안정적인 34~35분/epoch 달성.

### 학습 결과 (mAP50 곡선 요약)

| 구간 | 최고 mAP50 | 비고 |
|------|-----------|------|
| ep1~10 | 0.524 | 초기 빠른 상승 |
| ep11~25 | 0.660 | 꾸준한 향상 |
| ep26~39 | **0.6959** | 재개 후 최고점 도달 |
| ep40~44 | 0.6836 | cos_lr 종단부 자연 하락 |

**최종 best.pt: ep39, mAP50=0.6959, mAP50-95=0.3570**

### 클래스별 탐지 특성

- **drone**: 소형·고속·형태 다양 → 가장 탐지 난이도 높음
- **bird**: 유사 실루엣 → drone과 혼동 잦음 (멀티모달 AND 룰로 보완)
- **branch**: 정적·규칙적 → 상대적으로 탐지 용이

---

## 6. RT-DETR-L을 선택한 이유

| 기준 | YOLOv8-L | RT-DETR-L |
|------|----------|-----------|
| 속도 | 매우 빠름 | 빠름 (실시간 가능) |
| 정확도 | 높음 | 높음 (동급 이상) |
| 구조 | CNN 전용 | CNN + Transformer |
| 전역 문맥 학습 | 제한적 | ✅ Self-Attention |
| 소형 객체 탐지 | 보통 | 우수 (드론 탐지에 유리) |
| 앵커 | 있음 (일부) | 없음 (Anchor-free) |

드론처럼 **소형이고 형태가 다양한 객체**를 하늘이라는 단순 배경에서 탐지할 때,  
Self-Attention의 전역 문맥 학습이 bird/branch와의 구별에 효과적이다.

---

## 7. 멀티모달 파이프라인에서의 역할

```
카메라 프레임
      ↓
RT-DETR-L (ViT 인코더 기반)
  → drone bbox (cx, cy) + confidence score
      ↓
AND 룰: confidence ≥ 임계값
         +
         오디오 CNN drone_prob > 0.3
      ↓
DRONE CONFIRMED → 서보 추적 좌표 계산
```

RT-DETR-L의 탐지 신뢰도(confidence)가 AND 룰의 첫 번째 게이트 역할을 하며,  
오디오 CNN(Mel-Spectrogram, F1=0.9208)과 결합하여 오탐(bird를 drone으로 오인)을 최소화한다.

---

## 참고 문헌

- Dosovitskiy et al. (2021). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021.
- Zhang et al. (2023). *DETRs Beat YOLOs on Real-time Object Detection.* CVPR 2023.
- Ultralytics RT-DETR Documentation: https://docs.ultralytics.com/models/rtdetr/
- 데이터셋: Roboflow `final_dataset_for_machine_vision_dbb` v1 (CC BY 4.0)

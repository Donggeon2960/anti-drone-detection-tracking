"""
Day 5 — Mel-Spectrogram 기반 드론 음향 분류기
  - 데이터: data/audio_raw/Binary_Drone_Audio/
      yes_drone 1,332 개 (label=1)  /  unknown 10,372 개 (label=0)
  - 전처리: librosa SR=16kHz, 1초 클립, n_mels=128 → power_to_db → [0,1] 정규화
  - 모델: 경량 CNN — Conv-BN-ReLU ×3 + GAP + Dropout + FC2
  - 불균형 처리: CrossEntropyLoss(weight=[unknown_w, drone_w])
  - 저장: models/audio_cnn.pt  (state_dict + 전처리 메타)
  - 정확도: Accuracy / Precision / Recall / F1 + 혼동행렬 (val 기준)
  - Day 6 연동: predict_drone_prob(wav_path) → float [0.0, 1.0]

Usage:
    # 본 학습 (20 epoch)
    .venv\\Scripts\\python.exe -u src\\day5_audio.py

    # 스모크 테스트 (2 epoch)
    .venv\\Scripts\\python.exe -u src\\day5_audio.py --epochs 2

    # 단일 wav 추론 (학습 없이 models/audio_cnn.pt 로드)
    .venv\\Scripts\\python.exe -u src\\day5_audio.py --predict "data\\audio_raw\\Binary_Drone_Audio\\yes_drone\\파일.wav"
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.stdout.reconfigure(line_buffering=True)

BASE      = Path(__file__).parent.parent
AUDIO_DIR = BASE / "data" / "audio_raw" / "Binary_Drone_Audio"
MODEL_DIR = BASE / "models"
MODEL_OUT = MODEL_DIR / "audio_cnn.pt"

SR        = 16_000              # 샘플레이트 (Hz)
CLIP_LEN  = 1.0                 # 클립 길이 (초) — CLAUDE.md 하이퍼파라미터
N_SAMPLES = int(SR * CLIP_LEN)  # 16,000 샘플
N_MELS    = 128                 # Mel 필터 수 — CLAUDE.md 하이퍼파라미터

CLASS_NAMES  = ["unknown", "drone"]   # 0=unknown, 1=drone
DRONE_THRESH = 0.1                    # 드론 에너지 임계값 — 시연 영상 드론 소리 약해서 0.3→0.1로 낮춤


# ─────────────────────────────────────────────────────────────────────────────
# 전처리 유틸
# ─────────────────────────────────────────────────────────────────────────────

def _pad_or_crop(y: np.ndarray) -> np.ndarray:
    """1D 오디오를 N_SAMPLES 길이로 pad/crop"""
    if len(y) < N_SAMPLES:
        return np.pad(y, (0, N_SAMPLES - len(y)))
    return y[:N_SAMPLES]


def wav_to_mel(y: np.ndarray) -> np.ndarray:
    """1D 오디오 → 정규화된 Mel-Spectrogram (1, N_MELS, T) ndarray"""
    import librosa

    y    = _pad_or_crop(y)
    mel  = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS)
    db   = librosa.power_to_db(mel, ref=np.max)
    # [0, 1] 정규화
    lo, hi = db.min(), db.max()
    db = (db - lo) / (hi - lo + 1e-9)
    return db[np.newaxis, :, :].astype(np.float32)   # (1, N_MELS, T)


def load_wav(path: Path | str) -> np.ndarray:
    """wav 파일 → mono float32 배열, SR=16kHz"""
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    return y.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class AudioDataset(Dataset):
    """DroneAudioDataset 래퍼 — (mel_tensor, label) 반환"""

    def __init__(self, files: list[tuple[Path, int]]) -> None:
        self.files = files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, label = self.files[idx]
        y   = load_wav(path)
        mel = wav_to_mel(y)                            # (1, N_MELS, T)
        return torch.tensor(mel), torch.tensor(label, dtype=torch.long)


def build_file_list() -> list[tuple[Path, int]]:
    """AUDIO_DIR에서 yes_drone/unknown wav 파일 목록 생성"""
    files: list[tuple[Path, int]] = []
    for path in sorted((AUDIO_DIR / "yes_drone").glob("*.wav")):
        files.append((path, 1))
    for path in sorted((AUDIO_DIR / "unknown").glob("*.wav")):
        files.append((path, 0))
    return files


def stratified_split(
    files: list[tuple[Path, int]], val_ratio: float = 0.2, seed: int = 42
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """클래스별 비율 유지 80/20 분할"""
    rng = np.random.default_rng(seed)
    drone_files   = [f for f in files if f[1] == 1]
    unknown_files = [f for f in files if f[1] == 0]

    def split_cls(lst: list) -> tuple[list, list]:
        idx = rng.permutation(len(lst))
        cut = int(len(lst) * val_ratio)
        return [lst[i] for i in idx[cut:]], [lst[i] for i in idx[:cut]]

    tr_d, vl_d = split_cls(drone_files)
    tr_u, vl_u = split_cls(unknown_files)
    return tr_d + tr_u, vl_d + vl_u


# ─────────────────────────────────────────────────────────────────────────────
# 경량 CNN 모델
# ─────────────────────────────────────────────────────────────────────────────

class AudioCNN(nn.Module):
    """Conv-BN-ReLU ×3 + GAP + Dropout + FC2 — Mel 이진 분류"""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: (1, 128, T) → (32, 64, T/2)
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2: → (64, 32, T/4)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3: → (128, 1, 1)  [GAP]
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# ─────────────────────────────────────────────────────────────────────────────
# 학습 루프
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: AudioCNN,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """1 epoch 학습 → (avg_loss, accuracy)"""
    model.train()
    total_loss = 0.0
    correct    = 0
    total      = 0

    for mels, labels in loader:
        mels, labels = mels.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(mels)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += len(labels)

    return total_loss / total, correct / total


@torch.no_grad()
def validate(
    model: AudioCNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray]:
    """검증 → (avg_loss, accuracy, conf_matrix[2,2])"""
    model.eval()
    total_loss = 0.0
    conf_mat   = np.zeros((2, 2), dtype=int)   # conf_mat[true][pred]

    for mels, labels in loader:
        mels, labels = mels.to(device), labels.to(device)
        logits = model(mels)
        loss   = criterion(logits, labels)

        total_loss += loss.item() * len(labels)
        preds = logits.argmax(1)

        for t, p in zip(labels.cpu().tolist(), preds.cpu().tolist()):
            conf_mat[t][p] += 1

    total    = conf_mat.sum()
    accuracy = conf_mat.diagonal().sum() / total if total > 0 else 0.0
    return total_loss / total, accuracy, conf_mat


def print_metrics(conf_mat: np.ndarray, epoch: int | None = None) -> None:
    """혼동행렬 + Precision / Recall / F1 출력"""
    tn, fp = conf_mat[0]   # true=unknown
    fn, tp = conf_mat[1]   # true=drone

    acc  = (tp + tn) / conf_mat.sum() if conf_mat.sum() > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    tag = f" (epoch {epoch})" if epoch is not None else ""
    print(f"\n{'─'*50}")
    print(f"  📊 오디오 분류기 성능{tag}")
    print(f"{'─'*50}")
    print(f"  Accuracy       : {acc:.4f}  ({tp+tn}/{conf_mat.sum()})")
    print(f"  Precision(드론): {prec:.4f}")
    print(f"  Recall(드론)   : {rec:.4f}  ← 드론 탐지 민감도 핵심 지표")
    print(f"  F1(드론)       : {f1:.4f}")
    print(f"\n  혼동행렬 (행=실제, 열=예측)")
    print(f"  {'':12}  {'pred:unknown':>12}  {'pred:drone':>12}")
    print(f"  {'real:unknown':12}  {tn:>12}  {fp:>12}")
    print(f"  {'real:drone':12}  {fn:>12}  {tp:>12}")
    print(f"{'─'*50}")


# ─────────────────────────────────────────────────────────────────────────────
# Day 6 연동 공개 API
# ─────────────────────────────────────────────────────────────────────────────

def predict_drone_prob(wav_input: "str | Path | np.ndarray", device_str: str = "cpu") -> float:
    """
    단일 오디오 → 드론 확률 [0.0, 1.0] 반환 (Day 6 멀티모달 AND 룰 연동용)

    Args:
        wav_input: wav 파일 경로 또는 이미 로드된 float32 ndarray
        device_str: 'cpu' 또는 '0' 등 torch device

    Returns:
        드론 softmax 확률 (0.0~1.0). CLAUDE.md 기준 > 0.3이면 드론으로 판정.
    """
    if not MODEL_OUT.exists():
        raise FileNotFoundError(f"오디오 모델 없음: {MODEL_OUT}\n먼저 학습 실행: python src/day5_audio.py")

    checkpoint = torch.load(MODEL_OUT, map_location="cpu", weights_only=True)
    model = AudioCNN()
    model.load_state_dict(checkpoint["state_dict"])

    device = torch.device("cuda" if device_str not in ("cpu",) and torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    if isinstance(wav_input, (str, Path)):
        y = load_wav(Path(wav_input))
    else:
        y = wav_input.astype(np.float32)

    mel = wav_to_mel(y)
    x   = torch.tensor(mel).unsqueeze(0).to(device)   # (1, 1, N_MELS, T)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)
    return float(probs[0, 1].cpu())                    # drone 클래스 확률


# ─────────────────────────────────────────────────────────────────────────────
# 추론 전용 모드 (--predict)
# ─────────────────────────────────────────────────────────────────────────────

def run_predict(wav_path: str) -> None:
    path = Path(wav_path)
    if not path.exists():
        print(f"[오류] wav 파일 없음: {path}")
        sys.exit(1)

    print(f"\n[추론] {path.name}")
    prob = predict_drone_prob(path)
    label = "🚁 DRONE" if prob > DRONE_THRESH else "  unknown"
    print(f"  드론 확률  : {prob:.4f}")
    print(f"  임계값({DRONE_THRESH}) : {label}")


# ─────────────────────────────────────────────────────────────────────────────
# argparse
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mel-Spectrogram 드론 음향 분류기 학습 (Day 5)")
    p.add_argument("--epochs",  type=int,   default=20,    help="최대 학습 epoch (기본 20)")
    p.add_argument("--batch",   type=int,   default=32,    help="배치 크기 (기본 32)")
    p.add_argument("--lr",      type=float, default=1e-3,  help="학습률 (기본 0.001)")
    p.add_argument("--device",  type=str,   default="0",   help="CUDA device (기본 '0'). CPU: 'cpu'")
    p.add_argument("--workers", type=int,   default=4,     help="DataLoader 워커 수 (기본 4)")
    p.add_argument(
        "--predict", type=str, default=None, metavar="WAV",
        help="단일 wav 추론 모드 (학습 없이 models/audio_cnn.pt 로드)",
    )
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # ── 단일 추론 모드 ────────────────────────────────────────────────────────
    if args.predict:
        run_predict(args.predict)
        return

    # ── 학습 모드 ─────────────────────────────────────────────────────────────
    device = torch.device(
        "cuda" if args.device not in ("cpu",) and torch.cuda.is_available() else "cpu"
    )

    print("=" * 62)
    print("  Day 5 — Mel-Spectrogram 드론 음향 분류기 학습")
    print("=" * 62)
    print(f"  audio_dir : {AUDIO_DIR}")
    print(f"  output    : {MODEL_OUT}")
    print(f"  epochs    : {args.epochs}")
    print(f"  batch     : {args.batch}")
    print(f"  lr        : {args.lr}")
    print(f"  device    : {device}")
    print("=" * 62)

    # ── 데이터 로드 ───────────────────────────────────────────────────────────
    if not AUDIO_DIR.exists():
        print(f"[오류] 오디오 데이터셋 없음: {AUDIO_DIR}")
        sys.exit(1)

    all_files = build_file_list()
    n_drone   = sum(1 for _, l in all_files if l == 1)
    n_unknown = sum(1 for _, l in all_files if l == 0)
    print(f"\n  파일 목록  — drone: {n_drone}  /  unknown: {n_unknown}  /  합계: {len(all_files)}")

    train_files, val_files = stratified_split(all_files, val_ratio=0.2)
    print(f"  train: {len(train_files)}  /  val: {len(val_files)}")

    # ── 클래스 불균형 처리: WeightedRandomSampler ─────────────────────────────
    tr_labels  = [l for _, l in train_files]
    n_tr_drone   = sum(l for l in tr_labels)
    n_tr_unknown = len(tr_labels) - n_tr_drone
    # 드론 샘플에 더 높은 샘플링 가중치 부여 (불균형 완화)
    class_w = [1.0 / n_tr_unknown, 1.0 / n_tr_drone] if n_tr_drone > 0 else [1.0, 1.0]
    sample_w = [class_w[l] for l in tr_labels]
    sampler  = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)

    train_ds  = AudioDataset(train_files)
    val_ds    = AudioDataset(val_files)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, sampler=sampler,
        num_workers=args.workers, pin_memory=(str(device) != "cpu"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch * 2, shuffle=False,
        num_workers=args.workers, pin_memory=(str(device) != "cpu"),
    )

    # ── 모델 / 손실함수 / 옵티마이저 ─────────────────────────────────────────
    model = AudioCNN().to(device)

    # CrossEntropyLoss에도 클래스 가중치 적용 (이중 보정)
    weight_tensor = torch.tensor(
        [1.0, n_tr_unknown / max(n_tr_drone, 1)], dtype=torch.float32
    ).to(device)
    criterion  = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer  = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── 학습 루프 ─────────────────────────────────────────────────────────────
    best_f1   = 0.0
    best_ckpt = None

    print(f"\n{'epoch':>6}  {'tr_loss':>8}  {'tr_acc':>7}  {'vl_loss':>8}  {'vl_acc':>7}  {'F1(드론)':>9}")
    print("─" * 60)

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc, conf_mat = validate(model, val_loader, criterion, device)
        scheduler.step()

        fn_row = conf_mat[1]   # real=drone 행
        tp = fn_row[1]
        fp = conf_mat[0][1]
        fn = fn_row[0]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        mark = " ★" if f1 > best_f1 else ""
        print(f"  {epoch:>4}  {tr_loss:>8.4f}  {tr_acc:>6.2%}  {vl_loss:>8.4f}  {vl_acc:>6.2%}  {f1:>8.4f}{mark}")

        if f1 > best_f1:
            best_f1   = f1
            best_ckpt = {
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "meta": {
                    "sr": SR,
                    "clip_len": CLIP_LEN,
                    "n_mels": N_MELS,
                    "drone_thresh": DRONE_THRESH,
                    "class_names": CLASS_NAMES,
                    "val_f1_drone": f1,
                    "val_acc": vl_acc,
                    "epoch": epoch,
                },
            }

    # ── 최종 저장 ─────────────────────────────────────────────────────────────
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if best_ckpt is not None:
        torch.save(best_ckpt, MODEL_OUT)
        print(f"\n  ✓ 최고 모델 저장 (epoch {best_ckpt['meta']['epoch']}, F1={best_f1:.4f}) → {MODEL_OUT}")
    else:
        print("\n[경고] 저장할 모델이 없습니다.")
        return

    # ── 최종 성능 리포트 ──────────────────────────────────────────────────────
    # best 가중치 다시 로드 후 val 재평가
    model.load_state_dict({k: v.to(device) for k, v in best_ckpt["state_dict"].items()})
    _, _, final_cm = validate(model, val_loader, criterion, device)
    print_metrics(final_cm)

    print("\n  다음: src/day6_fusion.py (비전 + 오디오 AND 룰 멀티모달 융합)")


if __name__ == "__main__":
    main()

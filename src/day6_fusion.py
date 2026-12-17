"""
Day 6 — 비전 + 오디오 AND 룰 멀티모달 융합 실시간 탐지

Pipeline:
    카메라 → RT-DETR-L (drone bbox + confidence) ──┐
    마이크 → Mel-CNN (drone_prob)                 ──┤ AND 룰 → 서보 좌표 / 경고 표시
                                                    └─ conf ≥ --conf AND prob > --audio-thresh

AND 룰 판정 기준:
    - Vision : 탐지된 drone 클래스 confidence ≥ --conf (기본 0.40)
    - Audio  : drone_prob > --audio-thresh        (기본 0.30)
    - 둘 다 참 → "DRONE CONFIRMED", 서보 좌표 계산 + 시리얼 전송

Usage:
    # 웹캠 + 마이크 (기본)
    .venv\\Scripts\\python.exe -u src\\day6_fusion.py

    # 영상 파일만 (오디오 없이)
    .venv\\Scripts\\python.exe -u src\\day6_fusion.py --source test_videos/drone_seagulls_flock.mp4 --no-audio

    # 영상 파일 오디오 자동 동기화 + 주석 영상 저장 (시연용)
    .venv\\Scripts\\python.exe -u src\\day6_fusion.py \\
        --source "real test video/with_audio/드론소리O + 드론(+새).mp4" \\
        --audio-from-source --save --no-show --conf 0.5 --audio-thresh 0.1

    # 실물 Arduino 시리얼 연결
    .venv\\Scripts\\python.exe -u src\\day6_fusion.py --port COM3

    # 신뢰도 임계값 낮춰서 더 민감하게
    .venv\\Scripts\\python.exe -u src\\day6_fusion.py --conf 0.30
"""

import argparse
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.stdout.reconfigure(line_buffering=True)

BASE          = Path(__file__).parent.parent
# 기본값: YOLOv11l (Day 7 이후). RT-DETR 사용 시 --weights 로 지정
_YOLO_PT    = BASE / "results" / "runs" / "yolo11l_drone"  / "weights" / "best.pt"
_RTDETR_PT  = BASE / "results" / "runs" / "rtdetr_drone"   / "weights" / "best.pt"
BEST_PT     = _YOLO_PT if _YOLO_PT.exists() else _RTDETR_PT
MODEL_PT    = BASE / "models" / "audio_cnn.pt"
FFMPEG      = BASE / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"

# day5_audio에서 전처리 함수·상수·모델 클래스 재사용 (중복 구현 방지)
sys.path.insert(0, str(Path(__file__).parent))
from day5_audio import AudioCNN, wav_to_mel, SR, DRONE_THRESH, load_wav, N_SAMPLES  # noqa: E402

DRONE_CLS_ID = 0   # data.yaml 기준 drone=0, bird=1, branch=2

_CLS_NAMES  = ["drone", "bird", "branch"]
_CLS_COLORS = {0: (0, 60, 230), 1: (60, 200, 60), 2: (128, 128, 128)}


# ─────────────────────────────────────────────────────────────────────────────
# 타일링 + 앙상블 유틸리티
# ─────────────────────────────────────────────────────────────────────────────

def _iou(a: list, b: list) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter == 0:
        return 0.0
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)


def _nms_dets(dets: list, iou_thresh: float = 0.45) -> list:
    """클래스별 NMS. dets = list[dict{xyxy, conf, cls}]"""
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: d["conf"], reverse=True)
    keep = []
    while dets:
        best = dets.pop(0)
        keep.append(best)
        dets = [d for d in dets
                if d["cls"] != best["cls"] or _iou(best["xyxy"], d["xyxy"]) < iou_thresh]
    return keep


def _results_to_dets(results, offset_x: int = 0, offset_y: int = 0) -> list:
    """ultralytics Results → raw det list (bbox offset 보정 포함)."""
    dets = []
    boxes = results[0].boxes
    if boxes is not None:
        for box in boxes:
            xyxy = box.xyxy[0].cpu().tolist()
            dets.append({
                "xyxy": [xyxy[0]+offset_x, xyxy[1]+offset_y,
                         xyxy[2]+offset_x, xyxy[3]+offset_y],
                "conf": float(box.conf[0]),
                "cls":  int(box.cls[0]),
            })
    return dets


def tiled_predict(model, frame: np.ndarray, conf: float, imgsz: int,
                  device: str, tile_size: int = 640, overlap: float = 0.25) -> list:
    """프레임을 타일로 분할 → 각 타일 추론 → NMS 병합. raw det list 반환."""
    h, w = frame.shape[:2]
    stride = max(1, int(tile_size * (1.0 - overlap)))

    xs = list(range(0, max(1, w - tile_size), stride))
    if not xs or xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    ys = list(range(0, max(1, h - tile_size), stride))
    if not ys or ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))

    all_dets: list = []
    for x1 in xs:
        for y1 in ys:
            x2 = min(x1 + tile_size, w)
            y2 = min(y1 + tile_size, h)
            tile = frame[y1:y2, x1:x2]
            res  = model.predict(source=tile, conf=conf, imgsz=imgsz,
                                 device=device, verbose=False)
            all_dets.extend(_results_to_dets(res, offset_x=x1, offset_y=y1))

    return _nms_dets(all_dets)


def _draw_raw_boxes(frame: np.ndarray, dets: list) -> np.ndarray:
    """raw det list를 frame에 직접 bbox + 레이블 그리기."""
    out = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d["xyxy"])
        cls_id = d["cls"]
        label  = _CLS_NAMES[cls_id] if cls_id < len(_CLS_NAMES) else str(cls_id)
        color  = _CLS_COLORS.get(cls_id, (128, 128, 128))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"{label} {d['conf']:.2f}", (x1, max(12, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 파일 오디오 프로바이더 (--audio-from-source 모드)
# ─────────────────────────────────────────────────────────────────────────────

class FileAudioProvider:
    """영상 파일의 오디오 트랙 → 프레임 시각 기준 1초 윈도우 drone_prob.

    ffmpeg로 전체 오디오를 16kHz mono wav로 추출 후 메모리에 로드.
    prob_at(t_sec) 호출 시 0.25초 단위로 캐싱해 추론 횟수를 줄임.
    """

    def __init__(self, video_path: str, model: AudioCNN, device: torch.device) -> None:
        self._model  = model.eval()
        self._device = device
        self._tmp    = None   # 임시 wav 경로 (종료 시 삭제)

        # ffmpeg로 오디오 트랙 추출
        ff = str(FFMPEG) if FFMPEG.exists() else "ffmpeg"
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        self._tmp = tmp.name

        cmd = [ff, "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", str(SR), self._tmp]
        print(f"[파일오디오] ffmpeg 오디오 추출 중... ({Path(video_path).name})")
        ret = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if ret.returncode != 0 or not os.path.getsize(self._tmp):
            print(f"[오류] ffmpeg 오디오 추출 실패 (returncode={ret.returncode})")
            print(f"       ffmpeg 경로: {ff}")
            self._y = np.zeros(N_SAMPLES, dtype=np.float32)
            self._empty = True
        else:
            self._y = load_wav(self._tmp)
            self._empty = False
            print(f"[파일오디오] 추출 완료  길이={len(self._y)/SR:.1f}s  샘플={len(self._y)}")

        self._bucket = -1
        self._prob   = 0.0

    def prob_at(self, t_sec: float) -> float:
        """프레임 시각 t_sec 에서의 드론 확률 (0.25초 단위 캐싱)."""
        bucket = int(t_sec / 0.25)
        if bucket == self._bucket:
            return self._prob

        end   = int(t_sec * SR)
        start = max(0, end - N_SAMPLES)
        win   = self._y[start:end] if end <= len(self._y) else self._y[max(0, len(self._y) - N_SAMPLES):]

        mel = wav_to_mel(win)
        x   = torch.tensor(mel).unsqueeze(0).to(self._device)
        with torch.no_grad():
            probs = torch.softmax(self._model(x), dim=1)
        self._prob   = float(probs[0, 1].cpu())
        self._bucket = bucket
        return self._prob

    def cleanup(self) -> None:
        if self._tmp and os.path.exists(self._tmp):
            try:
                os.remove(self._tmp)
            except OSError:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# 오디오 백그라운드 스레드
# ─────────────────────────────────────────────────────────────────────────────

class AudioWorker(threading.Thread):
    """마이크에서 1초 클립을 반복 캡처 → Mel-CNN으로 drone_prob 갱신 (daemon 스레드)"""

    def __init__(self, model: AudioCNN, device: torch.device, chunk_sec: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.model      = model
        self.device     = device
        self.chunk_sec  = chunk_sec
        self._prob      = 0.0
        self._lock      = threading.Lock()
        self._stop      = threading.Event()
        self.active     = False   # pyaudio 스트림 정상 시작 시 True

    def run(self) -> None:
        try:
            import pyaudio
        except ImportError:
            print("[오디오] pyaudio 미설치 → 오디오 분류 비활성")
            return

        n_samples = int(SR * self.chunk_sec)
        pa        = pyaudio.PyAudio()

        try:
            stream = pa.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=SR,
                input=True,
                frames_per_buffer=n_samples,
            )
        except Exception as e:
            print(f"[오디오] 마이크 열기 실패: {e} → 오디오 분류 비활성")
            pa.terminate()
            return

        self.active = True
        print(f"[오디오] 마이크 스트림 시작 (SR={SR}, chunk={self.chunk_sec}s)")

        try:
            while not self._stop.is_set():
                raw = stream.read(n_samples, exception_on_overflow=False)
                y   = np.frombuffer(raw, dtype=np.float32).copy()
                mel = wav_to_mel(y)
                x   = torch.tensor(mel).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    probs = torch.softmax(self.model(x), dim=1)
                with self._lock:
                    self._prob = float(probs[0, 1].cpu())
        finally:
            stream.stop_stream()
            stream.close()
            pa.terminate()

    def get_prob(self) -> float:
        with self._lock:
            return self._prob

    def stop(self) -> None:
        self._stop.set()


# ─────────────────────────────────────────────────────────────────────────────
# 모델 로드 (프로세스당 1회)
# ─────────────────────────────────────────────────────────────────────────────

def load_vision_model(weights: Path):
    """RT-DETR / YOLO 자동 분기 — 경로에 'rtdetr' 포함 시 RTDETR, 그 외 YOLO"""
    run_name = weights.parent.parent.name.lower()   # e.g. "rtdetr_drone" or "yolo11l_drone"
    if "rtdetr" in run_name or "rtdetr" in weights.stem.lower():
        from ultralytics import RTDETR  # noqa: PLC0415
        print(f"[비전] RT-DETR-L 로드: {weights.name}")
        return RTDETR(str(weights))
    else:
        from ultralytics import YOLO    # noqa: PLC0415
        print(f"[비전] YOLOv11l 로드: {weights.name}")
        return YOLO(str(weights))


def load_audio_model(weights: Path, device: torch.device) -> AudioCNN:
    print(f"[오디오] AudioCNN 로드: {weights.name}")
    ckpt  = torch.load(weights, map_location="cpu", weights_only=False)
    model = AudioCNN()
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


# ─────────────────────────────────────────────────────────────────────────────
# 좌표 변환: bbox 중심 → 서보 각도
# ─────────────────────────────────────────────────────────────────────────────

def bbox_to_servo(cx: float, cy: float, frame_w: int, frame_h: int) -> tuple[int, int]:
    """bbox 중심 픽셀 → (pan, tilt) 서보 각도 0~180 (TINKERCAD_GUIDE.md 8절 공식)"""
    pan  = max(0, min(180, int((cx / frame_w) * 180)))
    tilt = max(0, min(180, int((cy / frame_h) * 180)))
    return pan, tilt


# ─────────────────────────────────────────────────────────────────────────────
# 시리얼 통신 (선택)
# ─────────────────────────────────────────────────────────────────────────────

def open_serial(port: str | None, baud: int):
    if port is None:
        return None
    try:
        import serial
        if port.startswith("rfc2217://"):
            # Wokwi 시뮬레이터 연결 (pyserial RFC2217)
            ser = serial.serial_for_url(port, baudrate=baud, timeout=1)
            print(f"[시리얼] Wokwi RFC2217 연결: {port}")
        else:
            ser = serial.Serial(port, baud, timeout=1)
            time.sleep(2)   # 실물 Arduino 리셋 대기
            print(f"[시리얼] {port} @ {baud}bps 연결 성공")
        return ser
    except Exception as e:
        print(f"[시리얼] 연결 실패: {e} → 시리얼 없이 실행")
        return None


def send_servo(ser, pan: int, tilt: int) -> None:
    """Arduino에 서보 좌표 전송 (포맷: 'PAN,TILT\\n')"""
    if ser is not None:
        try:
            ser.write(f"{pan},{tilt}\n".encode("utf-8"))
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# 화면 오버레이
# ─────────────────────────────────────────────────────────────────────────────

def _add_status_overlay(
    out: np.ndarray,
    drone_prob: float,
    audio_thresh: float,
    confirmed: bool,
    pan: int,
    tilt: int,
    audio_enabled: bool,
) -> np.ndarray:
    h, w = out.shape[:2]
    banner_color = (0, 0, 200) if confirmed else (30, 30, 30)
    cv2.rectangle(out, (0, 0), (w, 40), banner_color, -1)
    status_text  = "!! DRONE CONFIRMED !!" if confirmed else "Monitoring..."
    status_color = (0, 80, 255) if confirmed else (180, 255, 180)
    cv2.putText(out, status_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, status_color, 2)
    if audio_enabled:
        bar_x, bar_y = w - 170, 8
        bar_len = 150
        filled  = int(drone_prob * bar_len)
        bar_col = (0, 60, 230) if drone_prob > audio_thresh else (60, 180, 60)
        cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_len, bar_y + 20), (60, 60, 60), -1)
        cv2.rectangle(out, (bar_x, bar_y), (bar_x + filled, bar_y + 20), bar_col, -1)
        cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_len, bar_y + 20), (200, 200, 200), 1)
        cv2.putText(out, f"Audio: {drone_prob:.2f}", (bar_x, bar_y + 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    if confirmed:
        cv2.putText(out, f"Servo  Pan:{pan:>3}  Tilt:{tilt:>3}", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 80, 255), 2)
    return out


def draw_overlay(
    frame: np.ndarray, det_results,
    drone_prob: float, audio_thresh: float, confirmed: bool,
    pan: int, tilt: int, audio_enabled: bool,
) -> np.ndarray:
    out = det_results[0].plot()
    return _add_status_overlay(out, drone_prob, audio_thresh, confirmed, pan, tilt, audio_enabled)


def draw_overlay_tiled(
    frame: np.ndarray, dets: list,
    drone_prob: float, audio_thresh: float, confirmed: bool,
    pan: int, tilt: int, audio_enabled: bool,
) -> np.ndarray:
    """타일링/앙상블 모드용: raw det list로 직접 bbox 그리기."""
    out = _draw_raw_boxes(frame, dets)
    return _add_status_overlay(out, drone_prob, audio_thresh, confirmed, pan, tilt, audio_enabled)


# ─────────────────────────────────────────────────────────────────────────────
# 메인 실행 루프
# ─────────────────────────────────────────────────────────────────────────────

def _resize_frame(frame: np.ndarray, long_side: int) -> np.ndarray:
    """긴 변을 long_side 픽셀로 비율 유지 축소. long_side=0이면 원본 반환."""
    if long_side <= 0:
        return frame
    h, w = frame.shape[:2]
    if max(h, w) <= long_side:
        return frame
    if w >= h:
        new_w, new_h = long_side, int(h * long_side / w)
    else:
        new_h, new_w = long_side, int(w * long_side / h)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def run(args: argparse.Namespace) -> None:
    device = torch.device(
        "cuda" if args.device not in ("cpu",) and torch.cuda.is_available() else "cpu"
    )

    # ── 모델 1회 로드 ─────────────────────────────────────────────────────
    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"[오류] 가중치 파일 없음: {weights_path}")
        sys.exit(1)
    vision_model = load_vision_model(weights_path)

    # ── 앙상블: 두 번째 모델 (선택) ──────────────────────────────────────
    vision_model2 = None
    if args.weights2:
        w2 = Path(args.weights2)
        if w2.exists():
            vision_model2 = load_vision_model(w2)
            print(f"[앙상블] 두 번째 모델 로드: {w2.name}")
        else:
            print(f"[경고] --weights2 경로 없음: {w2} → 단일 모델 실행")

    audio_worker: AudioWorker | None = None
    file_provider: FileAudioProvider | None = None
    audio_enabled = not args.no_audio

    if audio_enabled:
        if not MODEL_PT.exists():
            print(f"[경고] {MODEL_PT.name} 없음 → 오디오 비활성. Day 5 먼저 실행하세요.")
            audio_enabled = False
        elif args.audio_from_source:
            # ── 파일 오디오 모드: ffmpeg로 오디오 트랙 추출 ─────────────
            if args.source == "0":
                print("[경고] --audio-from-source는 파일 소스에서만 사용 가능. 오디오 비활성.")
                audio_enabled = False
            else:
                audio_model  = load_audio_model(MODEL_PT, device)
                file_provider = FileAudioProvider(args.source, audio_model, device)
                if file_provider._empty:
                    print("[경고] 오디오 추출 실패 → 오디오 비활성.")
                    audio_enabled = False
        else:
            # ── 마이크 모드 (기존) ────────────────────────────────────────
            audio_model  = load_audio_model(MODEL_PT, device)
            audio_worker = AudioWorker(audio_model, device)
            audio_worker.start()
            time.sleep(0.3)   # 스레드 초기화 대기

    # ── 시리얼 ────────────────────────────────────────────────────────────
    ser = open_serial(args.port, args.baud)

    # ── 영상 소스 ─────────────────────────────────────────────────────────
    src = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[오류] 영상 소스 열기 실패: {args.source}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    audio_mode_str = "file" if file_provider else ("mic" if audio_worker else "OFF")
    print(f"\n[실행] conf≥{args.conf}  audio_thresh>{args.audio_thresh}  "
          f"audio={audio_mode_str}  serial={'ON' if ser else 'OFF'}  "
          f"fps={fps:.1f}  resize={args.resize}  save={args.save}")
    if not args.no_show:
        print("  ESC 또는 q → 종료\n")

    # ── 저장용 VideoWriter (첫 프레임에서 지연 초기화) ────────────────────
    writer: cv2.VideoWriter | None = None
    out_path: Path | None = None

    pan = tilt = 90   # 초기 서보 위치 (중앙)
    frame_times: list[float] = []
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.perf_counter()

            # ── 리사이즈 (8K 원본 경량화) ─────────────────────────────────
            frame = _resize_frame(frame, args.resize)

            # ── 비전 추론 (일반 / 타일링 / 앙상블) ────────────────────────
            best_conf = 0.0
            best_cx = best_cy = 0.0
            use_raw_dets = args.tile or (vision_model2 is not None)

            if args.tile:
                # 타일링: 각 타일 추론 → NMS 병합
                all_dets = tiled_predict(vision_model, frame, args.conf, args.imgsz,
                                         args.device, args.tile_size, args.tile_overlap)
                if vision_model2 is not None:
                    dets2 = tiled_predict(vision_model2, frame, args.conf, args.imgsz,
                                          args.device, args.tile_size, args.tile_overlap)
                    all_dets = _nms_dets(all_dets + dets2)
            elif vision_model2 is not None:
                # 앙상블 (타일링 없음): 두 모델 전체 프레임 추론 후 병합
                res1 = vision_model.predict(source=frame, conf=args.conf, imgsz=args.imgsz,
                                            device=args.device, verbose=False)
                res2 = vision_model2.predict(source=frame, conf=args.conf, imgsz=args.imgsz,
                                             device=args.device, verbose=False)
                all_dets = _nms_dets(_results_to_dets(res1) + _results_to_dets(res2))
            else:
                # 기존 단일 모델 전체 프레임 추론
                results = vision_model.predict(source=frame, conf=args.conf, imgsz=args.imgsz,
                                               device=args.device, verbose=False)
                # bird-conf 필터 필요 시 raw dets 경로로 전환
                if args.bird_conf > args.conf:
                    all_dets = _results_to_dets(results)
                    use_raw_dets = True

            # ── 클래스별 신뢰도 필터 (--bird-conf) ────────────────────────
            if use_raw_dets and args.bird_conf > args.conf:
                all_dets = [d for d in all_dets if d["cls"] != 1 or d["conf"] >= args.bird_conf]

            # 드론 bbox 중 confidence 최고인 것 추출
            if use_raw_dets:
                for d in all_dets:
                    if d["cls"] == DRONE_CLS_ID and d["conf"] > best_conf:
                        best_conf = d["conf"]
                        x1, y1, x2, y2 = d["xyxy"]
                        best_cx = (x1 + x2) / 2
                        best_cy = (y1 + y2) / 2
            else:
                boxes = results[0].boxes
                if boxes is not None and len(boxes):
                    for box in boxes:
                        if int(box.cls[0]) == DRONE_CLS_ID:
                            c = float(box.conf[0])
                            if c > best_conf:
                                best_conf = c
                                x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                                best_cx = (x1 + x2) / 2
                                best_cy = (y1 + y2) / 2

            # ── 오디오 확률 취득 ───────────────────────────────────────────
            if file_provider is not None:
                drone_prob = file_provider.prob_at(frame_idx / fps)
            elif audio_worker is not None:
                drone_prob = audio_worker.get_prob()
            else:
                drone_prob = 0.0

            # ── AND 룰 판정 ────────────────────────────────────────────────
            vision_ok = best_conf >= args.conf
            audio_ok  = (drone_prob > args.audio_thresh) if audio_enabled else True
            confirmed  = vision_ok and audio_ok

            # ── 서보 좌표 계산 + 시리얼 전송 ──────────────────────────────
            if confirmed:
                fh, fw = frame.shape[:2]
                pan, tilt = bbox_to_servo(best_cx, best_cy, fw, fh)
                send_servo(ser, pan, tilt)
                print(f"  [CONFIRMED] frame={frame_idx}  t={frame_idx/fps:.1f}s  "
                      f"conf={best_conf:.2f}  audio={drone_prob:.2f}  "
                      f"pan={pan}  tilt={tilt}")
            else:
                pan = tilt = 90

            # ── 오버레이 렌더링 ────────────────────────────────────────────
            if use_raw_dets:
                display = draw_overlay_tiled(
                    frame, all_dets, drone_prob,
                    args.audio_thresh, confirmed, pan, tilt, audio_enabled,
                )
            else:
                display = draw_overlay(
                    frame, results, drone_prob,
                    args.audio_thresh, confirmed, pan, tilt, audio_enabled,
                )

            # ── VideoWriter 지연 초기화 + 프레임 저장 ─────────────────────
            if args.save:
                if writer is None:
                    out_dir = BASE / args.out_dir
                    out_dir.mkdir(parents=True, exist_ok=True)
                    stem = Path(args.source).stem if args.source != "0" else "webcam"
                    out_path = out_dir / f"{stem}_fusion.mp4"
                    h_d, w_d = display.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w_d, h_d))
                    print(f"[저장] → {out_path}  ({w_d}×{h_d} @ {fps:.1f}fps)")
                writer.write(display)

            # ── 화면 출력 ──────────────────────────────────────────────────
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            frame_times.append(elapsed_ms)

            if not args.no_show:
                # FPS를 창 타이틀에 표시 (30프레임마다 갱신)
                if len(frame_times) % 30 == 0:
                    avg = sum(frame_times[-30:]) / 30
                    cv2.setWindowTitle(
                        "Anti-Drone Fusion",
                        f"Anti-Drone Fusion  |  {1000/avg:.1f} FPS  |  ESC=quit",
                    )
                cv2.imshow("Anti-Drone Fusion", display)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
            else:
                # 헤드리스: 진행 상황 100프레임마다 출력
                if frame_idx % 100 == 0:
                    avg = sum(frame_times[-100:]) / max(len(frame_times[-100:]), 1)
                    print(f"  [진행] frame={frame_idx}  t={frame_idx/fps:.1f}s  "
                          f"{1000/avg:.1f}FPS  audio={drone_prob:.3f}")

            frame_idx += 1

    finally:
        cap.release()
        if not args.no_show:
            cv2.destroyAllWindows()
        if writer is not None:
            writer.release()
            print(f"[저장완료] {out_path}")
        if audio_worker:
            audio_worker.stop()
        if file_provider:
            file_provider.cleanup()
        if ser:
            send_servo(ser, 90, 90)   # 종료 시 서보 중앙 복귀
            time.sleep(0.1)
            ser.close()

    if frame_times:
        avg = sum(frame_times) / len(frame_times)
        print(f"\n완료 — 총 {len(frame_times)}프레임  평균 {avg:.1f} ms ({1000/avg:.1f} FPS)")


# ─────────────────────────────────────────────────────────────────────────────
# argparse
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="비전+오디오 AND 룰 멀티모달 융합 (Day 6)")
    p.add_argument("--weights",      type=str,   default=str(BEST_PT),
                   help="비전 모델 가중치 경로 (기본: YOLOv11l best.pt, 없으면 RT-DETR best.pt)")
    p.add_argument("--source",       type=str,   default="0",
                   help="영상 소스 (기본 0=웹캠, 또는 mp4 파일 경로)")
    p.add_argument("--conf",         type=float, default=0.40,
                   help="드론 vision 신뢰도 임계값 (기본 0.40)")
    p.add_argument("--audio-thresh", dest="audio_thresh", type=float, default=DRONE_THRESH,
                   help=f"드론 오디오 확률 임계값 (기본 {DRONE_THRESH})")
    p.add_argument("--imgsz",        type=int,   default=512,
                   help="추론 이미지 크기 (기본 512)")
    p.add_argument("--device",       type=str,   default="0",
                   help="CUDA device (기본 '0'). CPU 사용: 'cpu'")
    p.add_argument("--no-audio",     dest="no_audio", action="store_true",
                   help="오디오 분류 비활성화 (비전만 사용)")
    p.add_argument("--audio-from-source", dest="audio_from_source", action="store_true",
                   help="마이크 대신 영상 파일의 오디오 트랙을 AudioCNN에 동기 추론 (시연용)")
    p.add_argument("--save",         action="store_true",
                   help="주석(annotated) 영상을 파일로 저장")
    p.add_argument("--out-dir",      dest="out_dir", type=str, default="results/demo_out",
                   help="저장 폴더 (기본 results/demo_out)")
    p.add_argument("--no-show",      dest="no_show", action="store_true",
                   help="cv2.imshow 창 생략 (배치/헤드리스 실행용)")
    p.add_argument("--resize",       type=int,   default=1280,
                   help="긴 변 기준 다운스케일 px (기본 1280, 0=원본 유지). 8K 원본 경량화용")
    p.add_argument("--port",         type=str,   default=None,
                   help="Arduino 시리얼 포트 (예: COM3). 미지정 시 시리얼 없이 실행")
    p.add_argument("--baud",         type=int,   default=9600,
                   help="시리얼 보드레이트 (기본 9600)")
    # ── 타일링 ────────────────────────────────────────────────────────────
    p.add_argument("--bird-conf",    dest="bird_conf", type=float, default=0.0,
                   help="새(bird) 클래스 최소 신뢰도 (기본 0=--conf와 동일). 예: 0.62")
    p.add_argument("--tile",         action="store_true",
                   help="타일링 모드: 프레임을 타일로 분할 추론 후 NMS 병합 (소형 드론 탐지 향상)")
    p.add_argument("--tile-size",    dest="tile_size",    type=int,   default=640,
                   help="타일 크기 px (기본 640)")
    p.add_argument("--tile-overlap", dest="tile_overlap", type=float, default=0.25,
                   help="타일 겹침 비율 0~1 (기본 0.25)")
    # ── 앙상블 ────────────────────────────────────────────────────────────
    p.add_argument("--weights2",     type=str,   default=None,
                   help="앙상블용 두 번째 모델 가중치 경로 (예: RT-DETR best.pt)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 62)
    print("  Day 6 — 비전+오디오 AND 룰 멀티모달 융합")
    print("=" * 62)
    print(f"  weights       : {args.weights}")
    print(f"  source        : {args.source}")
    print(f"  vision conf   : ≥ {args.conf}")
    print(f"  audio thresh  : > {args.audio_thresh}")
    if args.no_audio:
        print(f"  오디오        : 비활성 (--no-audio)")
    elif args.audio_from_source:
        print(f"  오디오        : 파일 오디오 동기 모드 (--audio-from-source)")
    else:
        print(f"  오디오        : 실시간 마이크")
    print(f"  resize        : {args.resize}px (0=원본)")
    print(f"  save          : {'ON → ' + args.out_dir if args.save else 'OFF'}")
    print(f"  no-show       : {args.no_show}")
    print(f"  시리얼 포트   : {args.port or '없음 (화면 표시만)'}")
    if args.tile:
        print(f"  타일링        : ON  tile_size={args.tile_size}  overlap={args.tile_overlap}")
    if args.weights2:
        print(f"  앙상블 모델2  : {args.weights2}")
    print("=" * 62)

    run(args)


if __name__ == "__main__":
    main()

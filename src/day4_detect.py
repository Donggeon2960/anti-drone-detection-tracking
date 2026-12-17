"""
Day 4 — RT-DETR 탐지 시각화 + test 세트 정확도 측정
  - 학습된 best.pt 로 test/images 정지 이미지 추론 → bbox 이미지 저장
  - test_videos/*.mp4 영상 추론 → bbox 영상 저장 + 프레임당 FPS 로깅
  - test 세트 mAP/Precision/Recall 전체 + 클래스별 출력

Usage:
    # 전체 (기본 — 정확도 + 이미지 30장 + 영상 3개)
    .venv\\Scripts\\python.exe -u src\\day4_detect.py

    # 정확도 지표만 (빠름)
    .venv\\Scripts\\python.exe -u src\\day4_detect.py --source metrics

    # 영상 추론만
    .venv\\Scripts\\python.exe -u src\\day4_detect.py --source videos

    # 이미지 50장만
    .venv\\Scripts\\python.exe -u src\\day4_detect.py --source images --max-images 50

    # CPU 추론 (GPU 학습 중 경합 회피)
    .venv\\Scripts\\python.exe -u src\\day4_detect.py --source videos --device cpu

주의:
    - RT-DETR 학습이 진행 중이면 GPU 경합 → --device cpu 권장 (영상/이미지 추론)
    - 학습 완료 후 best.pt 갱신되면 --source metrics 재실행으로 최종 지표 반영
"""

import argparse
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

BASE      = Path(__file__).parent.parent
# 기본값: YOLOv11l (Day 7 이후). RT-DETR 사용 시 --weights 로 지정
_YOLO_PT   = BASE / "results" / "runs" / "yolo11l_drone"  / "weights" / "best.pt"
_RTDETR_PT = BASE / "results" / "runs" / "rtdetr_drone"   / "weights" / "best.pt"
BEST       = _YOLO_PT if _YOLO_PT.exists() else _RTDETR_PT
# data yaml도 모델에 맞게 자동 선택 (parse_args 이후 결정)
DATA_3CLS  = BASE / "data.yaml"
DATA_2CLS  = BASE / "data_2class.yaml"
TEST_VIDS  = BASE / "test_videos"
TEST_IMGS  = BASE / "test" / "images"
OUT        = BASE / "results" / "day4"

# CLASS_NAMES: 모델 로드 시 자동 결정 (2-class=drone/bird, 3-class=drone/bird/branch)
CLASS_NAMES_2 = ["drone", "bird"]
CLASS_NAMES_3 = ["drone", "bird", "branch"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="탐지 시각화 + 정확도 측정 (RT-DETR / YOLOv11l 공용, Day 4)")
    p.add_argument(
        "--weights", type=str, default=str(BEST),
        help="가중치 경로 (기본: YOLOv11l best.pt, 없으면 RT-DETR best.pt)",
    )
    p.add_argument("--conf",       type=float, default=0.25, help="confidence 임계값 (기본 0.25)")
    p.add_argument("--imgsz",      type=int,   default=512,  help="추론 이미지 크기 (학습과 동일, 기본 512)")
    p.add_argument("--device",     type=str,   default="0",  help="CUDA device (기본 '0'). CPU: 'cpu'")
    p.add_argument(
        "--source", type=str, default="all",
        choices=["all", "metrics", "images", "videos"],
        help="실행 모드 — all: 전부 / metrics: 정확도만 / images: 이미지만 / videos: 영상만",
    )
    p.add_argument(
        "--max-images", dest="max_images", type=int, default=30,
        help="이미지 추론 최대 샘플 수 (0=전체, 기본 30)",
    )
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: test 세트 정확도 측정
# ─────────────────────────────────────────────────────────────────────────────

def run_metrics(model, args: argparse.Namespace) -> None:
    """test 세트 정확도 측정 — mAP/P/R 전체 + 클래스별 mAP 표 출력"""
    print("\n" + "=" * 62)
    print("  [Step 1] test 세트 정확도 측정 (data.yaml → test split)")
    print("=" * 62)

    if not DATA.exists():
        print(f"[오류] data.yaml 없음: {DATA}")
        return

    metrics = model.val(
        data=str(DATA),
        split="test",
        imgsz=args.imgsz,
        device=args.device,
        verbose=False,
    )

    # ── 결과 출력 ────────────────────────────────────────────────
    sep  = "├──────────┼──────────┼──────────┼──────────┼──────────┤"
    top  = "┌──────────┬──────────┬──────────┬──────────┬──────────┐"
    bot  = "└──────────┴──────────┴──────────┴──────────┴──────────┘"
    hdr  = "│ 클래스   │  mAP50   │ mAP50-95 │ Precision│  Recall  │"
    fmt  = "│ {:<8} │ {:>8.4f} │ {:>8.4f} │ {:>8} │ {:>8} │"

    print("\n" + top)
    print("│{:^52}│".format("  Test Set 정확도 리포트  "))
    print(sep.replace("├", "├").replace("┼", "┼").replace("┤", "┤"))
    print(hdr)
    print(sep)

    # 전체 (ALL)
    print(fmt.format(
        "ALL",
        metrics.box.map50,
        metrics.box.map,
        f"{metrics.box.mp:.4f}",
        f"{metrics.box.mr:.4f}",
    ))
    print(sep)

    # 클래스별 — ap50: list[클래스별 AP@50], ap: list[클래스별 AP@50:95]
    ap50_list = getattr(metrics.box, "ap50", None)
    ap_list   = getattr(metrics.box, "ap",   None)

    if ap50_list is not None and ap_list is not None:
        for i, name in enumerate(CLASS_NAMES):
            ap50_val = float(ap50_list[i]) if i < len(ap50_list) else float("nan")
            ap_val   = float(ap_list[i])   if i < len(ap_list)   else float("nan")
            print(fmt.format(name, ap50_val, ap_val, "—", "—"))
    print(bot)

    print(f"\n  ★ 종합: mAP@50 = {metrics.box.map50:.4f}  |  mAP@50:95 = {metrics.box.map:.4f}")
    print(f"         Precision = {metrics.box.mp:.4f}  |  Recall = {metrics.box.mr:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: 정지 이미지 추론 + bbox 이미지 저장
# ─────────────────────────────────────────────────────────────────────────────

def run_images(model, args: argparse.Namespace) -> None:
    """test/images에서 최대 max_images장 추론 → bbox 이미지 저장"""
    import cv2

    out_dir = OUT / "images_pred"
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted(TEST_IMGS.glob("*.jpg")) + sorted(TEST_IMGS.glob("*.jpeg")) + sorted(TEST_IMGS.glob("*.png"))
    if not imgs:
        print(f"[경고] 이미지 없음: {TEST_IMGS}")
        return

    total = len(imgs) if args.max_images == 0 else min(args.max_images, len(imgs))
    imgs  = imgs[:total]

    print("\n" + "=" * 62)
    print(f"  [Step 2] 이미지 추론  ({total}장 → {out_dir})")
    print("=" * 62)

    saved = 0
    for i, img_path in enumerate(imgs):
        results = model.predict(
            source=str(img_path),
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )
        for result in results:
            plotted  = result.plot()               # BGR ndarray (ultralytics 자동 시각화)
            out_path = out_dir / img_path.name
            cv2.imwrite(str(out_path), plotted)
            saved += 1

        if (i + 1) % 10 == 0 or (i + 1) == total:
            print(f"    {i + 1}/{total} 처리 완료...")

    print(f"  ✓ {saved}장 저장 → {out_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: 영상 추론 + bbox 영상 저장 + FPS 로깅
# ─────────────────────────────────────────────────────────────────────────────

def run_videos(model, args: argparse.Namespace) -> None:
    """test_videos/*.mp4 영상 추론 → bbox 영상 저장 + 프레임당 지연시간 로깅"""
    import cv2

    out_dir = OUT / "videos_pred"
    out_dir.mkdir(parents=True, exist_ok=True)

    vids = sorted(TEST_VIDS.glob("*.mp4"))
    if not vids:
        print(f"[경고] 영상 없음: {TEST_VIDS}")
        return

    print("\n" + "=" * 62)
    print(f"  [Step 3] 영상 추론  ({len(vids)}개 → {out_dir})")
    print("=" * 62)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for vid_path in vids:
        cap = cv2.VideoCapture(str(vid_path))
        if not cap.isOpened():
            print(f"  [경고] 영상 열기 실패: {vid_path.name}")
            continue

        fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frm  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_path = out_dir / (vid_path.stem + "_pred.mp4")
        writer   = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

        print(f"\n  처리 중: {vid_path.name}")
        print(f"    {n_frm} frames  /  {fps:.1f} fps  /  {width}×{height}")

        frame_times: list[float] = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.perf_counter()
            results = model.predict(
                source=frame,
                conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            frame_times.append(elapsed_ms)

            plotted = results[0].plot()
            writer.write(plotted)
            frame_idx += 1

            if frame_idx % 50 == 0:
                last50_ms  = frame_times[-50:]
                avg_ms     = sum(last50_ms) / len(last50_ms)
                print(f"    frame {frame_idx:>4}/{n_frm}  "
                      f"avg {avg_ms:.1f} ms/frame  ({1000.0 / avg_ms:.1f} FPS)")

        cap.release()
        writer.release()

        if frame_times:
            avg_ms  = sum(frame_times) / len(frame_times)
            avg_fps = 1000.0 / avg_ms
            print(f"  ✓ {frame_idx}frames  평균 {avg_ms:.1f} ms/frame ({avg_fps:.1f} FPS)  "
                  f"→ {out_path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"[오류] 가중치 파일 없음: {weights_path}")
        print("       YOLOv11l: src/day7_yolo.py  |  RT-DETR: src/day3_rtdetr.py")
        sys.exit(1)

    # ── 모델 타입 자동 감지 (RT-DETR vs YOLO) ─────────────────────
    run_name = weights_path.parent.parent.name.lower()
    is_rtdetr = "rtdetr" in run_name or "rtdetr" in weights_path.stem.lower()

    if is_rtdetr:
        from ultralytics import RTDETR  # noqa: PLC0415
        model = RTDETR(str(weights_path))
        data_yaml   = DATA_3CLS
        class_names = CLASS_NAMES_3
        model_label = "RT-DETR-L (3-class)"
    else:
        from ultralytics import YOLO    # noqa: PLC0415
        model = YOLO(str(weights_path))
        data_yaml   = DATA_2CLS if DATA_2CLS.exists() else DATA_3CLS
        class_names = CLASS_NAMES_2
        model_label = "YOLOv11l (2-class)"

    # run_metrics에서 CLASS_NAMES 참조 → 모듈 수준 변수 갱신
    global CLASS_NAMES   # noqa: PLW0603
    CLASS_NAMES = class_names  # type: ignore[assignment]

    # DATA도 갱신 (run_metrics 내부 참조용)
    global DATA          # noqa: PLW0603
    DATA = data_yaml     # type: ignore[assignment]

    print("=" * 62)
    print(f"  Day 4 — 탐지 시각화 + 정확도 측정  [{model_label}]")
    print("=" * 62)
    print(f"  weights  : {weights_path}")
    print(f"  data     : {data_yaml.name}")
    print(f"  classes  : {class_names}")
    print(f"  conf     : {args.conf}")
    print(f"  imgsz    : {args.imgsz}")
    print(f"  device   : {args.device}")
    print(f"  source   : {args.source}")
    if args.source in ("images", "all"):
        n = args.max_images if args.max_images > 0 else "전체"
        print(f"  max-imgs : {n}")
    print("=" * 62)

    if args.source in ("metrics", "all"):
        run_metrics(model, args)
    if args.source in ("images", "all"):
        run_images(model, args)
    if args.source in ("videos", "all"):
        run_videos(model, args)

    print("\n" + "=" * 62)
    print("  Day 4 완료!")
    if args.source in ("images", "videos", "all"):
        print(f"  결과 위치: {OUT}")
    print("  다음: src/day7b_compare.py (RT-DETR vs YOLOv11l 비교)")
    print("=" * 62)


if __name__ == "__main__":
    main()

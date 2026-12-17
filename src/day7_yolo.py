"""
Day 7 — YOLOv11l 탐지 모델 학습 (2-class: drone / bird)
  - 사전학습 yolo11l.pt 에서 Fine-tuning
  - mosaic / mixup / copy_paste 증강 활성화 (RT-DETR과 차별화)
  - 데이터: data_2class.yaml (branch 제거된 2-class 데이터셋)
  - Early stopping: --patience (val mAP 개선 없을 시 조기 종료)
  - 중단/재개: --resume 플래그

왜 YOLOv11l인가:
  - RT-DETR은 mosaic 증강 비활성화 필수 → 작은 물체 불리
  - YOLOv11l은 mosaic=1.0 + copy_paste 가능 → 저해상도(224px) 환경에서 유리
  - 에폭당 학습 시간 2~3배 빠름 (RTX 3070 기준 ~10~15분)

Usage:
    # 본 학습 (권장)
    .venv\\Scripts\\python.exe -u src\\day7_yolo.py

    # 중단 후 재개
    .venv\\Scripts\\python.exe -u src\\day7_yolo.py --resume

    # 스모크 테스트 (1 epoch)
    .venv\\Scripts\\python.exe -u src\\day7_yolo.py --epochs 1 --batch 8

    # OOM 발생 시
    .venv\\Scripts\\python.exe -u src\\day7_yolo.py --batch 8

속도/VRAM 메모:
    batch=16  — yolo11l@512 RTX 3070 8GB에서 통상 적재 가능 (OOM 시 --batch 8)
    mosaic     — 이미지 4장 합성이지만 512×512 → VRAM 소비 RT-DETR보다 낮음
    cache=disk — 최초 epoch .npy 저장(약 8GB), 이후 I/O 가속
    workers=4  — Windows 멀티프로세스 DataLoader 권장값
"""

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

BASE     = Path(__file__).parent.parent
DATA     = BASE / "data_2class.yaml"
RUNS     = BASE / "results" / "runs"
RUN_NAME = "yolo11l_drone"
WEIGHTS  = RUNS / RUN_NAME / "weights"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv11l 드론 탐지 학습 (2-class: drone/bird)")
    p.add_argument("--data",     type=str,   default=None,  help="데이터 yaml 경로 (기본: data_2class.yaml)")
    p.add_argument("--epochs",   type=int,   default=100,   help="최대 epoch 수 (기본 100, early-stop으로 조기 종료)")
    p.add_argument("--batch",    type=int,   default=16,    help="배치 크기 (기본 16, OOM 시 8 시도)")
    p.add_argument("--imgsz",    type=int,   default=512,   help="입력 이미지 크기 (기본 512, RT-DETR 비교 일치)")
    p.add_argument("--patience", type=int,   default=20,    help="Early stopping patience (기본 20)")
    p.add_argument("--device",   type=str,   default="0",   help="CUDA device (기본 '0')")
    p.add_argument("--cache",    type=str,   default="disk", help="데이터 캐싱 (disk/ram/False)")
    p.add_argument("--workers",  type=int,   default=4,     help="DataLoader 워커 수 (기본 4)")
    p.add_argument("--name",     type=str,   default=None,  help="실험 이름 (기본: yolo11l_drone). 새 실험은 다른 이름 지정 권장")
    p.add_argument("--resume",   action="store_true",       help="last.pt 에서 학습 재개")
    p.add_argument("--lr0",      type=float, default=0.01,  help="초기 LR (기본 0.01)")
    # 증강 파라미터 오버라이드 (실험용)
    p.add_argument("--mosaic",       type=float, default=1.0,  help="mosaic 증강 확률 (기본 1.0)")
    p.add_argument("--mixup",        type=float, default=0.1,  help="mixup 증강 확률 (기본 0.1)")
    p.add_argument("--copy-paste",   dest="copy_paste", type=float, default=0.2,
                   help="copy-paste 증강 확률 (기본 0.2)")
    p.add_argument("--close-mosaic", dest="close_mosaic", type=int, default=10,
                   help="마지막 N epoch에서 mosaic 비활성 (기본 10, 수렴 안정화)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    from ultralytics import YOLO  # noqa: PLC0415

    data_path = Path(args.data) if args.data else DATA
    run_name  = args.name if args.name else RUN_NAME

    print("=" * 62)
    print("  Day 7 — YOLOv11l 드론 탐지 학습 (2-class)")
    print("=" * 62)
    print(f"  data yaml        : {data_path}")
    print(f"  출력 경로        : {RUNS / run_name}")
    print(f"  epochs           : {args.epochs}")
    print(f"  batch            : {args.batch}")
    print(f"  imgsz            : {args.imgsz}")
    print(f"  patience         : {args.patience}")
    print(f"  device           : {args.device}")
    print(f"  cache            : {args.cache}")
    print(f"  workers          : {args.workers}")
    print(f"  mosaic           : {args.mosaic}  (RT-DETR은 0.0으로 비활성, YOLO 차별점)")
    print(f"  mixup            : {args.mixup}")
    print(f"  copy_paste       : {args.copy_paste}")
    print(f"  close_mosaic     : {args.close_mosaic} epochs")
    print(f"  lr0              : {args.lr0}")
    print(f"  resume           : {args.resume}")
    print("=" * 62)

    if not data_path.exists():
        print(f"[오류] yaml 없음: {data_path}")
        sys.exit(1)

    # ── 재개 모드 ──────────────────────────────────────────────────
    if args.resume:
        last_pt = WEIGHTS / "last.pt"
        if not last_pt.exists():
            print(f"[오류] resume 대상 없음: {last_pt}")
            print("       먼저 최초 학습을 실행하세요.")
            sys.exit(1)
        print(f"[재개] {last_pt} 에서 이어받기...")
        model = YOLO(str(last_pt))
        model.train(
            data=str(data_path),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            patience=args.patience,
            device=args.device,
            cache=args.cache,
            workers=args.workers,
            cos_lr=True,
            mosaic=args.mosaic,
            mixup=args.mixup,
            copy_paste=args.copy_paste,
            close_mosaic=args.close_mosaic,
            project=str(RUNS),
            name=run_name,
            exist_ok=True,
            resume=True,
        )

    # ── 최초 학습 ──────────────────────────────────────────────────
    else:
        print("[학습] yolo11l.pt 사전학습 가중치 로드 (최초 실행 시 자동 다운로드)...")
        model = YOLO("yolo11l.pt")
        model.train(
            data=str(data_path),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            patience=args.patience,
            device=args.device,
            cache=args.cache,
            workers=args.workers,
            cos_lr=True,
            lr0=args.lr0,
            mosaic=args.mosaic,
            mixup=args.mixup,
            copy_paste=args.copy_paste,
            close_mosaic=args.close_mosaic,
            fliplr=0.5,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            project=str(RUNS),
            name=run_name,
            exist_ok=True,
        )

    # ── 검증 (test split) ──────────────────────────────────────────
    best_pt = RUNS / run_name / "weights" / "best.pt"
    if best_pt.exists():
        print("\n[검증] best.pt 로 test 세트 평가...")
        best_model = YOLO(str(best_pt))
        metrics = best_model.val(
            data=str(DATA),
            split="test",
            device=args.device,
            verbose=True,
        )
        print("\n=== 최종 Test 지표 ===")
        print(f"  mAP50     : {metrics.box.map50:.4f}")
        print(f"  mAP50-95  : {metrics.box.map:.4f}")
        print(f"  Precision : {metrics.box.mp:.4f}")
        print(f"  Recall    : {metrics.box.mr:.4f}")

        # 클래스별 AP
        ap50_list = getattr(metrics.box, "ap50", None)
        if ap50_list is not None:
            class_names = ["drone", "bird"]
            print("\n  클래스별 AP@50:")
            for i, name in enumerate(class_names):
                if i < len(ap50_list):
                    print(f"    {name:8s}: {float(ap50_list[i]):.4f}")
    else:
        print(f"\n[경고] best.pt 없음 ({best_pt}). 학습이 완료됐는지 확인하세요.")

    print(f"\n완료. 가중치 저장 위치: {RUNS / run_name / 'weights'}")
    print("다음: src/day7b_compare.py (RT-DETR vs YOLOv11l 비교 평가)")


if __name__ == "__main__":
    main()

"""
Day 3 — RT-DETR-L 탐지 모델 학습  (ViT 인코더 기반 detector)
  - 사전학습 rtdetr-l.pt 에서 Fine-tuning (3-class: drone / bird / branch)
  - Early stopping: --patience (val mAP 개선 없을 시 조기 종료)
  - 중단/재개: --resume 플래그 → results/runs/rtdetr_drone/weights/last.pt 에서 이어받기

Usage:
    # 본 학습 (권장 설정, ~50 epoch)
    .venv\\Scripts\\python.exe -u src\\day3_rtdetr.py

    # 중단 후 재개
    .venv\\Scripts\\python.exe -u src\\day3_rtdetr.py --resume

    # 빠른 스모크 테스트 (1 epoch)
    .venv\\Scripts\\python.exe -u src\\day3_rtdetr.py --epochs 1 --batch 4

    # OOM 발생 시
    .venv\\Scripts\\python.exe -u src\\day3_rtdetr.py --batch 4 --imgsz 512

속도 최적화 포인트 (RTX 3070 Laptop 8GB):
    mosaic=0.0 — mosaic이 이미지 4장→1024×1024로 합쳐 VRAM 초과 → 8GB VRAM에서는 반드시 비활성
    cache=disk — epoch1에 512×512 .npy 저장(~23GB), epoch2부터 GPU 활용률 21%→70%+ 예상
    batch=4    — VRAM 여유 확보용 기본값. mosaic 끄면 8도 가능하나 4가 안전
    imgsz=512  — 원본이 저해상도라 640→512 다운으로 연산량 약 36% 감소
    workers=4  — Windows 멀티프로세스 데이터로더 (과도하면 오히려 느림)
"""

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

BASE   = Path(__file__).parent.parent          # 프로젝트 루트
DATA   = BASE / "data.yaml"
RUNS   = BASE / "results" / "runs"
RUN_NAME    = "rtdetr_drone"
WEIGHTS     = RUNS / RUN_NAME / "weights"
FT_RUN_NAME = "rtdetr_drone_ft"
FT_WEIGHTS  = RUNS / FT_RUN_NAME / "weights"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RT-DETR-L 드론 탐지 학습 (ViT 인코더)")
    p.add_argument("--epochs",   type=int,   default=50,    help="최대 epoch 수 (기본 50, early-stop으로 자동 조기 종료)")
    p.add_argument("--batch",    type=int,   default=4,     help="배치 크기 (기본 4, VRAM 여유 시 8 시도)")
    p.add_argument("--imgsz",    type=int,   default=512,   help="입력 이미지 크기 (기본 512, 정확도 중시 시 640)")
    p.add_argument("--patience", type=int,   default=20,    help="Early stopping patience (기본 20)")
    p.add_argument("--device",   type=str,   default="0",   help="CUDA device (기본 '0')")
    p.add_argument("--cache",    type=str,   default="disk", help="데이터 캐싱 방식 (disk/ram/False). disk: 최초 epoch에 .npy 저장→이후 빠름. ram: 24GB 이상 필요")
    p.add_argument("--workers",  type=int,   default=4,     help="DataLoader 워커 수 (기본 4, Windows 권장)")
    p.add_argument("--mosaic",   type=float, default=0.0,   help="mosaic 증강 확률 (기본 0.0=비활성, 1.0=항상. VRAM 8GB 이하에서는 0.0 권장)")
    p.add_argument("--cos_lr",   action="store_true", default=True, help="코사인 LR 스케줄 (기본 활성화)")
    p.add_argument("--freeze",   type=int,   default=10,    help="backbone 동결 레이어 수 (기본 10, 0=비활성)")
    p.add_argument("--resume",   action="store_true",       help="last.pt 에서 학습 재개")
    p.add_argument("--finetune", action="store_true",       help="best.pt 에서 새 run(rtdetr_drone_ft)으로 fine-tune (낮은 LR)")
    p.add_argument("--lr0",      type=float, default=None,  help="초기 LR override (fine-tune 시 기본 0.001, 최초 학습 시 기본 0.01)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ultralytics 임포트는 여기서 해야 ultralytics 로깅도 line-buffered 적용
    from ultralytics import RTDETR  # noqa: PLC0415

    print("=" * 60)
    print("  RT-DETR-L 드론 탐지 학습 (ViT 인코더 기반)")
    print("=" * 60)
    print(f"  data.yaml : {DATA}")
    print(f"  출력 경로 : {RUNS / RUN_NAME}")
    print(f"  epochs    : {args.epochs}")
    print(f"  batch     : {args.batch}")
    print(f"  imgsz     : {args.imgsz}")
    print(f"  patience  : {args.patience}")
    print(f"  device    : {args.device}")
    print(f"  cache     : {args.cache}")
    print(f"  workers   : {args.workers}")
    print(f"  mosaic    : {args.mosaic}")
    print(f"  freeze    : {args.freeze} layers")
    print(f"  resume    : {args.resume}")
    print(f"  finetune  : {args.finetune}")
    print(f"  lr0       : {args.lr0 if args.lr0 is not None else '기본값'}")
    print("=" * 60)

    if not DATA.exists():
        print(f"[오류] data.yaml 을 찾을 수 없습니다: {DATA}")
        sys.exit(1)

    # ── fine-tune 모드 (best.pt → 새 run, 낮은 LR) ─────────────────
    if args.finetune:
        best_src = WEIGHTS / "best.pt"
        if not best_src.exists():
            print(f"[오류] fine-tune 시작점 best.pt 가 없습니다: {best_src}")
            sys.exit(1)
        lr0 = args.lr0 if args.lr0 is not None else 0.001   # 기본 LR의 1/10
        print(f"[fine-tune] {best_src} 에서 시작 → 새 run '{FT_RUN_NAME}' (lr0={lr0})")
        model = RTDETR(str(best_src))
        model.train(
            data=str(DATA),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            patience=args.patience,
            device=args.device,
            cache=args.cache,
            workers=args.workers,
            mosaic=args.mosaic,
            cos_lr=args.cos_lr,
            freeze=args.freeze if args.freeze > 0 else None,
            optimizer="SGD",        # auto를 쓰면 lr0 무시되므로 명시
            lr0=lr0,
            warmup_epochs=0,        # fine-tune 시 warmup 제거 (best.pt 가중치 교란 방지)
            warmup_bias_lr=lr0,     # bias LR도 lr0와 동일하게 (기본값 0.1이 bias 교란 원인)
            project=str(RUNS),
            name=FT_RUN_NAME,
            exist_ok=True,
        )
        active_weights = FT_WEIGHTS

    # ── 재개 모드 ──────────────────────────────────────────────────
    elif args.resume:
        last_pt = WEIGHTS / "last.pt"
        if not last_pt.exists():
            print(f"[오류] resume 대상 가중치가 없습니다: {last_pt}")
            print("       먼저 최초 학습을 실행하세요: python src/day3_rtdetr.py --epochs 100")
            sys.exit(1)
        print(f"[재개] {last_pt} 에서 이어받기...")
        model = RTDETR(str(last_pt))
        model.train(
            data=str(DATA),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            patience=args.patience,
            device=args.device,
            cache=args.cache,
            workers=args.workers,
            mosaic=args.mosaic,
            cos_lr=args.cos_lr,
            freeze=args.freeze if args.freeze > 0 else None,
            project=str(RUNS),
            name=RUN_NAME,
            exist_ok=True,
            resume=True,
        )
        active_weights = WEIGHTS

    # ── 최초 학습 ──────────────────────────────────────────────────
    else:
        lr0 = args.lr0 if args.lr0 is not None else 0.01
        print("[학습] rtdetr-l.pt 사전학습 가중치 로드 (최초 실행 시 자동 다운로드)...")
        model = RTDETR("rtdetr-l.pt")
        model.train(
            data=str(DATA),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            patience=args.patience,
            device=args.device,
            cache=args.cache,
            workers=args.workers,
            mosaic=args.mosaic,
            cos_lr=args.cos_lr,
            freeze=args.freeze if args.freeze > 0 else None,
            lr0=lr0,
            project=str(RUNS),
            name=RUN_NAME,
            exist_ok=False,
        )
        active_weights = WEIGHTS

    # ── 검증 ──────────────────────────────────────────────────────
    best_pt = active_weights / "best.pt"
    if best_pt.exists():
        print("\n[검증] best.pt 로 validation 실행...")
        best_model = RTDETR(str(best_pt))
        metrics = best_model.val(data=str(DATA), device=args.device)
        print("\n=== 최종 검증 지표 ===")
        print(f"  mAP50     : {metrics.box.map50:.4f}")
        print(f"  mAP50-95  : {metrics.box.map:.4f}")
        print(f"  Precision : {metrics.box.mp:.4f}")
        print(f"  Recall    : {metrics.box.mr:.4f}")
    else:
        print(f"\n[경고] best.pt 를 찾을 수 없습니다 ({best_pt}). 학습이 정상 완료됐는지 확인하세요.")

    print(f"\n완료. 가중치 저장 위치: {WEIGHTS}")
    print("다음: src/day4_detect.py (탐지 결과 시각화)")


if __name__ == "__main__":
    main()

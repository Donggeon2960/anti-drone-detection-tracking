"""
Day 7b — RT-DETR(3-class) vs YOLOv11l(2-class) 비교 평가
  두 모델을 각각의 test 세트에서 평가하고 drone/bird 성능을 나란히 비교.
  결과를 MODEL_COMPARISON.md로 저장 (캡스톤 발표용).

비교 방법:
  - RT-DETR: data.yaml (3-class) test split → drone/bird AP 추출
  - YOLOv11l: data_2class.yaml (2-class) test split → drone/bird AP
  - 동일 test 이미지 기반, drone/bird 기준 라벨은 동일 → 비교 유효

Usage:
    .venv\\Scripts\\python.exe -u src\\day7b_compare.py

    # 특정 가중치 비교
    .venv\\Scripts\\python.exe -u src\\day7b_compare.py --yolo results/runs/yolo11l_drone/weights/best.pt
"""

import argparse
import sys
from datetime import date
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

BASE      = Path(__file__).parent.parent
DATA_3CLS = BASE / "data.yaml"
DATA_2CLS = BASE / "data_2class.yaml"
RTDETR_PT = BASE / "results" / "runs" / "rtdetr_drone"  / "weights" / "best.pt"
YOLO_PT   = BASE / "results" / "runs" / "yolo11l_drone" / "weights" / "best.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RT-DETR vs YOLOv11l 비교 평가 (Day 7b)")
    p.add_argument("--rtdetr", type=str, default=str(RTDETR_PT), help="RT-DETR best.pt 경로")
    p.add_argument("--yolo",   type=str, default=str(YOLO_PT),   help="YOLOv11l best.pt 경로")
    p.add_argument("--device", type=str, default="0",            help="CUDA device (기본 '0')")
    p.add_argument("--imgsz",  type=int, default=512,            help="평가 이미지 크기 (기본 512)")
    return p.parse_args()


def eval_model(model, data_yaml: str, device: str, imgsz: int, split: str = "test"):
    """ultralytics model.val() 실행 후 metrics 반환"""
    return model.val(
        data=data_yaml,
        split=split,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )


def fmt(v) -> str:
    try:
        return f"{float(v):.4f}"
    except Exception:
        return "  —   "


def print_table(rtdetr_m, yolo_m) -> None:
    """두 모델 결과를 나란히 출력"""
    top = "┌──────────────┬───────────────────────┬───────────────────────┐"
    sep = "├──────────────┼───────────────────────┼───────────────────────┤"
    bot = "└──────────────┴───────────────────────┴───────────────────────┘"
    hd  = "│ {:<12} │ {:^21} │ {:^21} │"
    row = "│ {:<12} │ {:>21} │ {:>21} │"

    print("\n" + top)
    print(hd.format("지표", "RT-DETR-L (3cls)", "YOLOv11l (2cls)"))
    print(sep)

    def get_all(m):
        if m is None:
            return "없음", "없음", "없음", "없음"
        return fmt(m.box.map50), fmt(m.box.map), fmt(m.box.mp), fmt(m.box.mr)

    r_m50, r_m, r_p, r_r = get_all(rtdetr_m)
    y_m50, y_m, y_p, y_r = get_all(yolo_m)

    print(row.format("mAP@50",    r_m50, y_m50))
    print(row.format("mAP@50:95", r_m,   y_m))
    print(row.format("Precision", r_p,   y_p))
    print(row.format("Recall",    r_r,   y_r))
    print(sep)

    # 클래스별 AP@50
    def get_ap50(m, idx: int) -> str:
        if m is None:
            return "없음"
        ap50 = getattr(m.box, "ap50", None)
        if ap50 is not None and idx < len(ap50):
            return fmt(ap50[idx])
        return "  —   "

    # RT-DETR: drone=0, bird=1  /  YOLOv11l: drone=0, bird=1 (동일)
    print(row.format("drone AP50", get_ap50(rtdetr_m, 0), get_ap50(yolo_m, 0)))
    print(row.format("bird  AP50", get_ap50(rtdetr_m, 1), get_ap50(yolo_m, 1)))
    print(bot)


def build_markdown(rtdetr_m, yolo_m, args: argparse.Namespace) -> str:
    def g(m, attr: str) -> str:
        if m is None:
            return "N/A"
        try:
            return f"{float(getattr(m.box, attr)):.4f}"
        except Exception:
            return "N/A"

    def g_ap50(m, idx: int) -> str:
        if m is None:
            return "N/A"
        ap50 = getattr(m.box, "ap50", None)
        if ap50 is not None and idx < len(ap50):
            return f"{float(ap50[idx]):.4f}"
        return "N/A"

    delta_map50 = ""
    if rtdetr_m is not None and yolo_m is not None:
        diff = yolo_m.box.map50 - rtdetr_m.box.map50
        sign = "+" if diff >= 0 else ""
        delta_map50 = f"(Δ {sign}{diff:.4f})"

    lines = [
        f"# 모델 비교 — RT-DETR-L vs YOLOv11l",
        f"",
        f"작성일: {date.today()}",
        f"",
        f"## 개요",
        f"",
        f"| 항목 | RT-DETR-L | YOLOv11l |",
        f"|------|-----------|----------|",
        f"| 클래스 | drone / bird / branch (3) | drone / bird (2) |",
        f"| 증강 | mosaic=0.0 (비활성) | mosaic=1.0, mixup, copy_paste |",
        f"| 학습 에폭당 | ~35분 (RTX 3070) | ~10~15분 |",
        f"| 가중치 | {Path(args.rtdetr).name} | {Path(args.yolo).name} |",
        f"",
        f"## Test 세트 성능 비교",
        f"",
        f"| 지표 | RT-DETR-L (3cls) | YOLOv11l (2cls) |",
        f"|------|-----------------|-----------------|",
        f"| mAP@50     | {g(rtdetr_m,'map50')} | {g(yolo_m,'map50')} {delta_map50} |",
        f"| mAP@50:95  | {g(rtdetr_m,'map')}   | {g(yolo_m,'map')}   |",
        f"| Precision  | {g(rtdetr_m,'mp')}    | {g(yolo_m,'mp')}    |",
        f"| Recall     | {g(rtdetr_m,'mr')}    | {g(yolo_m,'mr')}    |",
        f"| drone AP50 | {g_ap50(rtdetr_m,0)}  | {g_ap50(yolo_m,0)}  |",
        f"| bird  AP50 | {g_ap50(rtdetr_m,1)}  | {g_ap50(yolo_m,1)}  |",
        f"",
        f"## 분석",
        f"",
        f"- **RT-DETR baseline**: test mAP50=0.6713, drone AP50=0.6574, bird AP50=0.7086",
        f"  - branch 클래스 포함. background→branch 오탐 0.72가 지표를 깎음.",
        f"  - mosaic 비활성화 필수 → 소형 물체 증강 없음.",
        f"- **YOLOv11l**: branch 제거(2-class) + mosaic/mixup/copy_paste 증강.",
        f"  - branch 라벨 노이즈 제거 → precision 개선 기대.",
        f"  - mosaic 1.0 → 작은 드론을 다양한 위치/배경 조합에서 학습.",
        f"",
        f"## 한계 / 결론",
        f"",
        f"- 원본 이미지 해상도가 224×125px 수준으로 매우 낮음.",
        f"  → 어떤 모델·증강을 써도 mAP 절대값의 천장이 존재.",
        f"- software-only 개선의 한계 내에서 YOLOv11l이 RT-DETR 대비",
        f"  drone recall·precision을 소폭이라도 개선하는지 확인.",
        f"- 향후 고해상도 데이터셋 도입 시 YOLOv11l 재학습으로 본격 개선 가능.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()

    print("=" * 62)
    print("  Day 7b — RT-DETR vs YOLOv11l 비교 평가")
    print("=" * 62)

    rtdetr_m = yolo_m = None

    # ── RT-DETR 평가 ──────────────────────────────────────────────
    rtdetr_path = Path(args.rtdetr)
    if rtdetr_path.exists():
        print(f"\n[1/2] RT-DETR-L 평가: {rtdetr_path.name}")
        from ultralytics import RTDETR  # noqa: PLC0415
        rtdetr_model = RTDETR(str(rtdetr_path))
        rtdetr_m = eval_model(rtdetr_model, str(DATA_3CLS), args.device, args.imgsz)
        print(f"  → mAP50={rtdetr_m.box.map50:.4f}  P={rtdetr_m.box.mp:.4f}  R={rtdetr_m.box.mr:.4f}")
    else:
        print(f"\n[1/2] RT-DETR best.pt 없음 (건너뜀): {rtdetr_path}")

    # ── YOLOv11l 평가 ─────────────────────────────────────────────
    yolo_path = Path(args.yolo)
    if yolo_path.exists():
        if not DATA_2CLS.exists():
            print(f"[오류] data_2class.yaml 없음: {DATA_2CLS}")
            print("       day7a_remap_2class.py 먼저 실행하세요.")
        else:
            print(f"\n[2/2] YOLOv11l 평가: {yolo_path.name}")
            from ultralytics import YOLO  # noqa: PLC0415
            yolo_model = YOLO(str(yolo_path))
            yolo_m = eval_model(yolo_model, str(DATA_2CLS), args.device, args.imgsz)
            print(f"  → mAP50={yolo_m.box.map50:.4f}  P={yolo_m.box.mp:.4f}  R={yolo_m.box.mr:.4f}")
    else:
        print(f"\n[2/2] YOLOv11l best.pt 없음 (건너뜀): {yolo_path}")
        print("       day7_yolo.py 학습 완료 후 재실행하세요.")

    # ── 비교 출력 ─────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  비교 결과")
    print("=" * 62)
    print_table(rtdetr_m, yolo_m)

    # ── 개선 여부 판정 ────────────────────────────────────────────
    if rtdetr_m is not None and yolo_m is not None:
        print()
        drone_r = getattr(rtdetr_m.box, "ap50", None)
        drone_y = getattr(yolo_m.box,   "ap50", None)
        if drone_r is not None and drone_y is not None and len(drone_r) > 0 and len(drone_y) > 0:
            diff = float(drone_y[0]) - float(drone_r[0])
            sign = "+" if diff >= 0 else ""
            verdict = "✅ 개선됨" if diff > 0 else ("— 동등" if abs(diff) < 0.005 else "❌ 저하")
            print(f"  drone AP50: RT-DETR {float(drone_r[0]):.4f} → YOLOv11l {float(drone_y[0]):.4f}  ({sign}{diff:.4f})  {verdict}")

        map_diff = yolo_m.box.map50 - rtdetr_m.box.map50
        sign2 = "+" if map_diff >= 0 else ""
        print(f"  전체 mAP50: RT-DETR {rtdetr_m.box.map50:.4f} → YOLOv11l {yolo_m.box.map50:.4f}  ({sign2}{map_diff:.4f})")

    # ── Markdown 저장 ─────────────────────────────────────────────
    md_path = BASE / "MODEL_COMPARISON.md"
    md_path.write_text(build_markdown(rtdetr_m, yolo_m, args), encoding="utf-8")
    print(f"\n  📄 비교 리포트 저장: {md_path}")
    print("\n완료.")


if __name__ == "__main__":
    main()

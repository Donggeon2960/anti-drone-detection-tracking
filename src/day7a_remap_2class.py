"""
Day 7a — 2-class 데이터셋 생성 (비파괴)
  기존 3-class(drone/bird/branch) 라벨에서 branch(2)를 제거하고
  drone(0)/bird(1) 2-class 데이터셋을 별도 트리로 생성.

  원본 라벨/이미지는 건드리지 않음 (RT-DETR 비교 기준선 보존).
  이미지는 NTFS 하드링크로 연결 → 추가 디스크 사용 없음.
  branch만 있던 이미지는 빈 라벨(배경 negative)로 유지 → FP 감소 도움.

결과:
  dataset_2class/
    train/{images,labels}/
    valid/{images,labels}/
    test/{images,labels}/
  data_2class.yaml  (nc=2, names=['drone','bird'], 절대경로)

Usage:
    .venv\\Scripts\\python.exe -u src\\day7a_remap_2class.py
"""

import os
import shutil
import sys
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

BASE   = Path(__file__).parent.parent
DEST   = BASE / "dataset_2class"
SPLITS = ["train", "valid", "test"]

# 유지할 클래스 ID (branch=2 제거)
KEEP = {0, 1}   # 0=drone, 1=bird
NEW_NAMES = ["drone", "bird"]


# ─────────────────────────────────────────────────────────────────────────────

def link_or_copy(src: Path, dst: Path) -> None:
    """NTFS 하드링크 시도 → 실패(볼륨 다름 등) 시 복사"""
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def process_split(split: str) -> dict[str, int]:
    src_img = BASE / split / "images"
    src_lbl = BASE / split / "labels"
    dst_img = DEST / split / "images"
    dst_lbl = DEST / split / "labels"

    if not src_img.exists():
        print(f"  [SKIP] {split}/images 없음: {src_img}")
        return {}

    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    counts = {
        "images":         0,
        "drone":          0,
        "bird":           0,
        "branch_removed": 0,
        "branch_only":    0,   # branch 만 있어 빈 라벨이 된 이미지 수
        "no_label":       0,
    }

    for jpg in sorted(src_img.glob("*.jpg")):
        # ── 이미지 하드링크 ──────────────────────────────────────────
        link_or_copy(jpg, dst_img / jpg.name)
        counts["images"] += 1

        # ── 라벨 필터링 ──────────────────────────────────────────────
        lbl_src = src_lbl / (jpg.stem + ".txt")
        lbl_dst = dst_lbl / (jpg.stem + ".txt")

        if not lbl_src.exists():
            lbl_dst.write_text("")        # 라벨 없는 이미지 → 빈 파일
            counts["no_label"] += 1
            continue

        lines_in  = lbl_src.read_text().splitlines()
        lines_out: list[str] = []
        removed = 0

        for line in lines_in:
            line = line.strip()
            if not line:
                continue
            cls = int(line.split()[0])
            if cls in KEEP:
                lines_out.append(line)
                counts[NEW_NAMES[cls]] += 1
            else:
                removed += 1

        counts["branch_removed"] += removed
        if removed > 0 and not lines_out:
            counts["branch_only"] += 1   # branch만 있던 이미지 → 배경 negative

        lbl_dst.write_text("\n".join(lines_out) + ("\n" if lines_out else ""))

    return counts


def write_yaml() -> None:
    """data_2class.yaml — 절대경로 사용 (경로 오해석 방지)"""
    yaml_path = BASE / "data_2class.yaml"
    content = (
        f"train: {(DEST / 'train' / 'images').as_posix()}\n"
        f"val:   {(DEST / 'valid' / 'images').as_posix()}\n"
        f"test:  {(DEST / 'test'  / 'images').as_posix()}\n"
        f"\nnc: 2\n"
        f"names: {NEW_NAMES}\n"
    )
    yaml_path.write_text(content)
    print(f"\ndata_2class.yaml 작성 완료: {yaml_path}")


# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("  Day 7a — 2-class 데이터셋 생성 (drone / bird)")
    print("=" * 60)
    print(f"  원본 : {BASE}")
    print(f"  출력 : {DEST}")
    print()

    total: dict[str, int] = {
        "images": 0, "drone": 0, "bird": 0,
        "branch_removed": 0, "branch_only": 0, "no_label": 0,
    }

    for split in SPLITS:
        print(f"처리 중: {split} ...", end=" ", flush=True)
        c = process_split(split)
        if not c:
            continue
        print(
            f"이미지 {c['images']:>5}개  "
            f"drone={c['drone']:>5}  bird={c['bird']:>5}  "
            f"branch제거={c['branch_removed']:>5}  "
            f"배경화={c['branch_only']:>4}"
        )
        for k in total:
            total[k] += c.get(k, 0)

    print()
    print("=" * 60)
    print("  전체 요약")
    print("=" * 60)
    print(f"  이미지       : {total['images']:>6}")
    print(f"  drone bbox   : {total['drone']:>6}")
    print(f"  bird  bbox   : {total['bird']:>6}")
    print(f"  branch 제거  : {total['branch_removed']:>6}  (class 2 박스 삭제)")
    print(f"  배경 negative: {total['branch_only']:>6}  (branch만 있던 이미지 → 빈 라벨)")
    print(f"  라벨 없는 이미지: {total['no_label']:>4}")

    write_yaml()

    print()
    print("완료. 다음: src/day7_yolo.py (YOLOv11l 학습)")


if __name__ == "__main__":
    main()

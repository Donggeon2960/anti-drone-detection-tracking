"""
Day 2 — 클래스 리매핑
  원본 9개 클래스 → drone(0) / bird(1) / branch(2) 3개로 통합
  노이즈 클래스('0')가 달린 바운딩박스는 제거

  원본 ID → 이름 → 새 ID
    0  '- bird'                          → 1 bird
    1  '0'  (노이즈)                     → 제거
    2  'Bird'                            → 1 bird
    3  'Bird_pretrain - v5 ...'          → 1 bird
    4  'Branch'                          → 2 branch
    5  'Drone'                           → 0 drone
    6  'bird'                            → 1 bird
    7  'drone'                           → 0 drone
    8  'tree'                            → 2 branch

Usage:
    .venv\\Scripts\\python.exe -u src\\day2_remap.py
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

BASE = Path(__file__).parent.parent

# 원본 class_id → 새 class_id  (None = 제거)
REMAP: dict[int, int | None] = {
    0: 1,     # '- bird'   → bird
    1: None,  # '0'        → 제거 (노이즈)
    2: 1,     # 'Bird'     → bird
    3: 1,     # 'Bird_pretrain...' → bird
    4: 2,     # 'Branch'   → branch
    5: 0,     # 'Drone'    → drone
    6: 1,     # 'bird'     → bird
    7: 0,     # 'drone'    → drone
    8: 2,     # 'tree'     → branch
}

NEW_NAMES = ['drone', 'bird', 'branch']


def remap_labels_dir(label_dir: Path) -> dict[str, int]:
    counts = {"drone": 0, "bird": 0, "branch": 0, "removed": 0, "files": 0}

    for txt in label_dir.glob("*.txt"):
        lines_in  = txt.read_text().splitlines()
        lines_out = []
        for line in lines_in:
            if not line.strip():
                continue
            parts = line.split()
            old_id = int(parts[0])
            new_id = REMAP.get(old_id)
            if new_id is None:
                counts["removed"] += 1
                continue
            parts[0] = str(new_id)
            lines_out.append(" ".join(parts))
            counts[NEW_NAMES[new_id]] += 1

        txt.write_text("\n".join(lines_out) + ("\n" if lines_out else ""))
        counts["files"] += 1

    return counts


def write_yaml():
    yaml_path = BASE / "data.yaml"
    content = f"""\
train: ../train/images
val: ../valid/images
test: ../test/images

nc: 3
names: {NEW_NAMES}
"""
    yaml_path.write_text(content)
    print(f"data.yaml 업데이트 완료: nc=3, names={NEW_NAMES}")


def main():
    splits = [
        BASE / "train" / "labels",
        BASE / "valid" / "labels",
        BASE / "test"  / "labels",
    ]

    total = {"drone": 0, "bird": 0, "branch": 0, "removed": 0, "files": 0}

    for label_dir in splits:
        if not label_dir.exists():
            print(f"[SKIP] {label_dir}")
            continue
        print(f"리매핑 중: {label_dir} ...", end=" ", flush=True)
        c = remap_labels_dir(label_dir)
        print(f"파일 {c['files']}개  drone={c['drone']} bird={c['bird']} branch={c['branch']} removed={c['removed']}")
        for k in total:
            total[k] += c[k]

    print("\n=== 전체 바운딩박스 ===")
    print(f"  drone  : {total['drone']:6d}")
    print(f"  bird   : {total['bird']:6d}")
    print(f"  branch : {total['branch']:6d}")
    print(f"  제거   : {total['removed']:6d}  (노이즈 클래스 '0')")
    print(f"  파일   : {total['files']:6d}")

    write_yaml()
    print("\n완료. 다음: src/day3_rtdetr.py")


if __name__ == "__main__":
    main()

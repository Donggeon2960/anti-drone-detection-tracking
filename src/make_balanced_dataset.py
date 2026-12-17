"""4000 drone + 4000 bird 균형 데이터셋 생성 (dataset_balanced/)"""
import os, random, sys
from pathlib import Path

BASE    = Path(__file__).parent.parent
SRC     = BASE / "dataset_2class"
DST     = BASE / "dataset_balanced"
SEED    = 42
N_TRAIN = 4000   # 드론/새 각각
N_VAL   = 400

random.seed(SEED)

def get_files_with_class(split: str, cls: int) -> list[Path]:
    label_dir = SRC / split / "labels"
    result = []
    for lf in label_dir.glob("*.txt"):
        classes = {int(line.split()[0]) for line in lf.read_text().splitlines() if line.strip()}
        if cls in classes:
            result.append(lf)
    return result

def link_sample(label_files: list[Path], split: str, dst_base: Path) -> None:
    img_dir = dst_base / split / "images"
    lbl_dir = dst_base / split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    src_img_dir = SRC / split / "images"
    for lf in label_files:
        stem = lf.stem
        # 라벨 복사
        dst_lf = lbl_dir / lf.name
        if not dst_lf.exists():
            dst_lf.write_bytes(lf.read_bytes())
        # 이미지 하드링크 (확장자 탐색)
        for ext in (".jpg", ".jpeg", ".png"):
            src_img = src_img_dir / (stem + ext)
            if src_img.exists():
                dst_img = img_dir / (stem + ext)
                if not dst_img.exists():
                    os.link(src_img, dst_img)
                break

print("=== 균형 데이터셋 생성 ===")

for split, n in [("train", N_TRAIN), ("valid", N_VAL)]:
    print(f"\n[{split}] 라벨 파일 탐색 중...")
    drone_files = get_files_with_class(split, 0)
    bird_files  = [f for f in get_files_with_class(split, 1)
                   if f not in set(drone_files)]   # 드론 없는 새 이미지만

    print(f"  드론 포함 이미지: {len(drone_files)}  새만 포함: {len(bird_files)}")

    if len(drone_files) < n:
        print(f"  [경고] 드론 이미지 부족({len(drone_files)} < {n}), 전량 사용")
        n_drone = len(drone_files)
    else:
        n_drone = n

    if len(bird_files) < n:
        print(f"  [경고] 새 이미지 부족({len(bird_files)} < {n}), 전량 사용")
        n_bird = len(bird_files)
    else:
        n_bird = n

    sampled_drone = random.sample(drone_files, n_drone)
    sampled_bird  = random.sample(bird_files,  n_bird)
    all_sampled   = sampled_drone + sampled_bird
    random.shuffle(all_sampled)

    print(f"  샘플링: 드론 {n_drone} + 새 {n_bird} = {len(all_sampled)}장")
    link_sample(all_sampled, split, DST)
    print(f"  → {DST / split} 생성 완료")

# test는 기존 그대로 재사용
print(f"\n[test] 기존 dataset_2class/test 사용 (비교 일관성 유지)")

# data_balanced.yaml 생성
yaml_content = f"""path: {DST}
train: train/images
val:   valid/images
test:  {SRC / 'test' / 'images'}

nc: 2
names: ['drone', 'bird']
"""
yaml_path = BASE / "data_balanced.yaml"
yaml_path.write_text(yaml_content)
print(f"\n[완료] {yaml_path} 생성")

# 최종 통계
for split in ["train", "valid"]:
    imgs = list((DST / split / "images").glob("*"))
    print(f"  {split}: {len(imgs)}장")


import argparse
import ast
import hashlib
import shutil
from pathlib import Path
from typing import List

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def ensure_dirs(base: Path) -> None:
    for split in ('train', 'valid', 'test'):
        (base / split / 'images').mkdir(parents=True, exist_ok=True)
        (base / split / 'labels').mkdir(parents=True, exist_ok=True)


def make_new_stem(prefix: str, original_stem: str) -> str:
    digest = hashlib.sha1(original_stem.encode('utf-8')).hexdigest()[:10]
    short = original_stem[:30]
    return f'{prefix}_{short}_{digest}'


def unique_stem(dst_img_dir: Path, stem: str, suffix: str) -> str:
    candidate = stem
    i = 1
    while (dst_img_dir / f'{candidate}{suffix}').exists():
        candidate = f'{stem}_{i}'
        i += 1
    return candidate


def copy_split(
    src_root: Path,
    dst_root: Path,
    split: str,
    prefix: str,
    class_offset: int,
) -> int:
    src_img_dir = src_root / split / 'images'
    src_lbl_dir = src_root / split / 'labels'
    dst_img_dir = dst_root / split / 'images'
    dst_lbl_dir = dst_root / split / 'labels'

    if not src_img_dir.exists():
        return 0

    copied = 0
    for img_path in src_img_dir.iterdir():
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue

        stem_base = make_new_stem(prefix, img_path.stem)
        new_stem = unique_stem(dst_img_dir, stem_base, img_path.suffix.lower())
        new_img = dst_img_dir / f'{new_stem}{img_path.suffix.lower()}'
        shutil.copy2(img_path, new_img)

        src_lbl = src_lbl_dir / f"{img_path.stem}.txt"
        dst_lbl = dst_lbl_dir / f"{new_stem}.txt"

        if src_lbl.exists():
            with src_lbl.open('r', encoding='utf-8') as f:
                lines = [ln.strip() for ln in f if ln.strip()]

            remapped = []
            for line in lines:
                parts = line.split()
                cls = int(parts[0]) + class_offset
                remapped.append(' '.join([str(cls)] + parts[1:]))

            with dst_lbl.open('w', encoding='utf-8', newline='\n') as f:
                if remapped:
                    f.write('\n'.join(remapped) + '\n')
                else:
                    f.write('')
        else:
            dst_lbl.write_text('', encoding='utf-8', newline='\n')

        copied += 1

    return copied


def load_names(dataset_root: Path) -> List[str]:
    yaml_path = dataset_root / 'data.yaml'
    if not yaml_path.exists():
        raise FileNotFoundError(f'Missing data.yaml in {dataset_root}')

    for line in yaml_path.read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if stripped.startswith('names:'):
            payload = stripped.split(':', 1)[1].strip()
            names = ast.literal_eval(payload)
            if not isinstance(names, list):
                raise ValueError(f'Invalid names in {yaml_path}')
            return [str(name) for name in names]

    raise ValueError(f'Could not find names in {yaml_path}')


def build_merged_names(
    base_nc: int,
    start_id: int,
    cross_names: List[str],
    traffic_names: List[str],
) -> List[str]:
    names = [f'class_{i}' for i in range(base_nc)]
    while len(names) < start_id:
        names.append(f'class_{len(names)}')
    names.extend(cross_names)
    names.extend(traffic_names)
    return names


def write_yaml(dst_root: Path, names: List[str]) -> None:
    yaml_text = (
        'train: train/images\n'
        'val: valid/images\n'
        'test: test/images\n\n'
        f'nc: {len(names)}\n'
        f'names: {names}\n'
    )
    (dst_root / 'data.yaml').write_text(yaml_text, encoding='utf-8', newline='\n')


def main() -> None:
    parser = argparse.ArgumentParser(description='Merge crosswalk and traffic-light YOLO datasets.')
    parser.add_argument('--cross', default='cross', help='Path to crosswalk dataset root')
    parser.add_argument('--traffic', default='Traffic Light', help='Path to traffic-light dataset root')
    parser.add_argument('--out', default='merged_dataset', help='Output merged dataset root')
    parser.add_argument('--start-id', type=int, default=14, help='Class ID where new merged classes should start')
    parser.add_argument('--base-nc', type=int, default=14, help='Number of pre-existing classes in your model')
    parser.add_argument('--clean', action='store_true', help='Remove output directory before merging')
    args = parser.parse_args()

    cross_root = Path(args.cross).resolve()
    traffic_root = Path(args.traffic).resolve()
    out_root = Path(args.out).resolve()
    start_id = args.start_id
    base_nc = args.base_nc

    if base_nc < 0:
        raise ValueError('--base-nc must be >= 0')
    if start_id < 0:
        raise ValueError('--start-id must be >= 0')

    if args.clean and out_root.exists():
        shutil.rmtree(out_root)

    cross_names = load_names(cross_root)
    traffic_names = load_names(traffic_root)
    merged_names = build_merged_names(base_nc, start_id, cross_names, traffic_names)

    cross_offset = start_id
    traffic_offset = start_id + len(cross_names)

    ensure_dirs(out_root)

    total = 0
    for split in ('train', 'valid', 'test'):
        total += copy_split(cross_root, out_root, split, 'cross', class_offset=cross_offset)
        total += copy_split(traffic_root, out_root, split, 'traffic', class_offset=traffic_offset)

    write_yaml(out_root, merged_names)

    print(f'Merged dataset created at: {out_root}')
    print(f'Crosswalk classes start at: {cross_offset}')
    print(f'Traffic-light classes start at: {traffic_offset}')
    print(f'Total classes (nc): {len(merged_names)}')
    print(f'Total images copied: {total}')


if __name__ == '__main__':
    main()

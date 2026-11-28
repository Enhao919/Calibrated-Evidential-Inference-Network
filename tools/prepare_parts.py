"""Convert downloaded BPBreID heatmaps to this model's signed eight-part training masks."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


DATASETS = {
    'market': ('bounding_box_train',),
    'occluded-duke': ('bounding_box_train',),
}
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--images', type=Path, required=True, help='The native dataset directory containing its training split')
    parser.add_argument('--heatmaps', type=Path, required=True, help='The corresponding downloaded pifpaf_maskrcnn_filtering directory')
    parser.add_argument('--label-root', type=Path, required=True, help='Parent directory of all converted dataset label banks')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / 'source/baseline_source/code'))
    from occreid.data import Sample
    from occreid.vei_labels import import_official_labels

    image_root = args.images.resolve(strict=True)
    source = args.heatmaps.resolve(strict=True)
    destination = args.label_root.resolve() / image_root.name
    if 'pifpaf_maskrcnn_filtering' not in source.parts or args.label_root.resolve().is_relative_to(image_root):
        raise ValueError('Pass the filtered heatmaps and write the converted labels outside the original images')
    for relative in DATASETS[args.dataset]:
        folder = image_root / relative
        masks = source / relative
        if not folder.is_dir() or not masks.is_dir():
            raise FileNotFoundError(f'Expected matching image and heatmap directories for {relative}: {folder}, {masks}')
        crops = sorted(path for path in folder.rglob('*') if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not crops or len({p.name for p in crops}) != len(crops):
            raise ValueError(f'Empty or duplicate image names in {folder}')
        rows = [Sample(str(path), 0, 0, i) for i, path in enumerate(crops)]
        # Conversion uses image paths and raster dimensions. The actual
        # identity/camera values are loaded by the original training protocol.
        result = import_official_labels(rows, masks, destination / relative, mode='official_compatible')
        if result['missing'] or not result['usable']:
            raise ValueError(f'Eight-part conversion did not cover {relative}')
        print(json.dumps({'directory': str(destination / relative), **result}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

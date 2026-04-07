"""Pack image directories into per-category uncompressed tar archives.

Creates one .tar file per category subdirectory, preserving internal path
structure.  A pickle index (_co3d_tar_index.pkl) is generated alongside
the tars so that CO3DTarReader can load in seconds on subsequent runs.

Usage::

    # Pack all categories
    python scripts/pack_tar.py \
        --source_dir data/raw_images_v5 \
        --output_dir data/tar_images_v5

    # Pack specific categories only
    python scripts/pack_tar.py \
        --source_dir data/raw_images_v5 \
        --output_dir data/tar_images_v5 \
        --categories apple ball chair
"""

import argparse
import os
import pickle
import tarfile
import time


def pack_category(source_dir, output_dir, category):
    """Pack one category directory into an uncompressed tar.

    Returns (num_files, tar_size_bytes, index_dict).
    """
    cat_path = os.path.join(source_dir, category)
    tar_path = os.path.join(output_dir, f"{category}.tar")

    num_files = 0
    with tarfile.open(tar_path, "w:") as tf:
        for root, _dirs, files in os.walk(cat_path):
            for fname in sorted(files):
                abs_path = os.path.join(root, fname)
                member_path = os.path.relpath(abs_path, source_dir)
                tf.add(abs_path, arcname=member_path)
                num_files += 1

    # Re-read tar to get correct offset_data values
    index = {}
    with tarfile.open(tar_path, "r:") as tf:
        for member in tf.getmembers():
            if member.isfile():
                index[member.name] = (member.offset_data, member.size)

    tar_size = os.path.getsize(tar_path)
    return num_files, tar_size, index


def main():
    parser = argparse.ArgumentParser(
        description="Pack image directories into per-category tar archives."
    )
    parser.add_argument(
        "--source_dir", type=str, required=True,
        help="Source directory containing category subdirectories (e.g. data/raw_images_v5)",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Output directory for .tar files (e.g. data/tar_images_v5)",
    )
    parser.add_argument(
        "--categories", type=str, nargs="*", default=None,
        help="Only pack these categories (default: all)",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.source_dir):
        print(f"Error: source_dir not found: {args.source_dir}")
        return

    os.makedirs(args.output_dir, exist_ok=True)

    # Discover categories
    all_cats = sorted(
        d for d in os.listdir(args.source_dir)
        if os.path.isdir(os.path.join(args.source_dir, d))
    )
    if args.categories:
        categories = [c for c in args.categories if c in all_cats]
        skipped = set(args.categories) - set(categories)
        if skipped:
            print(f"Warning: categories not found, skipping: {skipped}")
    else:
        categories = all_cats

    print(f"Packing {len(categories)} categories from {args.source_dir} -> {args.output_dir}")

    # Pack each category
    full_index = {}
    tar_files = []
    total_files = 0
    total_size = 0
    t0 = time.time()

    for i, cat in enumerate(categories):
        t1 = time.time()
        num_files, tar_size, cat_index = pack_category(args.source_dir, args.output_dir, cat)
        elapsed = time.time() - t1

        full_index.update(cat_index)
        tar_files.append(f"{cat}.tar")
        total_files += num_files
        total_size += tar_size

        print(
            f"  [{i+1}/{len(categories)}] {cat}: "
            f"{num_files} files, {tar_size / 1024 / 1024:.1f} MB, "
            f"{elapsed:.1f}s"
        )

    # Save global pickle index
    index_path = os.path.join(args.output_dir, "_co3d_tar_index.pkl")
    tar_path_list = [os.path.join(args.output_dir, f) for f in tar_files]
    # Build tar_idx mapping: member_path -> (tar_idx, offset, size)
    tar_name_to_idx = {f: i for i, f in enumerate(tar_files)}
    indexed = {}
    for member_path, (offset, size) in full_index.items():
        cat = member_path.split("/")[0]
        tar_name = f"{cat}.tar"
        tar_idx = tar_name_to_idx[tar_name]
        indexed[member_path] = (tar_idx, offset, size)

    with open(index_path, "wb") as f:
        pickle.dump(
            {"tar_files": tar_files, "index": indexed},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    elapsed_total = time.time() - t0
    index_mb = os.path.getsize(index_path) / 1024 / 1024
    print(
        f"\nDone in {elapsed_total:.0f}s. "
        f"Total: {total_files} files -> {len(tar_files)} tars "
        f"({total_size / 1024 / 1024 / 1024:.2f} GB), "
        f"index: {index_mb:.1f} MB"
    )


if __name__ == "__main__":
    main()

"""Patch existing JSONL data files with camera_pose_description.

One-time script to backfill the camera_pose_description field into
already-generated chain data. Reads CO3D frame annotations to get R, T
for each frame, computes viewer-local pose descriptions, and writes
them into each chain step's action dict.

Usage:
    python scripts/patch_pose_descriptions.py \
        --input_glob "data/questions/task1_metadata_v5/train/*.jsonl" \
        --root_path /data2/interleaved-umm \
        --category plant

    # Patch eval_sample files (autoresearch)
    python scripts/patch_pose_descriptions.py \
        --input_glob "/home/ybq/autoresearch/eval_sample/*_sample.jsonl" \
        --root_path /data2/interleaved-umm
"""

import argparse
import glob
import json
import logging
import os
import sys

import numpy as np

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.task_generation.pose_nlp import pose_to_natural_text
from src.task_generation.utils import CO3DDataLoader, get_sequence_geometry_pca

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def extract_category_and_sequence(entry):
    """Extract category and sequence name from a JSONL entry."""
    # Try direct fields first
    category = entry.get('category', '')
    sequence = entry.get('sequence', '')
    if category and sequence:
        return category, sequence

    # Try parsing from id field: e.g. "task1_plant_102_11959_21062_..."
    entry_id = entry.get('id', '')
    if entry_id:
        parts = entry_id.split('_')
        # Format: task{N}_{category}_{seq_part1}_{seq_part2}_{seq_part3}_...
        if len(parts) >= 5 and parts[0].startswith('task'):
            category = parts[1]
            # Sequence is typically 3 numeric parts joined by _
            sequence = '_'.join(parts[2:5])
            return category, sequence

    return None, None


def patch_entry(entry, loader_cache):
    """Add camera_pose_description to each chain step."""
    chain = entry.get('chain', [])
    if not chain:
        return False

    category, sequence = extract_category_and_sequence(entry)
    if not category or not sequence:
        logger.warning(f"Cannot extract category/sequence from entry {entry.get('id', '?')}")
        return False

    # Get or create loader for this category
    if category not in loader_cache:
        return False
    loader = loader_cache[category]

    if sequence not in loader.seq_data:
        logger.warning(f"Sequence {sequence} not found in {category} data")
        return False

    seq_data_dict = loader.seq_data[sequence]
    mean_center, basis, _ = get_sequence_geometry_pca(seq_data_dict)

    # Get frame indices from the entry
    # We need to figure out which frames correspond to each chain step
    images = entry.get('images', {})

    # Determine start frame
    start_key = None
    for key in ['problem_image', 'image_source']:
        if key in images:
            start_key = key
            break

    if start_key is None:
        logger.warning(f"No start image key found in entry {entry.get('id', '?')}")
        return False

    # Build frame index mapping: image_key -> frame_idx
    frames = sorted(loader.get_frames(sequence))

    patched = 0
    prev_frame_key = start_key

    for step in chain:
        current_key = step.get('result_image_key', '')

        # Skip if already patched
        if step.get('action', {}).get('camera_pose_description'):
            prev_frame_key = current_key
            continue

        # Find frame indices for ref and target
        ref_path = images.get(prev_frame_key, '')
        tgt_path = images.get(current_key, '')

        if not ref_path or not tgt_path:
            prev_frame_key = current_key
            continue

        # Try to find matching frame in seq_data by path suffix
        ref_info = _find_frame_by_path(seq_data_dict, ref_path)
        tgt_info = _find_frame_by_path(seq_data_dict, tgt_path)

        if ref_info is None or tgt_info is None:
            prev_frame_key = current_key
            continue

        desc = pose_to_natural_text(
            ref_info['R'], ref_info['T'],
            tgt_info['R'], tgt_info['T'],
            mean_center, basis,
        )
        step.setdefault('action', {})['camera_pose_description'] = desc
        patched += 1
        prev_frame_key = current_key

    return patched > 0


def _find_frame_by_path(seq_data_dict, image_path):
    """Find frame info in seq_data by matching image path suffix."""
    # Normalize: extract the last part of the path
    path_tail = image_path.rstrip('/').split('/')[-1]
    # Strip _source/_target suffixes (task4)
    clean_tail = path_tail.replace('_source', '').replace('_target', '')

    for fid, info in seq_data_dict.items():
        frame_path = info.get('path', '')
        if frame_path.endswith(path_tail) or frame_path.endswith(clean_tail):
            return info
        # Also try matching by frame number
        # e.g., path_tail = "frame000036.jpg" → fid = 36
        if clean_tail.startswith('frame') and clean_tail.endswith('.jpg'):
            try:
                frame_num = int(clean_tail[5:-4])
                if fid == frame_num:
                    return info
            except ValueError:
                pass

    return None


def main():
    parser = argparse.ArgumentParser(description='Patch JSONL files with camera_pose_description')
    parser.add_argument('--input_glob', required=True,
                        help='Glob pattern for input JSONL files')
    parser.add_argument('--root_path', default='/data2/interleaved-umm',
                        help='Root path for CO3D data')
    parser.add_argument('--category', default=None,
                        help='Specific category to load (loads all if not specified)')
    parser.add_argument('--dry_run', action='store_true',
                        help='Print what would be done without modifying files')
    args = parser.parse_args()

    files = sorted(glob.glob(args.input_glob))
    if not files:
        logger.error(f"No files matching: {args.input_glob}")
        return

    logger.info(f"Found {len(files)} files to patch")

    # Discover which categories we need
    categories_needed = set()
    if args.category:
        categories_needed.add(args.category)
    else:
        # Scan files to find categories
        for fpath in files:
            with open(fpath) as f:
                for line in f:
                    entry = json.loads(line)
                    cat, _ = extract_category_and_sequence(entry)
                    if cat:
                        categories_needed.add(cat)

    logger.info(f"Loading data for categories: {sorted(categories_needed)}")

    # Load CO3D data for each category
    loader_cache = {}
    for cat in sorted(categories_needed):
        try:
            loader = CO3DDataLoader(args.root_path, cat)
            loader_cache[cat] = loader
            logger.info(f"  {cat}: {len(loader.seq_data)} sequences loaded")
        except Exception as e:
            logger.warning(f"  {cat}: failed to load ({e})")

    # Patch each file
    total_entries = 0
    total_patched = 0

    for fpath in files:
        entries = []
        with open(fpath) as f:
            for line in f:
                if line.strip():
                    entries.append(json.loads(line))

        file_patched = 0
        for entry in entries:
            total_entries += 1
            if patch_entry(entry, loader_cache):
                file_patched += 1
                total_patched += 1

        if file_patched > 0 and not args.dry_run:
            with open(fpath, 'w') as f:
                for entry in entries:
                    f.write(json.dumps(entry, ensure_ascii=False) + '\n')

        status = "(dry run)" if args.dry_run else ""
        logger.info(f"  {os.path.basename(fpath)}: {file_patched}/{len(entries)} entries patched {status}")

    logger.info(f"Done: {total_patched}/{total_entries} entries patched across {len(files)} files")


if __name__ == '__main__':
    main()

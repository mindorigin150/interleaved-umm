#!/usr/bin/env python3
"""
Filter sequences that have masks from the original dataset.

This script scans the original/ directory structure (original/category/sequence/)
and identifies sequences that contain a 'masks' subdirectory. It saves the filtered
results in the same format as data/filter_log_v4_pca/.

Directory structure:
- Input: data/original/{category}/{sequence}/masks/
- Output: data/filter_mask/{category}/keep.json

Each keep.json contains a list of sequence names that have masks.
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict


def find_sequences_with_masks(original_dir: Path, category: str) -> List[str]:
    """
    Find all sequences in a category that have masks.

    Args:
        original_dir: Path to the original directory
        category: Category name (e.g., 'bowl', 'apple')

    Returns:
        List of sequence names that contain masks
    """
    category_path = original_dir / category
    if not category_path.exists():
        print(f"Warning: Category {category} does not exist at {category_path}")
        return []

    sequences_with_masks = []

    # Iterate through all sequences in the category
    for sequence_dir in sorted(category_path.iterdir()):
        if not sequence_dir.is_dir():
            continue

        # Check if masks directory exists
        masks_dir = sequence_dir / "masks"
        if masks_dir.exists() and masks_dir.is_dir():
            # Check if masks directory is not empty
            mask_files = list(masks_dir.glob("*.jpg")) + list(masks_dir.glob("*.png"))
            if mask_files:
                sequences_with_masks.append(sequence_dir.name)

    return sequences_with_masks


def filter_all_categories(original_dir: Path, output_dir: Path, categories: List[str] = None):
    """
    Filter all categories and save results.

    Args:
        original_dir: Path to the original directory
        output_dir: Path to save filtered results
        categories: List of categories to process (None = all categories)
    """
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get all categories if not specified
    if categories is None:
        categories = sorted([d.name for d in original_dir.iterdir() if d.is_dir()])

    # Statistics
    stats = {
        "total_categories": 0,
        "total_sequences": 0,
        "sequences_with_masks": 0,
        "categories_with_masks": 0
    }

    category_stats = {}

    print(f"Processing {len(categories)} categories...")
    print("-" * 80)

    for category in categories:
        print(f"Processing category: {category}")

        # Find sequences with masks
        sequences_with_masks = find_sequences_with_masks(original_dir, category)

        # Count total sequences
        category_path = original_dir / category
        total_sequences = len([d for d in category_path.iterdir() if d.is_dir()])

        # Update statistics
        stats["total_categories"] += 1
        stats["total_sequences"] += total_sequences
        stats["sequences_with_masks"] += len(sequences_with_masks)

        if sequences_with_masks:
            stats["categories_with_masks"] += 1

        category_stats[category] = {
            "total": total_sequences,
            "with_masks": len(sequences_with_masks),
            "percentage": f"{len(sequences_with_masks) / total_sequences * 100:.1f}%" if total_sequences > 0 else "0%"
        }

        print(f"  Total sequences: {total_sequences}")
        print(f"  Sequences with masks: {len(sequences_with_masks)}")

        # Save results
        category_output_dir = output_dir / category
        category_output_dir.mkdir(parents=True, exist_ok=True)

        keep_file = category_output_dir / "keep.json"
        with open(keep_file, 'w') as f:
            json.dump(sequences_with_masks, f, indent=2)

        print(f"  Saved to: {keep_file}")
        print()

    # Print summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total categories processed: {stats['total_categories']}")
    print(f"Categories with masks: {stats['categories_with_masks']}")
    print(f"Total sequences: {stats['total_sequences']}")
    print(f"Sequences with masks: {stats['sequences_with_masks']}")
    print(f"Overall percentage: {stats['sequences_with_masks'] / stats['total_sequences'] * 100:.1f}%")
    print()

    # Print per-category statistics
    print("Per-category statistics:")
    print(f"{'Category':<20} {'Total':>10} {'With Masks':>12} {'Percentage':>12}")
    print("-" * 80)
    for category, stat in sorted(category_stats.items()):
        print(f"{category:<20} {stat['total']:>10} {stat['with_masks']:>12} {stat['percentage']:>12}")

    # Save statistics
    stats_file = output_dir / "statistics.json"
    with open(stats_file, 'w') as f:
        json.dump({
            "summary": stats,
            "per_category": category_stats
        }, f, indent=2)

    print()
    print(f"Statistics saved to: {stats_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Filter sequences that have masks from the original dataset"
    )
    parser.add_argument(
        "--original_dir",
        type=str,
        default="data/original",
        help="Path to the original directory (default: data/original)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/filter_mask",
        help="Path to save filtered results (default: data/filter_mask)"
    )
    parser.add_argument(
        "--categories",
        type=str,
        nargs="+",
        default=None,
        help="Specific categories to process (default: all categories)"
    )

    args = parser.parse_args()

    original_dir = Path(args.original_dir)
    output_dir = Path(args.output_dir)

    if not original_dir.exists():
        print(f"Error: Original directory does not exist: {original_dir}")
        return

    filter_all_categories(original_dir, output_dir, args.categories)


if __name__ == "__main__":
    main()

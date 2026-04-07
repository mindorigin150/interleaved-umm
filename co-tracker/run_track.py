#!/usr/bin/env python3
"""
Batch processing script for CoTracker.

This script processes multiple sequences specified in keep.json files,
runs tracking on each sequence, and saves the results.

Usage:
    python run_track.py \
        --filter /path/to/filter \
        --data_dir /path/to/data \
        --sampling_mode random \
        --num_points 500 \
        --grid_query_frames "0" \
        --dynamic_refill \
        --backward_tracking
"""

import os
import json
import torch
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
import torch.nn.functional as F
from tqdm import tqdm

from cotracker.predictor import CoTrackerOnlinePredictor, CoTrackerPredictor
from cotracker.models.core.model_utils import get_points_on_a_grid

# Import functions from track.py
import sys
sys.path.insert(0, str(Path(__file__).parent))
from track import (
    load_frames_from_directory,
    load_masks_for_frames,
    generate_queries_multiframe,
    parse_frame_list,
    refill_invisible_points,
)


DEFAULT_DEVICE = (
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)


def load_keep_sequences(filter_dir):
    """Load all sequences from keep.json files in filter directory.

    Args:
        filter_dir: Path to filter root directory

    Returns:
        Dictionary mapping category to list of sequences
        Example: {"category1": ["seq1", "seq2"], "category2": ["seq3"]}
    """
    filter_dir = Path(filter_dir)
    sequences_by_category = {}

    # Find all keep.json files
    for category_dir in sorted(filter_dir.iterdir()):
        if not category_dir.is_dir():
            continue

        keep_file = category_dir / "keep.json"
        if not keep_file.exists():
            continue

        category_name = category_dir.name

        # Load keep.json
        with open(keep_file, 'r') as f:
            sequences = json.load(f)

        if len(sequences) > 0:
            sequences_by_category[category_name] = sequences
            print(f"Found category '{category_name}' with {len(sequences)} sequences")

    return sequences_by_category


def process_sequence(
    category,
    sequence,
    data_dir,
    model,
    is_online,
    args,
    pbar=None,
):
    """Process a single sequence.

    Args:
        category: Category name
        sequence: Sequence name
        data_dir: Data root directory
        model: CoTracker model
        is_online: Whether using online model
        args: Command line arguments
        pbar: Optional tqdm progress bar
    """
    if pbar:
        pbar.set_description(f"Processing {category}/{sequence}")

    # Construct paths
    seq_dir = Path(data_dir) / category / sequence
    image_dir = seq_dir / "images"
    mask_dir = seq_dir / "masks"
    tracks_output_path = seq_dir / "tracks.pt"

    # Validate paths
    if not image_dir.exists():
        if pbar:
            pbar.write(f"ERROR: Image directory not found: {image_dir}")
        return False

    if not mask_dir.exists():
        if pbar:
            pbar.write(f"WARNING: Mask directory not found for {category}/{sequence}")
        mask_dir = None

    try:
        # Load frames (suppress output if using progress bar)
        all_frames = load_frames_from_directory(image_dir)

        # Parse query frames
        query_frame_indices = parse_frame_list(args.grid_query_frames)

        # Validate query frame indices
        for idx in query_frame_indices:
            if idx >= len(all_frames):
                raise ValueError(f"Query frame index {idx} is out of range (total frames: {len(all_frames)})")

        # Get original image dimensions
        H, W = all_frames[0].shape[:2]

        # Load masks if provided
        masks = None
        if mask_dir is not None:
            masks = load_masks_for_frames(mask_dir, query_frame_indices, image_dir)

        # Generate queries
        queries = generate_queries_multiframe(
            query_frame_indices=query_frame_indices,
            interp_shape=(H, W),
            device=DEFAULT_DEVICE,
            sampling_mode=args.sampling_mode,
            grid_size=args.grid_size,
            num_points=args.num_points,
            masks=masks
        )

        # Process based on model type
        if is_online:

            # Online processing with sliding window
            window_frames = []

            def _process_step(window_frames, is_first_step, grid_size, grid_query_frame, queries):
                video_chunk = (
                    torch.tensor(
                        np.stack(window_frames[-model.step * 2 :]), device=DEFAULT_DEVICE
                    )
                    .float()
                    .permute(0, 3, 1, 2)[None]
                )

                if queries is not None:
                    return model(
                        video_chunk,
                        is_first_step=is_first_step,
                        queries=queries,
                        grid_size=0,
                    )
                else:
                    return model(
                        video_chunk,
                        is_first_step=is_first_step,
                        grid_size=grid_size,
                        grid_query_frame=grid_query_frame,
                    )

            # Use first query frame for online processing
            first_query_frame = query_frame_indices[0]
            is_first_step = True
            for i, frame in enumerate(all_frames):
                if i % model.step == 0 and i != 0:
                    pred_tracks, pred_visibility = _process_step(
                        window_frames,
                        is_first_step,
                        grid_size=args.grid_size,
                        grid_query_frame=first_query_frame,
                        queries=queries,
                    )
                    is_first_step = False
                window_frames.append(frame)

            pred_tracks, pred_visibility = _process_step(
                window_frames[-(i % model.step) - model.step - 1 :],
                is_first_step,
                grid_size=args.grid_size,
                grid_query_frame=first_query_frame,
                queries=queries,
            )
        else:
            # Offline processing - process all frames at once
            video = (
                torch.tensor(np.stack(all_frames), device=DEFAULT_DEVICE)
                .float()
                .permute(0, 3, 1, 2)[None]
            )

            if queries is not None:
                # Use custom queries from masks (multi-frame)
                pred_tracks, pred_visibility = model(
                    video,
                    queries=queries,
                    grid_size=0,
                    backward_tracking=args.backward_tracking,
                )
            else:
                # Use regular grid from first query frame
                pred_tracks, pred_visibility = model(
                    video,
                    grid_size=args.grid_size,
                    grid_query_frame=query_frame_indices[0],
                    backward_tracking=args.backward_tracking,
                )

            # Dynamic refill: add new points at each query frame to maintain target visible count
            if args.dynamic_refill and not is_online and len(query_frame_indices) > 1:
                # Calculate target number of visible points per query frame
                if args.sampling_mode == 'random' and args.num_points is not None:
                    target_visible_per_frame = args.num_points // len(query_frame_indices)
                else:
                    target_visible_per_frame = args.grid_size ** 2

                # Process each query frame (skip the first one as it's the initial frame)
                for i in range(1, len(query_frame_indices)):
                    refill_frame_idx = query_frame_indices[i]

                    # Check if we need to add points at this query frame
                    new_queries = refill_invisible_points(
                        video=video,
                        tracks=pred_tracks,
                        visibility=pred_visibility,
                        current_frame_idx=refill_frame_idx,
                        target_num_points=target_visible_per_frame,
                        interp_shape=(H, W),
                        device=DEFAULT_DEVICE,
                        sampling_mode=args.sampling_mode,
                        mask=masks[i] if masks is not None else None
                    )

                    if new_queries is not None:
                        # Track the new points
                        new_tracks, new_visibility = model(
                            video,
                            queries=new_queries,
                            grid_size=0,
                            backward_tracking=args.backward_tracking,
                        )

                        # Concatenate with existing tracks
                        pred_tracks = torch.cat([pred_tracks, new_tracks], dim=2)
                        pred_visibility = torch.cat([pred_visibility, new_visibility], dim=2)

        # Save tracking results
        T, N = pred_tracks.shape[1], pred_tracks.shape[2]
        metadata = {
            'num_frames': T,
            'num_points': N,
            'image_shape': (H, W),
            'query_frames': query_frame_indices,
            'query_frame_for_color': query_frame_indices[0],
            'sampling_mode': args.sampling_mode,
            'grid_size': args.grid_size,
            'num_points_requested': args.num_points,
            'dynamic_refill': args.dynamic_refill,
            'backward_tracking': args.backward_tracking,
            'category': category,
            'sequence': sequence,
        }

        # Save to .pt file
        torch.save({
            'tracks': pred_tracks.cpu(),
            'visibility': pred_visibility.cpu(),
            'metadata': metadata,
        }, tracks_output_path)

        if pbar:
            pbar.write(f"✓ {category}/{sequence}: {N} points, {T} frames")

        return True

    except Exception as e:
        if pbar:
            pbar.write(f"✗ {category}/{sequence}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Batch processing for CoTracker")

    # Required arguments
    parser.add_argument(
        "--filter",
        required=True,
        help="Path to filter root directory containing keep.json files",
    )
    parser.add_argument(
        "--data_dir",
        required=True,
        help="Path to data root directory containing actual image/mask data",
    )

    # Model arguments
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="CoTracker model parameters",
    )

    # Sampling arguments
    parser.add_argument(
        "--sampling_mode",
        type=str,
        default="grid",
        choices=["grid", "random"],
        help="Point sampling strategy: 'grid' for regular grid, 'random' for random sampling",
    )
    parser.add_argument(
        "--grid_size",
        type=int,
        default=10,
        help="Regular grid size (used when sampling_mode='grid')",
    )
    parser.add_argument(
        "--num_points",
        type=int,
        default=None,
        help="Total number of points to sample across all query frames (used when sampling_mode='random')",
    )
    parser.add_argument(
        "--grid_query_frames",
        type=str,
        default="0",
        help="Query frames for sampling. Formats: '75' (single), '0,25,50,75' (multiple), '0-100-25' (range with step)",
    )

    # Tracking arguments
    parser.add_argument(
        "--dynamic_refill",
        action="store_true",
        help="Dynamically refill invisible points at each query frame (offline model only)",
    )
    parser.add_argument(
        "--backward_tracking",
        action="store_true",
        help="Enable backward tracking to improve accuracy",
    )

    args = parser.parse_args()

    # Validate arguments
    if args.sampling_mode == "random" and args.num_points is None:
        raise ValueError("--num_points must be specified when using --sampling_mode=random")

    if not os.path.isdir(args.filter):
        raise ValueError(f"Filter directory does not exist: {args.filter}")

    if not os.path.isdir(args.data_dir):
        raise ValueError(f"Data directory does not exist: {args.data_dir}")

    # Load model
    if args.checkpoint is not None:
        checkpoint_name = Path(args.checkpoint).stem
        is_online = "online" in checkpoint_name.lower()

        if is_online:
            print(f"Loading online model from {args.checkpoint}")
            model = CoTrackerOnlinePredictor(
                checkpoint=args.checkpoint,
                window_len=16,
            )
        else:
            print(f"Loading offline model from {args.checkpoint}")
            model = CoTrackerPredictor(
                checkpoint=args.checkpoint,
                offline=True,
                window_len=60,
            )
    else:
        print("Loading default cotracker3_online model from torch hub")
        model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_online")
        is_online = True

    model = model.to(DEFAULT_DEVICE)
    print(f"Model loaded on {DEFAULT_DEVICE}")

    # Load sequences from keep.json files
    print(f"\nScanning filter directory: {args.filter}")
    sequences_by_category = load_keep_sequences(args.filter)

    if len(sequences_by_category) == 0:
        print("No sequences found in keep.json files!")
        return

    # Count total sequences
    total_sequences = sum(len(seqs) for seqs in sequences_by_category.values())
    print(f"\nTotal: {len(sequences_by_category)} categories, {total_sequences} sequences")

    # Process all sequences with progress bar
    print(f"\n{'='*80}")
    print("Starting batch processing...")
    print(f"{'='*80}\n")

    success_count = 0
    fail_count = 0

    # Create a flat list of (category, sequence) tuples for progress bar
    all_tasks = []
    for category, sequences in sequences_by_category.items():
        for sequence in sequences:
            all_tasks.append((category, sequence))

    # Process with tqdm progress bar
    with tqdm(total=len(all_tasks), desc="Overall Progress", unit="seq") as pbar:
        for category, sequence in all_tasks:
            success = process_sequence(
                category=category,
                sequence=sequence,
                data_dir=args.data_dir,
                model=model,
                is_online=is_online,
                args=args,
                pbar=pbar,
            )

            if success:
                success_count += 1
            else:
                fail_count += 1

            pbar.update(1)

    # Print summary
    print(f"\n{'='*80}")
    print("Batch processing complete!")
    print(f"{'='*80}")
    print(f"Success: {success_count}/{total_sequences}")
    print(f"Failed:  {fail_count}/{total_sequences}")


if __name__ == "__main__":
    main()

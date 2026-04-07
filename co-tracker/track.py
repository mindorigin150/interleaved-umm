# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
CoTracker v2 - Point Tracking with Multi-frame Query and Dynamic Refill

OUTPUT FORMAT:
When --save_tracks is enabled, the script saves tracking results to a .pt file with the following structure:

{
    'tracks': torch.Tensor,        # Shape: (1, T, N, 2)
                                   # - T: total number of frames
                                   # - N: total number of tracked points
                                   # - 2: (x, y) coordinates in image space
                                   # - Coordinate system: origin at top-left, x is horizontal, y is vertical
                                   # - Example: tracks[0, t, n, :] = (x, y) position of point n at frame t

    'visibility': torch.Tensor,    # Shape: (1, T, N)
                                   # - Binary visibility: 0 (invisible/occluded) or 1 (visible)
                                   # - Example: visibility[0, t, n] = 1 means point n is visible at frame t

    'metadata': dict,              # Additional information about the tracking
        'num_frames': int,         # Total number of frames (T)
        'num_points': int,         # Total number of tracked points (N)
        'image_shape': tuple,      # (H, W) - original image dimensions
        'query_frames': list,      # List of query frame indices where points were sampled
        'query_frame_for_color': int, # Reference frame for color assignment in visualization (usually query_frames[0])
        'sampling_mode': str,      # 'grid' or 'random'
        'grid_size': int,          # Grid size (if sampling_mode='grid')
        'num_points_requested': int, # Requested number of points (if sampling_mode='random')
        'dynamic_refill': bool,    # Whether dynamic refill was enabled
        'backward_tracking': bool, # Whether backward tracking was enabled
}

USAGE EXAMPLE:
    # Save tracks
    python track.py --image_dir path/to/images --save_tracks --tracks_output_dir ./tracks

    # Load tracks
    data = torch.load('tracks/sequence_name.pt')
    tracks = data['tracks']              # (1, T, N, 2)
    visibility = data['visibility']      # (1, T, N)
    metadata = data['metadata']

    # Get position of point 50 at frame 100
    x, y = tracks[0, 100, 50, 0].item(), tracks[0, 100, 50, 1].item()
    is_visible = visibility[0, 100, 50].item() == 1

    # Get all visible points at frame 100
    visible_points = torch.where(visibility[0, 100, :] == 1)[0]

    # Get all frames where point 50 is visible
    visible_frames = torch.where(visibility[0, :, 50] == 1)[0]

    # Visualize saved tracks (using the saved query_frame_for_color)
    from cotracker.utils.visualizer_v2 import Visualizer as VisualizerV2

    vis = VisualizerV2(save_dir='./output', linewidth=3, pad_value=120)
    vis.visualize(
        video,                                      # Your video tensor (1, T, 3, H, W)
        tracks,                                     # Loaded tracks
        visibility,                                 # Loaded visibility
        query_frame=metadata['query_frame_for_color'],  # Use saved reference frame for consistent colors
        filename='visualization'
    )
"""

import os
import torch
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
import torch.nn.functional as F

from cotracker.utils.visualizer import Visualizer
from cotracker.utils.visualizer_v2 import Visualizer as VisualizerV2
from cotracker.predictor import CoTrackerOnlinePredictor, CoTrackerPredictor
from cotracker.models.core.model_utils import get_points_on_a_grid


DEFAULT_DEVICE = (
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)

def load_frames_from_directory(image_dir):
    """Load frames from a directory containing image files."""
    image_dir = Path(image_dir)

    # Get all image files and sort them
    image_files = sorted([
        f for f in image_dir.iterdir()
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']
    ])

    if len(image_files) == 0:
        raise ValueError(f"No image files found in {image_dir}")

    frames = []
    for img_path in image_files:
        img = Image.open(img_path).convert('RGB')
        frames.append(np.array(img))

    return frames

def load_masks_for_frames(mask_path, query_frame_indices, image_dir):
    """Load masks for multiple query frames.

    Args:
        mask_path: Path to mask file or directory
        query_frame_indices: List of frame indices to load masks for
        image_dir: Path to image directory

    Returns:
        List of mask arrays, one for each query frame
    """
    mask_path = Path(mask_path)
    image_dir = Path(image_dir)

    image_files = sorted([
        f for f in image_dir.iterdir()
        if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']
    ])

    masks = []

    if mask_path.is_dir():
        # Load masks from directory
        mask_files = sorted([
            f for f in mask_path.iterdir()
            if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']
        ])

        for frame_idx in query_frame_indices:
            if frame_idx >= len(image_files):
                raise ValueError(f"query_frame_idx {frame_idx} is out of range")

            # Try to find matching mask file by name
            image_name = image_files[frame_idx].stem
            mask_file = None

            for mf in mask_files:
                if mf.stem == image_name:
                    mask_file = mf
                    break

            if mask_file is None:
                # If no exact match, use the same index
                if frame_idx < len(mask_files):
                    mask_file = mask_files[frame_idx]
                else:
                    raise ValueError(f"Cannot find mask for frame {frame_idx}")

            mask = Image.open(mask_file).convert('L')
            mask_array = np.array(mask)
            mask_array = (mask_array > 128).astype(np.float32)
            masks.append(mask_array)
    else:
        # Single mask file - use it for all query frames
        mask = Image.open(mask_path).convert('L')
        mask_array = np.array(mask)
        mask_array = (mask_array > 128).astype(np.float32)
        masks = [mask_array] * len(query_frame_indices)

    return masks

def sample_points_grid(interp_shape, grid_size, device, mask=None):
    """Sample points on a regular grid.

    Args:
        interp_shape: Image shape (H, W)
        grid_size: Grid size for sampling
        device: torch device
        mask: Optional mask tensor (1, 1, H, W) to filter points

    Returns:
        points: Tensor of shape (1, N, 2) in (x, y) format
    """
    grid_pts = get_points_on_a_grid(grid_size, interp_shape, device=device)

    if mask is not None:
        # Filter points based on mask
        point_mask = mask[0, 0][
            (grid_pts[0, :, 1]).round().long(),  # y coordinate
            (grid_pts[0, :, 0]).round().long(),  # x coordinate
        ].bool()
        grid_pts = grid_pts[:, point_mask]

    return grid_pts


def sample_points_random(interp_shape, num_points, device, mask=None):
    """Sample points randomly.

    Args:
        interp_shape: Image shape (H, W)
        num_points: Number of points to sample
        device: torch device
        mask: Optional mask tensor (1, 1, H, W) to filter points

    Returns:
        points: Tensor of shape (1, N, 2) in (x, y) format
    """
    H, W = interp_shape

    if mask is not None:
        # Efficient random sampling within mask region
        # Instead of getting all valid coords, we sample randomly and check mask
        mask_2d = mask[0, 0]  # (H, W)

        sampled_points = []
        max_attempts = num_points * 10  # Prevent infinite loop
        attempts = 0

        while len(sampled_points) < num_points and attempts < max_attempts:
            # Sample a batch of random points
            batch_size = min(num_points * 2, num_points - len(sampled_points) + 100)
            x_coords = torch.rand(batch_size, device=device) * (W - 1)
            y_coords = torch.rand(batch_size, device=device) * (H - 1)

            # Check which points fall within the mask
            x_int = x_coords.round().long()
            y_int = y_coords.round().long()
            valid_mask = mask_2d[y_int, x_int] > 0.5

            # Keep valid points
            valid_x = x_coords[valid_mask]
            valid_y = y_coords[valid_mask]

            for i in range(len(valid_x)):
                if len(sampled_points) >= num_points:
                    break
                sampled_points.append([valid_x[i].item(), valid_y[i].item()])

            attempts += 1

        if len(sampled_points) == 0:
            return torch.empty((1, 0, 2), device=device)

        points = torch.tensor(sampled_points, device=device, dtype=torch.float32).unsqueeze(0)
    else:
        # Random sampling across entire image
        x_coords = torch.rand(num_points, device=device) * (W - 1)
        y_coords = torch.rand(num_points, device=device) * (H - 1)
        points = torch.stack([x_coords, y_coords], dim=1).unsqueeze(0)  # (1, N, 2)

    return points


def generate_queries_multiframe(query_frame_indices, interp_shape, device,
                                 sampling_mode='grid', grid_size=10, num_points=None,
                                 masks=None):
    """Generate query points across multiple frames with flexible sampling strategies.

    Args:
        query_frame_indices: List of frame indices to generate queries for
        interp_shape: Image shape (H, W)
        device: torch device
        sampling_mode: 'grid' or 'random'
        grid_size: Grid size for grid sampling (ignored if sampling_mode='random')
        num_points: Total number of points for random sampling, evenly distributed across frames
        masks: Optional list of mask arrays, one for each query frame

    Returns:
        queries: Tensor of shape (1, M, 3) where M is total number of points across all frames
    """
    all_queries = []

    # For random sampling, distribute points evenly across frames
    if sampling_mode == 'random' and num_points is not None:
        num_frames = len(query_frame_indices)
        points_per_frame = num_points // num_frames
        remaining_points = num_points % num_frames
    else:
        points_per_frame = None
        remaining_points = 0

    for i, frame_idx in enumerate(query_frame_indices):
        # Prepare mask if provided
        mask_tensor = None
        if masks is not None:
            mask = masks[i]
            mask_tensor = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0).to(device)
            mask_tensor = F.interpolate(mask_tensor, tuple(interp_shape), mode="nearest")

        # Sample points based on mode
        if sampling_mode == 'grid':
            points = sample_points_grid(interp_shape, grid_size, device, mask_tensor)
        elif sampling_mode == 'random':
            if num_points is None:
                raise ValueError("num_points must be specified for random sampling")
            # Distribute remaining points to first few frames
            frame_points = points_per_frame + (1 if i < remaining_points else 0)
            points = sample_points_random(interp_shape, frame_points, device, mask_tensor)
        else:
            raise ValueError(f"Unknown sampling_mode: {sampling_mode}")

        # Add time dimension (query frame)
        queries_frame = torch.cat(
            [torch.ones_like(points[:, :, :1]) * frame_idx, points],
            dim=2,
        )

        all_queries.append(queries_frame)

    # Concatenate all queries from different frames
    if len(all_queries) > 0:
        queries = torch.cat(all_queries, dim=1)  # (1, M_total, 3)
    else:
        queries = None

    return queries

def parse_frame_list(frame_str):
    """Parse frame list from string.

    Supports formats:
    - Single frame: "75"
    - Multiple frames: "0,25,50,75"
    - Range: "0-100-25" (start-end-step)
    - Mixed: "0,25,50-100-10"

    Returns:
        List of frame indices
    """
    frames = []
    parts = frame_str.split(',')

    for part in parts:
        part = part.strip()
        if '-' in part and not part.startswith('-'):
            # Range format: start-end-step
            range_parts = part.split('-')
            if len(range_parts) == 2:
                start, end = int(range_parts[0]), int(range_parts[1])
                frames.extend(range(start, end + 1))
            elif len(range_parts) == 3:
                start, end, step = int(range_parts[0]), int(range_parts[1]), int(range_parts[2])
                frames.extend(range(start, end + 1, step))
        else:
            # Single frame
            frames.append(int(part))

    return sorted(list(set(frames)))  # Remove duplicates and sort


def refill_invisible_points(video, tracks, visibility, current_frame_idx,
                           target_num_points, interp_shape, device,
                           sampling_mode='random', mask=None):
    """Refill invisible points by sampling new points at current frame.

    Args:
        video: Video tensor (1, T, C, H, W)
        tracks: Current tracks tensor (1, T, N, 2)
        visibility: Current visibility tensor (1, T, N)
        current_frame_idx: Current frame index to sample new points from
        target_num_points: Target total number of visible points
        interp_shape: Image shape (H, W)
        device: torch device
        sampling_mode: 'grid' or 'random'
        mask: Optional mask array for the current frame

    Returns:
        new_queries: Tensor of new query points (1, M, 3) where M is number of new points
        None if no refill needed
    """
    # Count visible points at current frame
    visible_mask = visibility[0, current_frame_idx] > 0  # (N,)
    num_visible = visible_mask.sum().item()

    # Calculate how many points to add
    num_to_add = target_num_points - num_visible

    if num_to_add <= 0:
        return None

    print(f"  Frame {current_frame_idx}: {num_visible}/{len(visible_mask)} visible, adding {num_to_add} new points")

    # Prepare mask if provided
    mask_tensor = None
    if mask is not None:
        mask_tensor = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0).to(device)
        mask_tensor = F.interpolate(mask_tensor, tuple(interp_shape), mode="nearest")

    # Sample new points
    if sampling_mode == 'random':
        new_points = sample_points_random(interp_shape, num_to_add, device, mask_tensor)
    else:
        # For grid mode, we can't easily control exact number, so use random
        new_points = sample_points_random(interp_shape, num_to_add, device, mask_tensor)

    # Add time dimension (current frame)
    new_queries = torch.cat(
        [torch.ones_like(new_points[:, :, :1]) * current_frame_idx, new_points],
        dim=2,
    )  # (1, M, 3)

    return new_queries

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image_dir",
        required=True,
        help="path to directory containing image frames",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="CoTracker model parameters",
    )
    parser.add_argument(
        "--sampling_mode",
        type=str,
        default="grid",
        choices=["grid", "random"],
        help="Point sampling strategy: 'grid' for regular grid, 'random' for random sampling",
    )
    parser.add_argument("--grid_size", type=int, default=10, help="Regular grid size (used when sampling_mode='grid')")
    parser.add_argument(
        "--num_points",
        type=int,
        default=None,
        help="Total number of points to sample across all query frames (used when sampling_mode='random'). Will be evenly distributed.",
    )
    parser.add_argument(
        "--dynamic_refill",
        action="store_true",
        help="Dynamically refill invisible points at each query frame (offline model only)",
    )
    parser.add_argument(
        "--grid_query_frames",
        type=str,
        default="0",
        help="Query frames for sampling. Formats: '75' (single), '0,25,50,75' (multiple), '0-100-25' (range with step)",
    )
    parser.add_argument(
        "--output_dir",
        default="./saved_videos",
        help="Directory to save output visualization",
    )
    parser.add_argument(
        "--mask",
        default=None,
        help="Path to mask file or directory. If directory, will load masks for each query frame.",
    )
    parser.add_argument(
        "--backward_tracking",
        action="store_true",
        help="Enable backward tracking to improve accuracy",
    )
    parser.add_argument(
        "--show_invisible",
        action="store_true",
        help="Show invisible points as hollow circles (default: hide them completely)",
    )
    parser.add_argument(
        "--pad_value",
        type=int,
        default=120,
        help="Padding size (in pixels) around the video. Default: 120",
    )
    parser.add_argument(
        "--linewidth",
        type=int,
        default=3,
        help="Width of tracking lines and point radius (radius = linewidth * 2). Default: 3",
    )
    parser.add_argument(
        "--save_tracks",
        action="store_true",
        help="Save tracking results (tracks and visibility) to a .pt file",
    )
    parser.add_argument(
        "--tracks_output_dir",
        default="./saved_tracks",
        help="Directory to save tracking results. Default: ./saved_tracks",
    )

    args = parser.parse_args()

    # Validate sampling mode arguments
    if args.sampling_mode == "random" and args.num_points is None:
        raise ValueError("--num_points must be specified when using --sampling_mode=random")

    if not os.path.isdir(args.image_dir):
        raise ValueError(f"Image directory does not exist: {args.image_dir}")

    # Parse query frames
    query_frame_indices = parse_frame_list(args.grid_query_frames)
    print(f"Query frames: {query_frame_indices}")

    # Load model - automatically detect online vs offline from checkpoint name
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
        model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_online")
        is_online = True

    model = model.to(DEFAULT_DEVICE)

    # Load all frames from directory
    print(f"Loading frames from {args.image_dir}...")
    all_frames = load_frames_from_directory(args.image_dir)
    print(f"Loaded {len(all_frames)} frames")

    # Validate query frame indices
    for idx in query_frame_indices:
        if idx >= len(all_frames):
            raise ValueError(f"Query frame index {idx} is out of range (total frames: {len(all_frames)})")

    # Get original image dimensions
    H, W = all_frames[0].shape[:2]

    # Load masks if provided
    masks = None
    if args.mask is not None:
        print(f"Loading masks from {args.mask}...")
        masks = load_masks_for_frames(args.mask, query_frame_indices, args.image_dir)
        print(f"Loaded {len(masks)} masks for frames {query_frame_indices}")

    # Generate queries using the unified sampling function
    print(f"Generating queries using {args.sampling_mode} sampling for frames {query_frame_indices}...")
    queries = generate_queries_multiframe(
        query_frame_indices=query_frame_indices,
        interp_shape=(H, W),
        device=DEFAULT_DEVICE,
        sampling_mode=args.sampling_mode,
        grid_size=args.grid_size,
        num_points=args.num_points,
        masks=masks
    )

    if queries is not None:
        print(f"Generated {queries.shape[1]} total query points from {len(query_frame_indices)} frames")
        # Print breakdown per frame
        for frame_idx in query_frame_indices:
            frame_queries = queries[0, queries[0, :, 0] == frame_idx]
            print(f"  Frame {frame_idx}: {len(frame_queries)} points")

    # Process based on model type
    if is_online:
        print("Warning: Multi-frame query with online model may not work as expected.")
        print("Online models are designed for single query frame. Consider using offline model.")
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
        print("Processing all frames with offline model...")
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
            print("\nDynamic refill enabled - checking visibility at each query frame...")

            # Calculate target number of visible points per query frame
            if args.sampling_mode == 'random' and args.num_points is not None:
                target_visible_per_frame = args.num_points // len(query_frame_indices)
            else:
                target_visible_per_frame = args.grid_size ** 2

            print(f"Target visible points per query frame: {target_visible_per_frame}")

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

                    print(f"  Total points after refill: {pred_tracks.shape[2]}")

            print(f"Dynamic refill complete. Final total points: {pred_tracks.shape[2]}")

        window_frames = all_frames

    print("Tracks are computed")

    # Save tracking results if requested
    if args.save_tracks:
        os.makedirs(args.tracks_output_dir, exist_ok=True)
        seq_name = Path(args.image_dir).parent.name
        tracks_save_path = os.path.join(args.tracks_output_dir, f"{seq_name}.pt")

        # Prepare metadata
        T, N = pred_tracks.shape[1], pred_tracks.shape[2]
        metadata = {
            'num_frames': T,
            'num_points': N,
            'image_shape': (H, W),
            'query_frames': query_frame_indices,
            'query_frame_for_color': query_frame_indices[0],  # First query frame for color assignment
            'sampling_mode': args.sampling_mode,
            'grid_size': args.grid_size,
            'num_points_requested': args.num_points,
            'dynamic_refill': args.dynamic_refill,
            'backward_tracking': args.backward_tracking,
        }

        # Save to .pt file
        torch.save({
            'tracks': pred_tracks.cpu(),
            'visibility': pred_visibility.cpu(),
            'metadata': metadata,
        }, tracks_save_path)

        print(f"\nTracking results saved to {tracks_save_path}")
        print(f"  - Tracks shape: {pred_tracks.shape}")
        print(f"  - Visibility shape: {pred_visibility.shape}")
        print(f"  - Metadata: {metadata}")

    # Save a video with predicted tracks
    seq_name = Path(args.image_dir).parent.name
    video = torch.tensor(np.stack(window_frames), device=DEFAULT_DEVICE).permute(
        0, 3, 1, 2
    )[None]

    # Use VisualizerV2 with new filtering options
    vis = VisualizerV2(
        save_dir=args.output_dir,
        pad_value=args.pad_value,
        linewidth=args.linewidth,
        show_invisible=args.show_invisible,
    )

    # Use first query frame for visualization reference
    vis.visualize(
        video, pred_tracks, pred_visibility, query_frame=query_frame_indices[0], filename=seq_name
    )
    print(f"Visualization saved to {args.output_dir}")
    print(f"Settings: show_invisible={args.show_invisible}")

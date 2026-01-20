#!/usr/bin/env python3
"""
Script to track keypoints across image sequences using MatchAnything.

This script tracks keypoints that appear across ALL frames in the sequence,
using a global consistency approach to avoid drift.

Usage:
    python scripts/track_sequence.py --category apple --sequence 110_13051_23361 --start 30 --end 105 --step 15 --max_tracks 10
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
import sys
import json
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Add project root to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from imcui.api import ImageMatchingAPI
from imcui.ui.utils import DEVICE


def download_models_if_needed():
    """Download MatchAnything models if not already present."""
    model_dir = ROOT / "imcui" / "third_party" / "MatchAnything" / "weights"

    if not model_dir.exists() or not list(model_dir.glob("*.ckpt")):
        print("=" * 80)
        print("Models not found. Downloading MatchAnything weights...")
        print("=" * 80)

        # Create directory
        model_dir.mkdir(parents=True, exist_ok=True)

        # Download using gdown
        import os
        GOOGLE_TOKEN = "12L3g9-w8rR9K2L4rYaGaDJ7NqX1D713d"
        third_party_dir = ROOT / "imcui" / "third_party" / "MatchAnything"

        os.system(f"cd {third_party_dir} && gdown {GOOGLE_TOKEN} && unzip -o weights.zip")
        print("Model download complete!")
    else:
        print(f"Models found at: {model_dir}")


def load_image(image_path):
    """Load image and convert to RGB."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")
    return img[:, :, ::-1]  # BGR to RGB


def load_mask(mask_path):
    """
    Load mask image.

    Args:
        mask_path: Path to mask image (can be grayscale or RGB)

    Returns:
        Binary mask (H, W) with values 0 or 255
    """
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to load mask: {mask_path}")

    # Ensure binary mask (threshold at 127)
    _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return binary_mask


def visualize_tracked_points(img, tracked_points, colors, save_path, frame_num, title="Tracked Points",
                            point_size=8, text_size=8):
    """
    Visualize tracked points on a single image.

    Args:
        img: Image array (RGB)
        tracked_points: List of (x, y) coordinates
        colors: List of RGB colors for each point
        save_path: Path to save visualization
        frame_num: Frame number for title
        title: Title prefix
        point_size: Size of the marker points (default: 8)
        text_size: Font size of the point ID labels (default: 8)
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8), dpi=150)
    ax.imshow(img)
    ax.axis('off')
    ax.set_title(f"{title} - Frame {frame_num:06d}", fontsize=14, fontweight='bold')

    # Draw each tracked point with its unique color
    for i, (pt, color) in enumerate(zip(tracked_points, colors)):
        x, y = pt
        ax.plot(x, y, 'o', color=color, markersize=point_size, markeredgecolor='white', markeredgewidth=1.5)
        # Add point ID
        ax.text(x + 5, y - 5, str(i), fontsize=text_size, color='white',
                fontweight='bold',
                path_effects=[plt.matplotlib.patheffects.withStroke(linewidth=2, foreground='black')])

    # Add info text
    info_text = f"Tracked points: {len(tracked_points)}"
    ax.text(10, 30, info_text, fontsize=12, color='white',
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
    plt.close()


def match_all_to_reference(api, images, ref_idx=0):
    """
    Match all images to a reference image.

    Args:
        api: ImageMatchingAPI instance
        images: List of images
        ref_idx: Index of reference image (default: 0, first image)

    Returns:
        List of (mkpts_ref, mkpts_target, conf) for each image
    """
    matches = []

    for i in range(len(images)):
        if i == ref_idx:
            # Reference image matches to itself
            matches.append((None, None, None))
        else:
            print(f"  Matching frame {i} to reference frame {ref_idx}...")
            pred = api(images[ref_idx], images[i])
            mkpts_ref = pred["mmkeypoints0_orig"]
            mkpts_target = pred["mmkeypoints1_orig"]
            conf = pred.get("mmconf", None)
            matches.append((mkpts_ref, mkpts_target, conf))
            print(f"    Found {len(mkpts_ref)} high-quality matches")

    return matches


def build_consistent_tracks(matches, ref_idx=0, max_tracks=None, distance_threshold=10.0,
                           min_point_distance=None, ref_mask=None):
    """
    Build tracks that are consistent across all frames.

    Strategy:
    1. For each match pair (ref_frame, target_frame), we have corresponding points
    2. Cluster reference points across all frames to find the same physical point
    3. Build tracks by following these clustered points

    Args:
        matches: List of (mkpts_ref, mkpts_target, conf) from match_all_to_reference
        ref_idx: Index of reference frame
        max_tracks: Maximum number of tracks to return
        distance_threshold: Maximum distance for considering points as the same
        min_point_distance: Minimum distance between tracked points (in pixels)
        ref_mask: Binary mask for reference frame (H, W), only track points where mask > 0

    Returns:
        List of tracks, where each track is a list of (frame_idx, x, y)
    """
    n_frames = len(matches)

    # Collect all matches organized by frame
    frame_matches = {}  # frame_idx -> (ref_points, target_points, confidences)

    for frame_idx in range(n_frames):
        if frame_idx == ref_idx:
            continue
        mkpts_ref, mkpts_target, conf = matches[frame_idx]
        if mkpts_ref is not None and len(mkpts_ref) > 0:
            frame_matches[frame_idx] = {
                'ref_points': mkpts_ref,
                'target_points': mkpts_target,
                'confidences': conf if conf is not None else np.ones(len(mkpts_ref))
            }

    if len(frame_matches) == 0:
        return []

    # Strategy: Start with the frame that has most matches, then find corresponding points in other frames
    # Sort frames by number of matches (descending)
    sorted_frames = sorted(frame_matches.keys(),
                          key=lambda f: len(frame_matches[f]['ref_points']),
                          reverse=True)

    # Use the frame with most matches as the starting point
    start_frame = sorted_frames[0]
    start_ref_points = frame_matches[start_frame]['ref_points']

    # Filter points based on mask if provided
    if ref_mask is not None:
        print(f"  Filtering points using mask...")
        valid_indices = []
        for i, pt in enumerate(start_ref_points):
            x, y = int(pt[0]), int(pt[1])
            # Check if point is within mask bounds and mask value > 0
            if 0 <= y < ref_mask.shape[0] and 0 <= x < ref_mask.shape[1]:
                if ref_mask[y, x] > 0:
                    valid_indices.append(i)

        if len(valid_indices) == 0:
            print(f"  WARNING: No points found within mask!")
            return []

        # Filter to only valid points
        start_ref_points = start_ref_points[valid_indices]
        frame_matches[start_frame]['target_points'] = frame_matches[start_frame]['target_points'][valid_indices]
        frame_matches[start_frame]['confidences'] = frame_matches[start_frame]['confidences'][valid_indices]
        print(f"  Kept {len(valid_indices)} points within mask")

    # Initialize candidate tracks
    candidate_tracks = []
    for i in range(len(start_ref_points)):
        track = [None] * n_frames
        track[ref_idx] = tuple(start_ref_points[i])
        track[start_frame] = tuple(frame_matches[start_frame]['target_points'][i])
        candidate_tracks.append({
            'track': track,
            'ref_point': start_ref_points[i],  # Store reference point for matching
            'confidence': frame_matches[start_frame]['confidences'][i],
            'frame_count': 2  # ref_frame + start_frame
        })

    # For each other frame, try to extend tracks
    for frame_idx in sorted_frames[1:]:
        ref_points = frame_matches[frame_idx]['ref_points']
        target_points = frame_matches[frame_idx]['target_points']
        confidences = frame_matches[frame_idx]['confidences']

        # For each candidate track, find matching point in this frame
        for track_data in candidate_tracks:
            ref_point = track_data['ref_point']

            # Find the closest match in ref_points to our reference point
            distances = np.sqrt(np.sum((ref_points - ref_point) ** 2, axis=1))
            min_idx = np.argmin(distances)

            if distances[min_idx] < distance_threshold:
                # Found a match - extend track
                track_data['track'][frame_idx] = tuple(target_points[min_idx])
                track_data['confidence'] = min(track_data['confidence'], confidences[min_idx])
                track_data['frame_count'] += 1

    # Filter tracks that appear in ALL frames (or at least most frames)
    # For long sequences, require at least 80% of frames
    min_frames = int(n_frames * 0.8)

    valid_tracks = []
    for track_data in candidate_tracks:
        track = track_data['track']
        # Count non-None entries
        present_frames = sum(1 for pt in track if pt is not None)

        if present_frames >= min_frames:
            valid_tracks.append(track_data)

    print(f"  Found {len(valid_tracks)} tracks present in at least {min_frames}/{n_frames} frames")

    # If no tracks meet the threshold, relax it
    if len(valid_tracks) == 0:
        min_frames = max(3, int(n_frames * 0.5))  # At least 50% of frames
        for track_data in candidate_tracks:
            track = track_data['track']
            present_frames = sum(1 for pt in track if pt is not None)
            if present_frames >= min_frames:
                valid_tracks.append(track_data)
        print(f"  Relaxed threshold: Found {len(valid_tracks)} tracks present in at least {min_frames}/{n_frames} frames")

    # Sort by confidence and frame coverage
    valid_tracks.sort(key=lambda x: (x['frame_count'], x['confidence']), reverse=True)

    # Apply minimum distance constraint if specified
    if min_point_distance is not None and min_point_distance > 0:
        print(f"  Applying minimum distance constraint: {min_point_distance} pixels")
        filtered_tracks = []
        selected_ref_points = []

        for track_data in valid_tracks:
            ref_point = track_data['ref_point']

            # Check distance to all already selected points
            too_close = False
            for selected_pt in selected_ref_points:
                dist = np.sqrt(np.sum((ref_point - selected_pt) ** 2))
                if dist < min_point_distance:
                    too_close = True
                    break

            if not too_close:
                filtered_tracks.append(track_data)
                selected_ref_points.append(ref_point)

                # Stop if we have enough tracks
                if max_tracks is not None and len(filtered_tracks) >= max_tracks:
                    break

        valid_tracks = filtered_tracks
        print(f"  After distance filtering: {len(valid_tracks)} tracks")
    elif max_tracks is not None and len(valid_tracks) > max_tracks:
        valid_tracks = valid_tracks[:max_tracks]

    # Convert to final format, interpolating missing frames if needed
    complete_tracks = []
    for track_data in valid_tracks:
        track = track_data['track']

        # For frames where point is None, try to interpolate
        # Find first and last non-None indices
        non_none_indices = [i for i, pt in enumerate(track) if pt is not None]

        if len(non_none_indices) >= 2:
            first_idx = non_none_indices[0]
            last_idx = non_none_indices[-1]

            # Interpolate missing points between first and last
            for i in range(first_idx, last_idx + 1):
                if track[i] is None:
                    # Find nearest non-None neighbors
                    prev_indices = [idx for idx in non_none_indices if idx < i]
                    next_indices = [idx for idx in non_none_indices if idx > i]

                    prev_idx = max(prev_indices) if prev_indices else None
                    next_idx = min(next_indices) if next_indices else None

                    if prev_idx is not None and next_idx is not None:
                        # Linear interpolation
                        prev_pt = np.array(track[prev_idx])
                        next_pt = np.array(track[next_idx])
                        alpha = (i - prev_idx) / (next_idx - prev_idx)
                        interp_pt = prev_pt + alpha * (next_pt - prev_pt)
                        track[i] = tuple(interp_pt)

            # Extrapolate to the last frame if needed
            # If last_idx is not the actual last frame (n_frames - 1), extrapolate
            if last_idx < n_frames - 1 and len(non_none_indices) >= 2:
                # Use the last two points to extrapolate
                second_last_idx = non_none_indices[-2]
                last_pt = np.array(track[last_idx])
                second_last_pt = np.array(track[second_last_idx])

                # Calculate velocity
                velocity = (last_pt - second_last_pt) / (last_idx - second_last_idx)

                # Extrapolate to remaining frames
                for i in range(last_idx + 1, n_frames):
                    extrap_pt = last_pt + velocity * (i - last_idx)
                    track[i] = tuple(extrap_pt)
                    non_none_indices.append(i)

                # Update last_idx
                last_idx = n_frames - 1

        # Check if all frames between first and last are filled
        if len(non_none_indices) >= 2:
            first_idx = non_none_indices[0]
            last_idx = max(non_none_indices)  # Use max to get the actual last index

            # Check if all frames in range [first_idx, last_idx] are filled
            all_filled = all(track[i] is not None for i in range(first_idx, last_idx + 1))

            if all_filled:
                complete_tracks.append([(i, track[i][0], track[i][1]) for i in range(first_idx, last_idx + 1)])

    print(f"  After interpolation: {len(complete_tracks)} complete tracks")

    return complete_tracks


def track_sequence(category, sequence, start_frame, end_frame, step=15, max_tracks=None,
                   min_point_distance=None, mask_path=None, output_dir=None,
                   point_size=8, text_size=8):
    """
    Track keypoints across a sequence of images.

    Args:
        category: Category name (e.g., 'apple')
        sequence: Sequence number (e.g., '110_13051_23361')
        start_frame: Starting frame number (e.g., 30)
        end_frame: Ending frame number (e.g., 105)
        step: Frame step for tracking (e.g., 15)
        max_tracks: Maximum number of tracks to keep (None = keep all)
        min_point_distance: Minimum distance between tracked points in pixels (None = no constraint)
        mask_path: Path to mask image for reference frame (None = no mask filtering)
        output_dir: Output directory for results
        point_size: Size of the marker points (default: 8)
        text_size: Font size of the point ID labels (default: 8)
    """
    # Setup paths
    data_dir = ROOT / "data" / "images" / category / sequence / "images"
    if not data_dir.exists():
        raise ValueError(f"Data directory not found: {data_dir}")

    if output_dir is None:
        output_dir = ROOT / "output" / "tracks" / category / sequence
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Tracking sequence: {category}/{sequence}")
    print(f"Frame range: {start_frame} -> {end_frame} (step={step})")
    print(f"Max tracks: {max_tracks if max_tracks else 'unlimited'}")
    print(f"Min point distance: {min_point_distance if min_point_distance else 'none'}")
    print(f"Mask: {mask_path if mask_path else 'none'}")
    print(f"Output directory: {output_dir}")
    print("=" * 80)

    # Load mask if provided
    ref_mask = None
    if mask_path is not None:
        mask_path = Path(mask_path)
        if not mask_path.exists():
            raise ValueError(f"Mask file not found: {mask_path}")
        print(f"\nLoading mask from: {mask_path}")
        ref_mask = load_mask(mask_path)
        print(f"Mask shape: {ref_mask.shape}")
        print(f"Mask pixels > 0: {np.sum(ref_mask > 0)}")

    # Download models if needed
    download_models_if_needed()

    # Initialize MatchAnything API
    print("\nInitializing MatchAnything API...")
    conf = {
        "matcher": {
            "output": "matches-matchanything-eloftr",
            "model": {
                "name": "matchanything",
                "model_name": "matchanything_eloftr",
                "img_resize": 832,
                "match_threshold": 0.2,
            },
            "preprocessing": {
                "grayscale": False,
                "resize_max": 832,
                "dfactor": 32,
            },
        },
        "dense": True,
    }
    api = ImageMatchingAPI(conf=conf, device=DEVICE)
    print(f"Using device: {DEVICE}")

    # Generate frame numbers
    frame_numbers = list(range(start_frame, end_frame + 1, step))
    if frame_numbers[-1] != end_frame:
        frame_numbers.append(end_frame)

    print(f"\nFrame sequence: {frame_numbers}")
    print(f"Total frames: {len(frame_numbers)}")

    # Load all images
    print("\nLoading images...")
    images = []
    for frame_num in frame_numbers:
        img_path = data_dir / f"frame{frame_num:06d}.jpg"
        if not img_path.exists():
            raise ValueError(f"Frame not found: {img_path}")
        img = load_image(img_path)
        images.append(img)
        print(f"  Loaded frame{frame_num:06d}.jpg - shape: {img.shape}")

    # Step 1: Match all frames to reference (first frame)
    print("\n" + "=" * 80)
    print("STEP 1: Matching all frames to reference frame")
    print("=" * 80)

    matches = match_all_to_reference(api, images, ref_idx=0)

    # Step 2: Build consistent tracks
    print("\n" + "=" * 80)
    print("STEP 2: Building consistent tracks")
    print("=" * 80)

    complete_tracks = build_consistent_tracks(
        matches,
        ref_idx=0,
        max_tracks=max_tracks,
        distance_threshold=10.0,
        min_point_distance=min_point_distance,
        ref_mask=ref_mask
    )

    print(f"Complete tracks (span all frames): {len(complete_tracks)}")

    if len(complete_tracks) == 0:
        print("\nWARNING: No tracks span all frames!")
        print("Try reducing the frame step or adjusting matching parameters.")
        return

    # Generate unique colors for each track
    n_tracks = len(complete_tracks)
    colors = [cm.hsv(i / n_tracks)[:3] for i in range(n_tracks)]

    print(f"\n" + "=" * 80)
    print(f"STEP 3: Visualizing tracked points")
    print("=" * 80)

    # Visualize each frame with tracked points
    track_data = []

    # Get the frame range covered by tracks
    # Tracks may not start from frame 0 if some early frames had no matches
    if len(complete_tracks) > 0:
        # Find the actual frame range covered by tracks
        first_track_frame_idx = complete_tracks[0][0][0]
        last_track_frame_idx = complete_tracks[0][-1][0]

        print(f"Tracks cover frames {first_track_frame_idx} to {last_track_frame_idx} (indices)")

        for track_frame_idx in range(first_track_frame_idx, last_track_frame_idx + 1):
            frame_num = frame_numbers[track_frame_idx]
            print(f"\nVisualizing frame {frame_num:06d}...")

            # Extract points for this frame from all tracks
            points = []
            point_colors = []
            for track_id, track in enumerate(complete_tracks):
                # Find the point in this track for the current frame
                # track is a list of (frame_idx, x, y)
                for t_frame_idx, x, y in track:
                    if t_frame_idx == track_frame_idx:
                        points.append((x, y))
                        point_colors.append(colors[track_id])
                        break

            # Visualize
            vis_path = output_dir / f"tracked_frame{frame_num:06d}.png"
            visualize_tracked_points(
                images[track_frame_idx],
                points,
                point_colors,
                vis_path,
                frame_num,
                title="Tracked Points",
                point_size=point_size,
                text_size=text_size
            )
            print(f"  Saved: {vis_path}")

            # Save frame data
            frame_data = {
                "frame_number": frame_num,
                "frame_index": track_frame_idx,
                "num_tracks": len(points),
                "points": [{"track_id": i, "x": float(x), "y": float(y)}
                          for i, (x, y) in enumerate(points)]
            }
            track_data.append(frame_data)

    # Save complete track data
    print(f"\n" + "=" * 80)
    print(f"STEP 4: Saving track data")
    print("=" * 80)

    # Convert tracks to serializable format
    tracks_serializable = []
    for track_id, track in enumerate(complete_tracks):
        track_points = [
            {
                "frame_number": frame_numbers[frame_idx],
                "frame_index": frame_idx,
                "x": float(x),
                "y": float(y)
            }
            for frame_idx, x, y in track
        ]
        tracks_serializable.append({
            "track_id": track_id,
            "color": [float(c) for c in colors[track_id]],
            "points": track_points
        })

    summary = {
        "category": category,
        "sequence": sequence,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "step": step,
        "frame_sequence": frame_numbers,
        "num_frames": len(frame_numbers),
        "num_tracks": len(complete_tracks),
        "max_tracks": max_tracks,
        "tracks": tracks_serializable,
        "frames": track_data
    }

    summary_path = output_dir / "tracks.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved track data to: {summary_path}")

    print("\n" + "=" * 80)
    print("TRACKING COMPLETE!")
    print("=" * 80)
    print(f"Total frames: {len(frame_numbers)}")
    print(f"Tracked points: {len(complete_tracks)}")
    print(f"Results saved to: {output_dir}")
    print(f"Track data: {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Track keypoints across image sequences using MatchAnything",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Track apple sequence with default parameters
  python scripts/track_sequence.py --category apple --sequence 110_13051_23361

  # Custom frame range and step, limit to 10 tracks
  python scripts/track_sequence.py --category apple --sequence 110_13051_23361 --start 30 --end 105 --step 15 --max_tracks 10

  # Track with smaller step for more frames
  python scripts/track_sequence.py --category apple --sequence 110_13051_23361 --start 30 --end 70 --step 2 --max_tracks 4

  # Use minimum distance constraint to spread out tracked points
  python scripts/track_sequence.py --category apple --sequence 110_13051_23361 --start 30 --end 70 --step 2 --max_tracks 10 --min_distance 50

  # Use mask to only track points on the object
  python scripts/track_sequence.py --category apple --sequence 110_13051_23361 --start 30 --end 70 --step 2 --max_tracks 10 --mask data/masks/apple_mask.png

  # Combine mask and minimum distance
  python scripts/track_sequence.py --category apple --sequence 110_13051_23361 --start 30 --end 70 --step 2 --max_tracks 10 --min_distance 50 --mask data/masks/apple_mask.png

  # Customize point and text size
  python scripts/track_sequence.py --category apple --sequence 110_13051_23361 --start 30 --end 70 --step 2 --max_tracks 10 --point_size 12 --text_size 10

  # Specify output directory
  python scripts/track_sequence.py --category apple --sequence 110_13051_23361 --output my_tracks/
        """
    )

    parser.add_argument("--category", type=str, required=True,
                        help="Category name (e.g., apple, backpack)")
    parser.add_argument("--sequence", type=str, required=True,
                        help="Sequence identifier (e.g., 110_13051_23361)")
    parser.add_argument("--start", type=int, default=30,
                        help="Starting frame number (default: 30)")
    parser.add_argument("--end", type=int, default=105,
                        help="Ending frame number (default: 105)")
    parser.add_argument("--step", type=int, default=15,
                        help="Frame step for tracking (default: 15)")
    parser.add_argument("--max_tracks", type=int, default=None,
                        help="Maximum number of tracks to keep (default: unlimited)")
    parser.add_argument("--min_distance", type=float, default=None,
                        help="Minimum distance between tracked points in pixels (default: none)")
    parser.add_argument("--mask", type=str, default=None,
                        help="Path to mask image for reference frame (default: none)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (default: output/tracks/{category}/{sequence})")
    parser.add_argument("--point_size", type=float, default=8,
                        help="Size of the marker points (default: 8)")
    parser.add_argument("--text_size", type=float, default=8,
                        help="Font size of the point ID labels (default: 8)")

    args = parser.parse_args()

    try:
        track_sequence(
            category=args.category,
            sequence=args.sequence,
            start_frame=args.start,
            end_frame=args.end,
            step=args.step,
            max_tracks=args.max_tracks,
            min_point_distance=args.min_distance,
            mask_path=args.mask,
            output_dir=args.output,
            point_size=args.point_size,
            text_size=args.text_size,
        )
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

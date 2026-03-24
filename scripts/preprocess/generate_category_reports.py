import json
import numpy as np
import math
import os
from collections import defaultdict
import argparse

# ==============================================================================
# Analysis Function
# ==============================================================================
def analyze_sequence(frames: list) -> str:
    """
    Analyzes the rotation direction and average speed of a single sequence.

    Args:
        frames: A list of frame data, where each frame is a dictionary
                containing viewpoint information.

    Returns:
        A string describing the rotation (e.g., "clockwise (3.50 degrees/frame)")
        or an error/status message.
    """
    if len(frames) < 2:
        return "Insufficient data (less than 2 frames)"

    # Sort frames by frame number to ensure correct order
    frames = sorted(frames, key=lambda d: d["frame_number"])

    centers = []
    for d in frames:
        try:
            # Extract rotation (R) and translation (T) matrices
            R = np.array(d["viewpoint"]["R"], dtype=float)
            T = np.array(d["viewpoint"]["T"], dtype=float)
            # Calculate camera center in world coordinates: C = -R' * T
            C = -R.T @ T
            centers.append(C)
        except (KeyError, TypeError):
            # Skip frames with incomplete or malformed viewpoint data
            continue
    
    if len(centers) < 2:
        return "Insufficient valid camera poses"
        
    centers = np.stack(centers, 0)
    # Assume the center of rotation is the mean of all camera centers
    O = centers.mean(axis=0)
    
    # Project to 2D (X-Y plane) and calculate angles relative to the rotation center
    v = centers[:, :2] - O[:2]
    # Use unwrap to handle angle wrapping (e.g., from 359 to 1 degree)
    phi = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    idx = np.arange(len(phi))
    
    # Use first-degree polynomial fit (linear regression) to find the angular velocity
    slope = np.polyfit(idx, phi, 1)[0]
    # Convert slope from radians/frame to degrees/frame
    deg_per_frame = slope * 180 / math.pi
    
    if deg_per_frame > 1e-3:      # A small threshold to avoid floating point noise
        direction = "anticlockwise"
    elif deg_per_frame < -1e-3:
        direction = "clockwise"
        deg_per_frame = -deg_per_frame
    else:
        direction = "no movement"
        
    return f"{direction} ({deg_per_frame:.2f} degrees/frame)"


# ==============================================================================
# Core Processing Function
# ==============================================================================
def process_category(category_path: str, output_filename: str):
    """
    Processes a single category folder.

    This function scans for existing sequence subdirectories, reads the
    'frame_annotations.json' file, performs rotation analysis only for
    the sequences that actually exist, and saves a consolidated report.

    Args:
        category_path: The path to the category directory.
        output_filename: The name of the JSON report file to be generated.
    """
    category_name = os.path.basename(category_path)
    print(f"\n--- Processing category: {category_name} ---")

    # 1. Scan the directory to get a set of actual sequence folder names.
    try:
        existing_sequences = {
            item for item in os.listdir(category_path)
            if os.path.isdir(os.path.join(category_path, item))
        }
    except OSError as e:
        print(f"  [Error] Could not read directory '{category_path}': {e}")
        return

    sequence_count = len(existing_sequences)
    print(f"  Found {sequence_count} actual sequence directories.")

    # 2. Read and parse the annotations file.
    rotation_results = {}
    annotations_file = os.path.join(category_path, "frame_annotations.json")
    
    if not os.path.exists(annotations_file):
        print(f"  [Warning] 'frame_annotations.json' not found. Skipping rotation analysis.")
    else:
        try:
            with open(annotations_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # Group all frames from the JSON by sequence_name for efficient lookup.
            sequences_from_json = defaultdict(list)
            for frame_data in data:
                sequences_from_json[frame_data["sequence_name"]].append(frame_data)
            
            # 3. Analyze only the sequences that have a corresponding folder.
            print(f"  Analyzing {sequence_count} existing sequences...")
            for seq_name in sorted(list(existing_sequences)):
                frames_for_sequence = sequences_from_json.get(seq_name, [])
                rotation_results[seq_name] = analyze_sequence(frames_for_sequence)

        except json.JSONDecodeError:
            print(f"  [Error] Failed to decode '{annotations_file}'. Skipping analysis.")
        except Exception as e:
            print(f"  [Error] An unexpected error occurred during analysis: {e}")

    # 4. Compile the final report and save it as a JSON file.
    final_report = {
        "existing_sequence_count": sequence_count,
        "rotation_analysis": rotation_results
    }
    
    output_path = os.path.join(category_path, output_filename)
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_report, f, indent=4, ensure_ascii=False)
        print(f"  [Success] Report saved to: {output_path}")
    except Exception as e:
        print(f"  [Error] Failed to write report file '{output_path}': {e}")


def main():
    """
    Main function to parse arguments and iterate through all category
    directories to generate reports.
    """
    parser = argparse.ArgumentParser(
        description="Analyzes camera rotation for existing sequences in a directory and generates a JSON report.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--data-dir', 
        type=str, 
        default='data', 
        help='The root directory containing all category folders.'
    )
    parser.add_argument(
        '--output-filename',
        type=str,
        default='sequence_info.json',
        help='The name of the report file to be generated inside each category folder.'
    )
    
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        print(f"Error: The specified data directory '{args.data_dir}' does not exist.")
        return

    print("="*50)
    print("Starting Category Report Generation")
    print(f"Data root directory: {os.path.abspath(args.data_dir)}")
    print("="*50)

    # Iterate over each item in the data directory
    for category_name in sorted(os.listdir(args.data_dir)):
        category_path = os.path.join(args.data_dir, category_name)
        # Process only if it's a directory
        if os.path.isdir(category_path):
            process_category(category_path, args.output_filename)

    print("\n" + "="*50)
    print("All categories processed.")
    print("="*50)


if __name__ == "__main__":
    main()

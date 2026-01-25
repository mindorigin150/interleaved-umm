# Task Descriptions

This document describes all spatial reasoning tasks in the dataset.

## Overview

All tasks share a common scenario:
- **Static object** from CO3D dataset
- **Moving camera** orbiting around the object
- **Rotation direction** defined from bird's-eye view (top-down perspective)

## Task 1: Camera View Prediction

**File:** `src/task_generation/gen_task1.py`

**Description:**
Given an initial view and a rotation instruction, predict what the object looks like from the new viewpoint.

**Input:**
- Initial view image
- Single rotation instruction (e.g., "rotate 90 degrees clockwise")
- Four candidate images (A, B, C, D)

**Task:**
Select the correct image showing the object from the new camera position.

**Parameters:**
- `min_angle`: Minimum total rotation (default: 60°)
- `max_angle`: Maximum total rotation (default: 125°)
- `min_interval`: Minimum angular separation between options (default: 25°)
- CoT feasibility check: Rejects samples where intermediate steps lack nearby frames

**Example Question:**
```
Given the initial view of a static object: [image_1].

Imagine looking at the setup from a bird's-eye view (from directly above) to determine
the direction. Now, move the camera 90 degrees clockwise.

Which of the following images shows what the object looks like from this new position?

A. [image_A]
B. [image_B]
C. [image_C]
D. [image_D]
```

## Task 2: Camera Instruction Accumulation

**File:** `src/task_generation/gen_task2.py`

**Description:**
Given an initial view and a **sequence** of rotation instructions, compute the cumulative
camera position and select the corresponding view.

**Input:**
- Initial view image
- Multiple rotation instructions (e.g., "rotate 30° clockwise, then 45° anticlockwise")
- Four candidate images (A, B, C, D)

**Task:**
Calculate the final camera position after applying all rotations sequentially, then select
the correct final view.

**Key Difference from Task 1:**
Requires accumulating multiple rotation steps and maintaining spatial awareness throughout
the sequence.

**Example Question:**
```
The object in the image [image_1] remains static.

Imagine a camera rotating around this object. The direction of rotation is defined from
a top-down bird's-eye view.

Please identify the view of the object after the camera follows this sequence of rotations:
- Rotate 30 degrees clockwise
- Rotate 45 degrees anticlockwise
- Rotate 20 degrees clockwise

Based on this top-down perspective, select the correct answer.

A. [image_A]
B. [image_B]
C. [image_C]
D. [image_D]
```

## Task 3: Camera View Ordering

**File:** `src/task_generation/gen_task3.py`

**Description:**
Given a reference frame and scrambled candidate images, reconstruct the correct temporal
order of views as the camera rotates.

**Input:**
- Reference view image
- Four scrambled candidate images showing different viewpoints
- Instruction about rotation direction

**Task:**
Determine the correct chronological order of the four candidate images based on camera
rotation trajectory.

**Parameters:**
- `min_interval`: Minimum per-step rotation (default: 15°)
- `max_interval`: Maximum per-step rotation (default: 40°)
- `max_angle`: Total trajectory span (must be <180°)
- Always generates exactly 4 candidate images forming a monotonic angular sequence

**Oracle Chain Special Field:**
- `is_key_frame`: Boolean indicating whether this step corresponds to a candidate image

**Example Question:**
```
Starting from the reference view [ref_image], the camera rotates clockwise around
the static object.

The following four images show different viewpoints along this rotation, but they are
presented in scrambled order:

1. [image_1]
2. [image_2]
3. [image_3]
4. [image_4]

What is the correct chronological order of these four views?

A. 2, 4, 1, 3
B. 3, 1, 4, 2
C. 1, 3, 2, 4
D. 4, 2, 3, 1
```

## Task 4: Cross-viewpoint Keypoint Matching

**File:** `src/task_generation/gen_task4.py`

**Description:**
Given two views of the same object from different camera angles, identify which point in
the target view corresponds to a marked point in the source view.

**Input:**
- Source view with a marked keypoint **A**
- Target view (after camera rotation) with four candidate points labeled **1, 2, 3, 4**

**Task:**
Identify which numbered point corresponds to the same physical location as point **A**.

**Key Skills Required:**
- 3D spatial understanding
- Texture and geometry reasoning
- Viewpoint transformation

**Example Question:**
```
The apple in the initial view [image_1] remains static, with a specific point marked as A.

Imagine a camera rotating around this apple to a new position. The final view captured
from this new angle is shown below, with four candidate points marked as 1, 2, 3 and 4.

Based on the visual features and geometry, which of the numbered points in the final view
corresponds to the same physical location as point A in the initial view?

Final view: [image_2]

A. Point 1
B. Point 2
C. Point 3
D. Point 4
```

## Task Generation Scripts

Each task has corresponding generation scripts in `scripts/task_generation/`:

**Task 1:**
```bash
cd scripts/task_generation/task1
bash run_gen_task1_v3.sh
```

**Task 3:**
```bash
cd scripts/task_generation/task3
bash run_gen_task3_v3.sh
```

**Note:** Task 2 and Task 4 generation scripts are located at:
- `scripts/task_generation/run_gen_task2.sh`
- Task 4 scripts follow similar patterns

## Output Format

All task generators produce JSONL files with the following structure:

```json
{
  "id": "unique_identifier",
  "category": "apple",
  "sequence_name": "seq001",
  "question": "...",
  "options": ["A", "B", "C", "D"],
  "answer": "B",
  "chain": [
    {
      "step_index": 0,
      "action": {...},
      "result_image_key": "data/raw_images_v3/apple/seq001/frame_123.jpg"
    }
  ],
  "image_1": "data/raw_images_v3/apple/seq001/frame_001.jpg",
  "image_A": "data/raw_images_v3/apple/seq001/frame_100.jpg",
  ...
}
```

The `chain` field contains the oracle reasoning path used by LLM generators to produce
coherent chain-of-thought explanations.

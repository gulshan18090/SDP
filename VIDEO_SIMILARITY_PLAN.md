# Video Similarity Matching Pipeline - Implementation Plan

## 📋 Executive Summary

This document outlines a professional implementation plan for a **video similarity matching system** based on hand movement features extracted using MediaPipe. The system computes cosine similarity between hand gesture feature vectors extracted from multiple videos.

---

## 🎯 Project Objectives

1. **Extract 64 frames** containing hand movements from each video
2. **Extract MediaPipe hand landmarks** as feature vectors (x, y, z coordinates)
3. **Generate a 64 × n matrix** per video (where n = number of landmark features)
4. **Compute cosine similarity** between a reference video and m-1 other videos
5. **Rank and identify similar videos** based on similarity scores

---

## 🔍 Current Codebase Analysis

### Existing Components

| File | Purpose | Reusable |
|------|---------|----------|
| `config.py` | Global configuration (max_frames=64, device setup) | ✅ Yes |
| `hand_detection.py` | MediaPipe hands initialization | ✅ Yes (extend) |
| `main.py` | Real-time hand detection + LSTM inference | ⚠️ Partial |
| `inference_utils.py` | LSTM evaluation utilities | ❌ No |
| `visualize.py` | Frame visualization | ✅ Yes |

### Key Observations

1. **MediaPipe already configured** with `max_num_hands=2`, `min_detection_confidence=0.5`
2. **Frame limit of 64** already defined in `config.py`
3. **Current pipeline** focuses on real-time recognition, not batch video processing
4. **Missing components**: Frame sampling, feature matrix creation, similarity computation

---

## 🏗️ Architecture Design

### Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         VIDEO SIMILARITY PIPELINE                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────┐    ┌────────────────┐    ┌─────────────────┐    ┌──────────┐ │
│  │  Video   │───▶│ Frame Sampling │───▶│ Hand Detection  │───▶│ Feature  │ │
│  │  Input   │    │ (64 frames)    │    │ (MediaPipe)     │    │ Matrix   │ │
│  └──────────┘    └────────────────┘    └─────────────────┘    └────┬─────┘ │
│                                                                     │       │
│                           ┌─────────────────────────────────────────┘       │
│                           ▼                                                 │
│  ┌──────────┐    ┌────────────────┐    ┌─────────────────┐                 │
│  │ Similar  │◀───│    Cosine      │◀───│    Feature      │                 │
│  │ Videos   │    │   Similarity   │    │   Aggregation   │                 │
│  └──────────┘    └────────────────┘    └─────────────────┘                 │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Feature Vector Structure

Each hand has **21 landmarks** with **(x, y, z)** coordinates:

```
Per Hand:   21 landmarks × 3 coordinates = 63 features
Two Hands:  63 × 2 = 126 features per frame
64 Frames:  64 × 126 = 8,064 total features per video

Feature Matrix Shape: (64, 126) or (64, 63) for single hand
```

---

## 📦 Module Design

### New Files to Create

```
inference/
├── similarity/
│   ├── __init__.py
│   ├── frame_extractor.py      # Video → 64 hand frames
│   ├── feature_extractor.py    # Frames → MediaPipe landmarks
│   ├── similarity_engine.py    # Cosine similarity computation
│   └── video_matcher.py        # Main orchestrator
├── video_similarity.py         # Entry point script
└── VIDEO_SIMILARITY_PLAN.md    # This document
```

### Module Responsibilities

#### 1. `frame_extractor.py`
```python
class FrameExtractor:
    """
    Extracts frames containing hand movements from video files.
    
    Methods:
        - extract_frames(video_path) → List[np.ndarray]
        - sample_to_fixed_count(frames, target=64) → List[np.ndarray]
        - filter_hand_frames(frames) → List[np.ndarray]
    """
```

#### 2. `feature_extractor.py`
```python
class HandFeatureExtractor:
    """
    Extracts MediaPipe hand landmarks as feature vectors.
    
    Methods:
        - extract_landmarks(frame) → np.ndarray (21×3 or 42×3)
        - frames_to_matrix(frames) → np.ndarray (64×n)
        - normalize_features(matrix) → np.ndarray
    """
```

#### 3. `similarity_engine.py`
```python
class SimilarityEngine:
    """
    Computes cosine similarity between feature matrices.
    
    Methods:
        - flatten_matrix(matrix) → np.ndarray (1D vector)
        - cosine_similarity(vec_a, vec_b) → float
        - compare_to_many(reference, candidates) → Dict[str, float]
        - temporal_similarity(matrix_a, matrix_b) → float
    """
```

#### 4. `video_matcher.py`
```python
class VideoMatcher:
    """
    Main orchestrator for video similarity matching.
    
    Methods:
        - process_video(path) → FeatureMatrix
        - process_video_folder(folder) → Dict[str, FeatureMatrix]
        - find_similar(reference, candidates, top_k) → List[Tuple]
        - save_features(path) / load_features(path)
    """
```

---

## 🔧 Implementation Details

### Frame Sampling Strategy

```python
def sample_frames(total_frames: int, target: int = 64) -> List[int]:
    """
    Uniform sampling to get exactly 64 frames from video.
    
    Strategy:
    - If total < 64: Duplicate frames (interpolation)
    - If total = 64: Use all frames
    - If total > 64: Uniform sampling with stride
    """
    if total <= target:
        # Repeat frames to reach target
        indices = []
        for i in range(target):
            indices.append(int(i * total / target))
        return indices
    else:
        # Uniform sampling
        stride = total / target
        return [int(i * stride) for i in range(target)]
```

### Feature Normalization

```python
def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    Normalize landmarks to be invariant to:
    - Position (translate to origin)
    - Scale (normalize by hand bounding box)
    
    This ensures hands of different sizes/positions are comparable.
    """
    # Center around wrist (landmark 0)
    centered = landmarks - landmarks[0]
    
    # Scale by max distance from wrist
    max_dist = np.max(np.linalg.norm(centered, axis=1))
    if max_dist > 0:
        normalized = centered / max_dist
    else:
        normalized = centered
    
    return normalized
```

### Similarity Computation Strategies

#### Option 1: Flattened Vector Similarity
```python
# Flatten 64×126 matrix to 8064-dim vector
vec_a = matrix_a.flatten()
vec_b = matrix_b.flatten()
similarity = cosine_similarity(vec_a, vec_b)
```

#### Option 2: Frame-wise Average Similarity
```python
# Compare corresponding frames, average scores
similarities = []
for i in range(64):
    sim = cosine_similarity(matrix_a[i], matrix_b[i])
    similarities.append(sim)
similarity = np.mean(similarities)
```

#### Option 3: Dynamic Time Warping (DTW) - Advanced
```python
# Handle temporal variations (different speeds)
from dtw import dtw
distance, path = dtw(matrix_a, matrix_b, dist_method='cosine')
similarity = 1 / (1 + distance)
```

---

## 📊 Data Flow

```
Input Video (m videos)
        │
        ▼
┌───────────────────────────────────────┐
│         FRAME EXTRACTION              │
│  - Read video with OpenCV             │
│  - Detect hand presence per frame     │
│  - Filter to hand-containing frames   │
│  - Sample/pad to exactly 64 frames    │
└───────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────┐
│         FEATURE EXTRACTION            │
│  - Run MediaPipe on each frame        │
│  - Extract 21 landmarks × 3 coords    │
│  - Handle missing hands (zero-fill)   │
│  - Normalize landmarks                │
│  - Shape: (64, 126) per video         │
└───────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────┐
│         SIMILARITY COMPUTATION        │
│  - Select reference video (Video A)   │
│  - Flatten matrices to vectors        │
│  - Compute cosine similarity          │
│  - Rank m-1 videos by similarity      │
└───────────────────────────────────────┘
        │
        ▼
Output: Ranked list of similar videos
```

---

## 🚀 Implementation Phases

### Phase 1: Core Infrastructure (Day 1-2)
- [ ] Create `similarity/` module structure
- [ ] Implement `FrameExtractor` class
- [ ] Implement `HandFeatureExtractor` class
- [ ] Unit tests for extraction

### Phase 2: Similarity Engine (Day 3)
- [ ] Implement `SimilarityEngine` class
- [ ] Support multiple similarity strategies
- [ ] Implement feature caching/persistence

### Phase 3: Integration (Day 4)
- [ ] Implement `VideoMatcher` orchestrator
- [ ] Create CLI entry point `video_similarity.py`
- [ ] Batch processing support

### Phase 4: Optimization (Day 5)
- [ ] Add GPU acceleration where possible
- [ ] Implement parallel video processing
- [ ] Add progress bars and logging
- [ ] Performance benchmarking

---

## 📈 Usage Example

```python
from similarity import VideoMatcher

# Initialize matcher
matcher = VideoMatcher(
    n_frames=64,
    max_hands=2,
    similarity_method='cosine'
)

# Process reference video
reference = matcher.process_video("path/to/video_A.mp4")

# Process candidate videos
candidates = matcher.process_video_folder("path/to/videos/")

# Find top 5 similar videos
results = matcher.find_similar(
    reference=reference,
    candidates=candidates,
    top_k=5
)

# Results
for video_path, similarity_score in results:
    print(f"{video_path}: {similarity_score:.4f}")
```

---

## ⚙️ Configuration Extensions

Add to `config.py`:

```python
# --------------------------------------------------
# Video Similarity Settings
# --------------------------------------------------
similarity_config = {
    'n_frames': 64,
    'max_hands': 2,
    'min_detection_confidence': 0.5,
    'min_tracking_confidence': 0.5,
    'normalize_landmarks': True,
    'similarity_method': 'cosine',  # 'cosine', 'euclidean', 'dtw'
    'feature_dim': 126,  # 21 landmarks × 3 coords × 2 hands
}
```

---

## 🔬 Technical Considerations

### Handling Edge Cases

1. **No hands detected in frame**: Use zero vector for that frame
2. **Only one hand detected**: Pad second hand with zeros
3. **Variable hand detection**: Always process both hand slots consistently
4. **Video shorter than 64 frames**: Duplicate/interpolate frames
5. **Video has no hand frames**: Return zero matrix (similarity will be 0)

### Performance Optimization

1. **Batch processing**: Process multiple frames through MediaPipe together
2. **Feature caching**: Save extracted features to disk (`.npy` files)
3. **GPU acceleration**: Use CUDA for similarity computation on large datasets
4. **Multiprocessing**: Parallel video processing for large video sets

---

## 📊 Expected Output Format

```json
{
    "reference_video": "video_A.mp4",
    "feature_shape": [64, 126],
    "similarity_results": [
        {"video": "video_B.mp4", "similarity": 0.9543},
        {"video": "video_C.mp4", "similarity": 0.8721},
        {"video": "video_D.mp4", "similarity": 0.7234},
        ...
    ],
    "processing_time_seconds": 12.5,
    "total_videos_compared": 50
}
```

---

## ✅ Success Criteria

1. **Accuracy**: System correctly identifies visually similar hand gestures
2. **Performance**: Process 100 videos in < 5 minutes
3. **Robustness**: Handles various video formats, resolutions, and lighting
4. **Scalability**: Efficient comparison of large video datasets
5. **Reproducibility**: Same videos always produce same similarity scores

---

## 📚 Dependencies

```
mediapipe>=0.10.0
opencv-python>=4.8.0
numpy>=1.24.0
scipy>=1.11.0  # For cosine distance
torch>=2.0.0   # Optional: GPU acceleration
tqdm>=4.65.0   # Progress bars
```

---

## 🎬 Next Steps

1. **Review and approve this plan**
2. **Begin Phase 1 implementation**
3. **Test with sample videos from `drive/` folder**
4. **Iterate based on results**

---

*Document Version: 1.0*  
*Created: January 27, 2026*  
*Author: Data Science Team*

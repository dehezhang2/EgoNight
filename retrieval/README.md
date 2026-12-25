# Day–Night Correspondence Retrieval

Code for the retrieval auxiliary task: given a short clip recorded under one illumination condition, find where it was recorded, searching footage recorded under the same or the other condition.

| Script | What it does |
|--------|--------------|
| `extract_frames_from_video.py` | Samples frames from `Day.mp4` / `Night.mp4` of every scene at a fixed FPS |
| `dinov2_extraction.py` | Per-frame DINOv2 features (L2-normalised CLS embedding) |
| `perception_encoder_extraction.py` | Per-frame Perception Encoder features |
| `spatial_retrieval.py` | Scene retrieval: pick the query's scene out of `N` candidate scenes (R@1/3/5) |
| `temporal_retrieval.py` | Clip retrieval within one scene: pick the matching clip out of `N` non-overlapping clips (R@1/3/5) |
| `temporal_retrieval_gpt.py` | Temporal localisation with GPT-4.1: predict the start/end frame of the query clip in the full sequence (mIoU) |
| `scripts/extract_features.sh` | Wrapper around the two feature extractors |
| `scripts/run_retrieval.sh` | Runs spatial or temporal retrieval for all four Day/Night query–database pairs |

## Dependencies

```bash
pip install numpy torch pillow transformers opencv-python openai
```

`perception_encoder_extraction.py` additionally needs Meta's [perception_models](https://github.com/facebookresearch/perception_models) package (it imports `core.vision_encoder`); install it following that repository and run the script from an environment where it is importable.

## Data layout

Frames are expected per scene and per condition; features mirror that layout:

```
<frames_dir>/<scene_id>/{Day,Night}/frame_0001.jpg ...
<features_dir>/<scene_id>/{Day,Night}/features.npy    # [num_frames, D], L2-normalised
<features_dir>/<scene_id>/{Day,Night}/names.txt       # frame path for each feature row
```

Day and Night frames of a scene must be temporally aligned (frame `i` of both shows the same moment), since the ground truth is defined by frame index.

## Usage

Run from the repository root.

```bash
# 1. Frames from videos (<videos_dir>/<scene_id>/{Day,Night}.mp4)
python retrieval/extract_frames_from_video.py \
    --data_dir /path/to/videos --output_dir /path/to/frames --desired_fps 2

# 2. Features (dinov2 or pe)
bash retrieval/scripts/extract_features.sh dinov2 /path/to/frames /path/to/features

# 3. Feature-based retrieval, all four Day/Night pairs
bash retrieval/scripts/run_retrieval.sh spatial  /path/to/features /path/to/results_spatial
bash retrieval/scripts/run_retrieval.sh temporal /path/to/features /path/to/results_temporal
```

A single configuration can also be run directly:

```bash
python retrieval/spatial_retrieval.py \
    --features_dir /path/to/features \
    --query_condition Night --database_condition Day \
    --clip_len 5 --frame_shift_range 0 20 \
    --num_database_scenes 10 --similarity_method avg_pooling \
    --output_dir /path/to/results_spatial
```

- `--frame_shift_range A B` evaluates every frame shift in `[A, B)`: the matching database clip starts that many frames away from the query clip.
- `--similarity_method` is one of `avg_pooling` (mean-pooled clip features), `max_pairwise` (max-pooled clip features) or `best_match` (highest frame-to-frame similarity).
- Each run writes `<Query>_<Database>_Range<A>-<B>_Clip<L>_<method>.txt` with R@1/3/5 per frame shift and their average. Sampling uses a fixed seed, so runs are repeatable.

GPT-based temporal localisation works on frames directly (no features):

```bash
python retrieval/temporal_retrieval_gpt.py \
    --img_dir /path/to/frames \
    --query_condition Night --database_condition Day \
    --clip_len 5 --num_iterations 10 --parallel \
    --output_dir /path/to/results_gpt
```

The OpenAI key is read from `--api_key`, else `OPENAI_API_KEY`, else `evaluation/keys.env`. The whole database sequence is sent with every query, so cost grows with scene length. `--save_sample_records` / `--load_sample_records` with `--sample_record_dir <file.json>` store and reuse the sampled queries.

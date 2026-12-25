#!/usr/bin/env python3
"""
Temporal Retrieval System for Frame Localization using GPT Vision

This module implements temporal frame localization where:
- Query: N consecutive frames from one scene (Day or Night)
- Database: All frames from the same scene in different illumination condition
- Goal: Find the start and end frame positions of the query clip within the database
- Challenge: Query and database can have different illumination conditions
"""

import argparse
import os
import random
import base64
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import numpy as np
from PIL import Image
from io import BytesIO
from openai import OpenAI

# set random seed
random.seed(42)


def load_openai_api_key() -> str:
    """Read OPENAI_API_KEY from the environment, falling back to evaluation/keys.env."""
    key = os.environ.get("OPENAI_API_KEY", "")
    if key:
        return key
    keys_file = Path(__file__).resolve().parent.parent / "evaluation" / "keys.env"
    if keys_file.is_file():
        for line in keys_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OPENAI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


class TemporalRetrievalGPT:
    """Temporal retrieval system for frame localization using GPT Vision."""
    
    def __init__(self, img_dir: str, api_key: str = "", preload_images: bool = True):
        """
        Initialize the temporal retrieval system.
        
        Args:
            img_dir: Directory containing image frames
            api_key: OpenAI API key
            preload_images: Whether to preload all images as base64 strings
        """
        self.img_dir = Path(img_dir)
        self.scene_ids = self._get_available_scenes()
        self.client = OpenAI(api_key=api_key)
        self.preload_images = preload_images
        
        # Thread lock for thread-safe operations
        self._lock = threading.Lock()
        
        if preload_images:
            # Preload all images as base64 strings
            print("Preloading all images as base64...")
            self.base64_images = self._preload_all_images()
            print(f"Preloaded {sum(len(scenes['Day']) + len(scenes['Night']) for scenes in self.base64_images.values())} images")
        else:
            print("Skipping image preloading - images will be loaded on demand")
            self.base64_images = {}
        
        print(f"Initialized TemporalRetrievalGPT with {len(self.scene_ids)} scenes: {self.scene_ids}")
    
    def _get_available_scenes(self) -> List[str]:
        """Get all available scene IDs from the features directory."""
        scenes = []
        for item in self.img_dir.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                # Check if both Day and Night folders exist
                day_folder = item / "Day"
                night_folder = item / "Night"
                if day_folder.exists() and night_folder.exists():
                    scenes.append(item.name)
        return sorted(scenes)
    
    def _extract_frame_number(self, image_path: str) -> int:
        """Extract frame number from image path (e.g., frame_0001.jpg -> 1)."""
        filename = Path(image_path).stem
        if filename.startswith('frame_'):
            return int(filename.split('_')[1])
        return 0
    
    def _load_image_as_base64(self, image_path: str) -> str:
        """Load image and convert to base64 string."""
        with open(image_path, "rb") as img_file:
            # Resize image to reduce API costs
            img = Image.open(img_file)
            img = img.resize((512, 512))  # Resize to 512x512
            buffer = BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    def _preload_all_images(self) -> Dict[str, Dict[str, Dict[int, str]]]:
        """
        Preload all images as base64 strings.
        
        Returns:
            Dict structure: {scene_id: {condition: {frame_num: base64_string}}}
        """
        base64_images = {}
        
        for scene_id in self.scene_ids:
            base64_images[scene_id] = {'Day': {}, 'Night': {}}
            
            for condition in ['Day', 'Night']:
                scene_dir = self.img_dir / scene_id / condition
                
                if scene_dir.exists():
                    # Get all frame files and sort them
                    frame_files = sorted(scene_dir.glob("frame_*.jpg"))
                    
                    for frame_file in frame_files:
                        frame_num = self._extract_frame_number(frame_file.name)
                        try:
                            base64_str = self._load_image_as_base64(str(frame_file))
                            base64_images[scene_id][condition][frame_num] = base64_str
                        except Exception as e:
                            print(f"Error loading {frame_file}: {e}")
                            continue
        
        return base64_images
    
    def _get_image_base64(self, scene_id: str, condition: str, frame_num: int) -> str:
        """
        Get base64 string for a specific image, loading on demand if not preloaded.
        
        Args:
            scene_id: Scene identifier
            condition: 'Day' or 'Night'
            frame_num: Frame number
            
        Returns:
            Base64 string of the image
        """
        if self.preload_images:
            # Use preloaded image
            return self.base64_images[scene_id][condition][frame_num]
        else:
            # Load image on demand
            scene_dir = self.img_dir / scene_id / condition
            frame_file = scene_dir / f"frame_{frame_num:04d}.jpg"
            
            if frame_file.exists():
                return self._load_image_as_base64(str(frame_file))
            else:
                raise FileNotFoundError(f"Frame {frame_file} not found")
    
    def _get_available_frames(self, scene_id: str, condition: str) -> List[int]:
        """
        Get list of available frame numbers for a scene and condition.
        
        Args:
            scene_id: Scene identifier
            condition: 'Day' or 'Night'
            
        Returns:
            List of available frame numbers
        """
        if self.preload_images:
            return sorted(self.base64_images[scene_id][condition].keys())
        else:
            scene_dir = self.img_dir / scene_id / condition
            if scene_dir.exists():
                frame_files = sorted(scene_dir.glob("frame_*.jpg"))
                return [self._extract_frame_number(f.name) for f in frame_files]
            return []
    
    def create_query_clip(self, scene_id: str, condition: str, start_frame: int, 
                         clip_len: int) -> List[str]:
        """
        Create a query clip from consecutive frames.
        
        Args:
            scene_id: Scene identifier
            condition: 'Day' or 'Night'
            start_frame: Starting frame number (0-indexed)
            clip_len: Number of consecutive frames
            
        Returns:
            List of base64 image strings
        """
        base64_images = []
        
        for i in range(start_frame, start_frame + clip_len):
            frame_num = i + 1  # Convert to 1-indexed frame number
            try:
                base64_str = self._get_image_base64(scene_id, condition, frame_num)
                base64_images.append(base64_str)
            except FileNotFoundError:
                print(f"Warning: Frame {frame_num} not found for {scene_id}/{condition}")
                continue
        
        return base64_images
    
    def create_database_frames(self, scene_id: str, condition: str) -> Tuple[List[str], List[int]]:
        """
        Create database frames from all available frames in the scene.
        
        Args:
            scene_id: Scene identifier
            condition: 'Day' or 'Night'
            
        Returns:
            Tuple of (base64_image_strings, frame_numbers)
        """
        # Get all available frame numbers
        available_frames = self._get_available_frames(scene_id, condition)
        
        base64_images = []
        frame_numbers = []
        
        for frame_num in available_frames:
            try:
                base64_str = self._get_image_base64(scene_id, condition, frame_num)
                base64_images.append(base64_str)
                frame_numbers.append(frame_num)
            except FileNotFoundError:
                print(f"Warning: Frame {frame_num} not found for {scene_id}/{condition}")
                continue
        
        return base64_images, frame_numbers
    
    def compute_temporal_localization_gpt(self, query_base64_images: List[str], 
                                        database_base64_images: List[str],
                                        database_frame_numbers: List[int]) -> Tuple[int, int]:
        """
        Use GPT to find the start and end frame positions of the query clip within the database.
        
        Args:
            query_base64_images: List of query base64 image strings
            database_base64_images: List of database base64 image strings
            database_frame_numbers: List of frame numbers corresponding to database images
            
        Returns:
            Tuple of (estimated_start_frame, estimated_end_frame)
        """
        # Prepare images for GPT
        query_images = []
        for base64_img in query_base64_images:
            query_images.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}
            })
        
        database_images = []
        for base64_img in database_base64_images:
            database_images.append({
                "type": "image_url", 
                "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}
            })
        
        # Build dynamic image position mapping
        query_count = len(query_base64_images)
        database_count = len(database_base64_images)
        
        # Create improved prompt with better clarity
        prompt = f"""You are given a query video clip and a complete video sequence from the same scene. Your task is to find the exact temporal position where the query clip appears in the complete video sequence.

IMPORTANT CONTEXT:
- The query clip shows {query_count} consecutive frames from a video sequence
- The complete video sequence shows ALL frames from the same scene in chronological order
- The query clip appears as a consecutive subsequence somewhere within the complete video sequence
- You need to find the exact start and end frame numbers where this subsequence appears

IMAGE STRUCTURE:
- Images 1-{query_count}: Query video clip (consecutive frames to find)
- Images {query_count+1}-{query_count+database_count}: Complete video sequence (all frames in chronological order)

TOTAL IMAGES: {query_count + database_count} images

TASK:
1. Look at the query clip (Images 1-{query_count}) to understand what sequence you're looking for
2. Search through the complete video sequence (Images {query_count+1}-{query_count+database_count}) to find where this exact sequence appears
3. The query sequence should appear as consecutive frames in the complete video sequence
4. Pay attention to camera movements, object positions, and scene changes to identify the matching sequence

FRAME NUMBERING:
- The complete video sequence frames are numbered from {min(database_frame_numbers)} to {max(database_frame_numbers)}
- You need to return the actual frame numbers from this range

RESPONSE FORMAT:
Respond with ONLY two numbers separated by a comma: "start_frame,end_frame"
- start_frame: The frame number where the query clip begins in the complete video sequence
- end_frame: The frame number where the query clip ends in the complete video sequence

Example: If the query clip appears at frames 15-19 in the complete sequence, respond: "15,19"
Valid frame range: {min(database_frame_numbers)} to {max(database_frame_numbers)}"""

        # Prepare messages with explicit position labels
        content = query_images + [{"type": "text", "text": f"QUERY CLIP (Images 1-{query_count}) - Find this sequence in the complete video:"}]
        content.extend(database_images)
        content.append({"type": "text", "text": f"COMPLETE VIDEO SEQUENCE (Images {query_count+1}-{query_count+database_count}) - Search for the query clip in this sequence:"})
        content.append({"type": "text", "text": prompt})
        
        messages = [{"role": "user", "content": content}]
        
        # Call GPT with retry logic
        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model="gpt-4.1",
                    messages=messages,
                    temperature=0,
                    max_tokens=20  # Just need two numbers
                )
                result_text = response.choices[0].message.content.strip()
                
                # debug
                print(f"GPT response: {result_text}")
                
                # Parse the result - expect "start_frame,end_frame"
                try:
                    # Remove any extra text and get just the numbers
                    result_text = result_text.replace("Start:", "").replace("End:", "").replace("Frame:", "").replace("frames", "").replace("frame", "").strip()
                    # Split by comma and convert to integers
                    start_frame, end_frame = [int(x.strip()) for x in result_text.split(',')]
                    
                    # Validate that frames are in valid range
                    min_frame = min(database_frame_numbers)
                    max_frame = max(database_frame_numbers)
                    
                    if min_frame <= start_frame <= max_frame and min_frame <= end_frame <= max_frame and start_frame <= end_frame:
                        print(f"GPT returned valid frame range: {start_frame}-{end_frame}")
                        return start_frame, end_frame
                    else:
                        print(f"GPT returned invalid frame range: {start_frame}-{end_frame}")
                        print(f"Valid range: {min_frame}-{max_frame}")
                        # Fallback: return middle range
                        mid_frame = (min_frame + max_frame) // 2
                        return mid_frame, mid_frame + len(query_base64_images) - 1
                        
                except ValueError:
                    print(f"GPT returned non-numeric result: {result_text}")
                    # Fallback: return middle range
                    min_frame = min(database_frame_numbers)
                    max_frame = max(database_frame_numbers)
                    mid_frame = (min_frame + max_frame) // 2
                    return mid_frame, mid_frame + len(query_base64_images) - 1
                    
            except Exception as e:
                print(f"GPT API error (attempt {attempt + 1}): {e}")
                if attempt < 2:
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    print("All GPT API attempts failed")
                    # Fallback: return middle range
                    min_frame = min(database_frame_numbers)
                    max_frame = max(database_frame_numbers)
                    mid_frame = (min_frame + max_frame) // 2
                    return mid_frame, mid_frame + len(query_base64_images) - 1
        
        # Final fallback
        min_frame = min(database_frame_numbers)
        max_frame = max(database_frame_numbers)
        mid_frame = (min_frame + max_frame) // 2
        return mid_frame, mid_frame + len(query_base64_images) - 1
    
    def compute_miou(self, estimated_start: int, estimated_end: int, 
                     true_start: int, true_end: int) -> float:
        """
        Compute mean Intersection over Union (mIoU) for temporal localization.
        
        Args:
            estimated_start: Estimated start frame
            estimated_end: Estimated end frame
            true_start: True start frame
            true_end: True end frame
            
        Returns:
            mIoU score (0.0 to 1.0)
        """
        # Calculate intersection
        intersection_start = max(estimated_start, true_start)
        intersection_end = min(estimated_end, true_end)
        intersection_length = max(0, intersection_end - intersection_start + 1)
        
        # Calculate union
        union_start = min(estimated_start, true_start)
        union_end = max(estimated_end, true_end)
        union_length = union_end - union_start + 1
        
        # Calculate mIoU
        if union_length == 0:
            return 0.0
        
        miou = intersection_length / union_length
        return miou
    
    def localize_temporal_clip(self, scene_id: str, 
                              query_condition: str,
                              database_condition: str,
                              query_start_frame: int, 
                              clip_len: int,
                              ) -> Tuple[Dict, int, int]:
        """
        Localize the temporal position of a query clip within the database frames.
        
        Returns:
            Tuple of (results_dict, true_start_frame, true_end_frame)
        """
        # Create query clip
        query_base64_images = self.create_query_clip(
            scene_id, query_condition, query_start_frame, clip_len
        )
        
        if len(query_base64_images) == 0:
            raise ValueError(f"No query images found for {scene_id}/{query_condition}")
        
        # Create database frames
        database_base64_images, database_frame_numbers = self.create_database_frames(
            scene_id, database_condition
        )
        
        if len(database_base64_images) == 0:
            raise ValueError(f"No database images found for {scene_id}/{database_condition}")
        
        # Use GPT to find temporal localization
        estimated_start, estimated_end = self.compute_temporal_localization_gpt(
            query_base64_images, database_base64_images, database_frame_numbers
        )
        
        # Calculate true start and end frames in database condition
        # Convert query start frame to database frame numbers
        query_frame_numbers = list(range(query_start_frame + 1, query_start_frame + clip_len + 1))
        
        # Find corresponding frames in database
        true_start_frame = query_frame_numbers[0] if query_frame_numbers else query_start_frame + 1
        true_end_frame = query_frame_numbers[-1] if query_frame_numbers else query_start_frame + clip_len
        
        # Calculate mIoU metric
        miou = self.compute_miou(estimated_start, estimated_end, true_start_frame, true_end_frame)
        
        # Calculate additional metrics for debugging
        start_error = abs(estimated_start - true_start_frame)
        end_error = abs(estimated_end - true_end_frame)
        
        results = {
            'estimated_start': estimated_start,
            'estimated_end': estimated_end,
            'true_start': true_start_frame,
            'true_end': true_end_frame,
            'start_error': start_error,
            'end_error': end_error,
            'miou': miou,
            'clip_length': clip_len
        }
        
        print(f"True range: {true_start_frame}-{true_end_frame}")
        print(f"Estimated range: {estimated_start}-{estimated_end}")
        print(f"Start error: {start_error}, End error: {end_error}")
        print(f"mIoU: {miou:.3f}")
        
        return results, true_start_frame, true_end_frame
    
    def _localize_single_iteration(self, iteration_data: Tuple[int, str, str, str, int, int]) -> Tuple[int, Dict, Tuple]:
        """
        Process a single iteration of temporal localization.
        This method is designed to be called in parallel.
        
        Args:
            iteration_data: Tuple of (iteration_idx, scene_id, query_condition, database_condition, query_start_frame, clip_len)
            
        Returns:
            Tuple of (iteration_idx, results_dict, sample_record_tuple)
        """
        iteration_idx, scene_id, query_condition, database_condition, query_start_frame, clip_len = iteration_data
        
        try:
            retrieval_results, true_start, true_end = self.localize_temporal_clip(
                scene_id, query_condition, database_condition, 
                query_start_frame, clip_len
            )
            
            sample_record = (clip_len, scene_id, query_start_frame, true_start, true_end)
            
            # Thread-safe printing
            with self._lock:
                print(f"Completed iteration {iteration_idx+1}")
                print(f"    Results for iteration {iteration_idx+1}: start_error={retrieval_results['start_error']}, end_error={retrieval_results['end_error']}, mIoU={retrieval_results['miou']:.3f}")
            
            return iteration_idx, retrieval_results, sample_record
            
        except Exception as e:
            # Thread-safe error reporting
            with self._lock:
                print(f"Error in iteration {iteration_idx+1}: {e}")
            
            # Return a default result for failed iterations
            default_result = {
                'estimated_start': 0,
                'estimated_end': clip_len - 1,
                'true_start': query_start_frame + 1,
                'true_end': query_start_frame + clip_len,
                'start_error': abs(0 - (query_start_frame + 1)),
                'end_error': abs((clip_len - 1) - (query_start_frame + clip_len)),
                'miou': 0.0,
                'clip_length': clip_len
            }
            sample_record = (clip_len, scene_id, query_start_frame, query_start_frame + 1, query_start_frame + clip_len)
            
            return iteration_idx, default_result, sample_record

    def evaluate_temporal_retrieval_parallel(self, 
                                           clip_len: int = 5, 
                                           query_condition: str = 'Day', 
                                           database_condition: str = 'Day',
                                           num_iterations: int = 100,
                                           sample_records: Optional[Dict] = None,
                                           max_workers: int = 5,
                                           ) -> Tuple[Dict, Dict]:
        """
        Evaluate the temporal retrieval system using GPT with parallel processing.
        
        Args:
            clip_len: Number of frames in query clip
            query_condition: Query condition (Day or Night)
            database_condition: Database condition (Day or Night)
            num_iterations: Number of iterations for evaluation
            sample_records: Optional pre-computed sample records for reproducibility
            max_workers: Maximum number of parallel workers
            
        Returns:
            Tuple of (results_dict, sample_records_dict)
        """
        results = {}
        has_samples = False
        
        if sample_records is None:
            sample_records = {}
            has_samples = False
        else:
            sample_records = sample_records.copy()
            has_samples = True
            assert len(sample_records) == num_iterations, f"Number of samples ({len(sample_records)}) in sample_records is not equal to num_iterations ({num_iterations})"
        
        # Prepare iteration data
        iteration_data_list = []
        
        if not has_samples:
            for i in range(num_iterations):
                query_scene_id = random.choice(self.scene_ids)
                
                # Get available frames for this scene
                available_frames = self._get_available_frames(query_scene_id, query_condition)
                max_start_frame = max(0, len(available_frames) - clip_len)
                query_start_frame = random.randint(0, max_start_frame)
                
                iteration_data_list.append((i, query_scene_id, query_condition, database_condition, query_start_frame, clip_len))
        else:
            for i in range(num_iterations):
                query_scene_id = sample_records[i][1]
                query_start_frame = sample_records[i][2]
                
                iteration_data_list.append((i, query_scene_id, query_condition, database_condition, query_start_frame, clip_len))
        
        # Execute iterations in parallel
        print(f"Starting parallel evaluation with {max_workers} workers...")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_iteration = {
                executor.submit(self._localize_single_iteration, data): data[0] 
                for data in iteration_data_list
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_iteration):
                iteration_idx = future_to_iteration[future]
                try:
                    iteration_idx, retrieval_results, sample_record = future.result()
                    results[iteration_idx] = retrieval_results
                    sample_records[iteration_idx] = sample_record
                except Exception as e:
                    print(f"Error processing iteration {iteration_idx+1}: {e}")
                    # Add default result for failed iteration
                    data = iteration_data_list[iteration_idx]
                    default_result = {
                        'estimated_start': 0,
                        'estimated_end': data[5] - 1,  # clip_len - 1
                        'true_start': data[4] + 1,     # query_start_frame + 1
                        'true_end': data[4] + data[5], # query_start_frame + clip_len
                        'start_error': abs(0 - (data[4] + 1)),
                        'end_error': abs((data[5] - 1) - (data[4] + data[5])),
                        'miou': 0.0,
                        'clip_length': data[5]
                    }
                    sample_record = (data[5], data[1], data[4], data[4] + 1, data[4] + data[5])
                    results[iteration_idx] = default_result
                    sample_records[iteration_idx] = sample_record
        
        print(f"Completed all {num_iterations} iterations in parallel")
        return results, sample_records

    def evaluate_temporal_retrieval(self, 
                                   clip_len: int = 5, 
                                   query_condition: str = 'Day', 
                                   database_condition: str = 'Day',
                                   num_iterations: int = 100,
                                   sample_records: Optional[Dict] = None,
                                   parallel: bool = False,
                                   max_workers: int = 10,
                                   ) -> Tuple[Dict, Dict]:
        """
        Evaluate the temporal retrieval system using GPT.
        
        Args:
            clip_len: Number of frames in query clip
            query_condition: Query condition (Day or Night)
            database_condition: Database condition (Day or Night)
            num_iterations: Number of iterations for evaluation
            sample_records: Optional pre-computed sample records for reproducibility
            parallel: Whether to use parallel processing
            max_workers: Maximum number of parallel workers (only used if parallel=True)
            
        Returns:
            Tuple of (results_dict, sample_records_dict)
        """
        if parallel:
            return self.evaluate_temporal_retrieval_parallel(
                clip_len=clip_len,
                query_condition=query_condition,
                database_condition=database_condition,
                num_iterations=num_iterations,
                sample_records=sample_records,
                max_workers=max_workers
            )
        else:
            # Original sequential implementation
            results = {}
            has_samples = False
            
            if sample_records is None:
                sample_records = {}
                has_samples = False
            else:
                sample_records = sample_records.copy()
                has_samples = True
                assert len(sample_records) == num_iterations, f"Number of samples ({len(sample_records)}) in sample_records is not equal to num_iterations ({num_iterations})"
                
            if not has_samples:
                for i in range(num_iterations):
                    query_scene_id = random.choice(self.scene_ids)
                    
                    # Get available frames for this scene
                    available_frames = self._get_available_frames(query_scene_id, query_condition)
                    max_start_frame = max(0, len(available_frames) - clip_len)
                    query_start_frame = random.randint(0, max_start_frame)
                    
                    retrieval_results, true_start, true_end = self.localize_temporal_clip(
                        query_scene_id, query_condition, database_condition, 
                        query_start_frame, clip_len
                    )
                    
                    sample_records[i] = (clip_len, query_scene_id, query_start_frame, true_start, true_end)
                    results[i] = retrieval_results
                    
                    print(f"Completed iteration {i+1}/{num_iterations}")
                    # print results for debugging
                    print(f"    Results for iteration {i+1}: start_error={retrieval_results['start_error']}, end_error={retrieval_results['end_error']}, mIoU={retrieval_results['miou']:.3f}")

            else:
                for i in range(num_iterations):
                    query_scene_id = sample_records[i][1]
                    query_start_frame = sample_records[i][2]
                    true_start = sample_records[i][3]
                    true_end = sample_records[i][4]
                    
                    retrieval_results, _, _ = self.localize_temporal_clip(
                        query_scene_id, query_condition, database_condition, 
                        query_start_frame, clip_len
                    )
                    
                    sample_records[i] = (clip_len, query_scene_id, query_start_frame, true_start, true_end)
                    results[i] = retrieval_results
                    
                    print(f"Completed iteration {i+1}/{num_iterations}")
                
            return results, sample_records


def main():
    """Main function for GPT-based temporal retrieval."""
    parser = argparse.ArgumentParser(description="GPT-based Temporal Retrieval for Frame Localization")
    parser.add_argument("--img_dir", type=str, required=True,
                       help="Directory containing image frames")
    parser.add_argument("--api_key", type=str, default=None,
                       help="OpenAI API key (default: OPENAI_API_KEY from the environment or evaluation/keys.env)")
    parser.add_argument("--query_condition", type=str, choices=['Day', 'Night'], required=True,
                       help="Query condition (Day or Night)")
    parser.add_argument("--database_condition", type=str, choices=['Day', 'Night'], required=True,
                       help="Database condition (Day or Night)")
    parser.add_argument("--clip_len", type=int, default=5,
                       help="Number of frames in query clip")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output dir for results (txt format)")
    parser.add_argument("--num_iterations", type=int, default=10,
                       help="Number of iterations for evaluation")
    parser.add_argument("--save_sample_records", action='store_true',
                       help="Save sample records to a json file")
    parser.add_argument("--load_sample_records", action='store_true',
                       help="Load sample records from a json file")
    parser.add_argument("--sample_record_dir", type=str, default=None,
                       help="Directory for recording sample scenes and frames for reproducibility")
    parser.add_argument("--no_preload", action='store_true',
                       help="Skip preloading images (load on demand for debugging)")
    parser.add_argument("--parallel", action='store_true',
                       help="Use parallel processing for GPT API calls")
    parser.add_argument("--max_workers", type=int, default=10,
                       help="Maximum number of parallel workers (only used with --parallel)")
    
    args = parser.parse_args()

    api_key = args.api_key or load_openai_api_key()
    if not api_key:
        parser.error("No OpenAI API key: pass --api_key, set OPENAI_API_KEY, or fill in evaluation/keys.env")
    
    # Initialize retrieval system
    retrieval = TemporalRetrievalGPT(args.img_dir, api_key, preload_images=not args.no_preload)
    
    sample_records = None
    if args.load_sample_records and os.path.isfile(args.sample_record_dir):
        print(f"Loading sample records from {args.sample_record_dir}")
        with open(args.sample_record_dir, 'r') as f:
            sample_records = json.load(f)
            sample_records = {int(k): v for k, v in sample_records.items()}
    
    print(f"Running GPT-based temporal evaluation {'in parallel' if args.parallel else 'sequentially'}...")
    results, sample_records = retrieval.evaluate_temporal_retrieval(
        clip_len=args.clip_len,
        query_condition=args.query_condition,
        database_condition=args.database_condition,
        num_iterations=args.num_iterations,
        sample_records=sample_records,
        parallel=args.parallel,
        max_workers=args.max_workers,
    )
    
    if args.save_sample_records:
        print(f"Saving sample records to {args.sample_record_dir}")
        with open(args.sample_record_dir, 'w') as f:
            json.dump(sample_records, f)
    
    # Calculate metrics over all iterations
    start_errors = [results[i]['start_error'] for i in range(len(sample_records))]
    end_errors = [results[i]['end_error'] for i in range(len(sample_records))]
    miou_scores = [results[i]['miou'] for i in range(len(sample_records))]
    
    # Average metrics over all iterations
    mean_start_error = np.mean(start_errors)
    mean_end_error = np.mean(end_errors)
    mean_miou = np.mean(miou_scores)
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    parallel_suffix = "_parallel" if args.parallel else ""
    file_name = f"GPT_Temporal_{args.query_condition}_{args.database_condition}_Clip{args.clip_len}{parallel_suffix}.txt"
    file_path = os.path.join(args.output_dir, file_name)
    
    with open(file_path, 'w') as f:
        f.write("GPT-based Temporal Retrieval Results\n")
        f.write("=" * 40 + "\n")
        f.write(f"Query Condition: {args.query_condition}\n")
        f.write(f"Database Condition: {args.database_condition}\n")
        f.write(f"Clip Length: {args.clip_len}\n")
        f.write(f"Number of Iterations: {args.num_iterations}\n")
        f.write(f"Preload Images: {not args.no_preload}\n")
        f.write(f"Parallel Processing: {args.parallel}\n")
        if args.parallel:
            f.write(f"Max Workers: {args.max_workers}\n")
        f.write("=" * 40 + "\n")
        f.write(f"Mean Start Frame Error: {mean_start_error:.3f}\n")
        f.write(f"Mean End Frame Error: {mean_end_error:.3f}\n")
        f.write(f"Mean mIoU: {mean_miou:.3f}\n")
    
    print(f"Results saved to {file_path}")
    print(f"Mean Start Frame Error: {mean_start_error:.3f}")
    print(f"Mean End Frame Error: {mean_end_error:.3f}")
    print(f"Mean mIoU: {mean_miou:.3f}")


if __name__ == "__main__":
    main()
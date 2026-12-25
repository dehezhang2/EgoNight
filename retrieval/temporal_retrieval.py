#!/usr/bin/env python3
"""
Spatial Retrieval System for Room Retrieval using DINOv2 Features

This module implements room retrieval where:
- Query: N consecutive frames from one room (Day or Night)
- Database: M rooms with video clips from different illumination condition
- Goal: Find the same room by calculating DINOv2 feature similarity
- Challenge: Configurable frame difference between query and database clips
"""

import argparse
import os
import random
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import json

import numpy as np

# set random seed
random.seed(42)


class TemporalRetrieval:
    """Temporal retrieval system for room matching across illumination conditions."""
    
    def __init__(self, features_dir: str):
        """
        Initialize the spatial retrieval system.
        
        Args:
            features_dir: Directory containing DINOv2 features
        """
        self.features_dir = Path(features_dir)
        self.scene_ids = self._get_available_scenes()
        self.features_cache = {}
        self.names_cache = {}
        
        # load features
        self.features = {'Day': {}, 'Night': {}}
        for scene_id in self.scene_ids:
            # print(f"Loading features for {scene_id}")
            self.features['Day'][scene_id] = np.load(self.features_dir / scene_id / "Day" / "features.npy")
            self.features['Night'][scene_id] = np.load(self.features_dir / scene_id / "Night" / "features.npy")
        
        print(f"Initialized SpatialRetrieval with {len(self.scene_ids)} scenes: {self.scene_ids}")
    
    def _get_available_scenes(self) -> List[str]:
        """Get all available scene IDs from the features directory."""
        scenes = []
        for item in self.features_dir.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                # Check if both Day and Night features exist
                day_features = item / "Day" / "features.npy"
                night_features = item / "Night" / "features.npy"
                if day_features.exists() and night_features.exists():
                    scenes.append(item.name)
        return sorted(scenes)
    
    def _extract_frame_number(self, image_path: str) -> int:
        """Extract frame number from image path (e.g., frame_0001.jpg -> 1)."""
        filename = Path(image_path).stem
        if filename.startswith('frame_'):
            return int(filename.split('_')[1])
        return 0
    
    def create_query_clip(self, scene_id: str, condition: str, start_frame: int, 
                         clip_len: int) -> np.ndarray:
        """
        Create a query clip from consecutive frames.
        
        Args:
            scene_id: Scene identifier
            condition: 'Day' or 'Night'
            start_frame: Starting frame number (1-indexed)
            clip_len: Number of consecutive frames
            
        Returns:
            Tuple of (features_array, image_paths)
        """
        features = self.features[condition][scene_id]
        return features[start_frame:start_frame+clip_len]
        
    def create_database_clip(self, scene_id: str, condition: str, clip_len: int) -> np.ndarray:
        """
        Create a database clip with configurable frame shift.
        
        Args:
            scene_id: Scene identifier
            condition: 'Day' or 'Night'
            clip_len: Number of consecutive frames
            
        Returns:
            features_array
        """
        # randomly select start frame
        assert len(self.features[condition][scene_id]) > clip_len, f" len(self.features[condition][scene_id]) {len(self.features[condition][scene_id])} < 2 * clip_len {2 * clip_len}"
        start_frame = random.randint(clip_len-1, len(self.features[condition][scene_id]) - clip_len)
        return self.features[condition][scene_id][start_frame:(start_frame+clip_len)]
        
    
    def compute_clip_similarity_detailed(self, query_features: np.ndarray,
                                       db_features: np.ndarray, method: str) -> float:
        """
        Compute detailed similarity metrics between two video clips.
        
        Args:
            query_features: Query clip features [N, D]
            db_features: Database clip features [M, D]
            
        Returns:
            Dictionary with different similarity metrics
        """
        # Method 1: Average pooling + cosine similarity (main method)
        if method == 'avg_pooling':
            query_avg = np.mean(query_features, axis=0)
            
            db_avg = np.mean(db_features, axis=0)
            # normalize
            query_avg = query_avg / np.linalg.norm(query_avg)
            db_avg = db_avg / np.linalg.norm(db_avg)
            similarity = np.dot(query_avg, db_avg)
            return float(similarity)
        elif method == 'max_pairwise':
            query_avg = np.max(query_features, axis=0)
            db_avg = np.max(db_features, axis=0)
            # normalize
            query_avg = query_avg / np.linalg.norm(query_avg)
            db_avg = db_avg / np.linalg.norm(db_avg)
            similarity = np.dot(query_avg, db_avg)
            return float(similarity)
        elif method == 'best_match':
            ## normalize each frame feature
            query_features = query_features / np.linalg.norm(query_features, axis=1, keepdims=True)
            db_features = db_features / np.linalg.norm(db_features, axis=1, keepdims=True)
            # compute pairwise similarity
            pairwise_sim = np.dot(query_features, db_features.T)
            # find the best match
            best_match_idx = np.unravel_index(np.argmax(pairwise_sim), pairwise_sim.shape)
            return float(pairwise_sim[best_match_idx])
        else:
            raise ValueError(f"Invalid method: {method}")
    
    def retrieve_room(self, 
                        query_features: np.ndarray,
                        database_features: List[np.ndarray],
                        target_scene_idx: int,
                        top_k_list: List[int] = [1, 3, 5],
                        similarity_method: str = 'avg_pooling') -> Dict:
        """
        Retrieve the most similar room from the database.
        
        Args:
            query_features: Query features
            database_features: Database features
            target_scene_idx: Target scene index
            top_k_list: Top k list
            similarity_method: Similarity method
            
        Returns:
            List of retrieval results sorted by similarity
        """
        
        # compute similarity
        results = {}
        # Search through all scenes in the database
        sim_scores = []
        for db_scene_features in database_features:
            # Compute similarity

            similarity = self.compute_clip_similarity_detailed(query_features, db_scene_features, similarity_method)
            sim_scores.append(similarity)

        # sort database scene indices by similarity, in descending order
        top_k_indices = np.argsort(sim_scores)[::-1]
        # print("top_k_indices: ", top_k_indices)

        # get the top k results
        for k in top_k_list:
            # check whether the tok k indexs contain the query scene idx
            results[k] = target_scene_idx in top_k_indices[:k]
            
        return results
    
    def sample_database_scene(self, query_scene_id: str, num_database_scenes: int) -> List[str]:
        """
        Sample a database scene for retrieval.
        """
        # sample num_database_scenes-1 candidates from all scenes, no repetition
        
        candidate_scene_ids = [scene_id for scene_id in self.scene_ids if scene_id != query_scene_id]
        # print("len of candidate scene ids: ", len(candidate_scene_ids))
        candidate_scene_ids = random.sample(candidate_scene_ids, num_database_scenes)
        
        return candidate_scene_ids
        
        
    
    def evaluate_retrieval(self, 
                          clip_len: int = 5, 
                          query_condition: str = 'Day', 
                          database_condition: str = 'Day',
                          frame_shift_range: Tuple[int, int] = (0, 10),
                          num_database_scenes: int = 10,
                          similarity_method: str = 'avg_pooling', 
                          top_k_list: List[int] = [1, 3, 5]) -> Dict:
        """
        Evaluate the retrieval system with multiple queries and frame shifts.
        
        Args:
            num_queries: Number of random queries to test
            frame_shift_range: Range of frame shifts to test (min, max)
            clip_len: Number of frames in each query clip
            query_condition: Query condition ('Day' or 'Night')
            
        Returns:
            Evaluation results dictionary
        """
        results = {}
        
        for frame_shift in range(frame_shift_range[0], frame_shift_range[1]):
            # print(f"\nEvaluating with frame shift: {frame_shift}")
            results[frame_shift] = {}
             
            # each scene will be used as query scene once
            for query_scene_id in self.scene_ids:
                
                query_start_frame = random.randint(0, len(self.features[query_condition][query_scene_id]) - clip_len)
                # get query features
                query_features = self.create_query_clip(
                    query_scene_id, query_condition, query_start_frame, clip_len
                )
                
                # get database video clip features of target scene
                target_start_frame = None
                target_features = None
                if query_start_frame+frame_shift+clip_len >= len(self.features[database_condition][query_scene_id]):
                    assert query_start_frame - frame_shift >= 0, "Query start frame is smaller than frame shift"
                    target_features = self.create_query_clip(
                        query_scene_id, database_condition, query_start_frame - frame_shift, clip_len
                    )
                    target_start_frame = query_start_frame - frame_shift
                else:
                    target_features = self.create_query_clip(
                        query_scene_id, database_condition, query_start_frame + frame_shift, clip_len
                            )
                    target_start_frame = query_start_frame + frame_shift
                assert target_features is not None, "Target features is None"
                assert target_start_frame is not None, "Target start frame is None"
            
                query_related_start_frame = min(query_start_frame, target_start_frame)
                query_related_end_frame = max(query_start_frame + clip_len, target_start_frame + clip_len)
            
                # select candidate start frames to make sure the corresponding video clip does not overlap with the query and the ground truth video clip
                candidate_start_frames = []
                for start_frame in range(0, len(self.features[database_condition][query_scene_id]) - clip_len):
                    is_clip_valid = start_frame + frame_shift <= len(self.features[database_condition][query_scene_id])
                    is_non_overlap = start_frame >= query_related_end_frame or start_frame + clip_len <= query_related_start_frame
                    if is_clip_valid and is_non_overlap:
                        candidate_start_frames.append(start_frame)
                        
                # sample num_database_scenes-1 candidate start frames
                candidate_start_frames = random.sample(candidate_start_frames, num_database_scenes-1)
                # get features of candidate start frames
                candidate_features = []
                for start_frame in candidate_start_frames:
                    candidate_features.append(self.create_query_clip(
                        query_scene_id, database_condition, start_frame, clip_len
                    ))
                candidate_features = [target_features] + candidate_features
                target_scene_idx = 0

                # Perform retrieval
                retrieval_results = self.retrieve_room(
                    query_features,
                    candidate_features,
                    target_scene_idx,
                    top_k_list,
                    similarity_method
                )
                
                # accumulate results over top k list
                for k in top_k_list:
                    if k in results[frame_shift]:
                        results[frame_shift][k].append(retrieval_results[k])
                    else:
                        results[frame_shift][k] = [retrieval_results[k]]

            
        return results


def main():
    """Main function for spatial retrieval."""
    parser = argparse.ArgumentParser(description="Spatial Retrieval for Room Matching")
    parser.add_argument("--features_dir", type=str, required=True,
                       help="Directory containing DINOv2 features")
    parser.add_argument("--query_condition", type=str, choices=['Day', 'Night'], required=True,
                       help="Query condition (Day or Night)")
    parser.add_argument("--database_condition", type=str, choices=['Day', 'Night'], required=True,
                       help="Database condition (Day or Night)")
    parser.add_argument("--frame_shift_range", type=int, nargs=2, default=(0, 10),
                       help="Frame shift range for evaluation")
    parser.add_argument("--clip_len", type=int, default=5,
                       help="Number of frames in query clip")
    parser.add_argument("--num_database_scenes", type=int, default=10,
                       help="Number of database scenes for evaluation")
    parser.add_argument("--similarity_method", type=str, default='avg_pooling',
                       choices=['avg_pooling', 'max_pairwise', 'best_match'],
                       help="Similarity computation method")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output dir for results (txt format)")
    
    args = parser.parse_args()
    
    # Initialize retrieval system
    retrieval = TemporalRetrieval(args.features_dir)
    
    print("Running evaluation...")
    top_k_list = [1, 3, 5]
    results = retrieval.evaluate_retrieval(
        clip_len=args.clip_len,
        query_condition=args.query_condition,
        database_condition=args.database_condition,
        frame_shift_range=args.frame_shift_range,
        num_database_scenes=args.num_database_scenes,
        similarity_method=args.similarity_method,
        top_k_list=[1, 3, 5]
    )
    
    # calculate R@1, R@3, R@5 over all frame shifts and save to a txt file
    # print("results: ", results)
    R = {}
    for k in top_k_list:
        R[f"R@{k}"] = {}
        for frame_shift in results.keys():
            R[f"R@{k}"][f"{frame_shift}"] = np.mean(results[frame_shift][k])
    
    # save to a txt file with the following format:
    # arguments:
    # features_dir: ...
    # query_condition: ...
    # database_condition: ...
    # frame_shift_range: ...
    # clip_len: ...
    # frame_shift: ...
    # similarity_method: ...
    # top_k_list: ...
    #           R@1    R@3    R@5
    # 0: 0.5    0.5    0.7    0.9
    # 1: 0.6    0.7    0.8    0.9
    # 2: 0.7    0.8    0.9    0.95
    # 3: 0.8    0.9    0.95   0.98
    # 4: 0.9    0.95   0.98   0.99
    # 5: 0.95   0.98   0.99   1.0
    # 6: 0.98   0.99   1.0    1.0
    # 7: 0.99   1.0    1.0    1.0
    # 8: 1.0    1.0    1.0    1.0
    # rows are frame shifts, columns are R@1, R@3, R@5
    
    # make output dir if not exists
    os.makedirs(args.output_dir, exist_ok=True)
    file_name = f"{args.query_condition}_{args.database_condition}_Range{args.frame_shift_range[0]}-{args.frame_shift_range[1]}_Clip{args.clip_len}_{args.similarity_method}.txt"
    
    with open(os.path.join(args.output_dir, file_name), 'w') as f:
        # Write arguments with new lines for each
        f.write("Arguments:\n")
        f.write(f"  features_dir: {args.features_dir}\n")
        f.write(f"  query_condition: {args.query_condition}\n")
        f.write(f"  database_condition: {args.database_condition}\n")
        f.write(f"  frame_shift_range: {args.frame_shift_range}\n")
        f.write(f"  clip_len: {args.clip_len}\n")
        f.write(f"  num_database_scenes: {args.num_database_scenes}\n")
        f.write(f"  similarity_method: {args.similarity_method}\n")
        f.write(f"  output_dir: {args.output_dir}\n")
        f.write("-" * 50 + "\n")
        
        # Write header with spaces
        f.write("Frame_Shift")
        for k in top_k_list:
            f.write(f"    R@{k}")
        f.write("\n")
        
        # Write results for each frame shift with spaces
        for frame_shift in sorted(results.keys()):
            f.write(f"{frame_shift:10d}")
            for k in top_k_list:
                f.write(f"    {R[f'R@{k}'][f'{frame_shift}']:.2f}")
            f.write("\n")
        
        # Write average row
        f.write("Average   ")
        for k in top_k_list:
            avg_score = np.mean([R[f'R@{k}'][f'{frame_shift}'] for frame_shift in results.keys()])
            f.write(f"    {avg_score:.2f}")
        f.write("\n")



if __name__ == "__main__":
    main()

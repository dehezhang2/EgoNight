#!/usr/bin/env python3
"""
Perception Encoder Feature Extraction Script

This script extracts features from images using Meta's Perception Encoder models,
similar to the DINOv2 extraction but using PE models instead.
"""

import argparse
import os
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

# Import perception encoder modules
import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms


# --------------------------
# Dataset
# --------------------------
class ImagePaths(Dataset):
    def __init__(self, img_folder, preprocess):
        file_names = os.listdir(img_folder)
        file_names.sort()
        img_paths = [os.path.join(img_folder, file_name) for file_name in file_names]
        
        self.paths = img_paths
        self.preprocess = preprocess

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        img = Image.open(p).convert("RGB")
        # Use the preprocess for resize/crop/normalize to the right size for the model
        processed_img = self.preprocess(img)
        return processed_img, str(p)


def generate_features(data_loader, model, device, dtype, use_autocast):
    """Generate features using perception encoder model."""
    all_feats = []
    all_names = []

    for img_batch, names in data_loader:
        img_batch = img_batch.to(device, dtype=dtype, non_blocking=True)
        
        with torch.autocast(device_type="cuda", dtype=torch.float16) if use_autocast else torch.no_grad():
            # Extract image features only (no text needed for feature extraction)
            image_features, _, _ = model(img_batch, None)
            # L2-normalize features (common for retrieval/classification on cosine similarity)
            image_features = torch.nn.functional.normalize(image_features, dim=1)

        all_feats.append(image_features.detach().cpu().numpy())
        all_names.extend(names)
        
    # concat all_feats
    all_feats = np.concatenate(all_feats, axis=0)
    print(f"all_feats shape: {all_feats.shape}")
        
    return all_feats, all_names


# --------------------------
# Main
# --------------------------
def main():
    parser = argparse.ArgumentParser(description="Batch Perception Encoder feature extraction")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory of images")
    parser.add_argument("--out_dir", type=str, required=True, help="Where to save features")
    parser.add_argument("--model_config", type=str, default="PE-Core-L14-336",
                        choices=[
                            "PE-Core-G14-448",
                            "PE-Core-L14-336", 
                            "PE-Core-B16-224",
                            "PE-Core-S16-384",
                            "PE-Core-T16-384"
                        ],
                        help="Perception Encoder model configuration")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--fp16", action="store_true", help="Use mixed precision on GPU")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    use_autocast = args.fp16 and args.device.startswith("cuda")
    dtype = torch.float16 if args.fp16 and args.device.startswith("cuda") else torch.float32
    torch.set_grad_enabled(False)

    print(f"Device: {args.device} | mixed precision: {use_autocast} | batches: {args.batch_size}")
    
    # Load model and preprocess
    print(f"Loading model: {args.model_config}")
    model = pe.CLIP.from_config(args.model_config, pretrained=True)
    model = model.to(args.device)
    model.eval()
    
    # Get preprocessing transforms
    preprocess = transforms.get_image_transform(model.image_size)
    
    data_dir = args.data_dir
    scene_ids = [
        d for d in os.listdir(data_dir)
        if not d.startswith(".") and os.path.isdir(os.path.join(data_dir, d))
    ]
    
    for scene_id in scene_ids:
        out_dir = Path(args.out_dir) / scene_id
        out_dir.mkdir(parents=True, exist_ok=True)
        
        # Collect image paths
        src = os.path.join(data_dir, scene_id)
        img_folders_day = os.path.join(src, "Day")
        img_folders_night = os.path.join(src, "Night")

        ds_day = ImagePaths(img_folders_day, preprocess)
        dl_day = DataLoader(ds_day, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(args.device.startswith("cuda")))
        ds_night = ImagePaths(img_folders_night, preprocess)
        dl_night = DataLoader(ds_night, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(args.device.startswith("cuda")))

        all_feats_day, all_names_day = generate_features(dl_day, model, args.device, dtype, use_autocast)
        all_feats_night, all_names_night = generate_features(dl_night, model, args.device, dtype, use_autocast)
        
        # Save Day features
        out_day_dir = out_dir / "Day"
        out_day_dir.mkdir(parents=True, exist_ok=True)
        feats_day_path = out_day_dir / "features.npy"
        names_day_path = out_day_dir / "names.txt"
        np.save(feats_day_path, all_feats_day)
        with open(names_day_path, "w", encoding="utf-8") as f:
            for n in all_names_day:
                f.write(f"{n}\n")
        
        # Save Night features
        out_night_dir = out_dir / "Night"
        out_night_dir.mkdir(parents=True, exist_ok=True)
        feats_night_path = out_night_dir / "features.npy"
        names_night_path = out_night_dir / "names.txt"
        np.save(feats_night_path, all_feats_night)
        with open(names_night_path, "w", encoding="utf-8") as f:
            for n in all_names_night:
                f.write(f"{n}\n")

        print(f"Saved features: {feats_day_path}  (shape={all_feats_day.shape})")
        print(f"Saved features: {feats_night_path}  (shape={all_feats_night.shape})")
        print(f"Saved index -> file mapping: {names_day_path}")
        print(f"Saved index -> file mapping: {names_night_path}")


if __name__ == "__main__":
    main()

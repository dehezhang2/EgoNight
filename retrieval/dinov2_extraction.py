#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModel


# --------------------------
# Dataset
# --------------------------
class ImagePaths(Dataset):
    def __init__(self, img_folder, image_processor):
        file_names = os.listdir(img_folder)
        file_names.sort()
        img_paths = [os.path.join(img_folder, file_name) for file_name in file_names]
        
        self.paths = img_paths
        self.ip = image_processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        img = Image.open(p).convert("RGB")
        # Use the processor for resize/crop/normalize to the right size for the model
        enc = self.ip(images=img, return_tensors="pt")
        # enc["pixel_values"]: [1, 3, H, W] -> squeeze batch dim
        return enc["pixel_values"].squeeze(0), str(p)
    
def generate_features(data_loader, model, device, dtype, use_autocast):
    all_feats = []
    all_names = []

    for pix_batch, names in data_loader:
        pix_batch = pix_batch.to(device, dtype=dtype, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16) if use_autocast else torch.no_grad():
            out = model(pix_batch)
            # `pooler_output` is the CLS global embedding: shape [B, hidden_dim]
            feats = out.pooler_output  # (B, D)
            # Optionally L2-normalize (common for retrieval/classification on cosine similarity)
            feats = torch.nn.functional.normalize(feats, dim=1)

        all_feats.append(feats.detach().cpu().numpy())
        all_names.extend(names)
        
    # concat all_feats
    all_feats = np.concatenate(all_feats, axis=0)
    print(f"all_feats shape: {all_feats.shape}")
        
    return all_feats, all_names

# --------------------------
# Main
# --------------------------
def main():
    parser = argparse.ArgumentParser(description="Batch DINOv2 feature extraction")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory of images OR a text file with one image path per line")
    parser.add_argument("--out_dir", type=str, required=True, help="Where to save features")
    parser.add_argument("--model", type=str, default="facebook/dinov2-large",
                        choices=[
                            "facebook/dinov2-small",
                            "facebook/dinov2-base",
                            "facebook/dinov2-large",
                            "facebook/dinov2-giant"
                        ],
                        help="DINOv2 backbone")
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
    
    # Load processor + model
    print(f"Loading model: {args.model}")
    ip = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model)
    model.eval().to(args.device)
    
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

        ds_day = ImagePaths(img_folders_day, ip)
        dl_day = DataLoader(ds_day, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(args.device.startswith("cuda")))
        ds_night = ImagePaths(img_folders_night, ip)
        dl_night = DataLoader(ds_night, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(args.device.startswith("cuda")))

        all_feats_day, all_names_day = generate_features(dl_day, model, args.device, dtype, use_autocast)
        all_feats_night, all_names_night = generate_features(dl_night, model, args.device, dtype, use_autocast)
        
        

        out_day_dir = out_dir / "Day"
        # create the directory if it doesn't exist
        out_day_dir.mkdir(parents=True, exist_ok=True)
        feats_day_path = out_day_dir / "features.npy"
        names_day_path = out_day_dir / "names.txt"
        np.save(feats_day_path , all_feats_day)
        with open(names_day_path, "w", encoding="utf-8") as f:
            for n in all_names_day:
                f.write(f"{n}\n")
        
        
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

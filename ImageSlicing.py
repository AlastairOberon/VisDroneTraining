import os
import cv2
import numpy as np
from pathlib import Path

root_dir = "/mnt/data/techmindz/TechMindz_Files/TM_AI_Env/Test_CSV/datasets/banuprasadb/visdrone-dataset/versions/1/VisDrone_Dataset/"
output_dir = "/mnt/data/techmindz/TechMindz_Files/TM_AI_Env/Test_CSV/datasets/banuprasadb/visdrone-dataset/versions/1/VisDrone_Sliced/"
SLICE_SIZE = 640
OVERLAP = 0.2

def slice_subset(subset_name):
    img_in = Path(root_dir) / subset_name / "images"
    lab_in = Path(root_dir) / subset_name / "labels"
    
    img_out = Path(output_dir) / subset_name / "images"
    lab_out = Path(output_dir) / subset_name / "labels"
    
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lab_out, exist_ok=True)
    
    stride = int(SLICE_SIZE * (1 - OVERLAP))
    
    images = list(img_in.glob("*.jpg"))
    print(f"Slicing {subset_name} ({len(images)} images)...")

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None: continue
        h, w = img.shape[:2]
        
        txt_path = lab_in / f"{img_path.stem}.txt"
        if not txt_path.exists(): continue
        
        try:
            labels = np.loadtxt(txt_path).reshape(-1, 5)
        except: continue 

        for y in range(0, h, stride):
            for x in range(0, w, stride):
                y_start, x_start = y, x
                y_end, x_end = y + SLICE_SIZE, x + SLICE_SIZE
                
                if y_end > h: 
                    y_start = max(0, h - SLICE_SIZE)
                    y_end = h
                if x_end > w: 
                    x_start = max(0, w - SLICE_SIZE)
                    x_end = w
                
                tile_labels = []
                for cls, cx, cy, cw, ch in labels:
                    abs_cx, abs_cy = cx * w, cy * h
                    abs_cw, abs_ch = cw * w, ch * h
                    
                    if x_start <= abs_cx < x_end and y_start <= abs_cy < y_end:
                        rel_cx = (abs_cx - x_start) / SLICE_SIZE
                        rel_cy = (abs_cy - y_start) / SLICE_SIZE
                        rel_cw = abs_cw / SLICE_SIZE
                        rel_ch = abs_ch / SLICE_SIZE
                        
                        tile_labels.append(f"{int(cls)} {rel_cx:.6f} {rel_cy:.6f} {rel_cw:.6f} {rel_ch:.6f}")
                
                if tile_labels:
                    tile = img[y_start:y_end, x_start:x_end]
                    
                    if tile.shape[0] < SLICE_SIZE or tile.shape[1] < SLICE_SIZE:
                        padded_tile = np.zeros((SLICE_SIZE, SLICE_SIZE, 3), dtype=np.uint8)
                        padded_tile[:tile.shape[0], :tile.shape[1]] = tile
                        tile = padded_tile

                    tile_name = f"{img_path.stem}_{y_start}_{x_start}"
                    cv2.imwrite(str(img_out / f"{tile_name}.jpg"), tile)
                    with open(lab_out / f"{tile_name}.txt", "w") as f:
                        f.write("\n".join(tile_labels))

slice_subset("VisDrone2019-DET-train")
slice_subset("VisDrone2019-DET-val")
print("Data slicing complete!")

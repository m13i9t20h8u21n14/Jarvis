import os
import shutil
import sys
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config_manager import get_dataset_root

DATASET_ROOT = Path(get_dataset_root())

DATASETS = {
    'new_potholes': {'offset': 0},         # 0
    'doors': {'offset': 1},                # 1, 2, 3
    'side_walk_roboflow': {'offset': 4},   # 4
    'traffic_light': {'offset': 5}         # 5, 6, 7
}

MASTER_CLASSES = [
    'pothole',             # 0
    'door_0',              # 1
    'door_1',              # 2
    'door_2',              # 3
    'sidewalk',            # 4
    'traffic_light_green', # 5
    'traffic_light_red',   # 6
    'traffic_light_yellow' # 7
]

MASTER_DIR = str(DATASET_ROOT / 'master_dataset')
SPLITS = ['train', 'valid', 'test']

def setup_master_dirs():
    if os.path.exists(MASTER_DIR):
        print(f"Removing old {MASTER_DIR}...")
        shutil.rmtree(MASTER_DIR)
    os.makedirs(MASTER_DIR)
    for split in SPLITS:
        os.makedirs(os.path.join(MASTER_DIR, split, 'images'))
        os.makedirs(os.path.join(MASTER_DIR, split, 'labels'))

def process_dataset(ds_name, ds_info):
    offset = ds_info['offset']
    print(f"Processing {ds_name} with offset {offset}...")
    
    ds_root = DATASET_ROOT / ds_name
    for split in SPLITS:
        images_dir = os.path.join(ds_root, split, 'images')
        labels_dir = os.path.join(ds_root, split, 'labels')
        
        # Check if valid split is named 'val' instead of 'valid'
        if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
            if split == 'valid':
                images_dir = os.path.join(ds_root, 'val', 'images')
                labels_dir = os.path.join(ds_root, 'val', 'labels')
                
        if not os.path.exists(images_dir):
            print(f"  Split '{split}' not found in {ds_name}, skipping.")
            continue
            
        print(f"  Merging '{split}'...")
                
        for img_file in os.listdir(images_dir):
            if img_file.startswith('.'):
                continue
                
            basename = os.path.splitext(img_file)[0]
            label_file = basename + '.txt'
            
            src_img = os.path.join(images_dir, img_file)
            src_lbl = os.path.join(labels_dir, label_file)
            
            new_img_name = f"{ds_name}_{img_file}"
            new_lbl_name = f"{ds_name}_{label_file}"
            
            dst_img = os.path.join(MASTER_DIR, split, 'images', new_img_name)
            dst_lbl = os.path.join(MASTER_DIR, split, 'labels', new_lbl_name)
            
            # Copy image
            if os.path.exists(src_img):
                shutil.copy2(src_img, dst_img)
            
            # Process label
            if os.path.exists(src_lbl):
                with open(src_lbl, 'r') as f:
                    lines = f.readlines()
                
                with open(dst_lbl, 'w') as f:
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) > 0:
                            try:
                                # Remap class id
                                old_id = int(parts[0])
                                new_id = old_id + offset
                                parts[0] = str(new_id)
                                f.write(" ".join(parts) + "\n")
                            except ValueError:
                                pass

def create_yaml():
    yaml_data = {
        'train': 'train/images',
        'val': 'valid/images',
        'test': 'test/images',
        'nc': len(MASTER_CLASSES),
        'names': MASTER_CLASSES
    }
    with open(os.path.join(MASTER_DIR, 'master_data.yaml'), 'w') as f:
        yaml.dump(yaml_data, f, sort_keys=False)
    print("\nGenerated master_data.yaml successfully!")

if __name__ == '__main__':
    setup_master_dirs()
    for ds_name, ds_info in DATASETS.items():
        if (DATASET_ROOT / ds_name).exists():
            process_dataset(ds_name, ds_info)
        else:
            print(f"Warning: Dataset folder '{DATASET_ROOT / ds_name}' not found!")
    create_yaml()
    print("Done! Your master_dataset is ready for YOLO training.")

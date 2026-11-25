import os
import sys
import xml.etree.ElementTree as ET
import json
import shutil
import random
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config_manager import get_dataset_root

DATASET_ROOT = Path(get_dataset_root())

def convert_voc_bbox(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return (x * dw, y * dh, w * dw, h * dh)

def convert_coco_bbox(size, bbox):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x_center = bbox[0] + bbox[2] / 2.0
    y_center = bbox[1] + bbox[3] / 2.0
    w = bbox[2]
    h = bbox[3]
    return (x_center * dw, y_center * dh, w * dw, h * dh)

def prep_combined_dataset():
    print("Preparing mega dataset (Potholes, Stairs, Footpaths, Sidewalk Cracks)...")
    dataset_records = []
    
    # ---------------- 1. Potholes (VOC) ----------------
    print("Processing Potholes...")
    p_img_dir = str(DATASET_ROOT / "images")
    p_ann_dir = str(DATASET_ROOT / "annotations")
    if os.path.exists(p_ann_dir) and os.path.exists(p_img_dir):
        for xml_file in os.listdir(p_ann_dir):
            if not xml_file.endswith('.xml'): continue
            xml_path = os.path.join(p_ann_dir, xml_file)
            try:
                root = ET.parse(xml_path).getroot()
                img_name = root.find('filename').text
                img_path = os.path.join(p_img_dir, img_name)
                if not os.path.exists(img_path): continue
                
                size = root.find('size')
                w, h = int(size.find('width').text), int(size.find('height').text)
                
                labels = []
                for obj in root.iter('object'):
                    if 'pothole' in obj.find('name').text.lower():
                        xmlbox = obj.find('bndbox')
                        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
                        labels.append((0, *convert_voc_bbox((w, h), b)))
                if labels: dataset_records.append((img_path, labels))
            except Exception as e: pass

    # ---------------- 2. Stairs (VOC) ----------------
    print("Processing Stairs...")
    s_img_dir = str(DATASET_ROOT / "stairs_sample_100" / "stairs_sample_100")
    s_ann_dir = str(DATASET_ROOT / "annotation" / "stairs annoted")
    if os.path.exists(s_ann_dir) and os.path.exists(s_img_dir):
        for xml_file in os.listdir(s_ann_dir):
            if not xml_file.endswith('.xml'): continue
            xml_path = os.path.join(s_ann_dir, xml_file)
            try:
                root = ET.parse(xml_path).getroot()
                img_name = root.find('filename').text
                img_path = os.path.join(s_img_dir, img_name)
                if not os.path.exists(img_path): continue
                
                size = root.find('size')
                w, h = int(size.find('width').text), int(size.find('height').text)
                
                labels = []
                for obj in root.iter('object'):
                    if 'stair' in obj.find('name').text.lower():
                        xmlbox = obj.find('bndbox')
                        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
                        labels.append((1, *convert_voc_bbox((w, h), b)))
                if labels: dataset_records.append((img_path, labels))
            except Exception as e: pass

    # ---------------- 3. Footpath (VOC) ----------------
    print("Processing Footpaths...")
    f_img_dir = str(DATASET_ROOT / "foothpath" / "footpath_images")
    f_ann_dir = str(DATASET_ROOT / "foothpath" / "footpath_annotation" / "footpath_annotation")
    if os.path.exists(f_ann_dir) and os.path.exists(f_img_dir):
        for xml_file in os.listdir(f_ann_dir):
            if not xml_file.endswith('.xml'): continue
            xml_path = os.path.join(f_ann_dir, xml_file)
            try:
                root = ET.parse(xml_path).getroot()
                img_name = root.find('filename').text
                img_path = os.path.join(f_img_dir, img_name)
                if not os.path.exists(img_path): continue
                
                size = root.find('size')
                w, h = int(size.find('width').text), int(size.find('height').text)
                
                labels = []
                for obj in root.iter('object'):
                    if 'footpath' in obj.find('name').text.lower():
                        xmlbox = obj.find('bndbox')
                        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
                        labels.append((2, *convert_voc_bbox((w, h), b)))
                if labels: dataset_records.append((img_path, labels))
            except Exception as e: pass

    # ---------------- 4. Sidewalk Cracks (COCO JSON) ----------------
    print("Processing Sidewalk Cracks...")
    c_dir = str(DATASET_ROOT / "side_walk_cracks" / "valid")
    json_path = os.path.join(c_dir, "_annotations.coco.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r') as f:
                coco = json.load(f)
            
            images = {img['id']: img for img in coco['images']}
            ann_by_img = {}
            for ann in coco['annotations']:
                img_id = ann['image_id']
                if img_id not in ann_by_img:
                    ann_by_img[img_id] = []
                ann_by_img[img_id].append(ann)
                
            for img_id, img_info in images.items():
                img_name = img_info['file_name']
                img_path = os.path.join(c_dir, img_name)
                w, h = img_info['width'], img_info['height']
                
                if not os.path.exists(img_path): continue
                
                labels = []
                if img_id in ann_by_img:
                    for ann in ann_by_img[img_id]:
                        if ann['category_id'] == 1:
                            labels.append((3, *convert_coco_bbox((w, h), ann['bbox'])))
                            
                if labels: dataset_records.append((img_path, labels))
        except Exception as e:
            print(f"Error parsing COCO JSON: {e}")

    # ---------------- Build Final YOLO Dataset ----------------
    print(f"Total images to process: {len(dataset_records)}")
    
    out_dataset_dir = DATASET_ROOT / "dataset"
    if out_dataset_dir.exists():
        shutil.rmtree(out_dataset_dir)
        
    os.makedirs(out_dataset_dir / "train" / "images", exist_ok=True)
    os.makedirs(out_dataset_dir / "train" / "labels", exist_ok=True)
    os.makedirs(out_dataset_dir / "val" / "images", exist_ok=True)
    os.makedirs(out_dataset_dir / "val" / "labels", exist_ok=True)
    
    random.shuffle(dataset_records)
    split_index = int(0.8 * len(dataset_records))
    train_records = dataset_records[:split_index]
    val_records = dataset_records[split_index:]
    
    def write_split(records, split_name):
        for img_path, labels in records:
            img_filename = os.path.basename(img_path)
            unique_img_name = f"{split_name}_{random.randint(1000, 99999)}_{img_filename}"
            dst_img = str(out_dataset_dir / split_name / "images" / unique_img_name)
            shutil.copy(img_path, dst_img)
            
            txt_filename = unique_img_name.rsplit('.', 1)[0] + '.txt'
            out_txt_path = str(out_dataset_dir / split_name / "labels" / txt_filename)
            
            with open(out_txt_path, 'w') as out_file:
                for lbl in labels:
                    out_file.write(" ".join([str(a) for a in lbl]) + '\n')
                    
    write_split(train_records, 'train')
    write_split(val_records, 'val')
    
    with open(out_dataset_dir / "data.yaml", "w") as f:
        f.write("train: train/images\n")
        f.write("val: val/images\n")
        f.write("nc: 4\n")
        f.write("names: ['pothole', 'stair', 'footpath', 'sidewalk_crack']\n")
        
    print("Mega dataset generated successfully!")

def main():
    prep_combined_dataset()
        
    print("\nStarting YOLO training for ALL 4 CLASSES...")
    model = YOLO(str(PROJECT_ROOT / 'yolov8n.pt'))
    results = model.train(data=str(DATASET_ROOT / 'dataset' / 'data.yaml'), epochs=100, imgsz=640)
    
    print("\n================================================")
    print("Unified Training complete!")
    print("Your new 4-class model weights are saved at: runs/detect/train/weights/best.pt")
    print("================================================")

if __name__ == "__main__":
    main()

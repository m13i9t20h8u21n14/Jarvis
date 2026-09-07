import os
import sys

DATASETS = {
    "indian_footpath_damage": {
        "url": "https://zenodo.org/records/17154852/files/Indian_Footpath_Dataset.zip", # Example Zenodo link
        "type": "zenodo",
        "description": "Indian Footpath Damage Segmentation Dataset"
    },
    "rdd2022": {
        "url": "https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547",
        "type": "figshare",
        "description": "RDD2022 Multi-National Road Damage Dataset"
    },
    "sidewalk_ramp": {
        "url": "projectsidewalk/rampnet-dataset",
        "type": "huggingface",
        "description": "Project Sidewalk / RampNet"
    },
    "stairs_steps": {
        "url": "https://data.mendeley.com/datasets/p28ncjnvgk",
        "type": "mendeley",
        "description": "Stair Dataset with Depth Maps"
    },
    "tactile_paving": {
        "url": "susam/tactile-pavement",
        "type": "roboflow",
        "description": "Tactile Paving Dataset"
    },
    "open_drains": {
        "url": "N/A",
        "type": "manual",
        "description": "Open Drain (No official dataset, requires manual sourcing/LiDAR extraction)"
    },
    "surdis": {
        "url": "https://github.com/kuanyewleong/surdis",
        "type": "github",
        "description": "SurDis: Surface Discontinuity Dataset (Depth+Stereo)"
    }
}

def main():
    print("============================================================")
    print("               DATASET DOWNLOAD UTILITY                     ")
    print("============================================================")
    print("This script provides instructions for downloading the required")
    print("Footpath Geometry & Damage datasets. Because datasets like")
    print("RDD2022 are >10GB and require manual terms-of-service acceptance,")
    print("automated downloading is disabled for safety.\n")
    
    os.makedirs(os.path.join(os.path.dirname(__file__), "..", "datasets"), exist_ok=True)
    
    for key, info in DATASETS.items():
        print(f"--- {info['description']} ---")
        path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "datasets", key))
        os.makedirs(path, exist_ok=True)
        print(f"Target Directory: {path}")
        print(f"Type: {info['type']}")
        print(f"URL: {info['url']}")
        
        if info['type'] == 'huggingface':
            print("To download via python:")
            print(f"  from datasets import load_dataset")
            print(f"  ds = load_dataset('{info['url']}')")
        elif info['type'] == 'roboflow':
            print("Download manually via Roboflow Universe and extract to Target Directory.")
        else:
            print("Please download manually and extract to the Target Directory.")
        print()

if __name__ == "__main__":
    main()

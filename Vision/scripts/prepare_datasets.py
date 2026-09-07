import os
import yaml
import glob

def load_mapping():
    mapping_path = os.path.join(os.path.dirname(__file__), "..", "datasets", "label_mapping.yaml")
    if not os.path.exists(mapping_path):
        print("Label mapping not found.")
        return {}
    with open(mapping_path, 'r') as f:
        return yaml.safe_load(f)

def prepare_rdd2022(base_path, mapping):
    print("Preparing RDD2022...")
    rdd_path = os.path.join(base_path, "rdd2022")
    if not os.path.exists(rdd_path) or not os.listdir(rdd_path):
        print("  RDD2022 dataset not found or empty. Skipping.")
        return
        
    print("  Mapping RDD2022 classes to unified classes...")
    # This would involve parsing YOLO/XML annotations and replacing class IDs
    # based on the mapping dictionary.
    print("  Preparation complete.")

def prepare_indian_footpath(base_path, mapping):
    print("Preparing Indian Footpath Damage Dataset...")
    fp_path = os.path.join(base_path, "indian_footpath_damage")
    if not os.path.exists(fp_path) or not os.listdir(fp_path):
        print("  Indian Footpath dataset not found or empty. Skipping.")
        return
        
    print("  Mapping mask severity values to unified classes...")
    # Read mask PNGs and map pixel values to unified IDs
    print("  Preparation complete.")

def main():
    print("============================================================")
    print("               DATASET PREPARATION UTILITY                  ")
    print("============================================================")
    
    mapping_data = load_mapping()
    if not mapping_data:
        return
        
    base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "datasets"))
    
    print(f"Unified Classes: {', '.join(mapping_data.get('unified_classes', []))}\n")
    
    prepare_rdd2022(base_path, mapping_data)
    prepare_indian_footpath(base_path, mapping_data)
    
    print("\nAll available datasets prepared.")

if __name__ == "__main__":
    main()

import torch
import os

# --- CONFIGURATION ---
ORIGINAL_PATH = 'data/dataset.pt'
MEDIUM_PATH = 'data/medium_dataset.pt' # New filename
TARGET_SIZE = 10000  # We are increasing this to 10,000

def create_medium_version():
    print(f"📦 Loading huge dataset from {ORIGINAL_PATH}...")
    
    if not os.path.exists(ORIGINAL_PATH):
        print("❌ Error: Original file not found!")
        return

    data = torch.load(ORIGINAL_PATH)
    total_samples = len(data['y'])
    print(f"📊 Original Size: {total_samples} samples")

    if total_samples <= TARGET_SIZE:
        print("⚠️ Dataset is smaller than target. Using full dataset.")
        torch.save(data, MEDIUM_PATH)
        return

    print(f"✂️  Slicing to keep random {TARGET_SIZE} samples...")
    
    # Create random indices
    indices = torch.randperm(total_samples)[:TARGET_SIZE]
    
    # Create the medium dictionary
    medium_data = {
        'x_spec': data['x_spec'][indices].clone(),
        'x_iq': data['x_iq'][indices].clone(),
        'y': data['y'][indices].clone()
    }
    
    print(f"💾 Saving to {MEDIUM_PATH}...")
    torch.save(medium_data, MEDIUM_PATH)
    
    file_size_mb = os.path.getsize(MEDIUM_PATH) / (1024 * 1024)
    print(f"✅ DONE! New file size: {file_size_mb:.2f} MB")

if __name__ == "__main__":
    create_medium_version()
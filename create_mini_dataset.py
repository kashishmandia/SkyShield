import torch
import os

# --- CONFIGURATION ---
# Path to your huge original file
ORIGINAL_PATH = 'data/dataset.pt'
# Path where we will save the small version
MINI_PATH = 'data/mini_dataset.pt'
# How many samples do you want? (5000 is plenty for a college demo)
TARGET_SIZE = 5000 

def create_mini_version():
    print(f"📦 Loading huge dataset from {ORIGINAL_PATH}...")
    
    if not os.path.exists(ORIGINAL_PATH):
        print("❌ Error: Original file not found!")
        return

    # Load the big file (this uses RAM for a moment)
    data = torch.load(ORIGINAL_PATH)
    
    total_samples = len(data['y'])
    print(f"📊 Original Size: {total_samples} samples")

    if total_samples <= TARGET_SIZE:
        print("⚠️ Dataset is already smaller than target. No need to slice.")
        return

    print(f"✂️  Slicing to keep random {TARGET_SIZE} samples...")
    
    # Create random indices
    indices = torch.randperm(total_samples)[:TARGET_SIZE]
    
    # Create the mini dictionary
    mini_data = {
        'x_spec': data['x_spec'][indices].clone(), # Spectrograms
        'x_iq': data['x_iq'][indices].clone(),     # Raw Signals (for graph)
        'y': data['y'][indices].clone()            # Labels
    }
    
    # Save the small file
    print(f"💾 Saving to {MINI_PATH}...")
    torch.save(mini_data, MINI_PATH)
    
    # Verify size
    file_size_mb = os.path.getsize(MINI_PATH) / (1024 * 1024)
    print(f"✅ DONE! New file size: {file_size_mb:.2f} MB")
    print("👉 You can now upload 'mini_dataset.pt' to Drive or train locally!")

if __name__ == "__main__":
    create_mini_version()
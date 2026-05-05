import torch
import os

path = 'data/dataset.pt'

if os.path.exists(path):
    print(f"📦 Inspecting {path}...")
    try:
        # Load the file
        data = torch.load(path)
        
        # 1. What type is it? (Dict, List, Tensor?)
        print(f"👉 Data Type: {type(data)}")
        
        # 2. If it's a Dictionary (Keys + Values)
        if isinstance(data, dict):
            print(f"🔑 Keys found: {list(data.keys())}")
            for k in data.keys():
                val = data[k]
                if hasattr(val, 'shape'):
                    print(f"   - Key '{k}' has shape: {val.shape}")
                else:
                    print(f"   - Key '{k}' is type: {type(val)}")

        # 3. If it's a Tuple or List (e.g., (Inputs, Labels))
        elif isinstance(data, (list, tuple)):
            print(f"📏 Length: {len(data)}")
            if len(data) > 0:
                print(f"   - Item 0 type: {type(data[0])}")
                if hasattr(data[0], 'shape'):
                    print(f"   - Item 0 shape: {data[0].shape}")
        
        # 4. If it's a raw Tensor
        elif hasattr(data, 'shape'):
            print(f"📐 It is a raw Tensor with shape: {data.shape}")

    except Exception as e:
        print(f"❌ Error reading file: {e}")
else:
    print("❌ File not found. Check 'data/dataset.pt'")
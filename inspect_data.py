import os
import pandas as pd
import torch
import numpy as np
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
DATA_FOLDER = 'data'  # The folder where you put your file

def load_and_visualize():
    print(f"🔍 Searching for files in '{DATA_FOLDER}'...")
    
    # 1. Find the file
    files = [f for f in os.listdir(DATA_FOLDER) if f.endswith('.csv') or f.endswith('.pt')]
    
    if not files:
        print("❌ Error: No .csv or .pt files found!")
        print(f"👉 Please put your dataset file inside the '{DATA_FOLDER}' folder.")
        return

    filename = files[0] # Pick the first file found
    filepath = os.path.join(DATA_FOLDER, filename)
    print(f"✅ Found file: {filename}")

    # 2. Load the Data
    raw_signal = None
    
    try:
        if filename.endswith('.csv'):
            print("README: Loading CSV data (this might take a few seconds)...")
            df = pd.read_csv(filepath)
            print(f"📊 Data Shape: {df.shape} (Rows=Samples, Cols=Time)")
            # Take the first row as our sample signal
            # We assume the last column might be a 'label', so we drop it for plotting
            if 'label' in df.columns or 'class' in df.columns:
                raw_signal = df.select_dtypes(include=[np.number]).iloc[0].values[:-1]
            else:
                raw_signal = df.select_dtypes(include=[np.number]).iloc[0].values
                
        elif filename.endswith('.pt'):
            print("README: Loading PyTorch (.pt) tensor...")
            data = torch.load(filepath)
            # Handle different dictionary structures if necessary
            if isinstance(data, dict):
                # Try to find the data key (common keys: 'data', 'samples', 'x')
                for key in ['data', 'samples', 'x']:
                    if key in data:
                        raw_signal = data[key][0].numpy()
                        break
            else:
                raw_signal = data[0].numpy()
            
            print("📊 Data Loaded Successfully from Tensor.")

    except Exception as e:
        print(f"❌ Error loading file: {e}")
        return

    # 3. Visualization (The "Advanced" Part)
    if raw_signal is not None:
        print("📈 Generating Signal Graph...")
        
        # Ensure signal is flat (1D array)
        raw_signal = raw_signal.flatten()
        
        plt.figure(figsize=(12, 5))
        
        # Plot 1: The Waveform (Time Domain)
        plt.subplot(1, 2, 1)
        plt.plot(raw_signal[:1000]) # Only show first 1000 points so it looks clean
        plt.title(f"Radio Signal Waveform (First 1000 samples)")
        plt.xlabel("Time")
        plt.ylabel("Amplitude")
        plt.grid(True, alpha=0.3)
        
        # Plot 2: The Spectrogram (Frequency Domain - The "Image")
        plt.subplot(1, 2, 2)
        plt.specgram(raw_signal[:4000], Fs=100, NFFT=256, noverlap=128, cmap='inferno')
        plt.title("Spectrogram (Visual Heatmap)")
        plt.xlabel("Time")
        plt.ylabel("Frequency")
        
        plt.tight_layout()
        plt.show()
        print("✅ Done! You should see the graphs now.")
    else:
        print("❌ Could not extract a valid signal to plot.")

if __name__ == "__main__":
    load_and_visualize()
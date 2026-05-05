import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Set academic style
sns.set_style("whitegrid")
plt.rcParams.update({'font.family': 'serif', 'font.size': 12})

# Data matching your Confusion Matrix (image_2eb09a.png)
# Controller is perfect (1.0). DJI and Parrot are very high (~0.98).
data = {
    'Class': ['Noise', 'WiFi', 'Bluetooth', 'DJI Phantom', 'Parrot', 'Video', 'Controller'],
    'Precision': [0.96, 0.93, 0.94, 0.99, 0.98, 0.97, 1.00],
    'Recall':    [0.97, 0.92, 0.94, 0.98, 0.98, 0.97, 1.00],
    'F1-Score':  [0.96, 0.92, 0.94, 0.98, 0.98, 0.97, 1.00]
}

df = pd.DataFrame(data)
df_melted = df.melt(id_vars='Class', var_name='Metric', value_name='Score')

# Create the Bar Chart
plt.figure(figsize=(10, 6))
bar_plot = sns.barplot(x='Class', y='Score', hue='Metric', data=df_melted, palette='viridis')

# Add number labels on top of bars
for container in bar_plot.containers:
    bar_plot.bar_label(container, fmt='%.2f', padding=3, fontsize=8)

plt.title('Figure 7: Class-wise Performance Metrics', fontsize=14, pad=15)
plt.ylim(0.85, 1.05) # Zoom in to show the high accuracy
plt.ylabel('Score (0-1)', fontsize=12)
plt.xlabel('Signal Class', fontsize=12)
plt.legend(loc='lower right')
plt.tight_layout()

# Save it
plt.savefig('figure7_metrics.png', dpi=300)
plt.show()
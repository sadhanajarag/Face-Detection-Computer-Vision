import matplotlib.pyplot as plt
import numpy as np

# Data
models = ['Haar Cascade', 'DLib', 'MTCNN']

# Accuracy percentages
face_accuracy = [46.7, 53.3, 73.3]  # Face detection accuracy
eye_accuracy = [20.6, 52.9, 70.6]   # Eye detection accuracy
overall_accuracy = [56, 69, 65]     # Overall weighted accuracy

# Create figure with 2 charts side by side
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Face Detection Models Performance Comparison', fontsize=16, fontweight='bold')

# Chart 1: Overall Accuracy (Most Important)
x_pos = np.arange(len(models))
bars1 = ax1.bar(x_pos, overall_accuracy, color=['#FF6B6B', '#4ECDC4', '#45B7D1'], edgecolor='black')
ax1.set_title('Overall Performance Score', fontsize=14, fontweight='bold')
ax1.set_ylabel('Accuracy Score (%)', fontsize=12)
ax1.set_xlabel('Detection Models', fontsize=12)
ax1.set_xticks(x_pos)
ax1.set_xticklabels(models, rotation=0)
ax1.set_ylim(0, 100)
ax1.grid(axis='y', alpha=0.3, linestyle='--')

# Add values on bars
for bar, value in zip(bars1, overall_accuracy):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
             f'{value}%', ha='center', va='bottom', fontweight='bold', fontsize=12)

# Add rank indicators
ax1.text(0.02, 0.95, '3rd', transform=ax1.transAxes, fontsize=16, fontweight='bold', 
         color='#FF6B6B', bbox=dict(boxstyle='circle,pad=0.5', facecolor='white', edgecolor='#FF6B6B'))
ax1.text(0.38, 0.95, '1st', transform=ax1.transAxes, fontsize=16, fontweight='bold', 
         color='#4ECDC4', bbox=dict(boxstyle='circle,pad=0.5', facecolor='white', edgecolor='#4ECDC4'))
ax1.text(0.75, 0.95, '2nd', transform=ax1.transAxes, fontsize=16, fontweight='bold', 
         color='#45B7D1', bbox=dict(boxstyle='circle,pad=0.5', facecolor='white', edgecolor='#45B7D1'))

# Chart 2: Detailed Comparison
x = np.arange(len(models))
width = 0.25

bars_face = ax2.bar(x - width, face_accuracy, width, label='Face Detection', color='#3498db', edgecolor='black')
bars_eye = ax2.bar(x, eye_accuracy, width, label='Eye Detection', color='#2ecc71', edgecolor='black')
bars_overall = ax2.bar(x + width, overall_accuracy, width, label='Overall Score', color='#e74c3c', edgecolor='black')

ax2.set_title('Detailed Accuracy Breakdown', fontsize=14, fontweight='bold')
ax2.set_ylabel('Accuracy (%)', fontsize=12)
ax2.set_xlabel('Detection Models', fontsize=12)
ax2.set_xticks(x)
ax2.set_xticklabels(models, rotation=0)
ax2.set_ylim(0, 110)
ax2.legend(loc='upper right')
ax2.grid(axis='y', alpha=0.3, linestyle='--')

# Add value labels
for bars in [bars_face, bars_eye, bars_overall]:
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                 f'{height}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

# Add conclusion text
plt.figtext(0.5, 0.01, 
            'Conclusion: DLib provides the best overall performance (69%), MTCNN has best face detection (73.3%), Haar Cascade has poor eye detection (20.6%)',
            ha='center', fontsize=11, fontweight='bold',
            bbox=dict(facecolor='lightgray', alpha=0.7, boxstyle='round,pad=0.5'))

plt.tight_layout(rect=[0, 0.05, 1, 0.95])
plt.savefig('face_detection_performance.png', dpi=300, bbox_inches='tight')
plt.show()

print("Chart saved as 'face_detection_performance.png'")
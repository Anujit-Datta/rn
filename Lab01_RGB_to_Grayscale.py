import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image (OpenCV loads in BGR by default)
img_bgr = cv2.imread('input.jpg')

# Convert BGR to RGB for correct display
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# Convert RGB to Grayscale using ITU-R 601 weights
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

# Print pixel matrix (8x8 patch)
print('Grayscale Matrix (8x8 patch):')
print(img_gray[:8, :8])

# Display side by side
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(img_rgb); axes[0].set_title('RGB Image')
axes[1].imshow(img_gray, cmap='gray'); axes[1].set_title('Grayscale Image')
plt.tight_layout()
plt.show()

# Annotated matrix visualization (10x10 patch)
patch = img_gray[:10, :10]
fig2, ax = plt.subplots(figsize=(6, 4.5))
ax.imshow(patch, cmap='gray', interpolation='nearest')
for i in range(10):
    for j in range(10):
        ax.text(j, i, str(patch[i, j]), ha='center', va='center', fontsize=7)
ax.set_title('Grayscale Pixel Matrix (10x10 Patch)')
plt.show()

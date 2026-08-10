import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load and convert to grayscale
img_bgr = cv2.imread('profile.jpg')
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

# Apply global histogram equalization
equalized = cv2.equalizeHist(img_gray)

# Calculate histograms
hist_original = cv2.calcHist([img_gray], [0], None, [256], [0, 256])
hist_equalized = cv2.calcHist([equalized], [0], None, [256], [0, 256])

# Display images and histograms
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0][0].imshow(img_gray, cmap='gray')
axes[0][0].set_title('Original Grayscale')
axes[0][1].imshow(equalized, cmap='gray')
axes[0][1].set_title('Histogram Equalized')
axes[0][0].axis('off')
axes[0][1].axis('off')

axes[1][0].plot(hist_original, color='black')
axes[1][0].set_title('Original Histogram')
axes[1][1].plot(hist_equalized, color='black')
axes[1][1].set_title('Equalized Histogram')
for ax in axes[1]:
    ax.set_xlim([0, 256])
    ax.set_xlabel('Pixel Intensity')
    ax.set_ylabel('Frequency')

plt.tight_layout()
plt.show()

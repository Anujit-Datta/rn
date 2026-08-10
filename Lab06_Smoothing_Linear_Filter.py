import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load and convert to grayscale
img_bgr = cv2.imread('input.jpg')
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

kernel_sizes = [3, 5, 7, 9]
fig, axes = plt.subplots(2, 5, figsize=(14, 6))

for col, k in enumerate(kernel_sizes):
    avg_filtered = cv2.blur(img_gray, (k, k))
    weighted_filtered = cv2.GaussianBlur(img_gray, (k, k), 0)

    axes[0][0].imshow(img_gray, cmap='gray'); axes[0][0].set_title('Original')
    axes[1][0].imshow(img_gray, cmap='gray'); axes[1][0].set_title('Original')

    axes[0][col + 1].imshow(avg_filtered, cmap='gray')
    axes[0][col + 1].set_title(f'Average {k}x{k}')
    axes[1][col + 1].imshow(weighted_filtered, cmap='gray')
    axes[1][col + 1].set_title(f'Weighted {k}x{k}')

    for ax in axes.flat:
        ax.axis('off')

plt.tight_layout()
plt.show()

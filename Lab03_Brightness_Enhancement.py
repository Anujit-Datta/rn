import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load and convert to grayscale
img_bgr = cv2.imread('input.jpg')
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

# Brightness enhancement (add constant, OpenCV handles clipping automatically)
c = 60
bright = cv2.add(img_gray, np.ones(img_gray.shape, dtype=np.uint8) * c)

# Display
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(img_gray, cmap='gray'); axes[0].set_title('Original Grayscale')
axes[1].imshow(bright, cmap='gray'); axes[1].set_title('Brightness Enhanced (+60)')
plt.tight_layout()
plt.show()

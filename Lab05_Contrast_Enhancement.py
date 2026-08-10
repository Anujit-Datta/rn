import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image in BGR, convert to RGB for display
img_bgr = cv2.imread('input.jpg')
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# Per-channel linear contrast stretching
stretched = np.zeros_like(img_rgb)
for i in range(3):
    ch = img_rgb[:, :, i].astype(np.float32)
    mn, mx = ch.min(), ch.max()
    stretched[:, :, i] = np.uint8(((ch - mn) / (mx - mn)) * 255)

# Display
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(img_rgb); axes[0].set_title('Original Color Image')
axes[1].imshow(stretched); axes[1].set_title('Contrast Enhanced')
plt.tight_layout()
plt.show()

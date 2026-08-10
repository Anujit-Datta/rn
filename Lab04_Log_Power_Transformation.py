import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load and convert to grayscale
img_bgr = cv2.imread('input.jpg')
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
img_f = img_gray.astype(np.float32)

# Log Transformation
c_log = 255 / np.log(1 + np.max(img_f))
log_img = np.uint8(np.clip(c_log * np.log(1 + img_f), 0, 255))

# Power-Law (Gamma) Transformation
gamma = 1.5
c_pow = 255 / (np.max(img_f) ** gamma)
pow_img = np.uint8(np.clip(c_pow * (img_f ** gamma), 0, 255))

# Display
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(img_gray, cmap='gray'); axes[0].set_title('Original')
axes[1].imshow(log_img, cmap='gray'); axes[1].set_title('Log Transformed')
axes[2].imshow(pow_img, cmap='gray'); axes[2].set_title('Power-Law (gamma=1.5)')
plt.tight_layout()
plt.show()

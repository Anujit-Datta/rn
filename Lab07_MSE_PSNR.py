import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load original image
img_bgr = cv2.imread('profile.jpg')
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
img_f = img_gray.astype(np.float32)

# Lab 04: Log and power-law transformations
c_log = 255 / np.log(1 + np.max(img_f))
log_img = np.uint8(np.clip(c_log * np.log(1 + img_f), 0, 255))

gamma = 1.5
c_pow = 255 / (np.max(img_f) ** gamma)
pow_img = np.uint8(np.clip(c_pow * (img_f ** gamma), 0, 255))

# Lab 05: Per-channel linear contrast stretching
stretched = np.zeros_like(img_rgb)
for i in range(3):
    ch = img_rgb[:, :, i].astype(np.float32)
    mn, mx = ch.min(), ch.max()
    stretched[:, :, i] = np.uint8(((ch - mn) / (mx - mn)) * 255)

# Calculate MSE and PSNR
def calculate_mse_psnr(original, processed):
    difference = original.astype(np.float64) - processed.astype(np.float64)
    mse = np.mean(difference ** 2)
    psnr = float('inf') if mse == 0 else 10 * np.log10((255 ** 2) / mse)
    return mse, psnr

results = {
    'Log Transformation': calculate_mse_psnr(img_gray, log_img),
    'Power-Law (gamma=1.5)': calculate_mse_psnr(img_gray, pow_img),
    'Contrast Enhancement': calculate_mse_psnr(img_rgb, stretched)
}

for name, (mse, psnr) in results.items():
    print(f'{name}: MSE = {mse:.2f}, PSNR = {psnr:.2f} dB')

# Display original, enhanced images, and calculated metrics
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes[0][0].imshow(img_gray, cmap='gray'); axes[0][0].set_title('Original Grayscale')
axes[0][1].imshow(log_img, cmap='gray'); axes[0][1].set_title('Log Transformed')
axes[0][2].imshow(pow_img, cmap='gray'); axes[0][2].set_title('Power-Law (gamma=1.5)')
axes[1][0].imshow(img_rgb); axes[1][0].set_title('Original Color')
axes[1][1].imshow(stretched); axes[1][1].set_title('Contrast Enhanced')

for ax in [*axes[0], axes[1][0], axes[1][1]]:
    ax.axis('off')

axes[1][2].axis('off')
table_data = [[f'{mse:.2f}', f'{psnr:.2f} dB']
              for mse, psnr in results.values()]
table = axes[1][2].table(
    cellText=table_data,
    rowLabels=list(results.keys()),
    colLabels=['MSE', 'PSNR'],
    loc='center'
)
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 1.5)
axes[1][2].set_title('Quality Metrics')

plt.tight_layout()
plt.show()

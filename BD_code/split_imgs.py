import cv2
import numpy as np
img_name = r'G:/HuggingFace/2.bmp'

img = cv2.imread(img_name)
H, W, C = img.shape
bright = []
dark = []
bright_flag = True
gap = 1
for i in range(int(H / gap)):
    start = int(i * gap)
    end = int(start + gap)
    if bright_flag:
        bright.append(img[start:end, :, :])
    else:
        dark.append(img[start:end, :, :])
    bright_flag = not bright_flag

bright = np.vstack(bright)
dark = np.vstack(dark)

cv2.imwrite('bright.jpg', bright)
cv2.imwrite('dark.jpg', dark)
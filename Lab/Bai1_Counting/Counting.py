import os
import cv2
import matplotlib.pyplot as plt
import numpy as np

folder_path = r"D:\CV\Lab\Bai1_Counting\Proj1.2"
file_path = [entry.path for entry in os.scandir(folder_path) if entry.is_file()]

img0 = cv2.imread(file_path[1], cv2.IMREAD_GRAYSCALE)
img0 = cv2.resize(img0, (640, 800))
img0_copy = cv2.cvtColor(img0, cv2.COLOR_GRAY2BGR)

blurred = cv2.GaussianBlur(img0, (5, 5), 1)

# 1. Dùng Top-Hat với kernel lớn hơn bề ngang hạt gạo để loại bỏ nền sáng không đều
bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
tophat = cv2.morphologyEx(blurred, cv2.MORPH_TOPHAT, bg_kernel)

# 2. Phân ngưỡng tự động Otsu trên ảnh đã cân bằng nền
_, thresh = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# 3. Dùng MORPH_OPEN (min -> max) để lọc nhiễu nhỏ
img_test = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

contours, _ = cv2.findContours(img_test, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
area = {i: cv2.contourArea(cnt) for i, cnt in enumerate(contours)}

srt = sorted(area.items(), key=lambda x: x[1], reverse=True)
results = np.array(srt, dtype=int)
num = np.argwhere(results[:, 1] > 100).shape[0]
print("Tổng số hạt:", num)
print (results)

for i in range(0, num):
    img0_copy = cv2.drawContours(img0_copy, contours, results[i, 0], (0, 255, 0), 3)

plt.imshow(cv2.cvtColor(img0_copy, cv2.COLOR_BGR2RGB))
plt.show()

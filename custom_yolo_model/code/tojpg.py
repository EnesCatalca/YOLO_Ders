import cv2
import os
from glob import glob

png = glob(r"custom_yolo_model\spot_data\spot_images\*.png")

for j in png:
    print(j)
    img = cv2.imread(j)
    cv2.imwrite(j[:-3] + "jpg", img) # bu satırda j[:-3] ile dosya adının son 3 karakterini (png) alıp yerine jpg ekliyoruz ve cv2.imwrite ile resmi kaydediyoruz
    os.remove(j) # bu satırda j ile dosya adını alıp os.remove ile resmi siliyoruz
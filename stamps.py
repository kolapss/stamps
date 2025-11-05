import cv2
import numpy as np
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch

#Загружаем изображение, input.jpg - входное изображение
image=cv2.imread("input.jpg")
cv2.imwrite("output1.png", image)
#Преобразуем в формат с альфа-каналом
image=np.clip(image,0,255).astype(np.uint8)
image_rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
threshold = 229
#Маска белых областей
white_mask = cv2.inRange(image, (threshold, threshold, threshold),(255,255,255))
#Инвертировать маску для альфа-канала
alpha = cv2.bitwise_not(white_mask)

image_rgba[:,:,3]=alpha
cv2.imwrite("output.png", image_rgba)

img_path = "output.png"
image = Image.open(img_path)
width_px, height_px = image.size
dpi=72
width_pt = width_px*72/dpi
height_pt = height_px*72/dpi

pdf_path = "result.pdf"
c= canvas.Canvas(pdf_path, pagesize=(width_pt, height_pt))
c.drawImage(img_path, 0, 0, width=width_pt, height=height_pt, mask='auto')

c.save()
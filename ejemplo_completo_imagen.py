import cv2
import numpy as np

# 1. Adquisición de la imagen
imagen = cv2.imread("Imagen008.bmp")

if imagen is None:
    print("No se pudo cargar la imagen.")
    exit()

# 2. Preprocesamiento
gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
suavizada = cv2.GaussianBlur(gris, (5, 5), 0)

# 3. Filtrado
# En este ejemplo el filtrado se hace con el suavizado Gaussiano
# para reducir ruido antes de segmentar.

# 4. Segmentación
_, binaria = cv2.threshold(suavizada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Si el objeto quedó negro y el fondo blanco, invertir:
# binaria = cv2.bitwise_not(binaria)

# 5. Morfología
kernel = np.ones((3, 3), np.uint8)
# valores por dafault(3,3|)
apertura = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel, iterations=2)
cierre = cv2.morphologyEx(apertura, cv2.MORPH_CLOSE, kernel, iterations=2)

# 6. Extracción de características
contornos, _ = cv2.findContours(cierre, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

salida = imagen.copy()

for i, contorno in enumerate(contornos):
    area = cv2.contourArea(contorno)
    if area > 100:  # filtro para ignorar objetos muy pequeños
        perimetro = cv2.arcLength(contorno, True)
        x, y, w, h = cv2.boundingRect(contorno)

        # Dibujar contorno y rectángulo
        cv2.drawContours(salida, [contorno], -1, (0, 255, 0), 2)
        cv2.rectangle(salida, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Centroide
        M = cv2.moments(contorno)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.circle(salida, (cx, cy), 4, (0, 0, 255), -1)

            print(f"Objeto {i + 1}")
            print(f"  Area: {area}")
            print(f"  Perimetro: {perimetro}")
            print(f"  Bounding box: x={x}, y={y}, w={w}, h={h}")
            print(f"  Centroide: ({cx}, {cy})")
            print("-" * 30)

# 7. Detección de círculos con Hough (más selectiva)
hough_input = cv2.bitwise_and(suavizada, suavizada, mask=cierre)
circulos = cv2.HoughCircles(
    hough_input,
    cv2.HOUGH_GRADIENT,
    dp=1.2,
    minDist=45,
    param1=120,
    param2=35,
    minRadius=10,
    maxRadius=300,
)

if circulos is not None:
    circulos = np.round(circulos[0, :]).astype("int")
    for i, (x, y, r) in enumerate(circulos, start=1):
        cv2.circle(salida, (x, y), r, (0, 255, 255), 2)
        cv2.circle(salida, (x, y), 3, (255, 0, 255), -1)
        print(f"Circulo Hough {i}: centro=({x}, {y}), radio={r}")
else:
    print("No se detectaron circulos con Hough.")

# Mostrar resultados
cv2.imshow("Imagen original", imagen)
cv2.imshow("Gris", gris)
cv2.imshow("Suavizada", suavizada)
cv2.imshow("Segmentacion", binaria)
cv2.imshow("Morfologia", cierre)
cv2.imshow("Entrada Hough", hough_input)
cv2.imshow("Extraccion", salida)

cv2.waitKey(0)
cv2.destroyAllWindows()
import cv2
import numpy as np


def detectar_lineas_hough(imagen_bordes, imagen_base):
	"""Detecta lineas en formato rho-theta (lineas infinitas)."""
	salida = imagen_base.copy()
	lineas = cv2.HoughLines(imagen_bordes, 1, np.pi / 180, 90)

	cantidad = 0
	if lineas is not None:
		for linea in lineas:
			rho, theta = linea[0]
			a = np.cos(theta)
			b = np.sin(theta)
			x0 = a * rho
			y0 = b * rho

			# Se proyectan dos puntos lejanos para dibujar la recta completa
			x1 = int(x0 + 1000 * (-b))
			y1 = int(y0 + 1000 * (a))
			x2 = int(x0 - 1000 * (-b))
			y2 = int(y0 - 1000 * (a))

			cv2.line(salida, (x1, y1), (x2, y2), (0, 0, 255), 2)
			cantidad += 1

	return salida, cantidad


def detectar_segmentos_hough(imagen_bordes, imagen_base):
	"""Detecta segmentos de linea (Hough probabilistico)."""
	salida = imagen_base.copy()
	segmentos = cv2.HoughLinesP(
		imagen_bordes,
		rho=1,
		theta=np.pi / 180,
		threshold=30,
		minLineLength=20,
		maxLineGap=8,
	)

	cantidad = 0
	if segmentos is not None:
		for segmento in segmentos:
			x1, y1, x2, y2 = segmento[0]
			cv2.line(salida, (x1, y1), (x2, y2), (0, 255, 0), 2)
			cantidad += 1

	return salida, cantidad


def detectar_lados_cuadrados(mascara_binaria, imagen_base):
	"""Detecta cuadrados por contornos y dibuja sus 4 lados."""
	salida = imagen_base.copy()
	contornos, _ = cv2.findContours(mascara_binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

	cantidad_cuadrados = 0
	cantidad_lados = 0

	for contorno in contornos:
		area = cv2.contourArea(contorno)
		if area < 150:
			continue

		perimetro = cv2.arcLength(contorno, True)
		aprox = cv2.approxPolyDP(contorno, 0.03 * perimetro, True)

		# Cuadrados/rectangulos: 4 vertices y forma convexa
		if len(aprox) == 4 and cv2.isContourConvex(aprox):
			cantidad_cuadrados += 1
			for i in range(4):
				p1 = tuple(aprox[i][0])
				p2 = tuple(aprox[(i + 1) % 4][0])
				cv2.line(salida, p1, p2, (255, 0, 255), 2)
				cantidad_lados += 1

	return salida, cantidad_cuadrados, cantidad_lados


# 1) Adquisicion de imagen desde archivo
imagen = cv2.imread("Imagen001.bmp")

if imagen is None:
	print("No se pudo cargar la imagen. Revisa el nombre o la ruta del archivo.")
	exit()

# 2) Preprocesamiento
gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
suavizada = cv2.GaussianBlur(gris, (5, 5), 0)

# Mascara binaria para aislar objetos oscuros
_, binaria_inv = cv2.threshold(suavizada, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
kernel = np.ones((3, 3), np.uint8)
mascara_limpia = cv2.morphologyEx(binaria_inv, cv2.MORPH_CLOSE, kernel, iterations=1)

# 3) Deteccion de bordes
bordes = cv2.Canny(mascara_limpia, 30, 100)

# 4) Deteccion de lineas con Hough
lineas_inf, cant_inf = detectar_lineas_hough(bordes, imagen)
lineas_seg, cant_seg = detectar_segmentos_hough(bordes, imagen)
lineas_cuadrados, cant_cuad, cant_lados = detectar_lados_cuadrados(mascara_limpia, imagen)

# 5) Visualizacion de resultados
print("PROCESO DE DETECCION DE LINEAS")
print("- Lineas infinitas (HoughLines):", cant_inf)
print("- Segmentos (HoughLinesP):", cant_seg)
print("- Cuadrados detectados (contornos):", cant_cuad)
print("- Lados de cuadrados detectados:", cant_lados)
print("\nAjusta parametros si detecta pocas o demasiadas lineas.")

cv2.imshow("1. Imagen original", imagen)
cv2.imshow("2. Escala de grises", gris)
cv2.imshow("3. Suavizada", suavizada)
cv2.imshow("4. Mascara limpia", mascara_limpia)
cv2.imshow("5. Bordes Canny", bordes)
cv2.imshow("6. HoughLines (infinitas, rojo)", lineas_inf)
cv2.imshow("7. HoughLinesP (segmentos, verde)", lineas_seg)
cv2.imshow("8. Lados de cuadrados (magenta)", lineas_cuadrados)

cv2.waitKey(0)
cv2.destroyAllWindows()


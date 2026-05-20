import cv2
import numpy as np


def crear_mascara_circular(shape, radio, tipo="pasa_bajas"):
	filas, cols = shape
	centro_fila, centro_col = filas // 2, cols // 2
	mascara = np.zeros((filas, cols), dtype=np.uint8)
	cv2.circle(mascara, (centro_col, centro_fila), radio, 1, -1)

	if tipo == "pasa_altas":
		mascara = 1 - mascara

	return mascara


# ETAPA 1: Adquisicion de imagen
imagen = cv2.imread("Imagen002.bmp")

if imagen is None:
	print("No se pudo cargar la imagen. Revisa nombre o ruta.")
	exit()

print("ETAPA 1 - Adquisicion: OK")

# ETAPA 2: Preprocesamiento (escala de grises + suavizado)
gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
suavizada = cv2.GaussianBlur(gris, (5, 5), 0)
print("ETAPA 2 - Preprocesamiento: OK")

# ETAPA 3: Transformacion al dominio de frecuencia (Fourier)
fft = np.fft.fft2(suavizada)
fft_centrada = np.fft.fftshift(fft)

# Espectro de magnitud para visualizar frecuencias
espectro = 20 * np.log(np.abs(fft_centrada) + 1)
espectro = cv2.normalize(espectro, None, 0, 255, cv2.NORM_MINMAX)
espectro = espectro.astype(np.uint8)
print("ETAPA 3 - Transformada de Fourier: OK")

# ETAPA 4: Filtrado en frecuencia
radio = 30
mascara_pb = crear_mascara_circular(suavizada.shape, radio, tipo="pasa_bajas")
mascara_pa = crear_mascara_circular(suavizada.shape, radio, tipo="pasa_altas")

fft_pb = fft_centrada * mascara_pb
fft_pa = fft_centrada * mascara_pa
print("ETAPA 4 - Filtrado frecuencial: OK")

# ETAPA 5: Transformada inversa (reconstruccion)
img_pb = np.fft.ifft2(np.fft.ifftshift(fft_pb))
img_pa = np.fft.ifft2(np.fft.ifftshift(fft_pa))

img_pb = np.abs(img_pb)
img_pa = np.abs(img_pa)

img_pb = cv2.normalize(img_pb, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
img_pa = cv2.normalize(img_pa, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
print("ETAPA 5 - Reconstruccion con inversa: OK")

# ETAPA 6: Ejemplo de extraccion simple de bordes sobre imagen realzada
bordes = cv2.Canny(img_pa, 40, 120)
print("ETAPA 6 - Extraccion (bordes Canny): OK")

# ETAPA 7: Visualizacion por etapas
cv2.imshow("1. Imagen original", imagen)
cv2.imshow("2. Escala de grises", gris)
cv2.imshow("3. Suavizada", suavizada)
cv2.imshow("4. Espectro de Fourier", espectro)
cv2.imshow("5. Resultado pasa-bajas", img_pb)
cv2.imshow("6. Resultado pasa-altas", img_pa)
cv2.imshow("7. Bordes sobre pasa-altas", bordes)

print("\nResumen:")
print("- Pasa-bajas: conserva formas suaves y reduce detalle fino/ruido.")
print("- Pasa-altas: resalta cambios bruscos, bordes y detalles.")
print("- Canny sobre pasa-altas: facilita detectar contornos relevantes.")

cv2.waitKey(0)
cv2.destroyAllWindows()


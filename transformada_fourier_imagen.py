import cv2
import numpy as np


# 1) Lectura de imagen desde archivo
imagen = cv2.imread("Imagen005.bmp")

if imagen is None:
	print("No se pudo cargar la imagen. Revisa nombre o ruta del archivo.")
	exit()

# 2) Conversión a escala de grises
gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

# 3) Transformada de Fourier (FFT)
f = np.fft.fft2(gris)
fshift = np.fft.fftshift(f)

# Magnitud del espectro para visualizar frecuencias
espectro_magnitud = 20 * np.log(np.abs(fshift) + 1)
espectro_magnitud = cv2.normalize(espectro_magnitud, None, 0, 255, cv2.NORM_MINMAX)
espectro_magnitud = espectro_magnitud.astype(np.uint8)

# 4) Crear mascaras de filtrado en frecuencia
filas, cols = gris.shape
crow, ccol = filas // 2, cols // 2

# Pasa-bajas circular (suaviza)
radio_bajo = 30
mascara_baja = np.zeros((filas, cols), np.uint8)
cv2.circle(mascara_baja, (ccol, crow), radio_bajo, 1, -1)

# Pasa-altas circular (realza detalles)
mascara_alta = np.ones((filas, cols), np.uint8)
cv2.circle(mascara_alta, (ccol, crow), radio_bajo, 0, -1)

# 5) Aplicar filtros en el dominio de frecuencia
fshift_baja = fshift * mascara_baja
fshift_alta = fshift * mascara_alta

# 6) Transformada inversa para volver al dominio espacial
img_baja = np.fft.ifft2(np.fft.ifftshift(fshift_baja))
img_alta = np.fft.ifft2(np.fft.ifftshift(fshift_alta))

img_baja = np.abs(img_baja)
img_alta = np.abs(img_alta)

img_baja = cv2.normalize(img_baja, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
img_alta = cv2.normalize(img_alta, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

print("Ejemplo Fourier ejecutado:")
print("- Imagen leida correctamente")
print("- Espectro calculado")
print("- Filtro pasa-bajas aplicado")
print("- Filtro pasa-altas aplicado")

# 7) Visualizacion
cv2.imshow("1. Imagen original", imagen)
cv2.imshow("2. Escala de grises", gris)
cv2.imshow("3. Espectro de magnitud", espectro_magnitud)
cv2.imshow("4. Resultado pasa-bajas", img_baja)
cv2.imshow("5. Resultado pasa-altas", img_alta)

cv2.waitKey(0)
cv2.destroyAllWindows()


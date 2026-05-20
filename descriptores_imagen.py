import cv2
import numpy as np


def dibujar_histograma(histograma, ancho=512, alto=300):
	"""Crea una imagen con barras del histograma para visualizarlo en OpenCV."""
	hist = cv2.normalize(histograma, None, 0, alto - 20, cv2.NORM_MINMAX).flatten()
	canvas = np.zeros((alto, ancho, 3), dtype=np.uint8)
	bin_count = len(hist)
	bin_w = max(1, int(ancho / bin_count))

	for i, v in enumerate(hist):
		x1 = i * bin_w
		y1 = alto - int(v)
		x2 = (i + 1) * bin_w - 1
		y2 = alto - 1
		cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), -1)

	cv2.putText(canvas, "Histograma global (grises)", (10, 25),
				cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
	return canvas


# 1) Cargar imagen (adquisicion)
imagen = cv2.imread("Imagen008.bmp")

if imagen is None:
	print("No se pudo cargar la imagen.")
	exit()

gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

# 2) Descriptor global: histograma de intensidades
hist_global = cv2.calcHist([gris], [0], None, [256], [0, 256])
hist_img = dibujar_histograma(hist_global)

print("DESCRIPTOR GLOBAL")
print("- Tipo: Histograma de grises (256 bins)")
print("- Primeros 20 valores:")
print(hist_global.flatten()[:20])
print("- Suma total de pixeles:", int(np.sum(hist_global)))

# 3) Descriptor local: ORB (keypoints + descriptores)
orb = cv2.ORB_create(nfeatures=400)
keypoints, descriptores = orb.detectAndCompute(gris, None)

# Mostrar solo los keypoints mas fuertes para evitar saturar la imagen
max_keypoints_mostrar = 150
keypoints_ordenados = sorted(keypoints, key=lambda kp: kp.response, reverse=True)
keypoints_filtrados = keypoints_ordenados[:max_keypoints_mostrar]

if len(keypoints_filtrados) > 0:
	_, descriptores_filtrados = orb.compute(gris, keypoints_filtrados)
else:
	descriptores_filtrados = None

imagen_kp = cv2.drawKeypoints(
	imagen,
	keypoints_filtrados,
	None,
	color=(0, 255, 0),
	flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT,
)

print("\nDESCRIPTOR LOCAL")
print("- Tipo: ORB")
print("- Keypoints detectados:", len(keypoints))
print("- Keypoints mostrados:", len(keypoints_filtrados))

if descriptores_filtrados is not None:
	print("- Forma de la matriz de descriptores:", descriptores_filtrados.shape)
	print("  (filas = keypoints, columnas = vector binario ORB)")
else:
	print("- No se generaron descriptores ORB.")

# 4) Visualizacion
cv2.imshow("Imagen original", imagen)
cv2.imshow("Descriptor global: histograma", hist_img)
cv2.imshow("Descriptor local: ORB keypoints", imagen_kp)

print("\nPresiona cualquier tecla en una ventana para cerrar.")
cv2.waitKey(0)
cv2.destroyAllWindows()


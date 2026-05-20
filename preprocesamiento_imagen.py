import cv2
import numpy as np


def a_color(imagen):
    if len(imagen.shape) == 2:
        return cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR)
    return imagen


def etiqueta(imagen, texto):
    imagen = a_color(imagen).copy()
    cv2.putText(
        imagen,
        texto,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return imagen


# Leer la imagen
imagen = cv2.imread("Imagen008.bmp")

# Verificar que la imagen se cargó correctamente
if imagen is None:
    print("No se pudo cargar la imagen.")
    exit()

# Convertir a escala de grises
gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

# Filtros de suavizado
filtro_media = cv2.blur(gris, (5, 5))
filtro_gaussiano = cv2.GaussianBlur(gris, (5, 5), 0)
filtro_mediana = cv2.medianBlur(gris, 5)
filtro_bilateral = cv2.bilateralFilter(gris, 9, 75, 75)

# Filtro de realce
kernel_enfoque = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
])
filtro_enfoque = cv2.filter2D(gris, -1, kernel_enfoque)

# Detección de bordes
bordes_sobel_x = cv2.Sobel(gris, cv2.CV_64F, 1, 0, ksize=3)
bordes_sobel_y = cv2.Sobel(gris, cv2.CV_64F, 0, 1, ksize=3)
bordes_sobel = cv2.magnitude(bordes_sobel_x, bordes_sobel_y)
bordes_sobel = cv2.convertScaleAbs(bordes_sobel)
bordes_laplaciano = cv2.Laplacian(gris, cv2.CV_64F)
bordes_laplaciano = cv2.convertScaleAbs(bordes_laplaciano)
bordes_canny = cv2.Canny(filtro_gaussiano, 50, 150)

# Crear una comparación visual en mosaico
fila_1 = np.hstack([
    etiqueta(imagen, "Original"),
    etiqueta(gris, "Gris"),
    etiqueta(filtro_media, "Media"),
])

fila_2 = np.hstack([
    etiqueta(filtro_gaussiano, "Gaussiano"),
    etiqueta(filtro_mediana, "Mediana"),
    etiqueta(filtro_bilateral, "Bilateral"),
])

fila_3 = np.hstack([
    etiqueta(filtro_enfoque, "Enfoque"),
    etiqueta(bordes_sobel, "Sobel"),
    etiqueta(bordes_laplaciano, "Laplaciano"),
])

fila_4 = np.hstack([
    etiqueta(bordes_canny, "Canny"),
    etiqueta(np.zeros_like(gris), ""),
    etiqueta(np.zeros_like(gris), ""),
])

comparacion = np.vstack([fila_1, fila_2, fila_3, fila_4])

# Mostrar resultados
cv2.imshow("Comparacion de filtros", comparacion)
cv2.imshow("Imagen original", imagen)
cv2.imshow("Escala de grises", gris)
cv2.imshow("Media", filtro_media)
cv2.imshow("Gaussiano", filtro_gaussiano)
cv2.imshow("Mediana", filtro_mediana)
cv2.imshow("Bilateral", filtro_bilateral)
cv2.imshow("Enfoque", filtro_enfoque)
cv2.imshow("Sobel", bordes_sobel)
cv2.imshow("Laplaciano", bordes_laplaciano)
cv2.imshow("Canny", bordes_canny)

cv2.waitKey(0)
cv2.destroyAllWindows()
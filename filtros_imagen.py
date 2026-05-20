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


def asegurar_impar(valor):
    valor = max(1, valor)
    if valor % 2 == 0:
        valor += 1
    return valor


# Leer la imagen
imagen = cv2.imread("Imagen008.bmp")

# Verificar que la imagen se cargó correctamente
if imagen is None:
    print("No se pudo cargar la imagen.")
    exit()

# Ventana de control
cv2.namedWindow("Controles", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Controles", 500, 400)

cv2.createTrackbar("Media", "Controles", 5, 31, lambda x: None)
cv2.createTrackbar("Gaussiano", "Controles", 5, 31, lambda x: None)
cv2.createTrackbar("Mediana", "Controles", 5, 31, lambda x: None)
cv2.createTrackbar("Bilateral D", "Controles", 9, 31, lambda x: None)
cv2.createTrackbar("SigmaColor", "Controles", 75, 200, lambda x: None)
cv2.createTrackbar("SigmaSpace", "Controles", 75, 200, lambda x: None)
cv2.createTrackbar("Canny Bajo", "Controles", 50, 255, lambda x: None)
cv2.createTrackbar("Canny Alto", "Controles", 150, 255, lambda x: None)

while True:
    # Convertir a escala de grises
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)

    # Leer valores de las barras
    media_ksize = asegurar_impar(cv2.getTrackbarPos("Media", "Controles"))
    gauss_ksize = asegurar_impar(cv2.getTrackbarPos("Gaussiano", "Controles"))
    mediana_ksize = asegurar_impar(cv2.getTrackbarPos("Mediana", "Controles"))
    bilateral_d = max(1, cv2.getTrackbarPos("Bilateral D", "Controles"))
    sigma_color = max(1, cv2.getTrackbarPos("SigmaColor", "Controles"))
    sigma_space = max(1, cv2.getTrackbarPos("SigmaSpace", "Controles"))
    canny_bajo = cv2.getTrackbarPos("Canny Bajo", "Controles")
    canny_alto = cv2.getTrackbarPos("Canny Alto", "Controles")

    if canny_alto <= canny_bajo:
        canny_alto = canny_bajo + 1

    # Filtros de suavizado
    filtro_media = cv2.blur(gris, (media_ksize, media_ksize))
    filtro_gaussiano = cv2.GaussianBlur(gris, (gauss_ksize, gauss_ksize), 0)
    filtro_mediana = cv2.medianBlur(gris, mediana_ksize)
    filtro_bilateral = cv2.bilateralFilter(gris, bilateral_d, sigma_color, sigma_space)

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
    bordes_canny = cv2.Canny(filtro_gaussiano, canny_bajo, canny_alto)

    # Crear una comparación visual en mosaico
    fila_1 = np.hstack([
        etiqueta(imagen, "Original"),
        etiqueta(gris, "Gris"),
        etiqueta(filtro_media, f"Media {media_ksize}"),
    ])

    fila_2 = np.hstack([
        etiqueta(filtro_gaussiano, f"Gaussiano {gauss_ksize}"),
        etiqueta(filtro_mediana, f"Mediana {mediana_ksize}"),
        etiqueta(filtro_bilateral, f"Bilateral D={bilateral_d}"),
    ])

    fila_3 = np.hstack([
        etiqueta(filtro_enfoque, "Enfoque"),
        etiqueta(bordes_sobel, "Sobel"),
        etiqueta(bordes_laplaciano, "Laplaciano"),
    ])

    fila_4 = np.hstack([
        etiqueta(bordes_canny, f"Canny {canny_bajo}-{canny_alto}"),
        etiqueta(np.zeros_like(gris), ""),
        etiqueta(np.zeros_like(gris), ""),
    ])

    comparacion = np.vstack([fila_1, fila_2, fila_3, fila_4])

    # Mostrar resultados
    cv2.imshow("Comparacion de filtros", comparacion)
    cv2.imshow("Canny", bordes_canny)

    tecla = cv2.waitKey(30) & 0xFF
    if tecla == 27 or tecla == ord("q"):
        break

cv2.destroyAllWindows()
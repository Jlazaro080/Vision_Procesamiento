import cv2
import numpy as np
import pandas as pd

# Mostrar todos los valores de la matriz sin truncar
np.set_printoptions(threshold=np.inf, linewidth=np.inf)

# Leer la imagen
imagen = cv2.imread("Imagen008.bmp")

if imagen is None:
    print("No se pudo cargar la imagen.")
    exit()

# Mostrar dimensiones de la imagen
print("Forma de la imagen:", imagen.shape)

# Ver la matriz completa de la imagen en escala de grises
gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
print("Matriz en escala de grises:")
print(gris)

# Ver la matriz de la imagen en color
print("Matriz de la imagen en color:")
print(imagen)

# Ver el valor de un pixel específico
fila = 0
columna = 0
print("Pixel en posición [0,0] en color (B, G, R):", imagen[fila, columna])
print("Pixel en posición [0,0] en gris:", gris[fila, columna])

# Recorrer algunos pixeles de la imagen en gris
for i in range(3):
    for j in range(3):
        print("Pixel [", i, ",", j, "] =", gris[i, j])

# Guardar la matriz en escala de grises en Excel
df_gris = pd.DataFrame(gris)
df_gris.to_excel("matriz_gris.xlsx", index=True, header=True)
print("Matriz guardada en: matriz_gris.xlsx")

# Mostrar la imagen original y la versión en gris
cv2.imshow("Original", imagen)
cv2.imshow("Gris", gris)
cv2.waitKey(0)
cv2.destroyAllWindows()
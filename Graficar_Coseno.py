# -*- coding: utf-8 -*-
"""
Created on Mon Jul 21 21:09:19 2025

@author: usuario
"""
import numpy as np
import matplotlib.pyplot as plt

# Crear un rango de valores para el eje x (ángulo en radianes)
# np.linspace(inicio, fin, número_de_puntos) genera un número específico de muestras espaciadas uniformemente
x = np.linspace(0, 10 * np.pi, 1000) # De 0 a 2*pi (un ciclo completo), con 400 puntos

# Calcular los valores correspondientes de y usando la función coseno
y = np.cos(x)

# Crear la gráfica
plt.figure(figsize=(100, 10)) # Opcional: define el tamaño de la figura (ancho, alto en pulgadas)
plt.plot(x, y, label='cos(x)', color='blue') # Grafica x vs y, con una etiqueta y color

# Añadir etiquetas y título
plt.title('Gráfica de la Función Coseno')
plt.xlabel('Ángulo (radianes)')
plt.ylabel('Coseno(x)')

# Añadir una cuadrícula para facilitar la lectura
plt.grid(True)

# Añadir una leyenda para identificar la línea
plt.legend()

# Mostrar la gráfica
plt.show()

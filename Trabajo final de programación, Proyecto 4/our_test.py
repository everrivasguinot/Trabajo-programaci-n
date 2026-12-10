import our_data
import our_data as d
from numpy import argmax, eye, ndarray, polyfit, roots, shape, zeros, array, isclose, sum, zeros_like, gradient, trapezoid, interp, linalg, max, abs
import numpy as np

# Funciones equivalentes de numpy para usar como test de comparación y validación de resultados

def solve_linear_system_numpy(A, b):
    # Resuelve un sistema de ecuaciones lineales Ax = b usando numpy.
    return linalg.solve(A, b)

print("Reparto de cargas (rm, rpi, rpd):", solve_linear_system_numpy(d.matriz_geometria, d.params_masa[1:]))


def polynomial_regression_numpy(x, y, degree=1):
    # Ajusta un polinomio del grado dado usando mínimos cuadrados.
    return polyfit(x, y, deg=degree)

print("Regresión lineal ILS [pendiente, ordenada]:", polynomial_regression_numpy(d.x_ils, d.h_ils, degree=1))


def linear_interpolation_numpy(x, y, x_new):
    # Interpola linealmente valores en x_new dados los puntos de datos (x, y).
    return interp(x_new, x, y)

print("Viento interpolado a 60 m:", linear_interpolation_numpy(d.altitudes_viento, d.velocidad_viento, 60.0))


def integrate_trapezoid_numpy(y, x=None, dx=1.0):
    # Calcula la integral numérica usando la regla del trapecio.
    if x is not None:
        return trapezoid(y, x=x)
    return trapezoid(y, dx=dx)

print("Distancia de frenado:", integrate_trapezoid_numpy(d.velocidad_frenado, x=d.tiempo_frenado))


def differentiate_array_numpy(y, x=None, dx=1.0):
    # Calcula la derivada numérica usando diferencias finitas.
    if x is not None:
        return gradient(y, x)
    return gradient(y, dx)

print("Aceleración máxima:", abs(differentiate_array_numpy(d.velocidad_frenado, x=d.tiempo_frenado)).max())


def polynomial_roots_numpy(coefficients):
    # Encuentra las raíces de un polinomio
    return roots(coefficients)

# Aproximación polinómica (Taylor grado 6 en t=10) de 70*e^(-0.04t) - 1.2t - 15 para poder usar roots
c0 = 70.0 * np.exp(-0.4)
coef_velocidad = [c0*(-0.04)**6/720, c0*(-0.04)**5/120, c0*(-0.04)**4/24, c0*(-0.04)**3/6, c0*(-0.04)**2/2, c0*(-0.04) - 1.2, c0 - 12.0 - 15.0]
raices = polynomial_roots_numpy(coef_velocidad) + 10.0
print("Instante velocidad rodaje (t_taxi):", raices[np.isreal(raices)].real[np.argmin(abs(raices[np.isreal(raices)].real - 10.0))])
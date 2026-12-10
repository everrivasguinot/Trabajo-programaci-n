import numpy as np
import our_data as d
from our_math import * 
###Apartado 1###

#variables de entrada

def load_distribution(A, b):

   c=LU(A, b)
   rm = c[0]  
   rpi = c[1]
   rpd = c[2]
   
   return rm, rpi, rpd


def calibrate_glide_path(A,b, grado=1):

   d = get_aprox_polynome(A,b,grado)
   return d


def decision_height_wind(h_wind, v_wind, x_adj=60, grado=1):

   y_res = get_interp_Lagrange(h_wind, v_wind, x_adj, grado)
   
   return y_res 
   

def taxi_speed_instant(vel, seed=10):

   sol, distance = our_newton_raphson(vel, seed)
   return sol, distance

def deceleration_profile(brake_t, brake_v):

   a = our_derivative_array(brake_t, brake_v)
   max_a = abs(a).max()
   
   confort = np.any(abs(a) > 2.94)
   
   return a, max_a, confort

def runaway_distance(brake_t, brake_v):

   final_distance = our_trapezoid(brake_t,brake_v)
   return final_distance

def braking_energy(brake_t, brake_v, mass=75000.0):

   energy_results =braking_energy_analysis(brake_t, brake_v, mass)

   return energy_results # type = dict
   
### EJECUCIÓN DE FUNCIONES ###

# Apartado 1: Cálculo de la distribución de carga
A = d.matriz_geometria
b = d.params_masa[1:]

rm, rpi, rpd = load_distribution(A, b)
print("Resultados de la distribución de carga:")
print("Reacción en el eje central (rm):", rm)
print("Reacción en el eje delantero (rpi):", rpi)
print("Reacción en el eje trasero (rpd):", rpd)

# Apartado 2: Cálculo de la trayectoria de planeo
A = d.x_ils
b = d.h_ils
polynome = calibrate_glide_path(A, b, grado=1)
print("Polinomio de ajuste para la trayectoria de planeo:", polynome)
# Apartado 3: Cálculo de la altura del viento
h_wind = d.altitudes_viento
v_wind = d.velocidad_viento
wind_height = decision_height_wind(h_wind, v_wind, x_adj=60, grado=1)
print("Altura del viento a 60 m de distancia:", wind_height)
# Apartado 4: Cálculo de la velocidad instantánea del taxi
vel = d.velocidad
seed = 10
sol, distance = taxi_speed_instant(vel, seed=10)
print("Velocidad instantánea del taxi:", sol)
print("Distancia recorrida:", distance)

# Apartado 5: Cálculo del perfil de desaceleración
brake_t = d.tiempo_frenado
brake_v = d.velocidad_frenado
a, max_a, confort = deceleration_profile(brake_t, brake_v)

print("Aceleración máxima:", max_a)
print("|a| < 2.94 m/s²)?", not confort)
# Apartado 6: Cálculo de la distancia de frenado
final_distance = runaway_distance(brake_t, brake_v)
print("Distancia de frenado:", final_distance)
# Apartado 7: Cálculo de la energía de frenado
mass = d.params_masa[1]/9.81
energy_results = braking_energy(brake_t, brake_v, mass)
print(energy_results)

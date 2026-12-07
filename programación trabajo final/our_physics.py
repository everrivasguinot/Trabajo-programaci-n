import numpy as np
from our_data import *
from our_math import * 
###Apartado 1###
params_masa = params_masa[1:]
A = matriz_geometria
c=LU(matriz_geometria,params_masa)
rm = c[0]  
rpi = c[1]
rpd = c[2]
print(f"carga centro: {rm}N carga izquierda: {rpi}N  carga derecha: {rpd}N")

###Apartado 2###
d = get_aprox_polynome(x_ils,h_ils,1)
n = d[0]
m = d[1]
print("punto de corte con y:",n,"pendiente:",m)

###Apartado 3###
print("Velocidad del viento en altitud de decisión:",get_interp_Lagrange(altitudes_viento,velocidad_viento,60,1),"m/s")
altitud_60m = get_interp_Lagrange(altitudes_viento,velocidad_viento,60,1)

###Apartado 4###

def velocidad(x):
   return 70.0*np.exp(-0.04*x) - 1.2*x - 15.0

raiz,ultima_dx = (our_newton_raphson(velocidad,10))
print ("La raiz es:",raiz)

###Apartado 5###
a = our_derivative_array(tiempo_frenado, velocidad_frenado)



print("aceleración máx:",abs(a).max(), "m/s^2")
print( np.any(abs(a) > 2.94)) 

###Apartado 6###
print("distancia recorrida desde touchdown hasta v=0:",our_trapezoid (tiempo_frenado,velocidad_frenado),"m")



res =braking_energy_analysis(tiempo_frenado, velocidad_frenado, masa=75000.0)

print(res)

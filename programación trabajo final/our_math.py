from numpy import argmax, eye, ndarray, polyfit, roots, shape, zeros, array, isclose, sum, zeros_like, gradient, trapezoid, interp, linalg, max, abs
import numpy as np

def our_dot(A,B):

    if A.ndim != 1 or B.ndim != 1:
        raise ValueError("A y B deben ser vectores unidimensionales")
    if A.shape[0] != B.shape[0]:
        raise ValueError("A y B deben tener la misma longitud")

    result = 0
    for i in range(A.shape[0]):
        result += A[i] * B[i]
    return result

def our_matmul(A,B):
    A = A[None, :] if A.ndim == 1 else A
    B = B[:, None] if B.ndim == 1 else B

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A y B deben ser matrices bidimensionales")
    if A.shape[1] != B.shape[0]:
        raise ValueError("El número de columnas de A debe ser igual al número de filas de B")

    result = zeros((A.shape[0], B.shape[1]))
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            result[i,j] = our_dot(A[i,:], B[:,j])
    return result


def our_cond(A):
    A = array(A, dtype=float)
    N = len(A)
    
    # 1. Calculamos la inversa de A usando tu propio our_Gauss
    I = eye(N)          # Matriz identidad de tamaño NxN
    A_inv = zeros((N, N))
    
    for j in range(N):
        # Resolvemos A * x = columna_j_de_la_identidad
        A_inv[:, j] = our_Gauss(A, I[:, j])
        
    # 2. Calculamos la norma infinito de A y de A_inv
    # (Suma de valores absolutos por fila, y nos quedamos con la fila más grande)
    norm_A = max(sum(abs(A), axis=1))
    norm_A_inv = max(sum(abs(A_inv), axis=1))
    
    # 3. Definición matemática: K(A) = ||A|| * ||A^-1||
    return norm_A * norm_A_inv


def diagnose_system(A, b):
    A = array(A, dtype=float)
    b = array(b, dtype=float)
    
    # 1. Calculamos K inicial con tu Gauss con pivoteo
    k_initial = our_cond(A)
    
    # 2. Intentamos recondicionar escalando filas
    max_filas = max(abs(A), axis=1, keepdims=True)
    max_filas[max_filas == 0] = 1.0
    
    A_esc = A / max_filas
    b_esc = b / max_filas.flatten()
    k_esc = our_cond(A_esc)
    
    if k_esc < k_initial:
        print(f"Sistema recondicionado (escalado). Nuevo K(A): {k_esc:.2e}")
        A_use, b_use, k_final = A_esc, b_esc, k_esc
    else:
        A_use, b_use, k_final = A, b, k_initial

    # 3. Guía de decisión para tus métodos
    if k_final > 1e5:
        print("ALERTA (K > 10^5): Sistema mal condicionado.")
        print("-> Usa SOLO our_Gauss (tiene pivoteo). Evita LU (sin pivoteo) y Jacobi (no convergerá a tiempo).")
    elif k_final > 1e2:
        print("AVISO (K moderado): Usa our_Gauss o LU. Jacobi puede tardar muchas iteraciones.")
    else:
        print("OK (K bajo): Sistema bien condicionado. Puedes usar Gauss, LU o Jacobi.")
        
    return A_use, b_use

def our_Gauss(A,b):

    A = array(A, dtype=float)  # .copy() ?
    b = array(b, dtype=float)


    N = len(b)
    x = zeros(N)

    for i in range(0, N):

        # 1. Buscamos en qué fila (desde i hacia abajo) está el número más grande en valor absoluto
        max_fila = i + argmax(abs(A[i:, i]))         # <--- NUEVO
        # 2. Intercambiamos la fila actual (i) con esa fila en A y en b
        A[[i, max_fila]] = A[[max_fila, i]]                # <--- NUEVO
        b[[i, max_fila]] = b[[max_fila, i]]                # <--- NUEVO

        for k in range(i+1, N):
            c = A[k,i]/A[i,i]
            A[k,:] = A[k,:]-c*A[i,:]
            b[k] = b[k] - c*b[i]
    for i in range(N-1, -1, -1):
        x[i] = (b[i] - our_dot(A[i, (i+1):N], x[(i+1):N]))/A[i,i]
    return x

def LU(A, b, choose="solve"):
    #Metodo LU para resolver sistemas de ecuaciones
    
    if shape(A)[0] != shape(A)[1]:
        raise ValueError("La matriz A no es cuadrada")

    N = shape(A)[0]

    L = eye(N)
    U = zeros((N, N))

    for i in range(N):
        for j in range(i, N):
            U[i,j] = A[i,j] - our_dot(L[i,:i], U[:i,j])
        for j in range(i+1, N):
            L[j,i] = (A[j,i] - our_dot(L[j,:i], U[:i,i]))/U[i,i]

    if choose == "get_LU":
        return L, U

    y = zeros(N)
    x = zeros(N)

    for i in range(N):
        y[i] = (b[i] - our_dot(L[i,:i], y[:i]))/L[i,i]

    for i in range(N-1, -1, -1):
        x[i] = (y[i] - our_dot(U[i,(i+1):N], x[(i+1):N]))/U[i,i]

    return x
    
def our_Jacobi(A, b, tol=1e-10, max_iter=1000):
    A = array(A, dtype=float)
    b = array(b, dtype=float)
    N = len(b)
    x = zeros(N)                       # solución inicial: todo ceros

    for it in range(max_iter):
        x_new = zeros(N)

        for i in range(N):
            suma = our_dot(A[i, :i], x[:i]) + our_dot(A[i, i+1:], x[i+1:])
            x_new[i] = (b[i] - suma) / A[i, i]

        error = abs(x_new - x).max()   # cuánto ha cambiado
        x = x_new

        if error < tol:                # ya casi no cambia: paramos
            break

    return x


def our_Vandermonde(vector, n_cols):
    n_cols = n_cols + 1 # Para que el grado del polinomio sea n_cols-1, necesitamos n_cols coeficientes
    vandermonde_matrix = array([[j**i for i in range(n_cols)] for j in vector])
    return vandermonde_matrix

def get_aprox_polynome(x, y, poly_degree):

    if len(x) != len(y):
        raise ValueError("Los vectores x e y deben tener la misma longitud")
    if poly_degree < 0:
        raise ValueError("El grado del polinomio debe ser un número entero no negativo")
    if poly_degree >= len(x):
        raise ValueError("El grado del polinomio debe ser menor que el número de puntos de datos")

    V = our_Vandermonde(x, poly_degree)

    A = our_matmul(V.T, V)
    b = our_matmul(V.T, y).ravel()  # Aseguramos que b sea un vector unidimensional

    c = our_Gauss(A, b)
    return c


def get_interpolated_value(v1: ndarray, v2: ndarray, x: float):

    if len(v1) != len(v2):
        raise ValueError("Los vectores x e y deben tener la misma longitud")
    if len(v1) < 2:
        raise ValueError("Se necesitan al menos dos puntos para interpolar")

    closest = float('inf')
    index = -1

    for i in range(len(v1)):
        new_closest = abs(v1[i] - x)
        if new_closest < closest:
            closest = new_closest
            index = i

    if v1[index] == x:
        raise ValueError("El valor x coincide con un punto de datos, no se puede interpolar")

    # Si el punto más cercano está a la derecha de x (y no es el primero), cogemos el anterior
    # O si es el último elemento del vector, estamos obligados a coger el anterior
    if (v1[index] > x and index > 0) or index == len(v1) - 1:
        closest_pairs = [(v1[index - 1], v2[index - 1]), (v1[index], v2[index])]
    else:
        closest_pairs = [(v1[index], v2[index]), (v1[index + 1], v2[index + 1])]


    m = (closest_pairs[1][1] - closest_pairs[0][1]) / (closest_pairs[1][0] - closest_pairs[0][0])
    n = closest_pairs[0][1] - m * closest_pairs[0][0]
    y = m*x + n

    return y

def sort_list(input_list: list) -> list:
    # Usamos inf como tope final para que siempre haya un elemento mayor
    ordered_list = [float('inf')]
    
    for i in range(len(input_list)):
        for j in range(len(ordered_list)):
            if input_list[i] < ordered_list[j]:
                ordered_list.insert(j, input_list[i])
                break  # Detenemos el bucle interno tras insertar el elemento
                
    # Quitamos el infinito del final antes de devolver la lista
    ordered_list.pop()
    return ordered_list

def lagrange_frac(known_vals_X: ndarray, wanted_x: float, process_x: float):

    result = 1.0
    
    for i in known_vals_X:
        if i != process_x:
            result = result * (wanted_x - i)/(process_x - i)

    return result
    

def get_interp_Lagrange(known_vals_x: ndarray, known_vals_y: ndarray, wanted_x: float, poly_deg = None):

    if len(known_vals_x) != len(known_vals_y):
        raise ValueError ("Los arrays de datos tienen que medir lo mismo")

    
    if poly_deg is not None:

        if poly_deg + 1 > len(known_vals_x):
            raise ValueError ("No se puede usar un polinomio de mayor grado que el número de puntos")

        if poly_deg < 0:
            raise ValueError ("El grado del polinomio no puede ser menor que 0")


        
        poly_deg = poly_deg + 1

        # Buscamos los poly_deg puntos mas cercanos

        selected_indexes = [] # len(selected_indexes) = poly_deg
        distances_with_index = []
        distances = []


        for i in range(0, len(known_vals_x)):
            
            dist = abs(known_vals_x[i] - wanted_x)
            distances_with_index.append((dist, i))
            distances.append(dist)

        distances = sort_list(distances)

        for i in range(0, len(distances)):
            for j in range(0, poly_deg):
                if distances_with_index[i][0] == distances[j]:
                    if len(selected_indexes) < poly_deg:
                        selected_indexes.append(i)
                    break

        new_vals_x = []
        new_vals_y = []
        for i in selected_indexes:
            new_vals_x.append(known_vals_x[i])
            new_vals_y.append(known_vals_y[i])

        return get_interp_Lagrange(array(new_vals_x), array(new_vals_y), wanted_x)   

    lagrange_frac_results = []

    for i in known_vals_x:
        lagrange_frac_results.append(lagrange_frac(known_vals_x, wanted_x, i))
        

    Li = sum(lagrange_frac_results)

    if not isclose(Li, 1.0): 
        raise ValueError("La suma de los polinomios base debe ser siempre 1")
        
    y_of_wanted_x = 0

    for i in range(0, len(known_vals_x)):
        y_of_wanted_x = y_of_wanted_x + lagrange_frac_results[i] * known_vals_y[i]

    return y_of_wanted_x

# Pruebas para comprobar que funciona para diferentes datos

def our_trapezoid(known_vals_x: ndarray, known_vals_y: ndarray):

    if len(known_vals_x) != len(known_vals_y):
        raise ValueError ("Deben tener el mismo número de elementos")
    if len(known_vals_x) < 2  or len(known_vals_y) < 2:
        raise ValueError ("Debe haber al menos dos puntos para poder integrar")

    integral_res = 0

    for i in range(0, len(known_vals_x)-1):
        integral_res = integral_res + float((known_vals_x[i+1] - known_vals_x[i])*((known_vals_y[i+1] + known_vals_y[i])/2))

    return integral_res

def our_trapezoid_slicing(known_vals_x: ndarray, known_vals_y: ndarray):

    if len(known_vals_x) != len(known_vals_y):
        raise ValueError("Deben tener el mismo número de elementos")
    if len(known_vals_x) < 2:
        raise ValueError("Debe haber al menos dos puntos para poder integrar")

    # 1. Calculamos el ancho (base) de todos los trapecios a la vez
    dx = known_vals_x[1:] - known_vals_x[:-1]

    # 2. Calculamos la altura media de todos los trapecios a la vez
    y_avg = (known_vals_y[1:] + known_vals_y[:-1]) / 2

    # 3. Multiplicamos base * altura de cada trapecio y sumamos el resultado
    return float(sum(dx * y_avg))



def our_simpson(known_vals_x: ndarray, known_vals_y: ndarray):

    if len(known_vals_x) != len(known_vals_y):
        raise ValueError("Deben tener el mismo número de elementos")
    if len(known_vals_x) < 3:
        raise ValueError("Debe haber al menos tres puntos para poder integrar")

    # Utilizamos la fórmula que devuelve el área de una parábola sabiendo 3 de sus puntos

    integral_res = 0.0
    n = len(known_vals_x)

    # Bucle de 2 en 2 para ir calculando cada parábola (3 puntos por vuelta)
    for i in range(0, n - 2, 2):
        h1 = known_vals_x[i + 1] - known_vals_x[i]
        h2 = known_vals_x[i + 2] - known_vals_x[i + 1]

        w0 = 2 - (h2 / h1)
        w1 = ((h1 + h2) ** 2) / (h1 * h2)
        w2 = 2 - (h1 / h2)

        area_parabola = ((h1 + h2) / 6.0) * (w0 * known_vals_y[i] + w1 * known_vals_y[i + 1]+ w2 * known_vals_y[i + 2])
        integral_res = integral_res + float(area_parabola)

    # Si sobran dos puntos al final, usamos trapezoid para cerrar
    final_area = 0
    if len(known_vals_x) % 2 == 0:
        final_area = our_trapezoid(known_vals_x[-2:], known_vals_y[-2:])

    return integral_res + final_area


def our_derivative_func(f, x, h=1e-8):
    return (f(x+h) - f(x-h))/(2*h)

def our_derivative_array(x, y):
    # Paso 0: Crear el array donde guardaremos los resultados
    dy = zeros_like(y, dtype=float)
    
    # Paso 1: Primer punto (índice 0) -> Diferencia adelantada
    dy[0] = (y[1] - y[0]) / (x[1] - x[0])
    
    # Paso 2: Puntos del medio -> Diferencia centrada
    dy[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])
    
    # Paso 3: Último punto (índice -1) -> Diferencia atrasada
    dy[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])
    
    return dy


def our_newton_raphson(f, seed):
    n_iter = 0
    x, dx = seed, 1
    
    while abs(dx) > 1e-15 and n_iter < 100:
    
        dx = - f(x) / our_derivative_func(f,x)
    
        x = x + dx
    
        n_iter += 1
    
    return x, dx

def our_bisection(f, a, b, tol=1e-6, max_iter=100):
    # 1. Verificar cambio de signo (Teorema de Bolzano)
    if f(a) * f(b) >= 0:
        raise ValueError("La función debe tener signos opuestos en 'a' y 'b'.")

    for iteration in range(1, max_iter + 1):
        # 2. Calcular punto medio
        c = (a + b) / 2
        fc = f(c)
        error = (b - a) / 2

        # 3. Comprobar si encontramos la raíz o alcanzamos la tolerancia
        if fc == 0 or error < tol:
            return c, iteration

        # 4. Actualizar el intervalo según el cambio de signo
        if f(a) * fc < 0:
            b = c
        else:
            a = c

    return (a + b) / 2, max_iter




def numpy_selection(
    metodo=None,
    A=None,
    b=None,
    x=None,
    y=None,
    grado=1,
    x_nuevo=None,
    dx=1.0,
    coeficientes=None,
):
    """Ejecuta distintas operaciones numéricas usando exclusivamente NumPy

    según el valor del parámetro 'metodo'.
    """
    if metodo is None:
        raise ValueError("Debes indicar qué 'metodo' quieres ejecutar.")

    # 1. Resolución de sistemas lineales: A * x = b
    if metodo == "sistema_lineal":
        if A is None or b is None:
            raise ValueError(
                "Para 'sistema_lineal' necesitas pasar 'A' y 'b'."
            )
        return linalg.solve(A, b)

    # 2. Regresión lineal (o polinómica) por mínimos cuadrados
    elif metodo == "regresion":
        if x is None or y is None:
            raise ValueError("Para 'regresion' necesitas pasar 'x' e 'y'.")
        # Devuelve los coeficientes [pendiente, ordenada] si grado=1
        return polyfit(x, y, deg=grado)

    # 3. Interpolación lineal
    elif metodo == "interpolacion":
        if x is None or y is None or x_nuevo is None:
            raise ValueError(
                "Para 'interpolacion' necesitas pasar 'x', 'y' y 'x_nuevo'."
            )
        return interp(x_nuevo, x, y)

    # 4. Integración numérica (Regla del trapecio)
    elif metodo == "integracion":
        if y is None:
            raise ValueError(
                "Para 'integracion' necesitas al menos 'y' (y opcionalmente"
                " 'x' o 'dx')."
            )
        # Nota: En versiones antiguas de NumPy (< 2.0) se llamaba np.trapz
        if x is not None:
            return trapezoid(y, x=x)
        return trapezoid(y, dx=dx)

    # 5. Derivación numérica (Diferencias finitas)
    elif metodo == "derivacion":
        if y is None:
            raise ValueError(
                "Para 'derivacion' necesitas al menos 'y' (y opcionalmente 'x'"
                " o 'dx')."
            )
        if x is not None:
            return gradient(y, x)
        return gradient(y, dx)

    # 6. Resolución de ecuación no lineal (Raíces de un polinomio)
    elif metodo == "no_lineal":
        if coeficientes is None:
            raise ValueError(
                "Para 'no_lineal' necesitas pasar 'coeficientes' (de mayor a"
                " menor grado)."
            )
        return roots(coeficientes)

    else:
        raise ValueError(f"Método '{metodo}' no reconocido.")


# Datos para Derivacion e Integracion ( Dinamica de frenado )
tiempo_frenado = np.linspace (0, 35, 1000) # [s]
# Perfil de velocidad [m/s]
velocidad_frenado = 70.0 * np.exp ( -0.04 * tiempo_frenado ) -1.2* tiempo_frenado
velocidad_frenado [ velocidad_frenado < 0] = 0
params_masa = np. array ([18.5 , 75000 * 9.81 , 13600000.0 , 0.0])

def braking_energy_analysis(tiempo, velocidad, masa):
    """
    Analiza la dinámica energética del frenado (roll-out):
    1. Calcula la aceleración instantánea (reutilizando our_derivative_array).
    2. Obtiene la energía cinética inicial y su evolución [MJ].
    3. Calcula la potencia instantánea y su pico térmico máximo [MW].
    4. Valida el Teorema del Trabajo y la Energía mediante integración.
    """
    # 1. Aceleración instantánea [m/s^2]
    acceleration = our_derivative_array(tiempo, velocidad)

    # 2. Energía cinética en cada instante [MJ]
    kinetic_energy_MJ = (0.5 * masa * (velocidad ** 2)) / 1e6
    initial_energy_MJ = float(kinetic_energy_MJ[0])

    # 3. Potencia instantánea disipada por frenos y reversas [MW]
    power_MW = (masa * abs(acceleration) * velocidad) / 1e6

    # 4. Pico máximo de potencia y el segundo exacto en que ocurre
    peak_idx = int(argmax(power_MW))
    peak_power_MW = float(power_MW[peak_idx])
    peak_time = float(tiempo[peak_idx])

    # 5. Trabajo total disipado integrando P(t) con vuestro trapecio vectorizado [MJ]
    dissipated_work_MJ = float(our_trapezoid_slicing(tiempo, power_MW))

    # 6. Error relativo porcentual respecto a la energía teórica inicial
    relative_error = float(abs(initial_energy_MJ - dissipated_work_MJ) / initial_energy_MJ * 100.0)

    return {
        "initial_energy": initial_energy_MJ,
        "peak_power": peak_power_MW,
        "peak_time": peak_time,
        "relative_error": relative_error,
    }


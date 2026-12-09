import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider

# Importamos tus datos y tu librería matemática
from our_data import (
    params_masa,
    matriz_geometria,
    x_ils,
    h_ils,
    altitudes_viento,
    velocidad_viento,
    tiempo_frenado,
    velocidad_frenado,
)
from our_math import (
    LU,
    get_aprox_polynome,
    get_interp_Lagrange,
    our_newton_raphson,
    our_derivative_array,
    our_trapezoid_slicing,
    braking_energy_analysis,
)


def calcular_resultados():
    """Ejecuta todos los cálculos numéricos de los 6 apartados del proyecto 4."""
    # 1. Sistema Lineal: Reparto de cargas en trenes
    b_cargas = params_masa[1:]
    cargas = LU(matriz_geometria, b_cargas)
    rm, rpi, rpd = float(cargas[0]), float(cargas[1]), float(cargas[2])

    # 2. Regresión Lineal: Senda de planeo ILS (h = n + m*x)
    coef_ils = get_aprox_polynome(x_ils, h_ils, 1)
    n_ils, m_ils = float(coef_ils[0]), float(coef_ils[1])
    # Ángulo de descenso positivo respecto a la horizontal
    angulo_descenso = float(np.degrees(np.arctan(abs(m_ils))))

    # 3. Interpolación 1D: Viento en Altura de Decisión (60 m)
    h_decision = 60.0
    viento_60m = float(
        get_interp_Lagrange(altitudes_viento, velocidad_viento, h_decision, 1)
    )

    # 4. Ecuación No Lineal: Instante de velocidad de rodaje (V_taxi = 15 m/s)
    v_taxi_defecto = 15.0
    f_taxi = lambda t: 70.0 * np.exp(-0.04 * t) - 1.2 * t - v_taxi_defecto
    t_taxi, _ = our_newton_raphson(f_taxi, 10.0)
    t_taxi = float(t_taxi)

    # 5. Derivación Numérica 1D: Perfil de desaceleración
    aceleracion = our_derivative_array(tiempo_frenado, velocidad_frenado)
    desacel_max = float(np.max(np.abs(aceleracion)))
    limite_confort = 0.3 * 9.81  # ~2.943 m/s^2
    supera_limite = bool(np.any(np.abs(aceleracion) > limite_confort))

    # 6. Integración Numérica 1D: Distancia de pista consumida (vectorizada)
    distancia_pista = float(
        our_trapezoid_slicing(tiempo_frenado, velocidad_frenado)
    )

    # Extra energético de tu librería
    energia = braking_energy_analysis(
        tiempo_frenado, velocidad_frenado, masa=75000.0
    )

    return {
        "rm": rm,
        "rpi": rpi,
        "rpd": rpd,
        "n_ils": n_ils,
        "m_ils": m_ils,
        "angulo_descenso": angulo_descenso,
        "h_decision": h_decision,
        "viento_60m": viento_60m,
        "v_taxi_defecto": v_taxi_defecto,
        "t_taxi": t_taxi,
        "aceleracion": aceleracion,
        "desacel_max": desacel_max,
        "limite_confort": limite_confort,
        "supera_limite": supera_limite,
        "distancia_pista": distancia_pista,
        "energia": energia,
    }


def imprimir_evaluacion_fisica(res):
    """Imprime en consola la evaluación física exigida en los criterios."""
    print("=" * 65)
    print("EVALUACIÓN TÉCNICA DE ATERRIZAJE Y FRENADO (PROYECTO 4)")
    print("=" * 65)
    print(
        f"1. Reparto de cargas: Morro = {res['rm']:.2f} N | "
        f"Principal Izq = {res['rpi']:.2f} N | Principal Der = {res['rpd']:.2f} N"
    )
    print(
        f"   -> El tren principal soporta el "
        f"{((res['rpi'] + res['rpd']) / (res['rm'] + res['rpi'] + res['rpd'])) * 100:.1f}% "
        "del peso total, lo que es estructuralmente adecuado."
    )
    desviacion_oaci = abs(res["angulo_descenso"] - 3.0)
    print(
        f"2. Senda ILS: Pendiente m = {res['m_ils']:.5f} | "
        f"Ángulo de descenso = {res['angulo_descenso']:.2f}° (OACI ~ 3.00°)"
    )
    print(
        f"   -> Desviación respecto a normativa OACI: {desviacion_oaci:.2f}° "
        f"({'DENTRO de tolerancia' if desviacion_oaci < 0.3 else 'FUERA de tolerancia'})."
    )
    print(
        f"3. Viento cruzado a {res['h_decision']:.0f} m (DH): "
        f"{res['viento_60m']:.2f} m/s ({res['viento_60m'] * 1.94384:.1f} nudos)."
    )
    print(
        f"4. Tiempo hasta velocidad de rodaje ({res['v_taxi_defecto']:.0f} m/s): "
        f"t_taxi = {res['t_taxi']:.2f} s."
    )
    print(
        f"5. Desaceleración máxima: {res['desacel_max']:.2f} m/s² "
        f"(Límite confort 0.3g = {res['limite_confort']:.2f} m/s²)."
    )
    if res["supera_limite"]:
        print(
            "   -> ALERTA DE CONFORT: Se supera puntualmente el umbral de 0.3g "
            "al inicio del frenado (reversas + frenos máximos)."
        )
    else:
        print("   -> CONFORT ÓPTIMO: La desaceleración no supera 0.3g.")
    print(
        f"6. Distancia total de frenado hasta V=0: {res['distancia_pista']:.2f} m."
    )
    print(
        f"   -> Energía cinética inicial disipada: {res['energia']['initial_energy']:.2f} MJ "
        f"(Pico térmico: {res['energia']['peak_power']:.2f} MW en t = {res['energia']['peak_time']:.2f} s)."
    )
    print("=" * 65)


def iniciar_dashboard():
    res = calcular_resultados()
    imprimir_evaluacion_fisica(res)

    # Aumento global del tamaño de fuente para etiquetas de ejes, ticks y leyendas
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12.5,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 11.5,
    })

    # Configuración de la ventana única (ligeramente ampliada para dar aire al texto grande)
    fig = plt.figure(figsize=(14.5, 8.2))
    fig.canvas.manager.set_window_title(
        "Dashboard Telemetría - Aterrizaje y Frenado (proyecto 4)"
    )
    plt.subplots_adjust(left=0.31, right=0.96, top=0.92, bottom=0.14)

    # Panel lateral izquierdo: Selector de vistas (RadioButtons)
    ax_radio = plt.axes([0.025, 0.70, 0.24, 0.21], facecolor="#f0f4f8")
    ax_radio.set_title("Fase de Maniobra", fontweight="bold", fontsize=13)
    radio = RadioButtons(
        ax_radio, ("Aproximación", "Atmósfera", "Frenado"), active=0
    )
    # Aumentar tamaño de letra de las opciones del RadioButtons
    for lbl in radio.labels:
        lbl.set_fontsize(12.5)
        lbl.set_fontweight("bold")

    # Panel lateral izquierdo: Cuadro de resultados numéricos ampliado
    ax_texto = plt.axes([0.02, 0.08, 0.255, 0.57], facecolor="#f8f9fa")
    ax_texto.set_xticks([])
    ax_texto.set_yticks([])
    ax_texto.set_title("Resultados Numéricos", fontweight="bold", fontsize=13)
    texto_info = ax_texto.text(
        0.04,
        0.96,
        "",
        transform=ax_texto.transAxes,
        va="top",
        ha="left",
        fontsize=11.0,
        linespacing=1.35,
        family="monospace",
        clip_on=True,
    )

    # Slider interactivo en la zona inferior (visible en la vista Frenado)
    ax_slider = plt.axes([0.42, 0.04, 0.48, 0.035], facecolor="#e9ecef")
    slider_vtaxi = Slider(
        ax=ax_slider,
        label="V_taxi objetivo [m/s] ",
        valmin=5.0,
        valmax=30.0,
        valinit=res["v_taxi_defecto"],
        valstep=0.5,
    )
    slider_vtaxi.label.set_fontsize(12.5)
    slider_vtaxi.valtext.set_fontsize(12.5)

    # Contenedor para gestionar los ejes dinámicos de la zona principal
    ejes_activos = []

    def limpiar_area_principal():
        for ax in ejes_activos:
            ax.remove()
        ejes_activos.clear()

    def dibujar_aproximacion():
        limpiar_area_principal()
        ax_slider.set_visible(False)

        ax = fig.add_axes([0.34, 0.14, 0.61, 0.77])
        ejes_activos.append(ax)

        # Datos dispersos del radar ILS y recta ajustada
        ax.scatter(
            x_ils,
            h_ils,
            color="#4a90e2",
            alpha=0.55,
            s=22,
            label="Telemetría Radar ILS (con ruido)",
        )
        h_recta = res["m_ils"] * x_ils + res["n_ils"]
        ax.plot(
            x_ils,
            h_recta,
            color="#d9534f",
            linewidth=2.5,
            label=f"Ajuste Mínimos Cuadrados (γ = {res['angulo_descenso']:.2f}°)",
        )

        # Referencia teórica OACI 3 grados
        h_oaci = -np.tan(np.radians(3.0)) * x_ils + 15.0
        ax.plot(
            x_ils,
            h_oaci,
            "--",
            color="#2ca02c",
            linewidth=1.8,
            label="Senda Ideal OACI (3.00°)",
        )

        ax.set_title(
            "Calibración de la Senda de Planeo ILS (Aproximación)",
            fontsize=14.5,
            fontweight="bold",
        )
        ax.set_xlabel("Distancia longitudinal a umbral de pista x [m]", fontsize=12.5)
        ax.set_ylabel("Altitud h [m]", fontsize=12.5)
        ax.grid(True, linestyle=":", alpha=0.7)
        ax.legend(loc="upper right", fontsize=11.5)

        # Anotación directa sobre la gráfica
        ax.text(
            0.04,
            0.12,
            f"Ángulo real descenso: γ = {res['angulo_descenso']:.2f}°\n"
            f"Ecuación: h(x) = {res['m_ils']:.4f}·x + {res['n_ils']:.2f}",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
            fontsize=12.0,
        )

        # Actualizar panel lateral
        texto_info.set_text(
            "1. REPARTO DE CARGAS\n"
            "----------------------\n"
            f"Morro (Rm): {res['rm']/1000:6.2f} kN\n"
            f"Izq (Rpi):  {res['rpi']/1000:6.2f} kN\n"
            f"Der (Rpd):  {res['rpd']/1000:6.2f} kN\n\n"
            "2. SENDA ILS\n"
            "----------------------\n"
            f"Pendiente m: {res['m_ils']:.5f}\n"
            f"Corte y (n): {res['n_ils']:.2f} m\n"
            f"Ángulo γ:    {res['angulo_descenso']:.2f}°\n"
            f"Ref. OACI:   3.00°"
        )
        fig.canvas.draw_idle()

    def dibujar_atmosfera():
        limpiar_area_principal()
        ax_slider.set_visible(False)

        ax = fig.add_axes([0.35, 0.14, 0.60, 0.77])
        ejes_activos.append(ax)

        ax.plot(
            velocidad_viento,
            altitudes_viento,
            "o-",
            color="#1f77b4",
            linewidth=2.2,
            label="Perfil Capa Límite (Sonda)",
        )
        ax.scatter(
            [res["viento_60m"]],
            [res["h_decision"]],
            color="red",
            s=100,
            zorder=5,
            label=f"Altura Decisión (60 m): {res['viento_60m']:.2f} m/s",
        )
        ax.axhline(
            res["h_decision"], color="red", linestyle="--", alpha=0.5
        )
        ax.axvline(
            res["viento_60m"], color="red", linestyle="--", alpha=0.5
        )

        ax.set_title(
            "Perfil de Viento Cruzado e Interpolación en Altura de Decisión",
            fontsize=14.5,
            fontweight="bold",
        )
        ax.set_xlabel("Velocidad del viento cruzado [m/s]", fontsize=12.5)
        ax.set_ylabel("Altitud [m]", fontsize=12.5)
        ax.grid(True, linestyle=":", alpha=0.7)
        ax.legend(loc="lower right", fontsize=11.5)

        ax.text(
            0.05,
            0.84,
            f"Altura de Decisión (DH): {res['h_decision']:.0f} m\n"
            f"Viento interpolado: {res['viento_60m']:.2f} m/s",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor="#fff5f5", edgecolor="red"),
            fontsize=12.0,
        )

        texto_info.set_text(
            "3. INTERPOLACIÓN 1D\n"
            "----------------------\n"
            f"Altitud DH: {res['h_decision']:6.1f} m\n"
            f"Viento DH:  {res['viento_60m']:6.2f} m/s\n"
            f"En nudos:   {res['viento_60m']*1.94384:6.1f} kt\n\n"
            "1. CARGAS EN TREN\n"
            "----------------------\n"
            f"Morro (Rm): {res['rm']/1000:6.2f} kN\n"
            f"Izq (Rpi):  {res['rpi']/1000:6.2f} kN\n"
            f"Der (Rpd):  {res['rpd']/1000:6.2f} kN"
        )
        fig.canvas.draw_idle()

    def dibujar_frenado(v_taxi_actual=None):
        if v_taxi_actual is None:
            v_taxi_actual = slider_vtaxi.val

        limpiar_area_principal()
        ax_slider.set_visible(True)

        f_dyn = lambda t: 70.0 * np.exp(-0.04 * t) - 1.2 * t - v_taxi_actual
        t_taxi_dyn, _ = our_newton_raphson(f_dyn, 10.0)
        t_taxi_dyn = float(t_taxi_dyn)

        ax_vel = fig.add_axes([0.35, 0.56, 0.60, 0.35])
        ax_acc = fig.add_axes([0.35, 0.15, 0.60, 0.33])
        ejes_activos.extend([ax_vel, ax_acc])

        ax_vel.plot(
            tiempo_frenado,
            velocidad_frenado,
            color="#0b5394",
            linewidth=2.4,
            label="Velocidad aeronave V(t)",
        )
        ax_vel.fill_between(
            tiempo_frenado,
            velocidad_frenado,
            color="#6fa8dc",
            alpha=0.35,
            label=f"Distancia integrada S = {res['distancia_pista']:.1f} m",
        )
        ax_vel.scatter(
            [t_taxi_dyn],
            [v_taxi_actual],
            color="#d9534f",
            s=90,
            zorder=5,
            label=f"t_taxi (Newton-Raphson) = {t_taxi_dyn:.2f} s",
        )
        ax_vel.axhline(v_taxi_actual, color="#d9534f", linestyle=":", alpha=0.7)
        ax_vel.axvline(t_taxi_dyn, color="#d9534f", linestyle=":", alpha=0.7)
        ax_vel.set_title(
            "Dinámica de Frenado en Pista (Roll-out)",
            fontsize=14.5,
            fontweight="bold",
        )
        ax_vel.set_ylabel("Velocidad [m/s]", fontsize=12.5)
        ax_vel.grid(True, linestyle=":", alpha=0.7)
        ax_vel.legend(loc="upper right", fontsize=11.0)

        ax_acc.plot(
            tiempo_frenado,
            res["aceleracion"],
            color="#e67e22",
            linewidth=2.2,
            label="Aceleración a(t) = dV/dt",
        )
        ax_acc.axhline(
            -res["limite_confort"],
            color="red",
            linestyle="--",
            linewidth=1.8,
            label="Límite confort (-0.3g ≈ -2.94 m/s²)",
        )
        ax_acc.set_xlabel("Tiempo desde touchdown [s]", fontsize=12.5)
        ax_acc.set_ylabel("Aceleración [m/s²]", fontsize=12.5)
        ax_acc.grid(True, linestyle=":", alpha=0.7)
        ax_acc.legend(loc="lower right", fontsize=11.0)

        estado_confort = (
            "SUPERA 0.3g" if res["supera_limite"] else "DENTRO DE 0.3g"
        )
        texto_info.set_text(
            "4. RODAJE (NEWTON)\n"
            "----------------------\n"
            f"V_taxi obj: {v_taxi_actual:5.1f} m/s\n"
            f"t_taxi:     {t_taxi_dyn:5.2f} s\n\n"
            "5. DESACELERACIÓN\n"
            "----------------------\n"
            f"|a|_max:   {res['desacel_max']:5.2f} m/s²\n"
            f"Lím. 0.3g: {res['limite_confort']:5.2f} m/s²\n"
            f"Estado: {estado_confort}\n\n"
            "6. PISTA Y ENERGÍA\n"
            "----------------------\n"
            f"Distancia: {res['distancia_pista']:6.1f} m\n"
            f"E. cinét.: {res['energia']['initial_energy']:6.1f} MJ\n"
            f"Pico pot.: {res['energia']['peak_power']:6.2f} MW"
        )
        fig.canvas.draw_idle()

    def al_cambiar_vista(etiqueta):
        if etiqueta == "Aproximación":
            dibujar_aproximacion()
        elif etiqueta == "Atmósfera":
            dibujar_atmosfera()
        elif etiqueta == "Frenado":
            dibujar_frenado()

    def al_mover_slider(val):
        if radio.value_selected == "Frenado":
            dibujar_frenado(val)

    radio.on_clicked(al_cambiar_vista)
    slider_vtaxi.on_changed(al_mover_slider)

    dibujar_aproximacion()
    plt.show()


if __name__ == "__main__":
    iniciar_dashboard()
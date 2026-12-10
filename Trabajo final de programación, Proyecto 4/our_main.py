import our_physics
import our_GUI


def main():
    """
    Execute the main function of the program.
    This function serves as the entry point for the program. It performs the following steps:
    1. Calls the physics module to calculate the results.
    2. Passes the calculated results to the GUI module for display.
    3. Launches the GUI dashboard to visualize the results.
    """

    results = our_GUI.calcular_resultados()
    our_GUI.imprimir_evaluacion_fisica(results)
    our_GUI.iniciar_dashboard()


if __name__ == "__main__":
    main()
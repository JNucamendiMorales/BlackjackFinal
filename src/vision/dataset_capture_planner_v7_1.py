
"""
BlackjackPrototype - Planificador de capturas V7.1 HD.

Seleccion mediante prioridades y cobertura del dataset.
No modifica imagenes, manifiestos ni modelos.
"""

import argparse
from collections import Counter, defaultdict

import dataset_progress_v7_1 as progress


# ==========================================
# INVENTARIO FISICO
# ==========================================

FALTANTES = set()

DISPONIBLES = list(progress.CARTAS)


ORDER = [
    "PLAYER_3",
    "PLAYER_2",
    "PLAYER_1",
    "DEALER"
]

# Configuraciones alternativas de la mesa.
# Orden: P3, P2, P1, DEALER.

CONFIGURACIONES = [
    (4, 4, 4, 5),
    (3, 3, 3, 3),
    (2, 2, 2, 2),
    (1, 1, 1, 1),
    (3, 2, 4, 0),
    (2, 3, 3, 4),
    (4, 3, 2, 0),
    (3, 4, 2, 2),
    (2, 2, 3, 0),
    (4, 1, 3, 4),
    (3, 4, 2, 0),
    (2, 3, 1, 2),
    (3, 2, 4, 0),
    (1, 3, 2, 2)
]

PALOS = {
    "C": "♥",
    "D": "♦",
    "T": "♣",
    "P": "♠"
}


def carta_visual(etiqueta):

    valor, palo = etiqueta.split("_")

    return valor + PALOS[palo]


# ==========================================
# ANALISIS DEL MANIFIESTO
# ==========================================

def analizar(registros):

    historial = defaultdict(list)

    for fila in registros:

        historial[fila["label"]].append(fila)

    return historial


def valores(filas, campo):

    return {
        str(fila.get(campo, ""))
        for fila in filas
        if str(fila.get(campo, ""))
    }


# ==========================================
# SISTEMA DE PRIORIDADES
# ==========================================

def puntuacion(
    carta,
    zona,
    posicion,
    mano,
    sector,
    luz,
    historial
):

    filas = historial[carta]

    locales = [
        fila for fila in filas
        if fila["zone"] == zona
    ]

    objetivo = progress.OBJETIVOS[zona]

    cantidad = len(locales)

    # Evitar superar cuotas innecesariamente.

    if cantidad >= objetivo:
        return None

    puntos = 0.0

    # 1. Cuota pendiente en la zona.

    puntos += 5 * (objetivo - cantidad)

    # 2. Prioridad de clases menos representadas.

    puntos += max(0, 30 - len(filas)) * 0.5

    # 3. Perspectiva no cubierta.

    if not locales:
        puntos += 12

    # 4. Posiciones pendientes.

    if zona == "DEALER":

        if str(sector) not in valores(
            locales, "spatial_position"
        ):
            puntos += 9

    else:

        if str(posicion) not in valores(
            locales, "normalized_position"
        ):
            puntos += 8

        # 5. Tamanos de mano pendientes.

        if str(mano) not in valores(
            locales, "hand_size"
        ):
            puntos += 7

    # 6. Iluminaciones pendientes.

    if str(luz) not in valores(
        filas, "lighting"
    ):
        puntos += 10

    if str(luz) not in valores(
        locales, "lighting"
    ):
        puntos += 6

    # 7. Cobertura de combinaciones.

    campo_posicion = (
        "spatial_position"
        if zona == "DEALER"
        else "normalized_position"
    )

    posicion_real = (
        sector if zona == "DEALER"
        else posicion
    )

    repetida = any(
        str(f.get(campo_posicion)) == str(posicion_real)
        and str(f.get("hand_size")) == str(mano)
        and str(f.get("lighting")) == str(luz)
        for f in locales
    )

    if repetida:
        puntos -= 12
    else:
        puntos += 5

    # Priorizar cobertura con el nuevo reparto.
    if zona != "DEALER":

        muestras_nuevas = sum(
            fila.get("dealing_direction") ==
            "bottom_left_to_top_right"
            for fila in locales
        )

        if muestras_nuevas == 0:
            puntos += 12
        elif muestras_nuevas == 1:
            puntos += 6

        if not any(
            fila.get("dealing_direction") ==
            "bottom_left_to_top_right"
            and fila.get("normalized_position") ==
            str(posicion)
            for fila in locales
        ):
            puntos += 5

    return puntos


# ==========================================
# POSICIONES FISICAS DEL DEALER
# ==========================================

def sectores_dealer(cantidad, numero):

    opciones = {
        0: [[]],
        1: [[1], [2], [3], [4], [5]],
        2: [[1, 5], [2, 4], [1, 3], [3, 5]],
        3: [[1, 3, 5], [1, 2, 4], [2, 4, 5]],
        4: [[1, 2, 4, 5], [1, 2, 3, 5],
            [1, 3, 4, 5]],
        5: [[1, 2, 3, 4, 5]]
    }

    grupos = opciones[cantidad]

    return grupos[numero % len(grupos)]


# ==========================================
# GENERAR UNA CAPTURA
# ==========================================

def generar_plan(
    configuracion,
    luz,
    historial,
    numero
):

    plan = {
        zona: [] for zona in ORDER
    }

    usados = set()
    puntuacion_total = 0

    sectores = sectores_dealer(
        configuracion[3],
        numero
    )

    espacios = []

    for zona, cantidad in zip(
        ORDER, configuracion
    ):

        for posicion in range(
            1, cantidad + 1
        ):

            sector = (
                sectores[posicion - 1]
                if zona == "DEALER"
                else None
            )

            espacios.append(
                (zona, posicion, cantidad, sector)
            )

    pendientes = espacios.copy()

    # Seleccion codiciosa global:
    # buscar la mejor combinacion carta/espacio
    # entre todos los espacios pendientes.

    while pendientes:

        mejor = None

        for espacio in pendientes:

            zona, posicion, mano, sector = espacio

            for carta in DISPONIBLES:

                if carta in usados:
                    continue

                puntos = puntuacion(
                    carta,
                    zona,
                    posicion,
                    mano,
                    sector,
                    luz,
                    historial
                )

                if puntos is None:
                    continue

                if mejor is None or puntos > mejor[0]:

                    mejor = (
                        puntos,
                        carta,
                        espacio
                    )

        if mejor is None:
            return None

        puntos, carta, espacio = mejor

        zona, posicion, mano, sector = espacio

        plan[zona].append({
            "carta": carta,
            "posicion": posicion,
            "sector": sector,
            "puntos": puntos
        })

        usados.add(carta)
        pendientes.remove(espacio)

        puntuacion_total += puntos

    for zona in ORDER:

        plan[zona].sort(
            key=lambda item: item["posicion"]
        )

    return {
        "plan": plan,
        "lighting": luz,
        "total": len(usados),
        "score": puntuacion_total
    }


# ==========================================
# MOSTRAR RESULTADOS
# ==========================================

def mostrar(resultado, numero, registros):

    plan = resultado["plan"]

    print("\n" + "=" * 70)

    print(f"CAPTURA SUGERIDA {numero:03d}")

    print("=" * 70)

    print(f"Iluminacion: {resultado['lighting']} focos")

    print("Altura habitual: 50 cm")
    print("Resolucion: 1280x720")
    print("Calibracion: SCHOOL V3")
    print("Jugadores: abajo-izquierda a arriba-derecha")
    print("Dealer: izquierda a derecha")

    print(
        f"Cartas seleccionadas: "
        f"{resultado['total']}"
    )

    print()

    print(
        f"{'POS':<6}"
        f"{'PLAYER_3':<14}"
        f"{'PLAYER_2':<14}"
        f"{'PLAYER_1':<14}"
        f"{'DEALER':<14}"
    )

    print("-" * 62)

    for posicion in range(1, 6):

        texto = f"{posicion:<6}"

        for zona in ORDER:

            datos = plan[zona]

            if posicion <= len(datos):

                carta = datos[posicion - 1]["carta"]

                texto += f"{carta_visual(carta):<14}"

            else:
                texto += f"{'-':<14}"

        print(texto)

    print("\nETIQUETAS PARA EL RECOLECTOR\n")

    for zona in ORDER:

        etiquetas = [
            item["carta"]
            for item in plan[zona]
        ]

        print(
            f"{zona}: "
            + (", ".join(etiquetas) or "VACIA")
        )

    print("\nSECTORES FISICOS DEL DEALER\n")

    for item in plan["DEALER"]:

        print(
            f"{carta_visual(item['carta'])}: "
            f"sector {item['sector']}"
        )

    print("\nPROGRESO ESPERADO")

    total = len(registros) + resultado["total"]

    print(f"Imagenes actuales: {len(registros)}")
    print(f"Nuevas imagenes: {resultado['total']}")
    print(f"Total esperado: {total}/1560")

    print(
        f"Avance por cantidad: "
        f"{100 * total / 1560:.2f}%"
    )

    print("\nRevisa visualmente todos los indices.")
    print("No guardes recortes defectuosos.")
    print("Registra la iluminacion real.")

    print("=" * 70)


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Planificador de capturas V7.1 HD."
    )

    parser.add_argument(
        "--light",
        type=int,
        choices=[1, 2, 3],
        help="Forzar una iluminacion concreta."
    )

    args = parser.parse_args()

    registros = progress.cargar_registros()

    historial = analizar(registros)

    capturas = {
        fila["capture_id"]
        for fila in registros
    }

    numero = len(capturas) + 1

    print(
        f"Cartas disponibles: {len(DISPONIBLES)}/52"
    )

    print(f"Capturas existentes: {len(capturas)}")

    configuraciones = CONFIGURACIONES.copy()

    # Rotar configuraciones para variar manos.

    desplazamiento = (
        (numero - 20) % len(configuraciones)
    )

    configuraciones = (
        configuraciones[desplazamiento:]
        + configuraciones[:desplazamiento]
    )

    luces = (
        [args.light]
        if args.light
        else [1, 2, 3]
    )

    candidatos = []

    for configuracion in configuraciones:

        for luz in luces:

            resultado = generar_plan(
                configuracion,
                luz,
                historial,
                numero
            )

            if resultado is not None:
                candidatos.append(resultado)

        if candidatos:
            break

    # Alternativas cuando quedan pocas cuotas.
    if not candidatos:

        from itertools import product

        alternativas = sorted(
            (
                c for c in product(
                    range(5),
                    range(5),
                    range(5),
                    range(6)
                )
                if sum(c) > 0
            ),
            key=sum,
            reverse=True
        )

        for configuracion in alternativas:

            for luz in luces:

                resultado = generar_plan(
                    configuracion,
                    luz,
                    historial,
                    numero
                )

                if resultado is not None:
                    candidatos.append(resultado)

            if candidatos:
                break

    if not candidatos:

        print(
            "[AVISO] No se encontro una captura "
            "completa con cuotas pendientes."
        )

        return

    mejor = max(
        candidatos,
        key=lambda r: r["score"]
    )

    mostrar(
        mejor,
        numero,
        registros
    )


if __name__ == "__main__":
    main()

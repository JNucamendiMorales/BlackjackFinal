
"""
BlackjackPrototype - Seguimiento del dataset V7.1 HD.

52 clases y cuatro zonas de captura.
No modifica imagenes, modelos ni registros.
"""

import csv
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "dataset" / "training_v7_hd"
MANIFEST = DATASET / "manifest_v7_1.csv"

RANKS = [
    "A", "2", "3", "4", "5", "6", "7",
    "8", "9", "10", "J", "Q", "K"
]

SUITS = ["C", "D", "T", "P"]

CARTAS = [
    f"{rank}_{suit}"
    for rank in RANKS
    for suit in SUITS
]

OBJETIVOS = {
    "PLAYER_1": 8,
    "PLAYER_2": 8,
    "PLAYER_3": 8,
    "DEALER": 6
}

ZONAS = list(OBJETIVOS)

OBJETIVO = sum(OBJETIVOS.values())
META_TOTAL = len(CARTAS) * OBJETIVO


def cargar_registros():

    if not MANIFEST.exists():
        return []

    with MANIFEST.open(
        encoding="utf-8", newline=""
    ) as f:

        reader = csv.DictReader(f)

        campos = {
            "label",
            "zone",
            "session_id"
        }

        if not campos.issubset(reader.fieldnames or []):
            raise ValueError(
                "El manifiesto V7 tiene columnas incorrectas."
            )

        return list(reader)


def mostrar_progreso():

    registros = cargar_registros()

    conteos = defaultdict(Counter)
    sesiones = defaultdict(set)

    invalidos = 0

    for fila in registros:

        carta = fila["label"]
        zona = fila["zone"]

        if carta not in CARTAS or zona not in ZONAS:
            invalidos += 1
            continue

        conteos[carta][zona] += 1

        if fila["session_id"]:
            sesiones[carta].add(fila["session_id"])

    total = 0
    progreso = 0
    completas = 0
    capturadas = 0
    totales_zona = Counter()

    print("\n========== DATASET V7.1 HD ==========")

    print("Objetivos por clase:")
    print("P1: 8 | P2: 8 | P3: 8 | DEALER: 6")
    print("Total: 30 imagenes por clase.\n")

    print(
        f"{'CARTA':<8}"
        f"{'P1':>5}"
        f"{'P2':>5}"
        f"{'P3':>5}"
        f"{'DEALER':>9}"
        f"{'TOTAL':>8}"
        f"{'SESIONES':>10}"
        f"{'FALTAN':>8}"
    )

    print("-" * 58)

    for carta in CARTAS:

        cantidades = conteos[carta]

        cantidad = sum(
            cantidades[zona]
            for zona in ZONAS
        )

        faltan = sum(
            max(
                0,
                OBJETIVOS[zona] - cantidades[zona]
            )
            for zona in ZONAS
        )

        total += cantidad
        progreso += OBJETIVO - faltan

        if cantidad > 0:
            capturadas += 1

        if faltan == 0:
            completas += 1

        for zona in ZONAS:
            totales_zona[zona] += cantidades[zona]

        print(
            f"{carta:<8}"
            f"{cantidades['PLAYER_1']:>5}"
            f"{cantidades['PLAYER_2']:>5}"
            f"{cantidades['PLAYER_3']:>5}"
            f"{cantidades['DEALER']:>9}"
            f"{cantidad:>8}"
            f"{len(sesiones[carta]):>10}"
            f"{faltan:>8}"
        )

    print("-" * 58)

    print("\nDISTRIBUCION POR ZONA")

    for zona in ZONAS:

        meta_zona = (
            len(CARTAS) * OBJETIVOS[zona]
        )

        print(
            f"{zona:<10}: "
            f"{totales_zona[zona]}/{meta_zona}"
        )

    porcentaje = 100 * progreso / META_TOTAL

    print("\nRESUMEN")

    print(f"Clases disponibles: {len(CARTAS)}")
    print(f"Clases capturadas: {capturadas}/52")
    print(f"Clases completas: {completas}/52")
    print(f"Imagenes registradas: {total}")
    print(f"Objetivo inicial: {META_TOTAL}")
    print(f"Imagenes faltantes: {META_TOTAL - progreso}")
    print(f"Progreso equilibrado: {porcentaje:.2f}%")

    print("\nDISTRIBUCION POR REPARTO")

    direcciones = Counter(
        fila["dealing_direction"]
        for fila in registros
    )

    for direccion, cantidad in sorted(direcciones.items()):
        print(f"{direccion}: {cantidad}")

    nuevas = sum(
        fila["detector_version"] == "V7.1"
        for fila in registros
    )

    print(f"Indices de jugadores V7.1: {nuevas}")

    print("\nCALIBRACIONES UTILIZADAS")

    for calibracion, cantidad in sorted(Counter(
        fila["calibration_file"]
        for fila in registros
    ).items()):
        print(f"{calibracion}: {cantidad}")

    if invalidos:
        print(f"[AVISO] Registros invalidos: {invalidos}")

    print("\n===================================")



# ==========================================
# ANALISIS DE DIVERSIDAD
# ==========================================

def valores_unicos(filas, campo):

    return sorted({
        str(fila.get(campo, "")).strip()
        for fila in filas
        if str(fila.get(campo, "")).strip()
    })


def mostrar_valores(valores):

    return ", ".join(valores) if valores else "-"


def analizar_carta(carta, registros=None):

    carta = carta.strip().upper()

    if carta not in CARTAS:
        print(f"[ERROR] Carta invalida: {carta}")
        return

    if registros is None:
        registros = cargar_registros()

    filas = [
        fila for fila in registros
        if fila["label"] == carta
    ]

    print("\n" + "=" * 55)
    print(f"ANALISIS DE DIVERSIDAD: {carta}")
    print("=" * 55)

    print(f"Imagenes totales: {len(filas)}/30")

    print(
        "Sesiones: "
        + str(len(valores_unicos(filas, "session_id")))
    )

    print(
        "Iluminacion: "
        + mostrar_valores(
            valores_unicos(filas, "lighting")
        )
    )

    print(
        "Alturas: "
        + mostrar_valores(
            valores_unicos(filas, "height_cm")
        )
    )

    print(
        "Perfiles: "
        + mostrar_valores(
            valores_unicos(filas, "profile")
        )
    )

    print(
        "Detalle de iluminacion: "
        + mostrar_valores(
            valores_unicos(filas, "lighting_detail")
        )
    )

    print(
        "Direcciones de reparto: "
        + mostrar_valores(
            valores_unicos(filas, "dealing_direction")
        )
    )

    for zona in ZONAS:

        datos = [
            fila for fila in filas
            if fila["zone"] == zona
        ]

        objetivo = OBJETIVOS[zona]

        print(f"\n--- {zona} ---")

        print(
            f"Imagenes: {len(datos)}/{objetivo}"
        )

        print(
            f"Faltan: {max(0, objetivo - len(datos))}"
        )

        print(
            "Sesiones: "
            + str(len(
                valores_unicos(datos, "session_id")
            ))
        )

        print(
            "Tamanos de mano: "
            + mostrar_valores(
                valores_unicos(datos, "hand_size")
            )
        )

        print(
            "Indices originales: "
            + mostrar_valores(
                valores_unicos(datos, "index_number")
            )
        )

        print(
            "Iluminacion: "
            + mostrar_valores(
                valores_unicos(datos, "lighting")
            )
        )

        if zona == "DEALER":

            sectores = valores_unicos(
                datos, "spatial_position"
            )

            faltantes = sorted(
                set("12345") - set(sectores)
            )

            print(
                "Sectores cubiertos: "
                + mostrar_valores(sectores)
            )

            print(
                "Sectores faltantes: "
                + mostrar_valores(faltantes)
            )

        else:

            posiciones = valores_unicos(
                datos, "normalized_position"
            )

            faltantes = sorted(
                set("1234") - set(posiciones)
            )

            print(
                "Posiciones faltantes: "
                + mostrar_valores(faltantes)
            )

            manos = valores_unicos(
                datos, "hand_size"
            )

            manos_faltantes = sorted(
                set("1234") - set(manos)
            )

            print(
                "Tamanos de mano faltantes: "
                + mostrar_valores(manos_faltantes)
            )

    print("\n" + "=" * 55)


def mostrar_diversidad():

    registros = cargar_registros()

    print("\n========== DIVERSIDAD V7.1 HD ==========\n")

    print("P1/P2/P3: posiciones de escalera cubiertas.")
    print("D: sectores espaciales del dealer.")
    print("LUZ: condiciones de iluminacion.")
    print("MANOS: tamanos de mano cubiertos en jugadores.\n")

    print(
        f"{'CARTA':<8}"
        f"{'P1':>7}"
        f"{'P2':>7}"
        f"{'P3':>7}"
        f"{'D':>7}"
        f"{'LUZ':>7}"
        f"{'MANOS':>8}"
        f"{'SESIONES':>10}"
    )

    print("-" * 61)

    for carta in CARTAS:

        filas = [
            fila for fila in registros
            if fila["label"] == carta
        ]

        posiciones = {}

        for zona in ZONAS:

            datos = [
                fila for fila in filas
                if fila["zone"] == zona
            ]

            campo = (
                "spatial_position"
                if zona == "DEALER"
                else "normalized_position"
            )

            posiciones[zona] = len(
                valores_unicos(datos, campo)
            )

        luces = len(
            valores_unicos(filas, "lighting")
        )

        sesiones = len(
            valores_unicos(filas, "session_id")
        )

        jugadores = [
            fila for fila in filas
            if fila["zone"] in {
                "PLAYER_1",
                "PLAYER_2",
                "PLAYER_3"
            }
        ]

        manos = len(
            valores_unicos(jugadores, "hand_size")
        )

        p1 = f"{posiciones['PLAYER_1']}/4"
        p2 = f"{posiciones['PLAYER_2']}/4"
        p3 = f"{posiciones['PLAYER_3']}/4"
        d = f"{posiciones['DEALER']}/5"

        print(
            f"{carta:<8}"
            f"{p1:>7}"
            f"{p2:>7}"
            f"{p3:>7}"
            f"{d:>7}"
            f'{f"{luces}/3":>7}'
            f'{f"{manos}/4":>8}'
            f"{sesiones:>10}"
        )

    print("-" * 61)

    print("\nLa cobertura espacial complementa")
    print("el numero de imagenes por clase.")
    print("No garantiza por si sola diversidad real.")


def main():

    import argparse

    parser = argparse.ArgumentParser(
        description="Monitor del dataset V7.1 HD."
    )

    grupo = parser.add_mutually_exclusive_group()

    grupo.add_argument(
        "--card",
        help="Analizar una carta. Ejemplo: A_P"
    )

    grupo.add_argument(
        "--diversity",
        action="store_true",
        help="Mostrar diversidad de las 52 clases."
    )

    args = parser.parse_args()

    if args.card:
        analizar_carta(args.card)

    elif args.diversity:
        mostrar_diversidad()

    else:
        mostrar_progreso()


if __name__ == "__main__":
    main()

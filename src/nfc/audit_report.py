"""Reporte final NFC vs reconocimiento visual."""

from src.nfc.recognition_audit import summarize


def percentage(value):

    if value is None:
        return "N/D"

    return f"{value:.2f} %"


def print_report(rows, records, worker_stats):

    rows = tuple(rows)
    records = tuple(records)

    stats = summarize(rows)

    width = 88

    print()
    print("=" * width)
    print("BLACKJACK 21 - AUDITORIA FINAL NFC VS CNN".center(width))
    print("=" * width)

    print(
        f"{'RONDA':<8}"
        f"{'CARTA':<8}"
        f"{'DESTINO':<15}"
        f"{'NFC REAL':<12}"
        f"{'CNN':<12}"
        f"{'RESULTADO':<20}"
    )

    print("-" * width)

    for row in rows:

        print(
            f"{row.round_number:<8}"
            f"{row.position:<8}"
            f"{row.recipient:<15}"
            f"{row.nfc or '---':<12}"
            f"{row.visual or '---':<12}"
            f"{row.status:<20}"
        )

    if not rows:
        print("No existen registros visuales para comparar.")

    print("-" * width)

    print("RESUMEN DE RECONOCIMIENTO")
    print()

    print(
        "Cartas escaneadas por NFC:         ",
        len(records)
    )

    print(
        "Posiciones oficiales registradas:  ",
        stats["total_positions"]
    )

    print(
        "Cartas reconocidas visualmente:    ",
        stats["visual_recognized"]
    )

    print(
        "Comparaciones validas:             ",
        stats["compared"]
    )

    print(
        "Identificaciones correctas:        ",
        stats["correct"]
    )

    print(
        "Identificaciones incorrectas:      ",
        stats["incorrect"]
    )

    print(
        "Correspondencias ambiguas:         ",
        stats["ambiguous"]
    )

    print(
        "Posiciones sin referencia NFC:     ",
        stats["without_nfc"]
    )

    print(
        "Cartas pendientes de revelacion:   ",
        stats["unrevealed"]
    )

    print(
        "Lecturas repetidas suprimidas:      ",
        worker_stats.get("duplicates_suppressed", 0)
    )

    print(
        "Intentos de lectura invalidos:      ",
        worker_stats.get("invalid_reads", 0)
    )

    print()

    print(
        "EXACTITUD VISUAL:                  ",
        percentage(stats["accuracy"])
    )

    print(
        "COBERTURA DE COMPARACION:          ",
        percentage(stats["coverage"])
    )

    if worker_stats.get("error"):

        print()
        print(
            "Incidencia del lector NFC:",
            worker_stats["error"]
        )

    if stats["compared"] == 0:

        print()
        print(
            "No hay suficientes referencias "
            "para medir la exactitud."
        )

    print()
    print("METODOLOGIA:")
    print("- NFC utilizado exclusivamente como referencia.")
    print("- Correspondencias basadas en orden y tiempo.")
    print("- Exactitud calculada sobre comparaciones validas.")
    print("- La correspondencia presupone el protocolo de reparto.")
    print("- NFC no interviene en las decisiones del juego.")
    print("=" * width)

    return stats

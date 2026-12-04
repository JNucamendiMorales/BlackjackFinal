
import cv2
import json
import numpy as np
import platform
from pathlib import Path

import detect_player_indices_v7_1 as player
import detect_dealer_cards_estable as dealer

ROOT = Path(__file__).resolve().parents[2]

CONFIG = ROOT / "config/game_zones_hd_school_v3.json"

with CONFIG.open(encoding="utf-8") as f:
    config = json.load(f)

ZONES = config["zones"]
CAM = config["camera"]

WIDTH = CAM["width"]
HEIGHT = CAM["height"]

ORDER = ["PLAYER_3", "PLAYER_2", "PLAYER_1", "DEALER"]

COLORS = {
    "PLAYER_1": (255, 180, 0),
    "PLAYER_2": (0, 255, 0),
    "PLAYER_3": (0, 180, 255),
    "DEALER": (255, 0, 255)
}

WINDOW = "BLACKJACK - DETECCION COMPLETA V7.1 HD"
CROPS = "BLACKJACK - INDICES V7.1"


def procesar_dealer(roi):

    cartas, rechazados, mascaras = dealer.detectar(roi)

    vista = roi.copy()
    indices = []

    for numero, (pts, metodo) in enumerate(cartas, 1):

        cv2.polylines(
            vista,
            [pts.astype(np.int32)],
            True,
            (0, 255, 0),
            2
        )

        x, y = pts[0].astype(int)

        cv2.putText(
            vista,
            str(numero),
            (max(0, x), max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        carta = dealer.enderezar(roi, pts)

        indice = carta[
            :int(dealer.H * 0.49),
            :int(dealer.W * 0.27)
        ].copy()

        esquinas = dealer.ordenar(pts)

        indices.append({
            "numero": numero,
            "imagen": indice,
            "esquina": (
                int(round(esquinas[0][0])),
                int(round(esquinas[0][1]))
            ),
            "centro_carta": (
                float(esquinas[:, 0].mean()),
                float(esquinas[:, 1].mean())
            ),
            "vertices_carta": esquinas.tolist(),
            "metodo_deteccion": metodo
        })

    return vista, indices


def construir_panel(resultados):

    panel = np.full(
        (920, 1050, 3),
        25,
        dtype=np.uint8
    )

    for fila, nombre in enumerate(ORDER):

        base = fila * 230
        indices = resultados[nombre]

        cv2.putText(
            panel,
            f"{nombre} | Indices: {len(indices)}",
            (12, base + 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            COLORS[nombre],
            2
        )

        for i, indice in enumerate(indices[:5]):

            imagen = indice["imagen"]
            h, w = imagen.shape[:2]

            escala = min(150 / w, 160 / h)

            nw = max(1, round(w * escala))
            nh = max(1, round(h * escala))

            ampliada = cv2.resize(
                imagen,
                (nw, nh),
                interpolation=cv2.INTER_NEAREST
            )

            x = 15 + i * 205
            y = base + 38

            panel[y:y+nh, x:x+nw] = ampliada

            cv2.putText(
                panel,
                f"#{indice['numero']}: {w}x{h} px",
                (x, base + 220),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1
            )

        cv2.line(
            panel,
            (0, base + 229),
            (1049, base + 229),
            (80, 80, 80),
            1
        )

    return panel


def main():

    # Capacidad experimental del dealer.
    dealer.MAX = 5

    backend = (
        cv2.CAP_DSHOW
        if platform.system() == "Windows"
        else cv2.CAP_V4L2
    )

    cam = cv2.VideoCapture(CAM["index"], backend)

    if not cam.isOpened():
        cam.release()
        raise SystemExit("No se pudo abrir la camara.")

    cam.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    cam.set(cv2.CAP_PROP_FPS, 30)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.namedWindow(CROPS, cv2.WINDOW_NORMAL)

    cv2.resizeWindow(WINDOW, 1280, 720)
    cv2.resizeWindow(CROPS, 1050, 920)

    congelada = False
    frame = None

    print("===== DIAGNOSTICO UNIFICADO HD =====")
    print("Jugadores: V7.1")
    print("Reparto: abajo-izquierda a arriba-derecha")
    print("Configuracion:", CONFIG.name)
    print("Dealer maximo:", dealer.MAX)
    print("Dealer: detector estable")
    print("ESPACIO: congelar o reanudar")
    print("Q: salir")
    print("No se guardaran imagenes.")

    try:

        while True:

            if not congelada:

                ok, frame = cam.read()

                if not ok:
                    print("[ERROR] Lectura de camara.")
                    break

                if frame.shape[:2] != (HEIGHT, WIDTH):
                    print("[ERROR] Resolucion inesperada.")
                    break

            if frame is None:
                continue

            vista = frame.copy()
            resultados = {}

            for nombre in ORDER:

                x1, y1, x2, y2 = ZONES[nombre]

                if not (
                    0 <= x1 < x2 <= WIDTH
                    and 0 <= y1 < y2 <= HEIGHT
                ):
                    raise ValueError(f"ROI invalida: {nombre}")

                roi = frame[y1:y2, x1:x2].copy()

                if nombre == "DEALER":

                    vista_roi, indices = procesar_dealer(roi)

                else:

                    resultado = player.extraer_indices(roi)

                    vista_roi = player.dibujar_resultados(
                        roi, resultado
                    )

                    indices = resultado["indices"]

                resultados[nombre] = indices

                vista[y1:y2, x1:x2] = vista_roi

                cv2.rectangle(
                    vista,
                    (x1, y1),
                    (x2-1, y2-1),
                    COLORS[nombre],
                    2
                )

                cv2.putText(
                    vista,
                    nombre,
                    (x1 + 5, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    COLORS[nombre],
                    1
                )

            total = sum(
                len(indices)
                for indices in resultados.values()
            )

            estado = (
                "CONGELADA" if congelada else "EN VIVO"
            )

            cv2.putText(
                vista,
                f"HD | Total: {total} | {estado}",
                (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            panel = construir_panel(resultados)

            cv2.imshow(WINDOW, vista)
            cv2.imshow(CROPS, panel)

            tecla = cv2.waitKey(30) & 0xFF

            if tecla == ord("q"):
                break

            if tecla == 32:

                congelada = not congelada

                if congelada:

                    print("\n===== DIAGNOSTICO =====")

                    for nombre in ORDER:

                        indices = resultados[nombre]

                        print(f"\n{nombre}: {len(indices)}")

                        for indice in indices:

                            h, w = indice["imagen"].shape[:2]

                            print(
                                f"Indice {indice['numero']}: "
                                f"{w}x{h} px"
                            )

                    print(f"\nTOTAL: {total}")

    finally:

        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

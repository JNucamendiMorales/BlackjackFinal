
"""
Integracion OpenCV + CNN definitiva V7.1 HD.

Reconocimiento simultaneo de tres jugadores y dealer.
Modelo definitivo de 52 clases, epoca 94.

Sin filtrado temporal.
Sin rechazo automatico.
Sin modificaciones a los detectores originales.
"""

import time
import platform

from collections import deque

import cv2
import numpy as np

import test_all_zones_hd_v7_1 as vision

from recognize_cards_v7_1 import CardRecognizerV71


# ==========================================
# CONFIGURACION
# ==========================================

CPU_THREADS = 4

MAX_DEALER_CARDS = 5

WINDOW = "BLACKJACK V7.1 - 52 CLASES HD"

PANEL_WINDOW = "BLACKJACK V7.1 - CNN 52 CLASES"

ZONES = vision.ZONES

CAM = vision.CAM

WIDTH = vision.WIDTH

HEIGHT = vision.HEIGHT

ORDER = vision.ORDER

COLORS = vision.COLORS

HISTORY_SIZE = 120


# ==========================================
# FUNCIONES DE VISUALIZACION
# ==========================================

def texto(
    imagen,
    contenido,
    posicion,
    escala=0.5,
    color=(235, 235, 235),
    grosor=1
):

    cv2.putText(
        imagen,
        contenido,
        posicion,
        cv2.FONT_HERSHEY_SIMPLEX,
        escala,
        color,
        grosor,
        cv2.LINE_AA
    )


def dibujar_etiqueta(
    vista,
    posicion,
    contenido
):

    x, y = posicion

    font = cv2.FONT_HERSHEY_SIMPLEX

    escala = 0.5

    (tw, th), baseline = cv2.getTextSize(
        contenido,
        font,
        escala,
        1
    )

    x = max(
        0,
        min(x, vista.shape[1] - tw - 10)
    )

    y = max(
        th + 8,
        min(y, vista.shape[0] - baseline - 5)
    )

    cv2.rectangle(
        vista,
        (x, y - th - 6),
        (x + tw + 8, y + baseline + 3),
        (20, 20, 20),
        -1
    )

    texto(
        vista,
        contenido,
        (x + 4, y),
        escala,
        (0, 255, 255)
    )


def construir_panel(resultados):

    PANEL_W = 1100

    ROW_H = 225

    CELL_W = 215

    panel = np.full(
        (ROW_H * 4, PANEL_W, 3),
        25,
        dtype=np.uint8
    )

    for fila, nombre in enumerate(ORDER):

        base = fila * ROW_H

        indices = resultados[nombre]

        texto(
            panel,
            f"{nombre} | Cartas: {len(indices)}",
            (12, base + 23),
            0.65,
            COLORS[nombre],
            2
        )

        for i, indice in enumerate(indices[:5]):

            imagen = indice["imagen"]

            pred = indice["prediccion"]

            h, w = imagen.shape[:2]

            escala = min(
                80 / w,
                115 / h
            )

            nw = max(1, round(w * escala))

            nh = max(1, round(h * escala))

            ampliada = cv2.resize(
                imagen,
                (nw, nh),
                interpolation=cv2.INTER_NEAREST
            )

            x = 12 + i * CELL_W

            y = base + 35

            panel[
                y:y + nh,
                x:x + nw
            ] = ampliada

            texto(
                panel,
                f"#{indice['numero']}",
                (x + 92, base + 53),
                0.48
            )

            for j, candidato in enumerate(
                pred["top_k"]
            ):

                color = (
                    (0, 255, 255)
                    if j == 0
                    else (180, 180, 180)
                )

                texto(
                    panel,
                    candidato["label"],
                    (x + 92, base + 77 + j * 37),
                    0.55,
                    color,
                    1
                )

                texto(
                    panel,
                    f"{candidato['confidence']:.1%}",
                    (x + 92, base + 92 + j * 37),
                    0.43,
                    color
                )

            texto(
                panel,
                f"{pred['label']} "
                f"{pred['confidence']:.2%}",
                (x, base + 180),
                0.65,
                (0, 255, 255),
                2
            )

            texto(
                panel,
                f"Margen: {pred['margin']:.2%}",
                (x, base + 204),
                0.43
            )

        cv2.line(
            panel,
            (0, base + ROW_H - 1),
            (PANEL_W - 1, base + ROW_H - 1),
            (80, 80, 80),
            1
        )

    return panel


# ==========================================
# DETECCION DE LAS CUATRO ZONAS
# ==========================================

def detectar_zonas(frame):

    vista = frame.copy()

    resultados = {}

    for nombre in ORDER:

        x1, y1, x2, y2 = ZONES[nombre]

        if not (
            0 <= x1 < x2 <= WIDTH
            and 0 <= y1 < y2 <= HEIGHT
        ):

            raise ValueError(
                f"ROI invalida: {nombre}"
            )

        roi = frame[
            y1:y2,
            x1:x2
        ].copy()

        if nombre == "DEALER":

            vista_roi, indices = (
                vision.procesar_dealer(roi)
            )

        else:

            resultado = (
                vision.player.extraer_indices(roi)
            )

            vista_roi = (
                vision.player.dibujar_resultados(
                    roi,
                    resultado
                )
            )

            indices = resultado["indices"]

        resultados[nombre] = indices

        vista[
            y1:y2,
            x1:x2
        ] = vista_roi

        cv2.rectangle(
            vista,
            (x1, y1),
            (x2 - 1, y2 - 1),
            COLORS[nombre],
            2
        )

    return vista, resultados


# ==========================================
# RECONOCIMIENTO POR LOTES
# ==========================================

def reconocer_zonas(
    resultados,
    recognizer
):

    imagenes = []

    referencias = []

    for nombre in ORDER:

        for indice in resultados[nombre]:

            imagenes.append(
                indice["imagen"]
            )

            referencias.append(
                (nombre, indice)
            )

    predicciones = recognizer.predict_batch(
        imagenes,
        top_k=3
    )

    assert len(predicciones) == len(referencias)

    for referencia, prediccion in zip(
        referencias,
        predicciones
    ):

        nombre, indice = referencia

        indice["prediccion"] = prediccion

    return len(predicciones)



def calcular_total_mano(etiquetas):
    """Calcula los valores posibles de una mano de Blackjack."""

    total = 0
    ases = 0

    for etiqueta in etiquetas:

        rango = etiqueta.split("_", 1)[0]

        if rango == "A":
            total += 1
            ases += 1

        elif rango in ("J", "Q", "K"):
            total += 10

        elif rango in (
            "2", "3", "4", "5", "6",
            "7", "8", "9", "10"
        ):
            total += int(rango)

        else:
            raise ValueError(
                f"Rango de carta desconocido: {rango}"
            )

    if ases > 0 and total + 10 <= 21:
        return f"{total}/{total + 10}"

    return str(total)


def dibujar_predicciones(
    vista,
    resultados
):

    for nombre in ORDER:

        x1, y1, _, _ = ZONES[nombre]

        etiquetas = [
            indice["prediccion"]["label"]
            for indice in resultados[nombre]
        ]

        total_mano = calcular_total_mano(etiquetas)

        texto(
            vista,
            f"{nombre} ({total_mano})",
            (x1 + 5, max(15, y1 - 5)),
            0.5,
            COLORS[nombre]
        )

        for indice in resultados[nombre]:

            pred = indice["prediccion"]

            ix, iy = indice["esquina"]

            posicion = (
                x1 + int(ix),
                y1 + int(iy) - 8
            )

            contenido = (
                f"#{indice['numero']} "
                f"{pred['label']} "
                f"{pred['confidence']:.1%}"
            )

            dibujar_etiqueta(
                vista,
                posicion,
                contenido
            )


# ==========================================
# CALENTAMIENTO CNN
# ==========================================

def warmup(recognizer):

    print("\n===== CALENTAMIENTO CNN =====")

    ejemplo = np.full(
        (56, 32, 3),
        230,
        dtype=np.uint8
    )

    for cantidad in [1, 4, 12, 16, 17]:

        imagenes = [
            ejemplo
            for _ in range(cantidad)
        ]

        for _ in range(3):

            recognizer.predict_batch(
                imagenes
            )

        print(
            f"Batch {cantidad:2}: OK"
        )

    print("[OK] Calentamiento completado.")


# ==========================================
# DIAGNOSTICO EN TERMINAL
# ==========================================

def imprimir_predicciones(resultados):

    print("\n===== CAPTURA CONGELADA =====")

    total = 0

    for nombre in ORDER:

        indices = resultados[nombre]

        total += len(indices)

        print(
            f"\n{nombre}: {len(indices)} cartas"
        )

        for indice in indices:

            pred = indice["prediccion"]

            print(
                f"#{indice['numero']} | "
                f"{pred['label']} | "
                f"Conf: {pred['confidence']:.2%} | "
                f"Margen: {pred['margin']:.2%}"
            )

            for candidato in pred["top_k"]:

                print(
                    f"    {candidato['label']:5} "
                    f"{candidato['confidence']:.2%}"
                )

    print(f"\nTOTAL: {total}")


def imprimir_estadisticas(historial):

    print("\n===== RENDIMIENTO RECIENTE =====")

    if not historial:

        print("Sin fotogramas procesados.")

        return

    print("Fotogramas:", len(historial))

    campos = [

        ("capture_ms", "Captura"),

        ("detection_ms", "Deteccion"),

        ("preprocessing_ms", "Preprocesamiento"),

        ("inference_ms", "Inferencia CNN"),

        ("postprocessing_ms", "Postprocesamiento"),

        ("recognition_ms", "Reconocimiento total"),

        ("render_ms", "Construccion visual"),

        ("total_ms", "Procesamiento total"),

        ("cycle_ms", "Ciclo completo")
    ]

    for campo, nombre in campos:

        valores = [
            r[campo]
            for r in historial
        ]

        print(
            f"{nombre:24} | "
            f"Media: {np.mean(valores):7.3f} ms | "
            f"P95: {np.percentile(valores, 95):7.3f} ms"
        )

    print(
        "Cartas promedio:",
        f"{np.mean([r['cards'] for r in historial]):.2f}"
    )

    ciclo_medio = np.mean([
        r["cycle_ms"]
        for r in historial
    ])

    if ciclo_medio > 0:

        print(
            f"FPS efectivos: "
            f"{1000 / ciclo_medio:.2f}"
        )


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

def main():

    print("===== BLACKJACK CNN V7.1 HD - 52 CLASES =====")

    print("Calibracion:", vision.CONFIG.name)
    print("Detector jugadores: V7.1")
    print("Reparto: abajo-izquierda a arriba-derecha")

    print(f"Resolucion: {WIDTH}x{HEIGHT}")

    # Cambio exclusivo en memoria.
    # No modifica el detector original.

    vision.dealer.MAX = MAX_DEALER_CARDS

    recognizer = CardRecognizerV71(
        cpu_threads=CPU_THREADS
    )

    assert recognizer.num_classes == 52

    assert recognizer.source_epoch == 94

    assert recognizer.parameters == 235588

    print("Modelo:", recognizer.model_path)

    print("SHA256:", recognizer.model_sha256)

    print("Clases:", recognizer.num_classes)

    print("Epoca:", recognizer.source_epoch)

    print("Parametros:", recognizer.parameters)

    print("Hilos CNN:", recognizer.cpu_threads)

    print("Dealer maximo:", MAX_DEALER_CARDS)

    warmup(recognizer)

    backend = (

        cv2.CAP_DSHOW

        if platform.system() == "Windows"

        else cv2.CAP_V4L2
    )

    cam = cv2.VideoCapture(
        CAM["index"],
        backend
    )

    if not cam.isOpened():

        cam.release()

        raise SystemExit(
            "No se pudo abrir la camara."
        )

    cam.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    cam.set(cv2.CAP_PROP_FPS, 30)

    cam.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        WIDTH
    )

    cam.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        HEIGHT
    )

    print("\n===== CAMARA =====")

    print(
        "Resolucion reportada:",
        int(cam.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "x",
        int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    )

    print(
        "FPS reportados:",
        cam.get(cv2.CAP_PROP_FPS)
    )

    print("\n===== CONTROLES =====")

    print("ESPACIO: congelar / reanudar")

    print("P: estadisticas de rendimiento")

    print("R: reiniciar estadisticas")

    print("Q o ESC: salir")

    print("No se guardaran imagenes.")

    historial = deque(
        maxlen=HISTORY_SIZE
    )

    congelada = False

    resultados = None

    vista = None

    panel = None

    frames_procesados = 0

    cv2.namedWindow(
        WINDOW,
        cv2.WINDOW_NORMAL
    )

    cv2.namedWindow(
        PANEL_WINDOW,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        WINDOW,
        1280,
        720
    )

    cv2.resizeWindow(
        PANEL_WINDOW,
        1100,
        900
    )

    try:

        while True:

            ciclo_inicio = time.perf_counter()

            medicion = None

            if not congelada:

                inicio = time.perf_counter()

                ok, frame = cam.read()

                captura_fin = time.perf_counter()

                if not ok:

                    print(
                        "[ERROR] Lectura de camara."
                    )

                    break

                if frame.shape[:2] != (
                    HEIGHT,
                    WIDTH
                ):

                    raise RuntimeError(
                        "Resolucion inesperada: "
                        f"{frame.shape}"
                    )

                vista, resultados = (
                    detectar_zonas(frame)
                )

                deteccion_fin = time.perf_counter()

                total = reconocer_zonas(
                    resultados,
                    recognizer
                )

                reconocimiento_fin = (
                    time.perf_counter()
                )

                dibujar_predicciones(
                    vista,
                    resultados
                )

                panel = construir_panel(
                    resultados
                )

                timings = recognizer.last_timings

                capture_ms = (
                    captura_fin - inicio
                ) * 1000

                detection_ms = (
                    deteccion_fin - captura_fin
                ) * 1000

                recognition_ms = (
                    reconocimiento_fin
                    - deteccion_fin
                ) * 1000

                fps = (

                    1000 / np.mean([
                        r["cycle_ms"]
                        for r in historial
                    ])

                    if historial

                    else 0.0
                )

                texto(
                    vista,
                    f"V7.1 CNN52 | Cartas: {total} | "
                    f"FPS: {fps:.1f}",
                    (15, 25),
                    0.65,
                    (0, 255, 255),
                    2
                )

                texto(
                    vista,
                    f"Det: {detection_ms:.1f} ms | "
                    f"Rec: {recognition_ms:.1f} ms",
                    (15, 50),
                    0.55,
                    (0, 255, 255)
                )

                render_fin = time.perf_counter()

                medicion = {

                    "cards": total,

                    "capture_ms": capture_ms,

                    "detection_ms": detection_ms,

                    "preprocessing_ms":
                        timings["preprocessing_ms"],

                    "inference_ms":
                        timings["inference_ms"],

                    "postprocessing_ms":
                        timings["postprocessing_ms"],

                    "recognition_ms": recognition_ms,

                    "render_ms": (
                        render_fin
                        - reconocimiento_fin
                    ) * 1000,

                    "total_ms": (
                        render_fin - inicio
                    ) * 1000
                }

                frames_procesados += 1

            if vista is not None:

                mostrar = vista.copy()

                if congelada:

                    texto(
                        mostrar,
                        "CONGELADA",
                        (WIDTH - 180, 25),
                        0.7,
                        (0, 255, 255),
                        2
                    )

                cv2.imshow(
                    WINDOW,
                    mostrar
                )

                cv2.imshow(
                    PANEL_WINDOW,
                    panel
                )

            tecla = cv2.waitKey(1) & 0xFF

            if medicion is not None:

                medicion["cycle_ms"] = (
                    time.perf_counter()
                    - ciclo_inicio
                ) * 1000

                historial.append(
                    medicion
                )

            if tecla in (ord("q"), 27):

                break

            if tecla == 32:

                congelada = not congelada

                if congelada and resultados is not None:

                    imprimir_predicciones(
                        resultados
                    )

                    imprimir_estadisticas(
                        historial
                    )

                else:

                    historial.clear()

                    print("\n[OK] Video reanudado.")

            if tecla == ord("p"):

                imprimir_estadisticas(
                    historial
                )

            if tecla == ord("r"):

                historial.clear()

                print(
                    "[OK] Estadisticas reiniciadas."
                )

            if cv2.getWindowProperty(
                WINDOW,
                cv2.WND_PROP_VISIBLE
            ) < 1:

                break

    finally:

        cam.release()

        cv2.destroyAllWindows()

        print("\n===== RESUMEN FINAL =====")

        print(
            "Fotogramas procesados:",
            frames_procesados
        )

        imprimir_estadisticas(
            historial
        )

        print("[OK] Camara liberada.")

        print("[OK] Detectores originales intactos.")

        print("[OK] Modelo entrenado intacto.")

        print("[OK] Dataset original intacto.")


if __name__ == "__main__":

    main()

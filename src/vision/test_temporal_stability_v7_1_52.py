
"""
Diagnostico cuantitativo de estabilidad temporal V7.1 CNN52 HD.

Referencias espaciales manuales.
Asociacion independiente de las predicciones CNN.
Pruebas con cartas estaticas.
Sin filtrado temporal ni rechazo por confianza.
"""

import csv
import json
import time
import math
import platform
import hashlib

from pathlib import Path
from datetime import datetime
from collections import Counter
from functools import lru_cache

import cv2
import numpy as np

import test_recognition_all_zones_v7_1_52 as vision

from recognize_cards_v7_1 import CardRecognizerV71


# ==========================================
# CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_BASE = (
    ROOT / "models" / "v7_1_definitive_01"
    / "temporal_tests"
)

DURATION = 30.0

CPU_THREADS = 4

MAX_DISTANCE = 15.0

WINDOW = "BLACKJACK V7.1 CNN52 - ESTABILIDAD TEMPORAL"

ORDER = vision.ORDER

ZONES = vision.ZONES

WIDTH = vision.WIDTH

HEIGHT = vision.HEIGHT


# ==========================================
# CONFIGURACION MANUAL
# ==========================================

def solicitar_configuracion(recognizer):

    print("\n===== CONFIGURACION DE LA PRUEBA =====")

    nombre = input(
        "Identificador de prueba: "
    ).strip().upper()

    if not nombre or not all(
        c.isalnum() or c in "-_"
        for c in nombre
    ):
        raise ValueError("Identificador invalido.")

    luces = int(input("Cantidad de focos (1/2/3): "))

    if luces not in [1, 2, 3]:
        raise ValueError("Iluminacion invalida.")

    entorno = input(
        "Entorno fisico (HOME/SCHOOL) [HOME]: "
    ).strip().upper() or "HOME"

    if entorno not in ("HOME", "SCHOOL"):
        raise ValueError("Entorno invalido.")

    detalle_luces = input(
        "Detalle de iluminacion (F1, F2, F1+F2, etc.): "
    ).strip().upper()

    if not detalle_luces:
        raise ValueError("Detalle de iluminacion requerido.")

    altura = float(input("Altura de camara en cm: "))

    if altura <= 0:
        raise ValueError("Altura invalida.")

    esperadas = {}

    utilizadas = set()

    print("\nIntroduce las cartas fisicas de cada zona.")
    print("Ejemplo: 8_T,9_T,A_C")
    print("ENTER si la zona esta vacia.")
    print("C=corazones D=diamantes T=treboles P=picas")

    for zona in ORDER:

        entrada = input(f"{zona}: ").strip().upper()

        cartas = [
            c.strip()
            for c in entrada.split(",")
            if c.strip()
        ]

        limite = 5 if zona == "DEALER" else 4

        if len(cartas) > limite:
            raise ValueError(f"Demasiadas cartas: {zona}")

        for carta in cartas:

            if carta not in recognizer.classes:
                raise ValueError(
                    f"Clase no disponible: {carta}"
                )

            if carta in utilizadas:
                raise ValueError(
                    f"Carta repetida: {carta}"
                )

            utilizadas.add(carta)

        esperadas[zona] = cartas

    return {
        "test_id": nombre,
        "environment": entorno,
        "lighting": luces,
        "lighting_detail": detalle_luces,

        "calibration_file": vision.vision.CONFIG.name,

        "calibration_sha256": hashlib.sha256(
            vision.vision.CONFIG.read_bytes()
        ).hexdigest(),

        "zones": {
            nombre: list(coords)
            for nombre, coords in ZONES.items()
        },

        "player_detector":
            vision.vision.player.__name__,

        "dealer_detector":
            vision.vision.dealer.__name__,

        "max_player_cards": 4,

        "max_dealer_cards": vision.MAX_DEALER_CARDS,

        "dealing_direction":
            "bottom_left_to_top_right",

        "dealer_direction": "left_to_right",

        "model_classes": recognizer.num_classes,

        "model_parameters": recognizer.parameters,

        "platform": platform.system(),

        "diagnostic_script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),

        "integration_script_sha256": hashlib.sha256(
            Path(vision.__file__).read_bytes()
        ).hexdigest(),
        "height_cm": altura,
        "duration_seconds": DURATION,
        "max_distance_px": MAX_DISTANCE,
        "cpu_threads": CPU_THREADS,
        "resolution": [WIDTH, HEIGHT],
        "expected_cards": esperadas,
        "model_epoch": recognizer.source_epoch,
        "model_path": str(recognizer.model_path),
        "model_sha256": hashlib.sha256(
            recognizer.model_path.read_bytes()
        ).hexdigest(),
        "temporal_filter": False,
        "confidence_rejection": False
    }


# ==========================================
# CAMARA
# ==========================================

def abrir_camara():

    backend = (
        cv2.CAP_DSHOW
        if platform.system() == "Windows"
        else cv2.CAP_V4L2
    )

    cam = cv2.VideoCapture(
        vision.CAM["index"],
        backend
    )

    if not cam.isOpened():
        cam.release()
        raise RuntimeError("No se pudo abrir la camara.")

    cam.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    cam.set(cv2.CAP_PROP_FPS, 30)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    return cam


def leer_frame(cam):

    ok, frame = cam.read()

    if not ok:
        raise RuntimeError("Error de lectura de camara.")

    if frame.shape[:2] != (HEIGHT, WIDTH):
        raise RuntimeError(
            f"Resolucion inesperada: {frame.shape}"
        )

    return frame


# ==========================================
# REFERENCIAS ESPACIALES
# ==========================================

def dibujar_zonas(frame):

    vista = frame.copy()

    for zona in ORDER:

        x1, y1, x2, y2 = ZONES[zona]

        cv2.rectangle(
            vista,
            (x1, y1),
            (x2 - 1, y2 - 1),
            vision.COLORS[zona],
            2
        )

        vision.texto(
            vista, zona,
            (x1 + 5, y1 + 18),
            color=vision.COLORS[zona]
        )

    return vista


def calibrar_referencias(cam, config):

    print("\n===== CALIBRACION ESPACIAL =====")
    print("Coloca todas las cartas antes de continuar.")
    print("ESPACIO: congelar referencia.")
    print("Q o ESC: cancelar.")

    while True:

        frame = leer_frame(cam)

        vista = dibujar_zonas(frame)

        vision.texto(
            vista,
            "ESPACIO: congelar referencia",
            (15, HEIGHT - 15),
            0.6,
            (0, 255, 255),
            2
        )

        cv2.imshow(WINDOW, vista)

        tecla = cv2.waitKey(1) & 0xFF

        if tecla == 32:
            break

        if tecla in (ord("q"), 27):
            raise KeyboardInterrupt

    pendientes = [
        (zona, carta)
        for zona in ORDER
        for carta in config["expected_cards"][zona]
    ]

    referencias = []

    def mouse(event, x, y, flags, param):

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if len(referencias) >= len(pendientes):
            return

        zona, carta = pendientes[len(referencias)]

        x1, y1, x2, y2 = ZONES[zona]

        if not (x1 <= x < x2 and y1 <= y < y2):

            print(f"[AVISO] Haz clic dentro de {zona}.")
            return

        if any(
            r["zone"] == zona
            and math.hypot(
                r["x"] - x, r["y"] - y
            ) < 5
            for r in referencias
        ):
            print("[AVISO] Referencia repetida.")
            return

        referencias.append({
            "zone": zona,
            "label": carta,
            "x": int(x),
            "y": int(y)
        })

        print(f"[OK] {zona} {carta}: ({x}, {y})")

    cv2.setMouseCallback(WINDOW, mouse)

    while True:

        vista = dibujar_zonas(frame)

        for ref in referencias:

            x, y = ref["x"], ref["y"]

            cv2.circle(
                vista, (x, y),
                int(MAX_DISTANCE),
                (0, 255, 255), 1
            )

            cv2.circle(
                vista, (x, y),
                4, (0, 255, 0), -1
            )

            vision.texto(
                vista,
                ref["label"],
                (x + 5, max(15, y - 8)),
                color=(0, 255, 0)
            )

        if len(referencias) < len(pendientes):

            zona, carta = pendientes[len(referencias)]

            mensaje = (
                f"Clic en esquina superior izquierda: "
                f"{zona} {carta}"
            )

        else:
            mensaje = "ENTER: confirmar | R: reiniciar"

        vision.texto(
            vista,
            mensaje,
            (15, HEIGHT - 15),
            0.6,
            (0, 255, 255),
            2
        )

        cv2.imshow(WINDOW, vista)

        tecla = cv2.waitKey(30) & 0xFF

        if tecla in (ord("q"), 27):
            raise KeyboardInterrupt

        if tecla == ord("r"):
            referencias.clear()

        if tecla in (10, 13):

            if len(referencias) == len(pendientes):
                break

            print("[AVISO] Faltan referencias.")

    cv2.setMouseCallback(
        WINDOW, lambda *args: None
    )

    return referencias


# ==========================================
# ASOCIACION ESPACIAL UNO A UNO
# ==========================================

def asociar(referencias, detecciones, zona):

    x1, y1, _, _ = ZONES[zona]

    coordenadas = [
        (
            x1 + float(d["esquina"][0]),
            y1 + float(d["esquina"][1])
        )
        for d in detecciones
    ]

    distancias = [
        [
            math.hypot(
                ref["x"] - x,
                ref["y"] - y
            )
            for x, y in coordenadas
        ]
        for ref in referencias
    ]

    @lru_cache(None)
    def resolver(i, usados):

        if i == len(referencias):
            return 0, 0.0, ()

        n, costo, pares = resolver(i + 1, usados)

        mejor = (n, costo, (-1,) + pares)

        for j, distancia in enumerate(distancias[i]):

            if usados & (1 << j):
                continue

            if distancia > MAX_DISTANCE:
                continue

            n, costo, pares = resolver(
                i + 1,
                usados | (1 << j)
            )

            candidato = (
                n + 1,
                costo + distancia,
                (j,) + pares
            )

            # Maximizar asociaciones y despues
            # minimizar la distancia total.

            if (
                candidato[0] > mejor[0]
                or (
                    candidato[0] == mejor[0]
                    and candidato[1] < mejor[1]
                )
            ):
                mejor = candidato

        return mejor

    _, _, asignaciones = resolver(0, 0)

    utilizados = {
        j for j in asignaciones if j >= 0
    }

    sobrantes = [
        j for j in range(len(detecciones))
        if j not in utilizados
    ]

    return asignaciones, sobrantes, coordenadas


# ==========================================
# GUARDADO
# ==========================================

def guardar_csv(path, campos, filas):

    with path.open(
        "x", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=campos
        )

        writer.writeheader()
        writer.writerows(filas)


def guardar_json(path, datos):

    with path.open("x", encoding="utf-8") as f:

        json.dump(
            datos, f,
            indent=4,
            ensure_ascii=False
        )


# ==========================================
# METRICAS INDIVIDUALES
# ==========================================

def resumir_carta(ref, filas):

    aciertos = sum(
        r["status"] == "CORRECT" for r in filas
    )

    errores = sum(
        r["status"] == "WRONG" for r in filas
    )

    omisiones = sum(
        r["status"] == "MISSING" for r in filas
    )

    detectadas = [
        r for r in filas
        if r["status"] != "MISSING"
    ]

    confianzas = [
        r["confidence"] for r in detectadas
    ]

    frecuencias = Counter(
        r["predicted_label"] for r in detectadas
    )

    cambios = 0
    transiciones = 0
    anterior = None

    for r in filas:

        if r["status"] == "MISSING":
            anterior = None
            continue

        actual = r["predicted_label"]

        if anterior is not None:

            transiciones += 1

            if actual != anterior:
                cambios += 1

        anterior = actual

    return {
        "zone": ref["zone"],
        "true_label": ref["label"],
        "frames": len(filas),
        "correct": aciertos,
        "wrong": errores,
        "missing": omisiones,
        "temporal_accuracy":
            aciertos / len(filas) if filas else None,
        "detection_rate":
            len(detectadas) / len(filas) if filas else None,
        "classification_accuracy":
            aciertos / len(detectadas)
            if detectadas else None,
        "label_changes": cambios,
        "valid_transitions": transiciones,
        "confidence_mean":
            float(np.mean(confianzas))
            if confianzas else None,
        "confidence_min":
            float(min(confianzas))
            if confianzas else None,
        "confidence_max":
            float(max(confianzas))
            if confianzas else None,
        "confidence_std":
            float(np.std(confianzas))
            if confianzas else None,
        "prediction_frequency": dict(frecuencias)
    }


# ==========================================
# MEDICION TEMPORAL
# ==========================================

def medir(cam, recognizer, referencias):

    predicciones = []
    frames = []

    referencias_zona = {
        zona: [
            r for r in referencias
            if r["zone"] == zona
        ]
        for zona in ORDER
    }

    print("\n===== INICIO DE MEDICION =====")
    print("No muevas las cartas.")
    print("Duracion:", DURATION, "segundos.")
    print("Q o ESC: finalizar anticipadamente.")

    inicio = time.perf_counter()

    numero_frame = 0

    while time.perf_counter() - inicio < DURATION:

        ciclo = time.perf_counter()

        frame = leer_frame(cam)

        captura_fin = time.perf_counter()

        vista, resultados = vision.detectar_zonas(frame)

        deteccion_fin = time.perf_counter()

        total = vision.reconocer_zonas(
            resultados, recognizer
        )

        reconocimiento_fin = time.perf_counter()

        numero_frame += 1

        instante = captura_fin - inicio

        correctas = 0
        incorrectas = 0
        omitidas = 0
        falsos = 0

        for zona in ORDER:

            refs = referencias_zona[zona]

            dets = resultados[zona]

            asignaciones, extras, coords = asociar(
                refs, dets, zona
            )

            for ref, j in zip(refs, asignaciones):

                fila = {
                    "frame": numero_frame,
                    "elapsed_seconds": instante,
                    "zone": zona,
                    "true_label": ref["label"],
                    "reference_x": ref["x"],
                    "reference_y": ref["y"],
                    "status": "MISSING"
                }

                if j < 0:

                    omitidas += 1

                else:

                    det = dets[j]
                    pred = det["prediccion"]

                    x, y = coords[j]

                    h, w = det["imagen"].shape[:2]

                    correcta = (
                        pred["label"] == ref["label"]
                    )

                    if correcta:
                        correctas += 1
                    else:
                        incorrectas += 1

                    fila.update({
                        "status":
                            "CORRECT" if correcta else "WRONG",
                        "detected_x": x,
                        "detected_y": y,
                        "distance_px": math.hypot(
                            ref["x"] - x,
                            ref["y"] - y
                        ),
                        "predicted_label": pred["label"],
                        "confidence": pred["confidence"],
                        "margin": pred["margin"],
                        "top2_label": pred["top_k"][1]["label"],
                        "top2_confidence":
                            pred["top_k"][1]["confidence"],
                        "top3_label": pred["top_k"][2]["label"],
                        "top3_confidence":
                            pred["top_k"][2]["confidence"],
                        "crop_width": w,
                        "crop_height": h
                    })

                predicciones.append(fila)

            for j in extras:

                det = dets[j]
                pred = det["prediccion"]
                x, y = coords[j]
                h, w = det["imagen"].shape[:2]

                falsos += 1

                predicciones.append({
                    "frame": numero_frame,
                    "elapsed_seconds": instante,
                    "zone": zona,
                    "status": "UNMATCHED",
                    "detected_x": x,
                    "detected_y": y,
                    "predicted_label": pred["label"],
                    "confidence": pred["confidence"],
                    "margin": pred["margin"],
                    "crop_width": w,
                    "crop_height": h
                })

        assert (
            correctas + incorrectas + omitidas
            == len(referencias)
        )

        assert (
            correctas + incorrectas + falsos
            == total
        )

        perfecto = (
            incorrectas == 0
            and omitidas == 0
            and falsos == 0
        )

        vision.dibujar_predicciones(
            vista, resultados
        )

        for ref in referencias:

            cv2.circle(
                vista,
                (ref["x"], ref["y"]),
                int(MAX_DISTANCE),
                (255, 255, 0),
                1
            )

        vision.texto(
            vista,
            f"Frame {numero_frame} | "
            f"OK {correctas} | ERR {incorrectas} | "
            f"MISS {omitidas} | EXTRA {falsos}",
            (15, 25),
            0.6,
            (0, 255, 255),
            2
        )

        vision.texto(
            vista,
            f"Tiempo: {instante:.1f}/{DURATION:.0f}s",
            (15, 50),
            0.55
        )

        cv2.imshow(WINDOW, vista)

        tecla = cv2.waitKey(1) & 0xFF

        frames.append({
            "frame": numero_frame,
            "elapsed_seconds": instante,
            "expected": len(referencias),
            "detected": total,
            "correct": correctas,
            "wrong": incorrectas,
            "missing": omitidas,
            "unmatched": falsos,
            "perfect_frame": int(perfecto),
            "capture_ms":
                (captura_fin - ciclo) * 1000,
            "detection_ms":
                (deteccion_fin - captura_fin) * 1000,
            "recognition_ms":
                (reconocimiento_fin - deteccion_fin) * 1000,
            "cycle_ms":
                (time.perf_counter() - ciclo) * 1000
        })

        if tecla in (ord("q"), 27):
            break

    return (
        predicciones,
        frames,
        time.perf_counter() - inicio
    )


# ==========================================
# INFORME FINAL
# ==========================================

def generar_informe(
    config, referencias, predicciones, frames, elapsed
):

    if not frames:
        raise RuntimeError("No hay fotogramas medidos.")

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = OUTPUT_BASE / (
        config["test_id"] + "_" + timestamp
    )

    output.mkdir(parents=True, exist_ok=False)

    config["references"] = referencias
    config["timestamp"] = timestamp

    guardar_json(output / "config.json", config)

    campos = [
        "frame", "elapsed_seconds", "zone",
        "true_label", "reference_x", "reference_y",
        "status", "detected_x", "detected_y",
        "distance_px", "predicted_label",
        "confidence", "margin",
        "top2_label", "top2_confidence",
        "top3_label", "top3_confidence",
        "crop_width", "crop_height"
    ]

    guardar_csv(
        output / "frame_predictions.csv",
        campos,
        predicciones
    )

    guardar_csv(
        output / "frame_metrics.csv",
        list(frames[0]),
        frames
    )

    metricas_cartas = []

    for ref in referencias:

        filas = [
            r for r in predicciones
            if r.get("true_label") == ref["label"]
            and r["zone"] == ref["zone"]
        ]

        metricas_cartas.append(
            resumir_carta(ref, filas)
        )

    campos_cartas = [
        "zone", "true_label", "frames",
        "correct", "wrong", "missing",
        "temporal_accuracy", "detection_rate",
        "classification_accuracy", "label_changes",
        "valid_transitions", "confidence_mean",
        "confidence_min", "confidence_max",
        "confidence_std", "prediction_frequency"
    ]

    guardar_csv(
        output / "card_metrics.csv",
        campos_cartas,
        [
            {
                **r,
                "prediction_frequency": json.dumps(
                    r["prediction_frequency"]
                )
            }
            for r in metricas_cartas
        ]
    )

    total_frames = len(frames)

    oportunidades = (
        len(referencias) * total_frames
    )

    correctas = sum(r["correct"] for r in frames)
    incorrectas = sum(r["wrong"] for r in frames)
    omitidas = sum(r["missing"] for r in frames)
    extras = sum(r["unmatched"] for r in frames)

    perfectos = sum(
        r["perfect_frame"] for r in frames
    )

    summary = {
        "test_id": config["test_id"],
        "elapsed_seconds": elapsed,
        "frames": total_frames,
        "completed_duration": elapsed >= DURATION,
        "expected_cards": len(referencias),
        "card_opportunities": oportunidades,
        "correct": correctas,
        "wrong": incorrectas,
        "missing": omitidas,
        "unmatched_detections": extras,
        "temporal_accuracy":
            correctas / oportunidades
            if oportunidades else None,
        "perfect_frames": perfectos,
        "perfect_frame_rate":
            perfectos / total_frames,
        "frames_with_unmatched": sum(
            r["unmatched"] > 0 for r in frames
        ),
        "fps": total_frames / elapsed,
        "mean_cycle_ms": float(np.mean([
            r["cycle_ms"] for r in frames
        ])),
        "p95_cycle_ms": float(np.percentile([
            r["cycle_ms"] for r in frames
        ], 95)),
        "cards": metricas_cartas
    }

    guardar_json(output / "summary.json", summary)

    print("\n===== ESTABILIDAD POR CARTA =====")

    for r in metricas_cartas:

        print(
            f"{r['zone']:10} | "
            f"{r['true_label']:5} | "
            f"OK {r['correct']:4} | "
            f"ERR {r['wrong']:4} | "
            f"MISS {r['missing']:4} | "
            f"ACC {r['temporal_accuracy']:.2%} | "
            f"Cambios {r['label_changes']}"
        )

        print("  Predicciones:", r["prediction_frequency"])

        if r["confidence_mean"] is not None:

            print(
                f"  Confianza: "
                f"min={r['confidence_min']:.2%} | "
                f"media={r['confidence_mean']:.2%} | "
                f"max={r['confidence_max']:.2%}"
            )

    print("\n===== RESUMEN GLOBAL =====")

    print("Fotogramas:", total_frames)
    print("Duracion:", round(elapsed, 3))
    print("Aciertos:", correctas)
    print("Errores:", incorrectas)
    print("Omisiones:", omitidas)
    print("Detecciones sin referencia:", extras)

    if oportunidades:

        print(
            "Accuracy temporal:",
            f"{summary['temporal_accuracy']:.2%}"
        )

    else:
        print("Accuracy temporal: N/A (mesa vacia)")

    print(
        "Fotogramas perfectos:",
        f"{perfectos}/{total_frames}",
        f"({summary['perfect_frame_rate']:.2%})"
    )

    print(f"FPS efectivos: {summary['fps']:.2f}")

    print("\nResultados:", output)

    print("[OK] Diagnostico guardado.")
    print("[OK] Sin modificaciones a la CNN.")
    print("[OK] Sin modificaciones al dataset.")


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

def main():

    vision.vision.dealer.MAX = 5

    recognizer = CardRecognizerV71(
        cpu_threads=CPU_THREADS
    )

    assert recognizer.num_classes == 52
    assert recognizer.source_epoch == 94
    assert recognizer.parameters == 235588

    assert vision.vision.CONFIG.name == (
        "game_zones_hd_school_v3.json"
    )

    print("===== ESTABILIDAD TEMPORAL V7.1 CNN52 =====")

    print("Modelo:", recognizer.model_path)
    print("SHA256:", recognizer.model_sha256)
    print("Clases:", recognizer.num_classes)
    print("Epoca:", recognizer.source_epoch)
    print("Parametros:", recognizer.parameters)
    print("Calibracion:", vision.vision.CONFIG.name)
    print("Detector jugadores:", vision.vision.player.__name__)
    print("Detector dealer:", vision.vision.dealer.__name__)

    config = solicitar_configuracion(recognizer)

    vision.warmup(recognizer)

    cam = abrir_camara()

    try:

        cv2.namedWindow(
            WINDOW, cv2.WINDOW_AUTOSIZE
        )

        referencias = calibrar_referencias(
            cam, config
        )

        predicciones, frames, elapsed = medir(
            cam, recognizer, referencias
        )

        generar_informe(
            config,
            referencias,
            predicciones,
            frames,
            elapsed
        )

    finally:

        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":

    try:
        main()
    except KeyboardInterrupt:
        print("\n[AVISO] Prueba cancelada.")

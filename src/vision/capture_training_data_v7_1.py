
"""
BlackjackPrototype - Recolector unificado V7.1 HD.

52 clases.
Tres jugadores y dealer.
Hasta 17 indices simultaneos.
No modifica datasets anteriores.
"""

import csv
import json
import uuid
import platform
import shutil
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

import test_all_zones_hd_v7_1 as vision
import dataset_progress_v7_1 as progress


# ==========================================
# CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "dataset" / "training_v7_hd"
IMAGES = DATASET / "images"
SESSIONS = DATASET / "sessions"
MANIFEST = DATASET / "manifest_v7_1.csv"

CONFIG = ROOT / "config/game_zones_hd_school_v3.json"

DEFAULT_PROFILE = "HOME"

with CONFIG.open(encoding="utf-8") as f:
    config = json.load(f)

CAM = config["camera"]
ZONES = config["zones"]

WIDTH = int(CAM["width"])
HEIGHT = int(CAM["height"])

ORDER = [
    "PLAYER_3",
    "PLAYER_2",
    "PLAYER_1",
    "DEALER"
]

LIMITS = {
    "PLAYER_1": 4,
    "PLAYER_2": 4,
    "PLAYER_3": 4,
    "DEALER": 5
}

DETECTORS = {
    "PLAYER_1": "V7.1",
    "PLAYER_2": "V7.1",
    "PLAYER_3": "V7.1",
    "DEALER": "ESTABLE_MAX5"
}

COLORS = vision.COLORS

CLASSES = set(progress.CARTAS)

WINDOW = "V7.1 HD - MESA COMPLETA"
CROPS = "V7.1 HD - INDICES DE ENTRENAMIENTO"

FIELDS = [
    "session_id",
    "capture_id",
    "timestamp",
    "profile",
    "resolution",
    "height_cm",
    "lighting",
    "zone",
    "detector_version",
    "index_number",
    "hand_size",
    "corner_x",
    "corner_y",
    "frame_x",
    "frame_y",
    "relative_x",
    "relative_y",
    "spatial_position",
    "detection_method",
    "label",
    "image_path",
    "width",
    "height",
    "dealing_direction",
    "calibration_file",
    "normalized_position",
    "lighting_detail"
]

vision.dealer.MAX = 5


# ==========================================
# UTILIDADES
# ==========================================

def nuevo_id():
    return uuid.uuid4().hex[:12]


def escribir_imagen(ruta, imagen):

    if imagen is None or imagen.size == 0:
        raise RuntimeError("Imagen vacia.")

    if not cv2.imwrite(str(ruta), imagen):
        raise RuntimeError(
            f"No se pudo guardar: {ruta}"
        )


def nueva_sesion():

    print("\n===== CONFIGURACION DE SESION =====")

    while True:

        texto = input(
            "Altura de camara en cm [50]: "
        ).strip().replace(",", ".")

        try:
            altura = float(texto or "50")

            if 10 <= altura <= 200:
                break

        except ValueError:
            pass

        print("[ERROR] Altura incorrecta.")

    while True:

        iluminacion = input(
            "Cantidad de focos (1/2/3): "
        ).strip()

        if iluminacion in {"1", "2", "3"}:
            break

        print("[ERROR] Selecciona 1, 2 o 3.")

    while True:

        perfil = input(
            "Entorno fisico HOME/SCHOOL [HOME]: "
        ).strip().upper() or DEFAULT_PROFILE

        if perfil in {"HOME", "SCHOOL"}:
            break

        print("[ERROR] Entorno incorrecto.")

    detalle = input(
        "Detalle de luz (F1, F2, F1+F2, etc.): "
    ).strip().upper()

    sesion = {
        "profile": perfil,
        "lighting_detail": detalle,
        "session_id": nuevo_id(),
        "height_cm": altura,
        "lighting": iluminacion
    }

    print(
        f"[OK] Nueva sesion: "
        f"{sesion['session_id']}"
    )

    return sesion


# ==========================================
# PROCESAMIENTO DE LAS CUATRO ZONAS
# ==========================================

def procesar_frame(frame):

    vista = frame.copy()
    resultados = {}

    for zona in ORDER:

        x1, y1, x2, y2 = map(
            int, ZONES[zona]
        )

        if not (
            0 <= x1 < x2 <= WIDTH
            and 0 <= y1 < y2 <= HEIGHT
        ):
            raise ValueError(
                f"ROI invalida: {zona}"
            )

        roi = frame[y1:y2, x1:x2].copy()

        if zona == "DEALER":

            vista_roi, indices = (
                vision.procesar_dealer(roi)
            )

        else:

            resultado = (
                vision.player.extraer_indices(roi)
            )

            vista_roi = (
                vision.player.dibujar_resultados(
                    roi, resultado
                )
            )

            indices = resultado["indices"]

        resultados[zona] = indices

        vista[y1:y2, x1:x2] = vista_roi

        cv2.rectangle(
            vista,
            (x1, y1),
            (x2 - 1, y2 - 1),
            COLORS[zona],
            2
        )

        cv2.putText(
            vista,
            zona,
            (x1 + 5, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            COLORS[zona],
            1
        )

    return vista, resultados


# ==========================================
# PANEL DE HASTA 17 INDICES
# ==========================================

def construir_panel(resultados, seleccion):

    panel = np.full(
        (800, 1050, 3),
        25,
        dtype=np.uint8
    )

    for fila, zona in enumerate(ORDER):

        base = fila * 200

        indices = resultados[zona]

        activa = zona in seleccion

        estado = (
            "SELECCIONADA"
            if activa else "SOLO VISTA"
        )

        cv2.putText(
            panel,
            f"{zona} | {len(indices)} indices | {estado}",
            (12, base + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            COLORS[zona] if activa else (140, 140, 140),
            1
        )

        for i, indice in enumerate(indices):

            if i >= LIMITS[zona]:
                break

            imagen = indice["imagen"]

            h, w = imagen.shape[:2]

            escala = min(
                175 / w,
                145 / h
            )

            nw = max(1, round(w * escala))
            nh = max(1, round(h * escala))

            ampliada = cv2.resize(
                imagen,
                (nw, nh),
                interpolation=cv2.INTER_NEAREST
            )

            x = 15 + i * 205
            y = base + 34

            panel[y:y+nh, x:x+nw] = ampliada

            cv2.putText(
                panel,
                f"#{indice['numero']} | {w}x{h}",
                (x, base + 192),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1
            )

        cv2.line(
            panel,
            (0, base + 199),
            (1049, base + 199),
            (80, 80, 80),
            1
        )

    return panel


# ==========================================
# ETIQUETADO
# ==========================================

def solicitar_etiquetas(
    resultados, seleccion, anteriores
):

    etiquetas = {}

    print("\n===== ETIQUETADO V7.1 HD =====")

    print("C=corazones")
    print("D=diamantes")
    print("T=treboles")
    print("P=picas")

    print("\nJugadores: abajo-izquierda a arriba-derecha.")
    print("Dealer: izquierda a derecha.")
    print("Escribe CANCELAR para descartar.\n")

    for zona in ORDER:

        if zona not in seleccion:
            continue

        indices = resultados[zona]
        cantidad = len(indices)

        if cantidad > LIMITS[zona]:

            print(
                f"[AVISO] Demasiados indices: {zona}"
            )

            return None

        numeros = [
            indice["numero"]
            for indice in indices
        ]

        if numeros != list(
            range(1, cantidad + 1)
        ):

            print(
                f"[AVISO] Numeracion incorrecta: {zona}"
            )

            return None

        if cantidad == 0:

            print(f"{zona}: sin indices.")

            confirmar = input(
                "Zona realmente vacia? (S/N): "
            ).strip().upper()

            if confirmar != "S":
                return None

            continue

        print(f"\n{zona}: {cantidad} indices")

        confirmar = input(
            f"Hay {cantidad} cartas y todos "
            "los recortes son correctos? (S/N): "
        ).strip().upper()

        if confirmar != "S":
            return None

        previas = anteriores.get(zona, [])

        if len(previas) == cantidad:

            print(
                "Etiquetas anteriores: "
                + ", ".join(previas)
            )

            opcion = input(
                "Reutilizar estas etiquetas? (S/N): "
            ).strip().upper()

            if opcion == "S":

                etiquetas[zona] = previas.copy()
                continue

        while True:

            texto = input(
                f"Introduce {cantidad} etiquetas: "
            ).strip().upper()

            if texto == "CANCELAR":
                return None

            valores = [
                valor.strip()
                for valor in texto.split(",")
            ]

            if len(valores) != cantidad:

                print("[ERROR] Cantidad incorrecta.")
                continue

            if any(
                valor not in CLASSES
                for valor in valores
            ):

                print("[ERROR] Etiquetas invalidas.")
                continue

            if len(set(valores)) != cantidad:

                print("[ERROR] Cartas duplicadas.")
                continue

            etiquetas[zona] = valores

            break

    todas = [
        etiqueta
        for valores in etiquetas.values()
        for etiqueta in valores
    ]

    if not todas:

        print("[AVISO] No hay imagenes para guardar.")
        return None

    if len(set(todas)) != len(todas):

        print(
            "[ERROR] Hay cartas duplicadas "
            "entre las zonas seleccionadas."
        )

        return None

    print("\n===== CONFIRMACION FINAL =====")

    for zona, valores in etiquetas.items():

        print(f"\n{zona}")

        for i, etiqueta in enumerate(valores, 1):
            print(f"  Indice {i}: {etiqueta}")

    print(f"\nTotal: {len(todas)} imagenes.")

    confirmar = input(
        "Guardar esta captura? (S/N): "
    ).strip().upper()

    if confirmar != "S":
        return None

    return etiquetas


# ==========================================
# ALMACENAMIENTO
# ==========================================

def obtener_metadatos_espaciales(zona, indice, hand_size):

    x1, y1, x2, y2 = map(int, ZONES[zona])

    roi_width = x2 - x1
    roi_height = y2 - y1

    if roi_width <= 0 or roi_height <= 0:
        raise ValueError(f"ROI invalida: {zona}")

    corner_x, corner_y = map(
        int, indice["esquina"]
    )

    relative_x = corner_x / roi_width
    relative_y = corner_y / roi_height

    relative_x = max(0.0, min(1.0, relative_x))
    relative_y = max(0.0, min(1.0, relative_y))

    spatial_position = ""

    if zona == "DEALER":

        centro_x, centro_y = indice["centro_carta"]

        centro_relativo = centro_x / roi_width

        spatial_position = max(
            1,
            min(5, int(centro_relativo * 5) + 1)
        )

    direccion = (
        "left_to_right"
        if zona == "DEALER"
        else "bottom_left_to_top_right"
    )

    posicion_normalizada = (
        spatial_position
        if zona == "DEALER"
        else int(indice["numero"])
    )

    return {
        "dealing_direction": direccion,
        "normalized_position": posicion_normalizada,
        "hand_size": int(hand_size),
        "corner_x": corner_x,
        "corner_y": corner_y,
        "frame_x": x1 + corner_x,
        "frame_y": y1 + corner_y,
        "relative_x": round(relative_x, 4),
        "relative_y": round(relative_y, 4),
        "spatial_position": spatial_position,
        "detection_method": indice.get(
            "metodo_deteccion",
            "Otsu_contorno"
        )
    }


def guardar_captura(
    frame,
    vista,
    resultados,
    etiquetas,
    sesion
):

    anteriores = []

    if MANIFEST.exists():

        with MANIFEST.open(
            encoding="utf-8",
            newline=""
        ) as f:

            reader = csv.DictReader(f)

            if reader.fieldnames != FIELDS:

                raise RuntimeError(
                    "El manifiesto tiene "
                    "columnas inesperadas."
                )

            anteriores = list(reader)

    IMAGES.mkdir(
        parents=True, exist_ok=True
    )

    SESSIONS.mkdir(
        parents=True, exist_ok=True
    )

    fecha = datetime.now()

    capture_id = (
        fecha.strftime("%Y%m%d_%H%M%S_%f")
        + "_"
        + nuevo_id()
    )

    carpeta = SESSIONS / capture_id

    carpeta.mkdir(
        parents=True, exist_ok=False
    )

    registros = []
    archivos_creados = []

    temporal = DATASET / (
        f"manifest_{capture_id}.tmp"
    )

    metadata = {
        "capture_id": capture_id,
        "session_id": sesion["session_id"],
        "timestamp": fecha.isoformat(),
        "profile": sesion["profile"],
        "resolution": f"{WIDTH}x{HEIGHT}",
        "height_cm": sesion["height_cm"],
        "lighting": sesion["lighting"],
        "config": str(CONFIG.relative_to(ROOT)),
        "calibration_file": CONFIG.name,
        "lighting_detail": sesion["lighting_detail"],
        "zones": {},
        "total_images": 0
    }

    try:

        escribir_imagen(
            carpeta / "frame_original.png",
            frame
        )

        escribir_imagen(
            carpeta / "frame_detection.png",
            vista
        )

        for zona, valores in etiquetas.items():

            indices = resultados[zona]

            if len(indices) != len(valores):
                raise RuntimeError(
                    "Etiquetas e indices no coinciden."
                )

            metadata["zones"][zona] = {
                "detector": DETECTORS[zona],
                "roi": ZONES[zona],
                "indices": []
            }

            for indice, etiqueta in zip(
                indices, valores
            ):

                numero = indice["numero"]

                imagen = indice["imagen"]

                h, w = imagen.shape[:2]

                nombre = (
                    f"{capture_id}_{zona}_"
                    f"{numero}_{etiqueta}.png"
                )

                ruta = IMAGES / nombre

                archivos_creados.append(ruta)

                escribir_imagen(
                    ruta,
                    imagen
                )

                registro = {
                    "session_id": sesion["session_id"],
                    "capture_id": capture_id,
                    "timestamp": fecha.isoformat(),
                    "profile": sesion["profile"],
                    "resolution": f"{WIDTH}x{HEIGHT}",
                    "height_cm": sesion["height_cm"],
                    "lighting": sesion["lighting"],
                    "zone": zona,
                    "detector_version": DETECTORS[zona],
                    "index_number": numero,
                    **obtener_metadatos_espaciales(
                        zona,
                        indice,
                        len(indices)
                    ),
                    "label": etiqueta,
                    "calibration_file": CONFIG.name,
                    "lighting_detail": sesion["lighting_detail"],
                    "image_path": ruta.relative_to(ROOT).as_posix(),
                    "width": w,
                    "height": h
                }

                registros.append(registro)

                metadata["zones"][zona][
                    "indices"
                ].append(registro)

        metadata["total_images"] = len(registros)

        with (
            carpeta / "metadata.json"
        ).open(
            "w", encoding="utf-8"
        ) as f:

            json.dump(
                metadata,
                f,
                indent=2,
                ensure_ascii=False
            )

        with temporal.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f, fieldnames=FIELDS
            )

            writer.writeheader()
            writer.writerows(anteriores)
            writer.writerows(registros)

        temporal.replace(MANIFEST)

    except Exception:

        for ruta in archivos_creados:
            ruta.unlink(missing_ok=True)

        temporal.unlink(missing_ok=True)

        shutil.rmtree(
            carpeta, ignore_errors=True
        )

        raise

    return capture_id, len(registros)


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

def main():

    sesion = nueva_sesion()

    backend = (
        cv2.CAP_DSHOW
        if platform.system() == "Windows"
        else cv2.CAP_V4L2
    )

    cam = cv2.VideoCapture(
        CAM["index"], backend
    )

    if not cam.isOpened():

        cam.release()

        raise SystemExit(
            "[ERROR] No se pudo abrir la camara."
        )

    cam.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    cam.set(cv2.CAP_PROP_FPS, 30)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    cv2.namedWindow(
        WINDOW, cv2.WINDOW_NORMAL
    )

    cv2.namedWindow(
        CROPS, cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(WINDOW, 960, 540)
    cv2.resizeWindow(CROPS, 1050, 800)

    congelada = False
    guardada = False

    etiquetas_anteriores = {}

    seleccion = set(ORDER)

    frame = None
    vista = None
    resultados = None

    print("\n===== CAPTURA DATASET V7.1 HD =====")
    print("Calibracion:", CONFIG.name)
    print("Detector jugadores: V7.1")
    print("Reparto: abajo-izquierda a arriba-derecha")
    print("Manifiesto:", MANIFEST.name)

    print("1: PLAYER_1")
    print("2: PLAYER_2")
    print("3: PLAYER_3")
    print("4: DEALER")
    print("5: Todas las zonas")
    print("ESPACIO: Congelar / reanudar")
    print("G: Etiquetar y guardar")
    print("N: Nueva sesion")
    print("P: Consultar progreso")
    print("Q: Salir")

    try:

        while True:

            if not congelada:

                ok, frame = cam.read()

                if not ok:

                    print(
                        "[ERROR] Lectura de camara."
                    )

                    break

                if frame.shape[:2] != (
                    HEIGHT, WIDTH
                ):

                    print(
                        "[ERROR] Resolucion inesperada:",
                        frame.shape
                    )

                    break

                vista, resultados = (
                    procesar_frame(frame)
                )

            total = sum(
                len(resultados[zona])
                for zona in seleccion
            )

            display = vista.copy()

            estado = (
                "GUARDADA" if guardada
                else "CONGELADA" if congelada
                else "EN VIVO"
            )

            cv2.putText(
                display,
                f"V7.1 HD | Seleccion: {total} | {estado}",
                (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            panel = construir_panel(
                resultados, seleccion
            )

            cv2.imshow(WINDOW, display)
            cv2.imshow(CROPS, panel)

            tecla = cv2.waitKey(30) & 0xFF

            if tecla == ord("q"):
                break

            elif tecla == ord("1"):
                seleccion = {"PLAYER_1"}

            elif tecla == ord("2"):
                seleccion = {"PLAYER_2"}

            elif tecla == ord("3"):
                seleccion = {"PLAYER_3"}

            elif tecla == ord("4"):
                seleccion = {"DEALER"}

            elif tecla == ord("5"):
                seleccion = set(ORDER)

            elif tecla == 32:

                congelada = not congelada

                if congelada:

                    print(
                        f"\n[OK] Fotograma congelado. "
                        f"Indices seleccionados: {total}"
                    )

                else:

                    guardada = False

                    print(
                        "[OK] Camara reanudada."
                    )

            elif tecla == ord("n"):

                sesion = nueva_sesion()

                etiquetas_anteriores = {}

                congelada = False
                guardada = False

            elif tecla == ord("p"):

                progress.mostrar_progreso()

            elif tecla == ord("g"):

                if not congelada:

                    print(
                        "[AVISO] Congela primero "
                        "con ESPACIO."
                    )

                    continue

                if guardada:

                    print(
                        "[AVISO] Este fotograma "
                        "ya fue guardado."
                    )

                    continue

                etiquetas = solicitar_etiquetas(
                    resultados,
                    seleccion,
                    etiquetas_anteriores
                )

                if etiquetas is None:

                    print(
                        "[AVISO] Captura descartada."
                    )

                    continue

                try:

                    capture_id, cantidad = (
                        guardar_captura(
                            frame,
                            vista,
                            resultados,
                            etiquetas,
                            sesion
                        )
                    )

                except Exception as error:

                    print(
                        f"[ERROR] {error}"
                    )

                    continue

                etiquetas_anteriores.update(
                    etiquetas
                )

                guardada = True

                print("\n[OK] CAPTURA GUARDADA")
                print(f"ID: {capture_id}")
                print(f"Imagenes: {cantidad}")
                print(f"Dataset: {DATASET}")

    finally:

        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

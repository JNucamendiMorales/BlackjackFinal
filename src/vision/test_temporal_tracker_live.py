"""Diagnostico fisico del tracker temporal GAME-09.5.3."""

import argparse
from collections import deque
from statistics import mean
from time import perf_counter

import cv2

from src.vision.vision_config import load_vision_config
from src.vision.vision_adapter import VisionAdapter
from src.vision.vision_observation import MIN_CONFIDENCE
from src.vision.temporal_card_tracker import TemporalCardTracker


GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)
GRAY = (160, 160, 160)
WHITE = (255, 255, 255)
BLUE = (255, 180, 0)

WINDOW = "Blackjack - GAME-09.5.3"


def text(image, value, position, color=WHITE, scale=0.50):

    cv2.putText(
        image,
        value,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )

    cv2.putText(
        image,
        value,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA,
    )


def draw_zones(image, config, players, include_dealer):

    for zone in config.active_zones(players):

        if zone.name == "DEALER" and not include_dealer:
            continue

        cv2.rectangle(
            image,
            (zone.x1, zone.y1),
            (zone.x2 - 1, zone.y2 - 1),
            BLUE,
            1,
        )

        text(
            image,
            zone.name,
            (zone.x1 + 5, zone.y1 + 18),
            BLUE,
        )


def draw_tracks(image, result, window_size):

    height, width = image.shape[:2]

    for track in result.tracks:

        candidate = track.candidate

        x, y = (int(value) for value in track.corner)

        if track.missing_frames:

            color = GRAY

            title = (
                f"ID:{track.track_id} "
                f"AUSENTE {track.missing_frames}"
            )

            detail = "SIN CANDIDATO"

        elif candidate is not None:

            color = GREEN

            title = (
                f"ID:{track.track_id} "
                f"{candidate.label} "
                f"{candidate.current_confidence:.1%}"
            )

            detail = (
                f"ESTABLE "
                f"{candidate.matching_observations}/"
                f"{window_size}"
            )

        else:

            confidence = track.latest_confidence

            color = (
                YELLOW
                if confidence is not None
                and confidence > MIN_CONFIDENCE
                else RED
            )

            title = (
                f"ID:{track.track_id} "
                f"{track.latest_label} "
                f"{confidence:.1%}"
            )

            detail = (
                f"HIST:{track.history_size}/{window_size}"
                if confidence > MIN_CONFIDENCE
                else "CONFIANZA INSUFICIENTE"
            )

        cv2.circle(image, (x, y), 6, color, 2)

        tx = min(max(5, x + 8), max(5, width - 235))

        ty = min(max(20, y - 8), height - 25)

        text(image, title, (tx, ty), color)

        text(
            image,
            detail,
            (tx, ty + 17),
            color,
            0.43,
        )


def draw_panel(
    image,
    result,
    visual_frame,
    fps,
    tracker_ms,
    profile,
    include_dealer,
):

    width = image.shape[1]

    panel = cv2.copyMakeBorder(
        image,
        0,
        100,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(20, 20, 20),
    )

    y = image.shape[0]

    text(
        panel,
        f"GAME-09.5.3 | Perfil: {profile.upper()} | "
        f"Frame: {result.frame_id}",
        (10, y + 20),
    )

    text(
        panel,
        f"FPS: {fps:.2f} | "
        f"Vision: {visual_frame.total_ms:.2f} ms | "
        f"Tracker: {tracker_ms:.3f} ms",
        (10, y + 40),
    )

    text(
        panel,
        f"Observaciones: {visual_frame.count} | "
        f"Tracks: {len(result.tracks)} | "
        f"Estables: {len(result.candidates)} | "
        f"Dealer: {'ON' if include_dealer else 'OFF'}",
        (10, y + 60),
        GREEN,
    )

    text(
        panel,
        "ESPACIO: captura | R: reset | "
        "D: dealer ON/OFF | Q/ESC: salir",
        (10, y + 82),
        WHITE,
    )

    return panel


def print_snapshot(result, visual_frame):

    print()
    print("=" * 65)
    print("CAPTURA TEMPORAL")
    print("=" * 65)

    print("Frame:", result.frame_id)
    print("Observaciones:", visual_frame.count)
    print("Tracks:", len(result.tracks))
    print("Candidatos estables:", len(result.candidates))

    for zone in visual_frame.processed_zones:

        print()
        print(f"[{zone}]")

        tracks = tuple(
            track
            for track in result.tracks
            if track.zone == zone
        )

        if not tracks:

            print("  Sin tracks.")
            continue

        for track in tracks:

            print(
                f"  ID={track.track_id} | "
                f"Label={track.latest_label} | "
                f"Corner={track.corner}"
            )

            if track.latest_confidence is not None:

                print(
                    f"    Confianza: "
                    f"{track.latest_confidence:.4%}"
                )

            print(
                f"    Historial: {track.history_size} | "
                f"Ausencias: {track.missing_frames}"
            )

            candidate = track.candidate

            if candidate is None:

                print("    Estado: NO ESTABLE")

            else:

                print(
                    f"    Estado: ESTABLE | "
                    f"Coincidencias: "
                    f"{candidate.matching_observations}/"
                    f"{candidate.observations}"
                )

                print(
                    f"    Acuerdo: {candidate.agreement:.2%} | "
                    f"Media confianza: "
                    f"{candidate.mean_confidence:.4%} | "
                    f"Media margen: "
                    f"{candidate.mean_margin:.4%}"
                )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profile",
        choices=("home", "school", "school_alt"),
        default="school",
    )

    parser.add_argument(
        "--players",
        type=int,
        choices=(1, 2, 3),
        default=3,
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    config = load_vision_config(args.profile)

    print("GAME-09.5.3 - Seguimiento temporal fisico")
    print("Perfil:", args.profile)
    print("Jugadores:", args.players)
    print("Cargando componentes visuales...", flush=True)

    adapter = VisionAdapter(config, cpu_threads=4)

    tracker = TemporalCardTracker()

    print("Configuracion tracker:", tracker.config)

    camera = cv2.VideoCapture(args.camera)

    cycles = deque(maxlen=120)
    tracker_times = deque(maxlen=120)
    vision_times = deque(maxlen=120)

    total_frames = 0
    capture_failures = 0
    include_dealer = True

    previous_cycle = None
    session_start = None

    try:

        if not camera.isOpened():

            raise RuntimeError(
                "No se pudo abrir la webcam."
            )

        camera.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG"),
        )

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            config.camera.width,
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            config.camera.height,
        )

        camera.set(cv2.CAP_PROP_FPS, 30)

        print(
            "Resolucion reportada:",
            int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "x",
            int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

        print(
            "FPS solicitados: 30 | Reportados:",
            camera.get(cv2.CAP_PROP_FPS),
        )

        print("ESPACIO: imprimir captura")
        print("R: reiniciar tracker")
        print("D: activar/desactivar dealer")
        print("Q/ESC: salir")

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

        session_start = perf_counter()

        while True:

            cycle_start = perf_counter()

            success, frame = camera.read()

            if not success or frame is None:

                capture_failures += 1

                tracker.reset()

                print(
                    "[ERROR] Captura fallida. "
                    "Evidencia temporal invalidada."
                )

                break

            expected_shape = (
                config.camera.height,
                config.camera.width,
                3,
            )

            if frame.shape != expected_shape:

                capture_failures += 1

                tracker.reset()

                print(
                    "[ERROR] Resolucion inesperada:",
                    frame.shape,
                )

                break

            visual_frame = adapter.process(
                frame,
                args.players,
                include_dealer=include_dealer,
            )

            tracker_start = perf_counter()

            result = tracker.update(visual_frame)

            tracker_ms = (
                perf_counter() - tracker_start
            ) * 1000

            tracker_times.append(tracker_ms)

            vision_times.append(visual_frame.total_ms)

            total_frames += 1

            if previous_cycle is not None:

                cycles.append(
                    cycle_start - previous_cycle
                )

            previous_cycle = cycle_start

            fps = 1 / mean(cycles) if cycles else 0.0

            display = frame.copy()

            draw_zones(
                display,
                config,
                args.players,
                include_dealer,
            )

            draw_tracks(
                display,
                result,
                tracker.config.window_size,
            )

            display = draw_panel(
                display,
                result,
                visual_frame,
                fps,
                tracker_ms,
                args.profile,
                include_dealer,
            )

            cv2.imshow(WINDOW, display)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):

                break

            elif key == 32:

                print_snapshot(result, visual_frame)

            elif key in (ord("r"), ord("R")):

                tracker.reset()

                print(
                    "[RESET] Evidencia temporal eliminada."
                )

            elif key in (ord("d"), ord("D")):

                include_dealer = not include_dealer

                print(
                    "[DEALER]",
                    "ON" if include_dealer else "OFF",
                )

    finally:

        tracker.reset()

        camera.release()

        cv2.destroyAllWindows()

        print()
        print("=" * 65)
        print("RESUMEN GAME-09.5.3")
        print("=" * 65)

        print("Frames procesados:", total_frames)
        print("Fallos de captura:", capture_failures)

        if session_start is not None:

            elapsed = perf_counter() - session_start

            print(f"Duracion: {elapsed:.3f} s")

            if elapsed > 0:

                print(
                    f"FPS globales: "
                    f"{total_frames / elapsed:.3f}"
                )

        if cycles:

            print(
                f"FPS ultimos ciclos: "
                f"{1 / mean(cycles):.3f}"
            )

        if vision_times:

            print(
                f"Vision media reciente: "
                f"{mean(vision_times):.3f} ms"
            )

        if tracker_times:

            print(
                f"Tracker media reciente: "
                f"{mean(tracker_times):.3f} ms"
            )

            print(
                f"Tracker maximo reciente: "
                f"{max(tracker_times):.3f} ms"
            )


if __name__ == "__main__":

    main()

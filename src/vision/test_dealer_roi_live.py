"""Diagnostico fisico del ROI dinamico del dealer GAME-09."""

import argparse
from time import monotonic

import cv2

from src.vision.vision_config import load_vision_config
from src.vision.vision_adapter import VisionAdapter
from src.vision.temporal_card_tracker import TemporalCardTracker

from src.vision.dealer_visibility import (
    DealerVisibility,
    DealerVisibilityMode,
)


GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
WHITE = (255, 255, 255)
GRAY = (170, 170, 170)
CYAN = (255, 255, 0)


MODE_NAMES = {
    DealerVisibilityMode.VISIBLE_ONLY: "ROI REDUCIDO",
    DealerVisibilityMode.EXCLUDED: "DEALER EXCLUIDO",
    DealerVisibilityMode.FULL: "ROI COMPLETO",
}


def put_text(
    image,
    message,
    position,
    color=WHITE,
    scale=0.48,
):

    cv2.putText(
        image,
        message,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )

    cv2.putText(
        image,
        message,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA,
    )


def rectangle(image, bounds, color, thickness=2):

    x1, y1, x2, y2 = bounds

    cv2.rectangle(
        image,
        (x1, y1),
        (x2 - 1, y2 - 1),
        color,
        thickness,
    )


def draw_zones(
    image,
    config,
    visibility,
    player_count,
    mode,
):

    for zone in config.active_zones(player_count):

        if zone.name == "DEALER":
            continue

        rectangle(
            image,
            zone.bounds,
            CYAN,
            1,
        )

        put_text(
            image,
            zone.name,
            (zone.x1 + 5, zone.y1 + 18),
            CYAN,
        )

    dealer = config.zone("DEALER")

    if mode == DealerVisibilityMode.VISIBLE_ONLY:

        rectangle(
            image,
            dealer.bounds,
            GRAY,
            1,
        )

        rectangle(
            image,
            visibility.visible_bounds,
            GREEN,
            2,
        )

        x1, y1, _, _ = visibility.visible_bounds

        put_text(
            image,
            "ROI CARTA 1",
            (x1 + 5, y1 + 18),
            GREEN,
        )

        x1, y1, _, _ = visibility.restricted_bounds

        put_text(
            image,
            "SIN PROCESAMIENTO",
            (x1 + 5, y1 + 18),
            GRAY,
        )

    elif mode == DealerVisibilityMode.EXCLUDED:

        rectangle(
            image,
            dealer.bounds,
            GRAY,
            1,
        )

        put_text(
            image,
            "DEALER EXCLUIDO",
            (dealer.x1 + 5, dealer.y1 + 18),
            GRAY,
        )

    else:

        rectangle(
            image,
            dealer.bounds,
            GREEN,
            2,
        )

        put_text(
            image,
            "DEALER COMPLETO",
            (dealer.x1 + 5, dealer.y1 + 18),
            GREEN,
        )


def draw_observations(image, visual, result):

    for observation in visual.observations:

        x, y = (
            int(round(value))
            for value in observation.corner
        )

        stable = any(
            candidate.zone == observation.zone
            and candidate.label == observation.label
            and candidate.corner == observation.corner
            for candidate in result.candidates
        )

        color = GREEN if stable else YELLOW

        cv2.circle(
            image,
            (x, y),
            5,
            color,
            -1,
        )

        message = (
            f"{observation.label} "
            f"{observation.confidence * 100:.1f}%"
        )

        put_text(
            image,
            message,
            (
                max(0, x),
                max(18, y - 8),
            ),
            color,
        )


def print_evidence(
    config,
    visibility,
    mode,
    visual,
    result,
    fps,
):

    print()
    print("=" * 65)
    print("EVIDENCIA GAME-09.7.3.5.4")
    print("=" * 65)

    print("Perfil:", config.profile)
    print("Modo:", mode.value)
    print("Frame:", visual.frame_id)
    print("Zonas procesadas:", visual.processed_zones)

    if mode == DealerVisibilityMode.VISIBLE_ONLY:

        print(
            "ROI aplicado:",
            visibility.visible_bounds,
        )

    elif mode == DealerVisibilityMode.FULL:

        print(
            "ROI aplicado:",
            config.zone("DEALER").bounds,
        )

    else:

        print("ROI aplicado: NINGUNO")

    observations = visual.observations_for("DEALER")

    candidates = result.candidates_for("DEALER")

    print()
    print("Observaciones dealer:", len(observations))
    print("Candidatos estables dealer:", len(candidates))

    print()
    print("========== OBSERVACIONES ==========")

    for card in observations:

        print(
            card.label,
            f"| Confianza: {card.confidence * 100:.4f}%",
            f"| Esquina: {card.corner}",
        )

    print()
    print("========== CANDIDATOS ESTABLES ==========")

    for card in candidates:

        print(
            card.label,
            f"| ID: {card.track_id}",
            f"| Actual: {card.current_confidence * 100:.4f}%",
            f"| Media: {card.mean_confidence * 100:.4f}%",
            f"| Coincidencias: {card.matching_observations}/10",
            f"| Esquina: {card.corner}",
        )

    print()
    print(f"Vision: {visual.total_ms:.3f} ms")
    print(f"FPS promedio: {fps:.3f}")
    print("=" * 65)


def main():

    parser = argparse.ArgumentParser(
        description="Diagnostico fisico del ROI dealer."
    )

    parser.add_argument(
        "--profile",
        choices=("home", "school", "school_alt"),
        default="school_alt",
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
        default=None,
    )

    args = parser.parse_args()

    config = load_vision_config(args.profile)

    visibility = DealerVisibility(config)

    adapter = VisionAdapter(config)

    tracker = TemporalCardTracker()

    camera_index = (
        config.camera.index
        if args.camera is None
        else args.camera
    )

    camera = cv2.VideoCapture(camera_index)

    camera.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*config.camera.fourcc),
    )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        config.camera.width,
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        config.camera.height,
    )

    camera.set(
        cv2.CAP_PROP_FPS,
        config.camera.fps,
    )

    if not camera.isOpened():

        camera.release()

        raise SystemExit(
            "No fue posible abrir la camara."
        )

    window = "BLACKJACK - ROI DINAMICO DEALER"

    mode = DealerVisibilityMode.VISIBLE_ONLY

    frames = 0
    capture_failures = 0
    mode_changes = 0
    snapshots = 0

    maximum_stable = {
        item.value: 0
        for item in DealerVisibilityMode
    }

    started = monotonic()

    print("=" * 65)
    print("GAME-09.7.3.5.4 - ROI FISICO DEALER")
    print("=" * 65)

    print("Perfil:", args.profile)

    print(
        "ROI reducido:",
        visibility.visible_bounds,
    )

    print(
        "ROI completo:",
        config.zone("DEALER").bounds,
    )

    print("1 = ROI reducido")
    print("2 = Dealer excluido")
    print("3 = ROI completo")
    print("S = Evidencia")
    print("R = Reiniciar tracker")
    print("Q / ESC = Salir")

    print()
    print("Modo inicial:", mode.value)

    try:

        cv2.namedWindow(
            window,
            cv2.WINDOW_NORMAL,
        )

        cv2.resizeWindow(
            window,
            1280,
            820,
        )

        while True:

            ok, frame = camera.read()

            if not ok or frame is None:

                capture_failures += 1

                tracker.reset()

                print(
                    "[ERROR] Fallo de captura. "
                    "Evidencia invalidada."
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

            if mode == DealerVisibilityMode.VISIBLE_ONLY:

                visual = adapter.process(
                    frame,
                    args.players,
                    include_dealer=True,
                    dealer_bounds=visibility.visible_bounds,
                )

            elif mode == DealerVisibilityMode.EXCLUDED:

                visual = adapter.process(
                    frame,
                    args.players,
                    include_dealer=False,
                )

            else:

                visual = adapter.process(
                    frame,
                    args.players,
                    include_dealer=True,
                )

            result = tracker.update(visual)

            frames += 1

            duration = monotonic() - started

            fps = frames / max(duration, 1e-9)

            observations = visual.observations_for(
                "DEALER"
            )

            candidates = result.candidates_for(
                "DEALER"
            )

            maximum_stable[mode.value] = max(
                maximum_stable[mode.value],
                len(candidates),
            )

            if mode == DealerVisibilityMode.EXCLUDED:

                assert not observations
                assert not candidates
                assert "DEALER" not in visual.processed_zones

            # Visualizacion independiente del procesamiento.

            display = frame.copy()

            draw_zones(
                display,
                config,
                visibility,
                args.players,
                mode,
            )

            draw_observations(
                display,
                visual,
                result,
            )

            panel = cv2.copyMakeBorder(
                display,
                0,
                100,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=(28, 28, 28),
            )

            y = display.shape[0]

            put_text(
                panel,
                f"MODO: {MODE_NAMES[mode]}",
                (10, y + 20),
                CYAN,
                0.55,
            )

            put_text(
                panel,
                (
                    f"Dealer: {len(observations)} observaciones"
                    f" | {len(candidates)} estables"
                    f" | FPS: {fps:.2f}"
                    f" | Vision: {visual.total_ms:.2f} ms"
                ),
                (10, y + 43),
                WHITE,
            )

            labels = ", ".join(
                card.label
                for card in candidates
            ) or "---"

            put_text(
                panel,
                f"Identidades estables: {labels}",
                (10, y + 65),
                GREEN,
            )

            put_text(
                panel,
                (
                    "1: Reducido | 2: Excluido | 3: Completo"
                    " | S: Evidencia | R: Reset | Q: Salir"
                ),
                (10, y + 86),
                WHITE,
            )

            cv2.imshow(
                window,
                panel,
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):

                break

            new_mode = None

            if key == ord("1"):

                new_mode = DealerVisibilityMode.VISIBLE_ONLY

            elif key == ord("2"):

                new_mode = DealerVisibilityMode.EXCLUDED

            elif key == ord("3"):

                new_mode = DealerVisibilityMode.FULL

            if new_mode is not None and new_mode != mode:

                mode = new_mode

                tracker.reset()

                mode_changes += 1

                print()
                print("[MODO]", mode.value)

                print(
                    "[OK] Evidencia temporal reiniciada."
                )

                continue

            if key in (ord("r"), ord("R")):

                tracker.reset()

                print(
                    "[OK] Tracker reiniciado."
                )

            elif key in (ord("s"), ord("S")):

                print_evidence(
                    config,
                    visibility,
                    mode,
                    visual,
                    result,
                    fps,
                )

                snapshots += 1

    finally:

        camera.release()

        cv2.destroyAllWindows()

        elapsed = monotonic() - started

        print()
        print("=" * 65)
        print("RESUMEN GAME-09.7.3.5.4")
        print("=" * 65)

        print("Frames:", frames)
        print("Fallos de captura:", capture_failures)
        print("Cambios de modo:", mode_changes)
        print("Evidencias registradas:", snapshots)
        print(f"Duracion: {elapsed:.3f} segundos")

        print(
            f"FPS promedio: "
            f"{frames / max(elapsed, 1e-9):.3f}"
        )

        print()
        print("Maximos candidatos estables por modo:")

        for name, count in maximum_stable.items():

            print(f"  {name}: {count}")

        print()
        print("GameEngine utilizado: NO")
        print("Cartas consumidas: 0")
        print("Dependencias nuevas: 0")

        print("=" * 65)


if __name__ == "__main__":

    main()

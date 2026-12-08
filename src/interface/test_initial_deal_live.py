"""Diagnostico fisico integrado del reparto inicial GAME-09."""

import argparse

from collections import deque
from statistics import mean
from time import perf_counter

import cv2

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.vision.vision_config import (
    load_vision_config,
    PROFILE_FILES,
)

from src.vision.vision_observation import MIN_CONFIDENCE

from src.vision.vision_adapter import VisionAdapter

from src.vision.temporal_card_tracker import (
    TemporalCardTracker,
)

from src.vision.dealer_visibility import (
    DealerVisibility,
    DealerVisibilityMode,
)

from src.vision.card_context import CardContext

from src.interface.initial_deal_controller import (
    InitialDealController,
)

from src.vision.test_temporal_tracker_live import (
    text,
    draw_zones,
    draw_tracks,
    GREEN,
    YELLOW,
    WHITE,
)


WINDOW = "Blackjack - GAME-09.6.4"


def create_game(players):

    game = GameEngine()

    game.dispatch(GameEvent.CONTINUE)

    game.dispatch(
        GameEvent.SELECT_PLAYER_COUNT,
        players,
    )

    game.dispatch(GameEvent.CONFIRM)

    if game.state != GameState.INITIAL_DEAL:

        raise RuntimeError(
            "No se pudo iniciar el reparto."
        )

    return game


def draw_privacy(image, visibility):

    x1, y1, x2, y2 = (
        visibility.restricted_bounds
    )

    color = (255, 0, 255)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2 - 1, y2 - 1),
        color,
        2,
    )

    text(
        image,
        "REGION OCULTA - SIN RECONOCIMIENTO",
        (x1 + 8, y1 + 25),
        color,
        0.50,
    )

    text(
        image,
        "Coloca aqui la segunda carta boca abajo",
        (x1 + 8, y1 + 48),
        WHITE,
        0.45,
    )


def draw_status(
    image,
    game,
    plan,
    reason,
    result,
    visual_frame,
    fps,
    tracker_ms,
    profile,
):

    panel = cv2.copyMakeBorder(
        image,
        0,
        155,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(20, 20, 20),
    )

    y = image.shape[0]

    expected = game.player_count * 2 + 1

    text(
        panel,
        f"GAME-09.6.4 | Perfil: {profile.upper()} | "
        f"Ronda: {game.round_number}",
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
        f"Estables: {len(result.candidates)}/{expected} | "
        f"Umbral: >{MIN_CONFIDENCE:.0%}",
        (10, y + 60),
    )

    names = tuple(
        f"PLAYER_{number}"
        for number in range(
            1, game.player_count + 1
        )
    ) + ("DEALER",)

    counts = " | ".join(
        f"{name}: "
        f"{len(result.candidates_for(name))}/"
        f"{1 if name == 'DEALER' else 2}"
        for name in names
    )

    text(
        panel,
        counts,
        (10, y + 80),
    )

    if plan is not None:

        status = "REPARTO LISTO PARA CONFIRMAR"

        color = GREEN

        labels = " | ".join(
            f"{name}: "
            + ", ".join(
                card.label
                for card in plan.cards_for(name)
            )
            for name in names
        )

        text(
            panel,
            labels,
            (10, y + 120),
            GREEN,
        )

    else:

        status = (
            "ESPERANDO: " + reason
        )

        color = YELLOW

    text(
        panel,
        status,
        (10, y + 100),
        color,
    )

    text(
        panel,
        "ESPACIO: confirmar reparto y carta oculta | "
        "R: reiniciar evidencia | Q/ESC: salir",
        (10, y + 143),
        WHITE,
        0.48,
    )

    return panel


def print_official_result(transaction):

    snapshot = transaction.snapshot

    print()
    print("=" * 65)
    print("REPARTO OFICIAL REGISTRADO")
    print("=" * 65)

    for name, player in snapshot["players"].items():

        print()
        print(name)
        print("Cartas:", player["cards"])
        print("Puntuacion:", player["display_total"])
        print("Estado:", player["status"])

    dealer = snapshot["dealer"]

    print()
    print("DEALER")
    print("Cartas:", dealer["cards"])
    print("Puntuacion visible:", dealer["display_total"])
    print("Revelado:", dealer["revealed"])

    print()
    print("Cartas utilizadas:",
          snapshot["deck"]["used_count"])

    print("Cartas disponibles:",
          snapshot["deck"]["remaining_count"])

    print("Identidades desconocidas:",
          snapshot["deck"]["unknown_count"])

    print("Estado oficial:", snapshot["state"])
    print("Jugador activo:", snapshot["active_player"])

    print()
    print("[PASS] REGISTRO FISICO COMPLETADO.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profile",
        choices=tuple(PROFILE_FILES),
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

    context = CardContext(visibility)

    controller = InitialDealController(context)

    game = create_game(args.players)

    original_snapshot = game.public_snapshot()

    original_unknown = game.public_unknown_cards

    print("=" * 65)
    print("GAME-09.6.4 - REPARTO FISICO INTEGRADO")
    print("=" * 65)

    print("Perfil:", args.profile)
    print("Jugadores:", args.players)
    print("Umbral:", f">{MIN_CONFIDENCE:.0%}")

    print("Region visible:",
          visibility.visible_bounds)

    print("Region restringida:",
          visibility.restricted_bounds)

    print()
    print("Cargando CNN local...", flush=True)

    adapter = VisionAdapter(
        config,
        cpu_threads=4,
    )

    tracker = TemporalCardTracker()

    camera_index = (
        config.camera.index
        if args.camera is None
        else args.camera
    )

    camera = cv2.VideoCapture(camera_index)

    cycles = deque(maxlen=120)

    vision_times = deque(maxlen=120)

    tracker_times = deque(maxlen=120)

    frames = 0

    capture_failures = 0

    rejected_confirmations = 0

    registered = False

    previous_cycle = None

    session_start = None

    try:

        if not camera.isOpened():

            raise RuntimeError(
                "No se pudo abrir la webcam."
            )

        camera.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(
                *config.camera.fourcc
            ),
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

        print()
        print("Reparte normalmente.")
        print("Segunda carta del dealer boca abajo.")
        print("ESPACIO: confirmar reparto completo.")
        print("R: reiniciar evidencia.")
        print("Q/ESC: salir.")

        cv2.namedWindow(
            WINDOW,
            cv2.WINDOW_NORMAL,
        )

        session_start = perf_counter()

        while True:

            cycle_start = perf_counter()

            success, frame = camera.read()

            if not success or frame is None:

                capture_failures += 1

                tracker.reset()

                print(
                    "[ERROR] Captura fallida. "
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

            # Aplicar privacidad ANTES de inferencia.

            protected = visibility.prepare(
                frame,
                DealerVisibilityMode.VISIBLE_ONLY,
            )

            visual_frame = adapter.process(
                protected,
                args.players,
                include_dealer=True,
            )

            tracker_start = perf_counter()

            result = tracker.update(
                visual_frame
            )

            tracker_ms = (
                perf_counter() - tracker_start
            ) * 1000

            tracker_times.append(
                tracker_ms
            )

            vision_times.append(
                visual_frame.total_ms
            )

            frames += 1

            if previous_cycle is not None:

                cycles.append(
                    cycle_start - previous_cycle
                )

            previous_cycle = cycle_start

            fps = (
                1 / mean(cycles)
                if cycles else 0.0
            )

            # Evaluacion provisional.
            # No consume ninguna carta.

            plan = None

            reason = ""

            try:

                plan = context.validate_initial_deal(
                    game,
                    visual_frame,
                    result,
                    hidden_confirmed=True,
                )

            except ValueError as error:

                reason = str(error)

            # Mostrar solamente imagen protegida.

            display = protected.copy()

            draw_zones(
                display,
                config,
                args.players,
                True,
            )

            draw_privacy(
                display,
                visibility,
            )

            draw_tracks(
                display,
                result,
                tracker.config.window_size,
            )

            display = draw_status(
                display,
                game,
                plan,
                reason,
                result,
                visual_frame,
                fps,
                tracker_ms,
                args.profile,
            )

            cv2.imshow(
                WINDOW,
                display,
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (
                ord("q"),
                ord("Q"),
                27,
            ):

                break

            if key in (
                ord("r"),
                ord("R"),
            ):

                tracker.reset()

                print(
                    "[RESET] Evidencia provisional "
                    "eliminada."
                )

                continue

            if key != 32:

                continue

            if plan is None:

                rejected_confirmations += 1

                print(
                    "[RECHAZADO]",
                    reason,
                )

                assert (
                    game.public_snapshot()
                    == original_snapshot
                )

                assert (
                    game.public_unknown_cards
                    == original_unknown
                )

                continue

            try:

                # Revalidar el fotograma actual.
                # ESPACIO declara que el dealer
                # coloco su carta oculta.

                transaction = (
                    controller.register_initial_deal(
                        game,
                        visual_frame,
                        result,
                        hidden_confirmed=True,
                    )
                )

            except (
                ValueError,
                RuntimeError,
            ) as error:

                rejected_confirmations += 1

                print(
                    "[RECHAZADO]",
                    error,
                )

                assert (
                    game.public_snapshot()
                    == original_snapshot
                )

                assert (
                    game.public_unknown_cards
                    == original_unknown
                )

                continue

            assert (
                transaction.plan == plan
            )

            assert (
                game.public_snapshot()
                == original_snapshot
            )

            assert (
                game.public_unknown_cards
                == original_unknown
            )

            # Adoptar el nuevo motor activo.

            game = transaction.game

            registered = True

            print_official_result(
                transaction
            )

            # Prueba de integracion de un solo
            # reparto. No se habilita HIT/STAND.

            break

    finally:

        tracker.reset()

        camera.release()

        cv2.destroyAllWindows()

        print()
        print("=" * 65)
        print("RESUMEN GAME-09.6.4")
        print("=" * 65)

        print("Frames procesados:", frames)

        print("Fallos de captura:",
              capture_failures)

        print("Confirmaciones rechazadas:",
              rejected_confirmations)

        print("Reparto registrado:", registered)

        print("Estado oficial:", game.state.value)

        print("Progreso oficial:",
              game.deal_progress)

        print("Cartas restantes:",
              game.remaining_count)

        if session_start is not None:

            elapsed = (
                perf_counter() - session_start
            )

            print(f"Duracion: {elapsed:.3f} s")

            if elapsed > 0:

                print(
                    f"FPS globales: "
                    f"{frames / elapsed:.3f}"
                )

        if cycles:

            print(
                f"FPS recientes: "
                f"{1 / mean(cycles):.3f}"
            )

        if vision_times:

            print(
                f"Vision media reciente: "
                f"{mean(vision_times):.3f} ms"
            )

        if tracker_times:

            print(
                f"Tracker medio reciente: "
                f"{mean(tracker_times):.3f} ms"
            )

            print(
                f"Tracker maximo reciente: "
                f"{max(tracker_times):.3f} ms"
            )


if __name__ == "__main__":

    main()

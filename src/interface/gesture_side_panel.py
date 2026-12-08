
"""Paneles originales con relleno gestual exclusivo V3."""

from time import monotonic

import numpy as np

from PIL import Image, ImageDraw

from src.interface import side_panel as sp

from src.interface.test_full_session_intelligent_live import (
    build_short_justification,
)

from src.interface.side_panel import (
    centered_text,
    SEPARATOR,
    BUTTON_DISABLED,
    BUTTON_BACKGROUND,
    MUTED,
    GREEN,
    WHITE,
)

def draw_progress_box(
    draw,
    title,
    probability,
    *,
    x,
    y,
    width,
    height=72,
    recommended=False,
    progress=0.0,
    validated=False,
):

    """Muestra una accion y su probabilidad de victoria."""

    available = probability is not None

    if not available:

        border = SEPARATOR

        background = BUTTON_DISABLED

        color = MUTED

    elif recommended:

        border = GREEN

        background = (25, 49, 38)

        color = GREEN

    else:

        border = MUTED

        background = BUTTON_BACKGROUND

        color = WHITE

    draw.rounded_rectangle(
        (
            x,
            y,
            x + width - 1,
            y + height - 1,
        ),
        radius=9,
        fill=background,
        outline=border,
        width=3 if recommended else 2,
    )


    progress = max(
        0.0,
        min(1.0, float(progress))
    )

    if progress > 0:

        fill_color = (
            (28, 85, 55)
            if validated
            else (82, 68, 29)
        )

        border_width = (
            3 if recommended else 2
        )

        inner_width = width - border_width * 2

        inner_height = height - border_width * 2

        filled_width = round(
            inner_width * progress
        )

        # Mascara pequena: exclusivamente el recuadro.
        # Respeta las esquinas redondeadas originales.

        mask = Image.new(
            "L",
            (inner_width, inner_height),
            0
        )

        mask_draw = ImageDraw.Draw(mask)

        mask_draw.rounded_rectangle(
            (
                0,
                0,
                inner_width - 1,
                inner_height - 1,
            ),
            radius=max(1, 9 - border_width),
            fill=255
        )

        if filled_width < inner_width:

            mask_draw.rectangle(
                (
                    filled_width,
                    0,
                    inner_width - 1,
                    inner_height - 1
                ),
                fill=0
            )

        draw.bitmap(
            (
                x + border_width,
                y + border_width
            ),
            mask,
            fill=fill_color
        )


    centered_text(
        draw,
        title,
        x=x,
        y=y + 10,
        width=width,
        size=22,
        bold=True,
        color=color,
        padding=5,
    )

    message = (
        f"{probability:.2%}"
        if available
        else "---"
    )

    centered_text(
        draw,
        message,
        x=x,
        y=y + 40,
        width=width,
        size=20,
        minimum=16,
        color=color,
        bold=True,
        padding=5,
    )

class OriginalPanelCache:

    """Panel A principal y panel B de diagnostico."""

    def __init__(self):

        self.version = "A"

        self.gesture_instruction = (
            "1 dedo: HIT | 2 dedos: STAY"
        )

        self.gesture_visible = False

        self._cache_key = None

        self._cached_panel = None

        self._metrics = None

        self._metrics_time = None

        self.renders = 0

        self.reuses = 0

        self.switches = 0

    def toggle(self):

        self.version = (
            "B" if self.version == "A" else "A"
        )

        self._cache_key = None

        self._cached_panel = None

        self._metrics = None

        self._metrics_time = None

        self.switches += 1

        return self.version

    def render(
        self,
        game,
        session,
        publication,
        *,
        camera_active=True,
        clearing=False,
        blocked=False,
        fps=0.0,
        vision_ms=0.0,
        stable_count=0,
        messages=(),
        tracker_result=None,
        now=None,
    ):

        from time import monotonic

        from PIL import Image, ImageDraw

        from src.interface import side_panel as sp

        if now is None:

            now = monotonic()

        snapshot = game.public_snapshot()

        messages = tuple(
            (str(message), tuple(color))
            for message, color in messages
        )

        recommendation = sp.valid_panel_recommendation(
            snapshot,
            publication,
            clearing=clearing,
            blocked=blocked,
        )

        # Actualizar exclusivamente las metricas tecnicas
        # cada medio segundo. Los estados y mensajes no esperan.

        if self.version == "B":

            if (
                self._metrics is None
                or self._metrics_time is None
                or now - self._metrics_time >= 0.50
                or now < self._metrics_time
            ):

                self._metrics = (
                    round(float(fps), 2),
                    round(float(vision_ms), 2),
                    int(stable_count),
                )

                self._metrics_time = now

            metrics = self._metrics

        else:

            metrics = None

        confidence_rows = (
            sp.official_card_confidences(
                snapshot,
                tracker_result,
                clearing=clearing,
            )
            if self.version == "B"
            else ()
        )

        key = (
            self.version,
            snapshot,
            session.deck_cycle,
            clearing,
            blocked,
            publication.status,
            publication.revision,
            publication.reason,
            recommendation,
            messages,
            metrics,
            confidence_rows,
            self.gesture_instruction
                if self.version == "A" else "",
            self.gesture_visible
                if self.version == "A" else False,
        )

        if (
            self._cached_panel is not None
            and key == self._cache_key
        ):

            self.reuses += 1

            return self._cached_panel

        if self.version == "B":

            panel = sp.render_diagnostic_panel(
                snapshot,
                fps=metrics[0],
                vision_ms=metrics[1],
                stable_count=metrics[2],
                deck_cycle=session.deck_cycle,
                confidence_rows=confidence_rows,
                messages=messages,
                clearing=clearing,
                blocked=blocked,
            )

        else:

            justification = (
                build_short_justification(
                    recommendation
                )
                if recommendation is not None
                else ""
            )

            panel = sp.render_panel_b(
                snapshot,
                publication,
                justification=justification,
                clearing=clearing,
                blocked=blocked,
            )

            # El antiguo panel inferior ya no existe.
            # Incorporar instrucciones al panel principal.

            image = Image.fromarray(
                panel[:, :, ::-1].copy()
            )

            draw = ImageDraw.Draw(image)

            final_results = (
                snapshot["state"] == "ROUND_RESULTS"
                and not clearing
                and not blocked
            )

            if final_results:

                # Conservar los resultados y su instruccion
                # ESPACIO: Continuar.

                pass

            elif (
                recommendation is not None
                or self.gesture_visible
            ):

                # Mantener HIT/STAY y reservar espacio
                # para instrucciones debajo de la justificacion.

                draw.rectangle(
                    (0, 630, sp.PANEL_WIDTH - 1, 719),
                    fill=sp.BACKGROUND,
                )

                sp.draw_panel_justification(
                    draw,
                    (
                        justification
                        if recommendation is not None
                        else "Verificando cartas de la mesa."
                    ),
                    y=634,
                    max_height=58,
                )

                sp.centered_text(
                    draw,
                    self.gesture_instruction,
                    y=700,
                    size=15,
                    minimum=13,
                    color=sp.MUTED,
                    bold=True,
                )

            else:

                # Cuando no existe una recomendacion vigente,
                # el espacio de decision muestra instrucciones
                # reales del flujo oficial.

                draw.rectangle(
                    (0, 482, sp.PANEL_WIDTH - 1, 719),
                    fill=sp.BACKGROUND,
                )

                title = (
                    "INDICACIONES"
                    if not blocked
                    else "REVISION PENDIENTE"
                )

                sp.centered_text(
                    draw,
                    title,
                    y=493,
                    size=21,
                    minimum=14,
                    bold=True,
                    color=sp.YELLOW,
                )

                if messages:

                    sp.draw_diagnostic_messages(
                        draw,
                        messages,
                        y=524,
                        max_height=166,
                    )

                else:

                    sp.draw_diagnostic_messages(
                        draw,
                        (
                            (
                                snapshot["message"],
                                (255, 255, 255),
                            ),
                        ),
                        y=524,
                        max_height=166,
                    )

                sp.centered_text(
                    draw,
                    "V: Informacion tecnica",
                    y=700,
                    size=15,
                    minimum=13,
                    color=sp.MUTED,
                )

            panel = sp.panel_to_bgr(image)

        self._cache_key = key

        self._cached_panel = panel

        self.renders += 1

        return panel


class GestureSidePanel(OriginalPanelCache):

    def __init__(self):

        super().__init__()

        self.overlay_key = None

        self.overlay_panel = None

        self.overlay_base = None

        self.overlay_updates = 0

        self.overlay_reuses = 0

        self.last_progress_time = float("-inf")

        self.last_progress = 0.0

        self.last_phase = None

    def toggle(self):

        version = super().toggle()

        self.overlay_key = None

        self.overlay_panel = None

        self.overlay_base = None

        self.last_phase = None

        self.last_progress_time = float("-inf")

        return version

    def render_gesture(
        self,
        game,
        session,
        publication,
        *,
        action=None,
        progress=0.0,
        validated=False,
        instruction="1 dedo: HIT | 2 dedos: STAY",
        **kwargs
    ):

        now = monotonic()

        progress = max(
            0.0,
            min(1.0, float(progress))
        )

        active = (
            game.state.value == "PLAYER_TURN"
            and action in ("HIT", "STAY")
            and progress > 0.0
        )

        self.gesture_instruction = instruction

        self.gesture_visible = active

        # Cambios de fase inmediatos.
        # Progreso normal limitado a 10 Hz.

        phase = (
            game.round_number,
            game.active_player,
            game.state.value,
            action if active else None,
            bool(validated),
            self.version
        )

        if phase != self.last_phase:

            self.last_phase = phase

            self.last_progress = progress

            self.last_progress_time = now

        elif now - self.last_progress_time >= 0.10:

            self.last_progress = progress

            self.last_progress_time = now

        base = super().render(
            game,
            session,
            publication,
            **kwargs
        )

        if self.version != "A" or not active:

            self.overlay_key = None

            self.overlay_panel = None

            self.overlay_base = None

            return base

        progress = self.last_progress

        if validated:

            progress = 1.0

        width = 99

        height = 72

        x = 12 if action == "HIT" else 128

        y = 546

        # El progreso se representa en pixeles.
        # Evitar renderizados por cambios invisibles.

        key = (
            action,
            round(progress * width),
            bool(validated)
        )

        if (
            self.overlay_base is base
            and self.overlay_key == key
            and self.overlay_panel is not None
        ):

            self.overlay_reuses += 1

            return self.overlay_panel

        snapshot = game.public_snapshot()

        recommendation = sp.valid_panel_recommendation(
            snapshot,
            publication,
            clearing=kwargs.get("clearing", False),
            blocked=kwargs.get("blocked", False)
        )

        probability = None

        recommended = False

        if recommendation is not None:

            if (
                action == "HIT"
                and recommendation.hit is not None
                and "pedir" in recommendation.legal_actions
                and "HIT" in snapshot["allowed_events"]
            ):

                probability = (
                    recommendation.hit.win_probability
                )

                recommended = (
                    recommendation.action == "pedir"
                )

            elif (
                action == "STAY"
                and "plantarse" in recommendation.legal_actions
                and "STAND" in snapshot["allowed_events"]
            ):

                probability = (
                    recommendation.stand.win_probability
                )

                recommended = (
                    recommendation.action == "plantarse"
                )

        # Redibujar solamente el cuadro activo.
        # No renderizar de nuevo el panel completo
        # por cada cambio del progreso.

        patch = Image.new(
            "RGB",
            (width, height),
            sp.BACKGROUND
        )

        draw = ImageDraw.Draw(patch)

        draw_progress_box(
            draw,
            action,
            probability,
            x=0,
            y=0,
            width=width,
            height=height,
            recommended=recommended,
            progress=progress,
            validated=validated
        )

        panel = base.copy()

        panel[
            y:y + height,
            x:x + width
        ] = np.asarray(patch)[:, :, ::-1]

        self.overlay_base = base

        self.overlay_key = key

        self.overlay_panel = panel

        self.overlay_updates += 1

        return panel


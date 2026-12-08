"""Panel lateral de presentacion para Blackjack.

No modifica el motor oficial ni realiza inferencias.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from PIL import Image, ImageDraw, ImageFont


PANEL_WIDTH = 239
PANEL_HEIGHT = 720

BACKGROUND = (18, 21, 25)

WHITE = (245, 245, 245)
MUTED = (170, 180, 190)
GREEN = (70, 230, 135)
RED = (255, 85, 85)
YELLOW = (245, 205, 90)
BLUE = (110, 190, 255)

SEPARATOR = (65, 75, 85)

FONT_REGULAR = (
    "/usr/share/fonts/truetype/dejavu/"
    "DejaVuSans.ttf"
)

FONT_BOLD = (
    "/usr/share/fonts/truetype/dejavu/"
    "DejaVuSans-Bold.ttf"
)


STATE_LABELS = {

    "WELCOME": "BIENVENIDA",

    "SELECT_PLAYERS": "ELEGIR JUGADORES",

    "CONFIRM_START": "CONFIRMAR INICIO",

    "INITIAL_DEAL": "REPARTO INICIAL",

    "PLAYER_TURN": "EN PARTIDA",

    "PLAYER_WAIT_CARD": "ESPERANDO CARTA",

    "DEALER_REVEAL": "REVELAR CARTA",

    "DEALER_TURN": "TURNO DEL DEALER",

    "DEALER_WAIT_CARD": "CARTA DEL DEALER",

    "ROUND_RESULTS": "RESULTADOS",

    "ROUND_MENU": "MENU DE RONDA",

    "SHUFFLE_REQUIRED": "BARAJADO",

    "SESSION_ENDED": "FINALIZADO",
}


@lru_cache(maxsize=64)
def get_font(size, bold=False):

    """Carga exclusivamente fuentes locales."""

    filename = FONT_BOLD if bold else FONT_REGULAR

    if not Path(filename).is_file():

        raise FileNotFoundError(
            "Fuente local no disponible: " + filename
        )

    return ImageFont.truetype(
        filename,
        size,
    )


def create_canvas(
    width=PANEL_WIDTH,
    height=PANEL_HEIGHT,
):

    image = Image.new(
        "RGB",
        (width, height),
        BACKGROUND,
    )

    return image, ImageDraw.Draw(image)


def centered_text(
    draw,
    message,
    *,
    y,
    width=PANEL_WIDTH,
    x=0,
    size=24,
    minimum=14,
    color=WHITE,
    bold=False,
    padding=8,
):

    """Centra texto y adapta su tamano al espacio."""

    message = str(message)

    available = width - padding * 2

    if available <= 0:

        raise ValueError(
            "Espacio insuficiente para texto."
        )

    font = get_font(size, bold)

    box = draw.textbbox(
        (0, 0),
        message,
        font=font,
    )

    while (
        box[2] - box[0] > available
        and size > minimum
    ):

        size -= 1

        font = get_font(size, bold)

        box = draw.textbbox(
            (0, 0),
            message,
            font=font,
        )

    text_width = box[2] - box[0]

    text_height = box[3] - box[1]

    if text_width > available:

        raise ValueError(
            "Texto demasiado ancho: " + message
        )

    position = (
        x + (width - text_width) // 2 - box[0],
        y - box[1],
    )

    draw.text(
        position,
        message,
        font=font,
        fill=color,
    )

    return text_height


def separator(
    draw,
    y,
    width=PANEL_WIDTH,
):

    draw.line(
        (14, y, width - 15, y),
        fill=SEPARATOR,
        width=2,
    )


def total_color(total):

    if total > 21:

        return RED

    if total == 21:

        return GREEN

    return WHITE


def panel_to_bgr(image):

    """Convierte la imagen RGB de Pillow a OpenCV."""

    return np.asarray(
        image,
        dtype=np.uint8,
    )[:, :, ::-1].copy()


def render_panel_a(
    snapshot,
    *,
    deck_cycle=1,
    camera_active=False,
    clearing=False,
    blocked=False,
):

    """Construye el panel informativo version A."""

    image, draw = create_canvas()

    state = snapshot["state"]

    active_player = snapshot["active_player"]

    round_number = snapshot["round_number"]

    remaining = snapshot["deck"]["remaining_count"]

    player_count = snapshot["player_count"]

    centered_text(
        draw,
        "BLACKJACK",
        y=19,
        size=30,
        bold=True,
    )

    centered_text(
        draw,
        "INTELIGENTE",
        y=54,
        size=23,
        bold=True,
        color=GREEN,
    )

    separator(draw, 91)

    # Numero de ronda.

    centered_text(
        draw,
        "RONDA",
        y=108,
        size=19,
        bold=True,
        color=MUTED,
    )

    centered_text(
        draw,
        round_number,
        y=133,
        size=43,
        bold=True,
    )

    # Cartas disponibles.

    centered_text(
        draw,
        "CARTAS RESTANTES",
        y=190,
        size=19,
        bold=True,
        color=MUTED,
    )

    centered_text(
        draw,
        remaining,
        y=215,
        size=49,
        bold=True,
        color=(
            YELLOW
            if state == "SHUFFLE_REQUIRED"
            else WHITE
        ),
    )

    # Cantidad de participantes.

    centered_text(
        draw,
        "JUGADORES",
        y=280,
        size=19,
        bold=True,
        color=MUTED,
    )

    centered_text(
        draw,
        player_count,
        y=305,
        size=43,
        bold=True,
    )

    separator(draw, 362)

    # Turno oficial.

    centered_text(
        draw,
        "TURNO ACTUAL",
        y=379,
        size=19,
        bold=True,
        color=MUTED,
    )

    if (
        active_player is not None
        and state in (
            "PLAYER_TURN",
            "PLAYER_WAIT_CARD",
        )
        and not clearing
    ):

        active_label = (
            "JUGADOR "
            + active_player.rsplit("_", 1)[-1]
        )

    elif state in (
        "DEALER_REVEAL",
        "DEALER_TURN",
        "DEALER_WAIT_CARD",
    ):

        active_label = "DEALER"

    else:

        active_label = "---"

    centered_text(
        draw,
        active_label,
        y=407,
        size=28,
        bold=True,
        color=BLUE,
    )

    # Estado de la partida.

    centered_text(
        draw,
        "ESTADO",
        y=460,
        size=19,
        bold=True,
        color=MUTED,
    )

    if blocked:

        state_label = "REVISAR MESA"
        state_color = RED

    elif state == "SHUFFLE_REQUIRED":

        state_label = "BARAJADO"
        state_color = YELLOW

    elif clearing:

        state_label = "DESPEJAR MESA"
        state_color = YELLOW

    else:

        state_label = STATE_LABELS.get(
            state,
            state,
        )

        state_color = GREEN

    centered_text(
        draw,
        state_label,
        y=488,
        size=24,
        minimum=16,
        color=state_color,
        bold=True,
    )

    # Ciclo actual de baraja.

    centered_text(
        draw,
        "CICLO DE BARAJA",
        y=541,
        size=19,
        bold=True,
        color=MUTED,
    )

    centered_text(
        draw,
        deck_cycle,
        y=569,
        size=39,
        bold=True,
    )

    separator(draw, 622)

    # Indicador exclusivo de la version A.

    centered_text(
        draw,
        "CAMARA",
        y=640,
        size=19,
        bold=True,
        color=MUTED,
    )

    centered_text(
        draw,
        "ACTIVA" if camera_active else "INACTIVA",
        y=668,
        size=23,
        bold=True,
        color=GREEN if camera_active else RED,
    )

    return panel_to_bgr(image)


def available_left_space(config):

    """Determina el espacio libre sin invadir las ROI."""

    names = (
        "PLAYER_1",
        "PLAYER_2",
        "PLAYER_3",
        "DEALER",
    )

    return min(
        config.zone(name).x1
        for name in names
    )


def compose_side_panel(display, panel, config):

    """Combina panel y presentacion sin alterar el original.

    Si existe espacio libre suficiente, lo aprovecha.
    En caso contrario, agrega un margen externo.
    """

    height, width = display.shape[:2]

    if panel.shape != (
        PANEL_HEIGHT,
        PANEL_WIDTH,
        3,
    ):

        raise ValueError(
            "Dimensiones invalidas del panel."
        )

    if height < PANEL_HEIGHT:

        raise ValueError(
            "La presentacion tiene altura insuficiente."
        )

    if (
        available_left_space(config) >= PANEL_WIDTH
        and width >= PANEL_WIDTH
    ):

        result = display.copy()

        result[
            :PANEL_HEIGHT,
            :PANEL_WIDTH,
        ] = panel

        return result

    result = np.full(
        (height, width + PANEL_WIDTH, 3),
        20,
        dtype=np.uint8,
    )

    result[
        :PANEL_HEIGHT,
        :PANEL_WIDTH,
    ] = panel

    result[
        :,
        PANEL_WIDTH:,
    ] = display

    return result


# ==========================================================
# PANEL B - BLACKJACK 21
# ==========================================================

SUIT_SYMBOLS = {
    "C": "♥",
    "D": "♦",
    "T": "♣",
    "P": "♠",
}

CARD_RED = (255, 100, 100)

BUTTON_BACKGROUND = (30, 36, 43)

BUTTON_DISABLED = (40, 45, 50)

HAND_STATES = frozenset((
    "PLAYER_TURN",
    "PLAYER_WAIT_CARD",
    "DEALER_REVEAL",
    "DEALER_TURN",
    "DEALER_WAIT_CARD",
    "ROUND_RESULTS",
))


def card_display_token(label):

    """Convierte una identidad publica a su simbolo visual."""

    if label in ("?", "??"):

        return "?", MUTED

    rank, suit = label.rsplit("_", 1)

    symbol = SUIT_SYMBOLS[suit]

    color = (
        CARD_RED
        if suit in ("C", "D")
        else WHITE
    )

    return rank + symbol, color


def hand_display_tokens(cards, total=None):

    """Construye la expresion visual de una mano oficial."""

    tokens = []

    if not cards:

        return (("---", MUTED),)

    for index, label in enumerate(cards):

        value, color = card_display_token(label)

        if index > 0:

            tokens.append((" + ", MUTED))

        tokens.append((value, color))

    if total is not None:

        tokens.append((" = ", MUTED))

        tokens.append((
            str(total),
            total_color(total),
        ))

    return tuple(tokens)


def split_hand_lines(draw, tokens, font, available):

    """Divide una mano sin cortar una carta individual."""

    groups = []

    pending = []

    for message, color in tokens:

        if message in (" + ", " = "):

            pending = [(message, color)]

        else:

            groups.append(
                tuple(pending + [(message, color)])
            )

            pending = []

    lines = []

    current = []

    for group in groups:

        candidate = current + list(group)

        width = sum(
            draw.textlength(text, font=font)
            for text, _ in candidate
        )

        if current and width > available:

            lines.append(tuple(current))

            current = list(group)

        else:

            current = candidate

    if current:

        lines.append(tuple(current))

    return tuple(lines)


def draw_colored_hand(
    draw,
    cards,
    total,
    *,
    y,
    max_height=70,
    preferred_size=22,
):

    """Dibuja cartas y total dentro del espacio asignado."""

    tokens = hand_display_tokens(
        cards,
        total,
    )

    available = PANEL_WIDTH - 24

    for size in range(
        preferred_size,
        15,
        -1,
    ):

        font = get_font(size, False)

        lines = split_hand_lines(
            draw,
            tokens,
            font,
            available,
        )

        line_height = size + 3

        widths = [
            sum(
                draw.textlength(
                    message,
                    font=font,
                )
                for message, _ in line
            )
            for line in lines
        ]

        if (
            len(lines) * line_height <= max_height
            and all(
                width <= available
                for width in widths
            )
        ):

            break

    else:

        raise ValueError(
            "No hay espacio para dibujar la mano."
        )

    for index, line in enumerate(lines):

        x = (PANEL_WIDTH - widths[index]) / 2

        line_y = y + index * line_height

        for message, color in line:

            draw.text(
                (x, line_y),
                message,
                font=font,
                fill=color,
                anchor="lt",
            )

            x += draw.textlength(
                message,
                font=font,
            )

    return len(lines) * line_height


def draw_hand_row(
    draw,
    name,
    cards,
    total,
    *,
    y,
    row_height,
    active=False,
):

    """Dibuja el nombre y las cartas de un participante."""

    if active:

        draw.rounded_rectangle(
            (
                6,
                y,
                PANEL_WIDTH - 7,
                y + row_height - 5,
            ),
            radius=8,
            fill=(27, 39, 43),
            outline=(65, 155, 145),
            width=2,
        )

    centered_text(
        draw,
        name,
        y=y + 7,
        size=21,
        bold=True,
        color=GREEN if active else WHITE,
    )

    draw_colored_hand(
        draw,
        cards,
        total,
        y=y + 39,
        max_height=row_height - 45,
        preferred_size=22,
    )


def valid_panel_recommendation(
    snapshot,
    publication,
    *,
    clearing=False,
    blocked=False,
):

    """Acepta solo recomendaciones publicas del turno actual."""

    if (
        clearing
        or blocked
        or snapshot["state"] != "PLAYER_TURN"
        or publication is None
        or not publication.ready
    ):

        return None

    recommendation = publication.recommendation

    active = snapshot["active_player"]

    if active is None:

        return None

    player = snapshot["players"].get(active)

    dealer = snapshot["dealer"]

    deck = snapshot["deck"]

    if player is None:

        return None

    if dealer["revealed"] or not dealer["cards"]:

        return None

    if (
        recommendation.active_player != active
        or recommendation.round_number
        != snapshot["round_number"]
        or recommendation.player_count
        != snapshot["player_count"]
        or recommendation.player_cards
        != player["cards"]
        or recommendation.player_total
        != player["total"]
        or recommendation.dealer_visible
        != dealer["cards"][0]
        or recommendation.remaining_count
        != deck["remaining_count"]
        or recommendation.unknown_count
        != deck["unknown_count"]
        or recommendation.action
        not in recommendation.legal_actions
    ):

        return None

    return recommendation


def draw_action_box(
    draw,
    title,
    probability,
    *,
    x,
    y,
    width,
    height=72,
    recommended=False,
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


def wrap_panel_text(draw, message, font, available):

    """Divide texto respetando palabras completas."""

    lines = []

    current = ""

    for word in message.split():

        candidate = (
            current + " " + word
            if current
            else word
        )

        if (
            current
            and draw.textlength(
                candidate,
                font=font,
            ) > available
        ):

            lines.append(current)

            current = word

        else:

            current = candidate

    if current:

        lines.append(current)

    return tuple(lines)


def draw_panel_justification(
    draw,
    message,
    *,
    y=635,
    max_height=76,
):

    """Presenta la justificacion existente en varias lineas."""

    if not message:

        return

    available = PANEL_WIDTH - 20

    for size in range(17, 13, -1):

        font = get_font(size, False)

        lines = wrap_panel_text(
            draw,
            message,
            font,
            available,
        )

        line_height = size + 2

        if (
            len(lines) * line_height <= max_height
            and all(
                draw.textlength(
                    line,
                    font=font,
                ) <= available
                for line in lines
            )
        ):

            break

    else:

        raise ValueError(
            "Justificacion demasiado larga."
        )

    for index, line in enumerate(lines):

        centered_text(
            draw,
            line,
            y=y + index * line_height,
            size=size,
            minimum=size,
            color=WHITE,
        )


def draw_round_outcomes(draw, snapshot):

    """Presenta exclusivamente los resultados oficiales."""

    results = snapshot["results"]

    colors = {
        "GANA": GREEN,
        "PIERDE": RED,
        "EMPATE": YELLOW,
    }

    centered_text(
        draw,
        "RESULTADOS",
        y=496,
        size=25,
        bold=True,
        color=YELLOW,
    )

    y = 540

    for number in range(
        1,
        snapshot["player_count"] + 1,
    ):

        name = f"PLAYER_{number}"

        result = results.get(name)

        if result is None:

            continue

        label = result["label"]

        centered_text(
            draw,
            f"Jugador {number}:",
            x=5,
            width=128,
            y=y,
            size=20,
            minimum=15,
            bold=True,
            padding=3,
        )

        centered_text(
            draw,
            label,
            x=133,
            width=101,
            y=y,
            size=20,
            minimum=15,
            bold=True,
            color=colors.get(label, WHITE),
            padding=3,
        )

        y += 35

    separator(draw, 656)

    centered_text(
        draw,
        "ESPACIO: Continuar",
        y=672,
        size=19,
        bold=True,
        color=WHITE,
    )


def render_panel_b(
    snapshot,
    publication=None,
    *,
    justification="",
    clearing=False,
    blocked=False,
):

    """Panel BlackJack 21 orientado al jugador.

    Utiliza exclusivamente el estado publico y la
    publicacion inteligente existente.
    """

    image, draw = create_canvas()

    state = snapshot["state"]

    active = snapshot["active_player"]

    show_hands = (
        state in HAND_STATES
        and not clearing
    )

    centered_text(
        draw,
        "BlackJack 21",
        y=15,
        size=26,
        bold=True,
    )

    separator(draw, 53)

    player_count = snapshot["player_count"]

    if player_count not in (1, 2, 3):

        player_count = 0

    row_count = player_count + 1

    row_height = min(
        140,
        416 // row_count,
    )

    y = 60

    # Manos oficiales de los jugadores.

    for number in range(
        1,
        player_count + 1,
    ):

        name = f"PLAYER_{number}"

        player = snapshot["players"].get(name)

        if show_hands and player:

            cards = player["cards"]

            total = (
                player["total"]
                if cards
                else None
            )

        else:

            cards = ()

            total = None

        draw_hand_row(
            draw,
            f"Jugador {number}",
            cards,
            total,
            y=y,
            row_height=row_height,
            active=(
                show_hands
                and active == name
                and state in (
                    "PLAYER_TURN",
                    "PLAYER_WAIT_CARD",
                )
            ),
        )

        y += row_height

    # Mano publica del dealer.

    dealer = snapshot["dealer"]

    if show_hands:

        if dealer["revealed"]:

            dealer_cards = dealer["cards"]

            dealer_total = (
                dealer["total"]
                if dealer_cards
                else None
            )

        else:

            visible = dealer["cards"][:1]

            dealer_cards = (
                visible + ("??",)
                if visible
                else ()
            )

            dealer_total = None

    else:

        dealer_cards = ()

        dealer_total = None

    draw_hand_row(
        draw,
        "Dealer",
        dealer_cards,
        dealer_total,
        y=y,
        row_height=row_height,
        active=(
            show_hands
            and state in (
                "DEALER_REVEAL",
                "DEALER_TURN",
                "DEALER_WAIT_CARD",
            )
        ),
    )

    separator(draw, 480)

    if (
        state == "ROUND_RESULTS"
        and not clearing
    ):

        draw_round_outcomes(draw, snapshot)

        return panel_to_bgr(image)

    recommendation = valid_panel_recommendation(
        snapshot,
        publication,
        clearing=clearing,
        blocked=blocked,
    )

    # Contexto actual.

    if (
        show_hands
        and active is not None
        and state in (
            "PLAYER_TURN",
            "PLAYER_WAIT_CARD",
        )
    ):

        centered_text(
            draw,
            "TURNO",
            y=490,
            size=17,
            color=MUTED,
            bold=True,
        )

        centered_text(
            draw,
            "JUGADOR " + active.rsplit("_", 1)[-1],
            y=512,
            size=23,
            bold=True,
            color=BLUE,
        )

    else:

        label = STATE_LABELS.get(
            state,
            state,
        )

        if clearing:

            label = "DESPEJAR MESA"

        centered_text(
            draw,
            label,
            y=507,
            size=25,
            bold=True,
            color=YELLOW,
        )

    hit_probability = None

    stay_probability = None

    hit_recommended = False

    stay_recommended = False

    if recommendation is not None:

        if (
            recommendation.hit is not None
            and "pedir" in recommendation.legal_actions
            and "HIT" in snapshot["allowed_events"]
        ):

            hit_probability = (
                recommendation.hit.win_probability
            )

            hit_recommended = (
                recommendation.action == "pedir"
            )

        if (
            "plantarse" in recommendation.legal_actions
            and "STAND" in snapshot["allowed_events"]
        ):

            stay_probability = (
                recommendation.stand.win_probability
            )

            stay_recommended = (
                recommendation.action == "plantarse"
            )

    draw_action_box(
        draw,
        "HIT",
        hit_probability,
        x=12,
        y=546,
        width=99,
        recommended=hit_recommended,
    )

    draw_action_box(
        draw,
        "STAY",
        stay_probability,
        x=128,
        y=546,
        width=99,
        recommended=stay_recommended,
    )

    # Nunca mostrar justificaciones de contextos obsoletos.

    if recommendation is not None:

        message = justification

    elif blocked:

        message = "Revisa la mesa o la mano indicada."

    elif state == "SHUFFLE_REQUIRED":

        message = "Recoge y mezcla las 52 cartas."

    elif clearing:

        message = "Esperando mesa despejada."

    elif state == "PLAYER_WAIT_CARD":

        message = "Esperando carta."

    elif state == "PLAYER_TURN":

        if (
            publication is not None
            and publication.status.value == "ERROR"
        ):

            message = "Analisis no disponible."

        else:

            message = "Esperando confirmacion o analisis."

    elif state == "INITIAL_DEAL":

        message = "Realiza el reparto inicial."

    elif state == "DEALER_REVEAL":

        message = "Revelar carta oculta."

    elif state == "DEALER_WAIT_CARD":

        message = "El dealer debe pedir carta."

    elif state == "ROUND_RESULTS":

        message = "Ronda finalizada."

    else:

        message = ""

    draw_panel_justification(
        draw,
        message,
    )

    return panel_to_bgr(image)


# ==========================================================
# PANEL TECNICO DEFINITIVO
# ==========================================================


def draw_diagnostic_metric(
    draw,
    label,
    value,
    *,
    y,
    color=WHITE,
):

    """Presenta una metrica con su valor correspondiente."""

    centered_text(
        draw,
        label,
        x=4,
        width=130,
        y=y,
        size=17,
        minimum=13,
        color=MUTED,
        padding=2,
    )

    centered_text(
        draw,
        value,
        x=134,
        width=100,
        y=y,
        size=20,
        minimum=13,
        color=color,
        bold=True,
        padding=2,
    )


def diagnostic_message_lines(
    draw,
    messages,
    font,
    available,
):

    """Adapta los mensajes existentes al ancho del panel."""

    lines = []

    for message, bgr in messages:

        message = str(message)

        message = message.replace(
            "PLAYER_", "Jugador "
        )

        message = message.replace(
            "DEALER", "Dealer"
        )

        # Los mensajes originales utilizan colores OpenCV BGR.
        # Pillow utiliza RGB.

        color = tuple(
            int(channel)
            for channel in reversed(bgr)
        )

        # Mejorar la legibilidad de colores oscuros.

        if max(color) < 100:

            color = WHITE

        wrapped = wrap_panel_text(
            draw,
            message,
            font,
            available,
        )

        for line in wrapped:

            # Dividir palabras demasiado largas.
            # Evita errores con identificadores o excepciones.

            while (
                draw.textlength(line, font=font)
                > available
            ):

                end = 1

                while (
                    end < len(line)
                    and draw.textlength(
                        line[:end + 1],
                        font=font,
                    ) <= available
                ):

                    end += 1

                lines.append((
                    line[:end],
                    color,
                ))

                line = line[end:]

            if line:

                lines.append((line, color))

    return tuple(lines)


def draw_diagnostic_messages(
    draw,
    messages,
    *,
    y=333,
    max_height=286,
):

    """Muestra mensajes operativos dentro del panel."""

    available = PANEL_WIDTH - 20

    if not messages:

        messages = (
            (
                "Sin indicaciones pendientes.",
                (220, 220, 220),
            ),
        )

    for size in range(17, 12, -1):

        font = get_font(size, False)

        lines = diagnostic_message_lines(
            draw,
            messages,
            font,
            available,
        )

        line_height = size + 4

        capacity = max_height // line_height

        if len(lines) <= capacity:

            break

    # Si excepcionalmente no cabe todo, indicar que
    # existen mensajes adicionales en la terminal.

    if len(lines) > capacity:

        lines = (
            lines[:capacity - 1]
            + (
                (
                    "... Ver terminal",
                    YELLOW,
                ),
            )
        )

    for index, (message, color) in enumerate(lines):

        draw.text(
            (
                10,
                y + index * line_height,
            ),
            message,
            font=font,
            fill=color,
            anchor="lt",
        )

    return len(lines)


def official_card_confidences(
    snapshot,
    tracker_result,
    *,
    clearing=False,
):

    """Consulta evidencia actual sin modificar cartas oficiales."""

    from math import isfinite

    from src.vision.vision_observation import MIN_CONFIDENCE

    if clearing:

        return ()

    state = snapshot["state"]

    active = snapshot["active_player"]

    if (
        state in ("PLAYER_TURN", "PLAYER_WAIT_CARD")
        and active is not None
        and active in snapshot["players"]
    ):

        zone = active

        cards = snapshot["players"][active]["cards"]

    elif (
        state in (
            "DEALER_REVEAL",
            "DEALER_TURN",
            "DEALER_WAIT_CARD",
            "ROUND_RESULTS",
        )
        and snapshot["dealer"]["revealed"]
    ):

        zone = "DEALER"

        cards = snapshot["dealer"]["cards"]

    else:

        return ()

    rows = []

    for label in cards:

        matches = []

        if tracker_result is not None:

            for track in tracker_result.tracks:

                candidate = track.candidate

                if candidate is None:

                    continue

                if track.missing_frames != 0:

                    continue

                if track.zone != zone:

                    continue

                if candidate.zone != zone:

                    continue

                if candidate.label != label:

                    continue

                if track.latest_label != label:

                    continue

                if candidate.track_id != track.track_id:

                    continue

                if candidate.frame_id != tracker_result.frame_id:

                    continue

                if candidate.timestamp != tracker_result.timestamp:

                    continue

                confidence = float(
                    candidate.current_confidence
                )

                mean_confidence = float(
                    candidate.mean_confidence
                )

                if not (
                    isfinite(confidence)
                    and isfinite(mean_confidence)
                    and MIN_CONFIDENCE < confidence <= 1.0
                    and MIN_CONFIDENCE < mean_confidence <= 1.0
                ):

                    continue

                matches.append(confidence)

        if len(matches) == 1:

            percentage = f"{matches[0]:.1%}"

        else:

            percentage = "---"

        rows.append((
            zone,
            label,
            percentage,
        ))

    return tuple(rows)


def render_diagnostic_panel(
    snapshot,
    *,
    fps=0.0,
    vision_ms=0.0,
    stable_count=0,
    deck_cycle=1,
    messages=(),
    clearing=False,
    blocked=False,
    confidence_rows=(),
):

    """Informacion tecnica sin instrucciones de teclado."""

    image, draw = create_canvas()

    state = snapshot["state"]

    compact_results = (
        state == "ROUND_RESULTS"
        and not clearing
    )

    centered_text(
        draw,
        "INFORMACION",
        y=13,
        size=24,
        bold=True,
    )

    centered_text(
        draw,
        "TECNICA",
        y=42,
        size=22,
        bold=True,
        color=BLUE,
    )

    separator(draw, 72)

    draw_diagnostic_metric(
        draw,
        "FPS",
        f"{fps:.2f}",
        y=83,
        color=GREEN,
    )

    draw_diagnostic_metric(
        draw,
        "Vision",
        f"{vision_ms:.2f} ms",
        y=111,
    )

    draw_diagnostic_metric(
        draw,
        "Estables",
        stable_count,
        y=139,
    )

    separator(draw, 169)

    draw_diagnostic_metric(
        draw,
        "Ronda",
        snapshot["round_number"],
        y=181,
    )

    draw_diagnostic_metric(
        draw,
        "Cartas restantes",
        snapshot["deck"]["remaining_count"],
        y=207,
    )

    draw_diagnostic_metric(
        draw,
        "Jugadores",
        snapshot["player_count"],
        y=233,
    )

    draw_diagnostic_metric(
        draw,
        "Ciclo de baraja",
        deck_cycle,
        y=259,
    )

    separator(draw, 285)

    if blocked:

        label = "REVISION PENDIENTE"
        color = YELLOW

    elif state == "SHUFFLE_REQUIRED":

        label = "BARAJADO"
        color = YELLOW

    elif clearing:

        label = "MESA EN LIMPIEZA"
        color = YELLOW

    else:

        label = STATE_LABELS.get(state, state)
        color = BLUE

    centered_text(
        draw,
        label,
        y=299,
        size=21 if compact_results else 22,
        minimum=14,
        bold=True,
        color=color,
    )

    active = snapshot["active_player"]

    zone = None

    cards = ()

    total = None

    if not clearing:

        if (
            state in (
                "PLAYER_TURN",
                "PLAYER_WAIT_CARD",
            )
            and active in snapshot["players"]
        ):

            zone = active

            data = snapshot["players"][active]

            cards = data["cards"]

            total = data["total"]

        elif (
            state in (
                "DEALER_REVEAL",
                "DEALER_TURN",
                "DEALER_WAIT_CARD",
                "ROUND_RESULTS",
            )
        ):

            zone = "DEALER"

            dealer = snapshot["dealer"]

            if dealer["revealed"]:

                cards = dealer["cards"]

                total = dealer["total"]

            else:

                cards = dealer["cards"][:1] + ("??",)

    if zone is not None:

        title = (
            "Dealer"
            if zone == "DEALER"
            else "Jugador " + zone.rsplit("_", 1)[-1]
        )

        centered_text(
            draw,
            title,
            y=339,
            size=21 if compact_results else 23,
            bold=True,
        )

        centered_text(
            draw,
            "CARTA",
            x=8,
            width=94,
            y=382,
            size=16,
            color=MUTED,
            bold=True,
        )

        centered_text(
            draw,
            "CONFIANZA CNN",
            x=104,
            width=127,
            y=382,
            size=14,
            minimum=12,
            color=MUTED,
            bold=True,
            padding=2,
        )

        separator(draw, 405)

        y = 418

        for card in cards:

            token, card_color = card_display_token(card)

            matches = [
                percentage
                for row_zone, row_label, percentage
                in confidence_rows
                if row_zone == zone
                and row_label == card
                and card not in ("?", "??")
            ]

            percentage = (
                matches[0]
                if len(matches) == 1
                else "---"
            )

            centered_text(
                draw,
                token,
                x=8,
                width=94,
                y=y,
                size=20 if compact_results else 23,
                color=card_color,
                bold=True,
            )

            centered_text(
                draw,
                percentage,
                x=104,
                width=127,
                y=y + 2,
                size=18 if compact_results else 20,
                color=(
                    MUTED
                    if percentage == "---"
                    else GREEN
                ),
                bold=True,
            )

            y += 28 if compact_results else 36

        separator(draw, y + 2)

        if total is not None:

            centered_text(
                draw,
                f"Total: {total}",
                y=y + 15,
                size=19 if compact_results else 20,
                color=total_color(total),
                bold=True,
            )

        elif zone == "DEALER":

            centered_text(
                draw,
                "Total reservado",
                y=y + 15,
                size=17,
                color=MUTED,
            )

    # Utilizar exclusivamente mensajes de estado.
    # Nunca copiar las instrucciones de teclado.

    if (
        state in ("PLAYER_TURN", "PLAYER_WAIT_CARD")
        and not clearing
    ):

        if blocked:

            status = "Revision de evidencia"
            status_color = YELLOW

        elif any(
            str(message).startswith("Mesa reconciliada")
            for message, color in messages
        ):

            status = "Mesa reconciliada"
            status_color = GREEN

        elif any(
            str(message).startswith("CONFIRMAR MANO")
            for message, color in messages
        ):

            status = "Confirmacion pendiente"
            status_color = YELLOW

        elif state == "PLAYER_WAIT_CARD":

            status = "Carta adicional pendiente"
            status_color = YELLOW

        else:

            status = "Verificacion visual"
            status_color = MUTED

        centered_text(
            draw,
            status,
            y=654,
            size=17,
            minimum=13,
            color=status_color,
        )

    elif state == "ROUND_RESULTS" and not clearing:

        # Resultados oficiales en tres columnas.

        results = snapshot["results"]

        separator(draw, 604)

        columns = (
            (5, 86, "JUGADOR"),
            (91, 58, "TOTAL"),
            (149, 85, "ESTADO"),
        )

        for x, width, heading in columns:

            centered_text(
                draw,
                heading,
                x=x,
                width=width,
                y=615,
                size=13,
                minimum=11,
                bold=True,
                color=MUTED,
                padding=2,
            )

        row_y = 640

        for number in range(
            1,
            snapshot["player_count"] + 1,
        ):

            name = f"PLAYER_{number}"

            result = results.get(name)

            if result is None:

                continue

            outcome = result["label"]

            # Obtener la puntuacion oficial.
            # No recalcular valores desde la evidencia CNN.

            player_total = snapshot["players"][name]["total"]

            outcome_color = {
                "GANA": GREEN,
                "PIERDE": RED,
                "EMPATE": YELLOW,
            }.get(outcome, WHITE)

            centered_text(
                draw,
                f"Jugador {number}",
                x=5,
                width=86,
                y=row_y,
                size=16,
                minimum=12,
                bold=True,
                color=WHITE,
                padding=2,
            )

            centered_text(
                draw,
                str(player_total),
                x=91,
                width=58,
                y=row_y,
                size=16,
                bold=True,
                color=total_color(player_total),
                padding=2,
            )

            centered_text(
                draw,
                outcome,
                x=149,
                width=85,
                y=row_y,
                size=16,
                minimum=12,
                bold=True,
                color=outcome_color,
                padding=2,
            )

            row_y += 24

    return panel_to_bgr(image)

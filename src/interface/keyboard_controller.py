"""Interfaz de terminal para el sistema BlackjackFinal."""

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent
from src.blackjack.cards import card_symbol, normalize_card


WIDTH = 60


PLAYER_STATUS_LABELS = {
    "WAITING": "Esperando turno",
    "PLAYING": "Jugando",
    "STOOD": "Se queda",
    "BLACKJACK": "Blackjack natural",
    "TWENTY_ONE": "21 puntos",
    "BUST": "Superó 21",
    "CARD_LIMIT": "Límite de cartas",
}


DEALER_STATUS_LABELS = {
    "WAITING": "Esperando reparto",
    "HIDDEN": "Carta oculta",
    "PLAYING": "Evaluando mano",
    "WAIT_CARD": "Esperando carta",
    "STOOD": "Se queda",
    "BLACKJACK": "Blackjack natural",
    "TWENTY_ONE": "21 puntos",
    "BUST": "Superó 21",
    "CARD_LIMIT": "Límite de cartas",
    "SKIPPED": "Turno omitido",
}


STATE_LABELS = {
    "WELCOME": "Bienvenida",
    "SELECT_PLAYERS": "Selección de jugadores",
    "CONFIRM_START": "Confirmación de partida",
    "SHUFFLE_REQUIRED": "Mezcla requerida",
    "INITIAL_DEAL": "Reparto inicial",
    "PLAYER_TURN": "Turno del jugador",
    "PLAYER_WAIT_CARD": "Esperando carta del jugador",
    "DEALER_REVEAL": "Revelación del dealer",
    "DEALER_TURN": "Turno del dealer",
    "DEALER_WAIT_CARD": "Esperando carta del dealer",
    "ROUND_RESULTS": "Resultados",
    "ROUND_MENU": "Menú de continuación",
    "SESSION_ENDED": "Sesión finalizada",
}


def participant_name(name: str) -> str:
    """Convierte identificadores internos a nombres legibles."""

    if name == "DEALER":
        return "DEALER"

    if name.startswith("PLAYER_"):

        number = name.split("_")[-1]

        return f"JUGADOR {number}"

    return name


def format_cards(cards) -> str:
    """Representa cartas públicas sin revelar identidades ocultas."""

    if not cards:
        return "(Sin cartas)"

    symbols = []

    for card in cards:

        if card == "??":

            symbols.append("??")

        else:

            symbols.append(card_symbol(card))

    return "  ".join(symbols)


def render_header(snapshot: dict) -> str:
    """Construye el encabezado de la sesión."""

    state = snapshot["state"]

    state_label = STATE_LABELS.get(state, state)

    lines = [
        "=" * WIDTH,
        "BLACKJACK INTELIGENTE".center(WIDTH),
        "=" * WIDTH,
        f"Estado: {state_label}",
    ]

    if snapshot["round_number"] > 0:

        lines.append(
            f"Ronda: {snapshot['round_number']}"
        )

    if snapshot["player_count"] is not None:

        lines.append(
            f"Jugadores seleccionados: {snapshot['player_count']}"
        )

    deck = snapshot["deck"]

    lines.append(
        f"Cartas disponibles: "
        f"{deck['remaining_count']}/{deck['total_cards']}"
    )

    return chr(10).join(lines)


def render_player(
    name: str,
    data: dict,
    active: bool = False,
) -> str:
    """Construye la representación de una mano pública."""

    title = participant_name(name)

    if active:
        title += "  << TURNO ACTUAL"

    status = PLAYER_STATUS_LABELS.get(
        data["status"],
        data["status"],
    )

    lines = [
        "-" * WIDTH,
        title,
        f"Cartas: {format_cards(data['cards'])}",
        f"Puntuación: {data['display_total']}",
        f"Cantidad de cartas: {data['count']}/4",
        f"Estado: {status}",
    ]

    return chr(10).join(lines)


def render_dealer(data: dict) -> str:
    """Muestra exclusivamente la información pública del dealer."""

    status = DEALER_STATUS_LABELS.get(
        data["status"],
        data["status"],
    )

    total_label = (
        "Puntuación"
        if data["revealed"]
        else "Puntuación visible"
    )

    lines = [
        "-" * WIDTH,
        "DEALER",
        f"Cartas: {format_cards(data['cards'])}",
        f"{total_label}: {data['display_total']}",
        f"Cantidad de cartas: {data['count']}/5",
        f"Estado: {status}",
    ]

    return chr(10).join(lines)


def render_results(snapshot: dict) -> str:
    """Presenta los resultados calculados por el motor."""

    results = snapshot["results"]

    if not results:
        return ""

    lines = [
        "=" * WIDTH,
        "RESULTADOS DE LA RONDA".center(WIDTH),
        "=" * WIDTH,
    ]

    for name, result in results.items():

        lines.extend([
            f"{participant_name(name)}: {result['label']}",
            f"  Puntos jugador: {result['player_total']}",
            f"  Puntos dealer:  {result['dealer_total']}",
            f"  {result['message']}",
            "-" * WIDTH,
        ])

    return chr(10).join(lines)


def render_snapshot(snapshot: dict) -> str:
    """Construye la pantalla completa a partir del estado público."""

    sections = [
        render_header(snapshot),
    ]

    # Mostrar manos únicamente cuando el estado corresponde
    # a una ronda iniciada o finalizada.

    states_with_hands = {
        "INITIAL_DEAL",
        "PLAYER_TURN",
        "PLAYER_WAIT_CARD",
        "DEALER_REVEAL",
        "DEALER_TURN",
        "DEALER_WAIT_CARD",
        "ROUND_RESULTS",
        "ROUND_MENU",
    }

    if snapshot["state"] in states_with_hands:

        for name, data in snapshot["players"].items():

            sections.append(
                render_player(
                    name,
                    data,
                    active=(
                        name == snapshot["active_player"]
                    ),
                )
            )

        sections.append(
            render_dealer(snapshot["dealer"])
        )

        if snapshot["results"]:

            sections.append(
                render_results(snapshot)
            )

    sections.append("-" * WIDTH)

    sections.append(snapshot["message"])

    recipient = snapshot["expected_recipient"]

    if recipient is not None:

        number = snapshot["expected_card_number"]

        visibility = (
            "oculta"
            if snapshot["expected_hidden"]
            else "visible"
        )

        sections.append(
            f"Carta esperada: {participant_name(recipient)} "
            f"| Número: {number} | {visibility}"
        )

    return chr(10).join(sections)


def normalize_input(value: str) -> str:
    """Normaliza una entrada de teclado."""

    if not isinstance(value, str):
        raise ValueError("La entrada debe ser texto.")

    return value.strip().upper()


def parse_command(
    raw: str,
    state: GameState,
    *,
    expected_hidden: bool = False,
) -> tuple[GameEvent, object]:
    """Convierte una entrada en un evento oficial del motor."""

    if not isinstance(state, GameState):
        raise ValueError("Estado de juego invalido.")

    if state == GameState.SESSION_ENDED:
        raise ValueError("La sesion ya finalizo.")

    command = normalize_input(raw)

    # Comando global.
    if command == "SALIR":
        return GameEvent.EXIT, None

    # Estados que requieren continuar.
    if state in (
        GameState.WELCOME,
        GameState.DEALER_TURN,
        GameState.ROUND_RESULTS,
    ):

        if command == "":
            return GameEvent.CONTINUE, None

        raise ValueError("Presiona Enter para continuar.")

    # Seleccion de jugadores.
    if state == GameState.SELECT_PLAYERS:

        if command in ("1", "2", "3"):

            return (
                GameEvent.SELECT_PLAYER_COUNT,
                int(command),
            )

        raise ValueError(
            "Selecciona 1, 2 o 3 jugadores."
        )

    # Confirmacion de inicio.
    if state == GameState.CONFIRM_START:

        if command in ("S", "SI", "SÍ"):
            return GameEvent.CONFIRM, None

        if command in ("N", "NO"):
            return GameEvent.CANCEL, None

        raise ValueError("Escribe S o N.")

    # Confirmacion de mezcla.
    if state == GameState.SHUFFLE_REQUIRED:

        if command in ("S", "SI", "SÍ"):
            return GameEvent.SHUFFLE_CONFIRMED, None

        if command == "J":
            return GameEvent.CHANGE_PLAYERS, None

        raise ValueError(
            "Escribe S para confirmar la mezcla "
            "o J para cambiar jugadores."
        )

    # Reparto inicial.
    if state == GameState.INITIAL_DEAL:

        if command == "OCULTA":

            if not expected_hidden:
                raise ValueError(
                    "No corresponde repartir una carta oculta."
                )

            return GameEvent.HIDDEN_CARD_RESERVED, None

        return (
            GameEvent.CARD_CONFIRMED,
            normalize_card(command),
        )

    # Decisiones del jugador.
    if state == GameState.PLAYER_TURN:

        if command in ("C", "COMER"):
            return GameEvent.HIT, None

        if command in ("Q", "QUEDARSE"):
            return GameEvent.STAND, None

        raise ValueError(
            "Escribe C para comer o Q para quedarte."
        )

    # Registro de cartas adicionales.
    if state in (
        GameState.PLAYER_WAIT_CARD,
        GameState.DEALER_WAIT_CARD,
    ):

        return (
            GameEvent.CARD_CONFIRMED,
            normalize_card(command),
        )

    # Revelacion del dealer.
    if state == GameState.DEALER_REVEAL:

        return (
            GameEvent.HIDDEN_CARD_REVEALED,
            normalize_card(command),
        )

    # Menu de continuacion.
    if state == GameState.ROUND_MENU:

        if command == "R":
            return GameEvent.NEW_ROUND, None

        if command == "J":
            return GameEvent.CHANGE_PLAYERS, None

        raise ValueError(
            "Escribe R para otra ronda, "
            "J para cambiar jugadores o SALIR."
        )

    raise ValueError("Estado sin comandos disponibles.")


def render_prompt(snapshot: dict) -> str:
    """Genera instrucciones segun el estado publico."""

    state = GameState(snapshot["state"])

    if state == GameState.SESSION_ENDED:
        return ""

    if state == GameState.WELCOME:

        text = "Presiona Enter para comenzar."

    elif state == GameState.SELECT_PLAYERS:

        text = "Cantidad de jugadores [1-3]"

    elif state == GameState.CONFIRM_START:

        text = "Confirmar partida [S/N]"

    elif state == GameState.SHUFFLE_REQUIRED:

        text = (
            "Recoge y mezcla las 52 cartas. "
            "[S] Confirmar mezcla | [J] Cambiar jugadores"
        )

    elif state == GameState.INITIAL_DEAL:

        recipient = participant_name(
            snapshot["expected_recipient"]
        )

        number = snapshot["expected_card_number"]

        if snapshot["expected_hidden"]:

            text = (
                "Coloca la segunda carta del dealer boca abajo "
                "y escribe OCULTA. "
                "Tambien se admite una identidad conocida."
            )

        else:

            text = (
                f"Registra carta {number} de {recipient} "
                "(ejemplo: A_C, 10_D, K_P)"
            )

    elif state == GameState.PLAYER_TURN:

        text = "[C] Comer | [Q] Quedarse"

    elif state in (
        GameState.PLAYER_WAIT_CARD,
        GameState.DEALER_WAIT_CARD,
    ):

        recipient = participant_name(
            snapshot["expected_recipient"]
        )

        number = snapshot["expected_card_number"]

        text = (
            f"Registra carta {number} de {recipient}"
        )

    elif state == GameState.DEALER_REVEAL:

        text = (
            "Voltea la segunda carta del dealer "
            "e introduce su identidad"
        )

    elif state == GameState.DEALER_TURN:

        text = "Presiona Enter para evaluar al dealer."

    elif state == GameState.ROUND_RESULTS:

        text = "Presiona Enter para continuar."

    elif state == GameState.ROUND_MENU:

        text = (
            "[R] Otra ronda | [J] Cambiar jugadores"
        )

    else:

        raise ValueError("Estado sin instrucciones.")

    return text + chr(10) + "[SALIR] Finalizar sesion" + chr(10) + "> "


class KeyboardController:
    """Controlador independiente del motor central."""

    def __init__(self, engine: GameEngine | None = None):

        self.engine = (
            engine if engine is not None else GameEngine()
        )

    def render(self) -> str:
        """Obtiene la pantalla actual."""

        return render_snapshot(
            self.engine.public_snapshot()
        )

    def show(self) -> None:
        """Imprime la pantalla actual."""

        print(self.render())

    def prompt(self) -> str:
        """Obtiene las instrucciones correspondientes."""

        return render_prompt(
            self.engine.public_snapshot()
        )

    def process_command(self, raw: str) -> None:
        """Interpreta un comando y lo envia al motor."""

        event, payload = parse_command(
            raw,
            self.engine.state,
            expected_hidden=self.engine.expected_hidden,
        )

        if event not in self.engine.allowed_events:
            raise ValueError(
                "El evento no esta permitido actualmente."
            )

        self.engine.dispatch(event, payload)


    def run(
        self,
        input_fn=input,
        output_fn=print,
    ) -> None:
        """Ejecuta una sesion interactiva mediante teclado."""

        while self.engine.state != GameState.SESSION_ENDED:

            output_fn("")
            output_fn(self.render())

            try:

                raw = input_fn(self.prompt())

            except (KeyboardInterrupt, EOFError):

                output_fn("")
                output_fn("Entrada interrumpida. Finalizando sesion.")

                self.process_command("SALIR")

                break

            try:

                self.process_command(raw)

            except ValueError as error:

                output_fn(f"ERROR: {error}")
                output_fn(
                    "La partida continua. Intenta nuevamente."
                )

        output_fn("")
        output_fn(self.render())

        output_fn("=" * WIDTH)
        output_fn("Gracias por jugar BlackjackFinal.")
        output_fn("=" * WIDTH)


def main() -> None:
    """Punto de entrada de la interfaz de teclado."""

    controller = KeyboardController()

    controller.run()


if __name__ == "__main__":
    main()

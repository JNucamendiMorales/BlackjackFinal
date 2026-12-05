"""
BLACKJACK FINAL
Puente Python-Prolog V2.

GAME-06.6.3

Comunica conocimiento publico con el sistema experto.
No modifica la partida ni accede a informacion privada.
No utiliza APIs externas ni modelos preentrenados.
"""

from pathlib import Path
from collections import Counter
from time import perf_counter
import json
import math
import shutil
import subprocess

from src.blackjack.cards import (
    FULL_DECK,
    normalize_card,
)

from src.blackjack.hand import Hand
from src.blackjack.rules import DEFAULT_RULES
from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent


ROOT = Path(__file__).resolve().parents[2]

JSON_FILE = (
    ROOT / "src/expert/expert_json_v2.pl"
)

RULES_FILE = (
    ROOT / "src/expert/blackjack_rules_v2.pl"
)

RANK_ORDER = (
    "2", "3", "4", "5", "6", "7",
    "8", "9", "10", "J", "Q", "K", "A",
)

SCHEMA_VERSION = 2


class ExpertBridgeError(RuntimeError):
    """Error de comunicacion con el sistema experto."""


# ============================================================
# 1. VALIDACION Y NORMALIZACION
# ============================================================

def normalize_cards(cards):
    """Normaliza una coleccion de identidades fisicas."""

    if isinstance(cards, (str, bytes)):
        raise ValueError(
            "Se esperaba una coleccion de cartas."
        )

    try:
        normalized = tuple(
            normalize_card(card)
            for card in cards
        )

    except TypeError as exc:
        raise ValueError(
            "Coleccion de cartas invalida."
        ) from exc

    if len(normalized) != len(set(normalized)):
        raise ValueError(
            "Existen identidades de cartas duplicadas."
        )

    return normalized


def card_rank(card):
    """Obtiene el rango canonico de una carta."""

    return normalize_card(card).split("_")[0]


def prolog_rank(card):
    """Convierte una identidad validada a rango Prolog."""

    return card_rank(card).lower()


def build_availability(unknown_cards):
    """
    Calcula las cantidades publicamente desconocidas.

    La coleccion debe incluir la posible identidad
    de la carta oculta del dealer.
    """

    cards = normalize_cards(unknown_cards)

    if not set(cards).issubset(FULL_DECK):
        raise ValueError(
            "Existen cartas fuera de la baraja oficial."
        )

    counts = Counter(
        card_rank(card)
        for card in cards
    )

    availability = {
        rank: counts[rank]
        for rank in RANK_ORDER
    }

    if any(
        amount < 0 or amount > 4
        for amount in availability.values()
    ):
        raise ValueError(
            "Disponibilidad inconsistente por rango."
        )

    return availability


def availability_to_prolog(availability):
    """Convierte cantidades validadas a terminos Prolog."""

    if not isinstance(availability, dict):
        raise ValueError(
            "Disponibilidad invalida."
        )

    if set(availability) != set(RANK_ORDER):
        raise ValueError(
            "Se requieren los trece rangos oficiales."
        )

    for amount in availability.values():

        if type(amount) is not int:
            raise ValueError(
                "Las cantidades deben ser enteras."
            )

        if not 0 <= amount <= 4:
            raise ValueError(
                "Cantidad fuera del intervalo 0-4."
            )

    return "[" + ",".join(
        f"disponible({rank.lower()},"
        f"{availability[rank]})"
        for rank in RANK_ORDER
    ) + "]"


# ============================================================
# 2. PUENTE PRINCIPAL
# ============================================================

class ExpertBridgeV2:

    def __init__(
        self,
        *,
        executable="swipl",
        timeout=5.0,
    ):

        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError(
                "El timeout debe ser positivo y finito."
            )

        resolved = shutil.which(executable)

        if resolved is None:
            raise ExpertBridgeError(
                "No se encontro SWI-Prolog."
            )

        if not JSON_FILE.is_file():
            raise ExpertBridgeError(
                "No se encontro expert_json_v2.pl."
            )

        if not RULES_FILE.is_file():
            raise ExpertBridgeError(
                "No se encontro blackjack_rules_v2.pl."
            )

        self.executable = resolved
        self.timeout = float(timeout)
        self.last_elapsed_ms = None


    # ========================================================
    # 3. CONSTRUCCION SEGURA DE CONSULTAS
    # ========================================================

    def build_query(
        self,
        player_cards,
        dealer_visible,
        unknown_cards,
        remaining_count,
        *,
        turn_active=True,
    ):

        player_cards = normalize_cards(
            player_cards
        )

        dealer_visible = normalize_card(
            dealer_visible
        )

        unknown_cards = normalize_cards(
            unknown_cards
        )

        if type(turn_active) is not bool:
            raise ValueError(
                "turn_active debe ser booleano."
            )

        if type(remaining_count) is not int:
            raise ValueError(
                "remaining_count debe ser entero."
            )

        if not 0 <= remaining_count <= (
            DEFAULT_RULES.total_cards
        ):
            raise ValueError(
                "Cantidad fisica restante invalida."
            )

        if not (
            DEFAULT_RULES.initial_cards
            <= len(player_cards)
            <= DEFAULT_RULES.max_player_cards
        ):
            raise ValueError(
                "Cantidad de cartas del jugador invalida."
            )

        # Valida la mano utilizando las reglas del motor.

        Hand(
            player_cards,
            max_cards=DEFAULT_RULES.max_player_cards,
        )

        if dealer_visible in player_cards:
            raise ValueError(
                "El jugador y dealer comparten una carta."
            )

        public_cards = set(player_cards)

        public_cards.add(dealer_visible)

        unknown_set = set(unknown_cards)

        if public_cards.intersection(unknown_set):
            raise ValueError(
                "Una carta publica aparece como desconocida."
            )

        # Durante el analisis existe exactamente una carta
        # oculta del dealer pendiente de revelar.

        if len(unknown_cards) != remaining_count + 1:
            raise ValueError(
                "Las cartas desconocidas no coinciden "
                "con las restantes y la carta oculta."
            )

        availability = build_availability(
            unknown_cards
        )

        prolog_availability = availability_to_prolog(
            availability
        )

        prolog_cards = "[" + ",".join(
            prolog_rank(card)
            for card in player_cards
        ) + "]"

        visible = prolog_rank(dealer_visible)

        active = (
            "true"
            if turn_active
            else "false"
        )

        return (
            "emitir_analisis_json("
            f"{prolog_cards},"
            f"{visible},"
            f"{prolog_availability},"
            f"{remaining_count},"
            f"{active})"
        )


    # ========================================================
    # 4. COMUNICACION LOCAL CON SWI-PROLOG
    # ========================================================

    def _execute(self, query):

        self.last_elapsed_ms = None

        start = perf_counter()

        try:

            result = subprocess.run(
                [
                    self.executable,
                    "-q",
                    "-s",
                    str(JSON_FILE),
                    "-g",
                    query,
                    "-t",
                    "halt",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.timeout,
                check=False,
                shell=False,
            )

        except subprocess.TimeoutExpired as exc:

            raise ExpertBridgeError(
                "Tiempo de espera agotado en SWI-Prolog."
            ) from exc

        except (OSError, UnicodeError) as exc:

            raise ExpertBridgeError(
                "No fue posible ejecutar o leer SWI-Prolog."
            ) from exc

        finally:

            self.last_elapsed_ms = (
                perf_counter() - start
            ) * 1000

        if result.returncode != 0:

            detail = result.stderr.strip()

            raise ExpertBridgeError(
                f"Consulta Prolog fallida "
                f"(codigo {result.returncode}). "
                f"{detail}"
            )

        if result.stderr.strip():

            raise ExpertBridgeError(
                "SWI-Prolog produjo una salida de error: "
                + result.stderr.strip()
            )

        if not result.stdout.strip():

            raise ExpertBridgeError(
                "SWI-Prolog no devolvio informacion."
            )

        try:

            data = json.loads(result.stdout)

        except json.JSONDecodeError as exc:

            raise ExpertBridgeError(
                "La respuesta de Prolog no es JSON valido."
            ) from exc

        return data


    # ========================================================
    # 5. VALIDACION DE RESPUESTAS
    # ========================================================

    def _validate_response(
        self,
        data,
        *,
        player_cards,
        dealer_visible,
        unknown_cards,
        remaining_count,
        turn_active,
    ):

        def require(condition, message):

            if not condition:
                raise ExpertBridgeError(
                    "Respuesta inconsistente: " + message
                )

        require(
            isinstance(data, dict),
            "se esperaba un diccionario.",
        )

        require(
            set(data) == {
                "version_esquema",
                "jugador",
                "dealer",
                "baraja",
                "conjunto",
            },
            "estructura principal invalida.",
        )

        require(
            type(data["version_esquema"]) is int
            and data["version_esquema"] == SCHEMA_VERSION,
            "version de esquema incompatible.",
        )

        try:

            player = data["jugador"]
            dealer = data["dealer"]
            deck = data["baraja"]
            joint = data["conjunto"]

            hand = Hand(
                player_cards,
                max_cards=DEFAULT_RULES.max_player_cards,
            )

            availability = build_availability(
                unknown_cards
            )

            unknown_count = len(unknown_cards)

            require(
                player["cartas"] == [
                    card_rank(card)
                    for card in player_cards
                ],
                "rangos del jugador incorrectos.",
            )

            require(
                player["puntuacion"] == hand.total,
                "puntuacion del jugador incorrecta.",
            )

            require(
                player["puntuacion_dura"] == hand.hard_total,
                "puntuacion dura incorrecta.",
            )

            require(
                player["cantidad_cartas"] == hand.count,
                "cantidad de cartas incorrecta.",
            )

            expected_type = (
                "blanda"
                if hand.is_soft
                else "dura"
            )

            require(
                player["tipo"] == expected_type,
                "tipo de mano incorrecto.",
            )

            if hand.is_blackjack:
                expected_state = "blackjack"
            elif hand.is_bust:
                expected_state = "excedida"
            elif hand.is_twenty_one:
                expected_state = "veintiuno"
            elif hand.is_full:
                expected_state = "limite_cartas"
            else:
                expected_state = "abierta"

            require(
                player["estado"] == expected_state,
                "estado de mano incorrecto.",
            )

            require(
                dealer["visible"] == card_rank(
                    dealer_visible
                ),
                "carta visible incorrecta.",
            )

            require(
                deck == {
                    "restantes": remaining_count,
                    "desconocidas": unknown_count,
                    "ocultas": 1,
                },
                "contexto de baraja incorrecto.",
            )

            expected_actions = []

            if turn_active and hand.can_hit:

                if remaining_count > 0:

                    expected_actions.append("pedir")

                expected_actions.append("plantarse")

            require(
                player["acciones_legales"]
                == expected_actions,
                "acciones legales incorrectas.",
            )

            reference = player["estrategia_referencia"]

            require(
                (
                    reference in expected_actions
                    if expected_actions
                    else reference == "ninguna"
                ),
                "estrategia de referencia ilegal.",
            )

            player_scenarios = player["escenarios"]

            dealer_scenarios = dealer["escenarios"]

            positive_ranks = [
                rank
                for rank in RANK_ORDER
                if availability[rank] > 0
            ]

            expected_player_ranks = (
                positive_ranks
                if "pedir" in expected_actions
                else []
            )

            require(
                [
                    item["rango"]
                    for item in player_scenarios
                ] == expected_player_ranks,
                "rangos de escenarios del jugador incorrectos.",
            )

            require(
                [
                    item["rango"]
                    for item in dealer_scenarios
                ] == positive_ranks,
                "rangos de escenarios del dealer incorrectos.",
            )

            for scenario in (
                player_scenarios + dealer_scenarios
            ):

                require(
                    scenario["cantidad"]
                    == availability[scenario["rango"]],
                    "cantidad de rango incorrecta.",
                )

            require(
                player["resumen"]["cantidad_escenarios"]
                == len(player_scenarios),
                "resumen del jugador inconsistente.",
            )

            require(
                dealer["resumen"]["cantidad_escenarios"]
                == len(dealer_scenarios),
                "resumen del dealer inconsistente.",
            )

            expected_pairs = 0
            expected_joint_count = 0

            if "pedir" in expected_actions:

                expected_pairs = (
                    unknown_count * (unknown_count - 1)
                )

                expected_joint_count = sum(
                    1
                    for first in positive_ranks
                    for second in positive_ranks
                    if (
                        first != second
                        or availability[first] >= 2
                    )
                )

            require(
                joint["pares_fisicos"] == expected_pairs,
                "cantidad de pares fisicos incorrecta.",
            )

            require(
                joint["cantidad_escenarios"]
                == expected_joint_count,
                "cantidad de escenarios conjuntos incorrecta.",
            )

        except (
            KeyError,
            TypeError,
            AttributeError,
        ) as exc:

            raise ExpertBridgeError(
                "La respuesta JSON tiene campos invalidos."
            ) from exc

        return data


    # ========================================================
    # 6. ANALISIS DE CONTEXTO PUBLICO
    # ========================================================

    def analyze_context(
        self,
        player_cards,
        dealer_visible,
        unknown_cards,
        remaining_count,
        *,
        turn_active=True,
    ):
        """
        Analiza una mano usando exclusivamente conocimiento
        publico.

        No recibe la identidad privada de la carta oculta.
        No modifica las cartas ni el estado del juego.
        """

        self.last_elapsed_ms = None

        player_cards = normalize_cards(player_cards)

        dealer_visible = normalize_card(dealer_visible)

        unknown_cards = normalize_cards(unknown_cards)

        query = self.build_query(
            player_cards,
            dealer_visible,
            unknown_cards,
            remaining_count,
            turn_active=turn_active,
        )

        data = self._execute(query)

        return self._validate_response(
            data,
            player_cards=player_cards,
            dealer_visible=dealer_visible,
            unknown_cards=unknown_cards,
            remaining_count=remaining_count,
            turn_active=turn_active,
        )


    # ========================================================
    # 7. INTEGRACION CON GAMEENGINE
    # ========================================================

    def analyze(self, game):
        """
        Analiza al jugador activo de una partida.

        Solo admite PLAYER_TURN.

        Utiliza exclusivamente interfaces publicas.
        No modifica el motor ni revela cartas privadas.
        No ejecuta decisiones en nombre del jugador.
        """

        self.last_elapsed_ms = None

        if not isinstance(game, GameEngine):

            raise TypeError(
                "Se esperaba una instancia de GameEngine."
            )

        if game.state != GameState.PLAYER_TURN:

            raise ValueError(
                "El sistema experto solo puede analizar "
                "durante PLAYER_TURN."
            )

        active_player = game.active_player

        snapshot = game.public_snapshot()

        unknown_cards = game.public_unknown_cards

        remaining_count = game.remaining_count

        allowed_events = game.allowed_events

        if snapshot["state"] != GameState.PLAYER_TURN.value:

            raise ExpertBridgeError(
                "El snapshot no corresponde a PLAYER_TURN."
            )

        if active_player is None:

            raise ExpertBridgeError(
                "No existe un jugador activo."
            )

        if snapshot["active_player"] != active_player:

            raise ExpertBridgeError(
                "El jugador activo no coincide con el snapshot."
            )

        if active_player not in snapshot["players"]:

            raise ExpertBridgeError(
                "El jugador activo no existe en el snapshot."
            )

        if game.dealer_revealed:

            raise ExpertBridgeError(
                "La carta oculta del dealer ya fue revelada."
            )

        dealer = snapshot["dealer"]

        dealer_cards = dealer["cards"]

        if (
            dealer["revealed"]
            or len(dealer_cards) != 2
            or dealer_cards[0] == "??"
            or dealer_cards[1] != "??"
        ):

            raise ExpertBridgeError(
                "La mano publica del dealer es inconsistente."
            )

        if snapshot["deck"]["remaining_count"] != remaining_count:

            raise ExpertBridgeError(
                "La cantidad restante no coincide."
            )

        if snapshot["deck"]["unknown_count"] != len(unknown_cards):

            raise ExpertBridgeError(
                "La cantidad desconocida no coincide."
            )

        player = snapshot["players"][active_player]

        player_cards = player["cards"]

        dealer_visible = dealer_cards[0]

        # Comprueba todas las cartas visibles de la ronda,
        # incluyendo las de otros jugadores.

        public_cards = []

        for participant in snapshot["players"].values():

            public_cards.extend(
                participant["cards"]
            )

        public_cards.append(dealer_visible)

        public_cards = normalize_cards(
            public_cards
        )

        if set(public_cards).intersection(unknown_cards):

            raise ExpertBridgeError(
                "Existen cartas publicas clasificadas "
                "como desconocidas."
            )

        # Ejecutar el analisis utilizando solamente
        # informacion disponible publicamente.

        analysis = self.analyze_context(
            player_cards=player_cards,
            dealer_visible=dealer_visible,
            unknown_cards=unknown_cards,
            remaining_count=remaining_count,
            turn_active=True,
        )

        # Detectar cambios observables en el contexto
        # mientras se ejecutaba la consulta.

        if (
            game.public_snapshot() != snapshot
            or game.public_unknown_cards != unknown_cards
            or game.remaining_count != remaining_count
            or game.allowed_events != allowed_events
        ):

            raise ExpertBridgeError(
                "El contexto de juego cambio durante "
                "la consulta. El analisis ya no es valido."
            )

        # GameEngine informa eventos potenciales segun
        # el estado. La disponibilidad fisica determina
        # si pedir es realmente posible.

        expected_actions = []

        if (
            GameEvent.HIT in allowed_events
            and remaining_count > 0
        ):

            expected_actions.append("pedir")

        if GameEvent.STAND in allowed_events:

            expected_actions.append("plantarse")

        actual_actions = (
            analysis["jugador"]["acciones_legales"]
        )

        if actual_actions != expected_actions:

            raise ExpertBridgeError(
                "Las acciones inferidas por Prolog "
                "no coinciden con GameEngine."
            )

        if analysis["jugador"]["puntuacion"] != player["total"]:

            raise ExpertBridgeError(
                "La puntuacion inferida no coincide "
                "con el motor central."
            )

        return analysis

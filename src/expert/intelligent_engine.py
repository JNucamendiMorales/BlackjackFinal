"""
BLACKJACK FINAL
Motor inteligente integrado.

GAME-07.8.2

Captura y validacion del contexto publico de decision.

No consulta identidades privadas.
No modifica GameEngine.
No ejecuta acciones del jugador.
"""

from dataclasses import dataclass
import json

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.expert.probability_engine_v2 import (
    ProbabilityContext,
    normalize_cards,
)


class IntelligentEngineError(RuntimeError):
    """Error de integracion del sistema inteligente."""


class StaleContextError(IntelligentEngineError):
    """El contexto de decision dejo de ser valido."""


def snapshot_signature(snapshot):
    """
    Representacion inmutable del snapshot publico.

    Permite comparar capturas sin conservar referencias
    a estructuras mutables del motor central.
    """

    return json.dumps(
        snapshot,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


@dataclass(frozen=True, slots=True)
class PublicGameContext:

    active_player: str

    round_number: int

    player_count: int

    probability_context: ProbabilityContext

    legal_actions: tuple[str, ...]

    snapshot_signature: str

    allowed_events: frozenset[GameEvent]

    @property
    def player_cards(self):
        return self.probability_context.player_cards

    @property
    def dealer_visible(self):
        return self.probability_context.dealer_visible

    @property
    def unknown_cards(self):
        return self.probability_context.unknown_cards

    @property
    def remaining_count(self):
        return self.probability_context.remaining_count

    @property
    def unknown_count(self):
        return self.probability_context.unknown_count

    def verify_current(self, game):
        """
        Detecta cambios observables desde la captura.

        No sustituye mecanismos de sincronizacion
        para futuros entornos concurrentes.
        """

        if not isinstance(game, GameEngine):
            raise TypeError(
                "Se esperaba GameEngine."
            )

        if (
            game.state != GameState.PLAYER_TURN
            or game.dealer_revealed
            or game.active_player != self.active_player
            or game.round_number != self.round_number
            or game.player_count != self.player_count
            or game.remaining_count != self.remaining_count
            or game.public_unknown_cards != self.unknown_cards
            or game.allowed_events != self.allowed_events
            or snapshot_signature(game.public_snapshot())
                != self.snapshot_signature
        ):

            raise StaleContextError(
                "El contexto publico de decision cambio."
            )

        return True


def capture_public_context(game):
    """
    Construye un contexto de decision desde GameEngine.

    Solo utiliza propiedades y metodos publicos.
    """

    if not isinstance(game, GameEngine):
        raise TypeError(
            "Se esperaba GameEngine."
        )

    if game.state != GameState.PLAYER_TURN:
        raise ValueError(
            "El analisis requiere PLAYER_TURN."
        )

    snapshot = game.public_snapshot()

    active_player = game.active_player

    unknown_cards = frozenset(
        game.public_unknown_cards
    )

    remaining_count = game.remaining_count

    allowed_events = frozenset(
        game.allowed_events
    )

    if snapshot["state"] != GameState.PLAYER_TURN.value:

        raise IntelligentEngineError(
            "Estado publico inconsistente."
        )

    if (
        active_player is None
        or snapshot["active_player"] != active_player
        or active_player not in snapshot["players"]
    ):

        raise IntelligentEngineError(
            "Jugador activo inconsistente."
        )

    if (
        snapshot["round_number"] != game.round_number
        or snapshot["player_count"] != game.player_count
    ):

        raise IntelligentEngineError(
            "Identificadores de partida inconsistentes."
        )

    dealer = snapshot["dealer"]

    dealer_cards = dealer["cards"]

    if (
        game.dealer_revealed
        or dealer["revealed"]
        or len(dealer_cards) != 2
        or dealer_cards[0] == "??"
        or dealer_cards[1] != "??"
    ):

        raise IntelligentEngineError(
            "La mano publica del dealer es inconsistente."
        )

    if (
        snapshot["deck"]["remaining_count"]
        != remaining_count
    ):

        raise IntelligentEngineError(
            "Cantidad restante inconsistente."
        )

    if (
        snapshot["deck"]["unknown_count"]
        != len(unknown_cards)
    ):

        raise IntelligentEngineError(
            "Cantidad desconocida inconsistente."
        )

    # Comprobar todas las cartas visibles de la ronda.
    # Incluye las cartas de los otros jugadores.

    public_cards = []

    for participant in snapshot["players"].values():

        public_cards.extend(
            participant["cards"]
        )

    public_cards.append(dealer_cards[0])

    public_cards = normalize_cards(public_cards)

    if set(public_cards).intersection(unknown_cards):

        raise IntelligentEngineError(
            "Existen cartas visibles clasificadas "
            "como desconocidas."
        )

    player = snapshot["players"][active_player]

    probability_context = ProbabilityContext(
        player_cards=player["cards"],
        dealer_visible=dealer_cards[0],
        unknown_cards=unknown_cards,
        remaining_count=remaining_count,
        turn_active=True,
    )

    player_state = probability_context.player_state

    if player_state.total != player["total"]:

        raise IntelligentEngineError(
            "Puntuacion del jugador inconsistente."
        )

    if player_state.is_terminal(
        game.rules.max_player_cards
    ):

        raise IntelligentEngineError(
            "El jugador activo tiene una mano terminal."
        )

    expected_actions = []

    if (
        GameEvent.HIT in allowed_events
        and remaining_count > 0
    ):

        expected_actions.append("pedir")

    if GameEvent.STAND in allowed_events:

        expected_actions.append("plantarse")

    mathematical_actions = (
        ("pedir", "plantarse")
        if probability_context.can_hit
        else ("plantarse",)
    )

    if tuple(expected_actions) != mathematical_actions:

        raise IntelligentEngineError(
            "Acciones del motor y contexto matematico "
            "inconsistentes."
        )

    context = PublicGameContext(
        active_player=active_player,
        round_number=game.round_number,
        player_count=game.player_count,
        probability_context=probability_context,
        legal_actions=mathematical_actions,
        snapshot_signature=snapshot_signature(snapshot),
        allowed_events=allowed_events,
    )

    context.verify_current(game)

    return context


# GAME-07.8.3: analisis integrado
from copy import deepcopy
from math import isclose
from time import perf_counter
from src.expert.expert_bridge_v2 import ExpertBridgeV2
from src.expert.probability_engine_v2 import analyze_immediate
from src.expert.ev_engine_v3 import DecisionEvaluator, DecisionAnalysis


@dataclass(frozen=True, slots=True)
class IntelligentAnalysis:
    context: PublicGameContext
    symbolic: dict
    immediate: object
    decision: DecisionAnalysis
    elapsed_ms: float

    @property
    def best_action(self):
        return self.decision.best_action

    def verify_current(self, game):
        return self.context.verify_current(game)


class IntelligentEngine:
    """Analiza sin ejecutar eventos ni consultar la carta privada."""

    def __init__(self, bridge=None, evaluator=None):
        self.bridge = ExpertBridgeV2() if bridge is None else bridge
        self.evaluator = DecisionEvaluator() if evaluator is None else evaluator
        if not isinstance(self.bridge, ExpertBridgeV2):
            raise TypeError("Se esperaba ExpertBridgeV2.")
        if not isinstance(self.evaluator, DecisionEvaluator):
            raise TypeError("Se esperaba DecisionEvaluator.")

    def clear_cache(self):
        self.evaluator.clear_cache()

    def analyze(self, game):
        start = perf_counter()
        context = capture_public_context(game)
        p = context.probability_context
        try:
            symbolic = self.bridge.analyze_context(
                player_cards=p.player_cards,
                dealer_visible=p.dealer_visible,
                unknown_cards=p.unknown_cards,
                remaining_count=p.remaining_count,
                turn_active=p.turn_active,
            )
            context.verify_current(game)
            immediate = analyze_immediate(p)
            decision = self.evaluator.evaluate(p)
            player = symbolic["jugador"]
            if tuple(player["acciones_legales"]) != context.legal_actions:
                raise IntelligentEngineError("Acciones de Prolog inconsistentes.")
            if player["puntuacion"] != p.player_state.total:
                raise IntelligentEngineError("Puntuacion de Prolog inconsistente.")
            if decision.legal_actions != context.legal_actions:
                raise IntelligentEngineError("Acciones de EV inconsistentes.")
            a = immediate.bust_probability
            b = decision.hit_bust_probability
            if (a is None) != (b is None) or (
                a is not None and not isclose(a, b, rel_tol=0, abs_tol=1e-12)
            ):
                raise IntelligentEngineError("Riesgo inmediato inconsistente.")
            validate_analysis_coherence(context, symbolic, immediate, decision)
            context.verify_current(game)
            return IntelligentAnalysis(
                context=context, symbolic=deepcopy(symbolic),
                immediate=immediate, decision=decision,
                elapsed_ms=(perf_counter() - start) * 1000,
            )
        finally:
            # Limita la acumulacion entre consultas. GAME-07.9 medira memoria.
            self.clear_cache()


# GAME-07.8.4: coherencia entre motores
from collections import Counter
from math import fsum
from src.blackjack.cards import card_rank, card_value
from src.blackjack.hand import Hand
from src.expert.probability_engine_v2 import dealer_blackjack_probability


def validate_analysis_coherence(context, symbolic, immediate, decision):
    """Rechaza discrepancias sin modificar el estado oficial."""
    p = context.probability_context
    state = p.player_state
    n = p.unknown_count
    counts = Counter(card_rank(c) for c in p.unknown_cards)
    examples = {card_rank(c): c for c in sorted(p.unknown_cards)}

    def check(condition, label):
        if not condition:
            raise IntelligentEngineError("Coherencia: " + label)

    def equal_prob(actual, expected, label):
        check((actual is None and expected is None) or (
            actual is not None and expected is not None
            and isclose(actual, expected, rel_tol=0, abs_tol=1e-12)
        ), label)

    def index_rows(rows, key):
        indexed = {r[key]: r for r in rows}
        check(len(indexed) == len(rows), "escenarios duplicados")
        return indexed

    try:
        j = symbolic["jugador"]
        d = symbolic["dealer"]
        b = symbolic["baraja"]
        check(symbolic["version_esquema"] == 2, "esquema")
        check(b == {"desconocidas": n, "ocultas": 1,
                    "restantes": p.remaining_count}, "baraja")
        check(j["cartas"] == [card_rank(c) for c in p.player_cards], "rangos jugador")
        check(j["cantidad_cartas"] == state.card_count, "cantidad mano")
        check(j["puntuacion"] == state.total and j["puntuacion_dura"] == state.hard_total,
              "puntuaciones")
        check(j["tipo"] == ("blanda" if state.is_soft else "dura"), "tipo mano")
        check(j["estado"] == "abierta", "estado mano")
        check(tuple(j["acciones_legales"]) == context.legal_actions == decision.legal_actions,
              "acciones legales")
        check(decision.best_action in context.legal_actions, "accion seleccionada")
        check(immediate.hit_available == p.can_hit == (decision.hit is not None), "disponibilidad")
        check(d["visible"] == card_rank(p.dealer_visible) and d["valor_visible"] == p.dealer_value,
              "dealer visible")
        dr = index_rows(d["escenarios"], "rango")
        check(set(dr) == set(counts), "rangos dealer")
        bj_count = 0
        for rank, row in dr.items():
            card = examples[rank]
            hand = Hand((p.dealer_visible, card), max_cards=5)
            check(row["cantidad"] == counts[rank] and row["valor"] == card_value(card), "cantidad/valor dealer")
            check(row["puntuacion"] == hand.total, "puntuacion dealer")
            check(row["tipo"] == ("blanda" if hand.is_soft else "dura"), "tipo dealer")
            check(row["estado"] == ("blackjack" if hand.is_blackjack else "abierta"), "estado dealer")
            if hand.is_blackjack:
                bj_count += counts[rank]
        bj = bj_count / n
        equal_prob(dealer_blackjack_probability(p), bj, "probabilidad BJ dealer")
        summary = d["resumen"]
        check(summary["blackjack_posible"] == (bj_count > 0), "BJ posible")
        check(summary["blackjack_imposible"] == (bj_count == 0), "BJ imposible")
        check(summary["blackjack_inevitable"] == (bj_count == n), "BJ inevitable")
        rows = index_rows(j["escenarios"], "rango")
        check(set(rows) == (set(counts) if p.can_hit else set()), "rangos jugador")
        grouped = Counter()
        scenarios = {s.value: s for s in immediate.scenarios}
        check(len(scenarios) == len(immediate.scenarios), "valores duplicados")
        for rank, row in rows.items():
            value = card_value(examples[rank])
            check(row["cantidad"] == counts[rank] and row["valor"] == value, "cantidad/valor jugador")
            check(value in scenarios, "valor faltante")
            s = scenarios[value]
            check(row["puntuacion"] == s.total and row["cambio"] == s.change, "puntuacion hipotetica")
            check(row["estado"] == s.state, "estado hipotetico")
            check(row["tipo"] == ("blanda" if s.resulting_hand.is_soft else "dura"), "tipo hipotetico")
            grouped[value] += row["cantidad"]
        check(set(grouped) == set(scenarios), "valores faltantes")
        metrics = {
            "bust_probability": lambda r: r["estado"] == "excedida",
            "safe_probability": lambda r: r["estado"] != "excedida",
            "reach_21_probability": lambda r: r["puntuacion"] == 21,
            "improve_probability": lambda r: r["estado"] != "excedida" and r["cambio"] > 0,
            "decrease_probability": lambda r: r["estado"] != "excedida" and r["cambio"] < 0,
            "same_probability": lambda r: r["estado"] != "excedida" and r["cambio"] == 0,
            "terminal_probability": lambda r: r["estado"] != "abierta",
            "continue_probability": lambda r: r["estado"] == "abierta",
        }
        for name, predicate in metrics.items():
            expected = sum(r["cantidad"] for r in rows.values() if predicate(r)) / n if p.can_hit else None
            equal_prob(getattr(immediate, name), expected, name)
        equal_prob(decision.hit_bust_probability, immediate.bust_probability, "riesgo EV")
        if p.can_hit:
            branches = {s.value: s for s in decision.hit.branches}
            check(len(branches) == len(decision.hit.branches) and set(branches) == set(grouped), "ramas EV")
            for value, s in scenarios.items():
                h = branches[value]
                check(s.count == grouped[value] == h.count, "multiplicidad agrupada")
                check(s.resulting_hand == h.resulting_hand, "mano hipotetica EV")
                equal_prob(s.probability, grouped[value] / n, "peso inmediato")
                equal_prob(h.probability, s.probability, "peso EV")
                check((h.next_action == "finalizar") == s.is_terminal, "fin de turno EV")
            equal_prob(fsum(s.probability for s in scenarios.values()), 1.0, "normalizacion")
            for name in ("win", "loss", "push"):
                equal_prob(getattr(decision.hit, name), fsum(h.probability * getattr(h.outcomes, name) for h in branches.values()), "resultado EV " + name)
            check(decision.hit.loss + 1e-12 >= immediate.bust_probability, "derrota frente a exceso")
        return True
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise IntelligentEngineError("Estructura de analisis invalida: " + str(error)) from error

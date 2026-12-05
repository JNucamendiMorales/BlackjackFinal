"""
BLACKJACK
GAME-08.2 - Representacion estructurada de recomendaciones.

No ejecuta eventos.
No modifica GameEngine.
No recalcula distribuciones recursivas.
No consulta informacion privada.
"""

from dataclasses import dataclass, asdict
from math import isclose

from src.expert.intelligent_engine import (
    IntelligentAnalysis,
    IntelligentEngineError,
    validate_analysis_coherence,
)
from src.expert.probability_engine_v2 import dealer_blackjack_probability


@dataclass(frozen=True, slots=True)
class ActionEvaluation:

    action: str
    win_probability: float
    loss_probability: float
    push_probability: float
    expected_value: float


@dataclass(frozen=True, slots=True)
class ImmediateRisk:

    bust_probability: float | None
    safe_probability: float | None
    reach_21_probability: float | None
    improve_probability: float | None
    decrease_probability: float | None
    same_probability: float | None
    terminal_probability: float | None
    continue_probability: float | None


@dataclass(frozen=True, slots=True)
class CardScenario:

    rank: str
    value: int
    count: int
    probability: float

    resulting_total: int
    resulting_hand_type: str

    change: int
    state: str
    effect: str

    @property
    def is_bust(self):
        return self.effect == "exceso"

    @property
    def is_safe(self):
        return not self.is_bust

    @property
    def reaches_21(self):
        return self.resulting_total == 21

    @property
    def is_terminal(self):
        return self.state != "abierta"


@dataclass(frozen=True, slots=True)
class ScenarioSummary:

    scenarios: tuple[CardScenario, ...]

    @property
    def available(self):
        return bool(self.scenarios)

    @property
    def safe_ranks(self):
        return tuple(
            s.rank for s in self.scenarios
            if s.is_safe
        )

    @property
    def bust_ranks(self):
        return tuple(
            s.rank for s in self.scenarios
            if s.is_bust
        )

    @property
    def reach_21_ranks(self):
        return tuple(
            s.rank for s in self.scenarios
            if s.reaches_21
        )

    @property
    def improve_ranks(self):
        return tuple(
            s.rank for s in self.scenarios
            if s.effect == "mejora"
        )

    @property
    def decrease_ranks(self):
        return tuple(
            s.rank for s in self.scenarios
            if s.effect == "disminucion"
        )

    @property
    def same_ranks(self):
        return tuple(
            s.rank for s in self.scenarios
            if s.effect == "igualdad"
        )

    @property
    def total_count(self):
        return sum(s.count for s in self.scenarios)

    @property
    def total_probability(self):
        if not self.available:
            return None

        return sum(
            s.probability for s in self.scenarios
        )


@dataclass(frozen=True, slots=True)
class PlayerRecommendation:

    active_player: str
    round_number: int
    player_count: int

    player_cards: tuple[str, ...]
    player_total: int
    hand_type: str
    dealer_visible: str

    remaining_count: int
    unknown_count: int

    legal_actions: tuple[str, ...]
    action: str
    reference_action: str

    stand: ActionEvaluation
    hit: ActionEvaluation | None

    risk: ImmediateRisk

    scenarios: ScenarioSummary

    dealer_blackjack_probability: float

    ev_difference: float | None
    win_probability_difference: float | None
    loss_probability_difference: float | None
    push_probability_difference: float | None

    is_tie: bool

    @property
    def best_expected_value(self):

        if self.action == "pedir":
            return self.hit.expected_value

        return self.stand.expected_value

    @property
    def reference_agrees(self):
        return self.action == self.reference_action

    @property
    def hit_available(self):
        return self.hit is not None

    def as_dict(self):
        return asdict(self)


class RecommendationEngine:
    """Transforma un analisis inteligente validado."""

    @staticmethod
    def _action_evaluation(action, outcome):

        return ActionEvaluation(
            action=action,
            win_probability=outcome.win,
            loss_probability=outcome.loss,
            push_probability=outcome.push,
            expected_value=outcome.expected_value,
        )

    @staticmethod
    def _build_scenarios(analysis):

        immediate = analysis.immediate

        if not immediate.hit_available:

            return ScenarioSummary(scenarios=())

        symbolic = analysis.symbolic["jugador"]["escenarios"]

        mathematical = {
            s.value: s
            for s in immediate.scenarios
        }

        scenarios = []
        counts = {}
        probabilities = {}
        ranks = set()

        for entry in symbolic:

            rank = entry["rango"]
            value = entry["valor"]
            count = entry["cantidad"]

            if rank in ranks:
                raise ValueError("Rango duplicado.")

            ranks.add(rank)

            if value not in mathematical:
                raise ValueError("Valor nominal inexistente.")

            model = mathematical[value]

            if type(count) is not int or not 0 < count <= model.count:
                raise ValueError("Cantidad de cartas inconsistente.")

            if (
                entry["puntuacion"] != model.total
                or entry["cambio"] != model.change
                or entry["estado"] != model.state
            ):
                raise ValueError("Escenario simbolico inconsistente.")

            probability = (
                model.probability * count / model.count
            )

            scenario = CardScenario(
                rank=rank,
                value=value,
                count=count,
                probability=probability,
                resulting_total=model.total,
                resulting_hand_type=entry["tipo"],
                change=model.change,
                state=model.state,
                effect=model.effect,
            )

            scenarios.append(scenario)

            counts[value] = counts.get(value, 0) + count

            probabilities[value] = (
                probabilities.get(value, 0.0)
                + probability
            )

        if set(counts) != set(mathematical):
            raise ValueError("Faltan valores nominales.")

        for value, model in mathematical.items():

            if counts[value] != model.count:
                raise ValueError("Cantidad agrupada inconsistente.")

            if not isclose(
                probabilities[value],
                model.probability,
                rel_tol=0,
                abs_tol=1e-12,
            ):
                raise ValueError("Probabilidad agrupada inconsistente.")

        order = (
            "A", "2", "3", "4", "5", "6", "7",
            "8", "9", "10", "J", "Q", "K",
        )

        scenarios.sort(
            key=lambda s: order.index(s.rank)
        )

        summary = ScenarioSummary(
            scenarios=tuple(scenarios)
        )

        if summary.total_count != analysis.context.unknown_count:
            raise ValueError("Total de cartas desconocidas inconsistente.")

        if not isclose(
            summary.total_probability,
            1.0,
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise ValueError("Probabilidad total inconsistente.")

        checks = (
            (
                immediate.bust_probability,
                lambda s: s.is_bust,
            ),
            (
                immediate.safe_probability,
                lambda s: s.is_safe,
            ),
            (
                immediate.reach_21_probability,
                lambda s: s.reaches_21,
            ),
            (
                immediate.improve_probability,
                lambda s: s.effect == "mejora",
            ),
            (
                immediate.decrease_probability,
                lambda s: s.effect == "disminucion",
            ),
            (
                immediate.same_probability,
                lambda s: s.effect == "igualdad",
            ),
            (
                immediate.terminal_probability,
                lambda s: s.is_terminal,
            ),
            (
                immediate.continue_probability,
                lambda s: not s.is_terminal,
            ),
        )

        for expected, predicate in checks:

            calculated = sum(
                s.probability
                for s in summary.scenarios
                if predicate(s)
            )

            if not isclose(
                calculated,
                expected,
                rel_tol=0,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    "Resumen de escenarios inconsistente."
                )

        return summary


    def build(self, analysis):

        if not isinstance(analysis, IntelligentAnalysis):
            raise TypeError(
                "Se esperaba IntelligentAnalysis."
            )

        context = analysis.context
        immediate = analysis.immediate
        decision = analysis.decision

        # Revalidar antes de consumir el diccionario simbolico.
        validate_analysis_coherence(
            context,
            analysis.symbolic,
            immediate,
            decision,
        )

        player = analysis.symbolic["jugador"]

        reference = player.get("estrategia_referencia")

        if (
            not isinstance(reference, str)
            or reference not in context.legal_actions
        ):
            raise IntelligentEngineError(
                "Estrategia de referencia invalida."
            )

        stand = self._action_evaluation(
            "plantarse",
            decision.stand,
        )

        hit = None

        if decision.hit is not None:

            hit = self._action_evaluation(
                "pedir",
                decision.hit.outcomes,
            )

        risk = ImmediateRisk(
            bust_probability=immediate.bust_probability,
            safe_probability=immediate.safe_probability,
            reach_21_probability=immediate.reach_21_probability,
            improve_probability=immediate.improve_probability,
            decrease_probability=immediate.decrease_probability,
            same_probability=immediate.same_probability,
            terminal_probability=immediate.terminal_probability,
            continue_probability=immediate.continue_probability,
        )

        return PlayerRecommendation(
            active_player=context.active_player,
            round_number=context.round_number,
            player_count=context.player_count,
            player_cards=context.player_cards,
            player_total=context.probability_context.player_state.total,
            hand_type=player["tipo"],
            dealer_visible=context.dealer_visible,
            remaining_count=context.remaining_count,
            unknown_count=context.unknown_count,
            legal_actions=decision.legal_actions,
            action=decision.best_action,
            reference_action=reference,
            stand=stand,
            hit=hit,
            risk=risk,
            scenarios=self._build_scenarios(analysis),
            dealer_blackjack_probability=dealer_blackjack_probability(
                context.probability_context
            ),
            ev_difference=decision.ev_difference,
            win_probability_difference=decision.win_probability_difference,
            loss_probability_difference=decision.loss_probability_difference,
            push_probability_difference=decision.push_probability_difference,
            is_tie=decision.is_tie,
        )

    def build_current(self, analysis, game):

        if not isinstance(analysis, IntelligentAnalysis):
            raise TypeError(
                "Se esperaba IntelligentAnalysis."
            )

        analysis.verify_current(game)

        recommendation = self.build(analysis)

        analysis.verify_current(game)

        return recommendation

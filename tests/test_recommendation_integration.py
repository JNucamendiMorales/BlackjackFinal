"""Permanent GAME-08 regression tests; requires Python and SWI-Prolog."""

from pathlib import Path
import sys
import json
import unittest

from collections import Counter
from copy import deepcopy
from dataclasses import replace, FrozenInstanceError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameEvent, GameState

from src.expert.intelligent_engine import (
    IntelligentEngine,
    IntelligentEngineError,
    StaleContextError,
)

from src.expert.probability_engine_v2 import (
    ProbabilityContext,
    analyze_immediate,
)

from src.expert.ev_engine_v3 import (
    OutcomeDistribution,
    HitAnalysis,
    DecisionAnalysis,
    DecisionEvaluator,
    EV_TIE_TOLERANCE,
)

from src.expert.recommendation_engine import (
    RecommendationEngine,
    ActionEvaluation,
    ImmediateRisk,
    ScenarioSummary,
)

from src.expert.explanation_engine import ExplanationEngine


def start_game(n=1):
    game = GameEngine()
    game.dispatch(GameEvent.CONTINUE)
    game.dispatch(GameEvent.SELECT_PLAYER_COUNT, n)
    game.dispatch(GameEvent.CONFIRM)
    return game


def deal(game, cards, hidden):
    for card in cards:
        game.dispatch(GameEvent.CARD_CONFIRMED, card)

    if hidden is None:
        game.dispatch(GameEvent.HIDDEN_CARD_RESERVED)
    else:
        game.dispatch(GameEvent.CARD_CONFIRMED, hidden)

    return game


def single(first, second, visible, hidden="A_T"):
    return deal(
        start_game(),
        (first, visible, second),
        hidden,
    )


def finish_round(game, hidden, extra=()):
    while game.state == GameState.PLAYER_TURN:
        game.dispatch(GameEvent.STAND)

    assert game.state == GameState.DEALER_REVEAL

    game.dispatch(GameEvent.HIDDEN_CARD_REVEALED, hidden)

    assert game.state == GameState.DEALER_TURN

    game.dispatch(GameEvent.CONTINUE)

    for card in extra:
        assert game.state == GameState.DEALER_WAIT_CARD
        game.dispatch(GameEvent.CARD_CONFIRMED, card)

    assert game.state == GameState.ROUND_RESULTS

    result = deepcopy(game.public_snapshot())

    game.dispatch(GameEvent.CONTINUE)

    assert game.state == GameState.ROUND_MENU

    return result


class RecommendationIntegrationTests(unittest.TestCase):

    def setUp(self):
        self.engine = IntelligentEngine()
        self.builder = RecommendationEngine()
        self.explainer = ExplanationEngine()

    def evaluate(self, game):
        self.assertEqual(game.state, GameState.PLAYER_TURN)

        before = deepcopy(game.public_snapshot())
        unknown = game.public_unknown_cards
        remaining = game.remaining_count
        events = game.allowed_events

        self.assertEqual(before["dealer"]["cards"][1], "??")

        analysis = self.engine.analyze(game)

        rec = self.builder.build_current(analysis, game)

        exp = self.explainer.explain(rec)

        self.assertEqual(rec.action, analysis.best_action)
        self.assertEqual(exp.action, rec.action)
        self.assertIn(rec.action, rec.legal_actions)

        self.assertEqual(rec.active_player, game.active_player)
        self.assertEqual(rec.round_number, game.round_number)
        self.assertEqual(rec.unknown_count, len(unknown))
        self.assertEqual(rec.remaining_count, remaining)

        self.assertEqual(game.public_snapshot(), before)
        self.assertEqual(game.public_unknown_cards, unknown)
        self.assertEqual(game.remaining_count, remaining)
        self.assertEqual(game.allowed_events, events)

        self.assertTrue(analysis.verify_current(game))

        self.assertEqual(self.explainer.explain(rec), exp)

        self.assertTrue(all(
            info.currsize == 0
            for info in self.engine.evaluator.cache_info().values()
        ))

        self.assertEqual(
            len(exp.reason_codes),
            len(set(exp.reason_codes)),
        )

        for name, module in tuple(sys.modules.items()):
            if name.startswith(("src.blackjack.", "src.expert.")):
                filename = getattr(module, "__file__", None)
                if filename:
                    self.assertTrue(
                        Path(filename).resolve().is_relative_to(ROOT),
                        name,
                    )

        return analysis, rec, exp

    def verify_scenarios(self, game, rec):
        counts = Counter(
            card.rsplit("_", 1)[0]
            for card in game.public_unknown_cards
        )

        scenarios = {
            item.rank: item
            for item in rec.scenarios.scenarios
        }

        self.assertEqual(set(counts), set(scenarios))

        self.assertEqual(
            len(scenarios),
            len(rec.scenarios.scenarios),
        )

        self.assertEqual(
            rec.scenarios.total_count,
            rec.unknown_count,
        )

        self.assertAlmostEqual(
            rec.scenarios.total_probability,
            1.0,
            places=12,
        )

        for rank, count in counts.items():
            item = scenarios[rank]

            self.assertEqual(item.count, count)

            self.assertAlmostEqual(
                item.probability,
                count / rec.unknown_count,
                places=12,
            )

        for ranks, probability in (
            (rec.scenarios.safe_ranks, rec.risk.safe_probability),
            (rec.scenarios.bust_ranks, rec.risk.bust_probability),
            (rec.scenarios.reach_21_ranks, rec.risk.reach_21_probability),
            (rec.scenarios.improve_ranks, rec.risk.improve_probability),
            (rec.scenarios.decrease_ranks, rec.risk.decrease_probability),
            (rec.scenarios.same_ranks, rec.risk.same_probability),
        ):
            self.assertAlmostEqual(
                sum(scenarios[rank].probability for rank in ranks),
                probability,
                places=12,
            )

    def reject_stale(self, analysis, game):
        with self.assertRaises(StaleContextError):
            self.builder.build_current(analysis, game)

    def test_reference_decisions(self):
        cases = (
            ("10_C", "6_P", "K_D", "pedir",
             -0.580276513935824, -0.5471650434251201),

            ("K_C", "Q_P", "6_D", "plantarse",
             0.6980356434895882, -0.8450131208820253),

            ("3_C", "5_P", "10_D", "pedir",
             -0.5832357920041282, -0.3174559282594171),
        )

        for first, second, dealer, action, stand, hit in cases:
            with self.subTest(cards=(first, second), dealer=dealer):
                _, rec, exp = self.evaluate(
                    single(first, second, dealer)
                )

                self.assertEqual(rec.action, action)

                self.assertAlmostEqual(
                    rec.stand.expected_value, stand, places=10
                )

                self.assertAlmostEqual(
                    rec.hit.expected_value, hit, places=10
                )

                self.assertEqual(exp.action, action)

    def test_rank_scenarios(self):
        game = deal(
            start_game(3),
            ("2_C", "2_D", "K_C", "10_D",
             "2_P", "2_T", "Q_P"),
            "A_T",
        )

        _, rec, exp = self.evaluate(game)

        self.verify_scenarios(game, rec)

        scenarios = {
            item.rank: item
            for item in rec.scenarios.scenarios
        }

        self.assertNotIn("2", scenarios)
        self.assertEqual(rec.unknown_count, 45)

        self.assertEqual(
            [scenarios[r].count for r in ("10", "J", "Q", "K")],
            [3, 4, 3, 3],
        )

        for item in scenarios.values():
            self.assertIn(
                f"{item.rank}: {item.count} cartas desconocidas",
                exp.detailed,
            )

    def test_hidden_card_privacy(self):
        for n in (1, 2, 3):
            with self.subTest(players=n):
                outputs = []

                for hidden in ("A_T", "K_T", None):
                    cards = (
                        *("3_C", "4_C", "6_C")[:n],
                        "10_D",
                        *("5_P", "7_P", "8_P")[:n],
                    )

                    game = deal(start_game(n), cards, hidden)

                    _, rec, exp = self.evaluate(game)

                    outputs.append((rec, exp))

                self.assertEqual(outputs[0], outputs[1])
                self.assertEqual(outputs[0], outputs[2])

    def test_symbolic_corruption(self):
        game = single("10_C", "6_P", "K_D")

        analysis, rec, exp = self.evaluate(game)

        original = deepcopy(analysis.symbolic)
        before = deepcopy(game.public_snapshot())

        for field in ("cantidad", "tipo", "rango", "referencia"):
            with self.subTest(field=field):
                altered = deepcopy(original)

                player = altered["jugador"]

                rows = {
                    row["rango"]: row
                    for row in player["escenarios"]
                }

                if field == "cantidad":
                    rows["J"]["cantidad"], rows["K"]["cantidad"] = (
                        rows["K"]["cantidad"],
                        rows["J"]["cantidad"],
                    )
                elif field == "tipo":
                    rows["3"]["tipo"] = "blanda"
                elif field == "rango":
                    rows["J"]["rango"], rows["K"]["rango"] = (
                        rows["K"]["rango"],
                        rows["J"]["rango"],
                    )
                else:
                    player["estrategia_referencia"] = "invalida"

                corrupted = replace(analysis, symbolic=altered)

                with self.assertRaises(IntelligentEngineError):
                    self.builder.build(corrupted)

                with self.assertRaises(IntelligentEngineError):
                    self.builder.build_current(corrupted, game)

                self.assertEqual(game.public_snapshot(), before)
                self.assertEqual(analysis.symbolic, original)

        self.assertEqual(
            self.builder.build_current(analysis, game), rec
        )

        self.assertEqual(self.explainer.explain(rec), exp)

    def test_stale_contexts(self):
        game = deal(
            start_game(3),
            ("3_C", "4_C", "6_C", "10_D",
             "5_P", "7_P", "8_P"),
            "A_T",
        )

        a, r, _ = self.evaluate(game)

        game.dispatch(GameEvent.HIT)

        self.reject_stale(a, game)

        game.dispatch(GameEvent.CARD_CONFIRMED, "2_T")

        b, current, _ = self.evaluate(game)

        self.assertEqual(current.player_total, r.player_total + 2)
        self.assertEqual(current.unknown_count, r.unknown_count - 1)

        self.reject_stale(a, game)

        game.dispatch(GameEvent.STAND)

        self.reject_stale(b, game)

        _, current, _ = self.evaluate(game)

        self.assertEqual(current.active_player, "PLAYER_2")

    def test_contextual_explanations(self):
        cases = (
            ("3_C", "5_P", "10_D", "pedir",
             {"RISK_NONE"}),

            ("10_C", "2_P", "6_D", "pedir",
             {"SMALL_EV_ADVANTAGE", "REFERENCE_DISAGREEMENT"}),

            ("10_C", "6_P", "K_D", "pedir",
             {"RISK_HIGH", "LOWER_WIN_PROBABILITY",
              "LOWER_LOSS_PROBABILITY"}),

            ("K_C", "Q_P", "6_D", "plantarse",
             {"RISK_VERY_HIGH"}),

            ("A_C", "7_P", "10_D", "pedir",
             {"SOFT_HAND", "RISK_NONE"}),

            ("A_C", "8_P", "6_D", "plantarse",
             {"STAND_DESPITE_SAFE_HIT", "RISK_NONE"}),
        )

        for first, second, dealer, action, codes in cases:
            with self.subTest(cards=(first, second), dealer=dealer):
                _, rec, exp = self.evaluate(
                    single(first, second, dealer)
                )

                self.assertEqual(rec.action, action)

                self.assertTrue(codes <= set(exp.reason_codes))

                self.assertLess(len(exp.brief), len(exp.normal))

                self.assertLess(len(exp.normal), len(exp.detailed))

                self.assertIn(
                    "ESCENARIOS HIPOTÉTICOS", exp.detailed
                )

                self.assertNotIn(
                    "ESCENARIOS HIPOTÉTICOS", exp.normal
                )

                if "REFERENCE_DISAGREEMENT" in codes:
                    self.assertIn("pequeña", exp.brief)
                    self.assertIn("referencia", exp.normal)

                if rec.player_total == 20:
                    self.assertIn(
                        "Un as aumentaría tu puntuación sin superar 21.",
                        exp.detailed,
                    )

    def test_ties_and_small_advantages(self):
        # Synthetic unit-test distributions, not game forecasts.
        _, base, _ = self.evaluate(
            single("3_C", "5_P", "10_D")
        )

        tolerance = EV_TIE_TOLERANCE

        for delta in (
            0.0, tolerance / 2, tolerance,
            -tolerance, tolerance * 2, -tolerance * 2,
            0.009999, 0.01, 0.010001,
            -0.009999, -0.01, -0.010001,
        ):
            with self.subTest(delta=delta):
                stand = OutcomeDistribution(0.0, 0.0, 1.0)

                outcome = OutcomeDistribution(
                    max(delta, 0.0),
                    max(-delta, 0.0),
                    1.0 - abs(delta),
                )

                decision = DecisionAnalysis(
                    stand=stand,
                    hit=HitAnalysis(outcome, (), 0.0),
                )

                expected_tie = abs(delta) <= tolerance

                expected_action = (
                    "pedir" if delta > tolerance else "plantarse"
                )

                self.assertEqual(decision.is_tie, expected_tie)

                self.assertEqual(
                    decision.best_action, expected_action
                )

                rec = replace(
                    base,
                    action=decision.best_action,
                    is_tie=decision.is_tie,
                    stand=ActionEvaluation(
                        "plantarse", 0.0, 0.0, 1.0, 0.0
                    ),
                    hit=ActionEvaluation(
                        "pedir",
                        outcome.win,
                        outcome.loss,
                        outcome.push,
                        outcome.expected_value,
                    ),
                    ev_difference=decision.ev_difference,
                    win_probability_difference=(
                        decision.win_probability_difference
                    ),
                    loss_probability_difference=(
                        decision.loss_probability_difference
                    ),
                    push_probability_difference=(
                        decision.push_probability_difference
                    ),
                )

                exp = self.explainer.explain(rec)

                self.assertEqual(exp.action, expected_action)

                self.assertEqual(
                    "EV_TIE" in exp.reason_codes,
                    expected_tie,
                )

                self.assertEqual(
                    "SMALL_EV_ADVANTAGE" in exp.reason_codes,
                    tolerance < abs(delta) <= 0.01,
                )

    def test_unavailable_hit(self):
        # Controlled depleted-deck context, not a live game.
        context = ProbabilityContext(
            player_cards=("10_C", "K_P"),
            dealer_visible="K_D",
            unknown_cards=frozenset(("Q_C",)),
            remaining_count=0,
        )

        immediate = analyze_immediate(context)

        evaluator = DecisionEvaluator()

        try:
            decision = evaluator.evaluate(context)
        finally:
            evaluator.clear_cache()

        self.assertFalse(context.can_hit)
        self.assertFalse(immediate.hit_available)
        self.assertIsNone(immediate.bust_probability)
        self.assertEqual(immediate.scenarios, ())
        self.assertIsNone(decision.hit)
        self.assertFalse(decision.is_tie)

        _, base, _ = self.evaluate(
            single("10_C", "K_P", "K_D")
        )

        stand = decision.stand

        rec = replace(
            base,
            remaining_count=0,
            unknown_count=1,
            action="plantarse",
            reference_action="plantarse",
            legal_actions=("plantarse",),
            stand=ActionEvaluation(
                "plantarse",
                stand.win,
                stand.loss,
                stand.push,
                stand.expected_value,
            ),
            hit=None,
            risk=ImmediateRisk(
                None, None, None, None,
                None, None, None, None,
            ),
            scenarios=ScenarioSummary(scenarios=()),
            dealer_blackjack_probability=0.0,
            ev_difference=None,
            win_probability_difference=None,
            loss_probability_difference=None,
            push_probability_difference=None,
            is_tie=False,
        )

        exp = self.explainer.explain(rec)

        self.assertEqual(exp.action, "plantarse")

        self.assertFalse(rec.hit_available)

        self.assertIsNone(rec.risk.bust_probability)

        self.assertIn("ONLY_STAND_AVAILABLE", exp.reason_codes)

        self.assertNotIn("RISK_NONE", exp.reason_codes)

        self.assertNotIn(
            "ESCENARIOS HIPOTÉTICOS", exp.detailed
        )

    def test_immutable_json(self):
        _, rec, exp = self.evaluate(
            single("10_C", "6_P", "K_D")
        )

        with self.assertRaises(FrozenInstanceError):
            rec.action = "plantarse"

        with self.assertRaises(FrozenInstanceError):
            exp.brief = "modified"

        with self.assertRaises(FrozenInstanceError):
            rec.scenarios.scenarios[0].count = 100

        for item in (rec, exp):
            original = item.as_dict()
            exported = item.as_dict()
            exported["action"] = "modified"

            self.assertEqual(item.as_dict(), original)

            encoded = json.dumps(
                original, ensure_ascii=False, allow_nan=False
            )

            restored = json.loads(encoded)

            self.assertEqual(restored["action"], item.action)

    def test_accumulated_depletion(self):
        game = start_game()

        rounds = (
            (("A_C", "10_D", "8_P"), "A_D", (), 49, 3),
            (("A_P", "10_C", "7_C"), "A_T", (), 45, 1),
            (("K_C", "6_D", "Q_P"), "10_P", ("2_C",), 41, 0),
        )

        history = []

        for index, fixture in enumerate(rounds, start=1):
            cards, hidden, extra, count, aces = fixture

            deal(game, cards, hidden)

            analysis, rec, exp = self.evaluate(game)

            self.verify_scenarios(game, rec)

            self.assertEqual(rec.round_number, index)
            self.assertEqual(rec.unknown_count, count)

            self.assertEqual(
                sum(c.startswith("A_") for c in game.public_unknown_cards),
                aces,
            )

            if index == 3:
                self.assertEqual(rec.risk.bust_probability, 1.0)
                self.assertEqual(rec.risk.safe_probability, 0.0)
                self.assertEqual(rec.scenarios.safe_ranks, ())
                self.assertEqual(rec.scenarios.reach_21_ranks, ())
                self.assertEqual(rec.action, "plantarse")
                self.assertIn("RISK_CERTAIN", exp.reason_codes)

            finish_round(game, hidden, extra)

            self.reject_stale(analysis, game)

            history.append((rec, exp))

            if index < 3:
                before = game.public_unknown_cards

                game.dispatch(GameEvent.NEW_ROUND)

                self.assertEqual(game.public_unknown_cards, before)

        self.assertEqual(game.remaining_count, 39)

        for rec, exp in history:
            self.assertEqual(self.explainer.explain(rec), exp)

    def test_multiplayer_consumption(self):
        game = deal(
            start_game(3),
            ("5_C", "10_C", "K_C", "10_D",
             "6_P", "6_D", "Q_P"),
            "7_T",
        )

        a, r, _ = self.evaluate(game)

        self.assertEqual(r.player_total, 11)
        self.assertEqual(r.unknown_count, 45)

        game.dispatch(GameEvent.HIT)
        game.dispatch(GameEvent.CARD_CONFIRMED, "A_C")

        self.reject_stale(a, game)

        b, r, _ = self.evaluate(game)

        self.assertEqual(r.player_total, 12)
        self.assertEqual(r.unknown_count, 44)

        game.dispatch(GameEvent.HIT)
        game.dispatch(GameEvent.CARD_CONFIRMED, "9_D")

        self.reject_stale(b, game)

        c, r, _ = self.evaluate(game)

        self.assertEqual(r.active_player, "PLAYER_2")
        self.assertEqual(r.player_total, 16)

        game.dispatch(GameEvent.HIT)
        game.dispatch(GameEvent.CARD_CONFIRMED, "A_P")

        self.reject_stale(c, game)

        game.dispatch(GameEvent.STAND)

        _, rec, exp = self.evaluate(game)

        self.assertEqual(rec.active_player, "PLAYER_3")
        self.assertEqual(rec.player_total, 20)
        self.assertEqual(rec.unknown_count, 42)

        self.verify_scenarios(game, rec)

        self.assertAlmostEqual(
            rec.risk.reach_21_probability, 2 / 42, places=12
        )

        self.assertAlmostEqual(
            rec.risk.bust_probability, 40 / 42, places=12
        )

        self.assertIn("RISK_VERY_HIGH", exp.reason_codes)

        snapshot = finish_round(game, "7_T")

        self.assertEqual(
            {
                name: result["outcome"]
                for name, result in snapshot["results"].items()
            },
            {
                "PLAYER_1": "WIN",
                "PLAYER_2": "PUSH",
                "PLAYER_3": "WIN",
            },
        )

        self.assertEqual(game.remaining_count, 41)

    def test_shuffle_restoration(self):
        game = start_game(3)

        full_deck = game.public_unknown_cards

        rounds = (
            ("K_C", "2_C", "2_D", "10_D",
             "Q_P", "3_C", "3_D", "7_T"),

            ("A_C", "A_P", "4_C", "J_D",
             "A_D", "A_T", "5_C", "8_T"),

            ("4_D", "4_P", "4_T", "Q_D",
             "5_D", "5_P", "5_T", "9_T"),

            ("6_C", "6_P", "7_C", "K_D",
             "6_D", "6_T", "7_P", "7_D"),

            ("K_P", "8_C", "9_C", "10_T",
             "Q_C", "8_P", "9_P", "8_D"),
        )

        analyses = []

        for index, cards in enumerate(rounds, start=1):
            deal(game, cards[:-1], cards[-1])

            analysis, rec, exp = self.evaluate(game)

            analyses.append(analysis)

            if index == 1:
                initial = rec
                initial_exp = exp

            if index == 5:
                self.assertEqual(rec.risk.bust_probability, 1.0)
                self.assertIn("RISK_CERTAIN", exp.reason_codes)

            finish_round(game, cards[-1])

            self.assertEqual(
                game.remaining_count, 52 - index * 8
            )

            game.dispatch(GameEvent.NEW_ROUND)

        self.assertEqual(game.state, GameState.SHUFFLE_REQUIRED)
        self.assertEqual(game.remaining_count, 12)
        self.assertEqual(game.round_number, 5)

        game.dispatch(GameEvent.SHUFFLE_CONFIRMED)

        self.assertEqual(game.state, GameState.INITIAL_DEAL)
        self.assertEqual(game.remaining_count, 52)
        self.assertEqual(game.public_unknown_cards, full_deck)

        deal(game, rounds[0][:-1], rounds[0][-1])

        _, restored, restored_exp = self.evaluate(game)

        self.assertEqual(restored.round_number, 6)

        self.assertEqual(
            replace(restored, round_number=initial.round_number),
            initial,
        )

        self.assertEqual(restored_exp.brief, initial_exp.brief)
        self.assertEqual(restored_exp.normal, initial_exp.normal)
        self.assertEqual(
            restored_exp.reason_codes, initial_exp.reason_codes
        )

        for analysis in analyses:
            self.reject_stale(analysis, game)

        finish_round(game, rounds[0][-1])

        self.assertEqual(game.remaining_count, 44)

        game.dispatch(GameEvent.EXIT)

        self.assertEqual(game.state, GameState.SESSION_ENDED)


if __name__ == "__main__":
    unittest.main(verbosity=2)

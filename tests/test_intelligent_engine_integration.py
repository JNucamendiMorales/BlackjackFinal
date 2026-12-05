"""Permanent integration regression tests; run with Python and SWI-Prolog."""
from pathlib import Path
import sys
import unittest
from copy import deepcopy
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameEvent, GameState
from src.expert.intelligent_engine import (
    IntelligentEngine, IntelligentEngineError, StaleContextError,
)


def make_game(n=1, hidden='A_T', first=('3_C','4_C','6_C'),
              second=('5_P','7_P','8_P'), visible='10_D'):
    g = GameEngine()
    g.dispatch(GameEvent.CONTINUE)
    g.dispatch(GameEvent.SELECT_PLAYER_COUNT, n)
    g.dispatch(GameEvent.CONFIRM)
    for card in (*first[:n], visible, *second[:n]):
        g.dispatch(GameEvent.CARD_CONFIRMED, card)
    if hidden is None:
        g.dispatch(GameEvent.HIDDEN_CARD_RESERVED)
    else:
        g.dispatch(GameEvent.CARD_CONFIRMED, hidden)
    return g


class IntelligentIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.engine = IntelligentEngine()

    def analyze(self, g):
        self.assertEqual(g.state, GameState.PLAYER_TURN)
        before = deepcopy(g.public_snapshot())
        unknown, remaining, events = (g.public_unknown_cards,
                                      g.remaining_count, g.allowed_events)
        self.assertEqual(before['dealer']['cards'][1], '??')
        a = self.engine.analyze(g)
        self.assertTrue(a.verify_current(g))
        self.assertEqual(g.public_snapshot(), before)
        self.assertEqual(g.public_unknown_cards, unknown)
        self.assertEqual(g.remaining_count, remaining)
        self.assertEqual(g.allowed_events, events)
        self.assertIn(a.best_action, a.context.legal_actions)
        self.assertTrue(all(i.currsize == 0 for i in
                            self.engine.evaluator.cache_info().values()))
        return a

    def test_reference_decisions(self):
        cases = [('10_C','6_P','K_D','pedir',-0.580276513935824,-0.5471650434251201),
                 ('K_C','Q_P','6_D','plantarse',0.6980356434895882,-0.8450131208820253),
                 ('3_C','5_P','10_D','pedir',-0.5832357920041282,-0.3174559282594171)]
        for c1,c2,d,action,stand,hit in cases:
            with self.subTest(cards=(c1,c2), dealer=d):
                a = self.analyze(make_game(first=(c1,),second=(c2,),visible=d))
                self.assertEqual(a.best_action, action)
                self.assertAlmostEqual(a.decision.stand.expected_value, stand, places=10)
                self.assertAlmostEqual(a.decision.hit.expected_value, hit, places=10)

    def test_private_identity_and_multiplayer(self):
        for n in (1,2,3):
            with self.subTest(players=n):
                results = [self.analyze(make_game(n,h)) for h in ('A_T','K_T',None)]
                a = results[0]
                self.assertEqual(a.context.unknown_count, 53-2*(n+1))
                for b in results[1:]:
                    self.assertEqual(a.context.probability_context,b.context.probability_context)
                    self.assertEqual(a.symbolic,b.symbolic)
                    self.assertEqual(a.immediate,b.immediate)
                    self.assertEqual(a.decision,b.decision)

    def test_new_card_and_turn(self):
        g = make_game(3)
        a = self.analyze(g)
        g.dispatch(GameEvent.HIT)
        with self.assertRaises(StaleContextError):
            a.verify_current(g)
        g.dispatch(GameEvent.CARD_CONFIRMED,'2_T')
        b = self.analyze(g)
        self.assertEqual(b.context.unknown_cards,a.context.unknown_cards-{'2_T'})
        self.assertEqual(b.context.remaining_count,a.context.remaining_count-1)
        self.assertEqual(b.context.player_cards,('3_C','5_P','2_T'))
        g.dispatch(GameEvent.STAND)
        with self.assertRaises(StaleContextError):
            b.verify_current(g)
        c = self.analyze(g)
        self.assertEqual(c.context.active_player,'PLAYER_2')

    def test_invalid_state(self):
        with self.assertRaises(ValueError):
            self.engine.analyze(GameEngine())

    def test_inconsistent_symbolic_result(self):
        g = make_game()
        before = deepcopy(g.public_snapshot())
        original = self.engine.bridge.analyze_context
        def corrupt(*args, **kwargs):
            result = original(*args, **kwargs)
            result['jugador']['puntuacion'] += 1
            return result
        with patch.object(self.engine.bridge,'analyze_context',side_effect=corrupt):
            with self.assertRaises(IntelligentEngineError):
                self.engine.analyze(g)
        self.assertEqual(g.public_snapshot(),before)
        self.assertTrue(all(i.currsize == 0 for i in self.engine.evaluator.cache_info().values()))

    def test_local_imports(self):
        for name, module in tuple(sys.modules.items()):
            if name.startswith(('src.blackjack.','src.expert.')):
                path = getattr(module,'__file__',None)
                if path:
                    self.assertTrue(Path(path).resolve().is_relative_to(ROOT), name)


if __name__ == '__main__':
    unittest.main(verbosity=2)

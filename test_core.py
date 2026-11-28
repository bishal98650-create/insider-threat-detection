import unittest
import numpy as np
from core import generate, score, summarize


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.people, cls.labels = generate()
        cls.daily = score(cls.data)
        cls.users = summarize(cls.daily)

    def test_shape(self):
        self.assertEqual(len(self.data), 60 * 92)
        self.assertEqual(len(self.daily), 60 * 30)
        self.assertEqual(len(self.users), 60)

    def test_bounds(self):
        self.assertTrue(self.daily.risk.between(0, 100).all())
        self.assertTrue(np.isfinite(self.daily.anomaly_score).all())
        self.assertTrue((self.daily.risk <= self.daily.behaviour_risk + 1e-9).all())

    def test_ticket_reduces_risk(self):
        ticket = self.daily[self.daily.ticket]
        self.assertTrue((ticket.risk < ticket.behaviour_risk).any())

    def test_reproducible_data(self):
        self.assertTrue(self.data.equals(generate()[0]))


if __name__ == '__main__':
    unittest.main()

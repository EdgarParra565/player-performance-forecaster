"""Unit tests for schedule/rest/travel context feature engineering."""

import unittest

import pandas as pd

from nba_model.model.feature_engineering import add_context_features


class ContextFeaturesTests(unittest.TestCase):
    def test_add_context_features_generates_schedule_and_travel_fields(self):
        df = pd.DataFrame(
            {
                "game_date": ["2025-01-01", "2025-01-02", "2025-01-05", "2025-01-09"],
                "matchup": ["LAL vs. BOS", "LAL @ NYK", "LAL @ MIA", "LAL vs. PHX"],
                "minutes": [35, 34, 21, 33],
                "points": [28, 24, 9, 26],
            }
        )

        out = add_context_features(df, injury_window=3)

        self.assertIn("rest_days", out.columns)
        self.assertIn("is_back_to_back", out.columns)
        self.assertIn("travel_flag", out.columns)
        self.assertIn("games_last_7d", out.columns)
        self.assertIn("injury_proxy", out.columns)
        self.assertEqual(int(out.loc[1, "is_back_to_back"]), 1)
        self.assertEqual(int(out.loc[1, "travel_flag"]), 1)
        self.assertGreaterEqual(float(out.loc[2, "injury_proxy"]), 0.0)

    def test_injury_proxy_never_reads_the_rows_own_minutes(self):
        """Look-ahead regression: a row's injury_proxy must be identical whether
        that row's minutes are normal or a blowout-level collapse. Before the
        2026-12-07 fix the z-score used the row's own minutes and the stored
        backtest points predictions peeked at the target game."""
        base = {
            "game_date": pd.date_range("2025-01-01", periods=7, freq="2D"),
            "minutes": [34, 35, 33, 36, 34, 35, 34],
        }
        normal = pd.DataFrame(base)
        collapsed = pd.DataFrame(base)
        collapsed.loc[6, "minutes"] = 4  # target game: early exit

        out_normal = add_context_features(normal, injury_window=5)
        out_collapsed = add_context_features(collapsed, injury_window=5)

        self.assertEqual(
            float(out_normal.loc[6, "injury_proxy"]),
            float(out_collapsed.loc[6, "injury_proxy"]),
        )
        # And the collapse IS visible to the NEXT game.
        collapsed_next = pd.concat(
            [collapsed, pd.DataFrame({"game_date": [pd.Timestamp("2025-01-15")], "minutes": [33]})],
            ignore_index=True,
        )
        out_next = add_context_features(collapsed_next, injury_window=5)
        self.assertGreater(float(out_next.loc[7, "injury_proxy"]), 1.0)
        # First row has no prior game -> 0, never NaN.
        self.assertEqual(float(out_normal.loc[0, "injury_proxy"]), 0.0)


if __name__ == "__main__":
    unittest.main()

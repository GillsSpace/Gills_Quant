import unittest
from unittest.mock import patch


class TestSmoke(unittest.TestCase):
    """Fast smoke tests verifying service entrypoints, portal routes, and reader guardrails."""

    def test_master_script_imports(self):
        import scripts.gill_01_master as master

        self.assertTrue(callable(getattr(master, "run_tick", None)))
        self.assertTrue(callable(getattr(master, "run_daemon_loop", None)))

    def test_portal_routes_200(self):
        from interface.app import app

        client = app.test_client()
        for path in ["/", "/database", "/logs", "/settings"]:
            resp = client.get(path)
            self.assertEqual(resp.status_code, 200, f"Route {path} returned {resp.status_code}")

        with patch(
            "logic.lib_clients.ping_all_api_clients",
            return_value={"schwab": {"status": "ok", "latency_ms": 1}},
        ):
            resp = client.get("/api/diagnostics/ping")
            self.assertEqual(resp.status_code, 200)
            self.assertIn("schwab", resp.get_json())

    def test_datareader_ident_aliases_and_date_guard(self):
        from logic.DataReader import DataReader, db

        self.assertEqual(DataReader._resolve_ident_alias("AAPL", None), ["AAPL"])
        self.assertEqual(DataReader._resolve_ident_alias(None, ["AAPL", "MSFT"]), ["AAPL", "MSFT"])
        with self.assertRaises(ValueError):
            DataReader._resolve_ident_alias("AAPL", "MSFT")

        # Positional date mistakes should fail loudly with guidance
        with self.assertRaises(ValueError):
            db.quotes("2026-12-07", "2026-12-07")
        with self.assertRaises(ValueError):
            db.bars_1d("2026-12-07")
        with self.assertRaises(ValueError):
            db.panel("2026-12-07")


if __name__ == "__main__":
    unittest.main()

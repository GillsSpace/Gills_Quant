import unittest
from unittest.mock import patch


class TestSmoke(unittest.TestCase):
    """Fast smoke tests verifying service entrypoints, portal routes, and reader guardrails."""

    def test_master_script_imports(self):
        import scripts.gill_01_master as master

        self.assertTrue(callable(getattr(master, "run_tick", None)))
        self.assertTrue(callable(getattr(master, "run_service_loop", None)))

    def test_portal_routes_200(self):
        from interface.app import app

        client = app.test_client()
        for path in ["/", "/database", "/logs", "/settings"]:
            resp = client.get(path)
            self.assertEqual(resp.status_code, 200, f"Route {path} returned {resp.status_code}")

        dash_resp = client.get("/dashboard")
        self.assertEqual(dash_resp.status_code, 302)

        with patch(
            "interface.api.ping_all_api_clients",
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

    def test_safe_write_bars_1d_validation_and_backup(self):
        import shutil
        import tempfile
        from datetime import date
        from pathlib import Path
        import polars as pl
        from logic.lib_parquet import BARS_1D_SCHEMA, safe_write_bars_1d

        tmp = Path(tempfile.mkdtemp())
        try:
            bars_path = tmp / "bars_1d.parquet"
            df1 = pl.DataFrame({
                "day": [date(2017, 7, 3)],
                "ident": ["AMGN"],
                "open": [172.63],
                "high": [172.63],
                "low": [172.80],  # deliberately > high
                "close": [172.80],
                "volume": [1395060],
                "source": ["schwab_hist_unadj"],
            }).cast(BARS_1D_SCHEMA)

            safe_write_bars_1d(df1, bars_path, min_expected_rows=1)
            written = pl.read_parquet(bars_path)
            self.assertEqual(float(written["low"][0]), 172.63)
            self.assertEqual(float(written["high"][0]), 172.80)
            self.assertFalse((bars_path.with_name("bars_1d.parquet.bak")).exists())

            # Second write creates .bak
            df2 = pl.concat([written, written.with_columns(pl.lit("AAPL").alias("ident"))])
            safe_write_bars_1d(df2, bars_path, min_expected_rows=1)
            self.assertTrue((bars_path.with_name("bars_1d.parquet.bak")).exists())

            # Shrinking row count or null close is rejected without overwriting existing file
            with self.assertRaises(ValueError):
                safe_write_bars_1d(written, bars_path, min_expected_rows=2)
            with self.assertRaises(ValueError):
                bad_null = df2.with_columns(pl.lit(None, dtype=pl.Float64).alias("close"))
                safe_write_bars_1d(bad_null, bars_path, min_expected_rows=1)
            self.assertEqual(pl.read_parquet(bars_path).height, 2)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_panel_clean_and_edgar_latest_period_only(self):
        import shutil
        import tempfile
        from datetime import date, datetime
        from pathlib import Path
        import numpy as np
        import polars as pl
        from logic.DataReader import DataReader
        from logic.lib_parquet import QUOTES_5M_SCHEMA, atomic_write_parquet

        tmp = Path(tempfile.mkdtemp())
        try:
            # 1. Zero mark row in quotes_5m stays raw in quotes(), masked to NaN in panel(clean=True)
            q_dir = tmp / "months" / "2026-12"
            q_dir.mkdir(parents=True, exist_ok=True)
            row = {k: None for k in QUOTES_5M_SCHEMA}
            row.update({
                "day": date(2026, 12, 7),
                "time": "10:00",
                "ts": datetime(2026, 12, 7, 10, 0),
                "ident": "TEST",
                "quote.mark": 0.0,
                "bar_volume_5m": 100,
                "is_backfilled": False,
            })
            q_df = pl.DataFrame([row], schema=QUOTES_5M_SCHEMA)
            atomic_write_parquet(q_df, q_dir / "quotes_5m.parquet")

            reader = DataReader(tmp)
            raw_q = reader.quotes(vars="quote.mark", ident="TEST", start="2026-12-07", end="2026-12-07")
            self.assertEqual(float(raw_q["quote.mark"][0]), 0.0)

            p_clean = reader.panel("quote.mark", start="2026-12-07", end="2026-12-07", idents=["TEST"], adjust=False, clean=True)
            self.assertTrue(np.isnan(p_clean.to_numpy("quote.mark")[0, 0]))

            p_raw = reader.panel("quote.mark", start="2026-12-07", end="2026-12-07", idents=["TEST"], adjust=False, clean=False)
            self.assertEqual(float(p_raw.to_numpy("quote.mark")[0, 0]), 0.0)

            # 2. Comparative period_end rows under same accn collapse when latest_period_only=True
            ed_df = pl.DataFrame({
                "ident": ["MSFT", "MSFT"],
                "accn": ["0001-26-001", "0001-26-001"],
                "period_type": ["Q", "Q"],
                "filed_date": [date(2026, 10, 28), date(2026, 10, 28)],
                "period_end": [date(2025, 9, 30), date(2026, 9, 30)],
                "fundamental.revenue": [7.7e10, 9.2e10],
            })
            atomic_write_parquet(ed_df, q_dir / "edgar_filings.parquet")

            ed_latest = reader.edgar_filings(ident="MSFT", latest_period_only=True)
            self.assertEqual(ed_latest.height, 1)
            self.assertEqual(ed_latest["period_end"][0], date(2026, 9, 30))

            ed_all = reader.edgar_filings(ident="MSFT", latest_period_only=False)
            self.assertEqual(ed_all.height, 2)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

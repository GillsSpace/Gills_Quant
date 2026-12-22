import unittest
from unittest.mock import patch


class TestSmoke(unittest.TestCase):
    """Fast smoke tests verifying service entrypoints, portal routes, and reader guardrails."""

    def test_master_script_imports(self):
        """Verify the master control service module imports cleanly with expected entrypoints.

        Returns
        -------
        None
            Asserts ``run_tick`` and ``run_service_loop`` are callable.

        Notes
        -----
        [AI written]
        """
        import scripts.gill_01_master as master

        self.assertTrue(callable(getattr(master, "run_tick", None)))
        self.assertTrue(callable(getattr(master, "run_service_loop", None)))

    def test_portal_routes_200(self):
        """Verify primary portal routes, redirects, and mocked diagnostics endpoint respond correctly.

        Returns
        -------
        None
            Asserts HTTP 200 and 302 status codes via Flask's in-process test client.

        Notes
        -----
        [AI written]
        """
        from interface.app import app

        client = app.test_client()
        for path in ["/", "/trade", "/database", "/logs", "/settings"]:
            resp = client.get(path)
            self.assertEqual(resp.status_code, 200, f"Route {path} returned {resp.status_code}")

        paper_resp = client.get("/paper")
        self.assertEqual(paper_resp.status_code, 302)
        self.assertTrue(paper_resp.location.endswith("/trade"))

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
        """Verify ``ident``/``idents`` alias handling and positional date-argument guards.

        Returns
        -------
        None
            Asserts valid alias resolution and ``ValueError`` on misplaced date arguments.

        Notes
        -----
        [AI written]
        """
        from logic.DataReader import DR, DataReader

        self.assertEqual(DataReader._resolve_ident_alias("AAPL", None), ["AAPL"])
        self.assertEqual(DataReader._resolve_ident_alias(None, ["AAPL", "MSFT"]), ["AAPL", "MSFT"])
        with self.assertRaises(ValueError):
            DataReader._resolve_ident_alias("AAPL", "MSFT")

        # Positional date mistakes should fail loudly with guidance
        with self.assertRaises(ValueError):
            DR.return_schwab_5m("2026-12-07", "2026-12-07")
        with self.assertRaises(ValueError):
            DR.return_schwab_1d_historic("2026-12-07")
        with self.assertRaises(ValueError):
            DR.build_panel_5m("2026-12-07")

    def test_safe_write_bars_1d_validation_and_backup(self):
        """Verify OHLC clamping, ``.bak`` rotation, and validation rejections in ``safe_write_bars_1d``.

        Returns
        -------
        None
            Asserts clamped bounds, backup creation, and safe rejection of corrupt inputs.

        Notes
        -----
        [AI written]
        """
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
        """Verify ``Panel(clean=True)`` zero masking and EDGAR ``latest_period_only`` deduplication.

        Returns
        -------
        None
            Asserts raw vs. cleaned zero-mark values and comparative period filtering.

        Notes
        -----
        [AI written]
        """
        import shutil
        import tempfile
        from datetime import date, datetime
        from pathlib import Path
        import numpy as np
        import polars as pl
        from logic.DataReader import DR
        from logic.lib_parquet import QUOTES_5M_SCHEMA, atomic_write_parquet

        tmp = Path(tempfile.mkdtemp())
        orig_reader_data_path = DR.data_path
        try:
            # 1. Zero mark row in quotes_5m stays raw in return_schwab_5m(), masked to NaN in build_panel_5m(clean=True)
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

            DR.data_path = tmp
            raw_q = DR.return_schwab_5m(vars="quote.mark", ident="TEST", start="2026-12-07", end="2026-12-07", fmt="polars")
            self.assertEqual(float(raw_q["quote.mark"][0]), 0.0)

            p_clean = DR.build_panel_5m("quote.mark", start="2026-12-07", end="2026-12-07", idents=["TEST"], adjust=False, clean=True)
            self.assertTrue(np.isnan(p_clean.to_numpy("quote.mark")[0, 0]))

            p_raw = DR.build_panel_5m("quote.mark", start="2026-12-07", end="2026-12-07", idents=["TEST"], adjust=False, clean=False)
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

            ed_latest = DR.return_edgar(ident="MSFT", latest_period_only=True, fmt="polars")
            self.assertEqual(ed_latest.height, 1)
            self.assertEqual(ed_latest["period_end"][0], date(2026, 9, 30))

            ed_all = DR.return_edgar(ident="MSFT", latest_period_only=False, fmt="polars")
            self.assertEqual(ed_all.height, 2)
        finally:
            DR.data_path = orig_reader_data_path
            shutil.rmtree(tmp, ignore_errors=True)

    def test_ticker_range_payload_removed_and_partial_5m(self):
        """Verify ``get_ticker_stats_payload`` horizon selection for removed and partial-coverage tickers.

        Returns
        -------
        None
            Asserts expected data sources and date counts across chart horizon buttons.

        Notes
        -----
        [AI written]
        """
        import shutil
        import tempfile
        from datetime import date, datetime, timedelta
        from pathlib import Path
        import polars as pl
        from interface.libs.lib_ticker import get_ticker_stats_payload
        from logic.DataManager import DataManager
        from logic.lib_parquet import BARS_1D_SCHEMA, QUOTES_5M_SCHEMA, atomic_write_parquet

        tmp = Path(tempfile.mkdtemp())
        orig_data_path = DataManager.data_path
        try:
            DataManager.data_path = tmp
            (tmp / "historic_daily").mkdir(parents=True, exist_ok=True)
            (tmp / "reference").mkdir(parents=True, exist_ok=True)

            # 1. Removed ticker: no bars_1d, fundamentals across 260 days (with a $0.00 corrupt Dec block),
            # and historical 5m quotes ending >60 days ago with an off-hours-only final day.
            f_rows = []
            for i in range(260):
                d = date(2026, 1, 1) + timedelta(days=i)
                close_px = 0.0 if d.month == 2 else round(10.0 + i * 0.01, 2)
                f_rows.append({
                    "day": d,
                    "ident": "OLDX",
                    "assetSubType": "COE",
                    "reference.exchange": "N",
                    "reference.description": "OLD CORP",
                    "quote.closePrice": close_px,
                    "fundamental.peRatio": 12.5,
                    "fundamental.eps": 1.1,
                })
            f_dir = tmp / "months" / "2026-06"
            f_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_parquet(pl.DataFrame(f_rows), f_dir / "fundamentals_1d.parquet")

            q_rows = []
            rth_days = [date(2026, 9, 14), date(2026, 9, 15)]
            for d in rth_days:
                for hh, mm in ((9, 30), (10, 0), (16, 0)):
                    q = {k: None for k in QUOTES_5M_SCHEMA}
                    q.update({
                        "day": d,
                        "time": f"{hh:02d}:{mm:02d}",
                        "ts": datetime(d.year, d.month, d.day, hh, mm),
                        "ident": "OLDX",
                        "quote.mark": 10.25 if d == rth_days[0] else 10.50,
                        "is_backfilled": False,
                    })
                    q_rows.append(q)
            # Off-hours-only later day should NOT break 1D RTH anchor
            q_ah = {k: None for k in QUOTES_5M_SCHEMA}
            q_ah.update({
                "day": date(2026, 9, 25),
                "time": "20:00",
                "ts": datetime(2026, 9, 25, 20, 0),
                "ident": "OLDX",
                "quote.mark": 10.60,
                "is_backfilled": False,
            })
            q_rows.append(q_ah)
            m_sep = tmp / "months" / "2026-09"
            m_sep.mkdir(parents=True, exist_ok=True)
            atomic_write_parquet(pl.DataFrame(q_rows, schema=QUOTES_5M_SCHEMA), m_sep / "quotes_5m.parquet")

            p1d, st1d = get_ticker_stats_payload("OLDX", "1D")
            self.assertEqual(st1d, 200)
            self.assertEqual(p1d["data_source"], "5m Intraday")
            self.assertEqual(len(p1d["chart_dates"]), 3)
            self.assertTrue(all(x.startswith("2026-09-15 ") for x in p1d["chart_dates"]))

            p5d, _ = get_ticker_stats_payload("OLDX", "5D")
            self.assertEqual(p5d["data_source"], "5m Intraday")
            self.assertEqual(len(p5d["chart_dates"]), 6)

            p6m, _ = get_ticker_stats_payload("OLDX", "6M")
            p1y, _ = get_ticker_stats_payload("OLDX", "1Y")
            self.assertEqual(p6m["data_source"], "1d Fundamentals")
            self.assertEqual(p1y["data_source"], "1d Fundamentals")
            self.assertLess(len(p6m["chart_dates"]), len(p1y["chart_dates"]))
            self.assertTrue(all(px > 0 for px in p1y["chart_prices"]))

            # 2. Active ticker: bars_1d exists + only 2 days of recent 5m -> 1D is 5m, 5D/1M fall back to 1d Historic Daily
            b_rows = []
            cur_d = date(2026, 1, 2)
            while len(b_rows) < 60:
                if cur_d.weekday() < 5:
                    b_rows.append({
                        "day": cur_d,
                        "ident": "ACTV",
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.0 + len(b_rows) * 0.2,
                        "volume": 1000000,
                        "source": "schwab_hist_unadj",
                    })
                cur_d += timedelta(days=1)
            b_df = pl.DataFrame(b_rows).cast(BARS_1D_SCHEMA)
            atomic_write_parquet(b_df, tmp / "historic_daily" / "bars_1d.parquet")

            q_actv = []
            for d in (date(2026, 12, 7), date(2026, 12, 8)):
                q = {k: None for k in QUOTES_5M_SCHEMA}
                q.update({
                    "day": d,
                    "time": "10:00",
                    "ts": datetime(d.year, d.month, d.day, 10, 0),
                    "ident": "ACTV",
                    "quote.mark": 120.0,
                    "is_backfilled": False,
                })
                q_actv.append(q)
            m_dec = tmp / "months" / "2026-12"
            m_dec.mkdir(parents=True, exist_ok=True)
            atomic_write_parquet(pl.DataFrame(q_actv, schema=QUOTES_5M_SCHEMA), m_dec / "quotes_5m.parquet")

            a1d, _ = get_ticker_stats_payload("ACTV", "1D")
            a5d, _ = get_ticker_stats_payload("ACTV", "5D")
            a1m, _ = get_ticker_stats_payload("ACTV", "1M")
            self.assertEqual(a1d["data_source"], "5m Intraday")
            self.assertEqual(a5d["data_source"], "1d Historic Daily")
            self.assertEqual(len(a5d["chart_dates"]), 5)
            self.assertEqual(a1m["data_source"], "1d Historic Daily")
            self.assertGreaterEqual(len(a1m["chart_dates"]), 20)
        finally:
            DataManager.data_path = orig_data_path
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

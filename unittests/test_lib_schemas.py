import ast
import sys
import unittest
from pathlib import Path
from typing import get_args

root_path = Path(__file__).resolve().parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from logic import DataReader as dr_mod
from logic import UniverseManager as um_mod
from logic import lib_edgar, lib_parquet
from logic import lib_schemas as ls


class TestLibSchemas(unittest.TestCase):

    def test_leaf_module_has_no_internal_imports(self):
        """Verify ``logic/lib_schemas.py`` remains a pure leaf module with no internal imports.

        Returns
        -------
        None
            Asserts zero imports from internal repository packages.

        Notes
        -----
        [AI written]
        """
        schema_path = root_path / 'logic' / 'lib_schemas.py'
        tree = ast.parse(schema_path.read_text(encoding='utf-8'))
        internal_prefixes = ('logic', 'interface', 'strategies', 'scripts')
        found_internal: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split('.')[0] in internal_prefixes:
                        found_internal.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ''
                if node.level > 0 or mod.split('.')[0] in internal_prefixes:
                    found_internal.append(mod or f'. (level={node.level})')
        self.assertEqual(found_internal, [], f'Unexpected internal imports in lib_schemas.py: {found_internal}')

    def test_literal_and_schema_parity(self):
        """Verify every ``Literal`` type alias in ``lib_schemas.py`` matches its Parquet schema keys.

        Returns
        -------
        None
            Asserts exact set/list parity across quote, fundamental, bar, corporate, TV, and EDGAR schemas.

        Notes
        -----
        [AI written]
        """
        self.assertEqual(
            set(get_args(ls.QuoteVar)),
            set(ls.QUOTES_5M_SCHEMA) - {'day', 'time', 'ts', 'ident'},
        )
        self.assertEqual(
            set(get_args(ls.FundamentalVar)),
            set(ls.FUNDAMENTALS_1D_SCHEMA) - {'day', 'ident'},
        )
        self.assertEqual(
            set(get_args(ls.Bar1dVar)),
            set(ls.BARS_1D_SCHEMA) - {'day', 'ident'},
        )
        self.assertEqual(set(get_args(ls.CorporateVar)), ls.CORP_FVAR_SET)
        self.assertTrue(ls.CORP_FVAR_SET <= set(ls.CORPORATE_ACTIONS_SCHEMA))
        self.assertEqual(
            set(get_args(ls.TradingViewVar)),
            (set(ls.TV_1D_SCHEMA) - {'day', 'ident', 'close'}) | {'tv.close'},
        )
        edgar_schema_vars = set(ls.EDGAR_SCHEMA) - {
            'ident', 'cik', 'accn', 'form', 'period_type', 'fy', 'fp', 'filed_date', 'period_end',
        }
        self.assertEqual(set(get_args(ls.EdgarVar)), ls.EDGAR_FVAR_SET)
        self.assertEqual(ls.EDGAR_FVAR_SET, edgar_schema_vars)

        self.assertEqual(list(lib_edgar.TAG_MAP.keys()), ls.EDGAR_RAW_METRIC_COLS)
        self.assertEqual(
            set(ls.TV_LONG_FILE_VARS),
            {'name'} | (set(ls.TV_1D_SCHEMA) - {'day', 'ident', 'ticker_tv'}),
        )
        self.assertEqual(
            ls.QUOTES_5M_ONLY_VARS,
            (set(ls.QUOTES_5M_SCHEMA) - {'day', 'time', 'ts', 'ident'})
            - (set(ls.FUNDAMENTALS_1D_SCHEMA) - {'day', 'ident'}),
        )

    def test_backward_compatible_reexports(self):
        """Verify domain modules re-export canonical schema constants and type aliases identically.

        Returns
        -------
        None
            Asserts object identity across ``lib_parquet``, ``lib_edgar``, ``DataReader``, and ``UniverseManager``.

        Notes
        -----
        [AI written]
        """
        for name in (
            'QUOTES_5M_SCHEMA', 'FUNDAMENTALS_1D_SCHEMA', 'CORPORATE_ACTIONS_SCHEMA',
            'BARS_1D_SCHEMA', 'QuoteVar', 'FundamentalVar', 'CorporateVar', 'Bar1dVar',
        ):
            self.assertIs(getattr(lib_parquet, name), getattr(ls, name))

        for name in ('EDGAR_DERIVED_FIELDS', 'ALL_EDGAR_METRIC_COLS', 'EDGAR_SCHEMA'):
            self.assertIs(getattr(lib_edgar, name), getattr(ls, name))

        for name in (
            'ReturnFmt', 'AdjustMode', 'SplitAdjustMode', 'AssetType', 'EdgarPeriod', 'DataFreq',
            'TV_1D_SCHEMA', 'QuoteVar', 'FundamentalVar', 'CorporateVar', 'Bar1dVar',
            'TradingViewVar', 'EdgarVar', 'Panel5mVar', 'Panel1dVar', 'Panel1dHistoricVar',
            'PanelVar', 'PanelHistoricVar',
        ):
            self.assertIs(getattr(dr_mod, name), getattr(ls, name))

        self.assertEqual(um_mod.UniverseManager.long_file_vars, ls.TV_LONG_FILE_VARS)


if __name__ == '__main__':
    unittest.main()

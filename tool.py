# General Imports
import os
import sys
import polars as pl
from pathlib import Path
from datetime import datetime

# Import local modules
from logic.lib_files import *
from logic.lib_clients import *
from logic.DataManager import DataManager as DM
from logic.UniverseManager import UniverseManager as UM

if __name__ == "__main__":
    print("Gills Quant Tool")
    print("Type 'help' or 'h' for a list of commands.")
    command = ""
    while command not in ["exit", "e", "quit", "q"]:
        print("\n----------------------------------------")
        command = input("Enter command: ").strip().lower()

        # Help Test:
        if command in ["help", "h"]:
            print("Available commands:")
            print("  ----------------------- Setup Commands --------------------------")
            print("  [s-d]  setup-dirs            Set up the directory structure (non-destructive).")
            print("  [s-c]  setup-collection      Create a new universe 'u00' (stocks & funds) and generate its CSV file.")
            print("  ----------------------- Test Commands ---------------------------")
            print("  [t-s] test-schwab            Test the Schwab client connection.")
            print("  ----------------------- Database Commands -----------------------")
            print("  [db-g] db-gen                Generate a new database for the current date.")
            print("  [db-b] db-backup             Backup the current database.")
            print("  [db-s] db-status             Show the status and statistics of the current database.")
            print("  [db-a] db-compact            Compact monthly Parquet archives.")
            print("  [db-t] db-staging            Compact completed staging days.")
            print(" ------------------------------------------------------------------")
            print("  [e] exit                     Exit the tool.")

        # Setup Commands:
        if command in ["s-d", "setup-dirs"]:
            setup_dir_structure()
        if command in ["s-c", "setup-collection"]:
            print("This will create/overwrite a new universe 'u00' (stocks & funds) and generate its CSV file.")
            confirmation = input("This will also create a new database for the current date. This will delete any existing database. Continue? (y/n): ").strip().lower()
            if confirmation not in ['y', 'yes']:
                print("Operation cancelled.")
                continue
            dm = DM()
            UM.gen_csv('u00')
            current_date = datetime.now().strftime("%Y-%m-%d")
            dm.create_new_db(current_date)
            

        # Test Commands:
        if command in ['t-s', 'test-schwab']:
            test_client_schwab()


        # Database Commands:
        if command in ['db-g', 'db-gen']:
            confirmation = input("This will create a new database for the current date. This will delete any existing database. Continue? (y/n): ").strip().lower()
            if confirmation not in ['y', 'yes']:
                print("Operation cancelled.")
                continue
            dm = DM()
            current_date = datetime.now().strftime("%Y-%m-%d")
            dm.create_new_db(current_date)
        if command in ['db-b', 'db-backup']:
            dm = DM()
            dm.create_backup()
        if command in ['db-s', 'db-status']:
            dm = DM()
            stats = dm.return_db_stats()
            print("Database Status:")
            for key, value in (stats or {}).items():
                print(f"  {key}: {value}")
        if command in ['db-a', 'db-archive', 'db-compact']:
            single = input("Compact a single month or all months? (s/A): ").strip().lower()
            single = single in ['s', 'single']
            if single:
                month_str = input("Enter month to compact (YYYY-MM): ").strip()
                try:
                    year, month = month_str.split("-")
                    overwrite = input("Overwrite existing monthly archive? (y/N) ").strip().lower() in ['y', 'yes']
                    dm = DM()
                    dm.compact_month(month=int(month), year=int(year), overwrite_existing=overwrite)
                except Exception as e:
                    print(f"Invalid month format or error during compaction: {e}")
            else:
                overwrite = input("Overwrite existing monthly archives? (y/N) ").strip().lower() in ['y', 'yes']
                dm = DM()
                from logic.DataCatalog import DataCatalog
                days_all = DataCatalog(DM.data_path).available_days()
                months = sorted({d[:7] for d in days_all})
                for month_ym in months:
                    print(f"    Compacting month: {month_ym}")
                    year, month = month_ym.split("-")
                    dm.compact_month(month=int(month), year=int(year), overwrite_existing=overwrite)
        if command in ['db-t', 'db-trim', 'db-staging']:
            dm = DM()
            result = dm.compact_staging_days()
            print("Staging Compaction Result:")
            for key, value in result.items():
                print(f"  {key}: {value}") 


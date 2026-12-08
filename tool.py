from logic.DataManager import DataManager as DM
from logic.DataReader import DataReader
from logic.lib_clients import test_client_schwab
from logic.lib_files import setup_dir_structure
from logic.lib_time import now_et

if __name__ == "__main__":
    print("Gills Quant Tool")
    print("Type 'help' or 'h' for a list of commands.")
    command = ""
    while command not in ["exit", "e", "quit", "q"]:
        print("\n----------------------------------------")
        command = input("Enter command: ").strip().lower()

        if command in ["help", "h"]:
            print("Available commands:")
            print("  ----------------------- Setup Commands --------------------------")
            print("  [s-d]  setup-dirs            Set up the directory structure (non-destructive).")
            print("  [s-c]  setup-collection      Create a new universe 'u00' (stocks & funds) and initialize Lakehouse folders.")
            print("  ----------------------- Test Commands ---------------------------")
            print("  [t-s] test-schwab            Test the Schwab client connection.")
            print("  ----------------------- Database Commands -----------------------")
            print("  [db-g] db-gen                Initialize universe 'u00' and Lakehouse folders for today.")
            print("  [db-b] db-backup             Backup the current database.")
            print("  [db-s] db-status             Show the status and statistics of the current database.")
            print("  [db-a] db-compact            Compact monthly Parquet archives.")
            print("  [db-t] db-staging            Compact completed staging days.")
            print(" ------------------------------------------------------------------")
            print("  [e] exit                     Exit the tool.")

        elif command in ["s-d", "setup-dirs"]:
            setup_dir_structure()
        elif command in ["s-c", "setup-collection", "db-g", "db-gen"]:
            print("This will regenerate universe 'u00' CSV files and ensure Lakehouse directories exist (non-destructive to Parquet data).")
            confirmation = input("Continue? (y/n): ").strip().lower()
            if confirmation not in ['y', 'yes']:
                print("Operation cancelled.")
                continue
            DM.create_new_db(now_et().strftime("%Y-%m-%d"))

        elif command in ['t-s', 'test-schwab']:
            test_client_schwab()

        elif command in ['db-b', 'db-backup']:
            DM.create_backup()
        elif command in ['db-s', 'db-status']:
            stats = DM.return_db_stats()
            print("Database Status:")
            for key, value in (stats or {}).items():
                print(f"  {key}: {value}")
        elif command in ['db-a', 'db-archive', 'db-compact']:
            single = input("Compact a single month or all months? (s/A): ").strip().lower() in ['s', 'single']
            if single:
                month_str = input("Enter month to compact (YYYY-MM): ").strip()
                try:
                    year, month = month_str.split("-")
                    overwrite = input("Overwrite existing monthly archive? (y/N) ").strip().lower() in ['y', 'yes']
                    DM.compact_month(month=int(month), year=int(year), overwrite_existing=overwrite)
                except Exception as e:
                    print(f"Invalid month format or error during compaction: {e}")
            else:
                overwrite = input("Overwrite existing monthly archives? (y/N) ").strip().lower() in ['y', 'yes']
                days_all = DataReader(DM.data_path).available_days()
                months = sorted({d[:7] for d in days_all})
                for month_ym in months:
                    print(f"    Compacting month: {month_ym}")
                    year, month = month_ym.split("-")
                    DM.compact_month(month=int(month), year=int(year), overwrite_existing=overwrite)
        elif command in ['db-t', 'db-trim', 'db-staging']:
            result = DM.compact_staging_days()
            print("Staging Compaction Result:")
            for key, value in result.items():
                print(f"  {key}: {value}") 


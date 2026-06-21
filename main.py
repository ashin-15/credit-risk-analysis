import argparse
import sys
from risk_analyzer.cli import (
    run_phase1_cli,
    run_phase2_cli,
    run_phase3_cli,
    run_phase4_cli,
    run_phase5_cli,
    run_phase6_cli,
    run_phase7_cli,
    run_phase8_cli,
)
from risk_analyzer.create_notebook import create_notebook

def main():
    parser = argparse.ArgumentParser(description="Credit Risk Analyzer ML Pipeline")
    parser.add_argument(
        "--phase",
        type=int,
        choices=range(1, 9),
        help="Run a specific phase (1-8) of the pipeline.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all phases of the pipeline sequentially.",
    )
    parser.add_argument(
        "--notebook",
        action="store_true",
        help="Generate the final Jupyter Notebook.",
    )

    args = parser.parse_args()

    phases = {
        1: run_phase1_cli,
        2: run_phase2_cli,
        3: run_phase3_cli,
        4: run_phase4_cli,
        5: run_phase5_cli,
        6: run_phase6_cli,
        7: run_phase7_cli,
        8: run_phase8_cli,
    }

    if args.all:
        for phase_num in range(1, 9):
            print(f"\\n--- Running Phase {phase_num} ---")
            phases[phase_num]()
        print("\\nPipeline complete.")
    elif args.phase:
        print(f"\\n--- Running Phase {args.phase} ---")
        phases[args.phase]()
    elif args.notebook:
        print("\\n--- Generating Jupyter Notebook ---")
        create_notebook()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()

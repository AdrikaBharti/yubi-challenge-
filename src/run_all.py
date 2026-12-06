
import os
import runpy
import sys

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    for title, module in [("1/3  Generating synthetic bond market", "src.data_gen"),
                          ("2/3  Evaluating calibration (10 random splits x 3 promise levels)", "src.evaluate"),
                          ("3/3  Valuing demo bonds (incl. edge cases)", "src.valuate")]:
        print(f"\n{'=' * 8} {title} {'=' * 8}")
        sys.argv = [module]
        runpy.run_module(module, run_name="__main__")
    print("\nDone. See results/metrics.csv, results/calibration.png, results/valuations.csv")
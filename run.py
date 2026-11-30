import argparse

from src.eda import main as analyze
from src.preprocessing import main as prepare
from src.modeling import main as model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run the clustering experiment.')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--tune', action='store_true', help='Tune GMM feature subsets and component counts.')
    modes.add_argument('--alternatives', action='store_true', help='Compare Ward and spectral clustering.')
    modes.add_argument('--density', action='store_true', help='Analyze previous results and test DBSCAN and Power-BGMM.')
    arguments = parser.parse_args()
    if arguments.tune:
        from src.tuning import main as tune
        tune()
    elif arguments.alternatives:
        from src.alternatives import main as alternatives
        alternatives()
    elif arguments.density:
        from src.density import main as density
        density()
    else:
        # Inspect data, prepare features and compare clustering models.
        analyze()
        prepare()
        model()

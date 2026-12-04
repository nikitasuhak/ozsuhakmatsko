from pathlib import Path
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
    modes.add_argument('--independent', action='store_true', help='Select and export the main course-project model.')
    modes.add_argument('--finalize', action='store_true', help='Reproduce the earlier GMM21 comparison and export.')
    parser.add_argument('--output', type=Path, help='New output directory for --independent or --finalize.')
    parser.add_argument('--fresh-search', action='store_true', help='Recompute the screening for --independent.')
    arguments = parser.parse_args()
    if arguments.output is not None and not (arguments.finalize or arguments.independent):
        parser.error('--output requires --independent or --finalize')
    if arguments.fresh_search and not arguments.independent:
        parser.error('--fresh-search requires --independent')
    if arguments.independent:
        from src.independent import run
        run(destination=arguments.output, fresh_search=arguments.fresh_search)
    elif arguments.finalize:
        from src.finalize import main as finalize
        analyze()
        prepare()
        finalize(destination=arguments.output)
    elif arguments.tune:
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

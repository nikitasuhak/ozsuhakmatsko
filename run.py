"""Vstupný bod pre prípravu dát, experimenty a predikcie."""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
LEGACY_COMMANDS = {
    '--tune': 'tune-gmm',
    '--alternatives': 'ward-spectral',
    '--density': 'dbscan-bgmm',
    '--independent': 'reference',
    '--finalize': 'reference-gmm',
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', title='Príkazy')
    commands.add_parser('prepare', help='Skontroluje a pripraví vstupné dáta.')
    commands.add_parser('baseline', help='Porovná K-Means, GMM a bayesovskú GMM.')
    commands.add_parser('tune-gmm', help='Vyskúša príznaky a počet skupín pre GMM.')
    commands.add_parser('ward-spectral', help='Porovná Wardovu a spektrálnu metódu.')
    commands.add_parser('dbscan-bgmm', help='Vyskúša DBSCAN a trojicu bayesovských GMM.')
    commands.add_parser('kaggle-eval', help='Porovná lokálne výsledky so zaznamenanými skóre Kaggle.')
    for name, description in [
        ('hgmm', 'Natrénuje finálnu hierarchickú GMM s výberom podľa BIC.'),
        ('hgmm-fixed', 'Zopakuje hierarchickú GMM s pevnou štruktúrou 42 → 7.'),
        ('reference', 'Vyberie referenčnú metódu na validačných dátach.'),
        ('reference-gmm', 'Zopakuje experiment s referenčnou GMM-21.'),
        ('dbscan-validation', 'Zopakuje rozšírený výber nastavení DBSCAN.'),
        ('entropy-gmm', 'Vyskúša zlučovanie komponentov podľa entropie.'),
        ('mixed', 'Vyskúša zmesi pre spojité a celočíselné príznaky.'),
    ]:
        command = commands.add_parser(name, help=description)
        command.add_argument('--output', type=Path, help='Nový výstupný adresár.')
        if name == 'reference':
            command.add_argument('--fresh-search', action='store_true', help='Prepočíta výber konfigurácií.')
    predict = commands.add_parser('predict', help='Priradí skupiny pomocou uloženého modelu.')
    predict.add_argument('--input', type=Path, required=True, help='Vstupný CSV s id a príznakmi.')
    predict.add_argument('--output', type=Path, required=True, help='Nový CSV s Id,Predicted.')
    predict.add_argument('--model', type=Path, default=ROOT / 'results/final/hierarchical_model.joblib',
                         help='Cesta k uloženému modelu. Predvolená je finálna hierarchická GMM.')
    analysis = commands.add_parser('analysis', help='Vytvorí tabuľky a obrázky pre správu.')
    analysis.add_argument('--final', type=Path, default=ROOT / 'results/final')
    analysis.add_argument('--output', type=Path, default=ROOT / 'results/runs/reports/analysis')

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in LEGACY_COMMANDS:
        argv[0] = LEGACY_COMMANDS[argv[0]]
    args = parser.parse_args(argv)
    command = args.command or 'baseline'

    if command in ('prepare', 'baseline', 'reference-gmm'):
        from src.eda_prep import main as prepare_data
        prepare_data()
    if command == 'baseline':
        from src.modeling_baseline import main as baseline
        baseline()
    elif command == 'tune-gmm':
        from src.tuning_gmm import main as tune_gmm
        tune_gmm()
    elif command == 'ward-spectral':
        from src.modeling_ward_spectral import main as ward_spectral
        ward_spectral()
    elif command == 'dbscan-bgmm':
        from src.modeling_dbscan_bgmm import main as dbscan_bgmm
        dbscan_bgmm()
    elif command == 'kaggle-eval':
        from src.kaggle_eval import main as kaggle_eval
        kaggle_eval()
    elif command == 'hgmm':
        from src.modeling_hgmm import run
        run(output=args.output)
    elif command == 'hgmm-fixed':
        from src.modeling_hgmm_fixed import main as hgmm_fixed
        hgmm_fixed(ROOT, args.output or ROOT / 'results/runs/hierarchical_baseline')
    elif command == 'reference':
        from src.modeling_reference import run
        run(destination=args.output, fresh_search=args.fresh_search)
    elif command == 'reference-gmm':
        from src.modeling_gmm21 import main as reference_gmm
        reference_gmm(destination=args.output)
    elif command == 'dbscan-validation':
        from src.modeling_dbscan_validation import run
        run(output=args.output)
    elif command == 'entropy-gmm':
        from src.modeling_entropy_gmm import run
        run(output=args.output)
    elif command == 'mixed':
        from src.modeling_mixed import main as mixed
        mixed(ROOT, args.output or ROOT / 'results/runs/new_baselines')
    elif command == 'predict':
        from src.prediction import main as predict_file
        predict_file(args.input, args.output, args.model)
    elif command == 'analysis':
        from src.report_analysis import main as report_analysis
        report_analysis(args.final, args.output)


if __name__ == '__main__':
    main()

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main(root=ROOT):
    # Read the source table.
    root = Path(root)
    data = pd.read_csv(root / 'data/data.csv')
    if data.empty or 'id' not in data:
        raise ValueError('Expected a nonempty CSV with an id column.')
    features = data.drop(columns='id')

    # Describe each feature and check data quality.
    profile = pd.DataFrame({
        'type': features.dtypes.astype(str),
        'missing': features.isna().sum(),
        'unique': features.nunique(),
    })
    numeric = features.select_dtypes(include='number')
    profile = profile.join(numeric.describe().T[['min', 'mean', 'std', '50%', 'max']])
    profile = profile.rename(columns={'50%': 'median'})
    correlations = numeric.corr().abs()
    pairs = [
        (first, second, correlations.loc[first, second])
        for position, first in enumerate(correlations.columns)
        for second in correlations.columns[position + 1:]
    ]
    strongest = pd.DataFrame(pairs, columns=['feature_1', 'feature_2', 'absolute_r'])
    strongest = strongest.sort_values('absolute_r', ascending=False).head(5)

    # Save one compact report.
    report = root / 'reports/eda.md'
    report.parent.mkdir(parents=True, exist_ok=True)
    text = (
        '# Data understanding\n\n'
        f'- Rows: {len(data)}\n'
        f'- Columns: {len(data.columns)}; features excluding id: {len(features.columns)}\n'
        f'- Missing cells: {int(data.isna().sum().sum())}\n'
        f'- Missing IDs: {int(data.id.isna().sum())}\n'
        f'- Repeated IDs: {int(data.id.duplicated().sum())}\n'
        f'- Repeated rows excluding id: {int(features.duplicated().sum())}\n'
        f'- Constant features: {features.columns[features.nunique(dropna=False) <= 1].tolist()}\n'
        '- Target labels are unavailable in this challenge.\n'
        '- Feature meanings are unspecified. This step only inspects the table.\n\n'
        '## Feature statistics\n\n```text\n'
        + profile.round(3).to_string()
        + '\n```\n\n## Five strongest absolute Pearson correlations\n\n```text\n'
        + strongest.round(3).to_string(index=False)
        + '\n```\n'
    )
    report.write_text(text, encoding='utf-8')
    print(f'EDA: {len(data)} rows. Report: {report}')


if __name__ == '__main__':
    main()

# OWASP Proto 2.0

Exploratory spatial risk modeling using NumPy and SciPy. Custom OWASP Top 10 2021-inspired labels; scores are not CVSS or exploitation probabilities. Coordinates must represent meaningful distances.

## Installation

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 main.py --doctor
python3 main.py --self-test
```

## Usage

```sh
python3 main.py --sample 1000 --dashboard
python3 main.py --input findings.csv --cross-validate --cv-mode spatial
python3 main.py --sample 250 --optimize --neighbor-grid 4 8 12 --apply-best --dashboard
python3 main.py --sample 250 --grid-output surface.csv --report-output report.json
```

Input CSV columns: x,y,risk,category. Risk must be finite and between 0 and 10. Category filtering uses exact labels. Grouped validation keeps colocated observations together; spatial validation holds out contiguous x-coordinate bands, not buffered spatial blocks. Random validation can leak spatial information. Optimized validation scores are not independent test scores. Local spread is descriptive, not calibrated uncertainty. Colocated observations are averaged before fitting. Grid CSV export streams predictions; the compatibility list-returning grid method still materializes results. Exports replace existing targets atomically. Moran's I remains descriptive and uses unscaled coordinates. No permutation significance test is implemented.

GPL-3.0-only.

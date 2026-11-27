# BIT 4131 — Statistical Computing and Reporting

All 23 assignment topics are included. The examples use explicitly synthetic teaching datasets; no actual student records were collected. Data are either embedded in code or exported to `data/`. Random simulations use seed 4131. Python and R simulations may differ because their random-number generators differ.

## Run
1. Install Python 3 and R.
2. From this folder run `python -m pip install -r requirements.txt`.
3. Open `analysis.ipynb` with Jupyter and select Run All, or run `python analysis.py` (figures may open interactively).
4. Run `Rscript analysis.R` from the same folder. Base R and stats are sufficient; plots are written to `plots/R_figures.pdf`.
5. Read `REPORT.md` or the Word report for explanations and interpretations.

## Data dictionary
- `marks.csv`: illustrative marks, one row per observation.
- `study.csv`: paired study hours and marks.
- `demand.csv`: simulated monthly demand, month index 1–39.
- `methods.csv`: illustrative teaching method and mark.
- `missing.csv`, `imputed.csv`: incomplete and mean-imputed hours/marks.
- `report_summary.csv`: descriptive summary of marks.
- Other small examples are defined inline to keep the scripts transparent.

## Verification and presentation
Python examples executed during generation; see saved notebook outputs. R was not available for execution, so run and check the R script before presentation. Do not interpret the synthetic findings as evidence about real populations. Add group members and registration numbers yourself. The project is published at https://github.com/Bulldozzer-dev/Groupwork. The executed notebook and the plots/ folder contain the statistical figures.

## Further reading
- OpenStax, Introductory Statistics: https://openstax.org/details/books/introductory-statistics-2e
- NIST/SEMATECH e-Handbook of Statistical Methods: https://www.itl.nist.gov/div898/handbook/
- SciPy statistics reference: https://docs.scipy.org/doc/scipy/reference/stats.html
- R documentation: https://stat.ethz.ch/R-manual/R-devel/library/stats/html/00Index.html
- statsmodels documentation: https://www.statsmodels.org/stable/
- scikit-learn documentation: https://scikit-learn.org/stable/
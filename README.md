# TIMES Scenario Reduction

Cost-driven scenario reduction for two-stage stochastic TIMES models, as described in
*Addressing Long-Term Uncertainty in Energy System Optimization: A cost-driven scenario reduction approach*
(Pagnier, Bakker, Seljom, Tomasgard). The code prepares the VEDA cases and the parametric scenario files from the
templates in `SuppXLS`; the TIMES runs themselves are made in VEDA. No data is included.

## Method in short

1. **Single-scenario problems.** The N scenarios are solved separately (one parametric case). This gives the
   first-stage solution of each scenario and the diagonal of the cost-opportunity matrix.
2. **Cost-opportunity matrix** `V`, where `V[i, j]` is the cost of the first-stage solution of scenario `i` in
   scenario `j` (cases with the first-stage variables fixed).
   - *Dense matrix:* N² deterministic runs.
   - *Sparse matrix:* the scenarios are grouped into M groups by complete-linkage clustering on the correlation of
     their first-stage solutions, and only the M rows of the group representatives are computed:
     N + M(N−1) runs. The budget M is the only parameter (e.g., 694 runs instead of 4096 for N = 64, M = 10).
3. **Selection of K scenarios** with a MILP (one representative per cluster, which receives the probability of its
   cluster), with one of two criteria:
   - `CSSC`: clustering discrepancy, `d_ij = |V[j, i] − V[j, j]|` (following Keutchayan et al., 2023);
   - `CSSC-R`: regret, `d_ij = V[j, i] − V[i, i]` (Werner et al., 2025). On the sparse matrix, only the M computed
     rows can be selected (K ≤ M).
4. **Reduced stochastic problem.** The K scenarios and their probabilities are written to a parametric file based
   on the template, to be run in VEDA.

Benchmarks are also available: sample average approximation (`random`), and forward selection (`forward`) and
backward reduction (`backward`) with the Kantorovich distance on the uncertainty levels.

## Requirements

- VEDA-FE with TIMES (including the stochastic extension) and GAMS.
- Python 3 with numpy, pandas, scipy, matplotlib, seaborn, scikit-learn, pyclustering, openpyxl and pyomo, and a
  MILP solver available in Pyomo (Gurobi by default; set `MILP_SOLVER` in `Main.py`).

## Setup in VEDA

1. Place the following files in the `SuppXLS` folder of the TIMES model:
   - `Scen_Par-Uncertainties_1S.xlsx`
   - `template_uncertainties_par.xlsx`

2. Modify both files to adjust:
   - uncertainties and their levels (e.g., HIGH / LOW)
   - number of scenarios
   - scenarios themselves

3. Create the following folders inside the `Exported_files` folder of the TIMES model:
   - `matrix` (objective values, attribute `ObjZ`, of all runs)
   - `diagonal` (variables of the single-scenario runs)

4. Synchronize the files in **VEDA FE**.

5. Create a **scenario group** with the files to include in the analysis.

6. Create a **property group** that includes the **Stochastic** option.

7. Create a case `scenarios_diag_1S` with the following parameters:
   - Scenario group: previously created group
   - Parametric group: `all_Uncertainties_1S`
   - Match the study in settings with the one in the code (`NAME_STUDY`)
   - Property group: the stochastic property group created earlier

---

## Running the Code

1. Set all parameters in the **SETTINGS** block at the top of `Main.py`; no other file needs to be changed:
   - VEDA setup: `NAME_STUDY`, `PATH_TIMES`, `PATH_VEDA_WORK`;
   - `UNCERTAINTIES` and their levels, in the order of the parametric template (the number of scenarios N follows);
   - `YEAR_SECOND_STAGE` and `YEAR_LAST_FIRST_STAGE`;
   - `METHODS` (`CSSC-R`, `CSSC`, ...), `LIST_K`, `SPARSE` and its budget `BUDGET_M`, `MILP_SOLVER`, `COST_SCALE`;
   - the names of the VEDA cases created in the setup (`BASENAME`, `NAME_CASE_FULL`).

2. Run `Main.py` and follow the instructions (press **Enter** after each action in VEDA):
   - run the parametric case `scenarios_diag_1S`; export the variables of the first-stage periods to
     `Exported_files/diagonal` and the objective values to `Exported_files/matrix`;
   - the code creates the cases with fixed first-stage solutions (`scenarios_diag_1S_<i>`), for all scenarios (dense
     matrix) or for the M representatives (sparse matrix); reload the run manager, run them, and export their
     objective values to `Exported_files/matrix`;
   - the code selects the scenarios and writes `SuppXLS/Scen_Par-stocha_uncertainties_<method>_<full|sparse>.xlsx`.

3. Once the final `.xlsx` is created:
   - Synchronize the files in **VEDA FE**
   - Run the newly created file with the chosen parametric options.
     - Running all options means multiple reduced SP runs with different **K** values → this can take time.

Once the matrix is computed, other methods and values of K can be selected without new TIMES runs
(`ApproximateSP.clustering_1s`). The first-stage solutions of the reduced problems can be evaluated in the full
stochastic problem with `get_full_SP_fixed_1st_stage`. Diagnostic figures (correlations of the first-stage solutions,
clusters) are saved in `figures/`.

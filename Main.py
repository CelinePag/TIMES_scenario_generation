# -*- coding: utf-8 -*-
"""
Created on Tue Mar  4 11:04:38 2025

@author: celinep
"""


# Standard library
import copy
import itertools
import json
import os
import shutil
import itertools

# Third-party
import numpy as np
np.float_ = np.float64
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, MaxNLocator

# Local/project
import WriteFile as wf
import Clustering as cl


# =====================================================================================================================
# SETTINGS: all the parameters of a study are set here; no other file needs to be changed.
# =====================================================================================================================

# --- VEDA setup ---
NAME_STUDY = "Stocha_test_demo"                            # name of the study in the VEDA case settings
PATH_TIMES = r"C:\Veda\Veda_models\Demo_models\DemoS_012"  # folder of the TIMES model
PATH_VEDA_WORK = r"C:\Veda\GAMS_WrkTIMES"                  # GAMS working folder of VEDA

# --- Uncertainties: [name, [levels]], in the order of the parametric template (Scen_Par-Uncertainties_1S.xlsx).
# The scenarios are all combinations of the levels: N = product of the numbers of levels (here 2^6 = 64).
UNCERTAINTIES = [[u, ["HIGH", "LOW"]] for u in ["WIND", "CO2TAX", "HYDROGEN", "DMD", "ELEC", "BIOMASS"]]

# --- Two-stage structure ---
YEAR_SECOND_STAGE = 2035      # first period of the second stage
YEAR_LAST_FIRST_STAGE = 2030  # last period of the first stage (its variables are fixed in the matrix runs)

# --- Scenario reduction ---
METHODS = ["CSSC-R"]  # "CSSC-R" (regret) and/or "CSSC" (clustering discrepancy); benchmarks: "forward", "backward", "random"
LIST_K = [5]          # numbers of scenarios K of the reduced stochastic problems
SPARSE = True         # True: sparse cost-opportunity matrix (M rows computed); False: dense matrix (N rows)
BUDGET_M = 10         # number M of rows computed with the sparse matrix (CSSC-R needs K <= M)
MILP_SOLVER = "gurobi"  # solver used by Pyomo for the selection MILP, e.g. "gurobi", "cplex", "highs", "cbc"
COST_SCALE = 1e-5      # factor applied to the costs read from VEDA (numerics of the MILPs; costs of ~1e9 -> ~1e4)

# --- Names of the VEDA cases and groups created during the setup (see README) ---
BASENAME = "scenarios_diag"         # the parametric case of the single-scenario problems is f"{BASENAME}_1S"
NAME_CASE_FULL = "stochastic_full"  # case and scenario group of the full stochastic problem (used as template)

# --- Files and folders (follow from the settings above) ---
FOLDER_SUBXLS = os.path.join(PATH_TIMES, "SuppXLS")
PATH_GDX = os.path.join(PATH_VEDA_WORK, NAME_STUDY)
PATH_CASES = os.path.join(PATH_TIMES, "AppData", "Cases.json")
PATH_GROUPS = os.path.join(PATH_TIMES, "AppData", "Groups.json")

PATH_UNCERTAINTIES = os.path.join(PATH_TIMES, "uncertainties.xlsx")
PATH_SCENARIOS = os.path.join(FOLDER_SUBXLS, "Scen_stocha_uncertainties.xlsx")

PATH_RESULTS = os.path.join(PATH_TIMES, "Exported_files", "matrix")      # objective values (ObjZ) of all runs
PATH_RESULTS2 = os.path.join(PATH_TIMES, "Exported_files", "matrix_2S")
PATH_FIRSTSTAGE_DIAG = os.path.join(PATH_TIMES, "Exported_files", "diagonal")  # variables of the single-scenario runs
PATH_CORR_MATRIX = os.path.join(PATH_TIMES, "Exported_files", "matrix_corr_first_stage.csv")  # computed correlations

PATH_TEMPLATE_STOCH_PAR = os.path.join(FOLDER_SUBXLS, "template_uncertainties_par.xlsx")
PATH_TEMPLATE_STOCH_PAR_2s = os.path.join(FOLDER_SUBXLS, "template_uncertainties_par-2S.xlsx")
FOLDER_FIGURES = "figures"  # diagnostic figures

N_SCENARIOS = int(np.prod([len(levels) for _, levels in UNCERTAINTIES]))
LEVELS = list(dict.fromkeys(level for _, levels in UNCERTAINTIES for level in levels))  # all level names
# =====================================================================================================================




def get_num(uncert, combi):
    for u in uncert:
        for l in u[1]:
            print(u[0],l)
            num = []
            for i,c in enumerate(combi):
                if u[0] + "_" + l in c:
                    num.append(i+1)
            print(num)

def get_combination(uncert_list):
    all_uncert = [[f"{u[0]}_{ur}" for ur in u[1]] for u in uncert_list]
    combinations = all_uncert[0]
    if len(all_uncert) > 1:
        for i in range(1, len(all_uncert)):
            combinations = list(itertools.product(combinations, all_uncert[i]))
            if i > 1:
                for i in range(len(combinations)):
                    combinations[i] = [el for el in combinations[i][0]] + [combinations[i][-1]]
    return combinations

def move_gdx(name_case_par=f"{BASENAME}_1S", n_start=1, n_fin=N_SCENARIOS):
    """
    Move files from the working directory to the model directory for use as first-stage solutions.
    Files must be made with parametric option and of the form: {name_case_par}~0004

    Parameters:
    name_case_par: Name of the case (must use parametric scenarios)
    n_start: 1st scenario to be included ({name_case_par}~n_start)
    n_fin: last scenario to be included ({name_case_par}~n_fin)

     """
    print(f"Moving gdx files {n_start} to {n_fin} from {os.path.join(PATH_GDX, name_case_par, name_case_par + '~XXXX', 'GAMSSAVE')} to {os.path.join(PATH_TIMES, 'AppData', 'GAMSSAVE', name_case_par + '~XXXX')}...",
        end='')
    for n in range(n_start, n_fin+1):
        name_s = f"{name_case_par}~{str(n).zfill(4)}"
        src_file = os.path.join(PATH_GDX, name_case_par, name_s, "GAMSSAVE", f"{name_s}.gdx")
        dst_file = os.path.join(PATH_TIMES, "AppData", "GAMSSAVE", f"{name_s}.gdx")
        shutil.copyfile(src_file, dst_file)
    print("Ok")

def create_groups_scenarios(model_group_name=NAME_CASE_FULL,
                                list_name_new_groups=None):
    """ Create new scenario groups based on a given template

    Parameters:
    model_group_name: name of the scenario group to use as template
    list_name_new_groups: list of the new groups based on the template,
    """

    # Extract from the exisiting groups the one that will be used as template
    with open(PATH_GROUPS, mode="r", encoding="utf-8") as read_file:
        groups = json.load(read_file)

    model_group = None
    for g in groups:
        if g["GroupName"] == model_group_name:
            model_group = copy.deepcopy(g)
            break

    # create new groups for each method/type of matrix combination
    nstart_id, n = 10000, 0
    for new_name in list_name_new_groups:
        name_group = f"stochastic_{new_name}" # ex: stochastic_CSSC_new_full_5
        new_group = copy.deepcopy(model_group)
        new_group["SavedGroupId"] = nstart_id + n
        n += 1
        new_group["GroupName"] = new_name
        new_group["Settings"].replace("{\"Name\": \"stocha_uncertainties\", \"Checked\": true",
                                        "{\"Name\": \"stocha_uncertainties\", \"Checked\": false")
        new_group["Settings"] = new_group["Settings"][:-1] + ", {\"Name\": \"" + f"{name_group}" + "\", \"Checked\": true, \"RowOrder\": 15, \"ShortName\": \"RS\"}]"
        groups.append(copy.deepcopy(new_group))

    # Save the new groups
    with open(PATH_GROUPS, mode="w", encoding="utf-8") as write_file:
        json.dump(groups, write_file)

def create_cases_fix_first_stage(year_last_first_stage:int,
                                  model_case_name=f"{BASENAME}_1S",
                                   model_solu_fixed_from=f"{BASENAME}_1S",
                                     n_list=None,
                                       list_methods=None, type_matrix=None, list_K=1):
    """ Copy the appropriate case and add fixed first stage solutions.
        Will create as many new parametric cases as there are cases in the parametric case model_solu_fixed_from.

    Parameters:
    year_second_stage: Year until when the variables are fixed
    model_case_name: name of the case to will be used as template
    model_solu_fixed_from: name of the case whose first solutions will be used
    n_list: list of the parametric cases from {model_solu_fixed_from} that will be used (when applicable)
    list_methods, type_matrix, list_K: reference to non-parametric case to use as first stage solution (when applicable)

    """

    print("Creating cases with fixed first stage solutions ...", end='')

    # Extract from the exisiting cases the one that will be used as template
    with open(PATH_CASES, mode="r", encoding="utf-8") as read_file:
        cases = json.load(read_file)

    idmax = max(c["CaseId"] for c in cases)

    model_case = None
    for c in cases:
        if c["Name"] == model_case_name:
            model_case = copy.deepcopy(c)
            break
    if model_case is None:
        raise ValueError

    iterator = []
    # option 1: we have the diagonal case and want to create the non-diagonal cases
    if model_case_name == model_solu_fixed_from:
        iterator = n_list
        def get_characteristics(i):
            name = f"{model_case_name}_{i}"
            description = f"scenarios with fixed variables from {i}"
            filename = f"{model_solu_fixed_from}~{str(i).zfill(4)}"
            return (name, description, filename)

    elif model_case_name is not None and model_solu_fixed_from is not None:
        iterator = n_list if n_list else list(range(1, N_SCENARIOS+1))
        def get_characteristics(i):
            name = f"{model_case_name}_fixed_{i}"
            description = f"full scenarios with fixed variables from {i}"
            filename = f"{model_solu_fixed_from}~00{i:02d}"
            return (name, description, filename)

    # option 2: we want to create cases for full_scenario with fixed first stage from various methodology (non-random)
    # ex: model_case_name = "stochastic_full"
    elif model_solu_fixed_from is None:
        iterator = [(met,mat,K) for met in list_methods for mat in type_matrix for K in list_K]
        def get_characteristics(i):
            met, mat, K = i
            name = f"{model_case_name}_fixed_{met}_{mat}_{K}"
            description = f"full scenarios with fixed variables from {met}_{mat}_{K}"
            filename = f"{met}_{mat}_{K}"
            return (name, description, filename)

    # option 3: we want to create cases for full_scenario with fixed first stage from random methodology
    # ex: model_case_name = "stochastic_full" and model_solu_fixed_from = "stochastic_random"
    elif model_solu_fixed_from == "stochastic_random":
        iterator = n_list
        def get_characteristics(i):
            name = f"{model_case_name}_fixed_random_{i}"
            description = f"full scenarios with fixed variables from random Par. {i}"
            filename = f"{model_solu_fixed_from}~{str(i).zfill(4)}"
            return (name, description, filename)
    else:
        raise ValueError

    # create the new cases by just modifying data from template case related to fixing first stage variables
    n_id = idmax + 1
    for i in iterator:
        name, description, filename = get_characteristics(i)
        new_case = copy.deepcopy(model_case)
        new_case["CaseId"] = n_id
        n_id += 1
        new_case["Name"] = name
        new_case["Description"] = description
        new_case["FixResultFileName"] = "True"
        new_case["FixResultInfo"]["WorkTimesFolderPath"] = os.path.join(PATH_TIMES, "AppData", "GAMSSAVE")
        new_case["FixResultInfo"]["IsApplyFixResult"] = True
        new_case["FixResultInfo"]["GdxElasticDermands"]["IsApplied"] = True
        new_case["FixResultInfo"]["GdxIre"]["IsApplied"] = True
        new_case["FixResultInfo"]["GdxUseSolution"]["FixYearsUpto"] = f"{year_last_first_stage}"
        new_case["FixResultInfo"]["GdxUseSolution"]["GdxSelectedFile"]["FileName"] = filename
        new_case["FixResultInfo"]["GdxUseSolution"]["GdxSelectedFile"]["FilePath"] = os.path.join(PATH_TIMES, "AppData", "GAMSSAVE", f"{filename}.gdx")
        new_case["FixResultInfo"]["GdxUseSolution"]["GdxSelectedFile"]["IsSelected"] = True
        new_case["FixResultInfo"]["GdxUseSolution"]["IsApplied"] = True
        cases.append(copy.deepcopy(new_case))

    # Save the new cases
    with open(PATH_CASES, mode="w", encoding="utf-8") as write_file:
        json.dump(cases, write_file)
    print("ok")

def create_cases_scenarios(name_case_stocha=NAME_CASE_FULL,
                           list_name_new_cases=None):
                           # list_methods=["CSSC_new"], type_matrix=["full"], K=1):
    """ Create new scenario cases based on a given template.
    /! The corresponding groups for the new cases must already exist with the same name

    Parameters:
    name_case_stocha: name of the case to use as template
    list_name_new_cases: list of the new cases based on the template,
    """

    # Extract from the exisiting cases the one that will be used as template
    with open(PATH_CASES, mode="r", encoding="utf-8") as read_file:
        cases = json.load(read_file)
    model_case = None
    for c in cases:
        if c["Name"] == name_case_stocha:
            model_case = copy.deepcopy(c)
            break

    with open(PATH_GROUPS, mode="r", encoding="utf-8") as read_file:
        groups = json.load(read_file)
    nstart_id, n = 10000, 0
    for name_case in list_name_new_cases:
        # find the appropriate group to associate with the new case
        for g in groups:
            if g["GroupName"] == name_case:
                id_group = g["SavedGroupId"]
                break
        new_case = copy.deepcopy(model_case)
        new_case["CaseId"] = nstart_id + n
        n += 1
        new_case["Name"] = name_case
        new_case["Description"] = name_case
        new_case["ScenarioGroup"] = name_case
        new_case["ScenarioGroupId"] = id_group
        cases.append(copy.deepcopy(new_case))

    with open(PATH_CASES, mode="w", encoding="utf-8") as write_file:
        json.dump(cases, write_file)

def write_parametric_xls(method="CSSC-R", type_matrix="full", cluster=None, N=N_SCENARIOS, probas=None):
    """ Create a new parametric Excel file based on the given template.
    Fill the right worksheet with data such as scenarios chosen for each k and corresponding probabilities.
    probas: optional {(method, type_matrix, K): {representative: probability}} (e.g. 1/K for SAA)"""
    origin = PATH_TEMPLATE_STOCH_PAR
    dest = os.path.join(FOLDER_SUBXLS, f"Scen_Par-stocha_uncertainties_{method}_{type_matrix}.xlsx")
    shutil.copyfile(origin, dest)

    # open the new parametric file, keep old data and formulas
    ws_s = wf.ExcelTIMES(dest, "source_scenarios", data_only=False, delete_old=False)

    # for each k of the right method/type matrix clusters, we write in the appropriate cells
    subdict = {key[2]: v for key, v in cluster.items() if key[0] == method and key[1] == type_matrix}
    subprobas = {key[2]: v for key, v in (probas or {}).items() if key[0] == method and key[1] == type_matrix and v}
    print(f"Writing in workbook {dest} and worksheet source_scenarios")
    ws_s.write_scenarios_par(subdict, N, subprobas, levels=LEVELS)
    ws_s.close()

def write_parametric2s_xls(cost_matrix):
    origin = PATH_TEMPLATE_STOCH_PAR_2s
    dest = os.path.join(FOLDER_SUBXLS, "Scen_Par-stocha_uncertainties_2S.xlsx")
    shutil.copyfile(origin, dest)
    pairs = cl.get_pairs_scenarios(cost_matrix, solver=MILP_SOLVER)
    ws_s = wf.ExcelTIMES(dest, "source_scenarios", data_only=False, delete_old=False)
    ws_s.write_scenarios_par_2s(pairs)
    ws_s.close()

def write_stochastic_xls():
    pass
    # origin = PATH_SCENARIOS
    # elif type_file == "stochastic":
    # path = f"{FOLDER_SUBXLS}\Scen_stocha_uncertainties_{method}_{type_matrix}_{self.K}.xlsx"
    # shutil.copyfile(dict_source_file[type_file], path)
    # cluster = self.cluster_full if type_matrix == "full" else self.cluster_sparse
    # sows = {j+1:len(item)/self.N for j, (key,item) in enumerate(cluster[method].items())}
    # stages = {2:f"{self.year_second_stage}"}
    # sett = wf.ExcelSettings(path, ws_name="stochastic", data_only=False)
    # sett.SOW(stages, sows)
    # sett.close()
    # ws_s = wf.ExcelScenarios(path, "source_scenarios", data_only=False, delete_old=False)
    # ws_s.write_scenarios(cluster[method].keys(), new_scenarios=True)
    # ws_s.close()


class ApproximateSP():

    def __init__(self, year_second_stage:int=YEAR_SECOND_STAGE, year_last_first_stage:int=YEAR_LAST_FIRST_STAGE,
                 uncertainties:list=UNCERTAINTIES, basename=BASENAME):
        """ All arguments default to the SETTINGS at the top of this file.
        Supposes that you have already created the following cases (see README):
            - NAME_CASE_FULL (with corresponding scenario group)
            - f"{BASENAME}_1S" (parametric case of the single-scenario problems)
        """
        self.year_second_stage = year_second_stage
        self.year_last_first_stage = year_last_first_stage
        self.uncertainties = uncertainties
        self.N = 1
        for el in uncertainties:
            self.N = self.N * len(el[1])
        print(f"{self.N} scenarios")

        self.cost_matrix = np.empty(shape=(self.N, self.N), dtype='object')
        self.diagonal = np.full(self.N, np.nan)  # exact optimal costs of the N single-scenario problems
        self.scen_to_be_calculated = list(range(1, self.N+1)) # Compute the full matrix
        self.cluster_sparse = {}  # {representative: [members]}: groups of the sparse matrix
        self.sparse_tau = None    # smallest correlation within the groups

        # budget of the sparse matrix (number M of rows computed when sparse=True), see set_sparse_target
        self.sparse_n_rows, self.sparse_reduction = BUDGET_M, None

        self.basename = basename
        self.basename_1s = f"{basename}_1S"
        self.basename_2s = f"{basename}_2S"

        self.dict_clusters = {}
        self.dict_probas = {} # {(method, type_matrix, K): {representative: probability}} when not len/N


    def set_sparse_target(self, n_rows=None, reduction=None):
        """ Choose the budget M of the sparse matrix, i.e., how many rows of the cost-opportunity matrix are
        computed when sparse=True (N + M(N-1) deterministic runs instead of N^2). Give exactly one of:
            - n_rows: the number M of rows to compute
            - reduction: percentage of the N rows to save, ex: 75 -> M = N/4
        With the regret criterion on the sparse matrix (CSSC-R), K cannot exceed M.
        """
        if (n_rows is None) == (reduction is None):
            raise ValueError("give exactly one of n_rows, reduction")
        self.sparse_n_rows, self.sparse_reduction = n_rows, reduction


    def get_approximate(self, list_methods=None, list_K=None, sparse=SPARSE, n_rows=None, reduction=None):
        """ Whole procedure (methods, K, sparse matrix and budget default to the SETTINGS); the TIMES runs are done in
        VEDA when asked (press Enter to continue). """
        if n_rows is not None or reduction is not None:
            self.set_sparse_target(n_rows=n_rows, reduction=reduction)
        self.compute_scenarios_diagonal_matrix()
        self.compute_scenarios_matrix(sparse)
        self.clustering_1s(sparse=sparse, list_methods=list_methods, list_K=list_K)


    def compute_scenarios_diagonal_matrix(self, ):
        input(f"Run the Parametric use case of TIMES with name {self.basename_1s}")
        move_gdx(name_case_par=self.basename_1s, n_start=1, n_fin=self.N)
        input(f"Export results as .csv to the {PATH_FIRSTSTAGE_DIAG} folder")


    def get_scenarios_for_sparse(self, new_file_matrix=True):
        """ Choose which rows of the cost-opportunity matrix to compute: the scenarios are grouped by complete
        linkage on the correlation of the first-stage solutions of the single-scenario problems, and only the rows of
        the group representatives are computed. The budget is set by set_sparse_target(). """
        print("Grouping the first-stage solutions of the single-scenario problems...")
        self.cluster_sparse, self.sparse_tau = cl.cluster_first_stage_solutions(
            PATH_FIRSTSTAGE_DIAG, file_matrix=PATH_CORR_MATRIX, n_rows=self.sparse_n_rows,
            reduction=self.sparse_reduction, new_file_matrix=new_file_matrix,
            year_last_first_stage=self.year_last_first_stage, folder_figures=FOLDER_FIGURES)
        self.scen_to_be_calculated = sorted(self.cluster_sparse.keys())
        print(f"Scenarios to be computed: {self.scen_to_be_calculated}")
        print(f"{len(self.scen_to_be_calculated)} deterministic instances to run instead of {self.N} "
              f"({100*(self.N-len(self.scen_to_be_calculated))/self.N:.1f} % less)")


    def compute_scenarios_matrix(self, sparse=SPARSE):
        if sparse:
            self.get_scenarios_for_sparse(new_file_matrix=True)
        create_cases_fix_first_stage(self.year_last_first_stage,
                                        model_case_name=self.basename_1s,
                                        model_solu_fixed_from=self.basename_1s,
                                        n_list = self.scen_to_be_calculated)
        input(f"reload run manager tab and run the N Parametric use cases of TIMES + put results files containing obj. fct. value in {PATH_RESULTS} folder")


    def clustering_1s(self, sparse=SPARSE, list_methods=None, list_K=None):
        """ Select the scenarios from the cost-opportunity matrix and write the parametric files
        (methods and K default to the SETTINGS). """
        list_methods = METHODS if list_methods is None else list_methods
        list_K = LIST_K if list_K is None else list_K
        if sparse and not self.cluster_sparse:
            self.get_scenarios_for_sparse(new_file_matrix=False)
        self.get_cost_matrix(PATH_RESULTS, coeff=COST_SCALE, sparse=sparse)
        self.get_clusters(list_K, list_methods, sparse)
        self.show_cluster()


        type_matrix = "sparse" if sparse else "full"
        for m in list_methods:
            write_parametric_xls(method=m, type_matrix=type_matrix, cluster=self.dict_clusters, N=self.N,
                                 probas=self.dict_probas)
        print("Done! Please Sync the files in VEDA....")
        print("Create the new case with corresponding new parametric file")


    def show_cluster(self):
        """ For each selection: optimal cost of each single-scenario problem, coloured by cluster (stars: the
        representatives), above a strip with the level of each uncertainty in each scenario. """
        os.makedirs(FOLDER_FIGURES, exist_ok=True)
        for file in os.scandir(PATH_FIRSTSTAGE_DIAG):
            if file.is_file():
                print(f"reading {file}")
                df_diag = pd.read_csv(file, sep=";", )
                break

        df_diag = df_diag[df_diag["Attribute"] == "ObjZ"][["Scenario", "Pv"]]
        df_diag["Pv"] = pd.to_numeric(df_diag["Pv"].str.replace(",", "."))
        df_diag["Scenario"] = df_diag["Scenario"].str.extract(r'(\d+)$').astype(int)
        # df_diag = df_diag[df_diag["Scenario"].str.extract(r'_(\d+)~(\d+)$').astype(int).apply(lambda x: x[0] == x[1], axis=1)]

        size = (10, 4)

        for (m, type_matrix, k), clusters in self.dict_clusters.items():
            fig = plt.figure(figsize=size)
            gs = fig.add_gridspec(2, 1, height_ratios=[4, 1.6], hspace=0.08)
            ax = fig.add_subplot(gs[0])
            ax2 = fig.add_subplot(gs[1], sharex=ax)
            colors = itertools.cycle(plt.cm.Set1.colors)
            #colors = iter(["#2B53E4EC", "#01AD99", "#c44b79", "#cd7227", "#c40808", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"])
            for repre, cluster in clusters.items():
                color = next(colors)
                sub = df_diag[df_diag["Scenario"].isin(cluster)]
                # plot all members first
                ax.scatter(
                    sub["Scenario"],
                    sub["Pv"],
                    label=f"Cluster {repre}",
                    s=60,
                    c=color,
                    alpha=0.8
                )
                # plot representative on top with special style
                rep_row = sub[sub["Scenario"] == repre]
                ax.scatter(
                    rep_row["Scenario"],
                    rep_row["Pv"],
                    s=200,
                    marker="*",
                    edgecolor="black",
                    linewidth=1.0,
                    c=color,
                    zorder=5
                )
                ax2.axvline(x=repre-0.5, color=color, linestyle="-", linewidth=1.6, alpha=0.9)
                ax2.axvline(x=repre+0.5, color=color, linestyle="-", linewidth=1.6, alpha=0.9)
            # Level of each uncertainty in each scenario (scenario s is the s-th combination of get_combination)
            names = [u[0] for u in self.uncertainties]
            combi = get_combination(self.uncertainties)
            combi = [[c] if isinstance(c, str) else list(c) for c in combi]
            S = np.arange(1, self.N + 1)
            M = np.array([[self.uncertainties[v][1].index(combi[s-1][v][len(names[v]) + 1:]) for s in S]
                          for v in range(len(names))])

            # --- TOP AXIS (scatter) ---
            ax.set_ylabel("Objective function value")
            ax.set_title(f"Clustering of scenarios (method: {m}{'-cor' if type_matrix == 'sparse' else ''}, K={k})")

            # Turn on major+minor gridlines for visibility
            ax.minorticks_on()
            ax.grid(True, which="major", linestyle="--", alpha=0.35)
            ax.grid(True, which="minor", linestyle=":",  alpha=0.25)

            # Integer ticks, reasonable spacing
            ax.xaxis.set_major_locator(MultipleLocator(4))
            ax.xaxis.set_minor_locator(MultipleLocator(1))
            ax.xaxis.set_major_formatter(lambda x, pos: f"{int(x)}")

            # Keep top x labels visible
            ax.tick_params(axis="x", which="both", labelbottom=True)

            # --- BOTTOM AXIS (heatmap strip) ---
            levels = max((u[1] for u in self.uncertainties), key=len)  # level names, ex: ["HIGH", "LOW"]
            shades = ["#e6e6e6", "#678292", "#2f4550", "#a9bcc6", "#1b2a30"]
            cmap = ListedColormap(shades[:len(levels)])
            ax2.imshow(M, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=len(levels)-1,
                       extent=[0.5, len(S)+0.5, -0.5, len(names)-0.5])
            ax2.set_yticks(range(len(names)), labels=names[::-1])
            ax2.set_xlabel("Scenario")

            # Show scenario values on bottom axis, too (don’t hide them)
            ax2.xaxis.set_major_locator(MultipleLocator(5))
            ax2.xaxis.set_minor_locator(MultipleLocator(1))
            ax2.xaxis.set_major_formatter(lambda x, pos: f"{int(x)}")
            ax2.tick_params(axis="x", which="both", labelbottom=True, labelsize=8)

            # Make grid lines draw over the image and align with top
            ax2.set_axisbelow(False)  # grid above image
            ax2.grid(True, which="major", axis="x", linestyle="--", alpha=0.35, zorder=10)
            ax2.grid(True, which="minor", axis="x", linestyle=":",  alpha=0.25, zorder=10)

            # --- Legends outside on the right ---
            ax.legend(title="Clusters", fontsize=9, loc="upper left",
                    bbox_to_anchor=(1.02, 1.0), frameon=False)

            ax2.legend(handles=[Patch(facecolor=cmap(n), label=lvl.capitalize(), edgecolor="black")
                                for n, lvl in enumerate(levels)],
                    title="Levels", loc="lower left",
                    bbox_to_anchor=(1.02, 0.0), frameon=False)
            # plt.tight_layout()
            plt.savefig(os.path.join(FOLDER_FIGURES, f'cluster_{m}_{type_matrix}_{k}.png'), bbox_inches="tight")
            # plt.show()


    def clustering_2s(self, sparse=False, list_methods=None, list_K=None):
        """ Experimental: Cluster the scenarios by first pairing them
          and then working on 2S SP as if individual scenarios
            to create cost opportunity matrix and clustering strategies"""
        if sparse and not self.cluster_sparse:
            self.get_scenarios_for_sparse(new_file_matrix=True)
        self.get_cost_matrix(PATH_RESULTS, coeff=COST_SCALE, sparse=sparse)
        # the matrix needs only diagonals elements, so need only to run the individual scenarios once

        # write_scenarios_xls(type_file="parametric-2S", cost_matrix=cost_matrix)
        pairs = cl.get_pairs_scenarios(self.cost_matrix)
        solos = cl.get_repr_distance(self.cost_matrix, list_K)
        cost_matrix_2S = self.get_cost_matrix(PATH_RESULTS2, N_new=int(self.N/2), name_base="2s", coeff=COST_SCALE, sparse=sparse)
        type_matrix = "sparse" if sparse else "full"

        cluster_2s = self.get_clusters(list_K, list_methods, sparse, matrix=cost_matrix_2S)
        cluster_final = {}
        for m in list_methods:
            for k in list_K:
                cluster_mk = {}
                solo_cluster_repr = None

                # we have at leat 1 pair to create (k >= 2)
                if k >= 2:
                    cluster_2s_mk = cluster_2s[(m, type_matrix, k)]
                    paired_scenarios = {s for key in cluster_2s_mk.keys() for s in pairs[key]}

                    # if odd k: find a solo scenario not in a pair
                    if k % 2 == 1:
                        for s_k in range(1, list_K[-1]):
                            candidate = next((s for s in solos[s_k] if s not in paired_scenarios), None)
                            if candidate is not None:
                                solo_cluster_repr = candidate
                                break

                    # build clusters from pairs
                    for _, (key, value) in enumerate(cluster_2s_mk.items()):
                        # each scenario of the selected pairs will be representative of a cluster
                        # each cluster created by a pair will have the same element of scenarios in it (same probaibilities)
                        s1, s2 = pairs[key]
                        cluster_mk[s1] = [pairs[v][0] for v in value
                            if not (k % 2 == 1 and pairs[v][0] == solo_cluster_repr)]
                        cluster_mk[s2] = [pairs[v][1] for v in value
                            if not (k % 2 == 1 and pairs[v][1] == solo_cluster_repr)]

                # We have odd k (one cluster will be made from a solo scenario, not a pair
                if k % 2 == 1:
                    if k == 1:
                        # special case: only one cluster with all scenarios
                        solo_cluster_repr = solos[1][0]
                        solo_cluster_scenarios = list(range(self.N))
                    else:
                        # odd k > 1: cluster only contains its representative
                        solo_cluster_scenarios = [solo_cluster_repr]
                    cluster_mk[solo_cluster_repr] = solo_cluster_scenarios
                cluster_final[(m, type_matrix, k)] = {key:v for key,v in cluster_mk.items()}


        for m in list_methods:
            write_parametric_xls(method=m, type_matrix=type_matrix, cluster=cluster_final)


    def get_clusters(self, list_K, list_methods, sparse, matrix=None):
        """ Select the K scenarios of the approximate problem for each method and K.
        Methods of the paper (on the dense matrix, or on the sparse one with sparse=True):
            - "CSSC": MILP with the clustering discrepancy (sum of absolute deviations)
            - "CSSC-R": MILP with the regret; on the sparse matrix, only the M computed rows can be selected
              (K <= M) and the diagonal holds the exact optimal costs of all single-scenario problems
        Benchmarks: "forward" and "backward" (Kantorovich distance on the uncertainty levels), "random" (SAA
        sample, probabilities 1/K). Other: "CSSC_keutchayan" (original clustering discrepancy), "medoid",
        "medoid_distance", "spectral". """
        cost_matrix = matrix if matrix is not None else self.cost_matrix
        return_cluster = {}
        aliases = {"CSSC_new": "CSSC", "CSSC_old": "CSSC_keutchayan"}  # former names
        dict_class = {"CSSC":cl.ClusterMIP, "CSSC-R":cl.ClusterMIP, "CSSC_keutchayan":cl.ClusterMIP,
                       "medoid_distance":cl.ClusterMedoidDistance, "medoid":cl.ClusterMedoid,
                         "random":cl.ClusterRandom, "spectral":cl.ClusterNormalizedSpectral,
                           "forward":cl.ClusterForwardSelection, "backward":cl.ClusterBackwardReduction}

        # regret on the sparse matrix: exact diagonal, only the computed rows as candidates
        regret_matrix, regret_candidates = cost_matrix, None
        if sparse and matrix is None:
            if np.isnan(self.diagonal).any():
                raise ValueError("CSSC-R on the sparse matrix needs the optimal costs of all single-scenario problems: "
                                 f"export the ObjZ of the case {self.basename_1s} into {PATH_RESULTS}")
            regret_matrix = np.array(cost_matrix, dtype=float)
            np.fill_diagonal(regret_matrix, self.diagonal)
            regret_candidates = self.scen_to_be_calculated

        combi = get_combination(self.uncertainties)
        dict_class_kwargs = {"CSSC":{"cost_matrix": cost_matrix, "criterion": "discrepancy", "solver": MILP_SOLVER},
                             "CSSC-R":{"cost_matrix": regret_matrix, "criterion": "regret",
                                       "candidates": regret_candidates, "solver": MILP_SOLVER},
                             "CSSC_keutchayan":{"cost_matrix": cost_matrix, "criterion": "discrepancy_keutchayan", "solver": MILP_SOLVER},
                                "medoid_distance":{"cost_matrix": cost_matrix}, "medoid":{"combi":combi},
                                    "random":{"N": self.N}, "spectral":{"cost_matrix": cost_matrix},
                                      "forward":{"combi": combi}, "backward":{"combi": combi}}

        dict_fct_kwargs = {"spectral":{"e":100}}

        type_matrix = "sparse" if sparse else "full"
        for m in list_methods:
            m = aliases.get(m, m)
            if m not in dict_class:
                raise ValueError(f"Unknown method '{m}'. Available: {sorted(dict_class)}")
            for k in list_K:
                cluster = dict_class[m](**dict_class_kwargs[m])
                cluster.compute_scenarios(K=k, **dict_fct_kwargs.get(m, {}))
                return_cluster[(m, type_matrix, k)] = cluster.scenarios
                if getattr(cluster, "probabilities", None):
                    self.dict_probas[(m, type_matrix, k)] = cluster.probabilities

        if matrix is None:
            for key, item in return_cluster.items():
                self.dict_clusters[key] = item
        else:
            return return_cluster


    def get_cost_matrix(self, folder_matrix, name_base="1s", coeff=1, sparse=False, N_new=None):
        """ Create the cost-opportunity matrix from the VEDA export of the objective values (ObjZ).
        The cases are named {BASENAME}_1s~NNNN (single-scenario problems, diagonal) and
        {BASENAME}_1s_I~NNNN (first stage fixed to the solution of scenario I, evaluated in scenario NNNN).
        With sparse=True, each member of a group gets the row of its representative, and the exact diagonal of all
        scenarios is kept in self.diagonal (used by CSSC-R on the sparse matrix). """

        two_stage = bool(N_new) and name_base == "2s"
        N = N_new if two_stage else self.N
        matrix = np.empty(shape=(N_new, N_new), dtype='object') if two_stage else self.cost_matrix

        print(f"Creating {'sparse' if sparse else 'full'} cost-opportunity matrix of size {N}...", end="")
        for file in os.scandir(folder_matrix):
            if file.is_file():
                print(f"reading {file}")
                df_obj = pd.read_csv(file, sep=";", )
                for _, row in df_obj.iterrows():
                    if name_base in row["Scenario"] and "-" not in row["Scenario"]:
                        j = int(row["Scenario"].split("~")[-1])-1
                        if row["Scenario"].split("~")[0].lower() == f"{self.basename}_{name_base}".lower():
                            i = j
                            if not two_stage and j < N:
                                self.diagonal[j] = float(row["Pv"].replace(",", "."))*coeff
                        else:
                            i = int(row["Scenario"].split("~")[0].split("_")[-1])-1
                        if i < N and j < N and i+1 in self.scen_to_be_calculated:
                            matrix[i,j] = float(row["Pv"].replace(",", "."))*coeff
                            if sparse:
                                for i_bis in self.cluster_sparse[i+1]:
                                    matrix[i_bis-1,j] = float(row["Pv"].replace(",", "."))*coeff

        error = False
        for i in range(N):
            for j in range(N):
                if type(matrix[i,j]) != float:

                    print(f"Error in matrix value for i={i}, j={j}: {matrix[i,j]}")
                    error =True
        if error:
            raise ValueError("Error found in cost matrix")
        print("ok")

        print(matrix)

        for j in range(N):
            #print([int(matrix[j,i]-matrix[i,i]) for j in range(N)])
            print([round(100*(matrix[i,j]-matrix[j,j])/matrix[j,j],2) if matrix[j,j] != 0 else 0 for i in range(N)])
            print()


        if (N_new and name_base=="2s"):
            return matrix
        else:
            self.cost_matrix = matrix
            return None

    def update_SP_full_file(self):
        combinations = get_combination(self.uncertainties)
        sows = {j+1:1/self.N for j in range(self.N)}
        stages = {2:self.year_second_stage}

        sett = wf.ExcelTIMES(PATH_SCENARIOS, ws_name="stochastic", data_only=False)
        sett.sow(stages, sows)
        sett.close()
        ws_s = wf.ExcelTIMES(PATH_SCENARIOS, "source_scenarios", data_only=False, delete_old=False)
        ws_s.write_scenarios(combinations, new_scenarios=False)
        ws_s.close()


def get_full_SP_fixed_1st_stage(list_methods=None, list_k=None, year_last_first_stage=YEAR_LAST_FIRST_STAGE,
                                type_matrix=None):
    """ Cases evaluating the first stage of the reduced SPs in the full SP.
    Defaults: the SETTINGS (METHODS, LIST_K, YEAR_LAST_FIRST_STAGE, sparse or full matrix).
    Use type_matrix=("none",) or similar for methods without cost matrix (forward, backward, random). """
    list_methods = METHODS if list_methods is None else list_methods
    list_k = LIST_K if list_k is None else list_k
    type_matrix = (["sparse"] if SPARSE else ["full"]) if type_matrix is None else list(type_matrix)
    names = [f"{m}_{t}_{k}" for m in list_methods for t in type_matrix for k in list_k]
    create_groups_scenarios(model_group_name=NAME_CASE_FULL, list_name_new_groups=names, )

    input("close/open run manager again")
    # create_cases_scenarios(name_case_stocha=NAME_CASE_FULL, list_name_new_cases=names)

    for name in names:
        src_file = os.path.join(PATH_GDX, name, "GAMSSAVE", f"{name}.gdx")
        dst_file = os.path.join(PATH_TIMES, "AppData", "GAMSSAVE", f"{name}.gdx")
        shutil.copyfile(src_file, dst_file)

    create_cases_fix_first_stage(year_last_first_stage=year_last_first_stage,
                                 model_case_name=NAME_CASE_FULL,
                                 model_solu_fixed_from=None,
                                list_methods=list_methods, type_matrix=type_matrix, list_K=list_k)

if __name__ == "__main__":
    # All parameters are in the SETTINGS at the top of this file.
    approxi_SP = ApproximateSP()
    approxi_SP.get_approximate()

    # Once the matrix is computed, other methods and values of K can be selected without new TIMES runs, e.g.:
    # approxi_SP.clustering_1s(list_methods=["CSSC", "CSSC-R"], list_K=[1, 2, 3, 4, 5, 10])

    # Evaluation of the first-stage solutions of the reduced problems in the full stochastic problem:
    # get_full_SP_fixed_1st_stage()

# -*- coding: utf-8 -*-
"""
Created on Thu Jan  2 20:53:16 2025

@author: celinep
"""

# Standard library
import logging
import random
import os

# Third-party libraries
import pandas as pd
import numpy as np
import seaborn as sns
from matplotlib import pyplot as plt
from numpy import savetxt, loadtxt
from pyclustering.cluster.kmedoids import kmedoids
from sklearn.cluster import SpectralClustering

# Pyomo
import pyomo.opt  # we need SolverFactory, SolverStatus, TerminationCondition
from pyomo.environ import (
    ConcreteModel,
    Var,
    Constraint,
    NonNegativeReals,
    Binary,
    minimize,
    Objective,
    maximize,
    value,
)
from pyomo.util.infeasible import log_infeasible_constraints


def get_distance_matrix(matrix):
    """ Return a distance matrix based on differences of diagonal elements of the original matrix"""
    N = len(matrix)
    distance_matrix = np.empty(shape=(N, N), dtype="object")
    for i in range(N):
        for j in range(N):
            distance_matrix[i,j] = abs(matrix[i,i]-matrix[j,j])
    return distance_matrix


def get_repr_distance(cost_matrix, list_k:list):
    """ Allow to get a basic clustering of scenarios based on kmedoids with the distance matrix.
    Parameters:
        - cost_matrix: array of cost for the scenarios
        - list_K: a list of K values for the size of the reduced SP
    Output:
        - solos: a dict associating for each K a list of representative scenarios
        """

    distance_matrix = get_distance_matrix(cost_matrix)
    solos = {k:None for k in list_k}
    # for each k, we get the k scenarios that would be chosen as medoids when clustering
    for K in list_k:
        initial_medoids = [k for k in range(K)]
        kmedoids_instance = kmedoids(distance_matrix, initial_medoids, data_type='distance_matrix')
        kmedoids_instance.process()
        medoids = kmedoids_instance.get_medoids()
        solos[K] = [m+1 for m in medoids]
    return solos


def get_pairs_scenarios(cost_matrix, solver="gurobi"):
    """ Aim to pair scenarios together such that the total distance within pairs is maximized.
    Parameters:
        - cost_matrix: array of cost for the scenarios
    Output:
        - scenarios: a dict containing the pairs of scenarios"""

    N = len(cost_matrix)
    K = int(N/2)
    scenarios = {}
    distance_matrix = get_distance_matrix(cost_matrix)

    model = ConcreteModel()
    list_n = [n for n in range(1, N+1)]
    list_nn = [(n,j) for n in range(1, N+1) for j in range(n+1, N+1)]
    list_nnk = [(n,j,k) for n in range(1, N+1) for j in range(n+1, N+1) for k in range(1, K+1)]

    # the binary variable x_ijk establishes whether or not the pair i,j is in the pair k
    model.x_nnk = Var(list_nnk, within=Binary)

    # OBJECTIVE ----------------------------------------------------------
    def obj(model):
        return sum(model.x_nnk[(i,j,k)]*distance_matrix[i-1,j-1] for (i,j,k) in list_nnk)
    model.objective_function = Objective(rule=obj, sense=maximize)

    # CONSTRAINTS --------------------------------------------------------
    def c1rule(model, k): # each cluster got 2 scenarios as a pair
        return sum(model.x_nnk[(i,j,k)] for (i,j) in list_nn) == 1
    model.C1 = Constraint(range(1, K+1), rule=c1rule)

    def c2rule(model, i): # each scenario is in exactly one pair
        list_pair_with_i = [(a,b) for (a,b) in list_nn if (a==i or b==i)]
        return sum(model.x_nnk[(a,b,k)] for (a,b) in list_pair_with_i for k in range(1,K+1)) == 1
    model.C2 = Constraint(list_n, rule=c2rule)

    # SOLVE MODEL --------------------------------------------------------
    opt = pyomo.opt.SolverFactory(solver)
    feas_tol = 10**(-2)
    if solver.startswith("gurobi"):
        opt.options['FeasibilityTol'] = feas_tol
    results = opt.solve(model, tee=True,
                            symbolic_solver_labels=False, #goes faster,but turn to true with errors!
                            keepfiles=False)
    solver_stat = results.solver.status
    termination_cond = results.solver.termination_condition

    if (solver_stat == pyomo.opt.SolverStatus.ok) and (
            termination_cond == pyomo.opt.TerminationCondition.optimal):
        print('the solution is feasible and optimal')
    else:
        log_infeasible_constraints(model)
        log_infeasible_constraints(model, log_expression=True, log_variables=True)
        logging.basicConfig(filename='example.log', encoding='utf-8', level=logging.INFO)
        raise Exception('Solver Status: ', solver_stat, 'Termination Condition:', termination_cond )
    print('Solution time: ' + str(results.solver.time))

    for k in range(1, K+1):
        for (i,j) in list_nn:
            if 1-feas_tol <= model.x_nnk[(i,j,k)].value <= 1+feas_tol:
                scenarios[k] = (i,j)
                break
    return scenarios


def correlation_first_stage(folder_results_veda, file_matrix='matrix_corr_first_stage.csv',
                            new_file_matrix=True, year_last_first_stage=2030):
    """ Pearson correlation between the first-stage solutions of the N single-scenario problems.

    folder_results_veda: folder with the VEDA export (csv, ';' separated) of the single-scenario runs, with the
        columns Scenario, Attribute, Commodity, Process, Region, Timeslice, Period (and Vintage if exported) and Pv.
        The scenario names end with ~NNNN (parametric case), NNNN being the number of the scenario.
    Only the variables (attributes VAR_*, without the marginals VAR_*M) of the periods up to year_last_first_stage
    are used, and a variable missing in one solution is zero in it.
    The matrix is saved in file_matrix, and read from it if new_file_matrix is False.
    """
    if new_file_matrix:
        for file in os.scandir(folder_results_veda):
            if file.is_file():
                print(f"reading {file}")
                df = pd.read_csv(file, sep=";", )
                break

        # VEDA does not export the scenarios in order, so sort on the ~NNNN suffix:
        # the row/column i of the matrix must be the scenario i+1.
        scenarios = sorted(df["Scenario"].unique(), key=lambda s: int(s.split("~")[-1]))
        matrix_corr = np.empty(shape=(len(scenarios), len(scenarios)), dtype='float')

        # Clean the df to keep only interesting variables
        df.drop(df[(~df.Attribute.str.contains('VAR')) | (df.Attribute.str.endswith('M'))].index, inplace=True)
        df["Pv"] = pd.to_numeric(df["Pv"].str.replace(",", "."))
        df["Period"] = pd.to_numeric(df["Period"], errors="coerce").astype("Int64")
        df = df[(df["Period"] <= year_last_first_stage) & (df["Period"].notna())]

        # Keys identifying a variable. The vintage is part of the key when it is exported,
        # otherwise several vintages of the same process would be merged many-to-many.
        keys = ["Attribute", "Commodity", "Process", "Region", "Timeslice", "Period"]
        if "Vintage" in df.columns:
            keys.append("Vintage")

        # Divide the results in dfs for each different scenarios
        dfs = [df[df["Scenario"] == s][keys + ["Pv"]].rename(columns={"Pv": f"Pv_{str(i).zfill(2)}"})
               for i, s in enumerate(scenarios)]

        # compare each scenario with one another to get correlation between them
        for i, df_i in enumerate(dfs):
            matrix_corr[i, i] = 1  # correlation of 1 in diagonal
            for j, df_j in enumerate(dfs[(i+1):], start=i+1):
                # A variable reported in only one of the two solutions is zero in the other one:
                # fill with 0, otherwise .corr() silently drops these rows.
                df_ij = pd.merge(df_i, df_j, on=keys, how='outer')[[f"Pv_{str(i).zfill(2)}",
                                                                    f"Pv_{str(j).zfill(2)}"]].fillna(0)
                corr = df_ij.corr()
                matrix_corr[i, j] = corr.at[f"Pv_{str(i).zfill(2)}", f"Pv_{str(j).zfill(2)}"]
                matrix_corr[j, i] = matrix_corr[i, j]
        savetxt(file_matrix, matrix_corr, delimiter=',')

    return loadtxt(file_matrix, delimiter=',')


def plot_correlations(matrix_corr, folder="figures"):
    """ Heatmap and distribution of the pairwise correlations between first-stage solutions, and a summary. """
    os.makedirs(folder, exist_ok=True)
    pairwise_corr = matrix_corr[np.triu_indices_from(matrix_corr, k=1)]  # unique pairs (i < j)

    plt.figure()
    sns.heatmap(matrix_corr, cmap='coolwarm', square=True)
    plt.title("Pairwise Scenario Correlation Matrix")
    plt.savefig(os.path.join(folder, 'heatmap.png'), bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Pairwise Correlation Distribution  (n={len(pairwise_corr)} pairs, "
                 f"median={np.median(pairwise_corr):.3f}, mean={np.mean(pairwise_corr):.3f})", fontsize=12)
    sns.histplot(pairwise_corr, bins=30, kde=True, ax=axes[0], color='steelblue')
    axes[0].set_ylabel("Count")
    axes[0].set_title("Histogram + KDE")
    sns.ecdfplot(pairwise_corr, ax=axes[1], color='steelblue')
    axes[1].set_ylabel("Cumulative Proportion")
    axes[1].set_title("ECDF")
    for ax in axes:
        ax.axvline(np.median(pairwise_corr), color='red', linestyle='--',
                   label=f"Median = {np.median(pairwise_corr):.3f}")
        ax.axvline(np.mean(pairwise_corr), color='orange', linestyle='--',
                   label=f"Mean   = {np.mean(pairwise_corr):.3f}")
        ax.set_xlabel("Pearson Correlation")
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, 'correlation_distribution.png'), bbox_inches="tight")
    plt.close()
    print(f"Figures heatmap.png and correlation_distribution.png saved in {folder}/")

    print(f"\nPairwise correlation summary ({len(pairwise_corr)} pairs):")
    print(f"  Min    : {pairwise_corr.min():.4f}")
    print(f"  Max    : {pairwise_corr.max():.4f}")
    print(f"  Mean   : {pairwise_corr.mean():.4f}")
    print(f"  Median : {np.median(pairwise_corr):.4f}\n")


def complete_linkage_groups(matrix_corr, M):
    """ Group the scenarios into M groups by complete-linkage hierarchical clustering, with the correlation of their
    first-stage solutions as similarity (distance sqrt(2 (1 - rho))). Every pair of scenarios of a group then has a
    correlation of at least tau, the smallest correlation within the groups.
    Representative of a group: the member with the highest average correlation with the members of its group.
    Returns ({representative: [members]}, tau), with scenarios numbered from 1.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    matrix_corr = np.asarray(matrix_corr, dtype=float)
    distance = np.sqrt(np.clip(2 * (1 - matrix_corr), 0, None))
    np.fill_diagonal(distance, 0)
    labels = fcluster(linkage(squareform(distance, checks=False), "complete"), M, "maxclust")
    if len(set(labels)) != M:
        raise ValueError(f"complete linkage gave {len(set(labels))} groups instead of {M}")
    groups, tau = {}, 1.0
    for lab in sorted(set(labels), key=lambda l: int(np.flatnonzero(labels == l)[0])):
        members = [int(i) for i in np.flatnonzero(labels == lab)]
        means = [matrix_corr[i, members].mean() for i in members]
        representative = members[int(np.argmax(means))]
        groups[representative + 1] = [m + 1 for m in members]
        tau = min(tau, float(matrix_corr[np.ix_(members, members)].min()))
    return groups, tau


def cluster_first_stage_solutions(folder_results_veda, file_matrix='matrix_corr_first_stage.csv',
                                  n_rows=None, reduction=None, new_file_matrix=True,
                                  year_last_first_stage=2030, plot=True, folder_figures="figures"):
    """ Choose the rows of the cost-opportunity matrix to compute for the sparse matrix (Section 4.3 of the paper).

    The budget M is the number of rows that can be afforded: give either n_rows = M, or reduction, the percentage of
    the N rows to save (M = round(N (1 - reduction/100))).
    The scenarios are grouped by complete linkage on the correlation of their first-stage solutions
    (correlation_first_stage); only the rows of the M representatives are computed, and the other members of a group
    use the row of their representative.
    Returns ({representative: [members]}, tau), tau being the smallest correlation within the groups.
    """
    matrix_corr = correlation_first_stage(folder_results_veda, file_matrix=file_matrix,
                                          new_file_matrix=new_file_matrix,
                                          year_last_first_stage=year_last_first_stage)
    if plot:
        plot_correlations(matrix_corr, folder=folder_figures)

    N = len(matrix_corr)
    if (n_rows is None) == (reduction is None):
        raise ValueError("give exactly one of n_rows (the budget M) or reduction")
    if reduction is not None:
        if not 0 <= reduction < 100:
            raise ValueError("reduction is a percentage of rows saved, in [0, 100[")
        n_rows = round(N * (1 - reduction/100))
        print(f"asking for {reduction}% less rows -> {n_rows} rows out of {N}")
    M = int(min(max(n_rows, 1), N))

    groups, tau = complete_linkage_groups(matrix_corr, M)
    print(f"{M} groups (complete linkage), smallest correlation within the groups: tau = {tau:.4f}")
    return groups, tau


class ClusterNormalizedSpectral():
    """ Class based on spectral clustering """

    def __init__(self, cost_matrix):
        self.cost_matrix = cost_matrix
        self.N = len(cost_matrix)
        self.scenarios = {} # ex: {1:[1,2,3], 4:[4]} for K=2 and N=4


    def compute_scenarios(self, K, e=None, M=None):
        """ """
        list_n = [n for n in range(1, self.N+1)]
        list_nn = [(n,j) for n in range(1, self.N+1) for j in range(1, self.N+1)]
        distance_matrix = np.empty(shape=(self.N, self.N), dtype="object")
        for i in list_n:
            for j in list_n:
                d = (self.cost_matrix[i-1,j-1] + self.cost_matrix[j-1,i-1]) - (self.cost_matrix[i-1,i-1] + self.cost_matrix[j-1,j-1])
                if d/(self.cost_matrix[i-1,j-1] + self.cost_matrix[j-1,i-1]) < -0.05:
                    print(i, j, d, d/(self.cost_matrix[i-1,j-1] + self.cost_matrix[j-1,i-1]))
                    raise ValueError
                elif d < 0:
                    d = 0
                distance_matrix[i-1,j-1] = d # >= 0

        # compute edge set E:
        E = []
            # either E = {(s,t): d(s,t) < e} for small parsameter e (e-neighbourhood graph)
        if e is not None:
            for i,j in list_nn:
                if  distance_matrix[i-1,j-1] < e:
                    E.append([i,j])
            # or E = {(s,t) in SxS: s~t}  where s~t iif s->t and t->s and s->t if d(s,t) one of the M smallest elements of {d(s,u):u!=s} (M-nearest neighbour grap)
        elif M is not None:
            res = {}
            for i in list_n:
                res[i] = list(np.argsort([distance_matrix[i-1,j-1] for j in list_n])[:M+1])
                res[i] = [a-1 for a in res[i]]
                if i in res[i]:
                    res[i] = [a for a in res[i] if a != i]
                else:
                    res[i] = res[i][:-1]
                for j in range(1, i):
                    if j in res[i] and i in res[j]:
                        E.append([i,j])
                        E.append([j,i])
        else:
            raise ValueError

        # compute affinity matrix : A such that A_si,sj = 1 if (si,sj) in E, 0 otherwise
        A = np.empty(shape=(self.N, self.N), dtype="float")
        for i,j in list_nn:
            A[i-1,j-1] = 1 if [i,j] in E else 0
        W = np.empty(shape=(self.N, self.N), dtype="float")
        for i,j in list_nn:
            W[i-1,j-1] = distance_matrix[i-1,j-1] if [i,j] in E else 0.00001

        clustering = SpectralClustering(n_clusters=K, affinity="precomputed").fit(W)
        clusters = {i:[] for i in range(K)}
        for i,l in enumerate(clustering.labels_):
            clusters[l].append(i+1)

        #get best representative of each cluster
        for _, item in clusters.items():
            means = [np.mean([W[i-1,j-1] for j in item]) for i in item]
            max_index = np.array(means).argmax()
            self.scenarios[item[max_index]] = item


class ClusterMedoid():
    """ """

    def __init__(self, combi):
        self.scenarios = {} # ex: {1:[1,2,3], 4:[4]} for K=2 and N=4
        self.combi = combi

    def compute_scenarios(self, K):
        samples = list(self.combi)

        for k, sample in enumerate(samples):
            for j, _ in enumerate(sample):
                if "high" in sample[k][j]:
                    sample[k][j] = 2
                elif "med" in sample[k][j]:
                    sample[k][j] = 1
                elif "low" in sample[k][j]:
                    sample[k][j] = 0

        # set random initial medoids
        initial_medoids = list(range(K))
        # create instance of K-Medoids algorithm
        kmedoids_instance = kmedoids(samples, initial_medoids)
        # run cluster analysis and obtain results
        kmedoids_instance.process()
        clusters = kmedoids_instance.get_clusters()
        medoids = kmedoids_instance.get_medoids()
        # show allocated clusters
        for m in medoids:
            for c in clusters:
                if m in c:
                    self.scenarios[m+1] = [i+1 for i in c]
                    break


class ClusterRandom():
    """ Sampling for Sample Average Approximation (SAA).
    K scenarios are drawn uniformly without replacement and each receives probability 1/K. """

    def __init__(self, N, seed=None):
        self.N = N
        self.rng = random.Random(seed)
        self.scenarios = {} # ex: {1:[1,2,3], 4:[4]} for K=2 and N=4
        self.probabilities = None # {representative: probability}, overrides len(cluster)/N

    def compute_scenarios(self, K):
        """ Draw K scenarios; the others are spread evenly over them (only used for plots),
        the probabilities are 1/K as in standard SAA. """
        list_repr = self.rng.sample(list(range(1, self.N+1)), K)
        self.scenarios = {r:[r] for r in list_repr}
        others = [n for n in range(1, self.N+1) if n not in list_repr]
        self.rng.shuffle(others)
        for idx, n in enumerate(others):
            self.scenarios[list_repr[idx % K]].append(n)
        self.probabilities = {r: 1/K for r in list_repr}


def scenario_level_vectors(combi):
    """ Encode the scenarios (output of Main.get_combination) as vectors in [0,1]:
    HIGH -> 0, MID/MED -> 0.5, LOW -> 1, one column per uncertainty. """
    code = {"HIGH": 0.0, "MID": 0.5, "MED": 0.5, "MEDIUM": 0.5, "LOW": 1.0}
    rows = []
    for scen in combi:
        scen = [scen] if isinstance(scen, str) else list(scen)
        rows.append([code[s.rsplit("_", 1)[-1].upper()] for s in scen])
    return np.array(rows, dtype=float)


class _ClusterKantorovich():
    """ Common part of forward selection and backward reduction (Heitsch & Romisch, 2003)
    with the Kantorovich distance and the optimal redistribution of Dupacova et al. (2003):
    each deleted scenario is assigned to its closest kept scenario.
    Distances: Euclidean between the normalized uncertainty levels.
    Ties (frequent in a full factorial tree, where all scenarios are equally central) are broken by the
    position of the scenarios in `order` (a permutation of 1..N); default: by index. A random `order`
    amounts to applying the method to a random numbering of the scenarios. """

    def __init__(self, combi, probabilities=None, order=None):
        Z = scenario_level_vectors(combi)
        self.N = len(Z)
        self.distance = np.sqrt(((Z[:, None, :] - Z[None, :, :])**2).sum(axis=2))
        self.p = np.full(self.N, 1/self.N) if probabilities is None else np.asarray(probabilities, float)
        self.rank = np.arange(self.N)  # rank[i]: tie-breaking priority of scenario i (0-based), lowest first
        if order is not None:
            self.rank[np.asarray(order, int) - 1] = np.arange(self.N)
        self.scenarios = {}
        self.n_ties = [] # number of equally good candidates at each step, for reporting

    def kantorovich(self, kept):
        """ Distance between the original distribution and the one reduced to 'kept' (0-based). """
        kept = list(kept)
        deleted = [i for i in range(self.N) if i not in kept]
        if not deleted:
            return 0.0
        return float((self.p[deleted] * self.distance[np.ix_(deleted, kept)].min(axis=1)).sum())

    def _best(self, candidates, values):
        values = np.asarray(values)
        best = values.min()
        ties = [c for c, v in zip(candidates, values) if np.isclose(v, best, rtol=1e-12, atol=1e-12)]
        self.n_ties.append(len(ties))
        return min(ties, key=lambda c: self.rank[c])

    def _set_clusters(self, kept):
        kept = sorted(kept)
        self.scenarios = {k+1: [] for k in kept}
        for i in range(self.N):
            d = self.distance[i, kept]
            closest = [k for k, v in zip(kept, d) if np.isclose(v, d.min(), rtol=1e-12, atol=1e-12)]
            j = min(closest, key=lambda c: self.rank[c]) # same tie-breaking as the selection
            self.scenarios[j+1].append(i+1)


class ClusterForwardSelection(_ClusterKantorovich):
    """ Fast forward selection: add one scenario at a time, the one that reduces the
    Kantorovich distance the most. """

    def compute_scenarios(self, K):
        kept, self.n_ties = [], []
        for _ in range(K):
            cands = [u for u in range(self.N) if u not in kept]
            kept.append(self._best(cands, [self.kantorovich(kept + [u]) if kept else
                                           float((self.p * self.distance[:, u]).sum()) for u in cands]))
        self._set_clusters(kept)


class ClusterBackwardReduction(_ClusterKantorovich):
    """ Backward reduction: start from all scenarios and delete one at a time, the one whose
    deletion increases the Kantorovich distance the least. """

    def compute_scenarios(self, K):
        kept, self.n_ties = list(range(self.N)), []
        while len(kept) > K:
            remove = self._best(kept, [self.kantorovich([k for k in kept if k != l]) for l in kept])
            kept.remove(remove)
        self._set_clusters(kept)


class ClusterMedoidDistance():
    """ Class based on Hewitt 2022"""

    def __init__(self, cost_matrix):
        self.cost_matrix = cost_matrix
        self.N = len(cost_matrix)
        self.distance_matrix = np.empty(shape=(self.N, self.N), dtype="object")
        self.scenarios = {} # ex: {1:[1,2,3], 4:[4]} for K=2 and N=4


    def compute_scenarios(self, K):
        """ Use kmedoids based on distance matrix computed from cost opportunity matrix"""
        list_n = list(range(1, self.N+1))
        for i in list_n:
            for j in list_n:
                d = (self.cost_matrix[i-1,j-1] + self.cost_matrix[j-1,i-1]) - (self.cost_matrix[i-1,i-1] + self.cost_matrix[j-1,j-1])
                if d/(self.cost_matrix[i-1,j-1] + self.cost_matrix[j-1,i-1]) < -0.05:
                    print(i, j, d, d/(self.cost_matrix[i-1,j-1] + self.cost_matrix[j-1,i-1]))
                    raise ValueError
                elif d < 0:
                    d = 0
                self.distance_matrix[i-1,j-1] = d # >= 0

        initial_medoids = [k for k in range(K)]
        kmedoids_instance = kmedoids(self.distance_matrix, initial_medoids, data_type='distance_matrix')
        kmedoids_instance.process()
        clusters = kmedoids_instance.get_clusters()
        medoids = kmedoids_instance.get_medoids()
        for m in medoids:
            for c in clusters:
                if m in c:
                    self.scenarios[m+1] = [i+1 for i in c]
                    break


class ClusterMIP():
    """ Selection of the K scenarios of the approximate problem with the MILP of Keutchayan et al. (2023)
    (Section 4.4 of the paper). u_j = 1 if scenario j is a representative, z_ij = 1 if scenario i belongs to the
    cluster of representative j:

        min  sum_i sum_j p_i d_ij z_ij
        s.t. sum_j z_ij = 1,  z_ij <= u_j,  z_jj = u_j,  sum_j u_j = K,  u, z binary.

    cost_matrix: the cost-opportunity matrix V, V[i, j] = cost of the first-stage solution of scenario i in
        scenario j (scenario i is row i-1 and column i-1).
    criterion:
        - "discrepancy" (CSSC): d_ij = |V[j, i] - V[j, j]|, the cost of the representative's first-stage solution in
          scenario i compared with its cost in the representative's own scenario (sum of the absolute deviations,
          an upper bound on the clustering discrepancy of Keutchayan et al., 2023);
        - "regret" (CSSC-R): d_ij = V[j, i] - V[i, i], the additional cost in scenario i of the first-stage solution
          of the representative instead of the optimal one of scenario i (Werner et al., 2025);
        - "discrepancy_keutchayan": the original clustering discrepancy of Keutchayan et al. (2023), in which the
          deviations of the members of a cluster are summed before taking the absolute value.
    candidates: scenarios (numbered from 1) that may be representatives (default: all). On the sparse matrix with
        the regret (CSSC-R-cor), only the scenarios whose rows are computed are candidates, and the diagonal of the
        matrix holds the exact optimal costs of all scenarios.
    probabilities: of the N scenarios (default: equiprobable).
    Ties: objective values within tol_rel x mean |V| are equal. Among the optimal sets of representatives, the one with
        the lowest scenario numbers is selected (second MILP), and a scenario with the same smallest d_ij for several
        representatives is assigned to the one with the lowest number.
    After compute_scenarios(K): scenarios = {representative: [members]},
        probabilities = {representative: total probability of its cluster}.
    """

    CRITERIA = ("discrepancy", "regret", "discrepancy_keutchayan")

    def __init__(self, cost_matrix, coeff_matrix=1, criterion="discrepancy", candidates=None, probabilities=None,
                 solver="gurobi", tol_rel=1e-8):
        self.cost_matrix = np.asarray(np.dot(coeff_matrix, np.asarray(cost_matrix, dtype=float)), dtype=float)
        self.N = len(self.cost_matrix)
        self.criterion = criterion
        self.candidates = list(range(1, self.N+1)) if candidates is None else sorted(int(c) for c in candidates)
        self.p = np.full(self.N, 1/self.N) if probabilities is None else np.asarray(probabilities, dtype=float)
        self.solver = solver
        self.tol = tol_rel * float(np.abs(self.cost_matrix).mean())
        self.scenarios = {}  # ex: {1:[1,2,3], 4:[4]} for K=2 and N=4
        self.probabilities = {}
        self.model = None

    def compute_scenarios(self, K, new=None, feas_tol=None):
        """ new: former option, kept for compatibility (True: "discrepancy", False: "discrepancy_keutchayan").
        feas_tol: no longer used. """
        if new is not None:
            self.criterion = "discrepancy" if new else "discrepancy_keutchayan"
        if self.criterion not in self.CRITERIA:
            raise ValueError(f"unknown criterion '{self.criterion}', available: {self.CRITERIA}")
        if not 1 <= K <= len(self.candidates):
            raise ValueError(f"K = {K} but only {len(self.candidates)} candidate representatives")
        self.construct_model(K)
        self.solve_model()

    def coefficients(self):
        """ d[i-1, j-1] = d_ij, how poorly scenario i is represented by scenario j. """
        V = self.cost_matrix
        diag = np.diag(V)
        if self.criterion == "regret":
            return V.T - diag[:, None]       # V[j, i] - V[i, i]
        return np.abs(V.T - diag[None, :])   # |V[j, i] - V[j, j]|

    def construct_model(self, K):
        """ Build the pyomo model of the MILP. """
        V, d, p = self.cost_matrix, self.coefficients(), self.p
        I, J = list(range(1, self.N+1)), self.candidates
        IJ = [(i, j) for i in I for j in J]

        m = ConcreteModel()
        m.u = Var(J, within=Binary)   # u_j = 1 if scenario j is a representative
        m.z = Var(IJ, within=Binary)  # z_ij = 1 if scenario i is in the cluster of representative j
        m.assign = Constraint(I, rule=lambda m, i: sum(m.z[i, j] for j in J) == 1)
        m.open = Constraint(IJ, rule=lambda m, i, j: m.z[i, j] <= m.u[j])
        m.own = Constraint(J, rule=lambda m, j: m.z[j, j] == m.u[j])
        m.card = Constraint(expr=sum(m.u[j] for j in J) == K)

        if self.criterion == "discrepancy_keutchayan":
            m.t = Var(J, within=NonNegativeReals)  # absolute value of the summed deviations of cluster j
            dev = lambda i, j: p[i-1] * (V[j-1, i-1] - V[j-1, j-1])
            m.t_pos = Constraint(J, rule=lambda m, j: m.t[j] >= sum(dev(i, j) * m.z[i, j] for i in I))
            m.t_neg = Constraint(J, rule=lambda m, j: m.t[j] >= -sum(dev(i, j) * m.z[i, j] for i in I))
            self.expr = sum(m.t[j] for j in J)
        else:
            self.expr = sum(p[i-1] * d[i-1, j-1] * m.z[i, j] for (i, j) in IJ)
        m.objective_function = Objective(expr=self.expr, sense=minimize)
        self.model = m

    def _solve(self):
        opt = pyomo.opt.SolverFactory(self.solver)
        if self.solver.startswith("gurobi"):
            opt.options["MIPGap"] = 0
            opt.options["MIPGapAbs"] = self.tol / 10
        results = opt.solve(self.model, tee=False, symbolic_solver_labels=False, keepfiles=False)
        solver_stat = results.solver.status
        termination_cond = results.solver.termination_condition
        if not ((solver_stat == pyomo.opt.SolverStatus.ok) and
                (termination_cond == pyomo.opt.TerminationCondition.optimal)):
            log_infeasible_constraints(self.model)
            log_infeasible_constraints(self.model, log_expression=True, log_variables=True)
            logging.basicConfig(filename='example.log', encoding='utf-8', level=logging.INFO)
            raise Exception('Solver Status: ', solver_stat, 'Termination Condition: ', termination_cond)
        return results

    def solve_model(self):
        """ Solve the MILP, then select the optimal set with the lowest scenario numbers, and form the clusters. """
        m = self.model
        results = self._solve()
        best = value(m.objective_function)
        # second pass: among the sets of representatives within tol of the optimum, the lowest scenario numbers
        m.objective_function.deactivate()
        m.near = Constraint(expr=self.expr <= best + self.tol)
        m.lowest = Objective(expr=sum(j * m.u[j] for j in self.candidates), sense=minimize)
        self._solve()
        representatives = sorted(j for j in self.candidates if value(m.u[j]) > 0.5)
        print(f"{self.criterion}: objective {best:.6g}, representatives {representatives} "
              f"(solution time {results.solver.time})")
        self.set_clusters(representatives)

    def set_clusters(self, representatives):
        """ Each scenario joins the representative with the smallest d_ij (ties: the lowest number); each
        representative is in its own cluster. With "discrepancy_keutchayan", the assignment of the MILP is used. """
        self.scenarios = {r: [] for r in representatives}
        if self.criterion == "discrepancy_keutchayan":
            for i in range(1, self.N+1):
                j = next(r for r in representatives if value(self.model.z[i, r]) > 0.5)
                self.scenarios[j].append(i)
        else:
            d = self.coefficients()
            for i in range(1, self.N+1):
                if i in self.scenarios:
                    self.scenarios[i].append(i)
                    continue
                row = d[i-1, [r-1 for r in representatives]]
                j = representatives[int(np.flatnonzero(row <= row.min() + self.tol)[0])]
                self.scenarios[j].append(i)
        self.probabilities = {r: float(sum(self.p[i-1] for i in members)) for r, members in self.scenarios.items()}

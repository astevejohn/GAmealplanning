import random
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DEFAULTS: Dict = {
    
    "catalog_path": "data/gameals_catalogue.csv",

    "plan_days": 7,
    "meals_per_day": 3,

    # daily targets (soft constraints)
    "daily_kcal_target": 2000.0,
    "daily_protein_min": 50.0,   # g
    "daily_fibre_min": 25.0,     # g
    "daily_salt_max": 5.0,       # g

    # weekly caps (soft constraints)
    "weekly_budget_gbp": 40.0,
    "weekly_co2e_max_kg": 10.0,

    # variety
    "max_repeat_per_week": 2,

    # penalty weighs 
    "w_daily": 1.2,
    "w_budget": 1.0,
    "w_co2e": 1.0,
    "w_variety": 1.0,

    # GA hyper parameters
    "seed": 42,
    "pop_size": 100,
    "generations": 120,
    "tournament_k": 4,
    "crossover_rate": 0.90,
    "mutation_rate": 0.15,
    "elite_count": 4,

}


#Helpers
def load_catalog(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = ["meal_id","meal_name","grams_total","kcal","protein_g","fat_g","carbs_g",
              "fibre_g","sugar_g","salt_g","price_gbp","co2e_kg"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Catalog missing columns: {missing}")
    df = df.drop_duplicates(subset=["meal_id"]).reset_index(drop=True)

    for c in ["kcal","protein_g","fat_g","carbs_g","fibre_g","sugar_g","salt_g","price_gbp","co2e_kg"]:
        col = pd.to_numeric(df[c], errors="coerce") #coerce prevent pandas from crashing and forces weird values to NaN
        med = col.median(skipna=True) #c
        df[c] = col.fillna(med).replace([np.inf, -np.inf], med) #replaced missing with median and infinity values with median 
    return df


def split_by_day(geno: np.ndarray, meals_df: pd.DataFrame, plan_days: int, meals_per_day: int) -> List[pd.DataFrame]:
    days = []
    for d in range(plan_days):
        idxs = geno[d*meals_per_day:(d+1)*meals_per_day] #for day 1 it is (0*3):(1*3) so idx 1 will be first 3 genos [2,6,4]
        sub = meals_df.iloc[idxs].copy() #iloc to get rows from the catalogue (integer locationing)
        sub["slot"] = np.arange(1, meals_per_day+1) #+1 bcs last index is not counted; arange generates [1,2,3,4,....]
        sub["day"] = d + 1
        days.append(sub) #days is a list with dataframes for each day
    return days


def evaluate_plan(geno: np.ndarray, meals_df: pd.DataFrame, P: Dict) -> Tuple[float, Dict]:
    days = split_by_day(geno, meals_df, P["plan_days"], P["meals_per_day"]) #days is a list with dataframes for each day
    # daily penalties 
    daily_penalty = 0.0
    daily_rows = []
    for d, sub in enumerate(days, start=1): #start is 0 by default so had to put in 1 for days starting from 1
        kcal  = float(sub["kcal"].sum())
        prot  = float(sub["protein_g"].sum())
        fibre = float(sub["fibre_g"].sum())
        salt  = float(sub["salt_g"].sum())

        p_kcal    = ((kcal - P["daily_kcal_target"]) / 400.0) ** 2 #penalty for exceeding and below
        p_protein = max(0.0, (P["daily_protein_min"] - prot) / 20.0) ** 2 #penlaty for being low
        p_fibre   = max(0.0, (P["daily_fibre_min"]   - fibre) / 10.0) ** 2 #penalty for being low
        p_salt    = max(0.0, (salt - P["daily_salt_max"]) / 2.0) ** 2 #penalty for exceeding
        

        p_day = p_kcal + p_protein + p_fibre + p_salt
        daily_penalty += p_day
        daily_rows.append({
            "day": d, "kcal": kcal, "protein": prot, "fibre": fibre, "salt": salt,
            "p_kcal": p_kcal, "p_protein": p_protein, "p_fibre": p_fibre, "p_salt": p_salt,
            "p_day": p_day
        })

    # weekly totals
    all_rows = pd.concat(days, ignore_index=True) # combining list of dataframes (days) into one big DataFrame for week meal
    price_total = float(all_rows["price_gbp"].sum())
    co2e_total  = float(all_rows["co2e_kg"].sum())
    kcal_total  = float(all_rows["kcal"].sum())
    protein_total = float(all_rows["protein_g"].sum())
    fibre_total   = float(all_rows["fibre_g"].sum())
    salt_total=float(all_rows["salt_g"].sum())
    
    p_kcal_week = sum(row["p_kcal"] for row in daily_rows)


    p_budget = max(0.0, (price_total - P["weekly_budget_gbp"]) / 5.0) ** 2 #penalty for exceeding limit
    p_co2e   = max(0.0, (co2e_total  - P["weekly_co2e_max_kg"]) / 5.0) ** 2 #penalty for exceeding limit

    # variety penalty
    counts = all_rows["meal_id"].value_counts() #counts = index : values , 5 : 4 (mealid 5 is shown 4 times) - it is a Pandas series
    over = counts[counts > P["max_repeat_per_week"]] - P["max_repeat_per_week"] # panadas series with excess counts
    #if counts = index : values , 5 : 4 (mealid 5 is shown 4 times) , over only shows exceeding [5 : 2 ]
    p_variety = float((over.to_numpy(dtype=float)**2).sum()) if not over.empty else 0.0 

    # final fitness
    fitness = (
        P["w_daily"]   * daily_penalty +
        P["w_budget"]  * p_budget +
        P["w_co2e"]    * p_co2e +
        P["w_variety"] * p_variety
    )

    
    distinct_meals = int(counts.shape[0]) #.shape[0] for rows with unique meals
    max_repeats = int(counts.max()) if not counts.empty else 0 #count.max gives the maximum value in an index for counts
    #so 5:4 , 4: 8 will have max repeated of 8

    return fitness, {
        "daily": pd.DataFrame(daily_rows),
        "price_total": price_total,
        "co2e_total":  co2e_total,
        "kcal_total":  kcal_total,
        "protein_total": protein_total,
        "fibre_total":  fibre_total,
        "p_budget": p_budget,
        "p_co2e": p_co2e,
        "p_variety": p_variety,
        "fitness": fitness,
        "p_kcal_week": p_kcal_week,
        "distinct_meals": distinct_meals,
        "max_repeats": max_repeats,
        "salt_total":salt_total
    }

# GA fucntions 
def random_genotype(n_items: int, length: int) -> np.ndarray: #returns numpy array
    return np.random.randint(0, n_items, size=length, dtype=int)

def tournament_selection(pop, fits, k: int) -> np.ndarray:  #parent selection is done here
    idxs = np.random.choice(len(pop), size=k, replace=False)
    best = min(idxs, key=lambda i: fits[i]) #lambda here so that indexes is not compared but their corresponding fitness 
    return pop[best].copy() #the parent is the index of best 

def one_point_crossover(a: np.ndarray, b: np.ndarray, rate: float) -> Tuple[np.ndarray, np.ndarray]: # a and b are parent geno
    if np.random.rand() > rate: 
        return a.copy(), b.copy()
    point = np.random.randint(1, len(a))
    return np.concatenate([a[:point], b[point:]]), np.concatenate([b[:point], a[point:]])#front of a + back of b , front of b + back of a

def mutate(g: np.ndarray, rate: float, n_items: int) -> np.ndarray:
    for i in range(len(g)):
        if np.random.rand() < rate:
            g[i] = np.random.randint(0, n_items) #if satisified replace i with a new meal fom the n_items
    return g

def repair_variety(g: np.ndarray, max_repeat: int, n_items: int) -> np.ndarray:
    #Replace overflow repeats beyond the cap with other items when possible (mostly like a greedy system)
    vals, counts = np.unique(g, return_counts=True) #gives unique meal ID with their apperance counts
    over = {v: c for v, c in zip(vals, counts) if c > max_repeat}
    if not over:
        return g
    for v, c in over.items(): # for each offending meal and its repeat count
        pos = np.where(g == v)[0] #indices where there are offenders, boolean check 
        for idx in pos[max_repeat:]:  # keep first max_repeat instances and loop from first offender
            for _ in range(20):
                cand = np.random.randint(0, n_items)
                if (g == cand).sum() < max_repeat: #counting how many trues to see if it is less than max repeat if g=[5,5,4,2,3,....]; cand = 3 ; g ==cand will give [ F,F,F,F,T,] so T is 1<2 so can be used as replacement
                    g[idx] = cand
                    break
    return g


def make_brief_plots(plan_df: pd.DataFrame) -> None:
    # Cost vs CO2e
    plt.figure()
    plt.scatter(plan_df["price_gbp"], plan_df["co2e_kg"])
    plt.xlabel("Per-meal cost (£)")
    plt.ylabel("Per-meal CO₂e (kg)")
    plt.title("Cost vs CO₂e (final plan)")
    plt.tight_layout(); plt.savefig("plot_cost_vs_co2e.png"); plt.close()

    # Protein vs CO2e
    plt.figure()
    plt.scatter(plan_df["protein_g"], plan_df["co2e_kg"])
    plt.xlabel("Protein per meal (g)")
    plt.ylabel("Per-meal CO₂e (kg)")
    plt.title("Protein vs CO₂e (final plan)")
    plt.tight_layout(); plt.savefig("plot_protein_vs_co2e.png"); plt.close()

    # Kcal vs Price
    plt.figure()
    plt.scatter(plan_df["kcal"], plan_df["price_gbp"])
    plt.xlabel("Energy per meal (kcal)")
    plt.ylabel("Per-meal cost (£)")
    plt.title("Kcal vs Price (final plan)")
    plt.tight_layout(); plt.savefig("plot_kcal_vs_price.png"); plt.close()


# Main GA
def run_ga(overrides: Dict = None, verbose: bool = True) -> Dict:
    P = {**DEFAULTS, **(overrides or {})}
    np.random.seed(P["seed"])
    random.seed(P["seed"])

    meals = load_catalog(P["catalog_path"])
    n_items = len(meals)
    length = P["plan_days"] * P["meals_per_day"]

    pop = [random_genotype(n_items, length) for _ in range(P["pop_size"])] #creates 100 genotype lists where each is one meal plan 
    fits, diags = [], []
    for i, g in enumerate(pop):
        g = repair_variety(g, P["max_repeat_per_week"], n_items)
        pop[i] = g
        f, d = evaluate_plan(g, meals, P)
        fits.append(f); diags.append(d)

    best_i = int(np.argmin(fits)) #argmin gives index of lowest fitness
    best_g, best_fit, best_diag = pop[best_i].copy(), float(fits[best_i]), diags[best_i]


    history = [(0, best_fit, best_diag["price_total"], best_diag["co2e_total"])] #for convergence

    # evolve
    for gen in range(1, P["generations"] + 1):
        new_pop = []
        # elitism
        elite_idxs = np.argsort(fits)[:P["elite_count"]] #ascending order indices of best fitness scores
        for ei in elite_idxs:
            new_pop.append(pop[ei].copy())
        # offspring
        while len(new_pop) < P["pop_size"]:
            p1 = tournament_selection(pop, fits, P["tournament_k"])
            p2 = tournament_selection(pop, fits, P["tournament_k"])
            c1, c2 = one_point_crossover(p1, p2, P["crossover_rate"])
            c1 = repair_variety(mutate(c1, P["mutation_rate"], n_items), P["max_repeat_per_week"], n_items)
            c2 = repair_variety(mutate(c2, P["mutation_rate"], n_items), P["max_repeat_per_week"], n_items)
            new_pop.extend([c1, c2])
        pop = new_pop[:P["pop_size"]]

        # re-evaluate
        fits, diags = [], []
        for g in pop:
            f, d = evaluate_plan(g, meals, P)
            fits.append(f); diags.append(d)

        gi = int(np.argmin(fits)) #argmin gets the index of the elowest fitness value
        if fits[gi] < best_fit: #if this is smaller than prev calculated one
            best_g, best_fit, best_diag = pop[gi].copy(), float(fits[gi]), diags[gi]

        history.append((gen, best_fit, best_diag["price_total"], best_diag["co2e_total"])) #list of tuples

        if verbose and (gen % 25 == 0 or gen == P["generations"]):
            print(
                f"Gen {gen:3d}  best={best_fit:.3f}  "
                f"£/wk={best_diag['price_total']:.2f}  "
                f"CO2e/wk={best_diag['co2e_total']:.2f}  "  
                f"distinct={best_diag['distinct_meals']}  "
                f"max_rep={best_diag['max_repeats']}"
            )

    # build final plan
    days = split_by_day(best_g, meals, P["plan_days"], P["meals_per_day"])
    plan = pd.concat(days, ignore_index=True)[
        ["day","slot","meal_id","meal_name","protein_source","kcal","protein_g","fibre_g","salt_g","price_gbp","co2e_kg"]
    ].sort_values(["day","slot"]).reset_index(drop=True) #grouped by day , ordered by slot

    hist_df = pd.DataFrame(history, columns=["generation","best_fitness","weekly_cost","weekly_co2e"])

    return {"plan": plan, "summary": best_diag, "params": P, "history": hist_df, "catalog": meals}


if __name__ == "__main__":

    result = run_ga(verbose=True) #True to make printing after every 25 gens
    
    plan = result["plan"]
    summary = result["summary"]
    history = result["history"]
    print(plan["protein_source"].value_counts())

    # Save CSV
    plan.to_csv("ga_weekly_plan.csv", index=False)
    summary["daily"].to_csv("ga_weekly_daily_summary.csv", index=False)
    history.to_csv("ga_convergence.csv", index=False)

    # convergence plotting
    plt.figure()
    plt.plot(history["generation"], history["best_fitness"])
    plt.xlabel("Generation"); plt.ylabel("Best fitness (lower is better)")
    plt.title("GA convergence")
    plt.tight_layout()
    plt.savefig("ga_convergence.png")
    plt.close()

    make_brief_plots(plan)
    print("Saved: plot_cost_vs_co2e.png, plot_protein_vs_co2e.png, plot_kcal_vs_price.png")
    print("\nSaved:")
    print(" - ga_weekly_plan.csv")
    print(" - ga_weekly_daily_summary.csv")
    print(" - ga_convergence.csv")
    print(" - ga_convergence.png")
    print(" - plan_cost_vs_co2e.png")
    print(f"Weekly £: {summary['price_total']:.2f} | CO2e kg: {summary['co2e_total']:.2f} | Fitness: {summary['fitness']:.3f} | Protein g: {summary['protein_total']/7:.1f} | Fibre g: {summary['fibre_total']/7:.1f} | Kcal: {summary['kcal_total']/7:.0f} | salt g: {summary['salt_total']/7:.1f} | Kcal penalty (week): {summary['p_kcal_week']:.3f} | CO2e penalty: {summary['p_co2e']:.3f}")
    print(f"Distinct meals: {summary['distinct_meals']} | Max repeats: {summary['max_repeats']}")


"""
Hybrid Quantum Computing for Sustainable Food Demand Prediction & Optimization
Demo implementation for the 1M1B Quantum Computing Virtual Internship.

What it does:
1. Creates a small illustrative cafeteria dataset (replace with real anonymized data).
2. Trains a Random Forest regressor to predict servings.
3. Builds a binary optimization model with discrete preparation choices.
4. Converts constraints to QUBO and solves using QAOA on a local Qiskit simulator.

This is a prototype. Synthetic data and demo results are NOT evidence of real-world
food-waste reduction. Validate with actual cafeteria data before making impact claims.
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


def make_demo_data(seed: int = 7, rows: int = 240) -> pd.DataFrame:
    """Create reproducible sample data; replace this function with CSV loading."""
    rng = np.random.default_rng(seed)
    items = ["Rice", "Vegetable Curry", "Chapati"]
    records = []
    for day in range(rows):
        weekday = day % 7
        is_event = int(rng.random() < 0.12)
        attendance = rng.integers(80, 251)
        for item_id, item in enumerate(items):
            base_rate = [0.82, 0.58, 0.67][item_id]
            weekend_factor = 0.90 if weekday >= 5 else 1.0
            event_factor = 1.12 if is_event else 1.0
            demand = attendance * base_rate * weekend_factor * event_factor
            demand += rng.normal(0, 7)
            records.append({
                "day_index": day,
                "weekday": weekday,
                "is_event": is_event,
                "attendance": attendance,
                "item": item,
                "item_id": item_id,
                "demand": max(0, round(demand))
            })
    return pd.DataFrame(records)


def train_demand_model(df: pd.DataFrame):
    """Train a simple baseline model and return predictions for demo menu items."""
    features = ["weekday", "is_event", "attendance", "item_id"]
    X = df[features]
    y = df["demand"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=150, random_state=42, min_samples_leaf=2
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))

    # Example next-day prediction scenario. Edit these values for your cafeteria.
    next_day = pd.DataFrame({
        "weekday": [1, 1, 1],
        "is_event": [0, 0, 0],
        "attendance": [180, 180, 180],
        "item_id": [0, 1, 2]
    })
    demand = model.predict(next_day)
    return model, demand, mae, rmse


def run_qaoa_optimization(demands):
    """
    Choose one preparation level per menu item.
    QUBO variables are one-hot choices for each food item and quantity option.
    The equality constraint (choose exactly one option per item) is converted
    into a QUBO penalty by QuadraticProgramToQubo.
    """
    try:
        from qiskit.primitives import StatevectorSampler
        from qiskit_algorithms import QAOA
        from qiskit_algorithms.optimizers import COBYLA
        from qiskit_optimization import QuadraticProgram
        from qiskit_optimization.algorithms import MinimumEigenOptimizer
        from qiskit_optimization.converters import QuadraticProgramToQubo
    except ImportError as exc:
        raise RuntimeError(
            "Qiskit packages are missing. Install requirements.txt and retry."
        ) from exc

    item_names = ["Rice", "Vegetable Curry", "Chapati"]
    # Discrete serving choices around predicted demand.
    levels = {}
    for name, d in zip(item_names, demands):
        center = int(round(float(d) / 10) * 10)
        levels[name] = sorted(set([
            max(0, center - 20), max(0, center - 10),
            max(0, center), center + 10, center + 20
        ]))

    # Cost model in arbitrary demo units:
    # leftover penalty > shortage penalty; prep cost is a small linear term.
    leftover_penalty = 1.0
    shortage_penalty = 2.5
    preparation_cost = 0.03

    qp = QuadraticProgram("cafeteria_food_preparation")
    variable_map = {}
    for item in item_names:
        for j, quantity in enumerate(levels[item]):
            var = f"{item.lower().replace(' ', '_')}_{j}"
            qp.binary_var(name=var)
            variable_map[(item, j)] = (var, quantity)

    objective = {}
    linear = {}
    for item, d in zip(item_names, demands):
        for j, quantity in enumerate(levels[item]):
            var, _ = variable_map[(item, j)]
            leftover = max(quantity - float(d), 0)
            shortage = max(float(d) - quantity, 0)
            cost = (
                leftover_penalty * leftover
                + shortage_penalty * shortage
                + preparation_cost * quantity
            )
            linear[var] = float(cost)

    # Add a small interaction term to discourage choosing high quantities
    # simultaneously across all menu items (shared kitchen capacity proxy).
    quadratic = {}
    for i, item_a in enumerate(item_names):
        for item_b in item_names[i + 1:]:
            for ja in range(len(levels[item_a])):
                for jb in range(len(levels[item_b])):
                    va = variable_map[(item_a, ja)][0]
                    vb = variable_map[(item_b, jb)][0]
                    qa = variable_map[(item_a, ja)][1]
                    qb = variable_map[(item_b, jb)][1]
                    if qa + qb > 300:
                        quadratic[(va, vb)] = 2.0

    qp.minimize(linear=linear, quadratic=quadratic)

    for item in item_names:
        names = [variable_map[(item, j)][0] for j in range(len(levels[item]))]
        qp.linear_constraint(
            linear={name: 1 for name in names},
            sense="==",
            rhs=1,
            name=f"choose_one_{item.lower().replace(' ', '_')}"
        )

    qubo = QuadraticProgramToQubo(penalty=1000).convert(qp)

    sampler = StatevectorSampler(default_shots=2048, seed=42)
    qaoa = QAOA(
        sampler=sampler,
        optimizer=COBYLA(maxiter=100),
        reps=1
    )
    optimizer = MinimumEigenOptimizer(qaoa)
    result = optimizer.solve(qubo)

    # Decode the original one-hot decision variables.
    x = result.x
    recommendations = {}
    for item in item_names:
        chosen = None
        for j in range(len(levels[item])):
            var, quantity = variable_map[(item, j)]
            idx = list(qp.variables_index.keys()).index(var)
            if x[idx] > 0.5:
                chosen = quantity
                break
        recommendations[item] = chosen
    return recommendations, result, levels


def main():
    print("\n=== Hybrid Quantum Cafeteria Food Demand Demo ===")
    df = make_demo_data()
    _, demands, mae, rmse = train_demand_model(df)

    print(f"Sample dataset rows: {len(df)}")
    print(f"Demand model validation MAE:  {mae:.2f} servings")
    print(f"Demand model validation RMSE: {rmse:.2f} servings")

    item_names = ["Rice", "Vegetable Curry", "Chapati"]
    print("\nPredicted demand (illustrative scenario):")
    for name, demand in zip(item_names, demands):
        print(f"  {name:20s}: {demand:.1f} servings")

    try:
        recommendations, result, _ = run_qaoa_optimization(demands)
        print("\nQAOA preparation recommendations:")
        for item, quantity in recommendations.items():
            print(f"  {item:20s}: {quantity} servings")
        print(f"\nOptimization status: {result.status}")
        print(f"QUBO objective value: {result.fval:.2f}")
        print("\nNote: QAOA simulator output is a prototype result, not a measured")
        print("real-world reduction in food waste. Compare against a classical")
        print("baseline and validate using real cafeteria data.")
    except Exception as exc:
        print("\nQAOA step could not run:", exc)
        print("Check the pinned Qiskit versions in requirements.txt.")
        sys.exit(1)


if __name__ == "__main__":
    main()

import csv
import os
import random


def write_csv(path: str, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["region", "category", "subcat", "amount"])
        w.writerows(rows)


def generate_all(out_dir: str = "data", seed: int = 42):
    rng = random.Random(seed)

    # Scenario A: Small Group Count (O <= M) -> 5,000 rows, 40 distinct composite groups
    rows_a = []
    for _ in range(5000):
        r = f"REG_{rng.randint(1, 4):02d}"
        c = f"CAT_{rng.randint(1, 5):02d}"
        s = f"SUB_{rng.randint(1, 2):02d}"
        val = round(rng.uniform(1.0, 500.0), 2)
        rows_a.append((r, c, s, val))
    write_csv(os.path.join(out_dir, "scenario_a_small_groups.csv"), rows_a)

    # Scenario B: Skewed Data / Underestimated Cardinality -> 6,000 rows, ~450 groups, heavy hot keys
    rows_b = []
    hot_keys = [("REG_01", "CAT_01", f"SUB_{i:03d}") for i in range(5)]
    cold_keys = [
        (f"REG_{rng.randint(1, 6):02d}", f"CAT_{rng.randint(1, 15):02d}", f"SUB_{i:03d}")
        for i in range(445)
    ]
    for _ in range(6000):
        if rng.random() < 0.65:
            k = rng.choice(hot_keys)
        else:
            k = rng.choice(cold_keys)
        val = round(rng.uniform(1.0, 500.0), 2)
        rows_b.append((k[0], k[1], k[2], val))
    write_csv(os.path.join(out_dir, "scenario_b_skew_underest.csv"), rows_b)

    # Scenario C: Overestimated Cardinality -> 5,000 rows, 100 distinct groups (optimizer guesses 10,000)
    rows_c = []
    keys_c = [
        (f"REG_{(i % 5) + 1:02d}", f"CAT_{(i % 10) + 1:02d}", f"SUB_{i:03d}")
        for i in range(100)
    ]
    for _ in range(5000):
        k = rng.choice(keys_c)
        val = round(rng.uniform(1.0, 500.0), 2)
        rows_c.append((k[0], k[1], k[2], val))
    write_csv(os.path.join(out_dir, "scenario_c_overest.csv"), rows_c)

    print(f"Generated 3 scenario CSV files in '{out_dir}/'.")


if __name__ == "__main__":
    generate_all()

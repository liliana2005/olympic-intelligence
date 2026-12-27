import pandas as pd
from pathlib import Path
import ast

DATA_DIR = Path("data/raw")

files = [
    "athletes.csv",
    "coaches.csv",
    "teams.csv",
    "medals.csv",
    "medals_total.csv",
    "medallists.csv",
    "events.csv",
    "schedules.csv",
    "venues.csv",
]

for filename in files:
    path = DATA_DIR / filename

    if path.exists():
        df = pd.read_csv(path)

        print("\n" + "=" * 50)
        print(f"FILE: {filename}")
        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print(df.head(3).to_string(index=False))
    else:
        print(f"\nNOT FOUND: {filename}")

 #Charger les profils des athlÃ¨tes
athletes = pd.read_csv(DATA_DIR / "athletes.csv")

# 1. Valeurs manquantes
print("\n========== MISSING VALUES ==========")
print(
    athletes.isnull()
    .sum()
    .sort_values(ascending=False)
    .head(15)
)

# 2. Valeurs nulles ou invalides
print("\n========== ZERO VALUES ==========")
print("Height = 0:", (athletes["height"] == 0).sum())
print("Weight = 0:", (athletes["weight"] == 0).sum())

# 3. Nombre de disciplines
print("\n========== SPORTS ==========")
print("Number of unique disciplines:",
      athletes["disciplines"].nunique())

print(athletes["disciplines"].value_counts().head(15))

# 4. Calcul de l'Ã¢ge au dÃ©but des JO de Paris 2024
athletes["birth_date"] = pd.to_datetime(
    athletes["birth_date"], errors="coerce"
)

reference_date = pd.Timestamp("2024-07-26")

athletes["age"] = (
    (reference_date - athletes["birth_date"]).dt.days / 365.25
)

print("\n========== AGE ==========")
print(athletes["age"].describe())

# 5. AperÃ§u des donnÃ©es utiles au ML
print("\n========== ML FEATURES ==========")
print(
    athletes[
        ["name", "gender", "height", "weight", "age", "disciplines"]
    ].head(10).to_string(index=False)
)



# Convertir disciplines en liste Python
def parse_discipline(value):
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list) and len(parsed) > 0:
            return parsed[0]
        return None
    except (ValueError, SyntaxError, TypeError):
        return None

athletes["sport"] = athletes["disciplines"].apply(parse_discipline)

print("\n========== TARGET QUALITY ==========")
print("Missing sport labels:", athletes["sport"].isna().sum())
print("Number of sports:", athletes["sport"].nunique())

print("\nAthletes per sport:")
print(athletes["sport"].value_counts())

print("\n========== GENDER ==========")
print(athletes["gender"].value_counts(dropna=False))

print("\n========== AGE VALIDITY ==========")
print("Missing ages:", athletes["age"].isna().sum())
print("Under 14:", (athletes["age"] < 14).sum())
print("Over 50:", (athletes["age"] > 50).sum())

print("\n========== FUNCTION ==========")
print(athletes["function"].value_counts(dropna=False))

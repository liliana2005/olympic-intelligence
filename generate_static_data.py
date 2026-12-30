import json
from pathlib import Path

from src.analytics.overview import (
    get_medal_statistics,
    get_athlete_statistics,
)
import importlib
get_global_medal_data = importlib.import_module("src.analytics.global").get_global_medal_data
from src.analytics.athletes import get_athlete_analytics
from src.analytics.schedule import get_schedule_data


BASE = Path("data/static")
OVERVIEW = BASE / "overview"
ANALYTICS = BASE / "analytics"

OVERVIEW.mkdir(parents=True, exist_ok=True)
ANALYTICS.mkdir(parents=True, exist_ok=True)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False, default=str)


def save_csv(data, path):
    data.to_csv(path, index=False)


print("Generating static dashboard data...")

# 1. OVERVIEW
medal_stats, top_countries = get_medal_statistics()
athlete_stats = get_athlete_statistics()

save_json(medal_stats, OVERVIEW / "medal_stats.json")
save_json(athlete_stats, OVERVIEW / "athlete_stats.json")
save_csv(top_countries, OVERVIEW / "top_countries.csv")

# 2. ATHLETE ANALYTICS
gender, disciplines, age, height = get_athlete_analytics()

save_csv(gender, OVERVIEW / "gender.csv")
save_csv(disciplines, ANALYTICS / "disciplines.csv")
save_csv(age, ANALYTICS / "age.csv")
save_csv(height, ANALYTICS / "height.csv")

# 3. GLOBAL ANALYTICS
global_medals = get_global_medal_data()
save_csv(global_medals, ANALYTICS / "global_medals.csv")

# 4. SCHEDULE ANALYTICS
(
    schedule_stats,
    schedule_disciplines,
    schedule_dates,
    venues,
) = get_schedule_data()

save_json(schedule_stats, ANALYTICS / "schedule_stats.json")
save_csv(schedule_disciplines, ANALYTICS / "schedule_disciplines.csv")
save_csv(schedule_dates, ANALYTICS / "schedule_dates.csv")
save_csv(venues, ANALYTICS / "venues.csv")

print("\nAll static data generated successfully!")

print("\nGenerated files:")
for folder in [OVERVIEW, ANALYTICS]:
    for file in sorted(folder.iterdir()):
        if file.is_file():
            print(f"  {file} ({file.stat().st_size:,} bytes)")


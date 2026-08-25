# Generated from 07-1city2distance_intra_city_equity_analysis.ipynb

import os
import sys
import gzip
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from shapely.geometry import Point
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests
from IPython.display import display

# Same project library used in the original notebook
sys.path.append("../../lib")
import transform

# Project paths: kept consistent with the original notebook
GRID_DIR = Path("../../data_greenspace/grid")
OPTIMIZE_DIR = Path("../../data_greenspace/optimize_knee")
OUTPUT_DIR = Path("../../data_greenspace/analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 0 is the unconstrained benchmark in the existing result files
SCENARIOS = [0, 1000, 5000, 10000]
ZONE_ORDER = ["Central", "Intermediate", "Peripheral"]
N_NORMALIZED_RINGS = 100
POPULATION_COL = "sum"

city_center_raw = {
    "beijing": [116.407394, 39.904202],
    "shanghai": [121.473667, 31.230525],
    "chongqing": [106.550483, 29.563707],
    "tianjin": [117.201509, 39.085318],
    "changsha": [112.938882, 28.228304],
    "shenyang": [123.464675, 41.677576],
    "chengdu": [104.066301, 30.572961],
    "wuhan": [114.304569, 30.593354],
    "qingdao": [120.382665, 36.066938],
    "jinan": [117.120128, 36.652069],
    "hangzhou": [120.210792, 30.246026],
    "xian": [108.939645, 34.343207],
    "nanjing": [118.796624, 32.059344],
    "zhengzhou": [113.625351, 34.746303],
    "dalian": [121.614786, 38.913962],
    "lanzhou": [103.834228, 36.060798],
    "guangzhou": [113.264499, 23.130061],
    "shenzhen": [114.057939, 22.543527],
    "kunming": [102.833669, 24.881490],
    "haerbin": [126.535050, 45.802981],
}


def build_city_centers(city_center_dict):
    """Convert the original GCJ-02 centers to WGS84, then project to EPSG:3857."""
    rows = []
    for city, (lon, lat) in city_center_dict.items():
        lon_wgs, lat_wgs = transform.gcj02_to_wgs84(lon, lat)
        rows.append((city, lon_wgs, lat_wgs))

    centers = gpd.GeoDataFrame(
        rows,
        columns=["city", "lon", "lat"],
        geometry=gpd.points_from_xy(
            [row[1] for row in rows],
            [row[2] for row in rows],
        ),
        crs="EPSG:4326",
    )
    return centers.to_crs("EPSG:3857").set_index("city")


city_centers = build_city_centers(city_center_raw)
city_centers.head()

def load_city_grid(city):
    """Load the base grid and accessibility attributes used in the original notebook."""
    grid_path = GRID_DIR / f"{city}_grid.gzip"
    acc_path = GRID_DIR / f"{city}_acc_park_updated.gzip"

    with gzip.open(grid_path, "rb") as file:
        grid = pickle.load(file)
    with gzip.open(acc_path, "rb") as file:
        acc = pickle.load(file)

    if "index" in grid.columns:
        grid = grid.set_index("index")
    if grid.crs is None:
        grid = grid.set_crs("EPSG:4326")

    # Align attributes by index rather than relying on row order.
    for column in ["park", "vacant_ID", "urban_area"]:
        if column in acc.columns:
            grid[column] = acc[column].reindex(grid.index)

    if "urban_area" not in grid.columns:
        raise KeyError(f"{city}: 'urban_area' is missing.")
    if POPULATION_COL not in grid.columns:
        raise KeyError(f"{city}: population column '{POPULATION_COL}' is missing.")

    grid = grid.loc[grid["urban_area"].eq(1)].copy()
    grid = grid.to_crs("EPSG:3857")
    grid[POPULATION_COL] = pd.to_numeric(
        grid[POPULATION_COL], errors="coerce"
    ).fillna(0.0)
    return grid


def find_scenario_file(city, scenario):
    """Use the same '_{scenario}_' filename convention as the original notebook."""
    matches = [
        path
        for path in OPTIMIZE_DIR.iterdir()
        if city in path.name and f"_{scenario}_" in path.name
    ]

    if not matches:
        raise FileNotFoundError(
            f"No optimization result found for city={city}, scenario={scenario}"
        )

    if len(matches) > 1:
        matches = sorted(
            matches,
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        print(
            f"Warning: multiple files found for {city}, {scenario}; "
            f"using {matches[0].name}"
        )

    return matches[0]


def load_facility_result(city, scenario, target_index):
    path = find_scenario_file(city, scenario)
    with gzip.open(path, "rb") as file:
        result = pickle.load(file)

    if "facility" not in result.columns:
        raise KeyError(f"{path.name}: 'facility' is missing.")

    return result["facility"].reindex(target_index)


def maximum_center_to_extent_distance(urban_geometry, center_point):
    """
    Derive the city-specific radius for the normalized concentric-ring model.

    The urban grid extent is dissolved, converted to its convex hull, and the
    maximum Euclidean distance from the city center to the hull boundary is used.
    """
    hull = urban_geometry.unary_union.convex_hull

    if hull.is_empty:
        raise ValueError("Urban geometry is empty.")

    if hull.geom_type == "Polygon":
        coordinates = list(hull.exterior.coords)
    elif hull.geom_type == "LineString":
        coordinates = list(hull.coords)
    elif hull.geom_type == "Point":
        coordinates = [(hull.x, hull.y)]
    else:
        raise ValueError(f"Unsupported hull geometry: {hull.geom_type}")

    return max(
        center_point.distance(Point(x_coordinate, y_coordinate))
        for x_coordinate, y_coordinate in coordinates
    )


def assign_normalized_radial_zones(
    grid,
    center_point,
    number_of_rings=N_NORMALIZED_RINGS,
):
    """
    Apply the normalized concentric-ring logic adapted from Taubenböck et al. (2020).

    Ring 1 is closest to the center; ring 100 is closest to the outer urban extent.
    The 100 rings are aggregated into:
      1–33   Central
      34–66  Intermediate
      67–100 Peripheral
    """
    result = grid.copy()
    centroids = result.geometry.centroid
    result["distance_m"] = centroids.distance(center_point)

    radius_m = maximum_center_to_extent_distance(
        result.geometry,
        center_point,
    )
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("Invalid city radius.")

    result["relative_distance"] = (
        result["distance_m"] / radius_m
    ).clip(0, 1)

    # Map relative distance [0, 1] to ring IDs 1–100.
    result["normalized_ring"] = np.minimum(
        np.floor(
            result["relative_distance"] * number_of_rings
        ).astype(int) + 1,
        number_of_rings,
    )

    result["zone"] = pd.cut(
        result["normalized_ring"],
        bins=[0, 33, 66, number_of_rings],
        labels=ZONE_ORDER,
        include_lowest=True,
        ordered=True,
    )

    result.attrs["city_radius_m"] = radius_m
    return result


def baseline_served_mask(park_series):
    """
    Baseline rule used in the original notebook:
    a grid is served when 'park' contains a positive value.
    """
    numeric = pd.to_numeric(park_series, errors="coerce")
    return numeric.fillna(0).gt(0)


def facility_served_mask(facility_series):
    """
    The current optimization files use non-null facility assignments as coverage.

    Change this function to:
        pd.to_numeric(facility_series, errors="coerce").fillna(0).gt(0)
    only when 'facility' is stored as an explicit 0/1 indicator.
    """
    return facility_series.notna()


def weighted_coverage(served_mask, population):
    population = pd.to_numeric(
        population,
        errors="coerce",
    ).fillna(0.0)

    denominator = population.sum()
    if denominator <= 0:
        return np.nan

    return population.loc[served_mask].sum() / denominator

def analyze_city_scenario(city, scenario):
    grid = load_city_grid(city)
    center = city_centers.loc[city, "geometry"]
    grid = assign_normalized_radial_zones(grid, center)

    grid["facility"] = load_facility_result(
        city,
        scenario,
        grid.index,
    )
    grid["baseline_served"] = baseline_served_mask(grid["park"])
    grid["facility_served"] = facility_served_mask(grid["facility"])
    grid["scenario_served"] = (
        grid["baseline_served"] | grid["facility_served"]
    )

    # Accessibility is population-weighted; zero-population cells do not affect it.
    populated = grid.loc[grid[POPULATION_COL] > 0].copy()

    rows = []
    for zone in ZONE_ORDER:
        group = populated.loc[populated["zone"].eq(zone)]
        if group.empty:
            continue

        baseline = weighted_coverage(
            group["baseline_served"],
            group[POPULATION_COL],
        )
        scenario_coverage = weighted_coverage(
            group["scenario_served"],
            group[POPULATION_COL],
        )

        rows.append(
            {
                "city": city,
                "scenario": scenario,
                "zone": zone,
                "n_grids": len(group),
                "population": group[POPULATION_COL].sum(),
                "baseline_coverage": baseline,
                "scenario_coverage": scenario_coverage,
                "accessibility_gain": scenario_coverage - baseline,
                "city_radius_km": grid.attrs["city_radius_m"] / 1000,
            }
        )

    return pd.DataFrame(rows)


def run_all_cities(cities=None, scenarios=SCENARIOS):
    if cities is None:
        cities = list(city_center_raw)

    outputs = []
    errors = []

    for city in cities:
        for scenario in scenarios:
            try:
                outputs.append(
                    analyze_city_scenario(city, scenario)
                )
            except Exception as error:
                errors.append(
                    {
                        "city": city,
                        "scenario": scenario,
                        "error": str(error),
                    }
                )

    results = (
        pd.concat(outputs, ignore_index=True)
        if outputs
        else pd.DataFrame()
    )
    errors = pd.DataFrame(errors)
    return results, errors


zone_results, analysis_errors = run_all_cities()

zone_results["baseline_coverage_pct"] = (
    zone_results["baseline_coverage"] * 100
)
zone_results["scenario_coverage_pct"] = (
    zone_results["scenario_coverage"] * 100
)
zone_results["accessibility_gain_pp"] = (
    zone_results["accessibility_gain"] * 100
)

zone_results.to_csv(
    OUTPUT_DIR / "intra_city_zone_accessibility.csv",
    index=False,
)
analysis_errors.to_csv(
    OUTPUT_DIR / "intra_city_zone_errors.csv",
    index=False,
)

display(zone_results.head())
display(analysis_errors.head())

def build_constraint_penalties(
    results,
    unconstrained_scenario=0,
):
    benchmark = (
        results.loc[
            results["scenario"].eq(unconstrained_scenario),
            ["city", "zone", "accessibility_gain_pp"],
        ]
        .rename(
            columns={
                "accessibility_gain_pp": "unconstrained_gain_pp"
            }
        )
    )

    constrained = results.loc[
        ~results["scenario"].eq(unconstrained_scenario)
    ].copy()

    penalties = constrained.merge(
        benchmark,
        on=["city", "zone"],
        how="inner",
    )

    # Absolute reduction in potential accessibility gain.
    penalties["constraint_penalty_pp"] = (
        penalties["unconstrained_gain_pp"]
        - penalties["accessibility_gain_pp"]
    )

    # Optional relative penalty; undefined when the unconstrained gain is zero.
    penalties["relative_constraint_penalty_pct"] = np.where(
        penalties["unconstrained_gain_pp"].abs() > 1e-12,
        (
            penalties["constraint_penalty_pp"]
            / penalties["unconstrained_gain_pp"]
            * 100
        ),
        np.nan,
    )
    return penalties


penalties = build_constraint_penalties(zone_results)
penalties.to_csv(
    OUTPUT_DIR / "intra_city_land_constraint_penalties.csv",
    index=False,
)

display(penalties.head())

def friedman_and_pairwise_wilcoxon(
    data,
    value_column="constraint_penalty_pp",
    group_column="zone",
    subject_column="city",
):
    """
    Repeated-measures inference across cities.

    Omnibus test:
        Friedman test across Central, Intermediate, and Peripheral zones.

    Post-hoc tests:
        Paired Wilcoxon signed-rank tests with Holm correction.
    """
    pivot = (
        data.pivot_table(
            index=subject_column,
            columns=group_column,
            values=value_column,
            aggfunc="mean",
        )
        .reindex(columns=ZONE_ORDER)
        .dropna()
    )

    if len(pivot) < 3:
        raise ValueError(
            "At least three cities with complete observations are required."
        )

    friedman_test = friedmanchisquare(
        *(pivot[zone].to_numpy() for zone in ZONE_ORDER)
    )
    omnibus = pd.DataFrame(
        [
            {
                "n_cities": len(pivot),
                "statistic": friedman_test.statistic,
                "p_value": friedman_test.pvalue,
            }
        ]
    )

    pairs = [
        ("Central", "Intermediate"),
        ("Central", "Peripheral"),
        ("Intermediate", "Peripheral"),
    ]
    pair_rows = []
    unadjusted_p_values = []

    for zone_a, zone_b in pairs:
        test = wilcoxon(
            pivot[zone_a],
            pivot[zone_b],
            alternative="two-sided",
            zero_method="wilcox",
        )

        pair_rows.append(
            {
                "zone_a": zone_a,
                "zone_b": zone_b,
                # Positive means that zone_b has a larger penalty.
                "median_difference_pp": np.median(
                    pivot[zone_b] - pivot[zone_a]
                ),
                "statistic": test.statistic,
                "p_value_raw": test.pvalue,
            }
        )
        unadjusted_p_values.append(test.pvalue)

    reject, holm_p_values, _, _ = multipletests(
        unadjusted_p_values,
        alpha=0.05,
        method="holm",
    )

    pairwise = pd.DataFrame(pair_rows)
    pairwise["p_value_holm"] = holm_p_values
    pairwise["significant_holm_005"] = reject

    return omnibus, pairwise, pivot.reset_index()


omnibus_outputs = []
pairwise_outputs = []

for scenario, scenario_data in penalties.groupby("scenario"):
    omnibus, pairwise, complete_data = (
        friedman_and_pairwise_wilcoxon(scenario_data)
    )

    omnibus.insert(0, "scenario", scenario)
    pairwise.insert(0, "scenario", scenario)

    omnibus_outputs.append(omnibus)
    pairwise_outputs.append(pairwise)

friedman_results = pd.concat(
    omnibus_outputs,
    ignore_index=True,
)
pairwise_results = pd.concat(
    pairwise_outputs,
    ignore_index=True,
)

friedman_results.to_csv(
    OUTPUT_DIR / "intra_city_friedman_tests.csv",
    index=False,
)
pairwise_results.to_csv(
    OUTPUT_DIR / "intra_city_pairwise_wilcoxon.csv",
    index=False,
)

display(friedman_results)
display(pairwise_results)

# Main-text candidate figure: 10,000 m² scenario
plot_scenario = 10000
plot_data = penalties.loc[
    penalties["scenario"].eq(plot_scenario)
].copy()

figure, axis = plt.subplots(figsize=(7.2, 5.2))

zone_values = [
    plot_data.loc[
        plot_data["zone"].eq(zone),
        "constraint_penalty_pp",
    ]
    .dropna()
    .to_numpy()
    for zone in ZONE_ORDER
]

axis.boxplot(
    zone_values,
    tick_labels=ZONE_ORDER,
    showmeans=True,
)

# Overlay city-level observations.
random_generator = np.random.default_rng(42)
for index, values in enumerate(zone_values, start=1):
    jitter = random_generator.normal(
        0,
        0.035,
        size=len(values),
    )
    axis.scatter(
        np.full(len(values), index) + jitter,
        values,
        alpha=0.65,
        s=25,
    )

axis.axhline(0, linewidth=0.8)
axis.set_ylabel(
    "Land-constraint penalty (percentage points)"
)
axis.set_xlabel("Relative intra-urban zone")
axis.set_title(
    "Intra-city inequality in land-constrained accessibility gains\n"
    "(10,000 m² parcel-size threshold)"
)
axis.spines["top"].set_visible(False)
axis.spines["right"].set_visible(False)

figure.tight_layout()
figure.savefig(
    OUTPUT_DIR / "intra_city_constraint_penalty_10000.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

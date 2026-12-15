"""
Explainable AI and Internal Flux-Space PCA Pipeline for iJD1249 LHS-FBA Analysis.

Inputs:
    fba_lhs_sensitivity_iJD1249.csv  Feasible LHS-FBA simulation dataset.
    GPR association iJD1249.xlsx     Model reaction annotations (sheet: 'GPR association').

Outputs (saved to 'ml_results_figures/'):
    ml_model_performance_metrics.csv      5-fold CV and held-out test metrics across media.
    shap_mean_abs_importance.csv          Global mean |SHAP| feature importance rankings.
    shap_pairwise_interactions.csv        Top 10 pairwise TreeSHAP interaction magnitudes.
    shap_summary_<Medium>.png             SHAP beeswarm summary plots (Times 12 pt, no title).
    pca_internal_flux_space.png           Standardized internal flux PCA scatter (Times 12 pt, no title).
    pca_internal_flux_biplot.png          PCA scatter with Top-N net-signed system vectors (Times 12 pt, no title).
    pca_metabolic_system_contributions.png Exact PC1/PC2 variance shares for Top-N systems + Other (Times 12 pt, no title).
    pca_internal_flux_loadings.csv        PC1/PC2 loadings mapped to Metabolic system annotations.
    pca_metabolic_system_summary.csv      Aggregated PC1/PC2 variance contributions by Metabolic system.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

import sklearn
from sklearn.base import clone
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import xgboost as xgb
import shap


# ===================================================================
# 1. ENVIRONMENT CONFIGURATION & PLOT STYLING
# ===================================================================
RANDOM_STATE = 42
MAX_INTERACTION_SAMPLES = 500
FIGURES_DIR = "ml_results_figures"
DATA_FILE = "fba_lhs_sensitivity_iJD1249.csv"
ANNOTATION_FILE = "GPR association iJD1249.xlsx"
ANNOTATION_SHEET = "GPR association"

# Fine-tuned PCA metabolic-system reporting parameters:
# - With HARMONIZE_FALLBACK_SYSTEMS = True, TOP_N_SYSTEMS = 7 hits the natural
#   variance elbow (81.1% PC1, 89.3% PC2; drop from 8.87% to 5.17% at rank 8).
# - If set to False, use TOP_N_SYSTEMS = 8 to retain both 'Fatty acid metabolism'
#   and 'Virulence Factor Synthesis' (79.9% PC1, 86.2% PC2).
HARMONIZE_FALLBACK_SYSTEMS = True
TOP_N_SYSTEMS = 7

os.makedirs(FIGURES_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "legend.title_fontsize": 12,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

print("=== SOFTWARE ENVIRONMENT VERSIONS ===")
print(f"Python:       {sys.version.split()[0]}")
print(f"NumPy:        {np.__version__}")
print(f"Pandas:       {pd.__version__}")
print(f"Scikit-learn: {sklearn.__version__}")
print(f"XGBoost:      {xgb.__version__}")
print(f"SHAP:         {shap.__version__}")
print(f"Matplotlib:   {matplotlib.__version__}")
print(f"Seaborn:      {sns.__version__}")
print("=====================================\n")


# ===================================================================
# 2. ANNOTATION PARSING FROM 'iJD1249'
# ===================================================================
EXCHANGE_DISPLAY_NAMES = {
    "o2_ext": "O₂",
    "nh4_ext": "NH₄⁺",
    "glc_D_ext": "Glucose",
    "cl_ext": "Cl⁻",
    "na1_ext": "Sodium",
    "h2o_ext": "H₂O",
    "h_ext": "H⁺",
    "phi_ext": "Phosphate",
    "k_ext": "K⁺",
    "ca2_ext": "Ca²⁺",
    "fe2_ext": "Fe²⁺",
    "fe3_ext": "Fe³⁺",
    "mg2_ext": "Mg²⁺",
    "so4_ext": "SO₄²⁻",
    "no3_ext": "NO₃⁻",
    "gly_ext": "Glycine",
    "ala_L_ext": "Ala",
    "arg_L_ext": "Arg",
    "asn_L_ext": "Asn",
    "asp_L_ext": "Asp",
    "cys_L_ext": "Cys",
    "gln_L_ext": "Gln",
    "glu_L_ext": "Glu",
    "his_L_ext": "His",
    "ile_L_ext": "Ile",
    "leu_L_ext": "Leu",
    "lys_L_ext": "Lys",
    "met_L_ext": "Met",
    "orn_L_ext": "Orn",
    "phe_L_ext": "Phe",
    "pro_L_ext": "Pro",
    "ser_L_ext": "Ser",
    "thr_L_ext": "Thr",
    "trp_L_ext": "Trp",
    "tyr_L_ext": "Tyr",
    "val_L_ext": "Val",
}

# Map Pathway-level fallback strings (where Metabolic system' in iJD1249 is blank)
# into their canonical iJD1249 'Metabolic system' categories.
FALLBACK_SYSTEM_HARMONIZATION = {
    "Fatty acid metabolism": "Fatty Acid and Lipid Biosynthesis",
    "Fatty acid biosynthesis": "Fatty Acid and Lipid Biosynthesis",
    "Glycerophospholipid metabolism": "Fatty Acid and Lipid Biosynthesis",
    "Pentose phosphate pathway": "Central Metabolism",
    "Citrate cycle (TCA cycle)": "Central Metabolism",
    "Phenylalanine, tyrosine and tryptophan biosynthesis": "Amino Acids Biosynthesis",
    "Glycine, serine and threonine metabolism": "Amino Acids Biosynthesis",
    "Alanine, aspartate and glutamate metabolism": "Amino Acids Biosynthesis",
    "Purine metabolism": "Purine Nucleotide Biosynthesis",
}

# Concise display names for compact biplot arrow annotations
SYSTEM_SHORT_LABELS = {
    "Fatty Acid and Lipid Biosynthesis": "Fatty Acid & Lipid\nBiosynthesis",
    "Amino Acids Biosynthesis": "Amino Acids\nBiosynthesis",
    "Central Metabolism": "Central\nMetabolism",
    "Transport": "Transport",
    "Amino Acids Degradation": "Amino Acids\nDegradation",
    "Purine Nucleotide Biosynthesis": "Purine Nucleotide\nBiosynthesis",
    "Virulence Factor Synthesis": "Virulence Factor\nSynthesis",
    "Cofactors, Prosthetic Groups, Electron Carriers Biosynthesis": "Cofactors & Electron\nCarriers",
    "Pyrimidine Nucleotide Biosynthesis": "Pyrimidine Nucleotide\nBiosynthesis",
}


def clean_annotation_text(value) -> str | None:
    """Normalize whitespace and filter placeholder annotation strings."""
    if pd.isna(value):
        return None
    text = " ".join(str(value).replace("\xa0", " ").split())
    if (
        text in {"", "nan", "None", "Unassigned", "Not required"}
        or text.startswith("None,")
    ):
        return None
    return text


def load_ijd1249_annotations(
    xlsx_path: str,
    sheet_name: str,
    harmonize_fallbacks: bool = True,
):
    """
    Map FBA reaction indices (rxnFBA) to:
      1. Clean extracellular nutrient labels for 'cap_rxn_*' exchange features.
      2. Hierarchical 'Metabolic system' annotations for internal reactions.
      3. Excluded reaction IDs (exchange, biomass, and maintenance reactions).
    """
    if not os.path.exists(xlsx_path):
        raise FileNotFoundError(f"Required annotation workbook '{xlsx_path}' not found.")

    gpr_df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
    exchange_map = {}
    internal_system_map = {}
    internal_enzyme_map = {}
    excluded_rxn_ids = set()

    for _, row in gpr_df.iterrows():
        rxn_id = int(row["rxnFBA"])
        raw_system = clean_annotation_text(row.get("Metabolic system"))
        sys_lower = raw_system.lower() if raw_system else ""

        # Identify exchange reactions and biomass/maintenance pseudo-reactions
        is_exchange = sys_lower.startswith("exchange")
        is_biomass_or_maint = (
            rxn_id in {251, 657}
            or sys_lower.startswith("biomass")
            or sys_lower.startswith("maintenance")
        )

        raw_met = clean_annotation_text(row.iloc[12]) if len(row) > 12 else None
        if raw_met and (raw_met.endswith("_ext") or raw_met == "Biomass"):
            is_exchange = True
            clean_label = EXCHANGE_DISPLAY_NAMES.get(
                raw_met, raw_met.removesuffix("_ext")
            )
            exchange_map[f"cap_rxn_{rxn_id}"] = clean_label

        if is_exchange or is_biomass_or_maint:
            excluded_rxn_ids.add(rxn_id)
            continue

        # Internal reactions: prioritise 'Metabolic system',
        # optionally harmonising Pathway fallbacks into canonical systems.
        if raw_system:
            met_system = raw_system
        else:
            fallback_label = (
                clean_annotation_text(row.get("Metabolic Subsystem"))
                or clean_annotation_text(row.get("Pathway"))
                or "Unassigned"
            )
            if harmonize_fallbacks:
                met_system = FALLBACK_SYSTEM_HARMONIZATION.get(
                    fallback_label, fallback_label
                )
            else:
                met_system = fallback_label

        enzyme_name = clean_annotation_text(row.get("Enzyme Name")) or "Unassigned"

        internal_system_map[f"flujo_int_{rxn_id}"] = met_system
        internal_enzyme_map[f"flujo_int_{rxn_id}"] = enzyme_name

    return exchange_map, internal_system_map, internal_enzyme_map, excluded_rxn_ids


(
    exchange_label_map,
    internal_system_map,
    internal_enzyme_map,
    excluded_rxn_ids,
) = load_ijd1249_annotations(
    ANNOTATION_FILE,
    ANNOTATION_SHEET,
    harmonize_fallbacks=HARMONIZE_FALLBACK_SYSTEMS,
)

print(
    f"Loaded {len(exchange_label_map)} exchange nutrient labels, "
    f"{len(internal_system_map)} internal metabolic system annotations "
    f"(harmonize_fallbacks={HARMONIZE_FALLBACK_SYSTEMS}), and "
    f"{len(excluded_rxn_ids)} excluded exchange/biomass/maintenance reaction IDs.\n"
)


# ===================================================================
# 3. LOAD AND VALIDATE LHS-FBA SIMULATION DATASET
# ===================================================================
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"Required simulation dataset '{DATA_FILE}' not found.")

df = pd.read_csv(DATA_FILE)

capacity_cols = [c for c in df.columns if c.startswith("cap_rxn_")]
excluded_rxn_ids.update(int(c.removeprefix("cap_rxn_")) for c in capacity_cols)

raw_flux_cols = [c for c in df.columns if c.startswith("flujo_int_")]
internal_flux_cols = [
    c for c in raw_flux_cols
    if int(c.removeprefix("flujo_int_")) not in excluded_rxn_ids
]
n_removed_from_pca = len(raw_flux_cols) - len(internal_flux_cols)
target_col = "Tasa_Crecimiento"

if not capacity_cols or not internal_flux_cols:
    raise ValueError("Missing required 'cap_rxn_*' or 'flujo_int_*' columns in dataset.")

assert not df[capacity_cols].isna().any().any(), "NaN values detected in uptake capacities."
assert not df[internal_flux_cols].isna().any().any(), "NaN values detected in internal fluxes."
assert not df[target_col].isna().any(), "NaN values detected in biomass growth rate."

print(f"Dataset loaded: {df.shape[0]} feasible LHS-FBA simulations.")
print(f"Uptake capacity features:      {len(capacity_cols)}")
print(
    f"Internal flux features (PCA):  {len(internal_flux_cols)} "
    f"({n_removed_from_pca} exchange/biomass/maintenance columns explicitly excluded)\n"
)


# ===================================================================
# 4. SUPERVISED MODEL SELECTION & TREESHAP ATTRIBUTION
# ===================================================================
media_types = df["Medio_Cultivo"].unique()
performance_records = []
shap_importance_records = []
interaction_records = []

kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scoring = {
    "r2": "r2",
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
}

candidate_estimators = {
    "XGBoost": xgb.XGBRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "RandomForest": RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}

for medium in media_types:
    print(f"--- Processing Medium: {medium} ---")
    df_medium = df[df["Medio_Cultivo"] == medium].reset_index(drop=True)
    y_med = df_medium[target_col]

    # Retain only active perturbed uptake capacities within each medium
    med_active_cols = [
        c for c in capacity_cols
        if df_medium[c].max() > 0.0 and df_medium[c].nunique() > 1
    ]
    X_med = df_medium[med_active_cols]

    # Leak-free 80% train / 20% held-out test partition prior to cross-validation
    X_train, X_test, y_train, y_test = train_test_split(
        X_med, y_med, test_size=0.2, random_state=RANDOM_STATE
    )

    best_model_name = None
    best_r2 = -np.inf
    best_rmse = np.inf
    medium_perf_rows = []

    for model_name, base_estimator in candidate_estimators.items():
        estimator = clone(base_estimator)
        cv_results = cross_validate(
            estimator, X_train, y_train, cv=kf, scoring=cv_scoring, n_jobs=1
        )
        r2_mean, r2_std = cv_results["test_r2"].mean(), cv_results["test_r2"].std()
        rmse_mean, rmse_std = -cv_results["test_rmse"].mean(), cv_results["test_rmse"].std()
        mae_mean, mae_std = -cv_results["test_mae"].mean(), cv_results["test_mae"].std()

        print(
            f"[{medium}] {model_name:12s} 5-Fold CV -> "
            f"R²: {r2_mean:.4f} ± {r2_std:.4f} | "
            f"RMSE: {rmse_mean:.6f} ± {rmse_std:.6f} | "
            f"MAE: {mae_mean:.6f} ± {mae_std:.6f}"
        )

        if (r2_mean > best_r2) or (np.isclose(r2_mean, best_r2) and rmse_mean < best_rmse):
            best_r2 = r2_mean
            best_rmse = rmse_mean
            best_model_name = model_name

        medium_perf_rows.append({
            "Medium": medium,
            "Model": model_name,
            "Active_Features": len(med_active_cols),
            "Train_Samples": len(X_train),
            "Test_Samples": len(X_test),
            "CV5_R2_Mean": round(r2_mean, 5),
            "CV5_R2_SD": round(r2_std, 5),
            "CV5_RMSE_Mean": round(rmse_mean, 6),
            "CV5_RMSE_SD": round(rmse_std, 6),
            "CV5_MAE_Mean": round(mae_mean, 6),
            "CV5_MAE_SD": round(mae_std, 6),
            "Selected_For_SHAP": False,
            "HoldOut_Test_R2": np.nan,
            "HoldOut_Test_RMSE": np.nan,
            "HoldOut_Test_MAE": np.nan,
        })

    # Refit winning regressor on full training set and evaluate on held-out test set
    winning_model = clone(candidate_estimators[best_model_name])
    winning_model.fit(X_train, y_train)
    y_pred = winning_model.predict(X_test)

    test_r2 = r2_score(y_test, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_mae = mean_absolute_error(y_test, y_pred)
    print(
        f"[{medium}] Selected: {best_model_name} | Hold-Out Test -> "
        f"R²: {test_r2:.4f} | RMSE: {test_rmse:.6f} | MAE: {test_mae:.6f}\n"
    )

    for row in medium_perf_rows:
        if row["Model"] == best_model_name:
            row["Selected_For_SHAP"] = True
            row["HoldOut_Test_R2"] = round(test_r2, 5)
            row["HoldOut_Test_RMSE"] = round(test_rmse, 6)
            row["HoldOut_Test_MAE"] = round(test_mae, 6)
    performance_records.extend(medium_perf_rows)

    # Exact TreeSHAP attribution on held-out test partition
    explainer = shap.TreeExplainer(winning_model)
    shap_exp = explainer(X_test)
    shap_vals = np.asarray(shap_exp.values)
    if shap_vals.ndim == 3 and shap_vals.shape[-1] == 1:
        shap_vals = shap_vals[:, :, 0]
    shap_vals_2d = shap_vals.reshape(len(X_test), len(med_active_cols))

    mean_abs_shap = pd.Series(
        np.abs(shap_vals_2d).mean(axis=0),
        index=med_active_cols,
    ).sort_values(ascending=False)

    for rank_idx, (feat, val) in enumerate(mean_abs_shap.items(), start=1):
        shap_importance_records.append({
            "Medium": medium,
            "Selected_Model": best_model_name,
            "SHAP_Rank": rank_idx,
            "Feature": feat,
            "Label": exchange_label_map.get(feat, feat),
            "Mean_Abs_SHAP": round(float(val), 6),
        })

    # Pairwise TreeSHAP interaction magnitudes
    n_inter = min(MAX_INTERACTION_SAMPLES, len(X_test))
    X_inter = X_test.sample(n=n_inter, random_state=RANDOM_STATE)
    inter_tensor = explainer.shap_interaction_values(X_inter)
    if isinstance(inter_tensor, list):
        inter_tensor = inter_tensor[0]
    inter_tensor = np.asarray(inter_tensor)
    if inter_tensor.ndim == 4:
        inter_tensor = inter_tensor[:, :, :, 0]

    mean_inter_mat = np.abs(inter_tensor).mean(axis=0)
    np.fill_diagonal(mean_inter_mat, 0.0)

    n_feats = len(med_active_cols)
    pair_list = []
    for i in range(n_feats):
        for j in range(i + 1, n_feats):
            pair_strength = float(mean_inter_mat[i, j] + mean_inter_mat[j, i])
            pair_list.append((med_active_cols[i], med_active_cols[j], pair_strength))

    pair_list.sort(key=lambda x: x[2], reverse=True)
    for rank_idx, (f1, f2, strength) in enumerate(pair_list[:10], start=1):
        interaction_records.append({
            "Medium": medium,
            "Selected_Model": best_model_name,
            "Interaction_Rank": rank_idx,
            "Feature_1": f1,
            "Label_1": exchange_label_map.get(f1, f1),
            "Feature_2": f2,
            "Label_2": exchange_label_map.get(f2, f2),
            "Mean_Abs_SHAP_Interaction": round(strength, 6),
        })

    # SHAP Summary Beeswarm Plot
    X_test_labeled = X_test.rename(columns=lambda c: exchange_label_map.get(c, c))
    plt.figure(figsize=(8.5, 5.5))
    shap.summary_plot(shap_vals_2d, X_test_labeled, show=False, max_display=12)

    fig = plt.gcf()
    ax = plt.gca()
    ax.set_xlabel("SHAP value", fontname="Times New Roman", fontsize=12)
    ax.tick_params(axis="both", labelsize=12)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(12)

    if len(fig.axes) > 1:
        cbar_ax = fig.axes[1]
        cbar_ax.set_ylabel("Uptake capacity", fontname="Times New Roman", fontsize=12)
        cbar_ax.tick_params(labelsize=12)
        for label in cbar_ax.get_yticklabels():
            label.set_fontname("Times New Roman")
            label.set_fontsize(12)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, f"shap_summary_{medium}.png"), dpi=300)
    plt.close(fig)

pd.DataFrame(performance_records).to_csv(
    os.path.join(FIGURES_DIR, "ml_model_performance_metrics.csv"), index=False
)
pd.DataFrame(shap_importance_records).to_csv(
    os.path.join(FIGURES_DIR, "shap_mean_abs_importance.csv"), index=False
)
pd.DataFrame(interaction_records).to_csv(
    os.path.join(FIGURES_DIR, "shap_pairwise_interactions.csv"), index=False
)


# ===================================================================
# 5. STANDARDISED INTERNAL METABOLIC FLUX-SPACE PCA & SYSTEM MAPPING
# ===================================================================
X_flux_raw = df[internal_flux_cols]
varying_internal_cols = X_flux_raw.columns[X_flux_raw.std() > 0.0].tolist()
print(
    f"Active varying internal reactions entering PCA: {len(varying_internal_cols)} "
    f"of {len(internal_flux_cols)} strictly internal reactions."
)

X_flux_scaled = StandardScaler().fit_transform(X_flux_raw[varying_internal_cols])

pca = PCA(n_components=2, random_state=RANDOM_STATE)
pca_coords = pca.fit_transform(X_flux_scaled)
df["PC1"] = pca_coords[:, 0]
df["PC2"] = pca_coords[:, 1]

var_pc1 = pca.explained_variance_ratio_[0] * 100.0
var_pc2 = pca.explained_variance_ratio_[1] * 100.0

pc1_loadings = pca.components_[0]
pc2_loadings = pca.components_[1]

# Associate internal reaction loadings with harmonised 'Metabolic system' annotations
loadings_df = pd.DataFrame({
    "Reaction_Column": varying_internal_cols,
    "rxnFBA": [int(c.removeprefix("flujo_int_")) for c in varying_internal_cols],
    "Metabolic_System": [internal_system_map.get(c, "Unassigned") for c in varying_internal_cols],
    "Enzyme_Name": [internal_enzyme_map.get(c, "Unassigned") for c in varying_internal_cols],
    "PC1_Loading": pc1_loadings,
    "PC2_Loading": pc2_loadings,
    "Abs_PC1_Loading": np.abs(pc1_loadings),
    "Abs_PC2_Loading": np.abs(pc2_loadings),
    "PC1_Sq_Loading": pc1_loadings ** 2,
    "PC2_Sq_Loading": pc2_loadings ** 2,
    "PC1_Signed_Sq_Loading": np.sign(pc1_loadings) * (pc1_loadings ** 2),
    "PC2_Signed_Sq_Loading": np.sign(pc2_loadings) * (pc2_loadings ** 2),
}).sort_values(by="Abs_PC1_Loading", ascending=False)

loadings_df.to_csv(
    os.path.join(FIGURES_DIR, "pca_internal_flux_loadings.csv"), index=False
)

# Aggregate exact unsigned variance shares + net signed squared loadings by system
system_summary_df = (
    loadings_df.groupby("Metabolic_System", as_index=False)
    .agg(
        Active_Reactions=("Reaction_Column", "count"),
        PC1_Variance_Share_Pct=("PC1_Sq_Loading", lambda s: round(float(s.sum() * 100.0), 4)),
        PC2_Variance_Share_Pct=("PC2_Sq_Loading", lambda s: round(float(s.sum() * 100.0), 4)),
        PC1_Signed_Sq_Share_Pct=("PC1_Signed_Sq_Loading", lambda s: round(float(s.sum() * 100.0), 4)),
        PC2_Signed_Sq_Share_Pct=("PC2_Signed_Sq_Loading", lambda s: round(float(s.sum() * 100.0), 4)),
        Mean_Abs_PC1_Loading=("Abs_PC1_Loading", lambda s: round(float(s.mean()), 6)),
        Mean_Abs_PC2_Loading=("Abs_PC2_Loading", lambda s: round(float(s.mean()), 6)),
    )
)

# Rank by combined PC1 + PC2 variance share so both axes' dominant systems are captured
system_summary_df["Total_PC12_Variance_Share_Pct"] = (
    system_summary_df["PC1_Variance_Share_Pct"]
    + system_summary_df["PC2_Variance_Share_Pct"]
).round(4)

system_summary_df = system_summary_df.sort_values(
    by="Total_PC12_Variance_Share_Pct", ascending=False
).reset_index(drop=True)

n_top = min(TOP_N_SYSTEMS, len(system_summary_df))
system_summary_df["Top_N_Selected"] = False
system_summary_df.loc[: n_top - 1, "Top_N_Selected"] = True

system_summary_df.to_csv(
    os.path.join(FIGURES_DIR, "pca_metabolic_system_summary.csv"), index=False
)

top_systems_df = system_summary_df.iloc[:n_top].copy()
other_systems_df = system_summary_df.iloc[n_top:].copy()

print(
    f"Top {n_top} metabolic systems capture "
    f"{top_systems_df['PC1_Variance_Share_Pct'].sum():.2f}% of PC1 variance and "
    f"{top_systems_df['PC2_Variance_Share_Pct'].sum():.2f}% of PC2 variance."
)


def apply_times_12(ax, legend=None):
    """Apply uniform Times New Roman 12 pt formatting to axes and optional legend."""
    ax.tick_params(axis="both", labelsize=12)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontname("Times New Roman")
        label.set_fontsize(12)
    if legend is not None:
        if legend.get_title() is not None:
            legend.get_title().set_fontname("Times New Roman")
            legend.get_title().set_fontsize(12)
        for text in legend.get_texts():
            text.set_fontname("Times New Roman")
            text.set_fontsize(12)


# Palette
MEDIA_PALETTE = {
    "LB": "#0072B5",     # Cobalt Blue
    "M9": "#BC3C29",     # Terracotta
    "SCFM": "#E18727",   # Warm Amber
}
FALLBACK = [
    "#0072B5", "#BC3C29", "#E18727", "#20854E",
    "#7876B1", "#6F99AD", "#FFDC91", "#EE4C97",
]
MEDIA_MARKERS = {
    "LB": "o",
    "M9": "s",
    "SCFM": "^",
}
PC_COLORS = {
    "PC1": "#0072B5",    # Cobalt Blue
    "PC2": "#BC3C29",    # Terracotta
}

unique_media = list(df["Medio_Cultivo"].unique())
media_palette = {
    m: MEDIA_PALETTE.get(m, FALLBACK[i % len(FALLBACK)])
    for i, m in enumerate(unique_media)
}
marker_cycle = ["o", "s", "^", "D", "v", "P"]
media_markers = {
    m: MEDIA_MARKERS.get(m, marker_cycle[i % len(marker_cycle)])
    for i, m in enumerate(unique_media)
}


# 5A. PCA Scatter Plot
fig, ax = plt.subplots(figsize=(8.5, 6.5))
sns.scatterplot(
    data=df,
    x="PC1",
    y="PC2",
    hue="Medio_Cultivo",
    style="Medio_Cultivo",
    hue_order=unique_media,
    style_order=unique_media,
    palette=media_palette,
    markers=media_markers,
    alpha=0.50,
    s=40,
    linewidth=0.0,
    ax=ax,
)
ax.set_xlabel(f"PC1 ({var_pc1:.1f}% variance explained)", fontname="Times New Roman", fontsize=12)
ax.set_ylabel(f"PC2 ({var_pc2:.1f}% variance explained)", fontname="Times New Roman", fontsize=12)
legend = ax.legend(title="Growth Medium", frameon=True, framealpha=0.92)
apply_times_12(ax, legend)

fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "pca_internal_flux_space.png"), dpi=300)
plt.close(fig)


# 5B. Exact PC1 / PC2 Variance Share Bar Plot for TOP_N_SYSTEMS + Other (zero sign cancellation)
plot_rows = top_systems_df[
    ["Metabolic_System", "PC1_Variance_Share_Pct", "PC2_Variance_Share_Pct"]
].copy()
if not other_systems_df.empty:
    other_row = pd.DataFrame([{
        "Metabolic_System": f"Other Systems ({len(other_systems_df)})",
        "PC1_Variance_Share_Pct": round(float(other_systems_df["PC1_Variance_Share_Pct"].sum()), 4),
        "PC2_Variance_Share_Pct": round(float(other_systems_df["PC2_Variance_Share_Pct"].sum()), 4),
    }])
    plot_rows = pd.concat([plot_rows, other_row], ignore_index=True)

# Reverse so Rank 1 sits at the top of the horizontal bar chart
plot_rows = plot_rows.iloc[::-1].reset_index(drop=True)
y_pos = np.arange(len(plot_rows))
bar_h = 0.38

fig, ax = plt.subplots(figsize=(9.5, max(5.2, 0.62 * len(plot_rows) + 1.2)))
ax.barh(
    y_pos + bar_h / 2,
    plot_rows["PC1_Variance_Share_Pct"],
    height=bar_h,
    color=PC_COLORS["PC1"],
    edgecolor="none",
    linewidth=0.4,
    label=f"PC1 ({var_pc1:.1f}%)",
)
ax.barh(
    y_pos - bar_h / 2,
    plot_rows["PC2_Variance_Share_Pct"],
    height=bar_h,
    color=PC_COLORS["PC2"],
    edgecolor="none",
    linewidth=0.4,
    label=f"PC2 ({var_pc2:.1f}%)",
)

ax.set_yticks(y_pos)
ax.set_yticklabels(plot_rows["Metabolic_System"])
ax.set_xlabel("Variance contribution to principal component (%)", fontname="Times New Roman", fontsize=12)
ax.set_xlim(0, max(plot_rows["PC1_Variance_Share_Pct"].max(), plot_rows["PC2_Variance_Share_Pct"].max()) * 1.15)
ax.grid(axis="y", visible=False)
legend = ax.legend(title="Principal Component", loc="lower right", frameon=True, framealpha=0.92)
apply_times_12(ax, legend)

fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "pca_metabolic_system_contributions.png"), dpi=300)
plt.close(fig)


# 5C. PCA Biplot with TOP_N_SYSTEMS Net-Signed Squared-Loading Vectors
fig, ax = plt.subplots(figsize=(9.0, 6.8))
sns.scatterplot(
    data=df,
    x="PC1",
    y="PC2",
    hue="Medio_Cultivo",
    style="Medio_Cultivo",
    hue_order=unique_media,
    style_order=unique_media,
    palette=media_palette,
    markers=media_markers,
    alpha=0.38,
    s=35,
    linewidth=0.0,
    ax=ax,
)

# Scale net-signed squared-loading vectors so longest arrow spans ~72% of axis half-range
vx = top_systems_df["PC1_Signed_Sq_Share_Pct"].to_numpy()
vy = top_systems_df["PC2_Signed_Sq_Share_Pct"].to_numpy()
max_vec_x = max(np.max(np.abs(vx)), 1e-9)
max_vec_y = max(np.max(np.abs(vy)), 1e-9)

x_half_span = 0.5 * (df["PC1"].max() - df["PC1"].min())
y_half_span = 0.5 * (df["PC2"].max() - df["PC2"].min())
arrow_scale = 0.72 * min(x_half_span / max_vec_x, y_half_span / max_vec_y)

# Mild vertical nudge offsets (in points) to keep closely aligned PC1/PC2 vectors readable
label_offsets_pts = [
    (6, 4),     # Rank 1: Fatty Acid & Lipid Biosynthesis (+PC2)
    (6, 12),    # Rank 2: Amino Acids Biosynthesis (+PC1/+PC2)
    (6, -14),   # Rank 3: Central Metabolism (+PC1/-PC2)
    (8, 8),     # Rank 4: Transport (+PC1/+PC2)
    (8, 0),     # Rank 5: Amino Acids Degradation (+PC1)
    (8, -12),   # Rank 6: Purine Nucleotide Biosynthesis (+PC1)
    (-8, 6),    # Rank 7: Virulence Factor Synthesis (+PC2)
]

for idx, row in top_systems_df.iterrows():
    dx = row["PC1_Signed_Sq_Share_Pct"] * arrow_scale
    dy = row["PC2_Signed_Sq_Share_Pct"] * arrow_scale
    sys_name = row["Metabolic_System"]
    short_label = SYSTEM_SHORT_LABELS.get(sys_name, sys_name)

    ax.annotate(
        "",
        xy=(dx, dy),
        xytext=(0.0, 0.0),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#1A1A1A",
            lw=1.6,
            mutation_scale=12,
        ),
        zorder=5,
    )

    ox, oy = label_offsets_pts[idx] if idx < len(label_offsets_pts) else (6, 4)
    ha = "right" if ox < 0 else "left"
    ax.annotate(
        short_label,
        xy=(dx, dy),
        xytext=(ox, oy),
        textcoords="offset points",
        ha=ha,
        va="center",
        fontname="Times New Roman",
        fontsize=10.5,
        color="#1A1A1A",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.80),
        zorder=6,
    )

ax.axhline(0.0, color="#666666", lw=0.8, ls="--", alpha=0.5)
ax.axvline(0.0, color="#666666", lw=0.8, ls="--", alpha=0.5)
ax.set_xlabel(f"PC1 ({var_pc1:.1f}% variance explained)", fontname="Times New Roman", fontsize=12)
ax.set_ylabel(f"PC2 ({var_pc2:.1f}% variance explained)", fontname="Times New Roman", fontsize=12)
legend = ax.legend(title="Growth Medium", loc="best", frameon=True, framealpha=0.92)
apply_times_12(ax, legend)

fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "pca_internal_flux_biplot.png"), dpi=300)
plt.close(fig)

print(f"PCA completed (PC1: {var_pc1:.1f}%, PC2: {var_pc2:.1f}%).")
print(f"All outputs saved in '{FIGURES_DIR}/'.")

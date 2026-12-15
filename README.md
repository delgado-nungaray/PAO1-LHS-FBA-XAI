# PAO1-LHS-FBA-XAI
# LHS–FBA–XAI Pipeline for *Pseudomonas aeruginosa* PAO1 (*iJD1249*)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25250502.svg)](https://doi.org/10.5281/zenodo.25250502)

Source code and genome-scale metabolic model (GEM) input files accompanying the manuscript:

> **Integrating Genome-Scale Metabolic Model and Explainable Artificial Intelligence to Resolve Medium-Dependent Nutrient Bottlenecks in *Pseudomonas aeruginosa* PAO1**  
> Javier Alejandro Delgado-Nungaray¹, Eire Reynaga-Delgado², Mario Alberto García-Ramírez³, Luis Joel Figueroa-Yáñez⁴, Dulce Alitzel Pérez-Ponce¹, and Orfil González-Reynoso¹*  
> ¹ *Departamento de Ingeniería Química, Centro Universitario de Ciencias Exactas e Ingenierías, Universidad de Guadalajara, Guadalajara, México.*  
> ² *Departamento de Farmacobiología, Centro Universitario de Ciencias Exactas e Ingenierías, Universidad de Guadalajara, Guadalajara, México.*  
> ³ *Departamento de Ingeniería Electro-Fotónica, Centro Universitario de Ciencias Exactas e Ingenierías, Universidad de Guadalajara, Guadalajara, México.*  
> ⁴ *Unidad de Biotecnología Industrial, Centro de Investigación y Asistencia en Tecnología y Diseño del Estado de Jalisco, Zapopan, México.*  
> \*Corresponding authors: `javier.dnungaray@alumnos.udg.mx` and `orfil.gonzalez@academicos.udg.mx`

---

## Overview

Single-point Flux Balance Analysis (FBA) under fixed nutrient uptake bounds can leave growth-limiting constraints undetected and obscure nutritional complexity. This repository implements an integrated **Latin Hypercube Sampling (LHS)–FBA–Explainable Artificial Intelligence (XAI)** workflow applied to the *Pseudomonas aeruginosa* PAO1 GEM ***iJD1249*** across three nutritional environments:
* **SCFM:** Synthetic Cystic Fibrosis Sputum Medium (34 active uptake constraints)
* **LB:** Luria–Bertani complex medium (53 active uptake constraints)
* **M9:** Minimal glucose–ammonium medium (9 active uptake constraints)

---

## Repository & Zenodo Archive Contents

### 1. Code and Model Input Files (GitHub & Zenodo)
| File | Language / Format | Description |
| :--- | :--- | :--- |
| `LHS_FBA.m` | MATLAB (R2024b) | Runs nominal baseline FBA and 10,000 LHS-perturbed FBA simulations per medium, exporting `baseline_fba_reference.csv`, `fba_lhs_sensitivity_iJD1249.csv`, and `lhs_simulation_diagnostics.png`. |
| `XAI.py` | Python (v3.13.3) | Performs 5-fold CV model selection, held-out test evaluation, TreeSHAP main and pairwise interaction attribution, and standardised internal flux PCA. |
| `iJD1249_run.xlsx` | Excel Workbook | Stoichiometric matrix (`Run`) and medium-specific exchange bounds (`Bounds LB`, `Bounds M9`, `Bounds SCFM`) for *iJD1249*. |
| `genmatriz.p` | MATLAB P-code | Helper function invoked by `LHS_FBA.m` to assemble the equality constraint matrix (`Aeq`) and metabolite vector from `iJD1249_run.xlsx`. |
| `GPR association iJD1249.xlsx` | Excel Workbook | Reaction-to-metabolite and metabolic system annotations used by `XAI.py` to label uptake features and map internal reaction loadings. |
| `requirements.txt` | Text | Exact Python package dependencies for reproducing the machine learning, SHAP, and PCA pipeline. |

### 2. Supplementary Data Files (Archived on Zenodo)
Supplementary data files are permanently archived on Zenodo (`https://doi.org/10.5281/zenodo.25250502`):
* **Supplementary Data 1 (`fba_lhs_sensitivity_iJD1249.csv`):** Complete dataset of 30,000 feasible LHS-FBA simulations (10,000 per medium), including medium labels, solver exit flags, predicted specific growth rates ($\text{h}^{-1}$), 205 exchange uptake capacities (`cap_rxn_*`), and 1,207 internal reaction fluxes (`flujo_int_*`).
* **Supplementary Data 2 (`shap_mean_abs_importance.csv`):** Global mean absolute TreeSHAP feature importance rankings across all active uptake constraints in SCFM, LB, and M9.
* **Supplementary Data 3 (`shap_pairwise_interactions.csv`):** Top 10 pairwise TreeSHAP interaction magnitudes per growth medium.
* **Supplementary Data 4 (`pca_metabolic_system_summary.csv`):** PC1 and PC2 loadings across all varying internal reactions and aggregated variance shares across the 37 annotated metabolic systems.

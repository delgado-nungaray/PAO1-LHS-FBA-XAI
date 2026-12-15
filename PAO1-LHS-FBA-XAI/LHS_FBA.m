% ===================================================================
% GEM iJD1249: LHS-FBA
% Author: Delgado-Nungaray Javier Alejandro
% Output: fba_lhs_sensitivity_iJD1249.csv (Capacities & Internal Fluxes),
%         baseline_fba_reference.csv, lhs_simulation_diagnostics.png
% ===================================================================

clear; clc; format longG;

% 1. LOAD MODEL AND STOICHIOMETRIC MATRIX
arch = 'iJD1249_run.xlsx';
if ~exist(arch, 'file')
    error('Model file %s does not exist in the current directory.', arch);
end

% xlsread retained for exact compatibility with genmatriz.m and workbook layout
[S, R] = xlsread(arch, 'Run');
nfi = 205; % Number of exchange reactions
[Aeq, metabolito] = genmatriz(S, R, nfi);
[nr, nc] = size(Aeq);
beq = zeros(nr, 1);
fluinternos = nc - nfi;

% Default internal flux bounds
lb_orig = zeros(nc, 1);
ub_orig = zeros(nc, 1);
for i = 1:fluinternos
    lb_orig(i) = 0;
    ub_orig(i) = 100;
end

% Objective function: Maximize Biomass (Reaction 251)
idx_biomasa = 251;
f = zeros(nc, 1);
f(idx_biomasa) = -1;

% Separate exchange indices and strictly internal reactions (excluding biomass)
idx_exchange = (fluinternos + 1):nc;
num_exchange = length(idx_exchange);
idx_internal_only = setdiff(1:fluinternos, idx_biomasa);
num_internal_only = length(idx_internal_only);

OPTIONS = optimoptions('linprog', 'Algorithm', 'dual-simplex', 'Display', 'off');

% 2. LOAD MEDIUM-SPECIFIC EXCHANGE BOUNDS
sheet_names = {"Bounds LB", "Bounds M9", "Bounds SCFM"};
nombres_medios = {"LB", "M9", "SCFM"};
num_medios = length(nombres_medios);

medios = struct();
for i = 1:num_medios
    nombre_actual = nombres_medios{i};
    sheet_actual = sheet_names{i};
    [S_medio, ~] = xlsread(arch, sheet_actual);

    lb_medio = lb_orig;
    ub_medio = ub_orig;
    for k = 1:num_exchange
        rxn_idx = idx_exchange(k);
        lb_medio(rxn_idx) = S_medio(k, 1);
        ub_medio(rxn_idx) = S_medio(k, 2);
    end

    medios.(nombre_actual).nombre = nombre_actual;
    medios.(nombre_actual).lb = lb_medio;
    medios.(nombre_actual).ub = ub_medio;
end

% 3. LHS GLOBAL SENSITIVITY ANALYSIS WITH FBA
sim_por_medio = 10000;
num_simulaciones_total = sim_por_medio * num_medios;

X_capacities_all = zeros(num_simulaciones_total, num_exchange);
Y_biomass_all = zeros(num_simulaciones_total, 1);
exitflags_all = zeros(num_simulaciones_total, 1);
media_labels = cell(num_simulaciones_total, 1);
X_internal_fluxes_all = zeros(num_simulaciones_total, num_internal_only);

baseline_growth = zeros(num_medios, 1);
baseline_active_dims = zeros(num_medios, 1);

disp('Starting LHS-FBA Global Sensitivity Analysis...');

for m = 1:num_medios
    nombre_actual = nombres_medios{m};
    medio_actual = medios.(nombre_actual);
    lb_base = medio_actual.lb;
    ub_base = medio_actual.ub;

    % Identify active uptake exchanges (base_lb < 0) in this specific medium
    active_ex_pos = find(lb_base(idx_exchange) < 0);
    active_rxn_idx = idx_exchange(active_ex_pos);
    num_active = length(active_rxn_idx);
    baseline_active_dims(m) = num_active;

    if num_active == 0
        error('No active uptake reactions (LB < 0) found for medium %s.', char(nombre_actual));
    end

    % Nominal (100% baseline) FBA reference control
    [~, fval_base, ef_base] = linprog(f, [], [], Aeq, beq, lb_base, ub_base, OPTIONS);
    if ef_base == 1
        baseline_growth(m) = -fval_base;
    else
        baseline_growth(m) = NaN;
    end

    fprintf('Processing Medium: %s | Active Uptakes: %d | Nominal Growth: %.5f h^-1\n', ...
        char(nombre_actual), num_active, baseline_growth(m));

    % Generate stratified LHS strictly over active uptake dimensions
    rng(42, 'twister');
    lhs_matrix = lhsdesign(sim_por_medio, num_active, 'smooth', 'off');

    X_cap_med = zeros(sim_por_medio, num_exchange);
    Y_bio_med = zeros(sim_por_medio, 1);
    exit_med = zeros(sim_por_medio, 1);
    X_int_med = zeros(sim_por_medio, num_internal_only);

    % Parallel loop
    parfor sim = 1:sim_por_medio
        lb_sim = lb_base;
        ub_sim = ub_base;
        applied_capacities = zeros(1, num_exchange);

        for a = 1:num_active
            k_ex = active_ex_pos(a);
            rxn_idx = active_rxn_idx(a);
            factor = lhs_matrix(sim, a) * 1.5; % 0% to 150% perturbation
            new_lb = lb_base(rxn_idx) * factor;
            lb_sim(rxn_idx) = new_lb;
            applied_capacities(k_ex) = abs(new_lb);
        end

        % FBA (maximize biomass)
        [x, fval, exitflag] = linprog(f, [], [], Aeq, beq, lb_sim, ub_sim, OPTIONS);

        if exitflag == 1
            growth_rate = -fval;
            flux_int = x(idx_internal_only);
        else
            growth_rate = 0;
            flux_int = zeros(num_internal_only, 1);
        end

        X_cap_med(sim, :) = applied_capacities;
        Y_bio_med(sim) = growth_rate;
        exit_med(sim) = exitflag;
        X_int_med(sim, :) = flux_int';
    end

    idx_start = (m - 1) * sim_por_medio + 1;
    idx_end = m * sim_por_medio;
    X_capacities_all(idx_start:idx_end, :) = X_cap_med;
    Y_biomass_all(idx_start:idx_end) = Y_bio_med;
    exitflags_all(idx_start:idx_end) = exit_med;
    X_internal_fluxes_all(idx_start:idx_end, :) = X_int_med;
    media_labels(idx_start:idx_end) = repmat({char(nombre_actual)}, sim_por_medio, 1);
end

% Export nominal baseline reference summary
baseline_table = table(string(nombres_medios(:)), baseline_active_dims, baseline_growth, ...
    'VariableNames', {'Medium', 'Active_Uptake_Features', 'Nominal_Growth_Rate_h_inv'});
writetable(baseline_table, 'baseline_fba_reference.csv');

% 4. EXPORT PYTHON-COMPATIBLE DATASET (CAPACITIES + INTERNAL FLUXES ONLY)
num_cols_total = 3 + num_exchange + num_internal_only;
headers = cell(1, num_cols_total);
headers(1:3) = {'Medio_Cultivo', 'ExitFlag', 'Tasa_Crecimiento'};

for k = 1:num_exchange
    headers{3 + k} = ['cap_rxn_' num2str(idx_exchange(k))];
end
for k = 1:num_internal_only
    headers{3 + num_exchange + k} = ['flujo_int_' num2str(idx_internal_only(k))];
end

data_mat = [exitflags_all, Y_biomass_all, X_capacities_all, X_internal_fluxes_all];
export_table = array2table(data_mat, 'VariableNames', headers(2:end));
export_table = addvars(export_table, media_labels, 'Before', 1, 'NewVariableNames', 'Medio_Cultivo');

% Retain feasible solutions (ExitFlag == 1) as in original workflow
feasible_table = export_table(export_table.ExitFlag == 1, :);

csv_filename = 'fba_lhs_sensitivity_iJD1249.csv';
writetable(feasible_table, csv_filename);
fprintf('\nSimulations completed. Feasible samples (%d) saved to: %s\n', ...
    height(feasible_table), csv_filename);

% 5. PUBLICATION-QUALITY DIAGNOSTIC FIGURE (ENGLISH, SHARED BINS, 300 DPI)
fig = figure('Position', [100, 100, 1050, 420], 'Color', 'w');

subplot(1, 2, 1);
boxplot(feasible_table.Tasa_Crecimiento, feasible_table.Medio_Cultivo);
%title('Growth Rate Distribution Under LHS Perturbation');
ylabel('Growth Rate (h^{-1})');
xlabel('Growth Medium');
grid off;

subplot(1, 2, 2);
max_growth = max(feasible_table.Tasa_Crecimiento);
shared_edges = linspace(0, max_growth * 1.02, 35);

histogram(feasible_table.Tasa_Crecimiento(strcmp(feasible_table.Medio_Cultivo, 'SCFM')), ...
    'BinEdges', shared_edges, 'FaceColor', [0.85, 0.25, 0.20], 'FaceAlpha', 0.55);
hold on;
histogram(feasible_table.Tasa_Crecimiento(strcmp(feasible_table.Medio_Cultivo, 'LB')), ...
    'BinEdges', shared_edges, 'FaceColor', [0.15, 0.45, 0.80], 'FaceAlpha', 0.45);
histogram(feasible_table.Tasa_Crecimiento(strcmp(feasible_table.Medio_Cultivo, 'M9')), ...
    'BinEdges', shared_edges, 'FaceColor', [0.20, 0.65, 0.30], 'FaceAlpha', 0.50);
title('Comparative Growth Rate Distributions');
xlabel('Growth Rate (h^{-1})');
ylabel('Frequency');
legend({'SCFM', 'LB', 'M9'}, 'Location', 'northeast');
grid off;

exportgraphics(fig, 'lhs_simulation_diagnostics.png', 'Resolution', 300);
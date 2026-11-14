# %% [markdown]
# # Module 4: Feature Selection using SA-BSOA
# This notebook implements the Self-Adaptive Breeding Salamander Optimization Algorithm (SA-BSOA) for feature selection.
# To prevent target leakage and scaling leakage:
# 1. We exclude 2015-2016 holdout years from feature selection.
# 2. We do not scale globally; all scaling (StandardScaler) is performed inside each fold of the fitness evaluator cross-validation loop.
# 3. We exclude target (Yield) and leakage columns (Area, Production) from the input feature matrix.

# %%
import os
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# Set random seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Path resolution
if os.path.basename(os.getcwd()) == "notebooks":
    res_dir = "../results"
    data_dir = "../datasets"
else:
    res_dir = "results"
    data_dir = "datasets"

# %% [markdown]
# ## 1. Load Dataset and Filter Holdout Years

# %%
integrated_path = os.path.join(res_dir, "spatial_integrated_dataset.csv")
df = pd.read_csv(integrated_path)

# Exclude holdout years 2015 and 2016 to prevent target leakage
df_fit = df[df['Year'] < 2015].reset_index(drop=True)

# Target and groups
y = df_fit['Yield'].values
groups = df_fit['Year'].values

# Exclude target, groups, and leakage columns (Area and Production)
exclude_cols = ['Yield', 'Area', 'Production', 'Year']
X_raw = df_fit.drop(columns=exclude_cols)

# Dummy encode categorical variables
categorical_cols = ['District', 'Season', 'Soil Type']
X_encoded = pd.get_dummies(X_raw, columns=categorical_cols, drop_first=False)

feature_names = X_encoded.columns.tolist()
print(f"Total candidate features after dummy encoding: {len(feature_names)}")
X_matrix = X_encoded.astype(float).values

# %% [markdown]
# ## 2. Implement SA-BSOA and Fitness Function
# The fitness evaluator uses GroupKFold CV by Year. Scaling is done entirely within each fold loop.

# %%
pop_size = 20
max_iter = 25
num_features = len(feature_names)
gkf = GroupKFold(n_splits=5)

def evaluate_fitness(selected_mask):
    selected_indices = np.where(selected_mask == 1)[0]
    if len(selected_indices) == 0:
        return 999.0
        
    X_sel = X_matrix[:, selected_indices]
    
    # 5-fold CV using GroupKFold
    rmse_list = []
    model = Ridge(alpha=1.0)
    
    for train_idx, val_idx in gkf.split(X_sel, y, groups=groups):
        X_tr, X_val = X_sel[train_idx], X_sel[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]
        
        # Scale features inside the fold splits to prevent validation fold scaling leakage
        scaler_X_fold = StandardScaler()
        X_tr_scaled = scaler_X_fold.fit_transform(X_tr)
        X_val_scaled = scaler_X_fold.transform(X_val)
        
        # Scale target inside the fold splits to prevent label leakage
        scaler_y_fold = StandardScaler()
        y_tr_scaled = scaler_y_fold.fit_transform(y_tr.reshape(-1, 1)).ravel()
        y_val_scaled = scaler_y_fold.transform(y_val.reshape(-1, 1)).ravel()
        
        model.fit(X_tr_scaled, y_tr_scaled)
        preds = model.predict(X_val_scaled)
        rmse_list.append(np.sqrt(mean_squared_error(y_val_scaled, preds)))
        
    mean_rmse = np.mean(rmse_list)
    ratio = len(selected_indices) / num_features
    # Fitness = 90% normalized prediction error + 10% feature usage ratio
    fitness = 0.9 * mean_rmse + 0.1 * ratio
    return fitness

# %% [markdown]
# ## 3. Run Optimization Loop

# %%
# Initialize population (binary matrices of shape (pop_size, num_features))
pop = np.random.randint(2, size=(pop_size, num_features))
fitness_scores = np.array([evaluate_fitness(ind) for ind in pop])

best_idx = np.argmin(fitness_scores)
best_ind = pop[best_idx].copy()
best_fit = fitness_scores[best_idx]

history_best_fit = [best_fit]

print(f"Initial Best Fitness: {best_fit:.4f} | Num Features selected: {np.sum(best_ind)}")

for t in range(1, max_iter + 1):
    # Calculate Coefficient of Variation of population fitness
    mean_fit = np.mean(fitness_scores)
    std_fit = np.std(fitness_scores)
    cv = std_fit / (mean_fit + 1e-6)
    
    # Self-adaptive step parameter alpha
    alpha = 2.0 * (1.0 - t / max_iter)
    if cv < 0.05:
        # Low diversity: expand search boundaries
        alpha *= 2.0
        
    for i in range(pop_size):
        # Move towards best individual with some random perturbations
        for f in range(num_features):
            r1 = random.random()
            r2 = random.random()
            
            if r1 < 0.7:
                pop[i, f] = best_ind[f]
            elif r2 < alpha * 0.1:
                pop[i, f] = 1 - pop[i, f]
                
        if np.sum(pop[i]) == 0:
            pop[i, random.randint(0, num_features - 1)] = 1
            
        fitness_scores[i] = evaluate_fitness(pop[i])
        
    current_best_idx = np.argmin(fitness_scores)
    if fitness_scores[current_best_idx] < best_fit:
        best_fit = fitness_scores[current_best_idx]
        best_ind = pop[current_best_idx].copy()
        
    history_best_fit.append(best_fit)
    print(f"Iteration {t:02d} | Best Fitness: {best_fit:.4f} | Selected count: {np.sum(best_ind)} | CV: {cv:.4f} | alpha: {alpha:.4f}")

# %% [markdown]
# ## 4. Save and Report Optimal Feature Set

# %%
selected_indices = np.where(best_ind == 1)[0]
selected_feature_names = [feature_names[idx] for idx in selected_indices]

# Save selected features list
os.makedirs(res_dir, exist_ok=True)
selected_features_df = pd.DataFrame({'Selected_Feature': selected_feature_names})
selected_features_path = os.path.join(res_dir, "selected_features_sa_bsoa.csv")
selected_features_df.to_csv(selected_features_path, index=False)

print("\n--- SA-BSOA Optimization Complete ---")
print(f"Total features selected: {len(selected_feature_names)}")
print(f"Selected feature names: {selected_feature_names}")
print(f"List saved to {selected_features_path}")

# Plot convergence curve
plt.figure(figsize=(8, 5))
plt.plot(range(len(history_best_fit)), history_best_fit, marker='o', linestyle='-', color='b')
plt.title("SA-BSOA Optimization Convergence Curve")
plt.xlabel("Iteration")
plt.ylabel("Fitness Score")
plt.grid(True)
plot_path = os.path.join(res_dir, "bsoa_convergence.png")
plt.savefig(plot_path, dpi=300)
plt.close()
print(f"Saved convergence plot to {plot_path}")

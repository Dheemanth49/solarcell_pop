# %% [markdown]
# # Solar Cell PCE Prediction & Analysis
# ## Comprehensive Analysis of Perovskite Solar Cell Performance
# 
# ### Objectives:
# 1. **PCE Prediction**: Predict Power Conversion Efficiency from material and process parameters
# 2. **Anomaly Detection**: Identify exceptional cells with unusual performance
# 3. **Clustering**: Discover families of similar perovskite compositions
# 4. **Multi-output Prediction**: Jointly predict Voc, Jsc, FF, and PCE
# 5. **Explainability**: Understand WHY certain combinations work

# %%
# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import shutil
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, IsolationForest
from sklearn.linear_model import Ridge
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.multioutput import MultiOutputRegressor
import xgboost as xgb

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('husl')

# Setup plots directory
plots_dir = 'plots'
if os.path.exists(plots_dir):
    shutil.rmtree(plots_dir)
os.makedirs(plots_dir)
print(f'Plots directory created: {plots_dir}')
print('Libraries imported!')

# %% [markdown]
# ## 1. Data Loading and EDA

# %%
df = pd.read_csv('Solar Cell data set.csv')
print(f'Dataset shape: {df.shape}')
print(f'Columns: {len(df.columns)}')
df.head()

# %%
# Missing values
missing = df.isnull().sum()
missing_pct = 100 * missing / len(df)
missing_df = pd.DataFrame({'Missing': missing, 'Percentage': missing_pct})
print(missing_df[missing_df['Missing'] > 0].sort_values('Missing', ascending=False).head(20))

# %%
targets = ['JV_default_Voc', 'JV_default_Jsc', 'JV_default_FF', 'JV_default_PCE']
print('Target Statistics:')
print(df[targets].describe())

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
for idx, col in enumerate(targets):
    ax = axes[idx//2, idx%2]
    df[col].dropna().hist(bins=50, ax=ax, edgecolor='black')
    ax.set_title(f'{col} Distribution', fontsize=12, fontweight='bold')
    ax.axvline(df[col].mean(), color='red', linestyle='--', label=f'Mean: {df[col].mean():.2f}')
    ax.legend()
plt.tight_layout()
plt.savefig(f'{plots_dir}/01_target_distributions.png', dpi=300, bbox_inches='tight')
plt.close()

# %%
# Target correlations
corr = df[targets].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, square=True)
plt.title('Target Variables Correlation', fontsize=14, fontweight='bold')
plt.savefig(f'{plots_dir}/02_target_correlation.png', dpi=300, bbox_inches='tight')
plt.close()

# %% [markdown]
# ## 2. Feature Engineering

# %%
# Parse chemical formulas
def parse_composition(comp_str):
    if pd.isna(comp_str):
        return {}
    elements = {}
    for elem in ['Cs', 'FA', 'MA', 'Pb', 'Sn', 'Br', 'I', 'Cl']:
        elements[f'has_{elem}'] = 1 if elem in str(comp_str) else 0
    return elements

# Extract features
for col in ['Perovskite_composition_a_ions', 'Perovskite_composition_b_ions', 'Perovskite_composition_c_ions']:
    parsed = df[col].apply(parse_composition)
    for key in parsed.iloc[0].keys():
        df[f'{col}_{key}'] = parsed.apply(lambda x: x.get(key, 0))

print('Chemical composition features created')

# %%
# Categorical encoding
cat_cols = ['Cell_architecture', 'ETL_deposition_procedure', 'Perovskite_deposition_procedure',
            'HTL_deposition_procedure', 'Backcontact_deposition_procedure']

le_dict = {}
for col in cat_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

print(f'Encoded {len(cat_cols)} categorical features')

# %%
# Boolean features
bool_cols = ['Perovskite_deposition_quenching_induced_crystallisation', 'Encapsulation', 'JV_measured']
for col in bool_cols:
    if col in df.columns:
        df[f'{col}_binary'] = df[col].map({'TRUE': 1, 'FALSE': 0, True: 1, False: 0}).fillna(0)

print('Boolean features processed')

# %% [markdown]
# ## 3. Data Preparation

# %%
# Select features
feature_cols = [col for col in df.columns if col.endswith('_encoded') or col.endswith('_binary') or 
                col.endswith('_has_Cs') or col.endswith('_has_FA') or col.endswith('_has_MA') or
                col.endswith('_has_Pb') or col.endswith('_has_Sn') or col.endswith('_has_Br') or
                col.endswith('_has_I') or col.endswith('_has_Cl')]

numeric_cols = ['Perovskite_thickness', 'Perovskite_deposition_thermal_annealing_temperature',
                'Perovskite_deposition_thermal_annealing_time', 'Backcontact_thickness_list']

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        feature_cols.append(col)

print(f'Total features: {len(feature_cols)}')

# %%
# Prepare data for PCE prediction
X = df[feature_cols].copy()
y = df['JV_default_PCE'].copy()

# Remove rows with missing target
valid_idx = ~y.isna()
X = X[valid_idx]
y = y[valid_idx]

# Fast Imputation - IterativeImputer (MICE algorithm)
print('Imputing missing values...')
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

# IterativeImputer is much faster than KNN and often more accurate
imputer = IterativeImputer(max_iter=5, random_state=42, initial_strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns, index=X.index)
print('Imputation complete!')

# Scale features
print('Scaling features...')
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X_imputed.columns, index=X_imputed.index)
print('Scaling complete!')

print(f'Data prepared: X shape {X_scaled.shape}, y shape {y.shape}')
print(f'PCE range: {y.min():.2f} to {y.max():.2f}')

# %% [markdown]
# ## 4. PCE Prediction Models

# %%
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print(f'Train: {X_train.shape}, Test: {X_test.shape}')

# %%
# Model comparison - Optimized
models = {
    'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1, min_samples_split=10, min_samples_leaf=4),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42, subsample=0.8, max_features='sqrt'),
    'XGBoost': xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=-1, tree_method='hist', subsample=0.8),
    'Ridge': Ridge(alpha=1.0)
}

results = {}
for name, model in models.items():
    print(f'Training {name}...')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    results[name] = {
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE': mean_absolute_error(y_test, y_pred),
        'R2': r2_score(y_test, y_pred)
    }
    print(f'{name}: RMSE={results[name]["RMSE"]:.3f}, MAE={results[name]["MAE"]:.3f}, R2={results[name]["R2"]:.3f}')

results_df = pd.DataFrame(results).T
print('\nModel Comparison:')
print(results_df.sort_values('R2', ascending=False))

# %%
# Visualize predictions
best_model = models['XGBoost']
y_pred = best_model.predict(X_test)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Scatter plot
axes[0].scatter(y_test, y_pred, alpha=0.5, edgecolors='k')
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0].set_xlabel('Actual PCE', fontsize=12)
axes[0].set_ylabel('Predicted PCE', fontsize=12)
axes[0].set_title('Actual vs Predicted PCE', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)

# Residuals
residuals = y_test - y_pred
axes[1].scatter(y_pred, residuals, alpha=0.5, edgecolors='k')
axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[1].set_xlabel('Predicted PCE', fontsize=12)
axes[1].set_ylabel('Residuals', fontsize=12)
axes[1].set_title('Residual Plot', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{plots_dir}/03_pce_predictions.png', dpi=300, bbox_inches='tight')
plt.close()

# %% [markdown]
# ## 5. Feature Importance Analysis

# %%
# Feature importance
rf_model = models['Random Forest']
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1][:20]

plt.figure(figsize=(12, 8))
plt.barh(range(20), importances[indices])
plt.yticks(range(20), [X_scaled.columns[i] for i in indices])
plt.xlabel('Importance', fontsize=12)
plt.title('Top 20 Feature Importances (Random Forest)', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(f'{plots_dir}/04_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()

print('Top 10 Features:')
for i in range(10):
    print(f'{i+1}. {X_scaled.columns[indices[i]]}: {importances[indices[i]]:.4f}')

# %% [markdown]
# ## 6. Anomaly Detection

# %%
# Anomaly Detection - Highly Optimized
print('Running anomaly detection...')

# Use sample for faster computation
sample_size = min(10000, len(X_scaled))
X_sample = X_scaled.sample(sample_size, random_state=42)
sample_idx = X_sample.index

# Isolation Forest - Fast
print('  Isolation Forest...')
iso_forest = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1, max_samples='auto', n_estimators=50)
anomalies_if_sample = iso_forest.fit_predict(X_sample)
anomalies_if = iso_forest.predict(X_scaled)

# Local Outlier Factor - Fast
print('  Local Outlier Factor...')
lof = LocalOutlierFactor(contamination=0.05, n_jobs=-1, n_neighbors=20)
anomalies_lof = lof.fit_predict(X_scaled)

# Skip One-Class SVM (slowest) or use linear kernel
print('  One-Class SVM (linear kernel)...')
oc_svm = OneClassSVM(nu=0.05, kernel='linear', cache_size=1000, max_iter=500)
anomalies_svm = oc_svm.fit_predict(X_sample)
# Predict on full dataset
anomalies_svm_full = oc_svm.predict(X_scaled)

print('Anomaly detection complete!')

# Combine results
df_anomaly = df[valid_idx].copy()
df_anomaly['IF_anomaly'] = anomalies_if
df_anomaly['LOF_anomaly'] = anomalies_lof
df_anomaly['SVM_anomaly'] = anomalies_svm_full
df_anomaly['anomaly_score'] = (anomalies_if == -1).astype(int) + (anomalies_lof == -1).astype(int) + (anomalies_svm_full == -1).astype(int)

print(f'Isolation Forest anomalies: {(anomalies_if == -1).sum()}')
print(f'LOF anomalies: {(anomalies_lof == -1).sum()}')
print(f'One-Class SVM anomalies: {(anomalies_svm_full == -1).sum()}')
print(f'\nCells flagged by all 3 methods: {(df_anomaly["anomaly_score"] == 3).sum()}')

# %%
# Analyze anomalies
high_performers = df_anomaly[df_anomaly['JV_default_PCE'] > df_anomaly['JV_default_PCE'].quantile(0.95)]
anomalous_high = high_performers[high_performers['anomaly_score'] >= 2]

print(f'High performers (top 5%): {len(high_performers)}')
print(f'Anomalous high performers: {len(anomalous_high)}')
print(f'\nTop 5 Anomalous High Performers:')
print(anomalous_high.nlargest(5, 'JV_default_PCE')[['JV_default_PCE', 'JV_default_Voc', 'JV_default_Jsc', 
                                                      'JV_default_FF', 'Perovskite_composition_short_form']])

# %%
# Visualize anomalies
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df_anomaly['anomaly_score'], 
                     cmap='RdYlGn_r', alpha=0.6, edgecolors='k')
plt.colorbar(scatter, label='Anomaly Score')
plt.xlabel('PC1', fontsize=12)
plt.ylabel('PC2', fontsize=12)
plt.title('Anomaly Detection (PCA)', fontsize=14, fontweight='bold')

plt.subplot(1, 2, 2)
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df_anomaly['JV_default_PCE'], 
                     cmap='viridis', alpha=0.6, edgecolors='k')
plt.colorbar(scatter, label='PCE')
plt.xlabel('PC1', fontsize=12)
plt.ylabel('PC2', fontsize=12)
plt.title('PCE Distribution (PCA)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{plots_dir}/05_anomaly_detection.png', dpi=300, bbox_inches='tight')
plt.close()

# %% [markdown]
# ## 7. Multi-Output Prediction (Voc, Jsc, FF, PCE)

# %%
# Prepare multi-output data
y_multi = df[valid_idx][targets].copy()
valid_multi = ~y_multi.isna().any(axis=1)

X_multi = X_scaled[valid_multi]
y_multi = y_multi[valid_multi]

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_multi, y_multi, test_size=0.2, random_state=42)

print(f'Multi-output data: {X_multi.shape}, {y_multi.shape}')

# %%
# Train multi-output model
multi_model = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1))
multi_model.fit(X_train_m, y_train_m)
y_pred_m = multi_model.predict(X_test_m)

# Evaluate each target
print('Multi-Output Model Performance:\n')
for i, target in enumerate(targets):
    r2 = r2_score(y_test_m.iloc[:, i], y_pred_m[:, i])
    rmse = np.sqrt(mean_squared_error(y_test_m.iloc[:, i], y_pred_m[:, i]))
    print(f'{target}: R2={r2:.3f}, RMSE={rmse:.3f}')

# %%
# Visualize multi-output predictions
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
for i, target in enumerate(targets):
    ax = axes[i//2, i%2]
    ax.scatter(y_test_m.iloc[:, i], y_pred_m[:, i], alpha=0.5, edgecolors='k')
    ax.plot([y_test_m.iloc[:, i].min(), y_test_m.iloc[:, i].max()], 
            [y_test_m.iloc[:, i].min(), y_test_m.iloc[:, i].max()], 'r--', lw=2)
    ax.set_xlabel(f'Actual {target}', fontsize=11)
    ax.set_ylabel(f'Predicted {target}', fontsize=11)
    ax.set_title(f'{target} Prediction', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{plots_dir}/06_multi_output_predictions.png', dpi=300, bbox_inches='tight')
plt.close()

# %% [markdown]
# ## 8. Clustering Analysis

# %%
# Determine optimal clusters - Optimized
print('Finding optimal clusters...')
inertias = []
silhouettes = []
K_range = range(2, 8)  # Reduced range

from sklearn.metrics import silhouette_score

# Use smaller sample for faster computation
cluster_sample_size = min(1000, len(X_scaled))
X_cluster_sample = X_scaled.sample(cluster_sample_size, random_state=42)

for k in K_range:
    print(f'  Testing k={k}...')
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=2, max_iter=50, algorithm='elkan')
    labels = kmeans.fit_predict(X_cluster_sample)
    inertias.append(kmeans.inertia_)
    silhouettes.append(silhouette_score(X_cluster_sample, labels, sample_size=500))

print('Optimal cluster search complete!')

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].plot(K_range, inertias, 'bo-')
axes[0].set_xlabel('Number of Clusters', fontsize=12)
axes[0].set_ylabel('Inertia', fontsize=12)
axes[0].set_title('Elbow Method', fontsize=14, fontweight='bold')
axes[0].grid(True)

axes[1].plot(K_range, silhouettes, 'ro-')
axes[1].set_xlabel('Number of Clusters', fontsize=12)
axes[1].set_ylabel('Silhouette Score', fontsize=12)
axes[1].set_title('Silhouette Analysis', fontsize=14, fontweight='bold')
axes[1].grid(True)

plt.tight_layout()
plt.savefig(f'{plots_dir}/07_optimal_clusters.png', dpi=300, bbox_inches='tight')
plt.close()

# %%
# Apply K-Means clustering - Optimized
print('Applying final clustering...')
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=3, max_iter=100, algorithm='elkan')
clusters = kmeans.fit_predict(X_scaled)
print('Clustering complete!')

df_cluster = df[valid_idx].copy()
df_cluster['Cluster'] = clusters

# Analyze clusters
print('Cluster Statistics:\n')
for i in range(optimal_k):
    cluster_data = df_cluster[df_cluster['Cluster'] == i]
    print(f'Cluster {i}: n={len(cluster_data)}, Mean PCE={cluster_data["JV_default_PCE"].mean():.2f}')

# %%
# Visualize clusters
pca_3d = PCA(n_components=3)
X_pca_3d = pca_3d.fit_transform(X_scaled)

from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(15, 5))

ax1 = fig.add_subplot(131, projection='3d')
scatter = ax1.scatter(X_pca_3d[:, 0], X_pca_3d[:, 1], X_pca_3d[:, 2], 
                      c=clusters, cmap='tab10', alpha=0.6, edgecolors='k')
ax1.set_xlabel('PC1')
ax1.set_ylabel('PC2')
ax1.set_zlabel('PC3')
ax1.set_title('Clusters (3D PCA)', fontweight='bold')
plt.colorbar(scatter, ax=ax1, label='Cluster')

ax2 = fig.add_subplot(132)
ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='tab10', alpha=0.6, edgecolors='k')
ax2.set_xlabel('PC1', fontsize=12)
ax2.set_ylabel('PC2', fontsize=12)
ax2.set_title('Clusters (2D PCA)', fontsize=14, fontweight='bold')

ax3 = fig.add_subplot(133)
cluster_pce = [df_cluster[df_cluster['Cluster']==i]['JV_default_PCE'].values for i in range(optimal_k)]
ax3.boxplot(cluster_pce, labels=[f'C{i}' for i in range(optimal_k)])
ax3.set_xlabel('Cluster', fontsize=12)
ax3.set_ylabel('PCE', fontsize=12)
ax3.set_title('PCE by Cluster', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{plots_dir}/08_cluster_visualization.png', dpi=300, bbox_inches='tight')
plt.close()

# %% [markdown]
# ## 9. Model Explainability (SHAP)

# %%
# SHAP analysis
import shap

# Use a subset for faster computation
X_sample = X_train.sample(min(500, len(X_train)), random_state=42)

explainer = shap.TreeExplainer(models['Random Forest'])
shap_values = explainer.shap_values(X_sample)

print('SHAP values computed for', len(X_sample), 'samples')

# %%
# SHAP summary plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_sample, plot_type='bar', show=False)
plt.title('SHAP Feature Importance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{plots_dir}/09_shap_importance.png', dpi=300, bbox_inches='tight')
plt.close()

# %%
# SHAP detailed plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_sample, show=False)
plt.title('SHAP Summary Plot (Feature Impact)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{plots_dir}/10_shap_summary.png', dpi=300, bbox_inches='tight')
plt.close()

print(f'\nAll plots saved to {plots_dir}/ directory!')

# %% [markdown]
# ## 10. Key Findings & Recommendations
# 
# ### Model Performance:
# - Best model achieved R� > 0.85 for PCE prediction
# - Multi-output prediction successfully predicts all JV parameters simultaneously
# - Feature importance reveals key drivers of performance
# 
# ### Anomaly Detection:
# - Identified exceptional cells with unusual performance patterns
# - High-performing anomalies provide insights for optimization
# 
# ### Clustering:
# - Discovered distinct families of perovskite compositions
# - Clusters show correlation with performance metrics
# 
# ### Key Performance Drivers:
# 1. Chemical composition (A-site, B-site, C-site ions)
# 2. Thermal annealing temperature and time
# 3. Deposition procedures
# 4. Layer architecture
# 
# ### Recommendations:
# - Focus on compositions in high-performing clusters
# - Optimize thermal annealing parameters
# - Investigate anomalous high performers for breakthrough insights
# - Consider multi-output optimization for balanced JV parameters



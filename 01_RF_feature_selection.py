

#%%

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance

# ==========================================
# 1. DEFINE YOUR PLOTTING HELPER
# ==========================================
def plot_predictions(y_true, y_pred):
    """Generates Parity and Residual plots side-by-side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Parity Plot
    ax1.scatter(y_true, y_pred, alpha=0.6, color='blue')
    ideal_line = [min(y_true), max(y_true)]
    ax1.plot(ideal_line, ideal_line, color='red', linestyle='--')
    ax1.set_title("Parity Plot (Actual vs Predicted)")
    ax1.set_xlabel("Actual Values")
    ax1.set_ylabel("Predicted Values")
    ax1.grid(True)
    
    # Residual Plot
    residuals = y_true - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.6, color='purple')
    ax2.axhline(y=0, color='red', linestyle='--')
    ax2.set_title("Residual Plot")
    ax2.set_xlabel("Predicted Values")
    ax2.set_ylabel("Residuals (Actual - Predicted)")
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()

# ==========================================
# 2. YOUR CUSTOM EVALUATION FUNCTION
# ==========================================
def eval_predictions(y_train_exp, y_train_pred, y_test_exp=None, y_test_pred=None, plot_pred=True):
    """
    Evaluates the predictions of a regression model using R2, MAE, and RMSE metrics.
    Plots: parity and residuals.
    Evaluation of testdata if present, otherwise only train data.
    """
    print("==========================================")
    print("Evaluation of train data:")
    print("==========================================")
    train_r2 = r2_score(y_train_exp, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train_exp, y_train_pred))
    train_mae = mean_absolute_error(y_train_exp, y_train_pred)
    print(f"R2 Score    : {train_r2:.2f}")
    print(f"MAE         : {train_mae:.2f}") 
    print(f"RMSE        : {train_rmse:.2f}") 
    print(f"y pred min : {y_train_pred.min():.4f}")
    print(f"y pred max : {y_train_pred.max():.4f}")  
    if plot_pred:
        plot_predictions(y_train_exp, y_train_pred)
    
    if y_test_exp is not None and y_test_pred is not None:
        print("\n==========================================")
        print("Evaluation of test (validation) data:")
        print("==========================================")
        test_r2 = r2_score(y_test_exp, y_test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test_exp, y_test_pred))
        test_mae = mean_absolute_error(y_test_exp, y_test_pred)
        print(f"R2 Score    : {test_r2:.2f}")
        print(f"MAE         : {test_mae:.2f}")
        print(f"RMSE        : {test_rmse:.2f}")
        print(f"y pred min : {y_test_pred.min():.4f}")
        print(f"y pred max : {y_test_pred.max():.4f}")
        if plot_pred:    
            plot_predictions(y_test_exp, y_test_pred)

#%
# Dataset
# ==========================================
# 3. GENERATE SYNTHETIC DATA & TRAIN MODEL
# ==========================================
np.random.seed(42)
X = pd.DataFrame(np.random.randint(0, 2, size=(500, 20)), columns=[f'f_{i}' for i in range(20)])
y = 10 * X['f_0'] - 7 * X['f_1'] + np.random.normal(0, 2, size=500)




X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(max_depth=4, min_samples_leaf=10, random_state=42)
model.fit(X_train, y_train)

# ==========================================
# 4. GENERATE PREDICTIONS
# ==========================================
y_train_pred = model.predict(X_train)
y_val_pred = model.predict(X_val)

# ==========================================
# 5. USE YOUR FUNCTION
# ==========================================
# Passing 'X_val' outputs as your 'test' parameters
eval_predictions(
    y_train_exp=y_train, 
    y_train_pred=y_train_pred, 
    y_test_exp=y_val, 
    y_test_pred=y_val_pred, 
    plot_pred=True
)


# ==========================================
# 6. CALCULATE IMPORTANCES
# ==========================================
# Built-in MDI Importance
mdi_importance = model.feature_importances_

# Unbiased Permutation Importance (evaluated on validation set)
perm_result = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=42)
perm_importance = perm_result.importances_mean

# Combine and print the results
importance_df = pd.DataFrame({
    'Feature': X.columns,
    'MDI_Importance (Train)': mdi_importance,
    'Perm_Importance (Val)': perm_importance
}).sort_values(by='Perm_Importance (Val)', ascending=False)

print("\n==========================================")
print("FEATURE IMPORTANCE RANKING:")
print("==========================================")
print(importance_df.to_string(index=False))
# %%

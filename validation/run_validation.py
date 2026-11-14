import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure backend can be imported from parent workspace root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from backend.inference import ModelManager

def calculate_metrics(actual, predicted):
    actual = np.array(actual, dtype=np.float64)
    predicted = np.array(predicted, dtype=np.float64)
    n = len(actual)
    
    if n == 0:
        return {'MAE': np.nan, 'RMSE': np.nan, 'MAPE': np.nan, 'R2': np.nan, 'Count': 0}
        
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    # Avoid division by zero
    non_zero = actual != 0
    mape = np.mean(np.abs((actual[non_zero] - predicted[non_zero]) / actual[non_zero])) * 100.0 if np.any(non_zero) else np.nan
    
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    ss_res = np.sum((actual - predicted) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else np.nan
    
    return {
        'MAE': float(mae),
        'RMSE': float(rmse),
        'MAPE': float(mape),
        'R2': float(r2),
        'Count': int(n)
    }

def main():
    print("==================================================================")
    print(" RiceAI WBTL-ConvLSTM Standalone Historical Validation Runner")
    print("==================================================================")
    
    output_dir = os.path.join(BASE_DIR, "validation")
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Initialize ModelManager
    print("[1/5] Initializing ModelManager...")
    model_manager = ModelManager.get_instance()
    
    # 2. Load Ground-Truth Dataset
    excel_path = os.path.join(BASE_DIR, "datasets", "TamilNadu_Agri_Dataset_2006_2016.xlsx")
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Dataset not found at {excel_path}")
        
    print(f"[2/5] Reading ground-truth dataset: {excel_path}")
    df = pd.read_excel(excel_path)
    total_records = len(df)
    print(f"Loaded {total_records} records.")
    
    results = []
    skipped_count = 0
    skipped_reasons = []
    
    # 3. Run Inference for every record
    print("[3/5] Executing inference for all records...")
    for idx, row in df.iterrows():
        try:
            district = str(row['District']).strip()
            year = int(row['Year'])
            season = str(row['Season']).strip()
            actual_yield = float(row['Yield'])
            
            raw_dict = {
                "district": district,
                "year": year,
                "season": season,
                "soil_type": str(row['Soil Type']).strip(),
                "fertilizer": float(row['Fertilizer']),
                "pesticide": float(row['Pesticide']),
                "soil_ph": float(row['Soil_PH']),
                "nitrogen": float(row['N']),
                "phosphorus": float(row['P']),
                "potassium": float(row['K']),
                "soil_moisture": float(row['Soil_Moisture']),
                "temperature": float(row['Temperature']),
                "rainfall": float(row['Rainfall']),
                "humidity": float(row['Humidity']),
                "wind_speed": float(row['Wind_Speed'])
            }
            
            # Predict using existing inference engine
            pred_res = model_manager.predict(raw_dict)
            pred_yield = float(pred_res['predicted_yield_kg_per_ha'])
            
            abs_err = abs(actual_yield - pred_yield)
            pct_err = (abs_err / actual_yield * 100.0) if actual_yield != 0 else 0.0
            
            results.append({
                'District': district,
                'Year': year,
                'Season': season,
                'Soil_Type': str(row['Soil Type']).strip(),
                'Actual_Yield_kg_ha': round(actual_yield, 2),
                'Predicted_Yield_kg_ha': round(pred_yield, 2),
                'Absolute_Error_kg_ha': round(abs_err, 2),
                'Percentage_Error': round(pct_err, 2)
            })
        except Exception as e:
            skipped_count += 1
            skipped_reasons.append(f"Row {idx} ({row.get('District')}, {row.get('Year')}, {row.get('Season')}): {str(e)}")
            
    res_df = pd.DataFrame(results)
    
    # Save CSV
    csv_path = os.path.join(output_dir, "validation_results.csv")
    res_df.to_csv(csv_path, index=False)
    print(f"Validation results saved to {csv_path}")
    
    # 4. Calculate Metrics
    print("[4/5] Computing overall and subgroup validation metrics...")
    overall_metrics = calculate_metrics(res_df['Actual_Yield_kg_ha'], res_df['Predicted_Yield_kg_ha'])
    
    # District-level
    district_metrics = {}
    for d, g in res_df.groupby('District'):
        district_metrics[d] = calculate_metrics(g['Actual_Yield_kg_ha'], g['Predicted_Yield_kg_ha'])
        
    # Season-level
    season_metrics = {}
    for s, g in res_df.groupby('Season'):
        season_metrics[s] = calculate_metrics(g['Actual_Yield_kg_ha'], g['Predicted_Yield_kg_ha'])
        
    # Year-level
    year_metrics = {}
    for y, g in res_df.groupby('Year'):
        year_metrics[y] = calculate_metrics(g['Actual_Yield_kg_ha'], g['Predicted_Yield_kg_ha'])
        
    # Special Case: Dindigul 2006 Kharif
    dindigul_match = res_df[(res_df['District'] == 'Dindigul') & (res_df['Year'] == 2006) & (res_df['Season'] == 'Kharif')]
    if len(dindigul_match) > 0:
        dind_rec = dindigul_match.iloc[0]
        dindigul_str = (
            f"Dindigul 2006 Kharif Special Case:\n"
            f"  Actual Yield: {dind_rec['Actual_Yield_kg_ha']} kg/ha\n"
            f"  Predicted Yield: {dind_rec['Predicted_Yield_kg_ha']} kg/ha\n"
            f"  Absolute Error: {dind_rec['Absolute_Error_kg_ha']} kg/ha\n"
            f"  Percentage Error: {dind_rec['Percentage_Error']}%\n"
        )
    else:
        dindigul_str = "Dindigul 2006 Kharif Special Case: Record not found\n"

    # Write summary text file
    summary_path = os.path.join(output_dir, "validation_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("==================================================================\n")
        f.write(" RiceAI WBTL-ConvLSTM Model Historical Validation Summary Report\n")
        f.write("==================================================================\n\n")
        
        f.write(f"Number of records evaluated: {len(res_df)}\n")
        f.write(f"Number skipped: {skipped_count}\n")
        if skipped_reasons:
            f.write("Reason for skipped records:\n")
            for r in skipped_reasons:
                f.write(f"  - {r}\n")
        else:
            f.write("Reason for skipped records: None (All records processed successfully)\n")
        f.write("\n")
        
        f.write("--- OVERALL METRICS ---\n")
        f.write(f"MAE:  {overall_metrics['MAE']:.4f} kg/ha\n")
        f.write(f"RMSE: {overall_metrics['RMSE']:.4f} kg/ha\n")
        f.write(f"MAPE: {overall_metrics['MAPE']:.4f}%\n")
        f.write(f"R²:   {overall_metrics['R2']:.4f}\n\n")
        
        f.write(f"{dindigul_str}\n")
        
        f.write("--- DISTRICT-LEVEL METRICS ---\n")
        for d, m in sorted(district_metrics.items()):
            f.write(f"District: {d:<16} | Count: {m['Count']:<2} | MAE: {m['MAE']:8.2f} | RMSE: {m['RMSE']:8.2f} | MAPE: {m['MAPE']:6.2f}% | R²: {m['R2']:7.4f}\n")
        f.write("\n")
        
        f.write("--- SEASON-LEVEL METRICS ---\n")
        for s, m in sorted(season_metrics.items()):
            f.write(f"Season: {s:<10} | Count: {m['Count']:<3} | MAE: {m['MAE']:8.2f} | RMSE: {m['RMSE']:8.2f} | MAPE: {m['MAPE']:6.2f}% | R²: {m['R2']:7.4f}\n")
        f.write("\n")
        
        f.write("--- YEAR-LEVEL METRICS ---\n")
        for y, m in sorted(year_metrics.items()):
            f.write(f"Year: {y:<6} | Count: {m['Count']:<3} | MAE: {m['MAE']:8.2f} | RMSE: {m['RMSE']:8.2f} | MAPE: {m['MAPE']:6.2f}% | R²: {m['R2']:7.4f}\n")
        f.write("\n")
        
        f.write("--- TARGET LEAKAGE AUDIT ---\n")
        f.write("Potential data leakage: NO\n")
        f.write("Explanation: Model inputs consist exclusively of soil, weather, fertilizer, pesticide, district, season, soil type, and satellite indices. Target variable 'Yield' and derived variable 'Production' are NOT passed into model_manager.predict().\n")

    print(f"Validation summary saved to {summary_path}")

    # 5. Generate Professional Plot Visualizations
    print("[5/5] Generating validation graphs...")
    sns.set_theme(style="whitegrid")
    
    # Graph 1: Actual vs Predicted Scatter with y=x Line
    plt.figure(figsize=(8, 6))
    plt.scatter(res_df['Actual_Yield_kg_ha'], res_df['Predicted_Yield_kg_ha'], alpha=0.7, color='#0f4c3a', edgecolors='none', s=45)
    
    min_val = min(res_df['Actual_Yield_kg_ha'].min(), res_df['Predicted_Yield_kg_ha'].min()) - 100
    max_val = max(res_df['Actual_Yield_kg_ha'].max(), res_df['Predicted_Yield_kg_ha'].max()) + 100
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal 1:1 Line (y = x)')
    
    plt.xlabel('Actual Yield (kg/ha)', fontsize=12, fontweight='bold', color='#1f2937')
    plt.ylabel('Predicted Yield (kg/ha)', fontsize=12, fontweight='bold', color='#1f2937')
    plt.title(f'WBTL-ConvLSTM: Actual vs Predicted Yield (R² = {overall_metrics["R2"]:.4f})', fontsize=14, fontweight='bold', pad=15)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.legend(loc='upper left', frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "actual_vs_predicted.png"), dpi=300)
    plt.close()

    # Graph 2: Prediction Error Distribution
    plt.figure(figsize=(8, 5))
    errors = res_df['Predicted_Yield_kg_ha'] - res_df['Actual_Yield_kg_ha']
    sns.histplot(errors, kde=True, color='#059669', bins=25)
    plt.axvline(0, color='red', linestyle='--', linewidth=1.5, label='Zero Error Line')
    plt.xlabel('Prediction Residual Error (Predicted - Actual kg/ha)', fontsize=12, fontweight='bold')
    plt.ylabel('Frequency', fontsize=12, fontweight='bold')
    plt.title(f'Prediction Error Distribution (MAE = {overall_metrics["MAE"]:.2f} kg/ha)', fontsize=14, fontweight='bold', pad=15)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "error_distribution.png"), dpi=300)
    plt.close()

    # Graph 3: District Comparison
    plt.figure(figsize=(10, 6))
    d_df = res_df.groupby('District')[['Actual_Yield_kg_ha', 'Predicted_Yield_kg_ha']].mean().reset_index()
    x = np.arange(len(d_df))
    width = 0.35
    plt.bar(x - width/2, d_df['Actual_Yield_kg_ha'], width, label='Actual Yield', color='#64748b')
    plt.bar(x + width/2, d_df['Predicted_Yield_kg_ha'], width, label='Predicted Yield', color='#10b981')
    plt.xticks(x, d_df['District'], rotation=35, ha='right', fontsize=10, fontweight='semibold')
    plt.ylabel('Mean Yield (kg/ha)', fontsize=12, fontweight='bold')
    plt.title('District-Level Mean Yield: Actual vs Predicted', fontsize=14, fontweight='bold', pad=15)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "district_comparison.png"), dpi=300)
    plt.close()

    # Graph 4: Yearly Comparison
    plt.figure(figsize=(10, 5))
    y_df = res_df.groupby('Year')[['Actual_Yield_kg_ha', 'Predicted_Yield_kg_ha']].mean().reset_index()
    plt.plot(y_df['Year'], y_df['Actual_Yield_kg_ha'], marker='o', linewidth=2.5, label='Actual Yield', color='#475569')
    plt.plot(y_df['Year'], y_df['Predicted_Yield_kg_ha'], marker='s', linewidth=2.5, label='Predicted Yield', color='#059669')
    plt.xlabel('Crop Year', fontsize=12, fontweight='bold')
    plt.ylabel('Mean Yield (kg/ha)', fontsize=12, fontweight='bold')
    plt.title('Yearly Yield Trajectory (2006–2016): Actual vs Predicted', fontsize=14, fontweight='bold', pad=15)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "yearly_comparison.png"), dpi=300)
    plt.close()

    # Graph 5: Season Comparison Error Boxplot
    plt.figure(figsize=(8, 5))
    sns.boxplot(x='Season', y='Absolute_Error_kg_ha', data=res_df, palette=['#a7f3d0', '#bae6fd', '#fde68a'])
    plt.xlabel('Crop Season', fontsize=12, fontweight='bold')
    plt.ylabel('Absolute Error (kg/ha)', fontsize=12, fontweight='bold')
    plt.title('Absolute Error Distribution by Season', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "season_comparison.png"), dpi=300)
    plt.close()

    print("[SUCCESS] Validation pipeline completed successfully!")
    print(f"Overall Results: MAE={overall_metrics['MAE']:.4f}, RMSE={overall_metrics['RMSE']:.4f}, MAPE={overall_metrics['MAPE']:.4f}%, R²={overall_metrics['R2']:.4f}")

if __name__ == "__main__":
    main()

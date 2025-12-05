## CS3244 Stock Market Forecasting — Project Guide

### 1. Environment Setup

1. Create and activate a virtual environment.
   ```bash
   conda create -n stock_forecasting
   conda activate stock_forecasting
   ```
2. Install dependencies.
   ```bash
   pip install -r requirements.txt
   ```

### 2. Data Layout

```
data/
├── raw/
├── external/
└── processed/
notebook/
results/
src/
```

### 3. Pipeline Steps

1. **Preprocess base data**
   ```bash
   python -m src.data_preprocessing
   ```
   Generates `data/processed/master_data.csv` by merging VOO OHLCV with macro indicators (VIX, TNX, DXY).

2. **Engineer features and targets**
   ```bash
   python -m src.feature_engineering
   ```
   Creates `data/processed/features.csv` with technical indicators, calendar variables, and 1/5/10-day forward targets (both regression and classification labels).

3. **Run feature selection**
   ```bash
   python -m src.feature_selection
   ```
   Produces `results/feature_selection/selected_features.json`, which the modelling scripts consume.

4. *(Optional)* **Add HMM regimes**
   ```bash
   python -m src.regime_clustering --states 3
   ```
   Produces `data/processed/features_with_regimes.csv`, which includes `market_regime` and posterior probabilities per regime. Use this file as the `--features` input for the modelling scripts if you want regime-aware runs.

### 4. Modelling Stages

Each stage mirrors the project storytelling: from simple single-day models to multi-horizon deep learning. Every script evaluates all models we tried (classification + regression where applicable), prints validation/test metrics, **and writes a structured JSON summary to `results/`** (e.g., `results/single_day_simple.json`, `results/multi_day_complex_h10.json`).

#### 4.1 Single-day, Simple models
```bash
python -m src.single_day_simple
```
Models: PrevDayDirection, Logistic Regression, Linear SVM (classification) and Linear/Ridge/Lasso/ElasticNet/GBRT/Historical-Mean (regression).

Walk-forward baselines (expanding or fixed windows, default 252 rows):
```bash
python -m src.single_day_simple_walkforward --window-type fixed --window-size 252
```

#### 4.2 Single-day, Complex models
```bash
python -m src.single_day_complex --models LSTM GRU Transformer
```
Runs LSTM, GRU, and Transformer variants on classification and regression targets (horizon = 1). Adjust `--lookback`, `--epochs`, `--batch-size`, or choose specific `--models` as needed.

Walk-forward sequences (quarterly retrain; expanding or fixed windows):
```bash
python -m src.single_day_complex_walkforward --window-type fixed --window-size 252 --lookback 60 --epochs 10
```

#### 4.3 Multi-day, Simple models
```bash
python -m src.multi_day_simple --horizon 10
```
Supports any horizon ≥1 (we mainly use 5 and 10). Evaluates Logistic/SVM/SVM-balanced for classification and Ridge/Lasso/ElasticNet/GBRT/Historical-Mean for regression.

Walk-forward baselines:
```bash
python -m src.multi_day_simple_walkforward --horizon 5 --window-type fixed --window-size 252
python -m src.multi_day_simple_walkforward --horizon 10 --window-type fixed --window-size 252
```

#### 4.4 Multi-day, Complex models
```bash
python -m src.multi_day_complex --horizon 10 --models LSTM GRU Transformer
```
Trains deep sequence models for the chosen horizon, reporting metrics for both classification and regression tasks.

Walk-forward sequences (quarterly retrain):
```bash
python -m src.multi_day_complex_walkforward --horizon 10 --window-type fixed --window-size 252 --lookback 60 --epochs 10
```

**Confusion Matrix Convention**  
Classification JSON summaries include `confusion_matrix`, stored as `[[TN, FP], [FN, TP]]`:
- `TN`: true negatives (actual 0, predicted 0)
- `FP`: false positives (actual 0, predicted 1)
- `FN`: false negatives (actual 1, predicted 0)
- `TP`: true positives (actual 1, predicted 1)  

### 5. Full Pipeline

```bash
python -m src.data_preprocessing
python -m src.feature_engineering
python -m src.feature_selection
python -m src.single_day_simple
python -m src.single_day_complex --models LSTM
python -m src.multi_day_simple --horizon 5
python -m src.multi_day_complex --horizon 10 --models LSTM GRU Transformer
# Walk-forward examples
python -m src.single_day_simple_walkforward --window-type fixed --window-size 252
python -m src.multi_day_simple_walkforward --horizon 10 --window-type fixed --window-size 252
python -m src.single_day_complex_walkforward --window-type fixed --window-size 252
python -m src.multi_day_complex_walkforward --horizon 10 --window-type fixed --window-size 252
python -m src.error_analysis
```

### 6. Extra Exploration in src folder (used in presentation)
* `src/simple_model_and_regime_clustering_exploration.ipynb`
   - Exploration done on simple models (elastic net, logistic regression) and regime clustering
   - gets coefficients of models, regime cluster information and counts

* `src/gru_exploration.ipynb`
   - SHAP for GRU model
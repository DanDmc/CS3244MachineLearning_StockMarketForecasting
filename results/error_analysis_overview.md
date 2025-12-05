# Error Analysis Overview (src pipeline)

## multi_day_complex (horizon=10)
### Classification metrics (test set)
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|10 | complex | PrevDayDirection | 0.5509 | 0.6667 | 0.5051 | 0.7565 | |
|10 | complex | LSTM | 0.6154 | 0.6591 | 0.8359 | 0.9451 | |
|10 | complex | GRU | 0.8462 | 0.8938 | 0.9168 | 0.9735 | Top accuracy (classification), Top F1 (classification)|
|10 | complex | Transformer | 0.2436 | 0.0000 | 0.6463 | 0.8336 | |
- Best F1: **GRU** (0.8938); worst: **LSTM** (0.6591).

### Regression metrics (test set)
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|10 | complex | LSTM | 0.0001 | 0.0093 | -0.2582 | 0.7308|
|10 | complex | GRU | 0.0003 | 0.0149 | -1.7500 | 0.2692|
|10 | complex | Transformer | 0.0002 | 0.0108 | -0.7546 | 0.5641|
- Best R²: **LSTM** (-0.2581888362196707), worst: **GRU** (-1.7499826578250568).
  All regressors show negative R², indicating they underperform the mean baseline.

## multi_day_complex (horizon=5)
### Classification metrics (test set)
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|5 | complex | LSTM | 0.3269 | 0.0000 | 0.5711 | 0.7651 | |
|5 | complex | GRU | 0.7051 | 0.7444 | 0.8295 | 0.8962 | Top accuracy (classification), Top F1 (classification)|
|5 | complex | Transformer | 0.3397 | 0.0550 | 0.5860 | 0.7663 | |
- Best F1: **GRU** (0.7444); worst: **Transformer** (0.0550).

### Regression metrics (test set)
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|5 | complex | LSTM | 0.0001 | 0.0057 | -0.0578 | 0.6731|
|5 | complex | GRU | 0.0001 | 0.0060 | -0.1314 | 0.6731|
|5 | complex | Transformer | 0.0001 | 0.0074 | -0.5394 | 0.6731|
- Best R²: **LSTM** (-0.057793423479638006), worst: **Transformer** (-0.5393529958656502).
  All regressors show negative R², indicating they underperform the mean baseline.

## multi_day_complex_walkforward (horizon=10)

### Regression metrics (test set)
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|10 | complex | LSTM_WalkForward | 0.0002 | 0.0097 | -0.3692 | 0.7546|
|10 | complex | GRU_WalkForward | 0.0002 | 0.0111 | -0.7312 | 0.3889|
|10 | complex | Transformer_WalkForward | 0.0081 | 0.0688 | -72.2298 | 0.7546|
- Best R²: **LSTM_WalkForward** (-0.3691545917303205), worst: **Transformer_WalkForward** (-72.22976869956129).
  All regressors show negative R², indicating they underperform the mean baseline.

## multi_day_complex_walkforward (horizon=5)

### Regression metrics (test set)
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|5 | complex | LSTM_WalkForward | 0.0001 | 0.0101 | -1.4552 | 0.3704|
|5 | complex | GRU_WalkForward | 0.0014 | 0.0264 | -23.1173 | 0.4306|
|5 | complex | Transformer_WalkForward | 0.0201 | 0.0907 | -334.8124 | 0.4769|
- Best R²: **LSTM_WalkForward** (-1.455173135399915), worst: **Transformer_WalkForward** (-334.81239633483005).
  All regressors show negative R², indicating they underperform the mean baseline.

## multi_day_prevday (horizon=10)
### Classification metrics (test set)
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|10 | baseline | PrevDayDirection | 0.5509 | 0.6667 | 0.5051 | 0.7565 | Top accuracy (classification), Top F1 (classification)|
- Best F1: **PrevDayDirection** (0.6667); worst: **PrevDayDirection** (0.6667).
  The best classifier still yields subpar ROC-AUC (<0.55), hinting at noisy targets.

## multi_day_prevday (horizon=5)
### Classification metrics (test set)
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|5 | baseline | PrevDayDirection | 0.5787 | 0.6715 | 0.5509 | 0.7128 | Top accuracy (classification), Top F1 (classification)|
- Best F1: **PrevDayDirection** (0.6715); worst: **PrevDayDirection** (0.6715).

## multi_day_simple (horizon=10)
### Classification metrics (test set)
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|10 | simple | PrevDayDirection | 0.5509 | 0.6667 | 0.5051 | 0.7565 | |
|10 | simple | LogisticRegression | 0.8426 | 0.8924 | 0.9109 | 0.9699 | Top accuracy (classification), Top F1 (classification)|
|10 | simple | LinearSVM | 0.7963 | 0.8503 | 0.9221 | 0.9745 | |
|10 | simple | LinearSVMBalanced | 0.7731 | 0.8293 | 0.9218 | 0.9742 | |
- Best F1: **LogisticRegression** (0.8924); worst: **PrevDayDirection** (0.6667).

### Regression metrics (test set)
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|10 | simple | Ridge | 0.0001 | 0.0064 | 0.4436 | 0.7639|
|10 | simple | Ridge_z | 4.7579 | 1.6288 | 0.3711 | 0.8426|
|10 | simple | Lasso | 0.0000 | 0.0050 | 0.6194 | 0.8519|
|10 | simple | ElasticNet | 0.0000 | 0.0046 | 0.6755 | 0.8657|
|10 | simple | GradientBoosting | 0.0001 | 0.0089 | 0.0245 | 0.6065|
|10 | simple | HistoricalMean | 0.0001 | 0.0084 | -0.0249 | 0.7546|
- Best R²: **ElasticNet** (0.675466437380759), worst: **HistoricalMean** (-0.02491735568901743).

## multi_day_simple (horizon=5)
### Classification metrics (test set)
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|5 | simple | LogisticRegression | 0.7222 | 0.7656 | 0.8455 | 0.9233 | Top accuracy (classification), Top F1 (classification)|
|5 | simple | LinearSVM | 0.5648 | 0.5481 | 0.8391 | 0.9170 | |
|5 | simple | LinearSVMBalanced | 0.5463 | 0.5196 | 0.8383 | 0.9168 | |
- Best F1: **LogisticRegression** (0.7656); worst: **LinearSVMBalanced** (0.5196).

### Regression metrics (test set)
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|5 | simple | Ridge | 0.0000 | 0.0051 | 0.3385 | 0.6852|
|5 | simple | Ridge_z | 2.8572 | 1.3093 | 0.2099 | 0.7593|
|5 | simple | Lasso | 0.0000 | 0.0050 | 0.3220 | 0.7407|
|5 | simple | ElasticNet | 0.0000 | 0.0041 | 0.5348 | 0.7546|
|5 | simple | GradientBoosting | 0.0001 | 0.0111 | -1.4909 | 0.4537|
|5 | simple | HistoricalMean | 0.0001 | 0.0061 | -0.0134 | 0.6898|
- Best R²: **ElasticNet** (0.5348154465444699), worst: **GradientBoosting** (-1.490903561336344).

## multi_day_simple_walkforward (horizon=10)
### Classification metrics (test set)
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|10 | simple | PrevDayDirection | 0.5509 | 0.6667 | 0.5051 | 0.7565 | |
|10 | simple | LogisticRegression_WalkForward | 0.7870 | 0.8456 | 0.8754 | 0.9524 | Top accuracy (classification)|
|10 | simple | LinearSVM_WalkForward | 0.7500 | 0.8516 | 0.6280 | 0.8163 | Top F1 (classification)|
|10 | simple | LinearSVMBalanced_WalkForward | 0.7500 | 0.8383 | 0.7699 | 0.9052 | |
- Best F1: **LinearSVM_WalkForward** (0.8516); worst: **PrevDayDirection** (0.6667).

### Regression metrics (test set)
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|10 | simple | Ridge_WalkForward | 0.0000 | 0.0049 | 0.6400 | 0.8380|
|10 | simple | Ridge_z_WalkForward | 3.4001 | 1.4228 | 0.5506 | 0.8611|
|10 | simple | Lasso_WalkForward | 0.0000 | 0.0055 | 0.5512 | 0.8148|
|10 | simple | ElasticNet_WalkForward | 0.0000 | 0.0047 | 0.6605 | 0.8519|
|10 | simple | GradientBoosting_WalkForward | 0.0001 | 0.0069 | 0.3277 | 0.7824|
|10 | simple | HistoricalMean_WalkForward | 0.0001 | 0.0083 | 0.0387 | 0.7546|
- Best R²: **ElasticNet_WalkForward** (0.66053289294479), worst: **HistoricalMean_WalkForward** (0.03867076703269645).

## multi_day_simple_walkforward (horizon=5)
### Classification metrics (test set)
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|5 | simple | PrevDayDirection | 0.5787 | 0.6715 | 0.5509 | 0.7128 | |
|5 | simple | LogisticRegression_WalkForward | 0.5880 | 0.6426 | 0.7102 | 0.8203 | |
|5 | simple | LinearSVM_WalkForward | 0.6713 | 0.7977 | 0.6184 | 0.7865 | |
|5 | simple | LinearSVMBalanced_WalkForward | 0.6852 | 0.7988 | 0.6162 | 0.7882 | Top accuracy (classification), Top F1 (classification)|
- Best F1: **LinearSVMBalanced_WalkForward** (0.7988); worst: **LogisticRegression_WalkForward** (0.6426).

### Regression metrics (test set)
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|5 | simple | Ridge_WalkForward | 0.0000 | 0.0040 | 0.5251 | 0.7870|
|5 | simple | Ridge_z_WalkForward | 2.0491 | 1.0835 | 0.4334 | 0.7731|
|5 | simple | Lasso_WalkForward | 0.0000 | 0.0053 | 0.2301 | 0.6898|
|5 | simple | ElasticNet_WalkForward | 0.0000 | 0.0042 | 0.4980 | 0.7546|
|5 | simple | GradientBoosting_WalkForward | 0.0000 | 0.0052 | 0.3257 | 0.7546|
|5 | simple | HistoricalMean_WalkForward | 0.0001 | 0.0061 | 0.0147 | 0.6898|
- Best R²: **Ridge_WalkForward** (0.5251160297047375), worst: **HistoricalMean_WalkForward** (0.014670005033788569).

## single_day_complex (horizon=1)
### Classification metrics (test set)
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|1 | complex | PrevDayDirection | 0.5046 | 0.5804 | 0.4880 | 0.5822 | Top accuracy (classification), Top F1 (classification)|
|1 | complex | LSTM | 0.3910 | 0.2276 | 0.4340 | 0.5834 | |
|1 | complex | GRU | 0.3910 | 0.0000 | 0.4816 | 0.5930 | |
|1 | complex | Transformer | 0.3910 | 0.0000 | 0.4217 | 0.5535 | |
- Best F1: **PrevDayDirection** (0.5804); worst: **LSTM** (0.2276).
  The best classifier still yields subpar ROC-AUC (<0.55), hinting at noisy targets.

### Regression metrics (test set)
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|1 | complex | LSTM | 0.0000 | 0.0028 | -0.0058 | 0.6090|
|1 | complex | GRU | 0.0000 | 0.0031 | -0.0872 | 0.6090|
|1 | complex | Transformer | 0.0001 | 0.0070 | -2.7539 | 0.6090|
- Best R²: **LSTM** (-0.005795908003776606), worst: **Transformer** (-2.7538996215137157).
  All regressors show negative R², indicating they underperform the mean baseline.

## single_day_complex_walkforward (horizon=1)

### Regression metrics (test set)
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|1 | complex | LSTM_WalkForward | 0.0001 | 0.0078 | -4.5280 | 0.5509|
|1 | complex | GRU_WalkForward | 0.0001 | 0.0068 | -3.4579 | 0.4815|
|1 | complex | Transformer_WalkForward | 0.0022 | 0.0356 | -121.4824 | 0.5509|
- Best R²: **GRU_WalkForward** (-3.457868292001473), worst: **Transformer_WalkForward** (-121.48241699214942).
  All regressors show negative R², indicating they underperform the mean baseline.

## single_day_prevday (horizon=1)
### Classification metrics (test set)
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|1 | baseline | PrevDayDirection | 0.5046 | 0.5804 | 0.4880 | 0.5822 | Top accuracy (classification), Top F1 (classification)|
- Best F1: **PrevDayDirection** (0.5804); worst: **PrevDayDirection** (0.5804).
  The best classifier still yields subpar ROC-AUC (<0.55), hinting at noisy targets.

## single_day_simple (horizon=1)
### Classification metrics (test set)
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|1 | simple | PrevDayDirection | 0.5046 | 0.5804 | 0.4880 | 0.5822 | |
|1 | simple | LogisticRegression | 0.4120 | 0.0000 | 0.4770 | 0.5729 | |
|1 | simple | LinearSVM | 0.5880 | 0.7405 | 0.5871 | 0.6554 | Top accuracy (classification), Top F1 (classification)|
- Best F1: **LinearSVM** (0.7405); worst: **PrevDayDirection** (0.5804).

### Regression metrics (test set)
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|1 | simple | LinearRegression | 0.0000 | 0.0050 | -1.0234 | 0.4074|
|1 | simple | Ridge | 0.0000 | 0.0047 | -0.8160 | 0.4120|
|1 | simple | Lasso | 0.0000 | 0.0029 | -0.0013 | 0.5880|
|1 | simple | ElasticNet | 0.0000 | 0.0029 | -0.0013 | 0.5880|
|1 | simple | GradientBoosting | 0.0001 | 0.0100 | -5.7122 | 0.4120|
|1 | simple | HistoricalMean | 0.0000 | 0.0029 | -0.0013 | 0.5880|
- Best R²: **Lasso** (-0.0013332665367822294), worst: **GradientBoosting** (-5.712240358142905).
  All regressors show negative R², indicating they underperform the mean baseline.

## single_day_simple_walkforward (horizon=1)
### Classification metrics (test set)
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|1 | simple | PrevDayDirection | 0.5046 | 0.5804 | 0.4880 | 0.5822 | |
|1 | simple | LogisticRegression_WalkForward | 0.5324 | 0.6100 | 0.5246 | 0.6008 | |
|1 | simple | LinearSVM_WalkForward | 0.5648 | 0.6690 | 0.5414 | 0.6265 | Top accuracy (classification), Top F1 (classification)|
- Best F1: **LinearSVM_WalkForward** (0.6690); worst: **PrevDayDirection** (0.5804).
  The best classifier still yields subpar ROC-AUC (<0.55), hinting at noisy targets.

### Regression metrics (test set)
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|1 | simple | LinearRegression_WalkForward | 0.0000 | 0.0039 | -0.9297 | 0.4861|
|1 | simple | Ridge_WalkForward | 0.0000 | 0.0034 | -0.2689 | 0.5000|
|1 | simple | Lasso_WalkForward | 0.0000 | 0.0029 | -0.0015 | 0.5880|
|1 | simple | ElasticNet_WalkForward | 0.0000 | 0.0029 | -0.0015 | 0.5880|
|1 | simple | GradientBoosting_WalkForward | 0.0000 | 0.0051 | -1.3510 | 0.4769|
- Best R²: **Lasso_WalkForward** (-0.001499089986095159), worst: **GradientBoosting_WalkForward** (-1.3510081563255918).
  All regressors show negative R², indicating they underperform the mean baseline.

# Consolidated classification summary
|horizon | stage_type | model | accuracy | f1 | roc_auc | pr_auc | comment|
|-- | -- | -- | -- | -- | -- | -- | --|
|1 | baseline | PrevDayDirection | 0.5046 | 0.5804 | 0.4880 | 0.5822 | Top accuracy (classification), Top F1 (classification)|
|1 | complex | PrevDayDirection | 0.5046 | 0.5804 | 0.4880 | 0.5822 | Top accuracy (classification), Top F1 (classification)|
|1 | complex | LSTM | 0.3910 | 0.2276 | 0.4340 | 0.5834 | |
|1 | complex | GRU | 0.3910 | 0.0000 | 0.4816 | 0.5930 | |
|1 | complex | Transformer | 0.3910 | 0.0000 | 0.4217 | 0.5535 | |
|1 | simple | PrevDayDirection | 0.5046 | 0.5804 | 0.4880 | 0.5822 | |
|1 | simple | LogisticRegression | 0.4120 | 0.0000 | 0.4770 | 0.5729 | |
|1 | simple | LinearSVM | 0.5880 | 0.7405 | 0.5871 | 0.6554 | Top accuracy (classification), Top F1 (classification)|
|1 | simple | PrevDayDirection | 0.5046 | 0.5804 | 0.4880 | 0.5822 | |
|1 | simple | LogisticRegression_WalkForward | 0.5324 | 0.6100 | 0.5246 | 0.6008 | |
|1 | simple | LinearSVM_WalkForward | 0.5648 | 0.6690 | 0.5414 | 0.6265 | Top accuracy (classification), Top F1 (classification)|
|5 | baseline | PrevDayDirection | 0.5787 | 0.6715 | 0.5509 | 0.7128 | Top accuracy (classification), Top F1 (classification)|
|5 | complex | LSTM | 0.3269 | 0.0000 | 0.5711 | 0.7651 | |
|5 | complex | GRU | 0.7051 | 0.7444 | 0.8295 | 0.8962 | Top accuracy (classification), Top F1 (classification)|
|5 | complex | Transformer | 0.3397 | 0.0550 | 0.5860 | 0.7663 | |
|5 | simple | LogisticRegression | 0.7222 | 0.7656 | 0.8455 | 0.9233 | Top accuracy (classification), Top F1 (classification)|
|5 | simple | LinearSVM | 0.5648 | 0.5481 | 0.8391 | 0.9170 | |
|5 | simple | LinearSVMBalanced | 0.5463 | 0.5196 | 0.8383 | 0.9168 | |
|5 | simple | PrevDayDirection | 0.5787 | 0.6715 | 0.5509 | 0.7128 | |
|5 | simple | LogisticRegression_WalkForward | 0.5880 | 0.6426 | 0.7102 | 0.8203 | |
|5 | simple | LinearSVM_WalkForward | 0.6713 | 0.7977 | 0.6184 | 0.7865 | |
|5 | simple | LinearSVMBalanced_WalkForward | 0.6852 | 0.7988 | 0.6162 | 0.7882 | Top accuracy (classification), Top F1 (classification)|
|10 | baseline | PrevDayDirection | 0.5509 | 0.6667 | 0.5051 | 0.7565 | Top accuracy (classification), Top F1 (classification)|
|10 | complex | PrevDayDirection | 0.5509 | 0.6667 | 0.5051 | 0.7565 | |
|10 | complex | LSTM | 0.6154 | 0.6591 | 0.8359 | 0.9451 | |
|10 | complex | GRU | 0.8462 | 0.8938 | 0.9168 | 0.9735 | Top accuracy (classification), Top F1 (classification)|
|10 | complex | Transformer | 0.2436 | 0.0000 | 0.6463 | 0.8336 | |
|10 | simple | PrevDayDirection | 0.5509 | 0.6667 | 0.5051 | 0.7565 | |
|10 | simple | LogisticRegression | 0.8426 | 0.8924 | 0.9109 | 0.9699 | Top accuracy (classification), Top F1 (classification)|
|10 | simple | LinearSVM | 0.7963 | 0.8503 | 0.9221 | 0.9745 | |
|10 | simple | LinearSVMBalanced | 0.7731 | 0.8293 | 0.9218 | 0.9742 | |
|10 | simple | PrevDayDirection | 0.5509 | 0.6667 | 0.5051 | 0.7565 | |
|10 | simple | LogisticRegression_WalkForward | 0.7870 | 0.8456 | 0.8754 | 0.9524 | Top accuracy (classification)|
|10 | simple | LinearSVM_WalkForward | 0.7500 | 0.8516 | 0.6280 | 0.8163 | Top F1 (classification)|
|10 | simple | LinearSVMBalanced_WalkForward | 0.7500 | 0.8383 | 0.7699 | 0.9052 | |

# Consolidated regression summary
|horizon | stage_type | model | mse | mae | r2 | directional_accuracy|
|-- | -- | -- | -- | -- | -- | --|
|1 | complex | LSTM | 0.0000 | 0.0028 | -0.0058 | 0.6090|
|1 | complex | GRU | 0.0000 | 0.0031 | -0.0872 | 0.6090|
|1 | complex | Transformer | 0.0001 | 0.0070 | -2.7539 | 0.6090|
|1 | complex | LSTM_WalkForward | 0.0001 | 0.0078 | -4.5280 | 0.5509|
|1 | complex | GRU_WalkForward | 0.0001 | 0.0068 | -3.4579 | 0.4815|
|1 | complex | Transformer_WalkForward | 0.0022 | 0.0356 | -121.4824 | 0.5509|
|1 | simple | LinearRegression | 0.0000 | 0.0050 | -1.0234 | 0.4074|
|1 | simple | Ridge | 0.0000 | 0.0047 | -0.8160 | 0.4120|
|1 | simple | Lasso | 0.0000 | 0.0029 | -0.0013 | 0.5880|
|1 | simple | ElasticNet | 0.0000 | 0.0029 | -0.0013 | 0.5880|
|1 | simple | GradientBoosting | 0.0001 | 0.0100 | -5.7122 | 0.4120|
|1 | simple | HistoricalMean | 0.0000 | 0.0029 | -0.0013 | 0.5880|
|1 | simple | LinearRegression_WalkForward | 0.0000 | 0.0039 | -0.9297 | 0.4861|
|1 | simple | Ridge_WalkForward | 0.0000 | 0.0034 | -0.2689 | 0.5000|
|1 | simple | Lasso_WalkForward | 0.0000 | 0.0029 | -0.0015 | 0.5880|
|1 | simple | ElasticNet_WalkForward | 0.0000 | 0.0029 | -0.0015 | 0.5880|
|1 | simple | GradientBoosting_WalkForward | 0.0000 | 0.0051 | -1.3510 | 0.4769|
|5 | complex | LSTM | 0.0001 | 0.0057 | -0.0578 | 0.6731|
|5 | complex | GRU | 0.0001 | 0.0060 | -0.1314 | 0.6731|
|5 | complex | Transformer | 0.0001 | 0.0074 | -0.5394 | 0.6731|
|5 | complex | LSTM_WalkForward | 0.0001 | 0.0101 | -1.4552 | 0.3704|
|5 | complex | GRU_WalkForward | 0.0014 | 0.0264 | -23.1173 | 0.4306|
|5 | complex | Transformer_WalkForward | 0.0201 | 0.0907 | -334.8124 | 0.4769|
|5 | simple | Ridge | 0.0000 | 0.0051 | 0.3385 | 0.6852|
|5 | simple | Ridge_z | 2.8572 | 1.3093 | 0.2099 | 0.7593|
|5 | simple | Lasso | 0.0000 | 0.0050 | 0.3220 | 0.7407|
|5 | simple | ElasticNet | 0.0000 | 0.0041 | 0.5348 | 0.7546|
|5 | simple | GradientBoosting | 0.0001 | 0.0111 | -1.4909 | 0.4537|
|5 | simple | HistoricalMean | 0.0001 | 0.0061 | -0.0134 | 0.6898|
|5 | simple | Ridge_WalkForward | 0.0000 | 0.0040 | 0.5251 | 0.7870|
|5 | simple | Ridge_z_WalkForward | 2.0491 | 1.0835 | 0.4334 | 0.7731|
|5 | simple | Lasso_WalkForward | 0.0000 | 0.0053 | 0.2301 | 0.6898|
|5 | simple | ElasticNet_WalkForward | 0.0000 | 0.0042 | 0.4980 | 0.7546|
|5 | simple | GradientBoosting_WalkForward | 0.0000 | 0.0052 | 0.3257 | 0.7546|
|5 | simple | HistoricalMean_WalkForward | 0.0001 | 0.0061 | 0.0147 | 0.6898|
|10 | complex | LSTM | 0.0001 | 0.0093 | -0.2582 | 0.7308|
|10 | complex | GRU | 0.0003 | 0.0149 | -1.7500 | 0.2692|
|10 | complex | Transformer | 0.0002 | 0.0108 | -0.7546 | 0.5641|
|10 | complex | LSTM_WalkForward | 0.0002 | 0.0097 | -0.3692 | 0.7546|
|10 | complex | GRU_WalkForward | 0.0002 | 0.0111 | -0.7312 | 0.3889|
|10 | complex | Transformer_WalkForward | 0.0081 | 0.0688 | -72.2298 | 0.7546|
|10 | simple | Ridge | 0.0001 | 0.0064 | 0.4436 | 0.7639|
|10 | simple | Ridge_z | 4.7579 | 1.6288 | 0.3711 | 0.8426|
|10 | simple | Lasso | 0.0000 | 0.0050 | 0.6194 | 0.8519|
|10 | simple | ElasticNet | 0.0000 | 0.0046 | 0.6755 | 0.8657|
|10 | simple | GradientBoosting | 0.0001 | 0.0089 | 0.0245 | 0.6065|
|10 | simple | HistoricalMean | 0.0001 | 0.0084 | -0.0249 | 0.7546|
|10 | simple | Ridge_WalkForward | 0.0000 | 0.0049 | 0.6400 | 0.8380|
|10 | simple | Ridge_z_WalkForward | 3.4001 | 1.4228 | 0.5506 | 0.8611|
|10 | simple | Lasso_WalkForward | 0.0000 | 0.0055 | 0.5512 | 0.8148|
|10 | simple | ElasticNet_WalkForward | 0.0000 | 0.0047 | 0.6605 | 0.8519|
|10 | simple | GradientBoosting_WalkForward | 0.0001 | 0.0069 | 0.3277 | 0.7824|
|10 | simple | HistoricalMean_WalkForward | 0.0001 | 0.0083 | 0.0387 | 0.7546|

## Per-instance analysis: next_day_return_predictions_lightgbm.csv
### Classification (direction sign)
- Accuracy: 0.5621
- F1: 0.7163

### Regression (delta next-day return)
- mse: 0.231916
- mae: 0.334703
- r2: 0.003069
- directional_accuracy: 0.562112

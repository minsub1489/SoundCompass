# EfficientAT mn10 + trained head

chunk 1.00 s, 2132 chunks: 7.59 ms/chunk mean, 14.54 ms p95, VRAM peak 42 MB

Angles in degrees, distance in metres. NaN = the adapter does not output that quantity.

## overall

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| all     |       2132 |          1.000 |            0.668 |       0.775 |            0.073 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## condition

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| enemy   |       1119 |          1.000 |            0.657 |       0.878 |            0.094 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |
| own_gun |       1013 |          1.000 |            0.680 |       0.661 |            0.080 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## acoustics

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| pubg    |       2132 |          1.000 |            0.668 |       0.775 |            0.073 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## snr_db

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| game    |       2132 |          1.000 |            0.668 |       0.775 |            0.073 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## bg_type

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| game    |       2132 |          1.000 |            0.668 |       0.775 |            0.073 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## n_events

|   value |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|--------:|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
|       1 |       2132 |          1.000 |            0.668 |       0.775 |            0.073 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## dist_bin

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| far     |       1119 |          1.000 |            0.657 |       0.878 |            0.094 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |
| near    |       1013 |          1.000 |            0.680 |       0.661 |            0.080 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## cls

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| Gunshot |       2132 |          1.000 |            0.668 |       0.775 |            0.073 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

## az_region

| value   |   n_events |   event_recall |   pred_precision |   class_acc |   class_macro_f1 |   az_mae |   az_median |   az_within15 |   az_within30 |   az_folded_mae |   front_back_rate |   dist_bin_acc |   dist_mae_m |
|:--------|-----------:|---------------:|-----------------:|------------:|-----------------:|---------:|------------:|--------------:|--------------:|----------------:|------------------:|---------------:|-------------:|
| back    |        289 |          1.000 |            0.683 |       0.903 |            0.158 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |
| front   |       1280 |          1.000 |            0.679 |       0.705 |            0.083 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |
| side    |        563 |          1.000 |            0.635 |       0.870 |            0.116 |      nan |         nan |           nan |           nan |             nan |               nan |            nan |          nan |

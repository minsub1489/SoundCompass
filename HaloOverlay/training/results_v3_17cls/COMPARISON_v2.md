# Model comparison v2 (fixed test environment)

.venv/Scripts/python compare_v2.py        -> results_v2/COMPARISON_v2.md (+ .csv)

Sets: data_test2_binaural / _sadie / _pan = the same 840 scenes from held-out human-labelled recordings,
rendered with Steam Audio's default HRTF, the SADIE H12 HRTF, and stereo amplitude panning; data = the original
92-recording game-asset set; pubg_bgg = real PUBG gunshot recordings. Direction is scored on single-event scenes.

## Sound class (accuracy)

| model                                    |   hrtf_cls_single |   hrtf_cls_all |   hrtf_f1 |   sadie_cls_single |   pan_cls_single |   asset92_cls_single |   asset92_cls_all |   pubg_gunshot |
|:-----------------------------------------|------------------:|---------------:|----------:|-------------------:|-----------------:|---------------------:|------------------:|---------------:|
| CLAP larger_general + trained head       |             0.621 |          0.417 |     0.439 |              0.603 |            0.594 |                0.740 |             0.471 |          0.869 |
| EfficientAT mn10 + trained head          |             0.526 |          0.369 |     0.392 |              0.532 |            0.529 |                0.660 |             0.429 |          0.760 |
| CLAP larger_general (zero-shot)          |             0.400 |          0.236 |     0.253 |              0.385 |            0.400 |                0.575 |             0.278 |          0.835 |
| EAT-base (AS2M)                          |             0.365 |          0.231 |     0.261 |              0.350 |            0.365 |                0.390 |             0.250 |          0.724 |
| CLAP htsat-unfused (zero-shot)           |             0.359 |          0.235 |     0.266 |              0.356 |            0.350 |                0.395 |             0.248 |          0.686 |
| AST (AudioSet 0.459)                     |             0.324 |          0.189 |     0.209 |              0.321 |            0.303 |                0.385 |             0.241 |          0.642 |
| Spatial-AST                              |             0.324 |          0.195 |     0.182 |              0.291 |            0.365 |                0.475 |             0.270 |          0.289 |
| EfficientAT mn10_as                      |             0.306 |          0.202 |     0.221 |              0.300 |            0.291 |                0.375 |             0.239 |          0.369 |
| DSpAST stage3                            |             0.303 |          0.208 |     0.217 |              0.321 |            0.350 |                0.475 |             0.310 |          0.275 |
| EfficientAT mn40_as_ext                  |             0.300 |          0.209 |     0.218 |              0.303 |            0.303 |                0.445 |             0.269 |          0.538 |
| PSELDNets EINV2-HTSAT                    |             0.274 |          0.145 |     0.197 |              0.276 |            0.265 |                0.305 |             0.173 |          0.283 |
| EfficientAT mn04_as                      |             0.262 |          0.176 |     0.179 |              0.259 |            0.244 |                0.310 |             0.200 |          0.156 |
| PANNs CNN14                              |             0.256 |          0.182 |     0.190 |              0.265 |            0.262 |                0.420 |             0.271 |          0.596 |
| YAMNet                                   |             0.250 |          0.171 |     0.172 |              0.253 |            0.241 |                0.330 |             0.211 |          0.307 |
| PANNs MobileNetV1                        |             0.241 |          0.169 |     0.162 |              0.221 |            0.229 |                0.365 |             0.236 |          0.513 |
| PSELDNets EINV2-HTSAT-AGG1               |             0.197 |          0.099 |     0.123 |              0.171 |            0.182 |                0.180 |             0.113 |          0.261 |
| PSELDNets ACCDOA-HTSAT                   |             0.115 |          0.084 |     0.073 |              0.103 |            0.109 |                0.140 |             0.084 |          0.128 |
| DCASE2025 stereo SELD baseline           |             0.106 |          0.073 |     0.060 |              0.118 |            0.094 |                0.205 |             0.124 |          0.000 |
| PSELDNets mACCDOA-CNN14-Conformer        |             0.097 |          0.057 |     0.064 |              0.094 |            0.112 |                0.090 |             0.046 |          0.001 |
| PSELDNets mACCDOA-HTSAT                  |             0.059 |          0.056 |     0.046 |              0.062 |            0.056 |                0.100 |             0.061 |          0.003 |
| EIN-SELD EINV2 (scaler from eval chunks) |             0.047 |          0.068 |     0.054 |              0.047 |            0.024 |                0.055 |             0.071 |          0.000 |
| PSELDNets mACCDOA-PaSST                  |             0.035 |          0.026 |     0.032 |              0.035 |            0.026 |                0.085 |             0.041 |          0.014 |

## Direction (front-folded azimuth error, degrees; single-event scenes unless noted)

| model                                    |   hrtf_az_fold_single |   sadie_az_fold_single |   pan_az_fold_single |   asset92_az_fold_single |   hrtf_front_back |   hrtf_az_fold_multi |   hrtf_recall_multi |   pubg_enemy_az_fold |
|:-----------------------------------------|----------------------:|-----------------------:|---------------------:|-------------------------:|------------------:|---------------------:|--------------------:|---------------------:|
| gcc_phat_ild                             |                11.804 |                 23.693 |               45.551 |                   12.248 |             0.505 |               45.837 |               0.395 |               39.987 |
| DSpAST stage3                            |                22.171 |                 28.832 |               30.688 |                   21.329 |             0.440 |               35.078 |               0.395 |               51.758 |
| DCASE2025 stereo SELD baseline           |                30.492 |                 29.172 |               25.185 |                   26.556 |             0.505 |               43.685 |               0.698 |               53.842 |
| PSELDNets EINV2-HTSAT                    |                33.984 |                 29.098 |               15.555 |                   33.731 |             0.498 |               37.797 |               0.396 |               51.009 |
| PSELDNets ACCDOA-HTSAT                   |                34.197 |                 28.157 |               16.716 |                   34.970 |             0.513 |               38.716 |               0.395 |               49.329 |
| PSELDNets mACCDOA-HTSAT                  |                34.481 |                 30.881 |               19.153 |                   32.639 |             0.520 |               40.554 |               0.438 |               49.555 |
| PSELDNets mACCDOA-PaSST                  |                37.868 |                 37.711 |               38.953 |                   36.955 |             0.498 |               56.372 |               0.395 |               69.986 |
| EIN-SELD EINV2 (scaler from eval chunks) |                40.240 |                 36.706 |               33.427 |                   39.106 |             0.495 |               38.418 |               0.423 |               63.399 |
| PSELDNets mACCDOA-CNN14-Conformer        |                40.437 |                 37.704 |               37.927 |                   37.404 |             0.542 |               46.017 |               0.400 |               71.882 |
| PSELDNets EINV2-HTSAT-AGG1               |                41.482 |                 33.663 |               15.767 |                   41.500 |             0.505 |               41.630 |               0.395 |               48.924 |
| Spatial-AST                              |                42.374 |                 42.319 |               35.096 |                   40.179 |             0.495 |               37.796 |               0.395 |               52.450 |

## Distance (non-dry scenes)

| model                          |   hrtf_dist_rho |   hrtf_dist_bin |   pubg_dist_rho |
|:-------------------------------|----------------:|----------------:|----------------:|
| DCASE2025 stereo SELD baseline |          -0.198 |           0.338 |          -0.326 |
| DSpAST stage3                  |           0.019 |           0.341 |           0.049 |
| Spatial-AST                    |           0.026 |           0.346 |          -0.216 |

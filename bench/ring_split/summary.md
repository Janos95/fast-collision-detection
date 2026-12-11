# Ring ablation

## Effect of skipping whole meshlets

Fraction of nonlocal VT Top-4 slots blocked even with optimal tie choices. Each column uses its own distance cutoff in mesh hops.

| Scene | 1 hop | 2 hops |
|---|---:|---:|
| 8K Two-Layer Shear | 0.0% (0/91,014) | 0.0% (0/91,014) |
| 8K Folding Impact | 0.0% (0/129,352) | 0.0% (0/129,352) |
| 8K Single-Layer Fold | 2.5% (2,996/119,162) | 2.6% (3,030/117,730) |
| 8K Rotated Crossing | 0.0% (0/86,294) | 0.0% (0/86,294) |
| 32K Two-Layer Shear | 28.8% (112,604/391,078) | 0.0% (0/291,260) |
| 32K Single-Layer Fold | 36.8% (143,012/388,800) | 7.1% (27,323/386,574) |
| 8K Tight Twist | 4.4% (5,621/128,546) | 5.7% (7,376/128,526) |
| 8K Fast Flick | 0.0% (0/6,796) | 0.0% (0/6,796) |
| Coarse X-Crossing | 0.0% (0/9,736) | 0.0% (0/9,736) |
| 10K Unstructured Fold | 14.6% (21,445/146,893) | 2.8% (3,759/136,664) |
| 12K Irregular Sleeve | 87.5% (168,032/192,000) | 88.3% (121,857/137,987) |
| Coarse-on-Fine Contact | 18.7% (19,208/102,960) | 0.0% (0/85,542) |
| 8K Approaching Impact | 0.0% (0/97,006) | 0.0% (0/97,006) |

## 8K Single-Layer Fold

Current-step EE recall (%), total emitted EE pairs over the evaluation steps and median GPU time per step.

| K | Method | Policy | Original | Beyond 2 hops | Local | EE pairs | GPU ms |
|---:|---|---|---:|---:|---:|---:|---:|
| 4 | hash | stock | 100.0 | 99.2 | 89.8 | 351,708 | 0.0509 |
| 4 | hash | split1 | 100.0 | 99.6 | 89.8 | 353,124 | 0.0615 |
| 4 | hash | guard2 | 99.1 | 99.4 | 60.4 | 349,238 | 0.0629 |
| 4 | hash | split2 | 100.0 | 100.0 | 100.0 | 355,528 | 0.0718 |
| 4 | hash | tight2 | 99.1 | 100.0 | 60.4 | 351,454 | 0.0714 |
| 4 | meshlet | stock | 98.7 | 97.9 | 89.8 | 349,235 | 0.0591 |
| 4 | meshlet | split1 | 98.7 | 98.3 | 89.8 | 350,651 | 0.0733 |
| 4 | meshlet | guard2 | 97.9 | 98.1 | 60.3 | 346,762 | 0.0780 |
| 4 | meshlet | split2 | 98.7 | 98.7 | 100.0 | 353,039 | 0.0867 |
| 4 | meshlet | tight2 | 97.9 | 98.7 | 60.4 | 348,965 | 0.0862 |
| 4 | meshlet-high | stock | 98.6 | 97.8 | 89.8 | 348,654 | 0.0647 |
| 4 | meshlet-high | split1 | 98.6 | 98.2 | 89.8 | 350,070 | 0.0798 |
| 4 | meshlet-high | guard2 | 97.8 | 98.0 | 60.2 | 346,173 | 0.0845 |
| 4 | meshlet-high | split2 | 98.6 | 98.6 | 100.0 | 352,476 | 0.0934 |
| 4 | meshlet-high | tight2 | 97.8 | 98.6 | 60.4 | 348,402 | 0.0932 |
| 8 | hash | stock | 100.0 | 100.0 | 89.8 | 563,648 | 0.0613 |
| 8 | hash | split1 | 100.0 | 100.0 | 90.4 | 564,816 | 0.0734 |
| 8 | hash | guard2 | 99.1 | 100.0 | 60.4 | 560,894 | 0.0746 |
| 8 | hash | split2 | 100.0 | 100.0 | 100.0 | 566,730 | 0.0829 |
| 8 | hash | tight2 | 99.1 | 100.0 | 60.4 | 562,655 | 0.0828 |
| 8 | meshlet | stock | 98.4 | 98.4 | 89.8 | 551,433 | 0.0932 |
| 8 | meshlet | split1 | 98.4 | 98.4 | 90.9 | 552,551 | 0.1208 |
| 8 | meshlet | guard2 | 97.5 | 98.4 | 60.2 | 548,616 | 0.1330 |
| 8 | meshlet | split2 | 98.4 | 98.4 | 100.0 | 554,410 | 0.1434 |
| 8 | meshlet | tight2 | 97.5 | 98.4 | 60.4 | 550,336 | 0.1436 |
| 8 | meshlet-high | stock | 98.5 | 98.4 | 89.8 | 554,652 | 0.0993 |
| 8 | meshlet-high | split1 | 98.5 | 98.4 | 90.8 | 555,801 | 0.1302 |
| 8 | meshlet-high | guard2 | 97.6 | 98.4 | 60.2 | 551,893 | 0.1434 |
| 8 | meshlet-high | split2 | 98.5 | 98.4 | 100.0 | 557,722 | 0.1551 |
| 8 | meshlet-high | tight2 | 97.6 | 98.4 | 60.4 | 553,653 | 0.1545 |

## 32K Single-Layer Fold

Current-step EE recall (%), total emitted EE pairs over the evaluation steps and median GPU time per step.

| K | Method | Policy | Original | Beyond 2 hops | Local | EE pairs | GPU ms |
|---:|---|---|---:|---:|---:|---:|---:|
| 4 | hash | stock | 99.8 | 29.4 | 12.7 | 1,157,080 | 0.1078 |
| 4 | hash | split1 | 99.4 | 57.6 | 16.5 | 1,722,014 | 0.1609 |
| 4 | hash | guard2 | 77.7 | 50.3 | 8.7 | 1,137,059 | 0.1433 |
| 4 | hash | split2 | 100.0 | 99.9 | 100.0 | 7,618,078 | 0.2317 |
| 4 | hash | tight2 | 77.7 | 99.9 | 8.7 | 1,700,799 | 0.2204 |
| 4 | meshlet | stock | 97.8 | 30.2 | 12.5 | 1,157,070 | 0.0916 |
| 4 | meshlet | split1 | 98.9 | 57.8 | 16.2 | 1,721,987 | 0.1524 |
| 4 | meshlet | guard2 | 76.6 | 34.7 | 8.7 | 1,125,676 | 0.1296 |
| 4 | meshlet | split2 | 99.9 | 75.7 | 100.0 | 7,607,331 | 0.2257 |
| 4 | meshlet | tight2 | 77.6 | 75.7 | 8.7 | 1,690,113 | 0.2145 |
| 4 | meshlet-high | stock | 97.5 | 29.1 | 12.7 | 1,157,088 | 0.1009 |
| 4 | meshlet-high | split1 | 98.9 | 58.3 | 16.2 | 1,722,018 | 0.1647 |
| 4 | meshlet-high | guard2 | 75.8 | 38.7 | 8.7 | 1,137,843 | 0.1429 |
| 4 | meshlet-high | split2 | 99.9 | 86.0 | 100.0 | 7,615,987 | 0.2423 |
| 4 | meshlet-high | tight2 | 77.6 | 86.0 | 8.7 | 1,698,775 | 0.2317 |
| 8 | hash | stock | 99.9 | 65.5 | 19.8 | 2,311,901 | 0.1550 |
| 8 | hash | split1 | 99.9 | 73.2 | 23.4 | 2,875,950 | 0.2184 |
| 8 | hash | guard2 | 77.7 | 92.2 | 8.7 | 2,249,679 | 0.2149 |
| 8 | hash | split2 | 100.0 | 99.9 | 100.0 | 8,719,891 | 0.2980 |
| 8 | hash | tight2 | 77.7 | 99.9 | 8.7 | 2,802,653 | 0.2864 |
| 8 | meshlet | stock | 98.6 | 55.3 | 21.1 | 2,311,121 | 0.1433 |
| 8 | meshlet | split1 | 99.7 | 60.1 | 25.8 | 2,875,079 | 0.2323 |
| 8 | meshlet | guard2 | 76.8 | 61.3 | 8.7 | 2,134,941 | 0.2202 |
| 8 | meshlet | split2 | 99.9 | 75.2 | 100.0 | 8,594,607 | 0.3257 |
| 8 | meshlet | tight2 | 77.6 | 75.2 | 8.7 | 2,677,389 | 0.3156 |
| 8 | meshlet-high | stock | 98.5 | 55.4 | 21.5 | 2,311,627 | 0.1497 |
| 8 | meshlet-high | split1 | 99.6 | 62.0 | 25.5 | 2,875,264 | 0.2413 |
| 8 | meshlet-high | guard2 | 76.3 | 67.4 | 8.7 | 2,224,590 | 0.2342 |
| 8 | meshlet-high | split2 | 99.9 | 86.0 | 100.0 | 8,664,531 | 0.3440 |
| 8 | meshlet-high | tight2 | 77.6 | 86.0 | 8.7 | 2,747,344 | 0.3336 |

## 12K Irregular Sleeve

Current-step EE recall (%), total emitted EE pairs over the evaluation steps and median GPU time per step.

| K | Method | Policy | Original | Beyond 2 hops | Local | EE pairs | GPU ms |
|---:|---|---|---:|---:|---:|---:|---:|
| 4 | hash | stock | 97.9 | 4.4 | 16.1 | 540,119 | 0.0687 |
| 4 | hash | split1 | 98.5 | 8.8 | 32.8 | 1,098,295 | 0.1000 |
| 4 | hash | guard2 | 60.3 | 25.3 | 9.6 | 406,066 | 0.0946 |
| 4 | hash | split2 | 99.8 | 94.0 | 100.0 | 3,597,279 | 0.1482 |
| 4 | hash | tight2 | 60.7 | 94.0 | 19.7 | 988,271 | 0.1419 |
| 4 | meshlet | stock | 94.3 | 2.6 | 16.2 | 537,323 | 0.0789 |
| 4 | meshlet | split1 | 96.3 | 6.2 | 33.0 | 1,095,072 | 0.1373 |
| 4 | meshlet | guard2 | 57.1 | 8.4 | 9.5 | 342,794 | 0.1240 |
| 4 | meshlet | split2 | 98.0 | 42.4 | 100.0 | 3,468,984 | 0.1883 |
| 4 | meshlet | tight2 | 58.9 | 42.4 | 19.7 | 859,677 | 0.1822 |
| 4 | meshlet-high | stock | 97.1 | 3.5 | 16.2 | 539,918 | 0.0861 |
| 4 | meshlet-high | split1 | 98.0 | 8.1 | 32.9 | 1,098,510 | 0.1495 |
| 4 | meshlet-high | guard2 | 59.0 | 16.7 | 9.6 | 378,134 | 0.1388 |
| 4 | meshlet-high | split2 | 98.9 | 72.3 | 100.0 | 3,545,200 | 0.2085 |
| 4 | meshlet-high | tight2 | 59.9 | 72.3 | 19.7 | 935,963 | 0.2028 |
| 8 | hash | stock | 99.0 | 13.9 | 30.1 | 1,033,073 | 0.0973 |
| 8 | hash | split1 | 99.3 | 25.9 | 45.6 | 1,584,265 | 0.1313 |
| 8 | hash | guard2 | 60.5 | 51.8 | 14.5 | 697,520 | 0.1283 |
| 8 | hash | split2 | 99.8 | 96.0 | 100.0 | 3,838,752 | 0.1797 |
| 8 | hash | tight2 | 60.8 | 96.0 | 19.7 | 1,229,458 | 0.1731 |
| 8 | meshlet | stock | 94.9 | 8.1 | 30.1 | 1,010,071 | 0.1228 |
| 8 | meshlet | split1 | 96.6 | 17.7 | 45.6 | 1,556,582 | 0.2072 |
| 8 | meshlet | guard2 | 57.0 | 14.1 | 14.1 | 528,966 | 0.1947 |
| 8 | meshlet | split2 | 97.9 | 41.2 | 100.0 | 3,589,943 | 0.2542 |
| 8 | meshlet | tight2 | 58.8 | 41.2 | 19.7 | 980,636 | 0.2481 |
| 8 | meshlet-high | stock | 97.6 | 11.1 | 30.2 | 1,025,005 | 0.1317 |
| 8 | meshlet-high | split1 | 98.4 | 23.3 | 45.6 | 1,575,946 | 0.2220 |
| 8 | meshlet-high | guard2 | 59.0 | 30.1 | 14.4 | 617,805 | 0.2124 |
| 8 | meshlet-high | split2 | 98.9 | 70.5 | 100.0 | 3,735,017 | 0.2773 |
| 8 | meshlet-high | tight2 | 59.8 | 70.5 | 19.7 | 1,125,605 | 0.2701 |

## Newton VBD fine crumple

Runs with crossings, worst peak count, sum of excess row entries sampled at frame ends, and separate frame timing.

| K | Method | Policy | Runs | Peak | Excess | ms/frame |
|---:|---|---|---:|---:|---:|---:|
| 4 | hash | stock | 5/5 | 82 | 0 | 16.97 |
| 4 | hash | split1 | 5/5 | 90 | 0 | 19.68 |
| 4 | hash | guard2 | 5/5 | 90 | 0 | 17.63 |
| 4 | hash | split2 | 2/5 | 26 | 0 | 40.35 |
| 4 | hash | tight2 | 4/5 | 24 | 0 | 23.16 |
| 4 | meshlet | stock | 5/5 | 198 | 0 | 17.26 |
| 4 | meshlet | split1 | 5/5 | 158 | 0 | 20.63 |
| 4 | meshlet | guard2 | 5/5 | 222 | 0 | 17.75 |
| 4 | meshlet | split2 | 5/5 | 86 | 0 | 40.18 |
| 4 | meshlet | tight2 | 5/5 | 100 | 0 | 22.95 |
| 4 | meshlet-high | stock | 5/5 | 196 | 0 | 17.34 |
| 4 | meshlet-high | split1 | 5/5 | 168 | 0 | 20.51 |
| 4 | meshlet-high | guard2 | 5/5 | 175 | 0 | 17.86 |
| 4 | meshlet-high | split2 | 5/5 | 106 | 0 | 40.62 |
| 4 | meshlet-high | tight2 | 5/5 | 94 | 0 | 23.01 |
| 8 | hash | stock | 1/5 | 8 | 0 | 22.48 |
| 8 | hash | split1 | 0/5 | 0 | 0 | 25.79 |
| 8 | hash | guard2 | 2/5 | 8 | 0 | 23.24 |
| 8 | hash | split2 | 0/5 | 0 | 0 | 44.34 |
| 8 | hash | tight2 | 0/5 | 0 | 0 | 28.28 |
| 8 | meshlet | stock | 3/5 | 40 | 0 | 22.84 |
| 8 | meshlet | split1 | 2/5 | 30 | 0 | 26.39 |
| 8 | meshlet | guard2 | 4/5 | 60 | 0 | 23.61 |
| 8 | meshlet | split2 | 2/5 | 36 | 0 | 44.17 |
| 8 | meshlet | tight2 | 2/5 | 76 | 0 | 28.80 |
| 8 | meshlet-high | stock | 3/5 | 82 | 0 | 23.19 |
| 8 | meshlet-high | split1 | 4/5 | 74 | 0 | 26.87 |
| 8 | meshlet-high | guard2 | 2/5 | 58 | 0 | 23.82 |
| 8 | meshlet-high | split2 | 1/5 | 8 | 0 | 44.51 |
| 8 | meshlet-high | tight2 | 5/5 | 70 | 0 | 28.71 |

## Additional K=8 trials

Separate outcomes for two comparisons selected after the first sweep.

| Method | Policy | Runs | Peak | Excess |
|---|---|---:|---:|---:|
| hash | stock | 1/10 | 16 | 0 |
| hash | split1 | 1/10 | 4 | 0 |
| meshlet-high | stock | 10/10 | 56 | 0 |
| meshlet-high | split2 | 6/10 | 42 | 0 |

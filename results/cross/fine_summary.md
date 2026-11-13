
resnet50: balanced accuracy (%), rows = train, columns = test (diagonal = in-dataset test split)
| train \ test | Gope | j4ck | GCB | Himawan |
| --- | --- | --- | --- | --- |
| Gope | 80.8 | 33.8 | 41.2 | 95.4 |
| j4ck | 10.1 | 88.2 | 31.7 | 7.5 |
| GCB | 17.5 | 28.0 | 81.9 | 11.5 |
| Himawan | 98.2 | 69.4 | 89.9 | 98.4 |

efficientnet_b0: balanced accuracy (%), rows = train, columns = test (diagonal = in-dataset test split)
| train \ test | Gope | j4ck | GCB | Himawan |
| --- | --- | --- | --- | --- |
| Gope | 84.0 | 40.1 | 32.7 | 25.5 |
| j4ck | 23.4 | 87.1 | 15.5 | 5.9 |
| GCB | 27.5 | 33.2 | 85.7 | 4.8 |
| Himawan | 28.4 | 67.6 | 72.4 | 97.7 |

swin_t: balanced accuracy (%), rows = train, columns = test (diagonal = in-dataset test split)
| train \ test | Gope | j4ck | GCB | Himawan |
| --- | --- | --- | --- | --- |
| Gope | 72.3 | 37.0 | 56.0 | 92.6 |
| j4ck | 22.0 | 94.2 | 42.2 | 21.6 |
| GCB | 38.8 | 34.8 | 86.2 | 26.8 |
| Himawan | 99.8 | 81.5 | 86.9 | 98.4 |

dinov2_s14: balanced accuracy (%), rows = train, columns = test (diagonal = in-dataset test split)
| train \ test | Gope | j4ck | GCB | Himawan |
| --- | --- | --- | --- | --- |
| Gope | 73.1 | 21.1 | 58.1 | 49.6 |
| j4ck | 21.5 | 66.3 | 26.6 | 4.5 |
| GCB | 13.0 | 40.1 | 85.8 | 1.6 |
| Himawan | 65.5 | 64.8 | 86.5 | 98.1 |

dinov2_b14: balanced accuracy (%), rows = train, columns = test (diagonal = in-dataset test split)
| train \ test | Gope | j4ck | GCB | Himawan |
| --- | --- | --- | --- | --- |
| Gope | 69.7 | 30.3 | 47.7 | 77.8 |
| j4ck | 17.3 | 79.0 | 38.1 | 1.1 |
| GCB | 24.3 | 40.7 | 85.5 | 14.6 |
| Himawan | 92.9 | 61.6 | 89.5 | 98.3 |

Mean over sources: in-dataset vs cross-dataset (%)
| Backbone | In-dataset bal. acc | Cross bal. acc | Drop (points) | In-dataset macro F1 | Cross macro F1 | Drop (points) |
| --- | --- | --- | --- | --- | --- | --- |
| resnet50 | 87.3 | 44.5 | 42.8 | 79.8 | 43.2 | 36.6 |
| efficientnet_b0 | 88.6 | 31.4 | 57.2 | 82.8 | 29.7 | 53.0 |
| swin_t | 87.8 | 53.3 | 34.4 | 84.9 | 53.2 | 31.7 |
| dinov2_s14 | 80.8 | 37.7 | 43.1 | 75.1 | 34.8 | 40.2 |
| dinov2_b14 | 83.1 | 44.7 | 38.5 | 78.0 | 43.6 | 34.4 |

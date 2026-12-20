| Dataset | Pure tok/s | Splice tok/s | Delta | Pure AL | Splice AL | Suffix observed |
|---|---:|---:|---:|---:|---:|---:|
| speed_coding | 3118.49 | 3153.80 | +1.13% | 4.604 | 4.729 | 1429 |

speed_coding hot stages (nested intervals; do not sum device times):
| Stage | Pure device ms | Splice device ms | Pure host ms | Splice host ms | Calls P/S |
|---|---:|---:|---:|---:|---:|
| corpus_finalize | 0.000 | 2.901 | 0.000 | 16.348 | 0/247 |
| execute_model | 2939.273 | 2927.420 | 277.154 | 278.134 | 250/249 |
| ingest | 0.000 | 0.366 | 0.000 | 1.964 | 0/28 |
| ingest_h2d | 0.000 | 0.114 | 0.000 | 2.353 | 0/28 |
| local_scan | 0.000 | 1.620 | 0.000 | 12.953 | 0/247 |
| native_propose | 624.898 | 620.150 | 59.243 | 53.395 | 246/247 |
| observe | 0.000 | 1.516 | 0.000 | 12.122 | 0/247 |
| route_publish | 0.000 | 1.235 | 0.000 | 13.518 | 0/247 |
| splice_finish_host | 0.000 | 0.719 | 0.000 | 6.662 | 0/28 |
| splice_postprocess | 0.000 | 7.348 | 0.000 | 64.952 | 0/247 |
| splice_prepare | 0.000 | 2.836 | 0.000 | 27.942 | 0/247 |
speed_coding overlap corpus_finalize / splice_postprocess: 2.902 ms
speed_coding overlap execute_model / ingest: 0.366 ms
speed_coding overlap execute_model / ingest_h2d: 0.114 ms
speed_coding overlap execute_model / splice_finish_host: 0.720 ms
speed_coding overlap ingest / splice_finish_host: 0.366 ms
speed_coding overlap ingest_h2d / splice_finish_host: 0.114 ms
speed_coding overlap local_scan / splice_postprocess: 1.619 ms
speed_coding overlap observe / splice_prepare: 1.516 ms
speed_coding overlap route_publish / splice_postprocess: 1.236 ms
| speed_rag | 953.65 | 1147.09 | +20.28% | 2.018 | 2.644 | 1430 |

speed_rag hot stages (nested intervals; do not sum device times):
| Stage | Pure device ms | Splice device ms | Pure host ms | Splice host ms | Calls P/S |
|---|---:|---:|---:|---:|---:|
| corpus_finalize | 0.000 | 3.071 | 0.000 | 21.770 | 0/299 |
| execute_model | 4427.282 | 3774.725 | 592.869 | 534.695 | 372/303 |
| ingest | 0.000 | 0.336 | 0.000 | 2.099 | 0/29 |
| ingest_h2d | 0.000 | 0.204 | 0.000 | 2.427 | 0/29 |
| local_scan | 0.000 | 1.828 | 0.000 | 17.072 | 0/299 |
| native_propose | 614.593 | 515.423 | 95.328 | 74.893 | 368/300 |
| observe | 0.000 | 1.757 | 0.000 | 14.680 | 0/300 |
| route_publish | 0.000 | 1.521 | 0.000 | 17.722 | 0/299 |
| splice_finish_host | 0.000 | 0.867 | 0.000 | 6.976 | 0/29 |
| splice_postprocess | 0.000 | 8.394 | 0.000 | 102.861 | 0/300 |
| splice_prepare | 0.000 | 3.359 | 0.000 | 34.058 | 0/300 |
speed_rag overlap corpus_finalize / splice_postprocess: 3.070 ms
speed_rag overlap execute_model / ingest: 0.336 ms
speed_rag overlap execute_model / ingest_h2d: 0.204 ms
speed_rag overlap execute_model / splice_finish_host: 0.867 ms
speed_rag overlap ingest / splice_finish_host: 0.336 ms
speed_rag overlap ingest_h2d / splice_finish_host: 0.204 ms
speed_rag overlap local_scan / splice_postprocess: 1.828 ms
speed_rag overlap observe / splice_prepare: 1.756 ms
speed_rag overlap route_publish / splice_postprocess: 1.520 ms

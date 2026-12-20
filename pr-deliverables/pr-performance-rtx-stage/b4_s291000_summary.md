| Dataset | Pure tok/s | Splice tok/s | Delta | Pure AL | Splice AL | Suffix observed |
|---|---:|---:|---:|---:|---:|---:|
| speed_coding | 1085.62 | 1103.79 | +1.67% | 4.695 | 4.829 | 1158 |

speed_coding hot stages (nested intervals; do not sum device times):
| Stage | Pure device ms | Splice device ms | Pure host ms | Splice host ms | Calls P/S |
|---|---:|---:|---:|---:|---:|
| corpus_finalize | 0.000 | 6.749 | 0.000 | 42.574 | 0/567 |
| execute_model | 7365.023 | 7187.452 | 1146.164 | 958.477 | 574/569 |
| ingest | 0.000 | 0.475 | 0.000 | 3.000 | 0/31 |
| ingest_h2d | 0.000 | 0.721 | 0.000 | 5.351 | 0/31 |
| local_scan | 0.000 | 4.395 | 0.000 | 36.792 | 0/567 |
| native_propose | 2715.312 | 2624.005 | 256.578 | 192.237 | 572/567 |
| observe | 0.000 | 6.429 | 0.000 | 34.968 | 0/567 |
| route_publish | 0.000 | 3.303 | 0.000 | 34.802 | 0/567 |
| splice_finish_host | 0.000 | 2.706 | 0.000 | 13.445 | 0/31 |
| splice_postprocess | 0.000 | 42.108 | 0.000 | 171.875 | 0/567 |
| splice_prepare | 0.000 | 23.200 | 0.000 | 75.214 | 0/567 |
speed_coding overlap corpus_finalize / splice_postprocess: 6.748 ms
speed_coding overlap execute_model / ingest: 0.475 ms
speed_coding overlap execute_model / ingest_h2d: 0.721 ms
speed_coding overlap execute_model / splice_finish_host: 2.706 ms
speed_coding overlap ingest / splice_finish_host: 0.475 ms
speed_coding overlap ingest_h2d / splice_finish_host: 0.721 ms
speed_coding overlap local_scan / splice_postprocess: 4.394 ms
speed_coding overlap observe / splice_prepare: 6.429 ms
speed_coding overlap route_publish / splice_postprocess: 3.301 ms
| speed_rag | 427.14 | 468.29 | +9.63% | 2.090 | 2.487 | 1383 |

speed_rag hot stages (nested intervals; do not sum device times):
| Stage | Pure device ms | Splice device ms | Pure host ms | Splice host ms | Calls P/S |
|---|---:|---:|---:|---:|---:|
| corpus_finalize | 0.000 | 5.004 | 0.000 | 36.521 | 0/455 |
| execute_model | 8452.777 | 8086.105 | 1020.081 | 912.037 | 484/457 |
| ingest | 0.000 | 0.412 | 0.000 | 3.055 | 0/31 |
| ingest_h2d | 0.000 | 0.650 | 0.000 | 5.413 | 0/31 |
| local_scan | 0.000 | 3.382 | 0.000 | 34.277 | 0/455 |
| native_propose | 2392.157 | 2244.891 | 226.928 | 214.161 | 482/455 |
| observe | 0.000 | 5.511 | 0.000 | 29.714 | 0/455 |
| route_publish | 0.000 | 2.660 | 0.000 | 31.772 | 0/455 |
| splice_finish_host | 0.000 | 2.465 | 0.000 | 14.019 | 0/31 |
| splice_postprocess | 0.000 | 33.143 | 0.000 | 151.456 | 0/455 |
| splice_prepare | 0.000 | 20.190 | 0.000 | 65.975 | 0/455 |
speed_rag overlap corpus_finalize / splice_postprocess: 5.008 ms
speed_rag overlap execute_model / ingest: 0.412 ms
speed_rag overlap execute_model / ingest_h2d: 0.649 ms
speed_rag overlap execute_model / splice_finish_host: 2.463 ms
speed_rag overlap ingest / splice_finish_host: 0.412 ms
speed_rag overlap ingest_h2d / splice_finish_host: 0.649 ms
speed_rag overlap local_scan / splice_postprocess: 3.379 ms
speed_rag overlap observe / splice_prepare: 5.512 ms
speed_rag overlap route_publish / splice_postprocess: 2.661 ms

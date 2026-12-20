| Dataset | Pure tok/s | Splice tok/s | Delta | Pure AL | Splice AL | Suffix observed |
|---|---:|---:|---:|---:|---:|---:|
| speed_coding | 1295.30 | 1522.73 | +17.56% | 4.794 | 4.959 | 2125 |

speed_coding hot stages (nested intervals; do not sum device times):
| Stage | Pure device ms | Splice device ms | Pure host ms | Splice host ms | Calls P/S |
|---|---:|---:|---:|---:|---:|
| corpus_finalize | 0.000 | 2.786 | 0.000 | 15.217 | 0/205 |
| execute_model | 5747.464 | 5506.988 | 389.309 | 301.349 | 228/207 |
| ingest | 0.000 | 0.378 | 0.000 | 2.747 | 0/26 |
| ingest_h2d | 0.000 | 0.675 | 0.000 | 4.258 | 0/26 |
| local_scan | 0.000 | 1.709 | 0.000 | 14.219 | 0/205 |
| native_propose | 1959.846 | 1854.789 | 97.870 | 77.877 | 224/205 |
| observe | 0.000 | 2.932 | 0.000 | 13.261 | 0/205 |
| route_publish | 0.000 | 1.161 | 0.000 | 13.566 | 0/205 |
| splice_finish_host | 0.000 | 2.166 | 0.000 | 11.046 | 0/26 |
| splice_postprocess | 0.000 | 15.473 | 0.000 | 63.569 | 0/205 |
| splice_prepare | 0.000 | 9.428 | 0.000 | 27.306 | 0/205 |
speed_coding overlap corpus_finalize / splice_postprocess: 2.787 ms
speed_coding overlap execute_model / ingest: 0.377 ms
speed_coding overlap execute_model / ingest_h2d: 0.674 ms
speed_coding overlap execute_model / splice_finish_host: 2.166 ms
speed_coding overlap ingest / splice_finish_host: 0.377 ms
speed_coding overlap ingest_h2d / splice_finish_host: 0.674 ms
speed_coding overlap local_scan / splice_postprocess: 1.708 ms
speed_coding overlap observe / splice_prepare: 2.936 ms
speed_coding overlap route_publish / splice_postprocess: 1.161 ms
| speed_rag | 475.07 | 494.21 | +4.03% | 2.140 | 2.665 | 1602 |

speed_rag hot stages (nested intervals; do not sum device times):
| Stage | Pure device ms | Splice device ms | Pure host ms | Splice host ms | Calls P/S |
|---|---:|---:|---:|---:|---:|
| corpus_finalize | 0.000 | 3.079 | 0.000 | 30.651 | 0/287 |
| execute_model | 7729.433 | 7089.004 | 734.086 | 742.362 | 320/291 |
| ingest | 0.000 | 0.521 | 0.000 | 3.437 | 0/30 |
| ingest_h2d | 0.000 | 0.919 | 0.000 | 5.581 | 0/30 |
| local_scan | 0.000 | 2.033 | 0.000 | 34.601 | 0/287 |
| native_propose | 2063.963 | 1867.306 | 298.979 | 330.248 | 316/288 |
| observe | 0.000 | 3.167 | 0.000 | 30.636 | 0/288 |
| route_publish | 0.000 | 1.623 | 0.000 | 25.372 | 0/287 |
| splice_finish_host | 0.000 | 2.900 | 0.000 | 14.501 | 0/30 |
| splice_postprocess | 0.000 | 20.169 | 0.000 | 180.538 | 0/288 |
| splice_prepare | 0.000 | 12.938 | 0.000 | 63.742 | 0/288 |
speed_rag overlap corpus_finalize / splice_postprocess: 3.077 ms
speed_rag overlap execute_model / ingest: 0.521 ms
speed_rag overlap execute_model / ingest_h2d: 0.919 ms
speed_rag overlap execute_model / splice_finish_host: 2.900 ms
speed_rag overlap ingest / splice_finish_host: 0.521 ms
speed_rag overlap ingest_h2d / splice_finish_host: 0.919 ms
speed_rag overlap local_scan / splice_postprocess: 2.034 ms
speed_rag overlap observe / splice_prepare: 3.166 ms
speed_rag overlap route_publish / splice_postprocess: 1.623 ms

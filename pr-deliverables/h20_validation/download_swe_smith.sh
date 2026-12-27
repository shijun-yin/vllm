set -euo pipefail
curl --fail -L --connect-timeout 15 --retry 5 --retry-all-errors --retry-delay 2 \
  -o /root/qwen35-9b-deploy/data/swe-smith-tool-00000.parquet \
  'https://modelscope.cn/api/v1/datasets/SWE-bench/SWE-smith-trajectories/repo?Revision=master&FilePath=data/tool-00000-of-00008.parquet'
ls -lh /root/qwen35-9b-deploy/data/swe-smith-tool-00000.parquet

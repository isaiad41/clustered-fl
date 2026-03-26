#!/bin/bash
# ============================================================
# Remote experiment monitor — run locally to check server progress
#
# Usage:
#   bash scripts/monitor.sh user@server:/path/to/flower_experiments
#   bash scripts/monitor.sh root@ksai.scnet.cn:/root/private_data/flower_experiments -p 50319
#
# Features:
#   - Shows completed / total / failed experiments
#   - Prints latest accuracy values
#   - Tails latest log output
# ============================================================

set -e

REMOTE=${1:?"Usage: $0 user@host:/path/to/flower_experiments [-p port]"}
PORT=${3:-22}
if [ "$2" = "-p" ]; then
    PORT=$3
fi

# Parse host and path
HOST=$(echo "$REMOTE" | cut -d: -f1)
RPATH=$(echo "$REMOTE" | cut -d: -f2)

echo "============================================"
echo "BCAFL Remote Experiment Monitor"
echo "Server: $HOST (port $PORT)"
echo "Path:   $RPATH"
echo "Time:   $(date '+%Y-%m-%d %H:%M:%S')"
echo "============================================"

# Count completed experiments
ssh -p "$PORT" "$HOST" "
cd $RPATH

echo ''
echo '📊 Experiment Status:'
echo '---------------------'

TOTAL=\$(ls -d results/*/ 2>/dev/null | wc -l)
COMPLETED=\$(find results -name 'final_results.json' -exec grep -l 'final_accuracy' {} \; 2>/dev/null | wc -l)
FAILED=\$(expr \$TOTAL - \$COMPLETED 2>/dev/null || echo 0)

echo \"  Total:     \$TOTAL\"
echo \"  Completed: \$COMPLETED\"
echo \"  Failed:    \$FAILED\"

echo ''
echo '📈 Latest Results (last 10):'
echo '----------------------------'
for f in \$(ls -t results/*/final_results.json 2>/dev/null | head -10); do
    name=\$(dirname \$f | xargs basename)
    acc=\$(python3 -c \"import json; d=json.load(open('\$f')); print(f\\\"Acc={d.get('final_accuracy','N/A'):.4f}\\\" if 'final_accuracy' in d else 'FAILED')\" 2>/dev/null || echo 'PARSE_ERR')
    echo \"  \$name: \$acc\"
done

echo ''
echo '📝 Current Process:'
echo '-------------------'
ps aux | grep run_sweep | grep -v grep | head -3 || echo '  No sweep running'

echo ''
echo '📄 Last Log Lines:'
echo '------------------'
tail -5 sweep_*.log 2>/dev/null || echo '  No log files found'

echo ''
"

echo "============================================"
echo "Monitor complete: $(date '+%H:%M:%S')"
echo "============================================"

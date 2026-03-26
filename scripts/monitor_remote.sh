#!/bin/bash
# Monitor remote experiment status
# Usage: bash scripts/monitor_remote.sh [interval_seconds]

SERVER_HOST="root@ksai.scnet.cn"
SERVER_PORT="50319"
SERVER_PATH="/root/private_data/PE-FL/clustered-fl"
INTERVAL="${1:-10}"  # Default: check every 10 seconds

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}=== Remote Experiment Monitor ===${NC}"
echo -e "${BLUE}Server: $SERVER_HOST:$SERVER_PORT${NC}"
echo -e "${BLUE}Interval: ${INTERVAL}s (press Ctrl+C to stop)${NC}"
echo ""

while true; do
  clear
  echo -e "${BLUE}===========================================================${NC}"
  echo -e "${BLUE}     Remote Experiment Status - $(date '+%Y-%m-%d %H:%M:%S')${NC}"
  echo -e "${BLUE}===========================================================${NC}"
  echo ""

  # 1. Check running processes
  echo -e "${YELLOW}[1] Running Processes:${NC}"
  ssh -p "$SERVER_PORT" "$SERVER_HOST" "ps aux | grep -E 'federatedscope|run_experiments' | grep -v grep" 2>/dev/null | head -5 || echo "  No experiments running"
  echo ""

  # 2. Check GPU status
  echo -e "${YELLOW}[2] GPU Status:${NC}"
  ssh -p "$SERVER_PORT" "$SERVER_HOST" "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader" 2>/dev/null || echo "  GPU info unavailable"
  echo ""

  # 3. Check experiment logs (last 10 lines)
  echo -e "${YELLOW}[3] Latest Experiment Log:${NC}"
  ssh -p "$SERVER_PORT" "$SERVER_HOST" "cd $SERVER_PATH && tail -15 exp_out/experiments_final.log 2>/dev/null || tail -15 exp_out/all_experiments*.log 2>/dev/null | tail -15" 2>/dev/null || echo "  No log found"
  echo ""

  # 4. Check experiment directories
  echo -e "${YELLOW}[4] Experiment Output Directories:${NC}"
  ssh -p "$SERVER_PORT" "$SERVER_HOST" "cd $SERVER_PATH && ls -lh exp_out/ 2>/dev/null | grep ^d | tail -5" 2>/dev/null || echo "  No experiments yet"
  echo ""

  # 5. Check disk usage
  echo -e "${YELLOW}[5] Disk Usage:${NC}"
  ssh -p "$SERVER_PORT" "$SERVER_HOST" "df -h /root/private_data | tail -1" 2>/dev/null
  echo ""

  echo -e "${BLUE}===========================================================${NC}"
  echo -e "${GREEN}Next update in ${INTERVAL}s... (Ctrl+C to stop)${NC}"

  sleep "$INTERVAL"
done

#!/bin/bash
# PE-FL Sync Script
# Syncs experiment materials from server to local and pushes to GitHub

SERVER="root@ksai.scnet.cn"
PORT="50319"
REMOTE_DIR="private_data/PE-FL/clustered-fl"
LOCAL_DIR="/Users/marenwen/FL"
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
LOG_FILE="$LOCAL_DIR/sync.log"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

log "🔄 Starting sync process..."
log "="*60

# ============================================================================
# Step 1: Sync experiment logs from server
# ============================================================================
log "📥 Step 1/6: Syncing experiment logs..."

mkdir -p "$LOCAL_DIR/experiments/logs"

rsync -avz --progress -e "ssh -p $PORT" \
    "$SERVER:$REMOTE_DIR/logs/" \
    "$LOCAL_DIR/experiments/logs/" \
    >> "$LOG_FILE" 2>&1

if [ $? -eq 0 ]; then
    log "✅ Logs synced successfully"
else
    log "❌ Error syncing logs"
    exit 1
fi

# ============================================================================
# Step 2: Sync experiment results from server
# ============================================================================
log "📥 Step 2/6: Syncing experiment results..."

mkdir -p "$LOCAL_DIR/experiments/results"

rsync -avz --progress -e "ssh -p $PORT" \
    "$SERVER:$REMOTE_DIR/exp_out/" \
    "$LOCAL_DIR/experiments/results/" \
    >> "$LOG_FILE" 2>&1

if [ $? -eq 0 ]; then
    log "✅ Results synced successfully"
else
    log "⚠️  Warning: Could not sync all results"
fi

# ============================================================================
# Step 3: Collect and parse results
# ============================================================================
log "📊 Step 3/6: Collecting experiment results..."

# Create results summary directory
mkdir -p "$LOCAL_DIR/experiments/summary"

# Parse all experiment results into CSV
SUMMARY_FILE="$LOCAL_DIR/experiments/summary/results_summary_$TIMESTAMP.csv"
echo "experiment,algorithm,alpha,hidden,local_steps,rounds,final_test_acc,best_test_acc,final_round,status" > "$SUMMARY_FILE"

# Function to parse a single log file
parse_log() {
    local exp_name=$1
    local log_path="$LOCAL_DIR/experiments/logs/${exp_name}.log"

    if [ ! -f "$log_path" ]; then
        echo "$exp_name,unknown,unknown,unknown,unknown,unknown,N/A,N/A,N/A,not_found"
        return
    fi

    # Extract config info from log
    local alpha=$(grep -oP 'alpha.*?:\s*\K[0-9.]+' "$log_path" 2>/dev/null | head -1)
    local hidden=$(grep -oP 'hidden.*?:\s*\K[0-9]+' "$log_path" 2>/dev/null | head -1)
    local local_steps=$(grep -oP 'local_update_steps.*?:\s*\K[0-9]+' "$log_path" 2>/dev/null | head -1)
    local total_rounds=$(grep -oP 'total_round_num.*?:\s*\K[0-9]+' "$log_path" 2>/dev/null | head -1)

    # Extract algorithm from config
    local algorithm=$(grep -oP 'robust_rule.*?:\s*\K\w+' "$log_path" 2>/dev/null | head -1)
    [ -z "$algorithm" ] && algorithm="unknown"

    # Extract final test accuracy (last occurrence)
    local final_acc=$(grep -oP 'test_acc.*?:\s*\K[0-9.]+' "$log_path" 2>/dev/null | tail -1)

    # Extract best test accuracy (maximum value)
    local best_acc=$(grep -oP 'test_acc.*?:\s*\K[0-9.]+' "$log_path" 2>/dev/null | sort -rn | head -1)

    # Extract final round
    local final_round=$(grep -oP 'Round #\K[0-9]+' "$log_path" 2>/dev/null | tail -1)

    # Determine status
    local status="completed"
    if [ -z "$final_acc" ]; then
        status="failed"
    elif [ ! -z "$total_rounds" ] && [ ! -z "$final_round" ]; then
        if [ "$final_round" -lt "$total_rounds" ]; then
            status="incomplete"
        fi
    fi

    # Output CSV line
    echo "$exp_name,$algorithm,${alpha:-N/A},${hidden:-N/A},${local_steps:-N/A},${total_rounds:-N/A},${final_acc:-N/A},${best_acc:-N/A},${final_round:-N/A},$status"
}

# Parse all known experiments
for exp in challenging_fedavg challenging_ma challenging_pe challenging_hybrid \
           pe_200 fedavg_200 ma_200 hybrid_200 ditto_200 fedprox_200 \
           baseline_fedavg ma pe hybrid fedprox ditto; do
    parse_log "$exp" >> "$SUMMARY_FILE"
done

log "✅ Results collected to: $SUMMARY_FILE"

# Create latest symlink
ln -sf "results_summary_$TIMESTAMP.csv" "$LOCAL_DIR/experiments/summary/results_summary_latest.csv"

# ============================================================================
# Step 4: Update PROJECT_STATUS.md with latest info
# ============================================================================
log "📝 Step 4/6: Updating PROJECT_STATUS.md..."

# Get GPU status
GPU_STATUS=$(ssh -p $PORT $SERVER "nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits" 2>/dev/null)

# Count running experiments
RUNNING_COUNT=$(ps aux | grep -c "federatedscope/main.py" 2>/dev/null || echo "0")

# Update timestamp in PROJECT_STATUS.md
sed -i '' "s/\*\*时间\*\*:.*/\*\*时间\*\*: $(date '+%Y-%m-%d %H:%M')/" "$LOCAL_DIR/PROJECT_STATUS.md"
sed -i '' "s/\*\*最后更新\*\*:.*/\*\*最后更新\*\*: $(date '+%Y-%m-%d %H:%M')/" "$LOCAL_DIR/PROJECT_STATUS.md"

log "✅ PROJECT_STATUS.md updated"

# ============================================================================
# Step 5: Git commit and push
# ============================================================================
log "🔧 Step 5/6: Committing to Git..."

cd "$LOCAL_DIR" || exit 1

# Add all changes
git add .

# Check if there are changes to commit
if git diff --cached --quiet; then
    log "ℹ️  No changes to commit"
else
    # Create commit message
    COMMIT_MSG="Sync experiment results - $(date '+%Y-%m-%d %H:%M')

Synced materials:
- Experiment logs
- Experiment results
- Updated summaries

Status:
- GPU: $GPU_STATUS
- Running experiments: $RUNNING_COUNT
- Summary: experiments/summary/results_summary_$TIMESTAMP.csv"

    git commit -m "$COMMIT_MSG"

    if [ $? -eq 0 ]; then
        log "✅ Changes committed"

        # Push to GitHub
        log "📤 Pushing to GitHub..."
        git push origin main

        if [ $? -eq 0 ]; then
            log "✅ Pushed to GitHub successfully"
        else
            log "⚠️  Warning: Could not push to GitHub (check your connection)"
        fi
    else
        log "❌ Error committing changes"
    fi
fi

# ============================================================================
# Step 6: Generate summary report
# ============================================================================
log "📋 Step 6/6: Generating summary report..."

REPORT_FILE="$LOCAL_DIR/experiments/summary/sync_report_$TIMESTAMP.md"

cat > "$REPORT_FILE" << EOF
# Sync Report - $(date '+%Y-%m-%d %H:%M:%S')

## Server Status
- **GPU**: $GPU_STATUS
- **Running Experiments**: $RUNNING_COUNT

## Synced Files
- Logs: $(ls -1 "$LOCAL_DIR/experiments/logs" | wc -l) files
- Results: $(ls -1d "$LOCAL_DIR/experiments/results"/*/ 2>/dev/null | wc -l) directories

## Experiment Summary

EOF

# Add table from CSV
echo "| Experiment | Algorithm | Alpha | Hidden | Status | Final Acc | Best Acc |" >> "$REPORT_FILE"
echo "|------------|-----------|-------|--------|--------|-----------|----------|" >> "$REPORT_FILE"

tail -n +2 "$SUMMARY_FILE" | while IFS=, read -r exp alg alpha hidden steps rounds final_acc best_acc round status; do
    echo "| $exp | $alg | $alpha | $hidden | $status | $final_acc | $best_acc |" >> "$REPORT_FILE"
done

cat >> "$REPORT_FILE" << EOF

## Next Steps
1. Review experiment logs for any failures
2. Generate visualizations from results
3. Update analysis documents

---
**Generated by**: sync_to_local_and_github.sh
**Sync timestamp**: $TIMESTAMP
EOF

log "✅ Summary report: $REPORT_FILE"

# Create latest symlink
ln -sf "sync_report_$TIMESTAMP.md" "$LOCAL_DIR/experiments/summary/sync_report_latest.md"

# ============================================================================
# Done
# ============================================================================
log ""
log "="*60
log "🎉 Sync complete!"
log ""
log "📂 Generated files:"
log "  - Summary CSV: experiments/summary/results_summary_$TIMESTAMP.csv"
log "  - Sync report: experiments/summary/sync_report_$TIMESTAMP.md"
log "  - Latest results: experiments/summary/results_summary_latest.csv"
log "  - Latest report: experiments/summary/sync_report_latest.md"
log ""
log "💡 Quick view: cat experiments/summary/sync_report_latest.md"
log ""

# Display quick summary
echo ""
echo "=========================================="
echo "Quick Summary"
echo "=========================================="
cat "$REPORT_FILE"
echo ""
echo "Full log: $LOG_FILE"
echo "=========================================="

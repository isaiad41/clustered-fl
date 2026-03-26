# PE-FL Automation Scripts

This directory contains automation scripts for managing the PE-FL experiments.

---

## 🔍 heartbeat_monitor.sh

**Purpose**: Monitors experiment status every 5 minutes and automatically fixes issues

**Usage**:
```bash
# Start the heartbeat monitor
./scripts/heartbeat_monitor.sh

# Or run in background
nohup ./scripts/heartbeat_monitor.sh > heartbeat_output.log 2>&1 &

# Check the log
tail -f heartbeat.log
```

**What it does**:
- Checks GPU utilization
- Monitors all experiment log files
- Detects stalled experiments (no update in 15 minutes)
- Detects failed experiments (log file too small)
- Automatically restarts failed/stalled experiments
- Logs all activities to `heartbeat.log`

**Monitored experiments**:
- `challenging_fedavg`, `challenging_ma`, `challenging_pe`, `challenging_hybrid`
- `pe_200`, `fedavg_200`

**Detection logic**:
- **Failed**: Log file < 1000 bytes
- **Stalled**: No update in 15 minutes
- **Completed**: Round > 0 but no recent activity
- **Running**: Recent activity detected

---

## 🔄 sync_to_local_and_github.sh

**Purpose**: Syncs all experiment materials from server to local and pushes to GitHub

**Usage**:
```bash
# Run the sync script
./scripts/sync_to_local_and_github.sh

# View latest summary
cat experiments/summary/sync_report_latest.md

# View results CSV
cat experiments/summary/results_summary_latest.csv
```

**What it does**:

### Step 1: Sync experiment logs
- Downloads all `.log` files from server
- Stores in `experiments/logs/`

### Step 2: Sync experiment results
- Downloads all experiment output directories
- Stores in `experiments/results/`

### Step 3: Parse results
- Extracts metrics from log files (accuracy, rounds, status)
- Generates CSV summary: `experiments/summary/results_summary_<timestamp>.csv`
- Creates symlink to latest: `experiments/summary/results_summary_latest.csv`

**CSV columns**:
- `experiment`: Experiment name
- `algorithm`: FedAvg, MA, PE, Hybrid, etc.
- `alpha`: LDA Non-IID parameter
- `hidden`: Model hidden size
- `local_steps`: Local training steps
- `rounds`: Total rounds
- `final_test_acc`: Final test accuracy
- `best_test_acc`: Best test accuracy achieved
- `final_round`: Last completed round
- `status`: completed, incomplete, failed, not_found

### Step 4: Update PROJECT_STATUS.md
- Updates timestamps
- Refreshes GPU status

### Step 5: Git commit and push
- Adds all changes
- Creates descriptive commit message
- Pushes to GitHub `master` branch

### Step 6: Generate summary report
- Creates markdown report: `experiments/summary/sync_report_<timestamp>.md`
- Includes experiment table, GPU status, file counts
- Creates symlink to latest: `experiments/summary/sync_report_latest.md`

**Generated files**:
```
experiments/summary/
├── results_summary_20260209_001530.csv
├── results_summary_latest.csv -> results_summary_20260209_001530.csv
├── sync_report_20260209_001530.md
└── sync_report_latest.md -> sync_report_20260209_001530.md
```

**Logs**: All activities logged to `sync.log`

---

## 📁 File Structure After Sync

```
/Users/marenwen/FL/
├── experiments/
│   ├── configs/           # Configuration files
│   ├── logs/              # Synced from server
│   ├── results/           # Synced from server
│   └── summary/           # Generated summaries
│       ├── results_summary_*.csv
│       ├── sync_report_*.md
│       └── *.latest.* (symlinks)
├── scripts/
│   ├── heartbeat_monitor.sh
│   ├── sync_to_local_and_github.sh
│   └── README.md (this file)
├── heartbeat.log          # Heartbeat monitor log
└── sync.log               # Sync script log
```

---

## 🚀 Quick Start Workflow

### Initial setup
```bash
# Make scripts executable (already done)
chmod +x scripts/*.sh

# Start heartbeat monitor on server (optional)
nohup ./scripts/heartbeat_monitor.sh > heartbeat_output.log 2>&1 &
```

### Regular workflow
```bash
# 1. When experiments complete, sync everything
./scripts/sync_to_local_and_github.sh

# 2. View latest results
cat experiments/summary/sync_report_latest.md

# 3. Check if any experiments failed
grep -E "failed|incomplete" experiments/summary/results_summary_latest.csv

# 4. View full sync log if needed
tail -100 sync.log
```

---

## 🔧 Configuration

### Server connection
Both scripts use these settings (edit if needed):

```bash
SERVER="root@ksai.scnet.cn"
PORT="50319"
REMOTE_DIR="private_data/PE-FL/clustered-fl"
LOCAL_DIR="/Users/marenwen/FL"
```

### Heartbeat timing
Current: checks every 5 minutes (300 seconds)

To change:
```bash
# Edit heartbeat_monitor.sh, last line
sleep 300  # Change to desired seconds
```

### Sync intervals
Run `sync_to_local_and_github.sh` manually whenever you want to sync.

For automatic syncing, add to crontab:
```bash
# Sync every hour
0 * * * * /Users/marenwen/FL/scripts/sync_to_local_and_github.sh
```

---

## 📊 Example Output

### Sync report example
```markdown
# Sync Report - 2026-02-09 00:30:15

## Server Status
- **GPU**: 68%, 2.4GB, 102W
- **Running Experiments**: 6

## Synced Files
- Logs: 12 files
- Results: 8 directories

## Experiment Summary

| Experiment | Algorithm | Alpha | Hidden | Status | Final Acc | Best Acc |
|------------|-----------|-------|--------|--------|-----------|----------|
| challenging_pe | pe | 0.01 | 256 | incomplete | 0.7234 | 0.7412 |
| pe_200 | pe | 0.1 | 4096 | running | 0.8845 | 0.8891 |
| hybrid | hybrid | 0.1 | 4096 | completed | 0.8912 | 0.8929 |
```

---

## 💡 Tips

1. **First sync might take longer** due to large result directories
2. **Check sync.log** if sync fails
3. **GitHub push requires** valid git credentials
4. **Heartbeat log grows over time** - consider rotating with `logrotate`
5. **CSV format** makes it easy to import into Excel/Python for analysis

---

## 🐛 Troubleshooting

### Sync fails with "No such file or directory"
- Check server connection: `ssh -p 50319 root@ksai.scnet.cn`
- Verify REMOTE_DIR exists on server

### Git push fails
- Check git remote: `git remote -v`
- Ensure you have push access: `git push --dry-run`
- Check credentials: `git config user.name` and `user.email`

### Heartbeat not restarting experiments
- Check if SSH keys are set up (passwordless login required)
- Verify experiment paths in the script
- Check heartbeat.log for error messages

---

**Maintainer**: Claude Code
**Last Updated**: 2026-02-09

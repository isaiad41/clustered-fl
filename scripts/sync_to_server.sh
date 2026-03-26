#!/bin/bash
# Sync PE-FL project to remote GPU server
# Usage: ./scripts/sync_to_server.sh [push|pull|status]

SERVER_HOST="root@ksai.scnet.cn"
SERVER_PORT="50319"
SERVER_PATH="/root/private_data/PE-FL"
LOCAL_PATH="/Users/marenwen/FL"

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

case "$1" in
  push)
    echo -e "${BLUE}Syncing to server...${NC}"
    
    # Create tarball locally (excluding unnecessary files)
    echo "Creating tarball..."
    cd "$LOCAL_PATH"
    tar czf /tmp/pe-fl-sync.tar.gz \
      --exclude='.git' \
      --exclude='__pycache__' \
      --exclude='*.pyc' \
      --exclude='exp_out' \
      --exclude='data' \
      --exclude='.DS_Store' \
      clustered-fl/ .claude/ CLAUDE.md
    
    # Copy to server
    echo "Uploading to server..."
    scp -P "$SERVER_PORT" /tmp/pe-fl-sync.tar.gz "$SERVER_HOST:/tmp/"
    
    # Extract on server
    echo "Extracting on server..."
    ssh -p "$SERVER_PORT" "$SERVER_HOST" << 'EOF'
mkdir -p /root/private_data/PE-FL
cd /root/private_data/PE-FL
tar xzf /tmp/pe-fl-sync.tar.gz
rm /tmp/pe-fl-sync.tar.gz
echo "Files extracted to /root/private_data/PE-FL"
ls -lh
EOF
    
    # Cleanup local tarball
    rm /tmp/pe-fl-sync.tar.gz
    
    echo -e "${GREEN}Sync complete!${NC}"
    ;;
    
  pull)
    echo -e "${BLUE}Pulling from server...${NC}"
    
    # Pull experiment results
    scp -P "$SERVER_PORT" -r \
      "$SERVER_HOST:$SERVER_PATH/clustered-fl/exp_out/" \
      "$LOCAL_PATH/clustered-fl/" 2>/dev/null || echo "No exp_out to pull"
    
    echo -e "${GREEN}Pull complete!${NC}"
    ;;
    
  status)
    echo -e "${BLUE}Checking server status...${NC}"
    ssh -p "$SERVER_PORT" "$SERVER_HOST" << 'EOF'
echo "Server: $(hostname)"
echo ""
echo "GPU Status:"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo ""
echo "Project directory:"
ls -lh /root/private_data/PE-FL 2>/dev/null || echo "Project not found on server"
echo ""
echo "Disk usage:"
df -h /root/private_data | tail -1
EOF
    ;;
    
  init)
    echo -e "${BLUE}Initializing project on server...${NC}"
    ssh -p "$SERVER_PORT" "$SERVER_HOST" << EOF
mkdir -p $SERVER_PATH
cd $SERVER_PATH
echo "Project directory created: $SERVER_PATH"
EOF
    
    echo -e "${YELLOW}Running initial push...${NC}"
    $0 push
    ;;
    
  *)
    echo "Usage: $0 {push|pull|status|init}"
    echo ""
    echo "Commands:"
    echo "  push   - Sync local code to server"
    echo "  pull   - Pull results/logs from server"
    echo "  status - Check server status"
    echo "  init   - Initialize project on server (first time)"
    exit 1
    ;;
esac

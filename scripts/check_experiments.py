#!/usr/bin/env python3
"""
Periodically check experiment outputs on remote server.

Usage:
    python scripts/check_experiments.py                  # Monitor every 60s
    python scripts/check_experiments.py --interval 30    # Monitor every 30s
    python scripts/check_experiments.py --once           # Check once and exit
"""

import argparse
import subprocess
import re
import time
import os
from datetime import datetime

# Server configuration
SERVER = "root@ksai.scnet.cn"
PORT = "50319"
PATH = "/root/private_data/PE-FL/clustered-fl"

# Colors
G, B, Y, R, C, BOLD, NC = '\033[0;32m', '\033[0;34m', '\033[1;33m', '\033[0;31m', '\033[0;36m', '\033[1m', '\033[0m'

def ssh(cmd):
    try:
        result = subprocess.run(f'ssh -p {PORT} {SERVER} "{cmd}"', shell=True, 
                              capture_output=True, text=True, timeout=30)
        return result.stdout
    except:
        return ""

def check():
    # Get main log
    log = ssh(f"cd {PATH} && tail -500 exp_out/final_run_v2.log 2>/dev/null")
    
    # Check running processes
    procs = ssh(f"cd {PATH} && ps aux | grep federatedscope | grep -v grep")
    running = 'pe' in procs.lower() or 'ma' in procs.lower() or 'fedavg' in procs.lower()
    
    # Parse each experiment
    experiments = {}
    for exp in ['fedavg', 'ma', 'pe', 'hybrid']:
        # Find experiment section in log
        pattern = rf'Running: {exp}(.+?)(?=Running:|\Z)'
        match = re.search(pattern, log, re.DOTALL | re.IGNORECASE)
        
        if match:
            section = match.group(1)
            
            # Extract rounds
            rounds = re.findall(r'Round #(\d+)', section)
            current_round = max([int(r) for r in rounds]) if rounds else 0
            
            # Extract accuracy
            accs = re.findall(r"test_acc.*?([0-9]\.[0-9]+)", section)
            acc = float(accs[-1]) if accs else 0.0
            
            # Extract loss  
            losses = re.findall(r"test_avg_loss.*?([0-9]\.[0-9]+)", section)
            loss = float(losses[-1]) if losses else 0.0
            
            # Check status
            if f'Completed: {exp}' in log:
                status = 'completed'
            elif current_round > 0:
                status = 'running'
            else:
                status = 'started'
                
            experiments[exp] = {
                'round': current_round,
                'acc': acc,
                'loss': loss,
                'status': status
            }
        else:
            experiments[exp] = {'round': 0, 'acc': 0, 'loss': 0, 'status': 'not_started'}
    
    # Get GPU status
    gpu = ssh("nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader")
    
    return experiments, running, gpu.strip()

def display(exps, running, gpu):
    os.system('clear' if os.name != 'nt' else 'cls')
    
    print(f"\n{B}{'='*90}{NC}")
    print(f"{BOLD}{C}PE-FL Experiment Monitor - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}{NC}")
    print(f"{B}{'='*90}{NC}\n")
    
    # Status table
    print(f"{BOLD}{'Experiment':<12} {'Status':<12} {'Round':<10} {'Test Acc':<35} {'Test Loss':<12}{NC}")
    print("-" * 100)
    
    for exp in ['fedavg', 'ma', 'pe', 'hybrid']:
        e = exps[exp]
        
        # Color status
        st = e['status']
        if st == 'completed':
            status_str = f"{G}Done{NC}"
        elif st == 'running':
            status_str = f"{Y}Running{NC}"
        elif st == 'started':
            status_str = f"{C}Started{NC}"
        else:
            status_str = f"{R}Waiting{NC}"
        
        round_str = f"{e['round']}/30" if e['round'] > 0 else "-"
        acc_str = f"{e['acc']:.4f}" if e['acc'] > 0 else "-"
        loss_str = f"{e['loss']:.4f}" if e['loss'] > 0 else "-"
        
        # Add progress bar for accuracy
        if e['acc'] > 0:
            bar_len = int(e['acc'] * 20)
            bar = '=' * bar_len + '.' * (20 - bar_len)
            acc_str += f"  [{bar}]"
        
        print(f"{exp:<12} {status_str:<20} {round_str:<10} {acc_str:<35} {loss_str:<12}")
    
    print(f"\n{B}{'='*100}{NC}")
    
    # GPU status
    if gpu:
        parts = gpu.split(',')
        if len(parts) >= 3:
            print(f"{BOLD}GPU:{NC} Memory: {parts[0].strip()} | Util: {parts[1].strip()} | Temp: {parts[2].strip()}C")
    
    # Overall status
    all_done = all(e['status'] == 'completed' for e in exps.values())
    any_running = running or any(e['status'] in ['running', 'started'] for e in exps.values())
    
    if all_done:
        print(f"\n{G}{BOLD}All experiments completed!{NC}")
        print(f"Run: {C}bash scripts/sync_to_server.sh pull{NC} to download results\n")
        
        # Show comparison
        print(f"{BOLD}Final Results:{NC}")
        sorted_exps = sorted(exps.items(), key=lambda x: x[1]['acc'], reverse=True)
        baseline = exps['fedavg']['acc']
        
        for name, e in sorted_exps:
            if e['acc'] > 0:
                improvement = ""
                if name != 'fedavg' and baseline > 0:
                    diff = ((e['acc'] - baseline) / baseline) * 100
                    improvement = f" ({'+' if diff > 0 else ''}{diff:.1f}%)"
                print(f"  {name:<12}: {e['acc']:.4f}{improvement}")
    elif any_running:
        print(f"\n{Y}Experiments in progress...{NC}")
    else:
        print(f"\n{R}Waiting for experiments to start...{NC}")
    
    print()
    return all_done

def main():
    parser = argparse.ArgumentParser(description='Monitor experiments')
    parser.add_argument('--interval', type=int, default=60, help='Check interval (seconds)')
    parser.add_argument('--once', action='store_true', help='Check once and exit')
    args = parser.parse_args()
    
    print(f"{C}Starting monitor... (Server: {SERVER}){NC}\n")
    
    try:
        while True:
            exps, running, gpu = check()
            all_done = display(exps, running, gpu)
            
            if args.once or all_done:
                break
            
            print(f"{C}Next update in {args.interval}s (Ctrl+C to stop){NC}")
            time.sleep(args.interval)
    
    except KeyboardInterrupt:
        print(f"\n{Y}Stopped by user{NC}")

if __name__ == '__main__':
    main()

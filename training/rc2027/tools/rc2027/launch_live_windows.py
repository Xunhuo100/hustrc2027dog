"""Start WSL PPO training and a native live monitor in one local session."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import time

from live_viewer_windows import ROOT, run_viewer


def wsl_path(path):
    path = Path(path).resolve()
    return '/mnt/'+path.drive[0].lower()+path.as_posix()[2:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--station',default='all')
    parser.add_argument('--num-envs',type=int,default=8)
    parser.add_argument('--iterations',type=int,default=1500)
    parser.add_argument('--full-speed',action='store_true')
    args = parser.parse_args()
    session = ROOT/'.rc2027-live'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    session.mkdir(parents=True,exist_ok=False)
    state = session/'state.json'
    command = ['wsl.exe','-d','Ubuntu-22.04','--','bash',wsl_path(ROOT/'run-rc2027.sh'),
               '--headless','--station',args.station,'--num_envs',str(args.num_envs),
               '--max_iterations',str(args.iterations),'--run_name','live_'+args.station,
               '--live-state',wsl_path(state)]
    if not args.full_speed:
        command += ['--live-real-time']
    (ROOT/'.rc2027-live/latest-session.txt').write_text(str(session),encoding='utf-8')
    with (session/'training.log').open('w',encoding='utf-8') as output:
        process = subprocess.Popen(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        (session/'launcher.json').write_text(json.dumps({'wsl_pid':process.pid,'command':command},indent=2),encoding='utf-8')
        try:
            result = run_viewer(state,trainer=process)
            print('Live monitor finished: '+json.dumps(result),flush=True)
        finally:
            state.with_suffix('.stop').write_text('Live window closed',encoding='utf-8')
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                print('Training is still shutting down; see '+str(session/'training.log'),flush=True)
    return process.poll()


if __name__ == '__main__':
    main()

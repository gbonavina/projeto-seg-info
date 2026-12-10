"""Run every protocol x model x input x seed with scripts/run_protocol.py, spread over the GPUs.

Finished runs (their JSON exists) are skipped, so the script can be restarted.
Run ``python scripts/run_protocol.py --prepare`` first.

Usage: python scripts/run_all.py [--gpus 0 1] [--per-gpu 3] [--seeds 0 1 2]
"""

import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ORDER = ('grouped_norm', 'random_raw', 'grouped_raw', 'random_norm')
MODELS = ('vit', 'resnet18_pt', 'resnet18', 'cnn')
INPUTS = ('ela', 'rgb')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', nargs='+', default=['0', '1'])
    ap.add_argument('--per-gpu', type=int, default=3)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--protocols', nargs='+', default=None, help='override the protocol list')
    ap.add_argument('--round', choices=('protocols', 'native'), default='protocols',
                    help='protocols: scripts/run_protocol.py over all protocols; '
                         'native: scripts/run_native.py under grouped_norm')
    args = ap.parse_args()
    script = 'run_protocol.py' if args.round == 'protocols' else 'run_native.py'
    protocols = args.protocols or (PROTOCOL_ORDER if args.round == 'protocols' else ('grouped_hist',))
    res_dir = 'protocols' if args.round == 'protocols' else 'native'

    jobs = []
    for seed, protocol, model, inp in itertools.product(args.seeds, protocols, MODELS, INPUTS):
        out = ROOT / 'results' / res_dir / protocol / f'{model}_{inp}_s{seed}.json'
        if not out.exists():
            jobs.append((protocol, model, inp, seed))
    print(f'{len(jobs)} runs to do', flush=True)

    slots = [g for g in args.gpus for _ in range(args.per_gpu)]
    running: dict[str, tuple] = {}
    failed = []
    while jobs or running:
        for slot_id, gpu in enumerate(slots):
            key = f'{gpu}:{slot_id}'
            proc = running.get(key)
            if proc is not None and proc[0].poll() is not None:
                if proc[0].returncode != 0:
                    failed.append(proc[1])
                    print(f'FAILED {proc[1]}', flush=True)
                else:
                    print(f'done {proc[1]}', flush=True)
                del running[key]
            if key not in running and jobs:
                protocol, model, inp, seed = jobs.pop(0)
                cmd = [sys.executable, str(ROOT / 'scripts' / script), '--protocol', protocol,
                       '--model', model, '--input', inp, '--seed', str(seed)]
                env = {'CUDA_VISIBLE_DEVICES': gpu, **{k: v for k, v in __import__('os').environ.items()
                                                       if k != 'CUDA_VISIBLE_DEVICES'}}
                err = ROOT / 'results' / res_dir / protocol / f'{model}_{inp}_s{seed}.err'
                err.parent.mkdir(parents=True, exist_ok=True)
                p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=open(err, 'w'))
                running[key] = (p, (protocol, model, inp, seed))
                print(f'start gpu{gpu} {protocol} {model} {inp} s{seed}', flush=True)
        time.sleep(10)
    print(f'all done; {len(failed)} failed: {failed}', flush=True)


if __name__ == '__main__':
    main()

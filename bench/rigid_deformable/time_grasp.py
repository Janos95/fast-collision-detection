"""Collect six-order blocks of complete solver trajectories on one Windows GPU."""
import argparse
import csv
import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time
import xml.etree.ElementTree as ET

MODES = ('closed', 'replay', 'replay', 'closed', 'closed', 'replay')
ARMS = ('global4', 'critical4', 'global8')


def cpu_times():
    counters = [ctypes.c_ulonglong() for _ in range(3)]
    if not ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(c) for c in counters)):
        raise OSError("GetSystemTimes failed")
    idle, kernel, user = (c.value for c in counters)
    return idle, kernel+user


def sample(pid, graphics):
    power = ctypes.create_string_buffer(20)
    ac = bool(ctypes.windll.kernel32.GetSystemPowerStatus(power)) and power.raw[0] == 1
    xml = ET.fromstring(subprocess.check_output(['nvidia-smi', '-q', '-x']))
    gpu, = xml.findall('gpu')
    foreign = desktop = 0
    for proc in gpu.findall('processes/process_info'):
        current = int(proc.findtext('pid'))
        if current == pid:
            continue
        if current in graphics and proc.findtext('type') in ('G', 'C+G'):
            desktop += 1
        else:
            foreign += 1
    thermal = [gpu.findtext('clocks_event_reasons/clocks_event_reason_'+k+'_thermal_slowdown')
               for k in ('hw','sw')]
    return dict(ac=ac, other=foreign, graphics=desktop, temperature=int(gpu.findtext('temperature/gpu_temp').split()[0]),
                utilization=int(gpu.findtext('utilization/gpu_util').split()[0]),
                clock=int(gpu.findtext('clocks/sm_clock').split()[0]),
                thermal=thermal, gpu=gpu.findtext('product_name'), driver=xml.findtext('driver_version'))


def clean(s):
    return s['ac'] and not s['other'] and s['thermal'] == ['Not Active', 'Not Active']


def check_block(rows):
    if len(rows) != 21:
        raise ValueError('Incomplete timing block')
    for i, row in enumerate(rows):
        rep, turn = divmod(i-3, 3)
        order = turn if rep < 0 else (rep%3 + (2-turn if rep>=3 else turn))%3
        if row[:3] != ['timing', ARMS[order], str(rep)] or not 0 < float(row[3]) < 1000:
            raise ValueError(f'Unexpected timing sample {row}')


def collect(root, graphics, timeout):
    deadline = time.monotonic()+timeout
    target = root/'timing'
    target.mkdir()
    manifest = {x.name:hashlib.sha256(x.read_bytes()).hexdigest()
                for x in [root/'grasp.exe', *(root/(a+'.dll') for a in ARMS)]}
    (target/'binaries.json').write_text(json.dumps(manifest, indent=2)+'\n')
    attempt = 0
    prev_idle,prev_total=cpu_times()
    def monitored(pid):
        nonlocal prev_idle,prev_total
        s=sample(pid,graphics)
        idle,total=cpu_times()
        s['cpu_busy']=round(100*(1-(idle-prev_idle)/max(1,total-prev_total)),2)
        prev_idle,prev_total=idle,total
        return s

    for block,mode in enumerate(MODES):
        while True:
            idle = 0
            while idle < 4:
                if time.monotonic()>deadline:
                    raise TimeoutError(f'No clean window for {mode} block {block}')
                status = monitored(None)
                idle = idle+1 if clean(status) and status['utilization']<=8 and status['temperature']<=70 and status['cpu_busy']<=20 else 0
                time.sleep(.5 if idle else 1.5)
            attempt += 1
            args = [str(root/'grasp.exe'), '6', '16', 'both']
            if mode == 'replay':
                args.append('replay')
            samples = [status]
            start = time.monotonic()
            with subprocess.Popen(args, cwd=root, stdout=subprocess.PIPE, text=True) as proc:
                while proc.poll() is None:
                    s = monitored(proc.pid)
                    s['elapsed'] = round(time.monotonic()-start,3)
                    samples.append(s)
                    time.sleep(.18)
                output = proc.stdout.read()
                if proc.returncode:
                    raise RuntimeError(f'Solver exited {proc.returncode}')
            rows = list(csv.reader(output.splitlines()))
            check_block(rows)
            good = all(clean(s) for s in samples) and len(samples)>=6 and statistics.median(s['cpu_busy'] for s in samples)<=25
            name = f'{block}-{mode}' if good else f'rejected-{attempt}'
            (target/(name+'.csv')).write_text(output)
            (target/(name+'.json')).write_text(json.dumps(samples, indent=1)+'\n')
            if good:
                print(name, [round(statistics.median(float(r[3]) for r in rows[3:] if r[1]==arm),5)
                             for arm in ARMS], flush=True)
                break
            print('Discarded contaminated block', attempt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--graphics', type=int, nargs='*', default=[],
                        help='Verified desktop graphics PIDs. Compute-only processes always disqualify a block.')
    parser.add_argument('--timeout', type=int, default=900)
    opt=parser.parse_args()
    collect(opt.root.resolve(), set(opt.graphics), opt.timeout)

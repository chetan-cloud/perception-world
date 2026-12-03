"""Run a preset CPU-only suite of independent Mip-NeRF 360 scene and capture tests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.request import urlopen

REPO = "YuanhaoXD/Mip-NeRF360"
REV = "df31214ab1a3d72e0e4bfa1bfb3c03132b5cbe22"
SCENES = ('counter','bonsai','bicycle','flowers','stump','garden','treehill')
# Fixed offsets before opening any of the photos or inspecting any metric.
STRIDES = (3,4,6)
LOCATIONS = ('first','middle','last')


def get(url, dest):
    if dest.is_file() and dest.stat().st_size>0:
        return
    last=None
    for _ in range(3):
        p=dest.with_suffix(dest.suffix+'.part')
        try:
            with urlopen(url,timeout=35) as r,p.open('wb') as f: shutil.copyfileobj(r,f)
            if p.stat().st_size <= 0:
                raise IOError('empty download')
            p.replace(dest)
            return
        except Exception as e:
            p.unlink(missing_ok=True);last=e
    raise last


def link(src,dest):
    if not dest.exists(): os.link(src,dest)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('model',type=Path)
    a=parser.parse_args()
    root=a.root.resolve();root.mkdir(parents=True,exist_ok=True)
    model=a.model.resolve(strict=True)
    base_url=f'https://huggingface.co/datasets/{REPO}/resolve/{REV}'
    index_url=f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}'
    # Work across scenes rather than spending the whole run on one scene.
    for offset in LOCATIONS:
        for stride in STRIDES:
            for scene in SCENES:
                cache=root/scene/'cache';cache.mkdir(parents=True,exist_ok=True)
                fidx=cache/'image-index.json'
                run=root/scene/f'{offset}-stride{stride}'
                run.mkdir(exist_ok=True)
                if (run/'run/report.json').exists():continue
                try:
                    get(f'{index_url}/{scene}/images_4',fidx)
                    filenames=sorted(Path(x['path']).name for x in json.loads(fidx.read_text())
                        if x.get('type')=='file' and re.fullmatch(r'[A-Za-z0-9_.-]+\.(jpg|jpeg|png)',Path(x['path']).name,re.I))
                    span=4*stride+1
                    if len(filenames)<span:raise ValueError('not enough input photos')
                    start={'first':0,'middle':(len(filenames)-span)//2,'last':len(filenames)-span}[offset]
                    window=filenames[start:start+span]
                    inputs=[window[x*stride] for x in range(5)]
                    held=[window[1],window[2*stride-1],window[4*stride-1]]
                    assert not set(inputs)&set(held)
                    manifest=dict(scene=scene,inputs=inputs,heldout=held,
                                  protocol=f'locked source-only settings, sorted filename window {offset}, stride {stride}; no test-based selection')
                    (run/'benchmark.json').write_text(json.dumps(manifest,indent=2)+'\n')
                    (run/'inputs').mkdir(exist_ok=True);(run/'withheld').mkdir(exist_ok=True)
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        jobs=[pool.submit(get,f'{base_url}/{scene}/images_4/{n}',cache/n)
                              for n in inputs+held]
                        jobs += [pool.submit(get,f'{base_url}/{scene}/sparse/0/{n}',cache/n)
                                   for n in ('cameras.bin','images.bin','points3D.bin')]
                        for f in jobs: f.result()
                    for n in inputs:link(cache/n,run/'inputs'/n)
                    for n in held+['cameras.bin','images.bin','points3D.bin']:link(cache/n,run/'withheld'/n)
                    print(f'START {scene} {offset} stride={stride}',flush=True)
                    with (run/'run.log').open('a') as log:
                        proc=subprocess.run([sys.executable,'-m','scripts.frozen_five_photo_benchmark',
                                             str(run),str(model),str(run/'run')],stdout=log,
                                             stderr=subprocess.STDOUT)
                    print(f'END {scene} {offset} stride={stride} code={proc.returncode}',flush=True)
                    if proc.returncode!=0: (run/'failure.txt').write_text(f'Benchmark returned {proc.returncode}\n')
                except Exception as e:
                    (run/'failure.txt').write_text(str(e)+'\n')
                    print(f'FAILED {scene} {offset} stride={stride}: {e}',flush=True)


if __name__=='__main__':main()

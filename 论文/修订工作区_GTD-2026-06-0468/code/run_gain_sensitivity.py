#!/usr/bin/env python3
"""Prespecified gain sensitivity; keeps the running primary runner unchanged.

k={0.5,2,4}, m=0.05, beta_max=0.2; default k=1 is reused from the
communication experiment at 3 rounds/dropout=0.5, seeds 0,1,2, top3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import run_revision_validation as rv
from revision_math import gated_action as explicit_gated_action

VERSION = 'gain_sensitivity_v1'
GAINS = [.5, 2., 4.]
ACTIVE_GAIN = None


def parameterized_gated_action(v, p, q_dcc, s, k=None, margin=None, beta_max=None, upper=1.05):
    """Route every underlying action call to the current explicit job parameters."""
    if ACTIVE_GAIN is None:
        raise RuntimeError('No gain job has been installed in this worker')
    # The primary runner calls gated_action without optional parameters; never
    # fall back to k=1. Explicit optional caller values must match the job.
    for name, value in [('k', k), ('margin', margin), ('beta_max', beta_max)]:
        if value is not None and float(value) != ACTIVE_GAIN[name]:
            raise ValueError(f'Caller {name} conflicts with gain job')
    return explicit_gated_action(v, p, q_dcc, s, k=ACTIVE_GAIN['k'],
                                margin=ACTIVE_GAIN['margin'], beta_max=ACTIVE_GAIN['beta_max'], upper=upper)


def jobs_for_manifest(source_sha):
    jobs=[]
    for case, days in [('case33', rv.CASE33_DAYS[:3]), ('case141', rv.CASE141_DAYS)]:
        for k in GAINS:
            label = str(k).replace('.', 'p')
            for seed in [0,1,2]:
                job = rv.job_spec(case,days,experiment=f'gain_k{label}',seed=seed,diagnostics=False)
                job.update(k=k,gain_wrapper_version=VERSION,gain_wrapper_sha256=source_sha)
                canonical=json.dumps({key:value for key,value in job.items() if key!='job_id'},sort_keys=True,separators=(',',':'))
                job['job_id']=f'{case}_gain_k{label}_s{seed}_'+hashlib.sha256(canonical.encode()).hexdigest()[:12]
                jobs.append(job)
    return jobs


def make_manifest(args):
    sha=rv.digest(__file__)
    jobs=jobs_for_manifest(sha)
    manifest=dict(version=VERSION,gain_wrapper_sha256=sha,primary_runner_sha256=rv.digest(rv.__file__),
                  gains=GAINS,margin=.05,beta_max=.2,seeds=[0,1,2],job_count=len(jobs),day_count=sum(len(j['days']) for j in jobs),
                  reuse_default='k=1 from primary communication/top3/dropout=0.5/rounds=3/seeds=0,1,2',
                  interpretation='Prespecified sensitivity; no post-hoc gain optimization',jobs=jobs)
    rv.json_write(args.manifest,manifest)
    print(json.dumps({key:value for key,value in manifest.items() if key!='jobs'},ensure_ascii=False),flush=True)


def run_payload(payload):
    global ACTIVE_GAIN
    job,settings=payload
    if job['gain_wrapper_sha256']!=rv.digest(__file__):
        raise RuntimeError('Gain manifest source hash differs from running wrapper')
    ACTIVE_GAIN={name:float(job[name]) for name in ['k','margin','beta_max']}
    previous=rv.gated_action
    rv.gated_action=parameterized_gated_action
    try:
        result=rv.run_job(payload)
    finally:
        rv.gated_action=previous
        ACTIVE_GAIN=None
    result_path=Path(settings['out_dir'])/'jobs'/job['job_id']/'result.json'
    if result_path.exists():
        stored=json.loads(result_path.read_text(encoding='utf-8'))
        stored['gain_sensitivity_runtime']={'version':VERSION,'wrapper_sha256':rv.digest(__file__),
                                            'effective_k':job['k'],'effective_margin':job['margin'],
                                            'effective_beta_max':job['beta_max'],
                                            'underlying_runner_sha256':rv.digest(rv.__file__)}
        rv.json_write(result_path,stored)
    return result


def run(args):
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    if manifest['gain_wrapper_sha256']!=rv.digest(__file__):
        raise RuntimeError('Regenerate gain manifest with the current wrapper')
    if manifest['primary_runner_sha256']!=rv.digest(rv.__file__):
        raise RuntimeError('Primary runner source changed since gain manifest was fixed')
    jobs=manifest['jobs']
    args.out_dir.mkdir(parents=True,exist_ok=True)
    rv.json_write(args.out_dir/'manifest.json',manifest)
    rv.load_data(args.data_dir,{job['scenario'] for job in jobs})
    settings={'project_root':str(args.project_root),'out_dir':str(args.out_dir),
              'keep_timeseries':args.keep_timeseries,'numba':True}
    payloads=[(job,settings) for job in jobs]
    if args.workers==1:
        for result in map(run_payload,payloads):
            print(json.dumps(result,ensure_ascii=False),flush=True)
    else:
        if 'fork' not in mp.get_all_start_methods():
            raise RuntimeError('Use --workers 1 outside the authorized Linux server')
        with mp.get_context('fork').Pool(min(args.workers,4)) as pool:
            for result in pool.imap_unordered(run_payload,payloads,chunksize=1):
                print(json.dumps(result,ensure_ascii=False),flush=True)
    rv.summarize(args.out_dir)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['manifest','run','summarize'])
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parent/'gain_manifest.json')
    p.add_argument('--out-dir',type=Path,default=Path(__file__).resolve().parent.parent/'results_gain_sensitivity')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--keep-timeseries',action='store_true')
    args=p.parse_args()
    if args.command=='manifest':
        make_manifest(args)
    elif args.command=='run':
        run(args)
    else:
        rv.summarize(args.out_dir)


if __name__=='__main__':
    main()

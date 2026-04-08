from vlmeval.smp import *
from vlmeval.dataset import SUPPORTED_DATASETS, build_dataset
import os.path as osp
import argparse
import threading
import timeout_decorator

LOCK = threading.Lock()

def load_summ(summ_file):
    if not osp.exists(summ_file):
        return {}
    return load(summ_file)

def dump_summ(summ, summ_file):
    dump(summ, summ_file)

@timeout_decorator.timeout(300, use_signals=False)
def timeout_build_dataset(dataset_name):
    return build_dataset(dataset_name)
    

DATASET_NAMES = set(k for k in SUPPORTED_DATASETS)
def get_default_work_dir():
    cur_path = osp.realpath(__file__)
    vlmeval_dir = osp.dirname(osp.dirname(cur_path))
    output_dir = osp.join(vlmeval_dir, 'outputs')
    return os.getenv('MMEVAL_ROOT', output_dir)


def parse_args(args):
    parser = argparse.ArgumentParser(description="Summarize VLMEvalKit results.")
    parser.add_argument(
        "--work-dir",
        type=str,
        default=get_default_work_dir(),
        help="Path to the VLMEvalKit outputs directory.",
    )
    args = parser.parse_args(args)
    return args


def dry_run(work_dir):
    fs = ls(work_dir, mode='dir', basename=True)
    tups = []
    for model_name in fs: 
        model_dir = osp.join(work_dir, model_name)
        files = os.listdir(model_dir)
        for dataset_name in DATASET_NAMES:
            file_name = f'{model_name}_{dataset_name}.tsv'
            if file_name not in files:
                continue
            tups.append((model_name, dataset_name))
    return tups

def handle_tup_list(tups, summ_file, work_dir):
    assert len(tups), tups
    dataset_name = tups[0][1]
    for item in tups:
        assert item[1] == dataset_name, item

    try:
        dataset = timeout_build_dataset(dataset_name)
    except Exception as e:
        print(f'{type(e)}: {str(e)}', flush=True)
        return dict(
            timeout_error=f'Timeout building dataset {dataset_name}', dataset=dataset_name)

    with LOCK:
        summ = load_summ(summ_file)
        logs = defaultdict(list)

    new_res = {}
    for item in tqdm(tups, desc=f'Summarizing {dataset_name}'):
        item_key = f'{item[0]};{item[1]}'
        if item_key in summ:
            prev_record = summ[item_key]
            assert 'timestamp' in prev_record, prev_record
            pred_file = f'{work_dir}/{item[0]}/{item[0]}_{item[1]}.tsv'
            if 'overall' not in prev_record:
                pass
            elif osp.exists(pred_file) and osp.getmtime(pred_file) <= prev_record['timestamp']:
                logs['skip'].append(dict(tup=item))
                continue
        try:
            res = dataset.report(item[0], item[1], root=work_dir, verbose=True)
            overall_upper = None
            for k in res:
                if k.lower() == 'overall' and k != 'overall':
                    overall_upper = k
            if overall_upper is not None:
                res['overall'] = res.pop(overall_upper)
            res['timestamp'] = time.time()
            new_res[item_key] = res
            max_err_rate = res['response_err_rate']
            if res.get('judge_err_rate', None) is not None:
                max_err_rate = max(max_err_rate, res['judge_err_rate'])
            # Thresholds: 0.005, 0.01
            if max_err_rate < 0.005:
                logs['pass'].append(dict(tup=item, max_err_rate=max_err_rate))
            elif 0.005 <= max_err_rate < 0.01:
                logs['warn'].append(dict(tup=item, max_err_rate=max_err_rate))
            else:
                logs['rerun'].append(dict(tup=item, max_err_rate=max_err_rate))
        except Exception as e:
            log = f'{type(e)}: {str(e)}'
            logs['fail'].append(dict(tup=item, log=log))
    with LOCK:
        summ = load_summ(summ_file)
        summ.update(new_res)
        dump_summ(summ, summ_file)
    return logs

def get_logs_by_model(logs_by_bench):
    by_model = dict()
    for b, logs in logs_by_bench.items():
        for cate, v in logs.items():
            for item in v:
                model_name = item['tup'][0]
                if model_name not in by_model:
                    by_model[model_name] = defaultdict(list)
                by_model[model_name][cate].append(item)
    return by_model 


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-w', '--work-dir', type=str, default=get_default_work_dir())
    parser.add_argument('--dry', action='store_true')
    parser.add_argument('--nproc', type=int, default=12)
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    work_dir = args.work_dir
    tups = dry_run(args.work_dir)
    dump(tups, osp.join(work_dir, 'dry_run.json'))

    if args.dry:    
        exit(0)
    
    summ_file = osp.join(work_dir, 'summarize.json')
    log_file = osp.join(work_dir, 'summarize_log.json')
    
    tup_groups = defaultdict(list)
    for item in tups:
        tup_groups[item[1]].append(item)
    dataset_names = [k for k in tup_groups]
    groups = [dict(tups=tup_groups[dname], summ_file=summ_file, work_dir=work_dir) for dname in dataset_names]
    logs = track_progress_rich(handle_tup_list, groups, nproc=args.nproc, desc='Summarizing')
    logs_by_bench = {dname: log for dname, log in zip(dataset_names, logs) if 'timeout_error' not in log}
    logs_by_model = get_logs_by_model(logs_by_bench)
    logs = dict(by_bench=logs_by_bench, by_model=logs_by_model)
    log_dict = {} if not osp.exists(log_file) else load(log_file)
    log_dict[int(time.time())] = logs
    dump(log_dict, log_file)

    bucket = 'vlmeval-data'
    prefix = 'data'
    TOS_URL_BASE = f"https://tosv.byted.org/obj/{bucket}/"
    load_env()
    client = TosUploadClient(bucket_name=bucket, ak=os.environ['VLMEVAL_DATA_TOS_AK'])
    basename = osp.basename(summ_file)
    client.upload_local_file(summ_file, osp.join(prefix, basename))
    url = osp.join(TOS_URL_BASE, prefix, basename)
    print(f'Uploaded {summ_file} to {url}')

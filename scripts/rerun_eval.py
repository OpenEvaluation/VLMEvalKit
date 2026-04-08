from vlmeval import *

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--file', type=str, required=True)
    parser.add_argument('-n', '--nproc', type=int, default=16)
    parser.add_argument('-p', '--parallel', type=int, default=4)
    args = parser.parse_args()
    return args

def rerun_single(fname, nproc=16):
    os.system(f'vlmutil eval {fname} --api-nproc {nproc} --rerun')

if __name__ == '__main__':
    args = parse_args()
    lines = mrlines(args.file)
    tups = [(fname, args.nproc) for fname in lines]
    track_progress_rich(rerun_single, tups, nproc=args.parallel, desc='Rerunning')
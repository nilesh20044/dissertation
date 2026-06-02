#!/usr/bin/env python3
# setup_dataset.py — run from graql_aaai/src/
# =============================================================================
# Uses ORIGINAL pddl_to_gym.gr_to_gym() + create_observabilities()
# with FastDownward (now installed via pddlgym_planners).
#
# Generates output/blocks_gr/ through output/blocks_gr10/
# and output/skgrid_gr/ through output/skgrid_gr10/
# so experiments.py runs unchanged.
#
# Usage (from graql_aaai/src/):
#   python setup_dataset.py --domains blocks
#   python setup_dataset.py --domains skgrid
#   python setup_dataset.py
# =============================================================================

import argparse, os, sys, tarfile, shutil

sys.path.insert(0, '.')

DATASET_PATH = '../goal-plan-recognition-dataset'
OUTPUT_PATH  = 'output'

DOMAIN_MAP = {
    'blocks': ('blocks-world',  'blocks_gr'),
    'skgrid': ('easy-ipc-grid', 'skgrid_gr'),
}


def get_problem_files(dataset_domain: str, n: int = 10) -> list:
    base = os.path.join(DATASET_PATH, dataset_domain)
    full_path = os.path.join(base, "100")
    if not os.path.exists(full_path):
        full_path = base
    files = sorted([f for f in os.listdir(full_path) if f.endswith('.tar.bz2')])
    print(f"  Found {len(files)} files in {dataset_domain}/100/")
    return [os.path.join(full_path, f) for f in files[:n]]


def extract_problem(tar_path: str, tmp_dir: str) -> str:
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    with tarfile.open(tar_path) as tar:
        tar.extractall(tmp_dir)
    subdirs = [d for d in os.listdir(tmp_dir)
               if os.path.isdir(os.path.join(tmp_dir, d))]
    return os.path.join(tmp_dir, subdirs[0]) if subdirs else tmp_dir


def setup_domain(domain_key: str, n_problems: int = 10):
    # Import the ORIGINAL pddl_to_gym functions (FD now available)
    from pddl_to_gym import gr_to_gym, create_observabilities

    dataset_folder, output_prefix = DOMAIN_MAP[domain_key]
    print(f"\nSetting up {domain_key} using original gr_to_gym() + create_observabilities()")

    tar_files = get_problem_files(dataset_folder, n_problems)

    tmp = 'tmp_extract'
    success = 0

    for i, tar_path in enumerate(tar_files, start=1):
        suffix = '' if i == 1 else str(i)
        out_dir = os.path.join(OUTPUT_PATH, output_prefix + suffix)
        print(f"\n  [{i}/{len(tar_files)}] {os.path.basename(tar_path)}")

        extracted = extract_problem(tar_path, tmp)
        print(f"    Extracted to: {extracted}")

        # Check required files exist
        required = ['domain.pddl', 'template.pddl', 'hyps.dat',
                    'obs.dat', 'real_hyp.dat']
        missing = [f for f in required
                   if not os.path.exists(os.path.join(extracted, f))]
        if missing:
            print(f"    [skip] Missing: {missing}")
            continue

        try:
            # Step 1: Convert to PDDLGym format using ORIGINAL gr_to_gym()
            print(f"    Running gr_to_gym() ...")
            gr_to_gym(extracted, OUTPUT_PATH)

            # Determine where gr_to_gym wrote the files
            # gr_to_gym writes to output/<extracted_dir_name>/
            extracted_name = os.path.basename(extracted)
            gr_out = os.path.join(OUTPUT_PATH, extracted_name)

            # Rename to expected output_prefix + suffix if different
            if gr_out != out_dir and os.path.exists(gr_out):
                if os.path.exists(out_dir):
                    shutil.rmtree(out_dir)
                shutil.move(gr_out, out_dir)
                print(f"    Moved to: {out_dir}/")

            # Step 2: Generate obs pkl using ORIGINAL create_observabilities()
            print(f"    Running create_observabilities() with FD ...")
            create_observabilities(out_dir, out_dir, ind=0)

            pkls = [f for f in os.listdir(out_dir) if f.endswith('.pkl')]
            print(f"    OK  {len(pkls)} pkl files: {pkls}")
            success += 1

        except Exception as e:
            print(f"    FAILED: {e}")
            import traceback; traceback.print_exc()
            continue

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n  {success}/{len(tar_files)} problems ready in {OUTPUT_PATH}/")


def main():
    p = argparse.ArgumentParser(
        description="Setup graql_aaai dataset using original pddl_to_gym + FD")
    p.add_argument("--domains", nargs="+",
                   default=list(DOMAIN_MAP.keys()),
                   choices=list(DOMAIN_MAP.keys()))
    p.add_argument("--problems", type=int, default=10)
    args = p.parse_args()

    print("graql_aaai Dataset Setup (original pipeline)")
    print(f"  Dataset: {DATASET_PATH}")
    print(f"  Output:  {OUTPUT_PATH}/")

    for domain in args.domains:
        setup_domain(domain, args.problems)

    print("\nDone. Now run: python experiments.py")


if __name__ == "__main__":
    main()
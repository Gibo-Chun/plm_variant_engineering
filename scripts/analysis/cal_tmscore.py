
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import (
    REPO_ROOT,
    SCRIPTS_ROOT,
    OUTPUT_ROOT,
    DATA_ROOT,
    MODEL_ROOT,
    HF_HUB_ROOT,
    FOLDSEEK_BIN,
    PLM_ROOT,
    INTEGRATED_DATA_ROOT,
    SAPROT_MODEL_DIR,
    ESMC600_SNAPSHOT,
    ESMC6B_SNAPSHOT,
    ESMC6B_SAE_SNAPSHOT,
    DPLM_STRUCTURES_DIR,
)
sys.path.insert(0, str(SCRIPTS_ROOT))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--query_dir",
        type=str,
        default=None,
        help="the dirname of query pdb files",
    )
    # if calculate diversity, ref_dir should be same to query_dir
    # if calculate novelty, ref_dir should be specified to the path of all pdb files
    parser.add_argument(
        "--ref_dir",
        type=str,
        default=None,
        help="the dirname of ref pdb files",
    )
    parser.add_argument(
        "--cal_type",
        choices=["diversity", "novelty"],
        required=True,
        help='Specify the type. Options are "diversity" or "novelty".',
    )
    args = parser.parse_args()

    query_dir = args.query_dir
    reference_dir = args.ref_dir

    if args.cal_type == "diversity":
        cal_diversity(query_dir, reference_dir)
    elif args.cal_type == "novelty":
        cal_novelty(query_dir, reference_dir)


def cal_novelty(query_dir, reference_dir):
    output_dir = os.path.join(query_dir, "../novelty")
    os.makedirs(output_dir, exist_ok=True)

    for dirname in os.listdir(query_dir):
        if not os.path.isdir(os.path.join(query_dir, dirname)):
            continue
        query_pdb_dir = os.path.join(query_dir, dirname)
        query_paths = [
            os.path.join(query_pdb_dir, pdb_name)
            for pdb_name in os.listdir(query_pdb_dir)
        ]
        reference_paths = [
            os.path.join(reference_dir, pdb_name)
            for pdb_name in os.listdir(reference_dir)
        ]
        os.makedirs(os.path.join(output_dir, dirname), exist_ok=True)
        tm_set2set(
            query_paths, reference_paths, os.path.join(output_dir, dirname)
        )  # , mp.cpu_count())


def cal_diversity(query_dir, reference_dir):
    output_dir = os.path.join(query_dir, "../diversity")
    os.makedirs(output_dir, exist_ok=True)

    for dirname in os.listdir(query_dir):
        if not os.path.isdir(os.path.join(query_dir, dirname)):
            continue
        query_pdb_dir = os.path.join(query_dir, dirname)
        reference_pdb_dir = os.path.join(reference_dir, dirname)
        query_paths = [
            os.path.join(query_pdb_dir, pdb_name)
            for pdb_name in os.listdir(query_pdb_dir)
        ]
        reference_paths = [
            os.path.join(reference_pdb_dir, pdb_name)
            for pdb_name in os.listdir(reference_pdb_dir)
        ]
        os.makedirs(os.path.join(output_dir, dirname), exist_ok=True)
        tm_set2set(
            query_paths, reference_paths, os.path.join(output_dir, dirname)
        )  # , mp.cpu_count())


if __name__ == "__main__":
    main()

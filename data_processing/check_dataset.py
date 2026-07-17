import os
from collections import Counter

DATA_ROOT = ("../../all_dataset/classification_dataset")

DATASETS = [
    "DART_seq",
   # "eTAM_seq",
    #"GLORI",
    #"GLORI_all",
    #"m6A_REF_seq",
    #"m6A_SAC_seq",
   # "m6ACE_seq",
    #"m6AConquer_OV",
    #"MAZTER_seq",
    #"MeRIP_seq",
   # "Oxford_nanopore",
   # "scDART_seq",
]

SPLITS = ["train", "valid", "test"]


def read_fasta(path):
    records = {}
    if not os.path.exists(path):
        return None

    current_id = None
    seq_parts = []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if current_id is not None:
                    records[current_id] = "".join(seq_parts)
                current_id = line[1:].strip()
                seq_parts = []
            else:
                seq_parts.append(line.upper())

        if current_id is not None:
            records[current_id] = "".join(seq_parts)

    return records


def summarize_fasta(records):
    lengths = [len(seq) for seq in records.values()]
    bases = Counter()

    for seq in records.values():
        bases.update(seq)

    return {
        "n_records": len(records),
        "min_len": min(lengths) if lengths else 0,
        "max_len": max(lengths) if lengths else 0,
        "mean_len": sum(lengths) / len(lengths) if lengths else 0,
        "length_counts": Counter(lengths),
        "base_counts": bases,
    }


def check_one_dataset(dataset_name):
    dataset_dir = os.path.join(DATA_ROOT, dataset_name)

    print("=" * 90)
    print(f"Dataset: {dataset_name}")
    print(f"Path: {dataset_dir}")

    if not os.path.exists(dataset_dir):
        print("Status: NOT FOUND")
        return

    for split in SPLITS:
        seq_path = os.path.join(dataset_dir, f"{split}_seq.fasta")
        label_path = os.path.join(dataset_dir, f"{split}_label_trans.fasta")

        print("-" * 90)
        print(f"Split: {split}")

        seq_records = read_fasta(seq_path)
        label_records = read_fasta(label_path)

        if seq_records is None:
            print(f"Missing sequence file: {seq_path}")
            continue

        if label_records is None:
            print(f"Missing label file: {label_path}")
            continue

        seq_summary = summarize_fasta(seq_records)
        label_summary = summarize_fasta(label_records)

        common_ids = set(seq_records.keys()) & set(label_records.keys())
        seq_only = set(seq_records.keys()) - set(label_records.keys())
        label_only = set(label_records.keys()) - set(seq_records.keys())

        mid_labels = []
        matched_len_count = 0
        valid_mid_count = 0

        for k in common_ids:
            seq = seq_records[k]
            label = label_records[k]

            if len(seq) == len(label):
                matched_len_count += 1
                mid = len(label) // 2
                mid_label = label[mid]
                mid_labels.append(mid_label)

                if mid_label in {"0", "1"}:
                    valid_mid_count += 1

        print(f"Sequence file: {seq_path}")
        print(f"Label file:    {label_path}")

        print(f"Sequence records: {seq_summary['n_records']}")
        print(f"Label records:    {label_summary['n_records']}")
        print(f"Common IDs:        {len(common_ids)}")
        print(f"Seq-only IDs:      {len(seq_only)}")
        print(f"Label-only IDs:    {len(label_only)}")

        print()
        print("Sequence length:")
        print(f"  min={seq_summary['min_len']}, max={seq_summary['max_len']}, mean={seq_summary['mean_len']:.2f}")
        print(f"  length distribution: {dict(seq_summary['length_counts'].most_common(10))}")

        print("Label length:")
        print(f"  min={label_summary['min_len']}, max={label_summary['max_len']}, mean={label_summary['mean_len']:.2f}")
        print(f"  length distribution: {dict(label_summary['length_counts'].most_common(10))}")

        print()
        print(f"Same seq/label length among common IDs: {matched_len_count}/{len(common_ids)}")
        print(f"Valid middle labels 0/1: {valid_mid_count}/{len(common_ids)}")
        print(f"Middle label counts: {dict(Counter(mid_labels))}")

        print()
        print(f"Sequence base counts: {dict(seq_summary['base_counts'])}")
        print(f"Label character counts: {dict(label_summary['base_counts'])}")


def main():
    print("Checking classification datasets")
    print(f"Working directory: {os.getcwd()}")
    print(f"DATA_ROOT: {os.path.abspath(DATA_ROOT)}")

    for dataset in DATASETS:
        check_one_dataset(dataset)


if __name__ == "__main__":
    main()
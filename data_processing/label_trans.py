# -*- coding: utf-8 -*-

def load_fasta_lines(fasta_file):
    """Load a FASTA-like file into lists: headers and sequences"""
    headers = []
    sequences = []
    with open(fasta_file, 'r') as f:
        current_seq = []
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_seq:
                    sequences.append(''.join(current_seq))
                    current_seq = []
                headers.append(line)
            else:
                current_seq.append(line)
        if current_seq:
            sequences.append(''.join(current_seq))
    return headers, sequences


def fix_label_sequence(seq):
    """Convert '1' → '0', '2' → '1'; others → '0'"""
    return ''.join(['1' if c == '2' else '0'  for c in seq])


def save_fasta(headers, sequences, out_file):
    with open(out_file, 'w') as f:
        for h, s in zip(headers, sequences):
            f.write(f"{h}\n")
            f.write(f"{s}\n")


def validate_center_position(sequences, required_len=15000):
    """Check 7500th character validity in fixed sequences"""
    invalid = []
    for i, seq in enumerate(sequences):
        if len(seq) != required_len:
            continue
        center_char = seq[7499]
        if center_char not in ['0', '1']:
            invalid.append((i, center_char))
    return invalid


if __name__ == "__main__":
    in_file = "all_dataset/DART_dataset/train_label.fasta"
    out_file = "all_dataset/DART_dataset/train_label_trans.fasta"

    print("[INFO] Loading label file...")
    headers, raw_seqs = load_fasta_lines(in_file)

    print("[INFO] Fixing label values...")
    fixed_seqs = [fix_label_sequence(s) for s in raw_seqs]

    print("[INFO] Saving fixed label file...")
    save_fasta(headers, fixed_seqs, out_file)

    print("[INFO] Validating center positions...")
    invalid = validate_center_position(fixed_seqs)

    print(f"[RESULT] Total sequences: {len(fixed_seqs)}")
    print(f"[RESULT] Invalid 7500th positions after fix: {len(invalid)}")
    if invalid:
        for i in range(min(5, len(invalid))):
            idx, char = invalid[i]
            print(f"  {headers[idx]}: 7500th = '{char}'")
    else:
        print("✅ All 7500th positions are valid (0 or 1)!")

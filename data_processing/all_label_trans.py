# -*- coding: utf-8 -*-
import os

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
    """Convert '1'→'0', '2'→'1'; others →'0'"""
    return ''.join(['1' if c == '2' else '0' for c in seq])

def save_fasta(headers, sequences, out_file):
    with open(out_file, 'w') as f:
        for h, s in zip(headers, sequences):
            f.write(f"{h}\n{s}\n")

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
    base_dir = "all_dataset/classification_dataset"
    techs = ["MAZTER_seq", "eTAM_seq", "DART_seq", "m6ACE_seq", "m6A_SAC_seq", 
             "Oxford_nanopore", "scDART_seq", "MeRIP_seq", "GLORI", "m6A_REF_seq"]

    for tech in techs:
        tech_dir = os.path.join(base_dir, tech)
        if not os.path.exists(tech_dir):
            print(f"[WARNING] Directory {tech_dir} does not exist, skipping...")
            continue

        files = [f for f in os.listdir(tech_dir) if f.endswith("_label.fasta")]
        
        for fname in files:
            in_file = os.path.join(tech_dir, fname)
            out_file = os.path.join(tech_dir, fname.replace("_label.fasta", "_label_trans.fasta"))

            print(f"\n[INFO] Processing {tech}/{fname} ...")
            headers, raw_seqs = load_fasta_lines(in_file)

            fixed_seqs = [fix_label_sequence(s) for s in raw_seqs]
            save_fasta(headers, fixed_seqs, out_file)

            invalid = validate_center_position(fixed_seqs)
            print(f"[RESULT] {tech}/{fname}: {len(fixed_seqs)} sequences, invalid centers = {len(invalid)}")
            if invalid:
                for i in range(min(3, len(invalid))):
                    idx, char = invalid[i]
                    print(f"  {headers[idx]}: 7500th = '{char}'")
            else:
                print("  ✅ All 7500th positions valid (0/1)")
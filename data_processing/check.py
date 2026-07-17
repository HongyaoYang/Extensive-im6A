from torch.utils.data import Dataset

# Define M6ADataset class
class M6ADataset(Dataset):
    def __init__(self, fasta_file, label_file, input_len=15000):
        self.input_len = input_len
        self.seq_dict = self._read_fasta(fasta_file)
        self.label_dict = self._read_fasta(label_file)
        self.keys = []
        self.total_pos = 0
        self.total_neg = 0

        for k, s in self.seq_dict.items():
            if k in self.label_dict and len(s) == input_len and len(self.label_dict[k]) == input_len:
                mid = input_len // 2
                label_mid = self.label_dict[k][mid]
                if label_mid in '01':
                    self.keys.append((k, s, int(label_mid)))
                    if label_mid == '1':
                        self.total_pos += 1
                    else:
                        self.total_neg += 1

        self.total_samples = self.total_pos + self.total_neg
        self.p_pos = self.total_pos / self.total_samples if self.total_samples > 0 else 0.5
        self.p_neg = self.total_neg / self.total_samples if self.total_samples > 0 else 0.5
        print(f"Loaded {len(self.keys)} samples with {self.total_pos} positive and {self.total_neg} negative labels.")
        print(f"Positive proportion: {self.p_pos:.4f}, Negative proportion: {self.p_neg:.4f}")

    def _read_fasta(self, path):
        data = {}
        with open(path) as f:
            key = None
            for line in f:
                if line.startswith('>'):
                    key = line[1:].strip()
                    data[key] = ''
                else:
                    data[key] += line.strip().upper()
        return data

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        gid, seq, label = self.keys[idx]
        nt2onehot = {'A': [1,0,0,0], 'C': [0,1,0,0], 'G': [0,0,1,0], 'T': [0,0,0,1]}
        seq_encoded = torch.tensor([nt2onehot.get(n, [0,0,0,0]) for n in seq], dtype=torch.float32).T
        return seq_encoded, torch.tensor(label, dtype=torch.long), gid

# Function to check dataset quality
def check_dataset_quality(dataset):
    print(f"Total samples: {len(dataset.keys)}")
    print(f"Positive samples: {dataset.total_pos}")
    print(f"Negative samples: {dataset.total_neg}")

    # Check sequence lengths
    wrong_seq_len = [gid for gid, seq, _ in dataset.keys if len(seq) != dataset.input_len]
    if wrong_seq_len:
        print(f"Samples with wrong sequence length: {len(wrong_seq_len)}")
    else:
        print("All sequences have correct length.")

    # Check label lengths
    gids = [k[0] for k in dataset.keys]
    wrong_label_len = [gid for gid in gids if len(dataset.label_dict[gid]) != dataset.input_len]
    if wrong_label_len:
        print(f"Samples with wrong label length: {len(wrong_label_len)}")
    else:
        print("All labels have correct length.")

    # Check for invalid characters in sequences
    invalid_seq = [(gid, set(seq) - {'A', 'C', 'G', 'T'}) for gid, seq, _ in dataset.keys if set(seq) - {'A', 'C', 'G', 'T'}]
    if invalid_seq:
        print(f"Samples with invalid sequence characters: {len(invalid_seq)}")
        for gid, invalid_chars in invalid_seq:
            print(f"  - {gid}: {invalid_chars}")
    else:
        print("No invalid characters in sequences.")

    # Check for invalid characters in labels
    invalid_label = [(gid, set(dataset.label_dict[gid]) - {'0', '1'}) for gid in gids if set(dataset.label_dict[gid]) - {'0', '1'}]
    if invalid_label:
        print(f"Samples with invalid label characters: {len(invalid_label)}")
        for gid, invalid_chars in invalid_label:
            print(f"  - {gid}: {invalid_chars}")
    else:
        print("No invalid characters in labels.")

# Main block
if __name__ == "__main__":
    train_dataset = M6ADataset("all_dataset/classification_dataset/GLORI_all/test_seq.fasta", 
				"all_dataset/classification_dataset/GLORI_all/test_label_trans.fasta")
    check_dataset_quality(train_dataset)
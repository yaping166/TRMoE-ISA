import os
import random
import shutil

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_layer_list(spec):
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def decode_sequences(tokenizer, sequences):
    if sequences is None:
        return []
    pad_id = tokenizer.pad_token_id
    sequences = np.where(sequences == -100, pad_id, sequences)
    return tokenizer.batch_decode(sequences, skip_special_tokens=True)


def remove_best_checkpoint(output_dir, filename="best_model.pt"):
    path = os.path.join(output_dir, filename)
    if os.path.isfile(path):
        os.remove(path)

def cleanup_after_eval(output_dir):
    results_dir = os.path.join(output_dir, "results")
    keep_result_files = {"summary_metrics.json", "detailed_predictions.json"}

    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        if name == "results" and os.path.isdir(path):
            for result_name in os.listdir(results_dir):
                if result_name not in keep_result_files:
                    remnant = os.path.join(results_dir, result_name)
                    if os.path.isdir(remnant) and not os.path.islink(remnant):
                        shutil.rmtree(remnant)
                    else:
                        os.remove(remnant)
            continue
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


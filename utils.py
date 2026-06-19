import ast
import json
from typing import Dict, List

import torch
from pyctcdecode import build_ctcdecoder
from transformers import Wav2Vec2FeatureExtractor

SAMPLE_RATE = 16000
PAD_TOKEN_ID = 0
BLANK_TOKEN_ID = 0
ERROR_PAD_ID = 2
BLANK_TOKEN = "<blank>"


def get_device() -> torch.device:
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def build_feature_extractor() -> Wav2Vec2FeatureExtractor:
    return Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=SAMPLE_RATE,
        padding_value=0.0,
        padding_side='right',
        do_normalize=True,
        return_attention_mask=True,
    )


def build_ctc_labels(vocab: Dict[str, int]) -> List[str]:
    labels = [""] * len(vocab)
    for token, index in vocab.items():
        labels[index] = "" if index == BLANK_TOKEN_ID else token
    return labels


def create_decoder(vocab: Dict[str, int]):
    return build_ctcdecoder(labels=build_ctc_labels(vocab))


def load_vocab(vocab_path: str) -> Dict[str, int]:
    with open(vocab_path, 'r', encoding='utf-8') as f:
        vocab = json.load(f)

    if "" in vocab:
        vocab["<eps>"] = vocab.pop("")

    if vocab.get(BLANK_TOKEN) == BLANK_TOKEN_ID:
        return vocab

    # CTC requires a dedicated blank id. If an older vocab uses id 0 for a
    # real phone, shift all phones by one and reserve 0 for <blank>.
    shifted_vocab = {BLANK_TOKEN: BLANK_TOKEN_ID}
    for token, index in sorted(vocab.items(), key=lambda item: item[1]):
        if token == BLANK_TOKEN:
            continue
        shifted_vocab[token] = index + 1
    return shifted_vocab


def text_to_tensor(string_text: str, vocab: Dict[str, int]) -> List[int]:
    return [
        vocab[token]
        for token in str(string_text).split(' ')
        if token and token not in {'$', BLANK_TOKEN}
    ]


def parse_error(error_raw) -> List[int]:
    if isinstance(error_raw, str):
        return ast.literal_eval(error_raw)
    return list(error_raw)


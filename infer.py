"""
Predykcja dla pojedynczego URL.

Przykład:
    python infer.py --model cnn --url "https://example.com"
"""

from __future__ import annotations

import argparse

import torch

from models import build_model
from src.config import MAX_LEN, MODEL_NAMES, RESULTS_DIR
from src.preprocessing import encode_url, load_vocab
from train import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inferencja phishing/legitimate")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_NAMES)
    parser.add_argument("--url", type=str, required=True, help="Adres URL do oceny")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Próg prawdopodobieństwa klasy phishing",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ckpt_path = RESULTS_DIR / args.model / "best_model.pt"
    if not ckpt_path.exists():
        print(f"Brak modelu: {ckpt_path}")
        print(f"Uruchom: python train.py --model {args.model}")
        return 1

    device = get_device()
    vocab = load_vocab()
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    model = build_model(args.model, vocab_size=checkpoint["vocab_size"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    encoded = encode_url(args.url.strip(), vocab, MAX_LEN)
    x = torch.tensor([encoded], dtype=torch.long, device=device)

    with torch.no_grad():
        logit = model(x)
        prob_phishing = float(torch.sigmoid(logit).item())

    is_phishing = prob_phishing >= args.threshold
    label = "Phishing URL" if is_phishing else "Legitimate URL"
    confidence = prob_phishing if is_phishing else (1.0 - prob_phishing)

    print(f"URL: {args.url}")
    print(f"Model: {args.model}")
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence * 100:.1f}%")
    print(f"P(phishing) = {prob_phishing:.4f}")
    print(
        "Note: confidence is the model probability, "
        "not a guarantee that the website is safe."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

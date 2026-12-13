"""
Inference for a single URL or a CSV file of URLs.

Examples:
    python infer.py --model cnn --url "https://example.com"
    python infer.py --model cnn --input data/sample_urls.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from models import build_model
from src.checkpoint_utils import load_checkpoint, verify_checkpoint_vocab
from src.config import MAX_LEN, MODEL_NAMES, RESULTS_DIR
from src.preprocessing import encode_url, load_vocab, normalize_url
from train import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phishing/legitimate inference")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_NAMES)
    parser.add_argument("--url", type=str, default=None, help="Single URL to score")
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="CSV with a URL column (writes predictions beside the file)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output CSV path for --input mode",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold on P(phishing)",
    )
    parser.add_argument(
        "--allow-unsafe-load",
        action="store_true",
        help="Allow torch.load(weights_only=False) for a trusted legacy checkpoint",
    )
    return parser.parse_args()


def load_model(model_name: str, device: torch.device, allow_unsafe: bool = False):
    ckpt_path = RESULTS_DIR / model_name / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing model: {ckpt_path}\nRun: python train.py --model {model_name}"
        )
    vocab = load_vocab()
    checkpoint = load_checkpoint(
        ckpt_path, map_location=device, allow_unsafe=allow_unsafe
    )
    verify_checkpoint_vocab(checkpoint, vocab)
    model = build_model(model_name, vocab_size=checkpoint["vocab_size"]).to(device)
    try:
        model.load_state_dict(checkpoint["model_state"])
    except (KeyError, RuntimeError) as exc:
        raise ValueError(
            f"Checkpoint {ckpt_path} does not match the {model_name} architecture: "
            f"{exc}\nRe-download (python download_model.py) or retrain."
        ) from exc
    model.eval()
    return model, vocab


@torch.no_grad()
def predict_prob(model, vocab, url: str, device: torch.device) -> float:
    encoded = encode_url(normalize_url(url), vocab, MAX_LEN)
    x = torch.tensor([encoded], dtype=torch.long, device=device)
    logit = model(x)
    return float(torch.sigmoid(logit).item())


def format_confidence(confidence: float) -> str:
    # Use 2 decimals so 0.9996 -> 99.96%, not 100.0%
    return f"{confidence * 100:.2f}%"


def print_single(url: str, model_name: str, prob: float, threshold: float) -> None:
    is_phishing = prob >= threshold
    label = "Phishing URL" if is_phishing else "Legitimate URL"
    confidence = prob if is_phishing else (1.0 - prob)
    print(f"URL: {url}")
    print(f"Model: {model_name}")
    print(f"Prediction: {label}")
    print(f"Confidence: {format_confidence(confidence)}")
    print(f"P(phishing) = {prob:.4f}")
    print(
        "Note: confidence is the model probability, "
        "not a guarantee that the website is safe."
    )


def run_csv(
    model,
    vocab,
    input_path: Path,
    output_path: Path,
    device: torch.device,
    threshold: float,
) -> None:
    df = pd.read_csv(input_path)
    url_col = None
    for candidate in ("URL", "url"):
        if candidate in df.columns:
            url_col = candidate
            break
    if url_col is None:
        raise ValueError(f"CSV must contain a URL/url column: {input_path}")

    probs = [predict_prob(model, vocab, str(u), device) for u in df[url_col].tolist()]
    out = pd.DataFrame(
        {
            "url": [normalize_url(str(u)) for u in df[url_col].tolist()],
            "p_phishing": probs,
            "label": [1 if p >= threshold else 0 for p in probs],
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"Wrote predictions: {output_path}")


def main() -> int:
    args = parse_args()
    if (args.url is None) == (args.input is None):
        print("Provide exactly one of --url or --input")
        return 1

    device = get_device()
    try:
        model, vocab = load_model(args.model, device, args.allow_unsafe_load)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc))
        return 1

    if args.url is not None:
        prob = predict_prob(model, vocab, args.url, device)
        print_single(args.url, args.model, prob, args.threshold)
        return 0

    input_path = Path(args.input)
    output_path = (
        Path(args.output)
        if args.output
        else input_path.with_name(input_path.stem + "_predictions.csv")
    )
    try:
        run_csv(model, vocab, input_path, output_path, device, args.threshold)
    except Exception as exc:
        print(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

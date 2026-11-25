"""Run RGB-only inference from a supplied checkpoint, without dataset download."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
from aip304.model import load_predictor, predict_image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--image', type=Path, required=True)
parser.add_argument('--device', default='auto')
args = parser.parse_args()
model, names, device = load_predictor(args.checkpoint, args.device)
size = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['image_size']
print(json.dumps(predict_image(args.image, model, names, device, image_size=size), indent=2))

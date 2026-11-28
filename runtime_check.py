#!/usr/bin/env python3
"""Read-only tensor/runtime inventory; no model downloads, essays or service changes."""
import argparse
import importlib.metadata
import json
import os
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--device', default=os.environ.get('OWENIZER_DETECTOR_DEVICE', 'cpu'))
args = parser.parse_args()
os.environ['OWENIZER_DETECTOR_DEVICE'] = args.device
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
report = {'scope': 'tensor_runtime_only', 'requested_device': args.device, 'ready': False,
          'model_fit_verified': False, 'score_agreement_verified': False}
try:
    import torch
    report.update(torch=torch.__version__, python=sys.version.split()[0], cuda_runtime=torch.version.cuda, cuda_available=torch.cuda.is_available())
    from owenizer_detector.models import DEVICE
    report.update(device=str(DEVICE), torch=torch.__version__, transformers=importlib.metadata.version('transformers'),
                  cuda_runtime=torch.version.cuda, cuda_available=torch.cuda.is_available())
    value = torch.ones(8, device=DEVICE).sum().item()
    if value != 8:
        raise RuntimeError('Tensor smoke check failed')
    if DEVICE.type == 'cuda':
        properties = torch.cuda.get_device_properties(DEVICE)
        report.update(gpu=properties.name, vram_bytes=properties.total_memory,
                      compute_capability=[properties.major, properties.minor])
    report['ready'] = True
except Exception as error:
    # Metadata only: avoid exception strings and tracebacks in diagnostics.
    report['error_type'] = type(error).__name__
print(json.dumps(report, allow_nan=False))
sys.exit(0 if report['ready'] else 1)

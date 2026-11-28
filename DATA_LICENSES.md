# Data licenses

The evaluation corpora used to calibrate and measure this detector are
**not redistributed in this repository**. The committed calibration metadata
(`owenizer_detector/calibration.json`, `reports/calibration-report.json`) pins
the exact input hashes so third parties with access to the same corpora can
reproduce the fit. This file documents the datasets involved for transparency.

## Model training datasets (upstream)

| Dataset | Used by | License | Status |
|---|---|---|---|
| RAID (`liamdugan/raid`) | Desklib training | MIT (HF card/tags) | verified |
| DACTYL 2.0 (`ShantanuT01/DACTYL`) | Vanguard training | MIT (HF tag) | tag-level only |
| MAGA-Bench | Vanguard training | not stated / not on HF | **unverified** |
| LLMTrace | Vanguard training | mirrors tagged Apache-2.0 | **unverified** |

## Tylo evaluation corpus

Composed locally for calibration (`data/eval.jsonl`, `data/mixed.jsonl`,
`data/window_ids.txt` — all excluded from the repository). Sources include
Wikipedia pre-2022 text, CC-BY PMC abstracts, public-domain literature, and
200 student essays from the PERSUADE 2.0 corpus (official repository states
CC BY 4.0; some literature describes a non-commercial restriction — this
contradiction must be resolved before any public redistribution of that
portion). None of this data is committed or published by this repository.

## Citations (courtesy)

```
@article{thorat2026panclef,
  title={Team DACTYL at PAN 2026: Bayesian Data Mixing and Empirical X-risk
         Minimization for AI-text Detection},
  author={Thorat, Shantanu},
  journal={Working Notes of CLEF},
  year={2026}
}

@misc{modernbert,
  title={Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for
         Fast, Memory Efficient, and Long Context Finetuning and Inference},
  author={Benjamin Warner and Antoine Chaffin and Benjamin Clavié and Orion
          Weller and Oskar Hallström and Said Taghadouini and Alexis Gallagher
          and Raja Biswas and Faisal Ladhak and Tom Aarsen and Nathan Cooper
          and Griffin Adams and Jeremy Howard and Iacopo Poli},
  year={2024},
  eprint={2412.13663},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2412.13663}
}
```

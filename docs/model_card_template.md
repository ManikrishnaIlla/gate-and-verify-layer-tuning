---
license: apache-2.0
base_model: $base_model
datasets:
- nyu-mll/glue
language: en
tags:
- text-classification
- bert
- glue
- selective-fine-tuning
metrics:
- $metric_name
---

# $title

`$base_model` fine-tuned on GLUE **$dataset** with **$method_text**, produced for the capstone project
"Assessing the Reliability of Layer Importance Estimates for Selective Fine-Tuning" (RIT).

## Result (one run, one seed)

| | |
|---|---|
| Dataset | GLUE $dataset (official validation split, scored once) |
| $metric_name | **$final_metric** |
| F1 (positive class) | $final_f1 |
| Seed | $seed |
| Layers trained | $layers_text |
| Fell back to full fine-tuning | $fallback |
| Code version | $code_version |

The seed was fixed before training, not picked after seeing scores. This is one run: with so few seeds, small
differences to full fine-tuning are not evidence of a difference.

## How it was trained

Gate-and-Verify Layer Tuning warms up with all layers trainable while tracking each layer's share of the gradient
norm, waits until the Top-8 set is stable (the gate), checks short probes of Top-8, middle-8 and full fine-tuning
on a held-out slice of the training data (verify), then trains only the chosen layers (the embeddings stay
trainable). Training: lr 2e-5, 3 epochs, effective batch 32, max length 128, fp16 autocast.

## Limitations

- Three GLUE tasks, a handful of seeds, one learning rate; not a general claim about the method.
- On this model the ranking mostly selects the middle block of layers, so a fixed middle block does about as well.
- No saving in peak memory or measured speed-up is claimed.
- Dataset licences differ per GLUE task; check the terms of $dataset before reuse.

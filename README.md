# E-Commerce Product Return Prediction using Deep Learning

## Problem Statement

E-commerce platforms lose margin on every returned order through reverse logistics and restocking costs. This model predicts return likelihood before delivery confirmation, enabling targeted interventions like better product descriptions or size guidance prompts. We compare three deep learning architectures — DNN, TabNet, and a text+tabular fusion model — on the Olist Brazilian E-Commerce dataset.

## Why This Matters

Product returns cost the global e-commerce industry over $800B annually. Most return prediction happens *after* delivery, when reverse logistics costs are already locked in. Pre-shipment prediction using order-level signals (price, freight, category, delivery estimate, geography) enables proactive intervention — better packaging, adjusted delivery windows, or seller coaching — before the cost is incurred.

## Dataset

**Olist Brazilian E-Commerce Public Dataset**  
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

Place CSVs in `./data/`. If absent, the notebook generates 100k synthetic rows with identical schema.

## Techniques Used

| Model | Architecture | Key Differentiator |
|-------|-------------|-------------------|
| **Baseline DNN** | 3-layer MLP [256→128→64], BatchNorm, Dropout | Fixed-weight baseline |
| **TabNet** | Multi-step attention with sparse feature selection | Interpretable feature importances |
| **Text Fusion DNN** | Category embedding (16-d) + tabular features → DNN head | Learns inter-category similarity |

**Label:** `will_return = 1` if `review_score ≤ 2` AND `order_status == 'delivered'`  
**Imbalance:** Weighted BCEWithLogitsLoss (`pos_weight` computed from class ratio)

## Results Summary

| Model  | Accuracy | AUC | F1-Score |
|--------|----------|-----|----------|
| DNN    | 0.7907   | 0.6889 | 0.3753 |
| TabNet | 0.7874   | 0.6872 | 0.3745 |
| Fusion | 0.7538   | 0.6998 | 0.3723 |

## How to Run

```bash
pip install torch pytorch-tabnet scikit-learn matplotlib seaborn pandas numpy
jupyter notebook return_prediction.ipynb
```

Requires Python 3.8+. Runs end-to-end on Google Colab (GPU optional).

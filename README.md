# Workflow-CI — Sports Car Price Prediction

Repository ini berisi MLflow Project dan GitHub Actions CI untuk re-training model otomatis.

---

## Struktur Folder

```
Workflow-CI/
├── .github/
│   └── workflows/
│       └── ci.yml                      ← GitHub Actions CI
├── MLProject/
│   ├── modelling.py                    ← Script training
│   ├── MLProject                       ← Definisi MLflow Project
│   ├── conda.yaml                      ← Environment dependencies
│   └── dataset_preprocessing.csv      ← Dataset siap latih
└── README.md
```

---

## Cara Trigger CI

### Otomatis
Push perubahan ke branch `main` pada file dalam folder `MLProject/`.

### Manual
GitHub → Actions → **CI - MLflow Training Pipeline** → **Run workflow**

---

## Parameter Model

| Parameter | Default | Deskripsi |
|-----------|---------|-----------|
| n_estimators | 200 | Jumlah pohon |
| max_depth | 10 | Kedalaman maksimal pohon |
| min_samples_split | 2 | Min sampel untuk split |

---

## Artefak yang Dihasilkan

- `feature_importance.png` — Plot importance setiap fitur
- `actual_vs_predicted.png` — Plot prediksi vs aktual
- `metric_info.json` — Ringkasan semua metrik
- MLflow model (tersimpan di mlruns/)

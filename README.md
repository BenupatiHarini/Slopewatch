# SlopeWatch: AI-Based Landslide Detection, Prediction, Severity Assessment & Risk Mapping

A website where the user uploads a slope photo and receives four outputs: **detection, severity, prediction, risk map**, plus a **chatbot** that explains the result.

## 1. Architecture

```
Browser (index.html: HTML + CSS + JS + Leaflet)
   │  POST /api/analyze (image, optional rainfall, slope, lat/lon)
   │  POST /api/chat    (question + last result)
   ▼
FastAPI backend (app.py)
   ├─ Segmentation: U-Net (ResNet34) → landslide mask      [train.py]
   │     fallback: colour/texture heuristic if no weights
   ├─ Feature extraction: affected area %, vegetation %, crack density, region count
   ├─ Severity: weighted score → Low / Moderate / High / Critical
   ├─ Prediction: logistic model on image features + rainfall + slope
   ├─ Risk map: 8x8 grid heatmap + GeoJSON grid for Leaflet map
   ├─ SQLite (reports.db): stores each report for the map history
   └─ Chatbot: rule-based intent matching using the last result as context
```

## 2. Run it (5 minutes)

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```
Open **http://localhost:8000**. The backend serves the website too.

Without trained weights the app uses the heuristic engine, so the demo works immediately. For your final report, train the real model (below).

## 3. Train the real model (needed for a strong project)

1. Download a labelled dataset:
   - **Bijie Landslide Dataset** (770 landslide images with masks, Bijie, China)
   - **Landslide4Sense** (multi-band satellite patches with masks)
   - Search "landslide segmentation dataset" on Kaggle / Roboflow Universe for photo datasets
2. Arrange files as `data/images/*.png` and `data/masks/*.png` (same filenames, white = landslide).
3. Train (a free Google Colab GPU is enough; use a few hundred images, 30 epochs):
   ```bash
   python train.py --data data --epochs 30
   ```
4. This creates `weights/unet.pth`. Restart the server and it switches to **U-Net (trained)** automatically.
5. Put the printed **validation IoU** in your report. Also report precision, recall and F1, and show a few good and bad predictions.

## 4. How each output works (explain this in your viva)

| Output | Method | Output meaning |
|---|---|---|
| Detection | U-Net segmentation, mask area ≥ 3% of image | Is there a landslide, where, how much |
| Severity | Score = 1.4×area% + 60×crack density + region count + vegetation loss | Low <25, Moderate <50, High <75, Critical ≥75 |
| Prediction | Logistic function of area, bare soil, cracks, rainfall, slope | Likelihood of (re)activation |
| Risk map | Per-cell risk = 0.6×mask + 0.25×bare soil + 0.15×edges; blended heatmap and GeoJSON | Where within the scene and on the map risk is highest |

**Be honest about limits in your report.** A single photo cannot truly forecast the future. The prediction here is an image-based susceptibility estimate improved by rainfall and slope inputs. The weights in `app.py` are expert-set starting values. To make it a real learned predictor, collect labelled samples (features + whether a slide occurred) and fit a model with scikit-learn (Random Forest / XGBoost) in place of the logistic formula.

## 5. Improvements to reach top marks

- Replace the logistic prediction with a Random Forest trained on rainfall, slope, soil, NDVI and past events (dataset: NASA Global Landslide Catalog).
- Fetch live rainfall automatically from the Open-Meteo API using the latitude and longitude.
- Fetch elevation and slope from a DEM (SRTM / Open-Elevation API).
- Add an LLM to the chatbot (call the Anthropic API from `/api/chat`, passing the analysis JSON as context).
- Add user login and PDF report download.
- Deploy: backend on Render / Railway, frontend served by the same app.
- App version later: keep the same API and build a React Native / Flutter client against `/api/analyze`.

## 6. Suggested report chapters

1. Introduction and problem statement  2. Literature survey  3. System design (architecture above, DFD, UML)  4. Dataset and preprocessing  5. Model training and evaluation  6. Implementation  7. Results and screenshots  8. Limitations and future work  9. References

## 7. Folder structure

```
SlopeWatch/
├─ app.py  index.html  train.py  requirements.txt  README.md
├─ data/     you add: images/ and masks/
└─ weights/  created by train.py
```

# PlantScan: plant disease recognition web app

Web app for "Multi-Scale RNN-Transformer Hybrid Model for Fine-Grained Plant Disease Recognition in the Wild" (Team B5).
Upload a leaf photo and get the crop, disease, confidence, and suggested next steps.

- `app/app.py`: Flask server (`/` page, `POST /predict`, `/health`)
- `app/static/`: the website (HTML, CSS, JS)
- `app/model/`: ONNX model, class list and `model_info.json`
- `app/advice.json`: description and next steps per disease
- `render.yaml`: Render blueprint (Python web service, root directory `app`)

## Interim model (important)

The paper's Multi-Scale RNN-Transformer model has not been trained yet, so the app runs an interim
MobileNetV2 trained on PlantVillage (38 classes) from
[Techyyashh/krishimitra-model](https://huggingface.co/Techyyashh/krishimitra-model)
(an ONNX export of [neghani/plantvillage-mobilenetv2](https://huggingface.co/neghani/plantvillage-mobilenetv2), Apache-2.0).
Its model card reports about 99% on the PlantVillage test split but only about 16% on a small real-field set,
so expect poor results on field photos. The site states this in every result.

### Swapping in the paper's model
1. Train it in PyTorch on PlantVillage or your field data, then export to ONNX with input `1x3x224x224`
   (normalised with mean 0.5, std 0.5) and one logit per class.
2. Replace `app/model/krishimitra.onnx` (or add a new file and edit `file` in `model_info.json`).
3. Update `app/model/classes.json` if the classes change, and update `name` and `note` in `model_info.json`.

## Run locally

```
cd app
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000 (on Windows, `gunicorn` doesn't run, but `python app.py` does).

## Publish (new GitHub and Render accounts)

1. On GitHub, create a new empty repository.
2. In this folder:
   ```
   git init
   git add .
   git commit -m "Add PlantScan web app"
   git branch -M main
   git remote add origin https://github.com/<new-account>/<repo>.git
   git push -u origin main
   ```
3. On Render: New > Blueprint, connect the repo (it reads `render.yaml`).
   Or New > Web Service with root directory `app`, build `pip install -r requirements.txt`,
   start `gunicorn app:app --workers 1 --threads 2 --timeout 120 --bind 0.0.0.0:$PORT`.
4. The free plan sleeps when idle, so the first request after a pause can take about a minute.

# Regret Radar

Will a Sri Lankan attraction disappoint you? Regret Radar answers twice:

- **Before the trip**, from the place, month, home country and the place's past record.
- **After the trip**, from the words of a review, showing which sentences pushed the answer.

**Live app:** https://huggingface.co/spaces/nipuna02/regret-radar

**Demo video:** [4 minutes 32 seconds](demo/regret_radar_demo.mp4)

"Disappointed" means 3 stars or fewer out of 5.

## Results

Tested once on 1,964 reviews from 2020 to 2023, after every choice was fixed ([notes](notes/02_model_choice.md)). 17.9% of them were disappointed.

| Screen | Model | Average precision | Precision | Recall | F1 |
|---|---|---|---|---|---|
| After | Logistic Regression (baseline) | 0.831 | 0.705 | 0.761 | 0.732 |
| After | **Stacked ensemble with DistilBERT** | **0.874** | 0.798 | 0.776 | 0.787 |
| Before | Logistic Regression (baseline) | **0.383** | 0.336 | 0.565 | 0.421 |
| Before | LightGBM (used in the app) | 0.340 | 0.310 | 0.611 | 0.411 |

The review reader clearly beats its baseline. The before-trip model does not: LightGBM was ahead in development but lost to Logistic Regression on the test. Most disappointment cannot be seen coming from the place, month and country alone.

## Notebook

[Regret_Radar.ipynb](Regret_Radar.ipynb) shows the whole project in one place with its results: cleaning, features, tuning, model comparison and the final test. It takes about 4 minutes on a laptop once the DistilBERT numbers are saved.

## Run

    pip install -r requirements.txt
    python src/get_data.py          # download the reviews
    python src/clean.py             # clean them and write the log
    python src/baselines.py         # first baselines
    python src/embed.py             # DistilBERT numbers for each review
    python src/tune.py              # search for settings, 2016 to 2018
    python src/evaluate.py valid    # compare models on 2019
    python src/evaluate.py test     # final test, 2020 to 2023
    python src/figures.py           # charts
    python src/radar.py             # build the app's models
    python src/export_web.py onnx   # browser version: DistilBERT as an 8-bit file (needs onnx and onnxruntime)
    python src/export_web.py        # browser version: page and model numbers
    python src/export_web.py checks && node tests/check_web.mjs   # browser answers match Python
    python -m pytest tests
    uvicorn app.main:app --port 7860

Tested with Python 3.9.

## Two ways to run the app

- `app/` is a FastAPI server that runs the Python models. The `Dockerfile` packs it for any container host.
- `web/` is the live version. The same models run inside the visitor's browser, so review text is never sent anywhere. On 150 reviews its answers match Python to 6 decimal places when given the same DistilBERT numbers. The smaller 8-bit DistilBERT it downloads changed the chance by 1 point on average and the final answer on 4 of those 150 (`tests/check_browser.html`).

## Limits

People who write reviews are not all visitors, the text is English only, and there are few reviews after 2020. Treat the answer as a hint, not a verdict on a place.

## Credits

- Sewwandi, T. (2023). Tourism and Travel Reviews: Sri Lankan Destinations (Version 1). Mendeley Data. https://doi.org/10.17632/2nbvx5m4hs.1 (CC BY 4.0)
- UOM-CSE-E23. Sri Lankan Tourism Review Sentiment-Rating Incongruence Dataset. https://doi.org/10.57967/hf/9407 (CC BY 4.0)
- DistilBERT fine-tuned on SST-2: https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
- scikit-learn, LightGBM, CatBoost, Transformers, PyTorch, FastAPI

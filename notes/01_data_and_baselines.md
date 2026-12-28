# Step 1: data and baselines


## The question

How much of a bad visit can be predicted before the trip, and how much only shows up in the review?

**Target:** `disappointed` is 1 when the rating is 3 stars or fewer. That is 20.5% of reviews. Counting 3 stars as disappointed is a choice.

## Cleaning

The exact counts are in `reports/cleaning_log.csv`.

| Step | Rows | Why |
|---|---|---|
| Repair broken characters | 1,998 | Text was saved with the wrong encoding |
| Tidy spacing | 8,176 | Extra spaces and line breaks |
| Remove impossible dates | 12 removed | Published before the trip |
| Remove repeated text | 16 removed | A copy could land in both training and test data |
| Correct districts | 884 | Four places had the wrong district (list in `src/clean.py`). |

16,156 reviews became 16,128.

## Columns left out

| Column | Problem |
|---|---|
| `Rating`, `Rating_Class` | They are the answer |
| `Sentiment` | Another model wrote it after reading the review |
| `Helpful_Votes`, `Review_Delay_Days` | Only known after the review |
| `User_Contributions` | Appears to be a total from when the data was collected, not from review time |

## Why the split follows time

A random split would let the model learn from reviews written after the ones it is tested on. In real use you never have those.

| Part | Published | Reviews | Used for |
|---|---|---|---|
| fit | up to 2017 | 6,383 | Learning while choosing settings |
| tune | 2018 | 3,757 | Choosing settings and the cut-off |
| valid | 2019 | 4,024 | Comparing models |
| test | 2020 to 2023 | 1,964 | Locked until the final model is chosen |

The first data check looked at yearly averages for all years, including the test years. No model has been scored on the test part. It covers COVID, so results there may differ.

## The past record feature

`past_rate` is how often earlier visitors to a place were disappointed. It only counts reviews from earlier months. Places with few reviews are pulled towards the overall average, so one bad review does not make a place look terrible.

Two tests check this: one recounts it by hand, and one flips all later answers and confirms the feature does not change.

## Baseline results on 2019 reviews

| Screen | Model | Average precision | ROC-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| Both | Always guess happy | 0.183 | 0.500 | 0 | 0 | 0 | 0.817 |
| Before | Place's past record only | 0.354 | 0.710 | 0.323 | 0.609 | 0.422 | 0.695 |
| Before | Logistic Regression | 0.358 | 0.708 | 0.311 | 0.605 | 0.411 | 0.683 |
| Before | Decision Tree | 0.328 | 0.696 | 0.306 | 0.633 | 0.412 | 0.670 |
| After | Logistic Regression | 0.754 | 0.912 | 0.636 | 0.723 | 0.677 | 0.874 |
| After | Decision Tree | 0.426 | 0.736 | 0.365 | 0.569 | 0.445 | 0.740 |

- **Precision:** of the visits we warned about, how many really were disappointing.
- **Recall:** of the disappointing visits, how many we warned about.
- **F1:** one score that balances the two.
- **Average precision:** ranking quality over all cut-offs. Random guessing scores 0.183 here.

## What this shows

1. **Accuracy misleads.** Guessing "happy" every time gets 81.7% and finds nobody who was disappointed.
2. **Before the trip, the place matters most.** Adding month and country barely improves on the place's past record (0.358 against 0.354, and the ranges overlap).
3. **The review text says much more.** 0.754 against 0.358.
4. **Complaint words make sense.** "not worth", "dirty", "overpriced" and "money" point to disappointment.

## What the main models must beat

- Before the trip: average precision 0.358
- After the trip: average precision 0.754

If CatBoost cannot clearly beat the first number, that is a real finding: month and country add little.

## Questions to practise

1. Why not use accuracy?
2. Why split by date instead of randomly?
3. What is data leakage, and which columns would have caused it?
4. Why is the cut-off chosen on 2018 and not on 2019?
5. Why does a Decision Tree do worse than Logistic Regression on text?

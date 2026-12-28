# Model choice, written before opening the 2020-2023 test

Date: 28 December 2026. Evidence: tuning folds 2016-2018 and the 2019 comparison only.

- **After the trip: stacked ensemble** (words, word pieces, LightGBM, DistilBERT, before-trip risk).
  2019 average precision 0.824 against 0.754 for Logistic Regression; gain 0.069 (95% range 0.053 to 0.087).
- **Before the trip: LightGBM.** Best mean on the folds (0.360) and on 2019 (0.369), but the 95% range of its
  gain over simpler models includes zero. The stacked ensemble (0.360) did not help here, so the simpler model is used.
- Cut-offs come from forward-in-time predictions on the training years (highest F1), never from the test.
- The test is run once. Whatever it shows is reported, and nothing is changed afterwards.

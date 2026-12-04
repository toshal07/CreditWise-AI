# CreditWise AI — viva preparation

**What is predicted?** Binary TARGET=1 indicates recorded payment difficulties in Home Credit's historical application dataset. It is not an official credit score or loan approval.

**Why not use accuracy alone?** A majority-class predictor can achieve high accuracy while missing nearly all difficulties. Average precision/PR–AUC, recall, precision, ROC–AUC and confusion counts expose that trade-off.

**How is leakage avoided?** Applicant duplicates are resolved before splitting. Train/validation/test partitions are stratified and disjoint. Imputation, encoding and scaling are fitted inside each CV pipeline. Test data is excluded from feature/model/threshold selection. Stacking members own their preprocessing for inner CV.

**Why 20 features?** The initial schema is selected from domain meaning and form usability, before inspecting outcomes. It includes financial quantities, household attributes and external scores. This is not evidence-based automated selection. Permutation analysis later shows their measured contribution.

**What is engineered?** Credit/income, annuity/income, goods/credit, age in years and employment years. Zero denominators become missing. The employment sentinel is masked; the training-fitted imputer handles it.

**Why these ensembles?** Random Forest averages diverse bootstrapped trees, AdaBoost emphasizes difficult observations, Gradient Boosting fits sequential residual corrections, Voting averages probabilities and Stacking trains a meta-model on out-of-fold predictions.

**Why does diversity matter?** Members with different error patterns may improve a combined model. Probability correlation, label disagreement and joint error rates are measured on validation rows. Diversity alone does not guarantee better predictive quality.

**How is the winner chosen?** Highest validation average precision. The validation F1-optimal threshold is selected separately. Final test data evaluates the resulting choice once. No winner is claimed until real data is run.

**What does tuning CV mean?** Randomized search optimizes average precision using training-only folds. Re-evaluating the tuned parameters on the same CV partition is not an unbiased nested CV estimate. The untouched test set provides the final estimate.

**Why save a pipeline?** Preprocessing and prediction must match training. Saving a raw classifier without encoders, imputers and derived features risks inconsistent inputs. Reloaded probabilities are checked against the in-memory model.

**Why retain the training-only model?** It matches the pipeline evaluated on the test set. Retraining on train+validation after testing changes the model, so the reported test values would no longer strictly describe the deployed artifact.

**What is a false negative?** Actual payment difficulty predicted as no difficulty. A false positive predicts difficulty for someone without recorded difficulty. Which matters more requires an explicit cost policy; maximizing F1 is an academic heuristic.

**Can importance establish causes?** No. Correlations, missingness and proxies can influence a model. Permutation importance measures a score change under feature shuffling; correlated inputs can dilute or distort it.

**What does the interface store?** Prediction ID, timestamp, probability, label, risk band, threshold, model version and general explanation. Applicant input records are not persisted. Browser storage is not encrypted and can be cleared from the history page.

**What happens if the model is missing?** The API runs and `/health` reports `model_loaded=false`. Prediction requests return 503 with setup instructions. The UI displays setup states and disables final submission until the model is loaded.

**What remains before real use?** Real-data experiments, faculty approval, subgroup audits, calibration, external validation, privacy review, authentication/rate limiting, model monitoring and secure artifact management. Do not use this prototype to approve or reject loans.

**Demonstration sequence:** show validated data → run notebook → compare saved experiments → inspect explanations/errors → show pipeline reload check → start API → enter applicant details → verify real probability and version → show history → test invalid input. If data is absent, demonstrate setup/error handling and state the limitation explicitly.

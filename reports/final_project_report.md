# CreditWise AI — technical report

CSE305 · Machine Learning Fundamentals · CA4

**Evidence status:** Real-data experiments have not been executed because application_train.csv is absent. No performance values, fitted production model or empirical conclusions are claimed.

## 1. Project Title

Intelligent Loan Default Prediction and Credit Risk Assessment System.

## 2. Abstract

CreditWise AI connects a reproducible binary-classification experiment with a FastAPI inference service and an animated React research interface. Historical application data is used to estimate recorded payment difficulties. The design emphasizes minority-class evaluation, consistent preprocessing, model comparison and honest reporting.

## 3. Problem Statement

Researchers need to understand which historical application patterns are associated with repayment difficulties. The system estimates TARGET=1; it does not decide whether credit should be granted.

## 4. Objectives

Validate real data; compare multiple algorithms and ensembles; measure generalization; explain model behavior; export the complete pipeline; serve actual probabilities; provide an accessible research interface.

## 5. Domain and Real-World Context

Credit risk is consequential. The intended users are students and researchers. Any future institutional use would require lawful data access, independent validation, calibrated probabilities, fairness assessment and human oversight.

## 6. Dataset Source and Description

Source: [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data), primary file application_train.csv. Dataset dimensions are read by validation, never assumed as experimental output. Optional subsets are stratified with seed 42.

## 7. Feature Description

Twenty raw inputs cover income, credit, annuity, goods value, negative-day age/employment/registration durations, household counts, regional rating, three external scores, education, income category, occupation, family status, housing and ownership. Identifiers and TARGET are excluded from predictors.

## 8. Data Quality Analysis

Validation checks columns, labels, applicant IDs, duplicate conflicts and non-positive amounts. Exact repeated applicants are deduplicated before splitting. Missingness remains visible. Positive employment sentinels become missing inside the shared transformer.

## 9. EDA

Training-only plots include target counts, income/credit/annuity/age/employment distributions, education-target counts, correlations, missingness, income outliers and observed difficulties by credit/income band. Distribution differences indicate associations, not causes. Outliers are inspected rather than automatically deleted.

## 10. Preprocessing

SimpleImputer, StandardScaler, OneHotEncoder(handle_unknown="ignore") and ColumnTransformer are composed in a Pipeline. Median imputation and scaling fit only on each training partition. All-missing numerical columns are preserved.

## 11. Feature Engineering

Credit/income, annuity/income and goods/credit ratios describe relative financial exposure. Age and employment years convert negative day counts. Zero denominators become missing; imputation is training-fitted.

## 12. Feature Selection

The 20-input form schema is selected a priori by domain meaning and usability. It is not presented as automatic outcome-driven feature selection. Training correlations and validation permutation importance support later review.

## 13. Machine Learning Models

Dummy baseline; Logistic Regression; Decision Tree; KNN; SVM; Random Forest; AdaBoost; Gradient Boosting; Voting; Stacking. XGBoost is optional. KNN is sensitive to feature scale, trees capture nonlinearities, linear models aid simplicity, and kernels/ensembles add computational cost.

## 14. Model Comparison

Compare validation accuracy, precision, recall, F1, ROC–AUC and average precision. Default comparison threshold is 0.5. The final model is selected by validation average precision because minority-class ranking matters.

## 15. Cross-Validation

Five stratified folds estimate training performance variation. Each fold refits preprocessing. Mean and standard deviation are exported. Post-tuning CV is descriptive and does not replace the untouched final test.

## 16. Hyperparameter Tuning

Training-only RandomizedSearchCV optimizes average precision for Random Forest and Gradient Boosting. Six seeded candidates explore depth, leaves/features, learning rate and estimator count. No test rows influence the search.

## 17. Ensemble Learning

Random Forest, AdaBoost, Gradient Boosting, soft Voting and Stacking constitute five distinct approaches. Stacking members each own their preprocessing to avoid leakage in inner folds. Ensembles must demonstrate improvement in observed validation evidence.

## 18. Model Diversity

Validation probability correlation, label disagreement and simultaneous error overlap reveal whether members make different mistakes. Diversity is not a guarantee of accuracy; compare ensemble scores with their members.

## 19. Explainability

Permutation importance measures validation ROC–AUC loss under shuffling; Random Forest impurity importance provides a second view. Optional Kernel SHAP produces an approximate summary. The UI reports global importance and does not claim individual causal explanations.

## 20. Error Analysis

Analyze test false positives and false negatives at the validation-selected threshold. Save aggregate outcome counts and mean income/credit. Inspect high-confidence errors, class imbalance and missing-score patterns before drawing conclusions.

## 21. Final Model Selection

Highest validation average precision selects the winner. Validation F1 chooses a threshold. This academic policy does not represent institution-specific costs. Generalization, interpretability and resource costs should be discussed alongside the score.

## 22. Model Persistence

Save the fitted training-only winner to models/model_pipeline.joblib with schema, version and threshold metadata. Reload and compare probabilities numerically. No final refit is performed after the test, so the saved pipeline matches the evaluated model.

## 23. Backend API Architecture

FastAPI loads the trusted artifact once at startup; Pydantic validates 20 input fields. Missing models return 503. /health, /model-info, /metrics, /dataset, /predict and /batch-predict support the UI. CORS allows configured frontend origins.

![Architecture](architecture.png)

## 24. Frontend Implementation

React, TypeScript, Vite, Tailwind, Lucide, Recharts, Axios and Motion implement seven screens. The interface uses an emerald/navy palette, orbital graphics, page transitions, three-step forms and responsive layouts. Animations respect reduced-motion settings.

## 25. Frontend–Backend Integration

Axios sends applicant data to FastAPI. The API invokes saved predict_proba, returning risk probability, version and threshold. Browser history stores result summaries only. Training and backend errors are visible. Engineering tests use clearly synthetic fixtures and do not constitute real-data validation.

## 26. Deployment

Vercel frontend and Render API configuration are included. A real live deployment and deployed real prediction have not been verified. Supply the trusted artifact and exact frontend origin before deploying. Secrets and raw data are excluded from source control.

## 27. Results and Interpretation

Real-data experiments have not been executed because application_train.csv is absent. No performance values, fitted production model or empirical conclusions are claimed.

## 28. Limitations

Real-data experiments are blocked until data is supplied. Other limitations include a priori feature selection, sampled experiment cost/coverage trade-offs, uncalibrated probabilities, optional SHAP execution and no external temporal validation.

## 29. Ethical and Fairness Considerations

Historical patterns may encode demographic bias and proxies. No fairness claim is made without subgroup evaluation. Risk bands are illustrative (<20%, 20–50%, ≥50%); the classifier threshold is separately validation-selected. Never use this academic prototype for automatic lending decisions.

## 30. Future Improvements

Add calibrated probabilities, subgroup audits, temporal/external evaluation, leakage-safe historical table aggregation, authentication, rate limiting, secure model distribution and drift monitoring.

## 31. Conclusion

The implementation provides the workflow and UI needed for reproducible research. Academic completion depends on real-data execution, a reviewed report with empirical interpretations, project approval and a working demonstration. Do not equate passing software tests with validated financial performance.

## 32. References

[Home Credit dataset](https://www.kaggle.com/competitions/home-credit-default-risk/data) · [scikit-learn documentation](https://scikit-learn.org/stable/) · [FastAPI documentation](https://fastapi.tiangolo.com/) · [React documentation](https://react.dev/) · supplied CSE305 CA4 instructions.

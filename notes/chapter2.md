# End-to-End Machine Learning Notes

---

# 1. Data Snooping

> **Rule:** The test set must remain completely unseen until the very end of the project.

If the test set is used for:

- Model selection
- Hyperparameter tuning
- Feature engineering decisions
- Any preprocessing decisions

then **data snooping bias** occurs.

## Consequences

- Overly optimistic evaluation
- Unrealistic performance estimates
- Poor generalization to unseen data

---

# 2. Stable Train/Test Split

## Problem with Random Splitting

Random splitting produces a different train/test split every time the program runs.

Over multiple runs:

- the developer may eventually inspect almost every sample,
- previous test instances may become part of training,
- evaluation becomes biased.

This is another form of **data leakage**.

---

## Solution 1 — Save the Test Set

1. Create the test set once.
2. Save it to disk.
3. Always reuse the same test set.

### Limitation

Does not handle new data added later.

---

## Solution 2 — Set a Random Seed

```python
np.random.seed(42)
```

Advantages:

- Reproducible splits
- Simple

### Limitation

If new instances are added, the shuffled order changes, producing a different split.

---

## Best Solution — Hash-Based Splitting

Each instance must have a unique immutable identifier.

Algorithm:

1. Compute a hash from the ID.
2. If the hash belongs to the lowest 20%:

```
→ Test Set
```

Otherwise:

```
→ Training Set
```

---

## Advantages

- Stable train/test split
- Old instances never change sets
- Only new instances are assigned
- Prevents data leakage

---

# 3. Creating Stable IDs

## Case 1 — Dataset Has No ID

Example:

```python
housing_with_id = housing.reset_index()

train_set, test_set = split_train_test_by_id(
    housing_with_id,
    test_ratio=0.2,
    id_column="index"
)
```

### What `reset_index()` Does

Creates a new column called `index`.

### Safe Only If

- New rows are appended
- Existing rows are never deleted
- Existing rows never move

---

## Case 2 — Build Your Own ID

Example:

```python
housing_with_id["id"] = (
    housing["longitude"] * 1000
    + housing["latitude"]
)

train_set, test_set = split_train_test_by_id(
    housing_with_id,
    0.2,
    "id"
)
```

### Why Longitude and Latitude?

- Rarely change
- Identify districts
- Stable over time

---

# 4. `train_test_split()`

Scikit-Learn provides a built-in function:

```python
from sklearn.model_selection import train_test_split

train_set, test_set = train_test_split(
    housing,
    test_size=0.2,
    random_state=42
)
```

Multiple datasets can be split simultaneously:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

---

# 5. Sampling Bias

## Definition

Sampling bias occurs when the selected sample has a different distribution from the original dataset.

---

## Solution — Stratified Sampling

Instead of random sampling:

1. Divide data into strata.
2. Sample proportionally from each stratum.

### Benefit

The train and test sets preserve the original data distribution.

---

# 6. Custom Transformers

When Scikit-Learn's built-in transformers are insufficient, create your own transformer.

A custom transformer should implement:

- `fit()`
- `transform()`

Example:

```python
class MyTransformer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        ...
```

## Why inherit from these classes?

### `TransformerMixin`

Provides:

- `fit_transform()`

### `BaseEstimator`

Provides:

- `get_params()`
- `set_params()`

which makes the transformer compatible with:

- Pipelines
- GridSearchCV
- RandomizedSearchCV

---

# 7. Transformation Pipelines

A Pipeline chains multiple preprocessing steps into a single workflow.

Example:

```
Imputation
      ↓
Feature Engineering
      ↓
Scaling
      ↓
Model
```

Calling:

```python
pipeline.fit_transform(X)
```

automatically executes each transformation in order.

## Advantages

- Cleaner code
- Reusable preprocessing
- Reduces preprocessing mistakes
- Easy deployment

---

# 8. GridSearchCV

GridSearchCV automatically searches for the best hyperparameters.

Workflow:

1. Define a parameter grid.
2. Try every combination.
3. Perform cross-validation.
4. Compare scores.
5. Retrain using the best parameters.

Useful attributes:

```python
grid.best_params_
```

```python
grid.best_estimator_
```

---

## Connection with Custom Transformers

Custom transformer parameters can also become hyperparameters.

Example:

Instead of tuning only:

- Number of trees
- Maximum depth

GridSearchCV can also tune:

- Feature engineering options
- Data preprocessing choices

This allows optimization of the **entire machine learning pipeline**, not just the model.

---

# 9. RandomizedSearchCV

RandomizedSearchCV is an alternative to GridSearchCV for large search spaces.

Instead of evaluating every combination, it randomly samples a fixed number.

Key parameter:

```python
n_iter
```

## Advantages

- Much faster
- Explores more diverse values
- Scales well to many hyperparameters
- Often finds near-optimal solutions with much less computation

---

# Key Takeaways

- Never use the test set during development.
- Prefer stable train/test splits.
- Use stratified sampling when class distributions matter.
- Build preprocessing with Pipelines.
- Create custom transformers when necessary.
- Use GridSearchCV for exhaustive tuning.
- Use RandomizedSearchCV when the search space is large.
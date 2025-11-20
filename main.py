from src.labeling import add_is_aduan
from src.preprocessing import load_and_clean
from src.vector import vectorize
from src.train_models import split_data, train_all_models
from src.evaluate import evaluate
from src.train_models import split_data, oversample_data, train_all_models

# STEP 1: labeling
add_is_aduan()

# STEP 2: load dataset
df, texts, labels = load_and_clean()

# STEP 3: TF-IDF
X = vectorize(texts)

# STEP 4: split
X_train, X_test, y_train, y_test = split_data(X, labels)

# STEP 5
X_train, y_train = oversample_data(X_train, y_train)

# STEP 7: train
models = train_all_models(X_train, y_train)

# STEP 8: evaluasi
evaluate(models, X_test, y_test)

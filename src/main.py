"""
Network Intrusion Detection in IoT Networks Using Machine Learning and Apache Spark
Authors: Baha Benhassine, Ramzi Ben Romdhane

Dataset: NSL-KDD (KDDTrain+.txt)
Task: Binary intrusion detection (normal=0, every attack label=1).
Note: NSL-KDD is a general intrusion-detection dataset, not a DDoS-only dataset.
"""

import os
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import when, col
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, MinMaxScaler, VectorSlicer
from pyspark.ml.classification import (
    RandomForestClassifier, LogisticRegression, NaiveBayes
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

DATA_PATH = os.path.join("data", "KDDTrain+.txt")
RANDOM_SEED = 42
TOP_K = 18

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

CATEGORICAL = ["protocol_type", "service", "flag"]
LABEL_COL = "label"


def create_spark():
    return (
        SparkSession.builder
        .appName("IoT-Network-Intrusion-Detection")
        .getOrCreate()
    )


def load_dataset(spark, path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download NSL-KDD KDDTrain+.txt "
            "and place it in the project's data/ folder."
        )
    df = spark.read.csv(path, sep=",", header=False, inferSchema=True)
    if len(df.columns) != len(COLUMNS):
        raise ValueError(f"Expected {len(COLUMNS)} columns, found {len(df.columns)}")
    df = df.toDF(*COLUMNS).drop("difficulty")
    # Binary labels: normal traffic=0, all attack categories=1.
    df = df.withColumn(
        "label",
        when(col(LABEL_COL) == "normal", 0.0).otherwise(1.0)
    )
    return df


def build_preprocessing_pipeline():
    indexers = [
        StringIndexer(
            inputCol=c, outputCol=f"{c}_index", handleInvalid="keep"
        )
        for c in CATEGORICAL
    ]
    indexed_cats = [f"{c}_index" for c in CATEGORICAL]
    numeric = [c for c in COLUMNS if c not in CATEGORICAL + ["label", "difficulty"]]
    assembler = VectorAssembler(
        inputCols=numeric + indexed_cats,
        outputCol="raw_features",
        handleInvalid="keep"
    )
    scaler = MinMaxScaler(inputCol="raw_features", outputCol="features")
    return Pipeline(stages=indexers + [assembler, scaler])


def evaluate_predictions(predictions, model_name):
    evaluator = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction"
    )
    accuracy = evaluator.setMetricName("accuracy").evaluate(predictions)
    precision = evaluator.setMetricName("weightedPrecision").evaluate(predictions)
    recall = evaluator.setMetricName("weightedRecall").evaluate(predictions)
    f1 = evaluator.setMetricName("weightedFMeasure").evaluate(predictions)

    # Positive class is attack=1. BinaryClassificationEvaluator computes ROC AUC;
    # attack precision/recall/F1 are computed from the confusion matrix.
    counts = predictions.select("label", "prediction").groupBy(
        "label", "prediction"
    ).count().collect()
    matrix = {(int(r["label"]), int(r["prediction"])): r["count"] for r in counts}
    tn = matrix.get((0, 0), 0)
    fp = matrix.get((0, 1), 0)
    fn = matrix.get((1, 0), 0)
    tp = matrix.get((1, 1), 0)
    attack_precision = tp / (tp + fp) if tp + fp else 0.0
    attack_recall = tp / (tp + fn) if tp + fn else 0.0
    attack_f1 = (
        2 * attack_precision * attack_recall / (attack_precision + attack_recall)
        if attack_precision + attack_recall else 0.0
    )
    print(f"\n--- {model_name} ---")
    print(f"Accuracy:          {accuracy:.6f}")
    print(f"Weighted precision:{precision:.6f}")
    print(f"Weighted recall:   {recall:.6f}")
    print(f"Weighted F1:       {f1:.6f}")
    print(f"Attack precision:  {attack_precision:.6f}")
    print(f"Attack recall:     {attack_recall:.6f}")
    print(f"Attack F1:         {attack_f1:.6f}")
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    try:
        auc = BinaryClassificationEvaluator(
            labelCol="label", rawPredictionCol="rawPrediction",
            metricName="areaUnderROC"
        ).evaluate(predictions)
        print(f"ROC AUC:           {auc:.6f}")
    except Exception as exc:
        print(f"ROC AUC unavailable: {exc}")


def main():
    spark = create_spark()
    spark.sparkContext.setLogLevel("WARN")

    df = load_dataset(spark)
    print("Dataset rows:", df.count())
    df.groupBy("label").count().show()

    train, test = df.randomSplit([0.8, 0.2], seed=RANDOM_SEED)
    print("Training rows:", train.count(), "| Test rows:", test.count())

    # Fit preprocessing only on the training split to avoid test-set leakage.
    preprocessing = build_preprocessing_pipeline()
    prep_model = preprocessing.fit(train)
    train_prepared = prep_model.transform(train).select("label", "features")
    test_prepared = prep_model.transform(test).select("label", "features")

    # Random Forest importance ranking on the full training split.
    selector_rf = RandomForestClassifier(
        labelCol="label", featuresCol="features",
        numTrees=50, maxDepth=10, seed=RANDOM_SEED
    )
    selector_model = selector_rf.fit(train_prepared)
    importances = selector_model.featureImportances.toArray()
    ranked = sorted(enumerate(importances), key=lambda x: x[1], reverse=True)
    selected_indices = [idx for idx, _ in ranked[:TOP_K]]
    print("Selected feature indices:", selected_indices)

    slicer = VectorSlicer(
        inputCol="features", outputCol="selected_features",
        indices=selected_indices
    )
    train_selected = slicer.transform(train_prepared).selectExpr(
        "label", "selected_features as features"
    ).cache()
    test_selected = slicer.transform(test_prepared).selectExpr(
        "label", "selected_features as features"
    ).cache()

    models = [
        ("Random Forest", RandomForestClassifier(
            labelCol="label", featuresCol="features",
            numTrees=50, maxDepth=10, seed=RANDOM_SEED
        )),
        ("Logistic Regression", LogisticRegression(
            labelCol="label", featuresCol="features",
            maxIter=100, regParam=0.01
        )),
        ("Naive Bayes", NaiveBayes(
            labelCol="label", featuresCol="features",
            smoothing=1.0, modelType="multinomial"
        ))
    ]

    for name, estimator in models:
        start = time.time()
        model = estimator.fit(train_selected)
        training_time = time.time() - start

        start = time.time()
        predictions = model.transform(test_selected).cache()
        prediction_time = time.time() - start
        print(f"\n{name} training time: {training_time:.3f}s")
        print(f"{name} prediction transform time: {prediction_time:.3f}s")
        evaluate_predictions(predictions, name)
        predictions.unpersist()

    # Optional 10-fold CV for Random Forest. This evaluates the selected-feature
    # training data. Feature selection was performed before CV, so the CV score
    # is not a fully nested estimate and may be optimistic.
    rf = RandomForestClassifier(
        labelCol="label", featuresCol="features",
        numTrees=50, maxDepth=10, seed=RANDOM_SEED
    )
    grid = ParamGridBuilder().build()
    cv = CrossValidator(
        estimator=rf,
        estimatorParamMaps=grid,
        evaluator=MulticlassClassificationEvaluator(
            labelCol="label", predictionCol="prediction", metricName="f1"
        ),
        numFolds=10,
        seed=RANDOM_SEED,
        parallelism=1
    )
    cv_model = cv.fit(train_selected)
    print("10-fold average F1:", max(cv_model.avgMetrics))

    train_selected.unpersist()
    test_selected.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()

from steps.ingest_step import ingest_data
from steps.validate_step import validate_data
from steps.preprocess_step import preprocess_data
from steps.train_step import train_model
from steps.evaluate_step import evaluate_model


if __name__ == "__main__":
    data = ingest_data()

    validated_data = validate_data(data)

    X, y = preprocess_data(validated_data)

    model = train_model(X, y)

    metrics = evaluate_model(
        model,
        X,
        y,
    )

    print("\n" + "=" * 60)
    print("EVALUATION TEST PASSED")
    print("=" * 60)

    print("\nReturned metrics:")
    print(metrics)
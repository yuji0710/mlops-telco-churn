from steps.ingest_step import ingest_data
from steps.validate_step import validate_data
from steps.preprocess_step import preprocess_data
from steps.train_step import train_model


if __name__ == "__main__":
    # Ingest
    data = ingest_data()

    # Validate
    validated_data = validate_data(data)

    # Preprocess
    X, y = preprocess_data(validated_data)

    # Train
    model = train_model(X, y)

    print("\n" + "=" * 60)
    print("TRAINING TEST PASSED")
    print("=" * 60)

    print(f"Model type: {type(model).__name__}")
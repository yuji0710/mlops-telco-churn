from zenml import step


@step
def hello_step() -> str:
    message = "ZenML is working successfully!"
    print(message)
    return message
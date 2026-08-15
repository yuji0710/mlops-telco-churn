from zenml import pipeline

from steps.hello_step import hello_step


@pipeline
def hello_pipeline():
    hello_step()


if __name__ == "__main__":
    hello_pipeline()
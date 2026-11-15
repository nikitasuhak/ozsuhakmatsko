from src.eda import main as analyze
from src.preprocessing import main as prepare
from src.modeling import main as model


if __name__ == '__main__':
    # Inspect data, prepare features and compare clustering models.
    analyze()
    prepare()
    model()

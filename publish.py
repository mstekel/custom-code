"""
Example DSW user script.

Trains a classifier on the full dataset for the current experiment and
publishes it to Pyramid so it can be reused for scoring.

Intended to run inside a Pyramid Data Science Workspace (DSW) code node.
DswClient reads its connection info (session token, command log id,
callback port, flow type, split number) automatically from CLI args /
the DSW launch configuration - no manual wiring required.
"""

import logging
import sys

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from pa.dsw import DswClient

_stdout_handler = logging.StreamHandler(sys.stdout)
_stdout_handler.addFilter(lambda r: r.levelno < logging.WARNING)
_stderr_handler = logging.StreamHandler(sys.stderr)
_stderr_handler.setLevel(logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        _stdout_handler,
        _stderr_handler,
    ]
)
logger = logging.getLogger(__name__)

LOG_FILE_PATH = f"/tmp/dsw_custom_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

def print_and_log(message):
    print(message)
    logger.error(message)
    try:
        with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat()} {message}\n")
    except Exception:
        pass  # never let file logging break the task


def print_data_information(data, message):
    print_and_log(f"************************* {message} *************************")
    print_and_log(f"Len {len(data.train_data)}")
    print_and_log(f"# of features {len(data.train_data.columns)}")
    print_and_log(f"First row: {data.train_data.iloc[0].to_dict()}")




def main():
    client = DswClient()

    # 1. Get data from Pyramid
    data = client.get_data(flow_type="Experiment")
    print_data_information(data, "Default data")
    custom_ds_data = client.get_data(flow_type="Experiment", downsampling=client.get_algorithm_parameters()["custom_ds"])
    print_data_information(custom_ds_data, "with custom data sampling")
    custom_rs_data = client.get_data(flow_type="Experiment", resampling=client.get_algorithm_parameters()["custom_rs"])
    print_data_information(custom_rs_data, "with custom resampling")
    custom_fe_data = client.get_data(flow_type="Experiment", feature_engineering=client.get_algorithm_parameters()["custom_fe"])
    print_data_information(custom_fe_data, "with custom feature engineering")
    custom_fr_data = client.get_data(flow_type="Experiment", feature_reduction=client.get_algorithm_parameters()["custom_fr"])
    print_data_information(custom_fr_data, "with custom feature reduction")
    custom_fh_data = client.get_data(flow_type="Experiment", feature_handling=client.get_algorithm_parameters()["custom_fh"])
    print_data_information(custom_fh_data, "with custom feature handling")

    features = data.train_data.drop(columns=[data.target_column])
    target = data.train_data[data.target_column]

    logger.info(f"[PUBLISH] Target column: {data.target_column}")
    logger.info(f"[PUBLISH] All columns in train_data: {list(data.train_data.columns)}")
    logger.info(f"[PUBLISH] Training features ({len(features.columns)}): {list(features.columns)}")

    model = Pipeline([
        ('enc', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
        ('clf', RandomForestClassifier(random_state=42))
    ])
    model.fit(features, target)

    logger.info(f"[PUBLISH] Pipeline trained successfully")

    client.publish_model(model)
    logger.info(f"[PUBLISH] Model published")


if __name__ == "__main__":
    main()

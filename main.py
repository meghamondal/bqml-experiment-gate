from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from threading import Lock

app = FastAPI()

RUNS = {}
LOCK = Lock()

SAFE_INT_MAX = 9007199254740991

TIMESTAMP_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T"
    r"\d{2}:\d{2}:\d{2}"
    r"(?:\.\d{1,3})?"
    r"(?:Z|[+-]\d{2}:\d{2})$"
)

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def is_safe_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= SAFE_INT_MAX
    )


def is_finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def parse_timestamp(value):
    if not isinstance(value, str):
        return None

    if TIMESTAMP_RE.fullmatch(value) is None:
        return None

    try:
        text = value

        if text.endswith("Z"):
            text = text[:-1] + "+00:00"

        dt = datetime.fromisoformat(text)

        if dt.tzinfo is None:
            return None

        return dt.astimezone(timezone.utc)

    except Exception:
        return None


def utf8_sort(values):
    return sorted(values, key=lambda x: x.encode("utf-8"))


def sorted_codes(codes):
    return sorted(set(codes), key=lambda x: x.encode("utf-8"))


def compact_json(obj):
    return json.dumps(
        obj,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def dataset_digest(train_ids, eval_ids, feature_names):
    payload = {
        "trainRowIds": train_ids,
        "evalRowIds": eval_ids,
        "featureNames": feature_names,
    }

    return hashlib.sha256(
        compact_json(payload).encode("utf-8")
    ).hexdigest()


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(
            obj,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


# ============================================================
# Selection validation
# ============================================================

def validate_selection(data):

    if not isinstance(data, dict):
        return None, ["INVALID_INPUT"]

    if data.get("phase") != "select":
        return None, ["INVALID_INPUT"]

    codes = []

    run_id = data.get("runId")

    if (
        not isinstance(run_id, str)
        or len(run_id) == 0
        or len(run_id) > 128
    ):
        codes.append("INVALID_INPUT")

    forbidden = data.get("forbiddenFeatures")

    if not isinstance(forbidden, list):
        codes.append("INVALID_INPUT")
        forbidden = []

    elif any(not isinstance(x, str) for x in forbidden):
        codes.append("INVALID_INPUT")

    num_trials_limit = data.get("numTrialsLimit")

    if (
        not is_safe_int(num_trials_limit)
        or num_trials_limit <= 0
    ):
        codes.append("INVALID_INPUT")

    rows = data.get("rows")

    if not isinstance(rows, list) or len(rows) == 0:
        codes.append("INVALID_INPUT")
        rows = []

    trials = data.get("trials")

    if not isinstance(trials, list):
        codes.append("INVALID_INPUT")
        trials = []

    if (
        isinstance(num_trials_limit, int)
        and len(trials) > num_trials_limit
    ):
        codes.append("TRIAL_LIMIT_EXCEEDED")

    # --------------------------------------------------------
    # Row IDs must be unique.
    # --------------------------------------------------------

    seen_row_ids = set()

    for row in rows:

        if not isinstance(row, dict):
            codes.append("INVALID_INPUT")
            continue

        row_id = row.get("id")

        if not isinstance(row_id, str):
            codes.append("INVALID_INPUT")
        else:
            if row_id in seen_row_ids:
                codes.append("INVALID_INPUT")
            seen_row_ids.add(row_id)

    # --------------------------------------------------------
    # Validate every row.
    # --------------------------------------------------------

    for row in rows:

        if not isinstance(row, dict):
            continue

        if not isinstance(row.get("id"), str):
            continue

        if not isinstance(row.get("entity"), str):
            codes.append("INVALID_INPUT")

        event_dt = parse_timestamp(row.get("eventTime"))

        if event_dt is None:
            codes.append("INVALID_INPUT")

        prediction_dt = parse_timestamp(
            row.get("predictionTime")
        )

        if prediction_dt is None:
            codes.append("INVALID_INPUT")

        version = row.get("version")

        if not is_safe_int(version):
            codes.append("INVALID_INPUT")

        if row.get("split") not in ("TRAIN", "EVAL"):
            codes.append("INVALID_INPUT")

        features = row.get("features")

        if not isinstance(features, dict):
            codes.append("INVALID_INPUT")
            continue

        for feature_name, feature in features.items():

            if not isinstance(feature_name, str):
                codes.append("INVALID_INPUT")
                continue

            if not isinstance(feature, dict):
                codes.append("INVALID_INPUT")
                continue

            # Both fields belong to the feature object.
            if "value" not in feature:
                codes.append("INVALID_INPUT")

            if "availableAt" not in feature:
                codes.append("INVALID_INPUT")
            else:
                if parse_timestamp(
                    feature.get("availableAt")
                ) is None:
                    codes.append("INVALID_INPUT")

    # --------------------------------------------------------
    # Trial IDs unique within the array.
    # --------------------------------------------------------

    seen_trial_ids = set()

    for trial in trials:

        if not isinstance(trial, dict):
            codes.append("INVALID_INPUT")
            continue

        trial_id = trial.get("trialId")

        if not is_safe_int(trial_id):
            codes.append("INVALID_INPUT")
        else:
            if trial_id in seen_trial_ids:
                codes.append("INVALID_INPUT")
            seen_trial_ids.add(trial_id)

        status = trial.get("status")

        if status not in ("SUCCEEDED", "FAILED"):
            codes.append("INVALID_INPUT")

        # evalMetric is only relevant for SUCCEEDED trials.
        if status == "SUCCEEDED":
            metric = trial.get("evalMetric")

            if not is_finite_number(metric):
                codes.append("INVALID_INPUT")

    if codes:
        return None, sorted_codes(codes)

    return {
        "runId": run_id,
        "forbiddenFeatures": forbidden,
        "numTrialsLimit": num_trials_limit,
        "rows": rows,
        "trials": trials,
    }, []


# ============================================================
# Selection
# ============================================================

def perform_selection(data):

    parsed, codes = validate_selection(data)

    run_id = data.get("runId") if isinstance(data, dict) else None

    if codes:
        return {
            "runId": run_id,
            "selectedTrialId": None,
            "trainRowIds": [],
            "evalRowIds": [],
            "featureNames": [],
            "datasetDigest": None,
            "reasonCodes": codes,
        }

    rows = parsed["rows"]
    forbidden = set(parsed["forbiddenFeatures"])

    # --------------------------------------------------------
    # Deduplicate by [entity, UTC(eventTime)]
    #
    # Highest version wins.
    # Equal version -> UTF-8-smallest ID wins.
    # --------------------------------------------------------

    retained_by_key = {}

    for row in rows:

        event_dt = parse_timestamp(row["eventTime"])

        key = (
            row["entity"],
            event_dt,
        )

        existing = retained_by_key.get(key)

        if existing is None:
            retained_by_key[key] = row
            continue

        if row["version"] > existing["version"]:
            retained_by_key[key] = row

        elif row["version"] == existing["version"]:

            if (
                row["id"].encode("utf-8")
                < existing["id"].encode("utf-8")
            ):
                retained_by_key[key] = row

    retained = list(retained_by_key.values())

    # --------------------------------------------------------
    # Shared feature names.
    # --------------------------------------------------------

    if len(retained) == 0:

        feature_names = []

    else:

        shared = set(retained[0]["features"].keys())

        for row in retained[1:]:
            shared.intersection_update(
                row["features"].keys()
            )

        eligible = []

        for name in shared:

            if name in forbidden:
                continue

            feature_ok = True

            for row in retained:

                feature = row["features"].get(name)

                if not isinstance(feature, dict):
                    feature_ok = False
                    break

                available_at = parse_timestamp(
                    feature.get("availableAt")
                )

                prediction_time = parse_timestamp(
                    row["predictionTime"]
                )

                if (
                    available_at is None
                    or prediction_time is None
                ):
                    feature_ok = False
                    break

                # Point-in-time rule.
                if available_at > prediction_time:
                    feature_ok = False
                    break

            if feature_ok:
                eligible.append(name)

        feature_names = utf8_sort(eligible)

    # --------------------------------------------------------
    # Split IDs.
    # --------------------------------------------------------

    train_ids = utf8_sort(
        [
            row["id"]
            for row in retained
            if row["split"] == "TRAIN"
        ]
    )

    eval_ids = utf8_sort(
        [
            row["id"]
            for row in retained
            if row["split"] == "EVAL"
        ]
    )

    # --------------------------------------------------------
    # Trial selection.
    # --------------------------------------------------------

    successful = [
        trial
        for trial in parsed["trials"]
        if (
            trial["status"] == "SUCCEEDED"
            and is_finite_number(trial["evalMetric"])
        )
    ]

    if not successful:

        digest = dataset_digest(
            train_ids,
            eval_ids,
            feature_names,
        )

        return {
            "runId": parsed["runId"],
            "selectedTrialId": None,
            "trainRowIds": train_ids,
            "evalRowIds": eval_ids,
            "featureNames": feature_names,
            "datasetDigest": digest,
            "reasonCodes": ["NO_SUCCESSFUL_TRIAL"],
        }

    # Highest metric.
    # Exact tie -> smallest trialId.
    selected = min(
        successful,
        key=lambda trial: (
            -float(trial["evalMetric"]),
            trial["trialId"],
        ),
    )

    digest = dataset_digest(
        train_ids,
        eval_ids,
        feature_names,
    )

    return {
        "runId": parsed["runId"],
        "selectedTrialId": selected["trialId"],
        "trainRowIds": train_ids,
        "evalRowIds": eval_ids,
        "featureNames": feature_names,
        "datasetDigest": digest,
        "reasonCodes": [],
    }


# ============================================================
# Evaluation validation
# ============================================================

def validate_evaluation(data):

    if not isinstance(data, dict):
        return None, ["INVALID_INPUT"]

    if data.get("phase") != "evaluate":
        return None, ["INVALID_INPUT"]

    codes = []

    run_id = data.get("runId")

    if (
        not isinstance(run_id, str)
        or len(run_id) == 0
        or len(run_id) > 128
    ):
        codes.append("INVALID_INPUT")

    selected_trial_id = data.get("selectedTrialId")

    if not is_safe_int(selected_trial_id):
        codes.append("INVALID_INPUT")

    digest = data.get("datasetDigest")

    if (
        not isinstance(digest, str)
        or HEX64_RE.fullmatch(digest) is None
    ):
        codes.append("INVALID_INPUT")

    metric_floor = data.get("metricFloor")

    if (
        not is_finite_number(metric_floor)
        or float(metric_floor) < 0
        or float(metric_floor) > 1
    ):
        codes.append("INVALID_INPUT")

    required_slices = data.get("requiredSlices")

    if not isinstance(required_slices, dict):
        codes.append("INVALID_INPUT")
        required_slices = {}

    else:
        for name, floor in required_slices.items():

            if not isinstance(name, str):
                codes.append("INVALID_INPUT")

            if (
                not is_finite_number(floor)
                or float(floor) < 0
                or float(floor) > 1
            ):
                codes.append("INVALID_INPUT")

    rows = data.get("rows")

    if not isinstance(rows, list):
        codes.append("INVALID_INPUT")
        rows = []

    bytes_processed = data.get("bytesProcessed")
    max_bytes = data.get("maxBytes")

    if not is_safe_int(bytes_processed):
        codes.append("INVALID_INPUT")

    if not is_safe_int(max_bytes):
        codes.append("INVALID_INPUT")

    if codes:
        return None, sorted_codes(codes)

    return {
        "runId": run_id,
        "selectedTrialId": selected_trial_id,
        "datasetDigest": digest,
        "metricFloor": float(metric_floor),
        "requiredSlices": {
            name: float(floor)
            for name, floor in required_slices.items()
        },
        "rows": rows,
        "bytesProcessed": bytes_processed,
        "maxBytes": max_bytes,
    }, []


def validate_test_rows(rows):

    if not isinstance(rows, list):
        return False, []

    if len(rows) == 0:
        return False, []

    parsed = []

    for row in rows:

        if not isinstance(row, dict):
            return False, []

        label = row.get("label")
        prediction = row.get("prediction")
        slice_name = row.get("slice")

        if (
            not isinstance(label, int)
            or isinstance(label, bool)
            or label not in (0, 1)
        ):
            return False, []

        if (
            not isinstance(prediction, int)
            or isinstance(prediction, bool)
            or prediction not in (0, 1)
        ):
            return False, []

        if (
            not isinstance(slice_name, str)
            or len(slice_name) == 0
        ):
            return False, []

        parsed.append(
            {
                "label": label,
                "prediction": prediction,
                "slice": slice_name,
            }
        )

    return True, parsed


# ============================================================
# Evaluation
# ============================================================

def perform_evaluation(data):

    parsed, input_codes = validate_evaluation(data)

    run_id = (
        data.get("runId")
        if isinstance(data, dict)
        else None
    )

    selected_trial_id = (
        data.get("selectedTrialId")
        if isinstance(data, dict)
        else None
    )

    digest = (
        data.get("datasetDigest")
        if isinstance(data, dict)
        else None
    )

    bytes_processed = (
        data.get("bytesProcessed")
        if isinstance(data, dict)
        and isinstance(data.get("bytesProcessed"), int)
        else 0
    )

    result = {
        "runId": run_id,
        "selectedTrialId": selected_trial_id,
        "datasetDigest": digest,
        "testMetric": None,
        "criticalSlicePass": False,
        "decision": "reject",
        "bytesProcessed": bytes_processed,
        "reasonCodes": [],
    }

    if input_codes:
        result["reasonCodes"] = input_codes
        return result

    # --------------------------------------------------------
    # Lineage
    # --------------------------------------------------------

    stored = RUNS.get(run_id)

    if (
        stored is None
        or stored["response"]["selectedTrialId"] is None
        or stored["response"]["selectedTrialId"]
        != parsed["selectedTrialId"]
        or stored["response"]["datasetDigest"]
        != parsed["datasetDigest"]
    ):
        result["reasonCodes"].append("INVALID_LINEAGE")

    # --------------------------------------------------------
    # Byte gate
    # --------------------------------------------------------

    if parsed["bytesProcessed"] > parsed["maxBytes"]:
        result["reasonCodes"].append("BYTE_LIMIT")

    # --------------------------------------------------------
    # Empty or invalid test rows
    # --------------------------------------------------------

    valid_rows, test_rows = validate_test_rows(
        parsed["rows"]
    )

    if not valid_rows:

        result["reasonCodes"].append(
            "INVALID_TEST_ROW"
        )

        result["reasonCodes"] = sorted_codes(
            result["reasonCodes"]
        )

        result["criticalSlicePass"] = False
        result["decision"] = "reject"

        return result

    # --------------------------------------------------------
    # Aggregate metric
    # --------------------------------------------------------

    total = len(test_rows)

    correct = sum(
        1
        for row in test_rows
        if row["label"] == row["prediction"]
    )

    metric = round(correct / total, 12)

    result["testMetric"] = metric

    if metric < parsed["metricFloor"]:
        result["reasonCodes"].append(
            "AGGREGATE_FLOOR"
        )

    # --------------------------------------------------------
    # Slice metrics
    # --------------------------------------------------------

    grouped = {}

    for row in test_rows:
        grouped.setdefault(
            row["slice"],
            [],
        ).append(row)

    slice_pass = True

    for slice_name in sorted(
        parsed["requiredSlices"],
        key=lambda x: x.encode("utf-8"),
    ):

        floor = parsed["requiredSlices"][slice_name]

        if slice_name not in grouped:

            result["reasonCodes"].append(
                f"MISSING_SLICE:{slice_name}"
            )

            slice_pass = False
            continue

        slice_data = grouped[slice_name]

        slice_correct = sum(
            1
            for row in slice_data
            if row["label"] == row["prediction"]
        )

        slice_metric = round(
            slice_correct / len(slice_data),
            12,
        )

        if slice_metric < floor:

            result["reasonCodes"].append(
                f"SLICE_FLOOR:{slice_name}"
            )

            slice_pass = False

    # --------------------------------------------------------
    # criticalSlicePass
    # --------------------------------------------------------

    if (
        "INVALID_LINEAGE"
        not in result["reasonCodes"]
        and "INVALID_TEST_ROW"
        not in result["reasonCodes"]
        and slice_pass
    ):
        result["criticalSlicePass"] = True

    # --------------------------------------------------------
    # Final decision
    # --------------------------------------------------------

    result["reasonCodes"] = sorted_codes(
        result["reasonCodes"]
    )

    if len(result["reasonCodes"]) == 0:
        result["decision"] = "admit"
    else:
        result["decision"] = "reject"

    return result


# ============================================================
# Endpoint
# ============================================================

@app.post("/bqml")
async def bqml(request: Request):

    content_type = request.headers.get(
        "content-type",
        "",
    )

    if (
        content_type.lower().split(";")[0].strip()
        != "application/json"
    ):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    try:
        data = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if (
        not isinstance(data, dict)
        or data.get("phase")
        not in ("select", "evaluate")
    ):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    # --------------------------------------------------------
    # SELECT
    # --------------------------------------------------------

    if data["phase"] == "select":

        run_id = data.get("runId")

        # Valid run IDs are stateful.
        if (
            isinstance(run_id, str)
            and len(run_id) > 0
            and len(run_id) <= 128
        ):

            request_fingerprint = fingerprint(data)

            with LOCK:

                existing = RUNS.get(run_id)

                if existing is not None:

                    if (
                        existing["fingerprint"]
                        == request_fingerprint
                    ):
                        return JSONResponse(
                            status_code=200,
                            content=existing["response"],
                        )

                    return JSONResponse(
                        status_code=409,
                        content={
                            "error": "RUN_ID_CONFLICT"
                        },
                    )

                response = perform_selection(data)

                RUNS[run_id] = {
                    "fingerprint": request_fingerprint,
                    "response": response,
                }

                return JSONResponse(
                    status_code=200,
                    content=response,
                )

        response = perform_selection(data)

        return JSONResponse(
            status_code=200,
            content=response,
        )

    # --------------------------------------------------------
    # EVALUATE
    # --------------------------------------------------------

    response = perform_evaluation(data)

    return JSONResponse(
        status_code=200,
        content=response,
    )


@app.get("/")
def root():
    return {"status": "ok"}
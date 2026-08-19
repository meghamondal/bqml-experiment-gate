from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from threading import Lock


app = FastAPI()

# -------------------------------------------------------------------
# Stateful storage
# -------------------------------------------------------------------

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


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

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
    """
    Accept exactly:
      YYYY-MM-DDTHH:mm:ss
      YYYY-MM-DDTHH:mm:ss.s
      YYYY-MM-DDTHH:mm:ss.ss
      YYYY-MM-DDTHH:mm:ss.sss
    followed by Z or ±HH:mm.
    """
    if not isinstance(value, str):
        return None

    if not TIMESTAMP_RE.fullmatch(value):
        return None

    try:
        normalized = value

        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"

        dt = datetime.fromisoformat(normalized)

        if dt.tzinfo is None:
            return None

        return dt.astimezone(timezone.utc)

    except Exception:
        return None


def utf8_sort(values):
    return sorted(values, key=lambda x: x.encode("utf-8"))


def unique_by_id(items, key):
    seen = set()

    for item in items:
        value = item.get(key)

        if value in seen:
            return False

        seen.add(value)

    return True


def compact_json_bytes(obj):
    return json.dumps(
        obj,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def dataset_digest(train_ids, eval_ids, feature_names):
    payload = {
        "trainRowIds": train_ids,
        "evalRowIds": eval_ids,
        "featureNames": feature_names,
    }

    return hashlib.sha256(compact_json_bytes(payload)).hexdigest()


def sorted_codes(codes):
    return sorted(set(codes), key=lambda x: x.encode("utf-8"))


def json_fingerprint(obj):
    return hashlib.sha256(
        compact_json_bytes(obj)
    ).hexdigest()


# -------------------------------------------------------------------
# Selection validation
# -------------------------------------------------------------------

def validate_selection_request(data):
    codes = []

    if not isinstance(data, dict):
        return None, ["INVALID_INPUT"]

    if data.get("phase") != "select":
        return None, ["INVALID_INPUT"]

    run_id = data.get("runId")

    if (
        not isinstance(run_id, str)
        or not run_id
        or len(run_id) > 128
    ):
        codes.append("INVALID_INPUT")

    forbidden = data.get("forbiddenFeatures")

    if not isinstance(forbidden, list):
        codes.append("INVALID_INPUT")
        forbidden = []

    else:
        if any(not isinstance(x, str) for x in forbidden):
            codes.append("INVALID_INPUT")

    num_trials_limit = data.get("numTrialsLimit")

    if not is_safe_int(num_trials_limit) or num_trials_limit <= 0:
        codes.append("INVALID_INPUT")

    rows = data.get("rows")

    if not isinstance(rows, list) or len(rows) == 0:
        codes.append("INVALID_INPUT")
        rows = []

    trials = data.get("trials")

    if not isinstance(trials, list):
        codes.append("INVALID_INPUT")
        trials = []

    if len(trials) > num_trials_limit if isinstance(num_trials_limit, int) else False:
        codes.append("TRIAL_LIMIT_EXCEEDED")

    # Validate row IDs
    if not unique_by_id(rows, "id"):
        codes.append("INVALID_INPUT")

    # Validate trial IDs
    if not unique_by_id(trials, "trialId"):
        codes.append("INVALID_INPUT")

    for row in rows:
        if not isinstance(row, dict):
            codes.append("INVALID_INPUT")
            continue

        row_id = row.get("id")
        entity = row.get("entity")
        event_time = row.get("eventTime")
        prediction_time = row.get("predictionTime")
        version = row.get("version")
        split = row.get("split")
        features = row.get("features")

        if not isinstance(row_id, str) or not row_id:
            codes.append("INVALID_INPUT")

        if not isinstance(entity, str) or not entity:
            codes.append("INVALID_INPUT")

        if parse_timestamp(event_time) is None:
            codes.append("INVALID_INPUT")

        if parse_timestamp(prediction_time) is None:
            codes.append("INVALID_INPUT")

        if not is_safe_int(version):
            codes.append("INVALID_INPUT")

        if split not in ("TRAIN", "EVAL"):
            codes.append("INVALID_INPUT")

        if not isinstance(features, dict):
            codes.append("INVALID_INPUT")
            continue

        for feature_name, feature_data in features.items():

            if not isinstance(feature_name, str):
                codes.append("INVALID_INPUT")
                continue

            if not isinstance(feature_data, dict):
                codes.append("INVALID_INPUT")
                continue

            if "availableAt" not in feature_data:
                codes.append("INVALID_INPUT")
                continue

            if parse_timestamp(feature_data["availableAt"]) is None:
                codes.append("INVALID_INPUT")

    for trial in trials:
        if not isinstance(trial, dict):
            codes.append("INVALID_INPUT")
            continue

        trial_id = trial.get("trialId")
        status = trial.get("status")
        metric = trial.get("evalMetric")

        if not is_safe_int(trial_id):
            codes.append("INVALID_INPUT")

        if status not in ("SUCCEEDED", "FAILED"):
            codes.append("INVALID_INPUT")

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


# -------------------------------------------------------------------
# Selection logic
# -------------------------------------------------------------------

def perform_selection(data):
    parsed, codes = validate_selection_request(data)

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

    # ---------------------------------------------------------------
    # Deduplicate by [entity, UTC(eventTime)]
    #
    # Keep highest version.
    # On equal version, keep UTF-8-smallest ID.
    # ---------------------------------------------------------------

    groups = {}

    for row in rows:
        event_dt = parse_timestamp(row["eventTime"])

        key = (
            row["entity"],
            event_dt.isoformat(),
        )

        if key not in groups:
            groups[key] = row
            continue

        current = groups[key]

        if row["version"] > current["version"]:
            groups[key] = row

        elif row["version"] == current["version"]:
            if row["id"].encode("utf-8") < current["id"].encode("utf-8"):
                groups[key] = row

    retained = list(groups.values())

    # ---------------------------------------------------------------
    # Eligible features
    # ---------------------------------------------------------------

    if not retained:
        feature_names = []

    else:
        common = set(retained[0]["features"].keys())

        for row in retained[1:]:
            common &= set(row["features"].keys())

        eligible = []

        for feature_name in common:

            if feature_name in forbidden:
                continue

            ok = True

            for row in retained:
                feature_data = row["features"].get(feature_name)

                if not isinstance(feature_data, dict):
                    ok = False
                    break

                available_at = parse_timestamp(
                    feature_data.get("availableAt")
                )

                prediction_time = parse_timestamp(
                    row["predictionTime"]
                )

                if available_at is None or prediction_time is None:
                    ok = False
                    break

                if available_at > prediction_time:
                    ok = False
                    break

            if ok:
                eligible.append(feature_name)

        feature_names = utf8_sort(eligible)

    # ---------------------------------------------------------------
    # TRAIN / EVAL IDs
    # ---------------------------------------------------------------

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

    # ---------------------------------------------------------------
    # Successful finite trials
    # ---------------------------------------------------------------

    successful = [
        trial
        for trial in parsed["trials"]
        if (
            trial["status"] == "SUCCEEDED"
            and is_finite_number(trial["evalMetric"])
        )
    ]

    if not successful:
        reason_codes = ["NO_SUCCESSFUL_TRIAL"]

        return {
            "runId": run_id,
            "selectedTrialId": None,
            "trainRowIds": train_ids,
            "evalRowIds": eval_ids,
            "featureNames": feature_names,
            "datasetDigest": dataset_digest(
                train_ids,
                eval_ids,
                feature_names,
            ),
            "reasonCodes": reason_codes,
        }

    # Highest metric, smallest integer trial ID on exact tie.
    selected = min(
        successful,
        key=lambda t: (
            -float(t["evalMetric"]),
            t["trialId"],
        ),
    )

    digest = dataset_digest(
        train_ids,
        eval_ids,
        feature_names,
    )

    return {
        "runId": run_id,
        "selectedTrialId": selected["trialId"],
        "trainRowIds": train_ids,
        "evalRowIds": eval_ids,
        "featureNames": feature_names,
        "datasetDigest": digest,
        "reasonCodes": [],
    }


# -------------------------------------------------------------------
# Evaluation validation
# -------------------------------------------------------------------

def validate_evaluation_request(data):
    codes = []

    if not isinstance(data, dict):
        return None, ["INVALID_INPUT"]

    if data.get("phase") != "evaluate":
        return None, ["INVALID_INPUT"]

    run_id = data.get("runId")

    if (
        not isinstance(run_id, str)
        or not run_id
        or len(run_id) > 128
    ):
        codes.append("INVALID_INPUT")

    selected_trial_id = data.get("selectedTrialId")

    if (
        not is_safe_int(selected_trial_id)
    ):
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

            if not isinstance(name, str) or not name:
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
            k: float(v)
            for k, v in required_slices.items()
        },
        "rows": rows,
        "bytesProcessed": bytes_processed,
        "maxBytes": max_bytes,
    }, []


def validate_test_rows(rows):
    """
    Returns:
        valid: bool
        parsed rows
    """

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

        # Binary integer, not bool.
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

        if not isinstance(slice_name, str) or not slice_name:
            return False, []

        parsed.append(
            {
                "label": label,
                "prediction": prediction,
                "slice": slice_name,
            }
        )

    return True, parsed


# -------------------------------------------------------------------
# Evaluation logic
# -------------------------------------------------------------------

def perform_evaluation(data):
    parsed, input_codes = validate_evaluation_request(data)

    run_id = data.get("runId") if isinstance(data, dict) else None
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
        else 0
    )

    if not isinstance(bytes_processed, int):
        bytes_processed = 0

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
        result["reasonCodes"] = sorted_codes(input_codes)
        return result

    # ---------------------------------------------------------------
    # Lineage
    # ---------------------------------------------------------------

    stored = RUNS.get(run_id)

    if (
        stored is None
        or stored["response"]["selectedTrialId"] is None
        or stored["response"]["selectedTrialId"] != parsed["selectedTrialId"]
        or stored["response"]["datasetDigest"] != parsed["datasetDigest"]
    ):
        result["reasonCodes"].append("INVALID_LINEAGE")

    # ---------------------------------------------------------------
    # Byte gate
    # ---------------------------------------------------------------

    if parsed["bytesProcessed"] > parsed["maxBytes"]:
        result["reasonCodes"].append("BYTE_LIMIT")

    # ---------------------------------------------------------------
    # Test rows
    # ---------------------------------------------------------------

    valid_rows, parsed_rows = validate_test_rows(parsed["rows"])

    if not valid_rows:
        result["reasonCodes"].append("INVALID_TEST_ROW")

        result["reasonCodes"] = sorted_codes(
            result["reasonCodes"]
        )

        result["criticalSlicePass"] = False
        result["decision"] = "reject"

        return result

    # ---------------------------------------------------------------
    # Aggregate accuracy
    # ---------------------------------------------------------------

    total = len(parsed_rows)
    correct = sum(
        1
        for row in parsed_rows
        if row["label"] == row["prediction"]
    )

    aggregate = round(correct / total, 12)

    result["testMetric"] = aggregate

    if aggregate < parsed["metricFloor"]:
        result["reasonCodes"].append("AGGREGATE_FLOOR")

    # ---------------------------------------------------------------
    # Required slices
    # ---------------------------------------------------------------

    slice_rows = {}

    for row in parsed_rows:
        slice_rows.setdefault(row["slice"], []).append(row)

    slice_pass = True

    for slice_name in sorted(
        parsed["requiredSlices"].keys(),
        key=lambda x: x.encode("utf-8"),
    ):
        floor = parsed["requiredSlices"][slice_name]

        if slice_name not in slice_rows:
            result["reasonCodes"].append(
                f"MISSING_SLICE:{slice_name}"
            )
            slice_pass = False
            continue

        rows_for_slice = slice_rows[slice_name]

        slice_correct = sum(
            1
            for row in rows_for_slice
            if row["label"] == row["prediction"]
        )

        accuracy = round(
            slice_correct / len(rows_for_slice),
            12,
        )

        if accuracy < floor:
            result["reasonCodes"].append(
                f"SLICE_FLOOR:{slice_name}"
            )
            slice_pass = False

    # criticalSlicePass only summarizes the required-slice gate.
    if (
        "INVALID_LINEAGE" not in result["reasonCodes"]
        and "INVALID_TEST_ROW" not in result["reasonCodes"]
        and slice_pass
    ):
        result["criticalSlicePass"] = True
    else:
        result["criticalSlicePass"] = False

    result["reasonCodes"] = sorted_codes(
        result["reasonCodes"]
    )

    # ---------------------------------------------------------------
    # Final admission decision
    # ---------------------------------------------------------------

    if not result["reasonCodes"]:
        result["decision"] = "admit"
    else:
        result["decision"] = "reject"

    return result


# -------------------------------------------------------------------
# POST /bqml
# -------------------------------------------------------------------

@app.post("/bqml")
async def bqml(request: Request):

    # Content-Type must be application/json.
    content_type = request.headers.get("content-type", "")

    if not content_type.lower().split(";")[0].strip() == "application/json":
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

    # Unknown or missing phase must be HTTP 400 with exactly this body.
    if (
        not isinstance(data, dict)
        or data.get("phase") not in ("select", "evaluate")
    ):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    phase = data["phase"]

    # ===============================================================
    # SELECT
    # ===============================================================

    if phase == "select":

        run_id = data.get("runId")

        # A malformed runId cannot safely participate in stateful
        # storage. Return normal selection response instead.
        if not isinstance(run_id, str) or not run_id:
            response = perform_selection(data)
            return JSONResponse(
                status_code=200,
                content=response,
            )

        fingerprint = json_fingerprint(data)

        with LOCK:

            existing = RUNS.get(run_id)

            if existing is not None:

                if existing["fingerprint"] == fingerprint:
                    return JSONResponse(
                        status_code=200,
                        content=existing["response"],
                    )

                return JSONResponse(
                    status_code=409,
                    content={"error": "RUN_ID_CONFLICT"},
                )

            response = perform_selection(data)

            # Persist complete selection response and original
            # selection fingerprint.
            RUNS[run_id] = {
                "fingerprint": fingerprint,
                "response": response,
            }

            return JSONResponse(
                status_code=200,
                content=response,
            )

    # ===============================================================
    # EVALUATE
    # ===============================================================

    response = perform_evaluation(data)

    return JSONResponse(
        status_code=200,
        content=response,
    )


# -------------------------------------------------------------------
# Health check
# -------------------------------------------------------------------

@app.get("/")
def root():
    return {"status": "ok"}
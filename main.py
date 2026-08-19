import copy
import hashlib
import json
import math
import os
import re
import unicodedata
from collections import deque
from datetime import datetime, timezone, timedelta

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
import uvicorn

app = FastAPI(title="GA8 API Engine", version="1.0.0")

_DEBUG_LOGS = deque(maxlen=500)
_DEBUG_SEQUENCE = 0


@app.get("/")
@app.get("/healthz")
async def health_check():
    """Health check endpoint for Render service monitoring."""
    return {"status": "ok"}


@app.middleware("http")
async def capture_debug_log(request: Request, call_next):
    global _DEBUG_SEQUENCE
    if request.url.path in ("/ga8/debug-logs", "/ga8/debug-logs/clear"):
        return await call_next(request)
    body = await request.body()
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.request", "body": b"", "more_body": False}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    request._receive = receive
    response = await call_next(request)
    response_body = b"".join([chunk async for chunk in response.body_iterator])
    if request.url.path.startswith("/ga8/"):
        _DEBUG_SEQUENCE += 1
        try:
            request_data = json.loads(body)
        except Exception:
            request_data = body.decode("utf-8", "replace")
        try:
            response_data = json.loads(response_body)
        except Exception:
            response_data = response_body.decode("utf-8", "replace")
        _DEBUG_LOGS.append({
            "sequence": _DEBUG_SEQUENCE,
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "request": request_data,
            "response": response_data
        })
    return Response(response_body, status_code=response.status_code, headers=dict(response.headers))


@app.get("/ga8/debug-logs")
async def debug_logs():
    return {"logs": list(_DEBUG_LOGS)}


@app.post("/ga8/debug-logs/clear")
async def clear_debug_logs():
    _DEBUG_LOGS.clear()
    return {"cleared": True}


_TIME = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,3}))?(Z|[+-]\d{2}:\d{2})$")
_GENERATION = re.compile(r"^[0-9]+$")
_URI = re.compile(r"^gs://[^/]+/.+$")
_HEX = re.compile(r"^[0-9a-f]{8}$")
_SAFE = 2**53 - 1


def _time(value):
    if not isinstance(value, str):
        return None
    match = _TIME.fullmatch(value)
    if not match:
        return None
    fraction = (match.group(2) or "").ljust(3, "0")
    offset = match.group(3)
    if offset == "Z":
        tz = timezone.utc
    else:
        hours, minutes = map(int, offset[1:].split(":"))
        if hours > 14 or (hours == 14 and minutes != 0) or minutes > 59:
            return None
        delta = timedelta(hours=hours, minutes=minutes)
        tz = timezone(delta if offset[0] == "+" else -delta)
    try:
        result = datetime.strptime(match.group(1) + "." + fraction, "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=tz)
        result = result.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None
    return f"{result.year:04d}-{result.month:02d}-{result.day:02d}T{result.hour:02d}:{result.minute:02d}:{result.second:02d}.{fraction}Z"


def _crc32c(data):
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
    return f"{crc ^ 0xFFFFFFFF:08x}"


def _canonical(value):
    return " ".join(unicodedata.normalize("NFKC", value).lower().strip().split())


def _compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _json(value):
    def invalid_constant(_):
        raise ValueError
    return json.loads(value, parse_constant=invalid_constant)


def _code_list(codes):
    return sorted(set(codes), key=lambda code: code.encode())


def _words(value):
    words, current = set(), []
    for char in value.lower():
        if unicodedata.category(char)[0] in "LN":
            current.append(char)
        elif current:
            words.add("".join(current))
            current = []
    if current:
        words.add("".join(current))
    return words


def _similarity(left, right):
    left, right = _words(left), _words(right)
    if not left and not right:
        return 1
    return len(left & right) / len(left | right)


def _row_json(row):
    return {"id": row["id"], "entity": row["entity"], "eventTime": row["eventTime"], "revision": row["revision"], "text": row["text"]}


def _sort_rows(rows):
    return sorted(rows, key=lambda row: (row["id"].encode(), _compact(_row_json(row)).encode()))


def _empty_result():
    return {"splits": {"train": [], "validation": [], "test": []}, "rejectedObjects": [], "rejectedRows": [], "digests": {}, "lineage": []}


@app.post("/ga8/build-corpus")
async def build_corpus(request: Request):
    try:
        payload = _json((await request.body()).decode("utf-8"))
    except Exception:
        return JSONResponse({"error": "INVALID_INPUT"}, status_code=400)
    if not isinstance(payload, dict) or "policy" not in payload or not isinstance(payload.get("objects"), list):
        return JSONResponse({"error": "INVALID_INPUT"}, status_code=400)

    policy = payload["policy"]
    policy_valid = isinstance(policy, dict)
    if policy_valid:
        minimum = _time(policy.get("minTime"))
        maximum = _time(policy.get("maxTime"))
        threshold = policy.get("contaminationThreshold")
        policy_valid = (minimum is not None and maximum is not None and minimum <= maximum
                        and isinstance(threshold, (int, float)) and not isinstance(threshold, bool)
                        and math.isfinite(threshold) and 0 <= threshold <= 1)
    else:
        minimum = maximum = threshold = None

    result = _empty_result()
    candidates = []
    for obj in payload["objects"]:
        obj = obj if isinstance(obj, dict) else {}
        uri = obj.get("uri")
        codes = []
        if not isinstance(uri, str) or not _URI.fullmatch(uri):
            codes.append("URI_INVALID")
        generation = obj.get("generation")
        fetched = obj.get("fetchedGeneration")
        generation_ok = isinstance(generation, str) and _GENERATION.fullmatch(generation) is not None
        fetched_ok = isinstance(fetched, str) and _GENERATION.fullmatch(fetched) is not None
        if not generation_ok or not fetched_ok:
            codes.append("GENERATION_INVALID")
        if generation != fetched:
            codes.append("GENERATION_MISMATCH")
        crc = obj.get("crc32c")
        crc_ok = isinstance(crc, str) and _HEX.fullmatch(crc) is not None
        if not crc_ok:
            codes.append("CRC32C_INVALID")
        content = obj.get("content")
        if not isinstance(content, str):
            codes.append("SCHEMA_INVALID")
        elif crc_ok and _crc32c(content.encode("utf-8")) != crc:
            codes.append("CRC32C_MISMATCH")
        if obj.get("schemaId") != "training-v1":
            codes.append("SCHEMA_INVALID")

        rows = []
        if isinstance(content, str):
            lines = [line for line in content.split("\n") if line.strip()]
            if not lines:
                codes.append("SCHEMA_INVALID")
            else:
                for line in lines:
                    try:
                        raw = _json(line)
                    except Exception:
                        codes.append("JSONL_INVALID")
                        continue
                    if not isinstance(raw, dict) or set(raw) != {"id", "entity", "eventTime", "revision", "text"}:
                        codes.append("SCHEMA_INVALID")
                        continue
                    if (not all(isinstance(raw[key], str) for key in ("id", "entity", "eventTime", "text"))
                            or isinstance(raw["revision"], bool) or not isinstance(raw["revision"], int)
                            or raw["revision"] < 0 or raw["revision"] > _SAFE or _time(raw["eventTime"]) is None):
                        codes.append("SCHEMA_INVALID")
                        continue
                    rows.append({"id": raw["id"], "entity": _canonical(raw["entity"]),
                                 "eventTime": _time(raw["eventTime"]), "revision": raw["revision"],
                                 "text": _canonical(raw["text"])})
        if codes:
            result["rejectedObjects"].append({"uri": uri if isinstance(uri, str) else None, "reasonCodes": _code_list(codes)})
            continue
        candidates.extend(rows)
        result["lineage"].append({"uri": uri, "generation": generation, "crc32c": crc, "schemaId": obj["schemaId"]})

    winners = {}
    for row in candidates:
        key = (row["entity"], row["eventTime"], row["text"])
        previous = winners.get(key)
        if previous is None or (row["revision"], -1) > (previous["revision"], -1) or (row["revision"] == previous["revision"] and row["id"].encode() < previous["id"].encode()):
            if previous is not None:
                result["rejectedRows"].append({"id": previous["id"], "reasonCodes": ["DUPLICATE"]})
            winners[key] = row
        else:
            result["rejectedRows"].append({"id": row["id"], "reasonCodes": ["DUPLICATE"]})

    retained = []
    for row in winners.values():
        reasons = []
        if not policy_valid:
            reasons.append("POLICY_INVALID")
        elif not minimum <= row["eventTime"] <= maximum:
            reasons.append("OUT_OF_WINDOW")
        if reasons:
            result["rejectedRows"].append({"id": row["id"], "reasonCodes": _code_list(reasons)})
        else:
            retained.append(row)

    trains = [row for row in retained if hashlib.sha256(row["entity"].encode()).digest()[0] % 10 < 6]
    for row in retained:
        bucket = hashlib.sha256(row["entity"].encode()).digest()[0] % 10
        if bucket >= 6 and any(_similarity(row["text"], train["text"]) >= threshold for train in trains):
            result["rejectedRows"].append({"id": row["id"], "reasonCodes": ["TRAIN_CONTAMINATION"]})
        else:
            result["splits"]["train" if bucket < 6 else "validation" if bucket < 8 else "test"].append(row)

    for split in result["splits"]:
        result["splits"][split] = [_row_json(row) for row in _sort_rows(result["splits"][split])]
        body = "".join(_compact(row) + "\n" for row in result["splits"][split]).encode("utf-8")
        result["digests"][split] = hashlib.sha256(body).hexdigest()
    result["rejectedObjects"].sort(key=lambda x: (x["uri"] is None, (x["uri"] or "").encode(), _compact(x).encode()))
    result["rejectedRows"].sort(key=lambda x: (x["id"].encode(), _compact(x).encode()))
    result["lineage"].sort(key=lambda x: (x["uri"].encode(), _compact(x).encode()))
    return JSONResponse(result)


_RUNS = {}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _safe_int(value, positive=False):
    return (isinstance(value, int) and not isinstance(value, bool) and
            (0 < value <= _SAFE if positive else 0 <= value <= _SAFE))


def _selection_response(run_id, selected=None, train=None, evaluate=None, features=None, digest=None, codes=None):
    return {"runId": run_id, "selectedTrialId": selected, "trainRowIds": train or [],
            "evalRowIds": evaluate or [], "featureNames": features or [],
            "datasetDigest": digest, "reasonCodes": _code_list(codes or [])}


def _select(data):
    run_id = data.get("runId")
    valid_run = isinstance(run_id, str) and 0 < len(run_id) <= 128
    rows, trials = data.get("rows"), data.get("trials")
    forbidden, limit = data.get("forbiddenFeatures"), data.get("numTrialsLimit")
    valid = (valid_run and isinstance(rows, list) and bool(rows) and isinstance(trials, list)
             and isinstance(forbidden, list) and all(isinstance(x, str) for x in forbidden)
             and _safe_int(limit, positive=True))
    parsed = []
    row_ids = set()
    if isinstance(rows, list):
        for row in rows:
            row_ok = isinstance(row, dict)
            if row_ok:
                row_id, entity = row.get("id"), row.get("entity")
                event, prediction = _time(row.get("eventTime")), _time(row.get("predictionTime"))
                version, split, feature_map = row.get("version"), row.get("split"), row.get("features")
                row_ok = (isinstance(row_id, str) and isinstance(entity, str) and event is not None
                          and prediction is not None and _safe_int(version) and split in ("TRAIN", "EVAL")
                          and isinstance(feature_map, dict) and row_id not in row_ids)
                checked_features = {}
                if row_ok:
                    row_ids.add(row_id)
                    for name, feature in feature_map.items():
                        if (not isinstance(name, str) or not isinstance(feature, dict)
                                or "value" not in feature or _time(feature.get("availableAt")) is None):
                            row_ok = False
                            break
                        checked_features[name] = _time(feature["availableAt"])
            if not row_ok:
                valid = False
            else:
                parsed.append({"id": row_id, "entity": entity, "eventTime": event, "predictionTime": prediction,
                               "version": version, "split": split, "features": checked_features})
    trial_ids, eligible_trials = set(), []
    if isinstance(trials, list):
        for trial in trials:
            trial_ok = (isinstance(trial, dict) and _safe_int(trial.get("trialId"))
                        and trial.get("status") in ("SUCCEEDED", "FAILED")
                        and trial.get("trialId") not in trial_ids)
            if not trial_ok:
                valid = False
                continue
            trial_ids.add(trial["trialId"])
            metric = trial.get("evalMetric")
            if trial["status"] == "SUCCEEDED" and isinstance(metric, (int, float)) and not isinstance(metric, bool) and math.isfinite(metric):
                eligible_trials.append((metric, trial["trialId"]))

    codes = []
    if not valid:
        codes.append("INVALID_INPUT")
    if isinstance(trials, list) and _safe_int(limit, positive=True) and len(trials) > limit:
        codes.append("TRIAL_LIMIT_EXCEEDED")
    if not eligible_trials:
        codes.append("NO_SUCCESSFUL_TRIAL")
    if not valid:
        return _selection_response(run_id, codes=codes)

    retained = {}
    for row in parsed:
        key = (row["entity"], row["eventTime"])
        old = retained.get(key)
        if old is None or row["version"] > old["version"] or (row["version"] == old["version"] and row["id"].encode() < old["id"].encode()):
            retained[key] = row
    retained = list(retained.values())
    names = set.intersection(*(set(row["features"]) for row in retained)) if retained else set()
    names = sorted((name for name in names if name not in set(forbidden)
                    and all(row["features"][name] <= row["predictionTime"] for row in retained)), key=lambda x: x.encode())
    train = sorted((row["id"] for row in retained if row["split"] == "TRAIN"), key=lambda x: x.encode())
    evaluate = sorted((row["id"] for row in retained if row["split"] == "EVAL"), key=lambda x: x.encode())
    artifact = {"trainRowIds": train, "evalRowIds": evaluate, "featureNames": names}
    digest = hashlib.sha256(_compact(artifact).encode()).hexdigest()
    selected = min(eligible_trials, key=lambda x: (-x[0], x[1]))[1] if eligible_trials else None
    if codes:
        selected = None
    return _selection_response(run_id, selected, train, evaluate, names, digest, codes)


def _evaluation_response(data, metric=None, slice_pass=False, decision="reject", codes=None):
    return {"runId": data.get("runId"), "selectedTrialId": data.get("selectedTrialId"),
            "datasetDigest": data.get("datasetDigest"), "testMetric": metric,
            "criticalSlicePass": slice_pass, "decision": decision,
            "bytesProcessed": data.get("bytesProcessed"), "reasonCodes": _code_list(codes or [])}


def _evaluate(data):
    run_id, selected, digest = data.get("runId"), data.get("selectedTrialId"), data.get("datasetDigest")
    floor, required, rows = data.get("metricFloor"), data.get("requiredSlices"), data.get("rows")
    processed, maximum = data.get("bytesProcessed"), data.get("maxBytes")
    finite_floor = isinstance(floor, (int, float)) and not isinstance(floor, bool) and math.isfinite(floor) and 0 <= floor <= 1
    required_ok = isinstance(required, dict) and all(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1
        for value in required.values())
    bytes_ok = _safe_int(processed) and _safe_int(maximum)
    lineage_shape = isinstance(run_id, str) and _safe_int(selected) and isinstance(digest, str) and bool(_HEX64.fullmatch(digest))
    valid = finite_floor and required_ok and isinstance(rows, list) and bool(rows) and bytes_ok
    codes = []
    if not valid:
        codes.append("INVALID_INPUT")
    stored = _RUNS.get(run_id, {}).get("response")
    lineage_ok = (lineage_shape and stored is not None and not stored["reasonCodes"]
                  and selected == stored["selectedTrialId"] and digest == stored["datasetDigest"])
    if not lineage_ok:
        codes.append("INVALID_LINEAGE")
    if bytes_ok and processed > maximum:
        codes.append("BYTE_LIMIT")

    test_rows_ok = isinstance(rows, list) and bool(rows)
    counts = {}
    correct = total = 0
    if isinstance(rows, list):
        for row in rows:
            ok = (isinstance(row, dict) and isinstance(row.get("label"), int)
                  and not isinstance(row.get("label"), bool) and row.get("label") in (0, 1)
                  and isinstance(row.get("prediction"), int) and not isinstance(row.get("prediction"), bool)
                  and row.get("prediction") in (0, 1) and isinstance(row.get("slice"), str) and bool(row["slice"]))
            if not ok:
                test_rows_ok = False
                continue
            hit = int(row["label"] == row["prediction"])
            correct += hit
            total += 1
            bucket = counts.setdefault(row["slice"], [0, 0])
            bucket[0] += hit
            bucket[1] += 1
    metric = None
    slice_pass = valid and lineage_ok and test_rows_ok
    if not test_rows_ok:
        if rows:
            codes.append("INVALID_TEST_ROW")
    else:
        metric = round(correct / total, 12)
        if finite_floor and metric < floor:
            codes.append("AGGREGATE_FLOOR")
        if required_ok:
            for name, required_floor in required.items():
                if name not in counts:
                    codes.append("MISSING_SLICE:" + name)
                    slice_pass = False
                elif round(counts[name][0] / counts[name][1], 12) < required_floor:
                    codes.append("SLICE_FLOOR:" + name)
                    slice_pass = False
    decision = "admit" if not codes else "reject"
    return _evaluation_response(data, metric, slice_pass, decision, codes)


@app.post("/ga8/bqml")
async def bqml(request: Request):
    try:
        data = _json((await request.body()).decode("utf-8"))
    except Exception:
        return JSONResponse({"error": "INVALID_INPUT"}, status_code=400)
    if not isinstance(data, dict) or data.get("phase") not in ("select", "evaluate"):
        return JSONResponse({"error": "INVALID_INPUT"}, status_code=400)
    if data["phase"] == "evaluate":
        response = _evaluate(data)
        return JSONResponse(response)
    response = _select(data)
    run_id = data.get("runId")
    if isinstance(run_id, str) and 0 < len(run_id) <= 128:
        fingerprint = _compact(data)
        old = _RUNS.get(run_id)
        if old and old["fingerprint"] != fingerprint:
            return JSONResponse({"error": "RUN_ID_CONFLICT"}, status_code=409)
        if old:
            return JSONResponse(old["response"])
        _RUNS[run_id] = {"fingerprint": fingerprint, "response": response}
    return JSONResponse(response)


_CHAMPION_ALIAS = None
_VERSION = re.compile(r"^[1-9][0-9]*$")


def _instant(value):
    normalized = _time(value)
    if normalized is None:
        return None
    return datetime.strptime(normalized, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)


def _number(value, lower=None, upper=None):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return False
    return (lower is None or value >= lower) and (upper is None or value <= upper)


def _promotion_policy(policy, as_of):
    if not isinstance(policy, dict) or as_of is None:
        return False
    required = policy.get("requiredSlices")
    return (isinstance(policy.get("datasetDigest"), str) and bool(policy["datasetDigest"])
            and isinstance(policy.get("schemaDigest"), str) and bool(policy["schemaDigest"])
            and _safe_int(policy.get("maxAgeSeconds"))
            and _number(policy.get("accuracyFloor"), 0, 1)
            and isinstance(required, dict) and all(_number(value, 0, 1) for value in required.values())
            and _number(policy.get("maxLatencyMs"), 0)
            and _safe_int(policy.get("maxSizeBytes"))
            and _number(policy.get("minImprovement"), 0, 1))


def _version_gates(item, policy, as_of, policy_ok):
    codes = []
    if not policy_ok:
        codes.append("INVALID_POLICY")
    evaluation = item.get("evaluation") if isinstance(item, dict) else None
    if not isinstance(evaluation, dict):
        codes.append("MISSING_EVALUATION")
        return _code_list(codes)
    created = _instant(evaluation.get("createdAt"))
    if created is None:
        codes.append("INVALID_TIMESTAMP")
    elif as_of is not None and policy_ok:
        if created > as_of:
            codes.append("FUTURE_EVALUATION")
        elif created < as_of - timedelta(seconds=policy["maxAgeSeconds"]):
            codes.append("STALE_EVALUATION")

    accuracy, latency, size = evaluation.get("accuracy"), evaluation.get("latencyMs"), evaluation.get("sizeBytes")
    accuracy_finite, latency_finite = _number(accuracy), _number(latency)
    size_finite = isinstance(size, (int, float)) and not isinstance(size, bool) and math.isfinite(size)
    if not accuracy_finite or not latency_finite or not size_finite:
        codes.append("NON_FINITE")
    if accuracy_finite and not 0 <= accuracy <= 1:
        codes.append("METRIC_RANGE")
    if latency_finite and latency < 0:
        codes.append("METRIC_RANGE")
    if size_finite and not _safe_int(size):
        codes.append("METRIC_RANGE")

    registered_artifact = item.get("artifactDigest")
    if (not isinstance(registered_artifact, str) or not registered_artifact
            or evaluation.get("artifactDigest") != registered_artifact):
        codes.append("ARTIFACT_MISMATCH")
    if policy_ok:
        if evaluation.get("datasetDigest") != policy["datasetDigest"]:
            codes.append("DATASET_MISMATCH")
        if evaluation.get("schemaDigest") != policy["schemaDigest"]:
            codes.append("SCHEMA_MISMATCH")
        if _number(accuracy) and accuracy < policy["accuracyFloor"]:
            codes.append("ACCURACY_FLOOR")
        if _number(latency) and latency > policy["maxLatencyMs"]:
            codes.append("LATENCY_LIMIT")
        if _safe_int(size) and size > policy["maxSizeBytes"]:
            codes.append("SIZE_LIMIT")
        slices = evaluation.get("slices")
        if isinstance(slices, dict):
            for name, value in slices.items():
                if not _number(value):
                    codes.append("NON_FINITE")
                elif not 0 <= value <= 1:
                    codes.append("SLICE_RANGE:" + name)
        for name, floor in policy["requiredSlices"].items():
            if not isinstance(slices, dict) or name not in slices:
                codes.append("MISSING_SLICE:" + name)
                continue
            value = slices[name]
            if _number(value, 0, 1) and value < floor:
                codes.append("SLICE_FLOOR:" + name)
    return _code_list(codes)


@app.post("/ga8/promote")
async def promote(request: Request):
    global _CHAMPION_ALIAS
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "INVALID_INPUT"}, status_code=400)
    if (not isinstance(data, dict) or not isinstance(data.get("policy"), dict)
            or not isinstance(data.get("versions"), list) or not isinstance(data.get("championVersion"), str)):
        return JSONResponse({"error": "INVALID_INPUT"}, status_code=400)

    versions = data["versions"]
    as_of = _instant(data.get("asOf"))
    policy = data["policy"]
    policy_ok = _promotion_policy(policy, as_of)
    counts = {}
    for item in versions:
        version = item.get("version") if isinstance(item, dict) else None
        key = version if isinstance(version, str) else _compact(version)
        counts[key] = counts.get(key, 0) + 1

    failed, lookup, eligible = {}, {}, []
    for item in versions:
        version = item.get("version") if isinstance(item, dict) else None
        key = version if isinstance(version, str) else _compact(version)
        codes = []
        canonical = isinstance(version, str) and bool(_VERSION.fullmatch(version)) and int(version) <= _SAFE
        if not canonical:
            codes.append("INVALID_VERSION")
        if counts[key] > 1:
            codes.append("DUPLICATE_VERSION")
        if canonical and counts[key] == 1:
            lookup[version] = item
            codes.extend(_version_gates(item, policy, as_of, policy_ok))
            if not codes:
                evaluation = item["evaluation"]
                eligible.append((version, evaluation))
        failed[key] = _code_list(codes)

    effective = data["championVersion"]
    champion_ok = effective in lookup and not failed.get(effective)
    eligible.sort(key=lambda pair: (-pair[1]["accuracy"], pair[1]["latencyMs"], pair[1]["sizeBytes"], int(pair[0])))
    eligible_ids = [pair[0] for pair in eligible]
    action, selected = "block", None
    if champion_ok:
        selected = effective
        challenger = eligible[0][0] if eligible else effective
        improvement = round(lookup[challenger]["evaluation"]["accuracy"] - lookup[effective]["evaluation"]["accuracy"], 12)
        if challenger != effective and improvement >= policy["minImprovement"]:
            action, selected, _CHAMPION_ALIAS = "promote", challenger, challenger
        else:
            action = "retain"
    evidence = lookup[selected]["evaluation"] if selected in lookup else None
    failed = {key: failed[key] for key in sorted(failed, key=lambda x: x.encode())}
    response = {
        "action": action,
        "championVersion": effective,
        "selectedVersion": selected,
        "eligibleVersions": eligible_ids,
        "failedGates": failed,
        "aliasMutation": {"alias": "champion", "version": selected} if action == "promote" else None,
        "evidence": evidence
    }
    return JSONResponse(response)


_ADAPT_NAMES = ["prompt_only", "retrieval", "lora", "qlora"]
_HEX40 = re.compile(r"^[0-9a-f]{40}$")


def _adapt_choose(data):
    policy, candidates = data.get("policy"), data.get("candidates")
    valid_policy = isinstance(policy, dict)
    if valid_policy:
        valid_policy = (_number(policy.get("minQuality"), 0, 1) and isinstance(policy.get("freshnessRequired"), bool)
                        and _number(policy.get("maxLatencyMs"), 0) and _number(policy.get("maxMemoryMb"), 0)
                        and _safe_int(policy.get("maxLabeledExamples")) and _number(policy.get("maxTotalCost"), 0)
                        and _safe_int(policy.get("horizonRequests")))
    by_name = {}
    if isinstance(candidates, list):
        for candidate in candidates:
            if isinstance(candidate, dict) and isinstance(candidate.get("name"), str):
                by_name.setdefault(candidate["name"], []).append(candidate)
    exact = isinstance(candidates, list) and set(by_name) == set(_ADAPT_NAMES) and all(len(by_name[n]) == 1 for n in _ADAPT_NAMES)
    eligible, costs, reasons = [], {}, {}
    for name in _ADAPT_NAMES:
        codes, cost = [], None
        candidate = by_name.get(name, [None])[0]
        fields_ok = isinstance(candidate, dict) and isinstance(candidate.get("available"), bool) and isinstance(candidate.get("freshness"), bool)
        if fields_ok:
            fields_ok = (_number(candidate.get("quality"), 0, 1) and _number(candidate.get("latencyMs"), 0)
                         and _number(candidate.get("memoryMb"), 0) and _safe_int(candidate.get("labeledExamples"))
                         and _number(candidate.get("oneTimeCost"), 0) and _number(candidate.get("recurringCost"), 0))
        if not valid_policy or not exact or not fields_ok:
            codes.append("INVALID_INPUT")
        if valid_policy and fields_ok:
            cost = round(candidate["oneTimeCost"] + policy["horizonRequests"] * candidate["recurringCost"], 12)
            if not candidate["available"]:
                codes.append("UNAVAILABLE")
            if candidate["quality"] < policy["minQuality"]:
                codes.append("QUALITY_FLOOR")
            if policy["freshnessRequired"] and not candidate["freshness"]:
                codes.append("FRESHNESS_REQUIRED")
            if candidate["latencyMs"] > policy["maxLatencyMs"]:
                codes.append("LATENCY_LIMIT")
            if candidate["memoryMb"] > policy["maxMemoryMb"]:
                codes.append("MEMORY_LIMIT")
            if candidate["labeledExamples"] > policy["maxLabeledExamples"]:
                codes.append("DATA_LIMIT")
            if cost > policy["maxTotalCost"]:
                codes.append("COST_LIMIT")
        reasons[name] = _code_list(codes)
        costs[name] = cost
        if not codes:
            eligible.append(name)
    return {"selected": eligible[0] if eligible else None, "eligible": eligible, "totalCosts": costs, "reasonCodes": reasons}


def _adapt_repair(data):
    codes = []
    tokens = data.get("tokens")
    tokens_ok = isinstance(tokens, list) and bool(tokens)
    labels = []
    if tokens_ok:
        seen = set()
        for token in tokens:
            ok = (isinstance(token, dict) and _safe_int(token.get("id")) and token.get("id") not in seen
                  and token.get("role") in ("system", "user", "assistant") and isinstance(token.get("padding"), bool)
                  and isinstance(token.get("text"), str))
            if not ok:
                tokens_ok = False
            else:
                seen.add(token["id"])
        labels = [t["id"] if t["role"] == "assistant" and not t["padding"] else -100 for t in tokens] if tokens_ok else [-100] * len(tokens)
    if not tokens_ok:
        codes.append("INVALID_TOKEN")
        if isinstance(tokens, list):
            labels = [-100] * len(tokens)
    template_pass = _safe_int(data.get("templateApplications")) and data.get("templateApplications") == 1
    if not template_pass:
        codes.append("CHAT_TEMPLATE_COUNT")

    params, allowed = data.get("parameters"), data.get("allowedTargets")
    allowed_shape = isinstance(allowed, list) and bool(allowed) and all(isinstance(x, str) and x for x in allowed)
    allowed_eligible = allowed_shape and len(set(allowed)) == len(allowed)
    params_ok = isinstance(params, list) and allowed_eligible
    trainable, count, names = [], 0, set()
    if params_ok:
        for param in params:
            valid_param = (isinstance(param, dict) and isinstance(param.get("name"), str)
                           and isinstance(param.get("target"), str) and _safe_int(param.get("numel"), positive=True))
            if not valid_param or param["name"] in names:
                params_ok = False
                break
            names.add(param["name"])
            if param["target"] in allowed and param["name"].endswith((".lora_A.weight", ".lora_B.weight")):
                trainable.append(param["name"])
                count += param["numel"]
    if not trainable:
        params_ok = False
    if count > _SAFE:
        params_ok, trainable, count = False, [], 0

    if not params_ok:
        codes.append("INVALID_PARAMETERS")

    return {
        "trainableParameters": trainable,
        "trainableParameterCount": count,
        "labels": labels,
        "reasonCodes": _code_list(codes)
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)